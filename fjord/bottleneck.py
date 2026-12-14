"""Check that every sensor really shares one shaped link, before trusting a many-sensor run.

A sink on the hub machine timestamps each message's first and last byte and acks it. Senders run where the sensors
run: in the replay namespace on the router and on each leaf. Every sender binds the source port a sensor in that
slot would bind (layout.sport), so the fair queue sorts its flows the same way. Senders start on a shared wall-clock
time, converted once to their own monotonic clock. The router applies each discipline's tree itself, then prints one
line per check, PASS, FAIL or INFO (reported, not judged):

  tree        the installed tree is exactly the configured one
  offloads    GRO, GSO and TSO are off on the router's interface and the replay veth
  rate        each sender alone gets the configured payload rate (rate x 1448/1514, within 2%)
  counters    the shaped class counted 1.00-1.08 x the bytes the senders sent
  nft         the router's per-source counters did the same for each source
  fairness    8 and 16 bulk flows across the senders: Jain's index >= 0.99 under fair (reported under fifo)
  isolation   a 29 KiB message every second next to 8 bulk flows (p50 / p90 / max)
  burst       8 and 24 x 29 KiB at once: completion spread, leaf drops, peak backlog within the buffer;
              under fifo the 24-burst must drop at the leaf
  control     NTP and ping round trips to each leaf stay under 2 ms during shaped load; chrony in sync on both
  path        both leaves route to the hub via the router, before and after; the router sent no ICMP redirects

    hub:     python -m fjord.bottleneck sink --host 192.168.2.1
    router:  python -m fjord.bottleneck check --host 192.168.2.1 --discipline fifo --buffer 170
"""

import argparse
import errno
import getpass
import json
import re
import shlex
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from fjord import layout, netsetup, remote, wire

PORT = 5557
LEN = struct.Struct("<Q")
ACK = struct.Struct("<QQ")  # ns from first to last byte at the sink, bytes
PAYLOAD_SHARE = 1448 / 1514  # of each full frame on the wire, the part that is payload
KIB = 1024
LEAD_S = 8.0  # ssh, interpreter start and connect before the shared start
RATE_MSG, RATE_COUNT = 2 * KIB * KIB, 3
BULK_MSG, BULK_S = 64 * KIB, 30.0
MSG_29K = 29 * KIB
ISO_COUNT = 15
RATE_TOL = 0.02
JAIN_MIN = 0.99
COUNTER_RANGE = (1.0, 1.08)
RTT_LIMIT_MS = 2.0
PROBES = 20
# One port block per phase and discipline, so a phase never binds a port still in TIME_WAIT from an earlier one.
PHASES = ("rate", "fair8", "fair16", "isolation", "burst8", "burst24")
DEFAULTS = dict(iface="eth0", rate_mbit=5, delay_ms=10, hub_addr="192.168.2.1", hub_ports=[5555, 5557],
                router=dict(name="fjord", addr="192.168.2.2", replay_ns="replay", replay_addr="192.168.2.12"),
                leaves=[dict(name="fjord2", addr="192.168.2.3"), dict(name="fjord3", addr="192.168.2.4")],
                remote_python=".venv/bin/python", remote_root="fjord")
ROOT = Path(__file__).resolve().parent.parent
REPLAY = "replay"

NTP_PROBE = """
import json, socket, sys, time
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(1.0); out = []
for i in range(int(sys.argv[2])):
    t = time.perf_counter(); s.sendto(b"\\x23" + bytes(47), (sys.argv[1], 123))
    try:
        s.recvfrom(512); out.append((time.perf_counter() - t) * 1e3)
    except OSError:
        out.append(None)
    time.sleep(0.25)
print(json.dumps(out))
"""


# --- Sink (protocol unchanged) ------------------------------------------------------------------------------------

def serve_one(conn: socket.socket) -> None:
    try:
        with conn:
            while True:
                n = LEN.unpack(wire.recv_exact(conn, LEN.size))[0]
                t0 = time.perf_counter_ns()
                wire.recv_exact(conn, n)
                conn.sendall(ACK.pack(time.perf_counter_ns() - t0, n))
    except (ConnectionError, OSError):
        pass


def sink(host: str, port: int) -> None:
    with socket.create_server((host, port), backlog=128) as srv:
        print(f"sink on {host}:{port}", flush=True)
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=serve_one, args=(wire.configure(conn),), daemon=True).start()


# --- Sender -------------------------------------------------------------------------------------------------------

def local_start(t0_wall: float) -> float:
    """t0_wall on this machine's monotonic clock, from the closest of 5 paired clock reads."""
    pairs = []
    for _ in range(5):
        a = time.time()
        m = time.monotonic()
        b = time.time()
        pairs.append((b - a, (a + b) / 2, m))
    _, wall, mono = min(pairs)
    return mono + (t0_wall - wall)


def open_flow(host: str, port: int, sport: int) -> socket.socket:
    """A connection from a fixed source port (no SO_REUSEADDR, so a port still in use fails at once)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("", sport))
    except OSError as e:
        s.close()
        if e.errno == errno.EADDRINUSE:
            raise OSError(e.errno, f"source port {sport} is in use (TIME_WAIT from an earlier test? wait 60 s)") from e
        raise
    s.connect((host, port))
    return wire.configure(s)


def run_flow(sock: socket.socket, size: int, count: int, period_s: float, duration_s: float, start: float) -> list:
    """Messages of size bytes: count of them one per period, or back to back for duration_s when it is > 0.
    Each is [bytes, s from send to ack, s first to last byte at the sink, s after start when sent]."""
    body = LEN.pack(size) + bytes(size)
    msgs, i = [], 0
    while (time.monotonic() < start + duration_s) if duration_s > 0 else i < count:
        if (wait := start + i * period_s - time.monotonic()) > 0:
            time.sleep(wait)
        t = time.monotonic()
        sock.sendall(body)
        spread_ns, _ = ACK.unpack(wire.recv_exact(sock, ACK.size))
        msgs.append([size, time.monotonic() - t, spread_ns / 1e9, t - start])
        i += 1
    return msgs


def send(args) -> None:
    sports = [int(p) for p in args.sports.split(",")]
    out = [dict(sport=p, msgs=[], error=None) for p in sports]
    socks: list = [None] * len(sports)
    for i, p in enumerate(sports):  # connect everything first, so a burst really starts at once
        try:
            socks[i] = open_flow(args.host, args.port, p)
        except OSError as e:
            out[i]["error"] = str(e)
    start = local_start(args.t0_wall)

    def go(i: int) -> None:
        try:
            out[i]["msgs"] = run_flow(socks[i], args.bytes, args.count, args.period_s, args.duration_s, start)
        except (OSError, ConnectionError) as e:
            out[i]["error"] = str(e)
        finally:
            socks[i].close()

    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(sports)) if socks[i] is not None]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(json.dumps(out), flush=True)


def send_argv(host: str, port: int, sports: list[int], size: int, t0_wall: float, count: int = 1,
              period_s: float = 0.0, duration_s: float = 0.0) -> list[str]:
    return ["-m", "fjord.bottleneck", "send", "--host", host, "--port", str(port), "--sports", ",".join(map(str, sports)),
            "--bytes", str(size), "--count", str(count), "--period-s", repr(period_s), "--duration-s", repr(duration_s),
            "--t0-wall", repr(t0_wall)]


def in_namespace(ns: str | None, user: str) -> list[str]:
    return ["sudo", "-n", "ip", "netns", "exec", ns, "sudo", "-n", "-u", user] if ns else []


def parse_output(text: str) -> list[dict] | None:
    """The sender's JSON line (the last line that parses; ssh may add its own lines)."""
    for line in reversed((text or "").strip().splitlines()):
        try:
            out = json.loads(line)
        except ValueError:
            continue
        if isinstance(out, list):
            return out
    return None


# --- Pure measures ------------------------------------------------------------------------------------------------

def want_rate(rate_mbit: float) -> float:
    """Payload Mbit/s a full-size TCP flow gets through the shaper."""
    return rate_mbit * PAYLOAD_SHARE


def message_rate(msgs: list) -> float | None:
    """Mbit/s from first to last byte at the sink, median over messages after the first (it is in slow start)."""
    use = msgs[1:] if len(msgs) > 1 else msgs
    rates = [m[0] * 8 / m[2] / 1e6 for m in use if m[2] > 0]
    return float(np.median(rates)) if rates else None


def jain(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.sum() ** 2 / (len(x) * (x ** 2).sum())) if len(x) and (x ** 2).sum() > 0 else 0.0


def within(ratio: float | None, lo: float, hi: float) -> bool:
    return ratio is not None and lo <= ratio <= hi


def ratio(num, den) -> float | None:
    return num / den if num is not None and den else None


def sent_bytes(flows: list[dict]) -> int:
    """Bytes written to the sockets, length prefixes included."""
    return sum(m[0] + LEN.size for f in flows for m in f["msgs"])


def spread_flows(n: int, senders: list[str], first_slot: int = 0) -> dict[str, list[int]]:
    """{sender: slots}: n flows dealt round-robin across the senders, each in its own slot."""
    out: dict[str, list[int]] = {s: [] for s in senders}
    for i in range(n):
        out[senders[i % len(senders)]].append(first_slot + i)
    return {s: v for s, v in out.items() if v}


def phase_k(discipline: str, phase: str) -> int:
    return (0 if discipline == "fifo" else 7) + PHASES.index(phase)


def pct(x, q: float) -> float:
    return float(np.percentile(np.asarray(x, dtype=float), q)) if len(x) else float("nan")


def rtt_summary(ms: list) -> tuple[float, float, int]:
    """(p95, max, lost) of round trips in ms; None entries were lost."""
    got = [v for v in ms if v is not None]
    return (pct(got, 95), max(got), len(ms) - len(got)) if got else (float("inf"), float("inf"), len(ms))


def ping_ms(text: str) -> list[float]:
    return [float(t) for t in re.findall(r"time[=<]([\d.]+) ms", text or "")]


def errors(result: dict[str, list[dict]]) -> list[str]:
    return [f"{s}:{f['sport']} {f['error']}" for s, flows in result.items() for f in flows if f.get("error")]


# --- The machines -------------------------------------------------------------------------------------------------

class Lab:
    """Everything the battery does to the testbed, so the battery's logic can be tested with a fake."""

    def __init__(self, cfg: dict, host: str, port: int):
        self.cfg, self.host, self.port = cfg, host, port
        self.iface = cfg.get("iface", "eth0")
        self.user = getpass.getuser()
        self.leaves = [leaf["name"] for leaf in cfg["leaves"]]
        self.senders = [REPLAY, *self.leaves]
        self.addr = {REPLAY: cfg["router"]["replay_addr"], **{leaf["name"]: leaf["addr"] for leaf in cfg["leaves"]}}

    def apply(self, discipline: str, buffer_pkts: int) -> None:
        netsetup.apply_tree(self.cfg, discipline, buffer_pkts)

    def tree(self) -> dict:
        return netsetup.tree_state(self.iface)

    def leaf_stats(self) -> dict:
        out = subprocess.run([netsetup.TC, "-s", "-j", "qdisc", "show", "dev", self.iface], capture_output=True, text=True)
        return netsetup.parse_tree(out.stdout or "[]", "[]", "", "")["stats"]["leaf"]

    def counters(self) -> dict:
        return netsetup.router_counters()

    def redirects(self) -> int:
        return netsetup.icmp_out_redirects()

    def offloads(self) -> dict[str, dict[str, bool]]:
        out = {}
        for dev in (self.iface, f"ve-{self.cfg['router']['replay_ns']}"):
            r = subprocess.run(netsetup.offloads_command(dev).split(), capture_output=True, text=True)
            out[dev] = netsetup.parse_offloads(r.stdout)
        return out

    def routes(self) -> dict[str, str]:
        return {leaf: remote.run(leaf, netsetup.route_command(self.cfg["hub_addr"]), timeout_s=20).stdout
                for leaf in self.leaves}

    def chrony(self) -> dict[str, tuple[str, str]]:
        return {leaf: (remote.run(leaf, "chronyc -n -c tracking", timeout_s=20).stdout,
                       remote.run(leaf, "chronyc -n -c sources", timeout_s=20).stdout) for leaf in self.leaves}

    def start(self, sender: str, slots: list[int], k: int, size: int, t0_wall: float, count: int = 1,
              period_s: float = 0.0, duration_s: float = 0.0, limit_s: float = 300.0) -> subprocess.Popen:
        argv = send_argv(self.host, self.port, [layout.sport(k, s) for s in slots], size, t0_wall, count, period_s,
                         duration_s)
        if sender == REPLAY:
            return subprocess.Popen([*in_namespace(self.cfg["router"]["replay_ns"], self.user), sys.executable, *argv],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=ROOT)
        cmd = f"cd {shlex.quote(self.cfg['remote_root'])} && exec {shlex.quote(self.cfg['remote_python'])} {shlex.join(argv)}"
        return remote.popen(sender, ["sh", "-c", cmd], limit_s=limit_s, stdout=subprocess.PIPE)

    def phase(self, plan: dict[str, list[int]], k: int, size: int, count: int = 1, period_s: float = 0.0,
              duration_s: float = 0.0, during=None) -> dict[str, list[dict]]:
        """Run one test: every sender in plan at once from a shared start. during(t0_wall) runs while they send."""
        t0 = time.time() + LEAD_S
        limit = LEAD_S + duration_s + count * max(period_s, 0.0) + 120
        procs = {s: self.start(s, slots, k, size, t0, count, period_s, duration_s, limit) for s, slots in plan.items()}
        extra = during(t0) if during else None
        out = {}
        for s, p in procs.items():
            try:
                text, _ = p.communicate(timeout=limit + 30)
            except subprocess.TimeoutExpired:
                p.kill()
                text, _ = p.communicate()
            text = text.decode(errors="replace") if isinstance(text, bytes) else text
            got = parse_output(text)
            out[s] = got if got is not None else [dict(sport=None, msgs=[], error=f"no output: {text.strip()[-200:]}")]
        if during:
            out["_during"] = extra
        return out

    def ping(self, leaf: str, n: int = PROBES) -> list:
        r = subprocess.run(["ping", "-n", "-c", str(n), "-i", "0.2", "-W", "1", self.addr[leaf]], capture_output=True,
                           text=True, timeout=n + 30)
        got = ping_ms(r.stdout)
        return got + [None] * max(0, n - len(got))

    def ntp(self, leaf: str, n: int = PROBES) -> subprocess.Popen:
        return remote.popen(leaf, ["python3", "-c", NTP_PROBE, self.cfg["router"]["addr"], str(n)], limit_s=n + 30,
                            stdout=subprocess.PIPE)


# --- The battery --------------------------------------------------------------------------------------------------

class Report:
    def __init__(self):
        self.lines: list[tuple[str, str]] = []

    def __call__(self, status: str, what: str, detail: str) -> None:
        self.lines.append((status, what))
        print(f"{status:<4}  {what}: {detail}", flush=True)

    def check(self, ok: bool, what: str, detail: str) -> None:
        self(("PASS" if ok else "FAIL"), what, detail)

    @property
    def failed(self) -> bool:
        return any(s == "FAIL" for s, _ in self.lines)


def control_probes(lab, leaves: list[str]):
    """Starts NTP probes on the leaves and pings them from the router; returns a function collecting both."""
    def during(t0_wall: float):
        time.sleep(max(0.0, t0_wall - time.time() + 3.0))  # let the load build first
        ntp = {leaf: lab.ntp(leaf) for leaf in leaves}
        pings: dict = {}
        threads = [threading.Thread(target=lambda lf=leaf: pings.__setitem__(lf, lab.ping(lf))) for leaf in leaves]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        out = {}
        for leaf, p in ntp.items():
            try:
                text, _ = p.communicate(timeout=PROBES + 40)
            except subprocess.TimeoutExpired:
                p.kill()
                text, _ = p.communicate()
            text = text.decode(errors="replace") if isinstance(text, bytes) else text
            out[leaf] = dict(ntp=parse_output(text) or [None] * PROBES, ping=pings.get(leaf, [None] * PROBES))
        return out
    return during


def battery(lab, cfg: dict, discipline: str, buffer_pkts: int, report: Report) -> None:
    rate_mbit, delay_ms, ports = cfg["rate_mbit"], cfg["delay_ms"], list(cfg["hub_ports"])
    senders, leaves = lab.senders, lab.leaves
    print(f"== {discipline}, buffer {buffer_pkts} packets, {rate_mbit} Mbit/s, {delay_ms} ms ==", flush=True)

    lab.apply(discipline, buffer_pkts)
    ok, why = netsetup.tree_ok(lab.tree(), discipline, buffer_pkts, rate_mbit, delay_ms, ports)
    report.check(ok, "tree", why)

    off = lab.offloads()
    report.check(bool(off) and all(v and not any(v.values()) for v in off.values()), "offloads",
                 " ".join(f"{dev} {v or 'unreadable'}" for dev, v in off.items()))

    routes_before, redirects_before = lab.routes(), lab.redirects()

    # rate, then the counters over the same transfers (single flows, so almost no retransmissions)
    k = phase_k(discipline, "rate")
    tree0, nft0 = lab.tree(), lab.counters()
    rates, sent, errs = {}, {}, []
    for slot, s in enumerate(senders):
        res = lab.phase({s: [slot]}, k, RATE_MSG, count=RATE_COUNT)
        errs += errors(res)
        rates[s] = message_rate(res[s][0]["msgs"]) if res[s] else None
        sent[s] = sent_bytes(res[s])
    tree1, nft1 = lab.tree(), lab.counters()
    want = want_rate(rate_mbit)
    report.check(not errs and all(r is not None and abs(r - want) / want <= RATE_TOL for r in rates.values()), "rate",
                 " ".join(f"{s} {r:.3f}" if r else f"{s} -" for s, r in rates.items())
                 + f" Mbit/s (want {want:.3f} within {RATE_TOL:.0%})" + (f"; errors {errs}" if errs else ""))
    cls = ratio((tree1["stats"]["cls"].get("bytes") or 0) - (tree0["stats"]["cls"].get("bytes") or 0), sum(sent.values()))
    report.check(within(cls, *COUNTER_RANGE), "counters",
                 f"class 1:10 counted {cls if cls is not None else float('nan'):.3f} x the bytes sent "
                 f"(want {COUNTER_RANGE[0]}-{COUNTER_RANGE[1]})")
    per = {s: ratio(nft1.get(lab.addr[s], {}).get("bytes", 0) - nft0.get(lab.addr[s], {}).get("bytes", 0), sent[s])
           for s in senders}
    report.check(all(within(r, *COUNTER_RANGE) for r in per.values()), "nft",
                 " ".join(f"{s} ({lab.addr[s]}) {r:.3f}" if r is not None else f"{s} ({lab.addr[s]}) -"
                          for s, r in per.items()) + " x the bytes sent")

    # fairness; the control probes run during the 16-flow load
    control = None
    for n in (8, 16):
        k = phase_k(discipline, f"fair{n}")
        res = lab.phase(spread_flows(n, senders), k, BULK_MSG, duration_s=BULK_S,
                        during=control_probes(lab, leaves) if n == 16 else None)
        if n == 16:
            control = res.pop("_during")
        errs = errors(res)
        got = [sum(m[0] for m in f["msgs"]) for flows in res.values() for f in flows]
        j = jain(got) if len(got) == n else 0.0
        detail = (f"{n} flows Jain {j:.4f}, total {8 * sum(got) / BULK_S / 1e6:.3f} Mbit/s, per flow "
                  f"{min(got, default=0) // 1000}-{max(got, default=0) // 1000} kB" + (f"; errors {errs}" if errs else ""))
        if discipline == "fair":
            report.check(not errs and j >= JAIN_MIN, f"fairness {n}", detail + f" (want >= {JAIN_MIN})")
        else:
            report("FAIL" if errs else "INFO", f"fairness {n}", detail)

    # isolation: one paced sensor on the last leaf next to 8 bulk flows from the other senders
    k = phase_k(discipline, "isolation")
    bulk_from = [s for s in senders if s != leaves[-1]]

    def paced_sensor(t0_wall):  # starts 2 s after the bulk flows, once their queue has built
        time.sleep(max(0.0, t0_wall + 2.0 - LEAD_S - time.time()))
        return lab.phase({leaves[-1]: [8]}, k, MSG_29K, count=ISO_COUNT, period_s=1.0)

    res = lab.phase(spread_flows(8, bulk_from), k, BULK_MSG, duration_s=ISO_COUNT + 6.0, during=paced_sensor)
    paced = res.pop("_during")
    errs = errors(res) + errors(paced)
    ms = [m[1] * 1e3 for f in paced.get(leaves[-1], []) for m in f["msgs"]]
    report("FAIL" if errs or not ms else "INFO", "isolation",
           f"29 KiB every 1 s from {leaves[-1]} with 8 bulk flows: send->ack p50 {pct(ms, 50):.0f} p90 {pct(ms, 90):.0f} "
           f"max {max(ms, default=float('nan')):.0f} ms" + (f"; errors {errs}" if errs else ""))

    # bursts
    for n in (8, 24):
        k = phase_k(discipline, f"burst{n}")
        before = lab.leaf_stats()
        peak = [0]
        stop = threading.Event()

        def poll():
            while not stop.is_set():
                peak[0] = max(peak[0], lab.leaf_stats().get("backlog_pkts") or 0)
                time.sleep(0.01)

        def during(t0_wall):
            time.sleep(max(0.0, t0_wall - time.time() - 0.5))
            t = threading.Thread(target=poll, daemon=True)
            t.start()
            return t

        res = lab.phase(spread_flows(n, senders), k, MSG_29K, count=1, during=during)
        stop.set()
        poller = res.pop("_during")
        if poller is not None:
            poller.join(timeout=5)
        after = lab.leaf_stats()
        drops = (after.get("drops") or 0) - (before.get("drops") or 0)
        errs = errors(res)
        ms = sorted(m[1] * 1e3 for flows in res.values() for f in flows for m in f["msgs"])
        detail = (f"{n} x 29 KiB: send->ack min {min(ms, default=float('nan')):.0f} median {pct(ms, 50):.0f} "
                  f"max {max(ms, default=float('nan')):.0f} ms, spread {(ms[-1] - ms[0]) if ms else float('nan'):.0f} ms, "
                  f"leaf drops {drops}, peak backlog {peak[0]} packets" + (f"; errors {errs}" if errs else ""))
        ok = not errs and len(ms) == n and peak[0] <= buffer_pkts
        if discipline == "fifo" and n == 24:
            report.check(ok and drops > 0, f"burst {n}", detail + " (fifo must drop at 30:)")
        else:
            report.check(ok, f"burst {n}", detail + f" (backlog within {buffer_pkts})")

    # control traffic and clocks
    parts, ok = [], True
    for leaf in leaves:
        c = (control or {}).get(leaf) or dict(ntp=[None] * PROBES, ping=[None] * PROBES)
        for what in ("ntp", "ping"):
            p95, mx, lost = rtt_summary(c[what])
            ok &= p95 < RTT_LIMIT_MS and lost == 0
            parts.append(f"{leaf} {what} p95 {p95:.2f} max {mx:.2f} ms" + (f" lost {lost}" if lost else ""))
    for leaf, (tracking, sources) in lab.chrony().items():
        c_ok, why = netsetup.chrony_ok(tracking, sources, cfg["router"]["addr"])
        ok &= c_ok
        parts.append(f"{leaf} chrony {why}")
    report.check(ok, "control", "; ".join(parts) + f" (under 16-flow load; want p95 < {RTT_LIMIT_MS} ms)")

    routes_after, redirects_after = lab.routes(), lab.redirects()
    via = cfg["router"]["addr"]
    bad = [f"{leaf} {when}: {text.strip() or 'no answer'}" for when, rs in (("before", routes_before), ("after", routes_after))
           for leaf, text in rs.items() if not netsetup.route_ok(text, via)]
    delta = redirects_after - redirects_before
    report.check(not bad and delta == 0, "path",
                 f"leaf routes via {via}" + (f" FAILED {bad}" if bad else " ok") + f", ICMP redirects sent {delta}")


def load_config(path: Path | None, host: str | None) -> dict:
    cfg = dict(DEFAULTS)
    if path is not None:
        cfg.update(json.loads(Path(path).read_text()))
    if host:
        cfg["hub_addr"] = host  # the sink is the hub; the classifier must catch traffic to it
    return cfg


def check(args) -> int:
    cfg = load_config(args.config, args.host)
    if args.port not in cfg["hub_ports"]:
        print(f"the sink port {args.port} is not one of the shaped ports {cfg['hub_ports']}", file=sys.stderr)
        return 2
    lab = Lab(cfg, cfg["hub_addr"], args.port)
    buffer_pkts = args.buffer if args.buffer is not None else cfg.get("buffer_pkts", 170)
    report = Report()
    for disc in (("fifo", "fair") if args.discipline == "both" else (args.discipline,)):
        battery(lab, cfg, disc, buffer_pkts, report)
    passed = sum(s == "PASS" for s, _ in report.lines)
    judged = sum(s in ("PASS", "FAIL") for s, _ in report.lines)
    print(f"\n{passed} of {judged} checks pass", flush=True)
    return 1 if report.failed else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("sink", "send", "check"))
    ap.add_argument("--host", default=None, help="the sink (hub) address; default the config's hub_addr")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--config", type=Path, default=None, help="experiment config (iface, rate, leaves, ...)")
    ap.add_argument("--discipline", choices=("fifo", "fair", "both"), default="both")
    ap.add_argument("--buffer", type=int, default=None, help="leaf queue limit in packets; default the config's")
    ap.add_argument("--sports", default="")
    ap.add_argument("--bytes", type=int, default=12 * KIB)
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--period-s", type=float, default=0.0)
    ap.add_argument("--duration-s", type=float, default=0.0)
    ap.add_argument("--t0-wall", type=float, default=None)
    args = ap.parse_args()
    if args.mode == "sink":
        sink(args.host or DEFAULTS["hub_addr"], args.port)
    elif args.mode == "send":
        args.host = args.host or DEFAULTS["hub_addr"]
        args.t0_wall = args.t0_wall if args.t0_wall is not None else time.time() + 1.0
        send(args)
    else:
        return check(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
