"""A paced sensor: one frame per period, an answer wanted by a deadline, many sensors sharing one hub.

Each sensor follows a seeded schedule of ticks. A run is a warm-up block and then scored blocks; in each block the
sensor's phase within the period is drawn again, so sensors don't collide in the same way all run. A sensor has one
frame in flight: a tick that fires while the last frame is still unanswered is dropped. Latency counts from the
scheduled tick on the sensor's own clock.

Policies: int2-mse, int2-p999, int4 (fixed formats, compressed), pull and pull-load (INT2 first; the hub asks for
refinement bits, pull-load lets it weigh its load and lets the sensor decline when it is too late), jpeg90, jpeg75,
and adaptive (the sensor picks INT4 or INT2 per frame from its last frame's timing, see fjord.adaptive).

The run start is given as a wall-clock time (--t0-wall) and converted once to the local monotonic clock. A frame
that times out or whose connection resets is logged as missed; the sensor reconnects once from its alternate source
port and goes on, and after a second failure logs its remaining ticks as missed. Neither is a process failure.

    python -m fjord.uplink --policy pull-load --n 8 --rep 0 --slot 0 --host 192.168.2.1 --out run.jsonl
"""

import argparse
import asyncio
import contextlib
import gc
import queue
import json
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fjord import adaptive, codec, layout, loadctl, wire

POLICIES = {
    "int2-mse": dict(kind="int2-mse"), "int2-p999": dict(kind="first"), "int4": dict(kind="int4"),
    "pull": dict(kind="first", pull=True), "pull-load": dict(kind="first", pull=True, load=True),
    "jpeg90": dict(kind="jpeg90"), "jpeg75": dict(kind="jpeg75"), "adaptive": dict(kind="adaptive"),
}
KINDS = ("first", "refine", "int2-mse", "int4", "jpeg90", "jpeg75")
TAU = 0.63
BLOCKS, BLOCK_S, GAP_S, TICKS, PERIOD_S = 16, 7.0, 1.0, 6, 1.0
SPIN_S = 0.003
STATE_EVERY_S = 10.0  # node state in runs without a gap between blocks
# a frame lost to these is logged as missed, not raised
LINK_ERRORS = (TimeoutError, ConnectionError, asyncio.IncompleteReadError, OSError)


# --- per-frame state of a sensor: files where possible; the one fork (vcgencmd) runs in a background thread ---
THERMAL = Path("/sys/class/thermal/thermal_zone0/temp")
CPUFREQ = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
THROTTLED = Path("/sys/devices/platform/soc/soc:firmware/get_throttled")
NETSTAT = Path("/proc/net/netstat")
NET_DEV = Path("/proc/1/net/dev")  # pid 1's view: eth0 is not visible under /sys inside the replay namespace
SOFTIRQS = Path("/proc/softirqs")


def _read(path: Path) -> str | None:
    try:
        return path.read_text()
    except OSError:
        return None


def parse_throttled(text: str | None) -> str:
    """The firmware's throttle bits as hex ("0x0"), or "unknown"."""
    try:
        return hex(int(text.strip(), 16))
    except (AttributeError, ValueError):
        return "unknown"


def node_sample(thermal: Path = THERMAL, cpufreq: Path = CPUFREQ, throttled: Path = THROTTLED) -> dict:
    """pi_temp_c, pi_clock_hz and throttled_flags from sysfs; all None off a Pi."""
    temp, freq = _read(thermal), _read(cpufreq)
    if temp is None and freq is None:
        return dict(pi_temp_c=None, pi_clock_hz=None, throttled_flags=None)
    try:
        temp_c = int(temp) / 1000 if temp is not None else None
        hz = int(freq) * 1000 if freq is not None else None
    except ValueError:
        temp_c = hz = None
    flags = parse_throttled(_read(throttled))
    if flags == "unknown":  # kernels without the firmware's sysfs file: ask the firmware (called off the timing path)
        flags = vcgencmd_throttled()
    return dict(pi_temp_c=temp_c, pi_clock_hz=hz, throttled_flags=flags)


def vcgencmd_throttled(timeout_s: float = 2.0) -> str:
    """The firmware's throttle bits via vcgencmd ("throttled=0x50005"), as hex, or "unknown"."""
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=timeout_s).stdout
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return parse_throttled(out.strip().split("=")[-1] if "=" in out else None)


def parse_netstat(text: str | None, group: str = "TcpExt", name: str = "TCPLossProbes") -> int | None:
    """One counter of /proc/net/netstat, which pairs a header line and a value line per group."""
    if not text:
        return None
    lines = text.splitlines()
    for head, vals in zip(lines, lines[1:]):
        if head.startswith(group + ":") and vals.startswith(group + ":"):
            fields = dict(zip(head.split()[1:], vals.split()[1:]))
            return int(fields[name]) if name in fields else None
    return None


def parse_net_dev(text: str | None, iface: str = "eth0") -> tuple[int | None, int | None]:
    """(rx packets, rx multicast) of iface in /proc/net/dev."""
    for line in (text or "").splitlines():
        name, sep, rest = line.partition(":")
        if sep and name.strip() == iface:
            f = rest.split()
            return int(f[1]), int(f[7])
    return None, None


def parse_softirqs(text: str | None, row: str = "NET_RX") -> int | None:
    """Sum over CPUs of one row of /proc/softirqs."""
    for line in (text or "").splitlines():
        name, sep, rest = line.partition(":")
        if sep and name.strip() == row:
            return sum(int(x) for x in rest.split())
    return None


def loss_probes() -> int | None:
    return parse_netstat(_read(NETSTAT))


def rx_counters(iface: str = "eth0") -> dict:
    """rx_pkts, rx_mcast and net_rx: absolute counters, read after a frame."""
    pkts, mcast = parse_net_dev(_read(NET_DEV), iface)
    return dict(rx_pkts=pkts, rx_mcast=mcast, net_rx=parse_softirqs(_read(SOFTIRQS)))


@dataclass(frozen=True)
class Tick:
    t_s: float  # from the start of the run
    block: int  # 0 is warm-up
    tick: int
    scored: bool
    image: int  # position in the list of images


def schedule(seed: int, rep: int, slot: int, images: int, blocks: int = BLOCKS, block_s: float = BLOCK_S, gap_s: float = GAP_S,
             ticks: int = TICKS, period_s: float = PERIOD_S, copy: int = 0) -> list[Tick]:
    """One sensor slot's ticks. Depends only on (seed, rep, slot, copy), so it is the same for every policy and sensor
    count; copy 0 gives the original draws."""
    rng = np.random.default_rng(layout.schedule_seed(seed, rep, slot, copy))
    out = []
    for b in range(blocks + 1):
        phase = float(rng.uniform(0, period_s))
        for k in range(ticks):
            out.append(Tick(b * block_s + gap_s + phase + k * period_s, b, k, b > 0 and k > 0, int(rng.integers(images))))
    return out


def run_seconds(blocks: int = BLOCKS, block_s: float = BLOCK_S) -> float:
    return (blocks + 1) * block_s


def real_slot(n: int, rep: int) -> int:
    """The physical sensor moves to another slot each repetition, so replay sensors also play every slot."""
    return rep % n


def wire_ids(split: str, calib: str, prog_calib: str) -> tuple[int, int, int]:
    """The header's ids for a split and the two clips. Kept out of module scope: only this needs the model code."""
    from fjord.calib import CALIB_IDS
    from fjord.model import SPLIT_IDS
    return SPLIT_IDS[split], CALIB_IDS[calib], CALIB_IDS[prog_calib]


def activation_header(kind: str, shape, scale: float, n_elems: int, length: int, ids: tuple[int, int, int], rid: int,
                      policy: str = "", tau: float = TAU) -> wire.Header:
    """Header for a stored or fresh activation payload. ids = (split, clip of fixed formats, clip of refinement), as wire_ids gives."""
    split_id, calib_id, prog_id = ids
    p = POLICIES.get(policy, {})
    flags = wire.FLAG_ZLIB
    if kind == "refine":
        return wire.Header(wire.FMT_REFINE, 2, tuple(shape), scale, 0, n_elems, length, split_id, prog_id, rid, flags)
    if kind == "first" and p.get("pull"):
        flags |= wire.FLAG_HUB_PULL | (wire.FLAG_LOAD if p.get("load") else 0)
    return wire.Header(codec.FMT_AFFINE_U, 4 if kind == "int4" else 2, tuple(shape), scale, 0, n_elems, length, split_id,
                       prog_id if kind == "first" else calib_id, rid, flags, tau if flags & wire.FLAG_HUB_PULL else 0.0)


def encode_activation(node, a: np.ndarray, kind: str) -> tuple[float, bytes]:
    """(scale, compressed payload) for first, int2-mse or int4."""
    if kind == "first":
        e = codec.encode(a, "int2", node.prog_clip)
    else:
        bits = "4" if kind == "int4" else "2"
        e = codec.encode(a, "int4" if kind == "int4" else "int2", node.clips[bits])
    return e.scale, codec.compress(e.payload)


def encode_refinement(a: np.ndarray, scale: float) -> bytes:
    _, q2 = codec.refine_quantize(a, scale)
    return codec.compress(codec.pack(q2, 2).tobytes())


def frame_record(base: dict, t: Tick, image_id: int, **fields) -> dict:
    out = dict(base, block=t.block, tick=t.tick, scored=t.scored, image=image_id, active=True, dropped=False, missed=False,
               error=None, t_first_ms=None, t_refined_ms=None, pulled=False, declined=False, confidence_first=None,
               pred_first=None, pred_final=None, payload_bytes=0, tick_late_ms=0.0, t_compute_ms=0.0)
    out.update(fields)
    return out


MISSED = dict(missed=True, t_first_ms=None, t_refined_ms=None, pulled=False, declined=False, confidence_first=None,
              pred_first=None, pred_final=None, payload_bytes=0)


def link_error(e: BaseException) -> str:
    return "timeout" if isinstance(e, TimeoutError) else "reset"


def image_number(sample_id: str) -> int:
    return int(sample_id.split("/")[-1].split(".")[0])


def opt(args, name: str, default=None):
    """An option that older callers (and tests) may not set."""
    v = getattr(args, name, None)
    return default if v is None else v


def wall_to_monotonic(t0_wall: float, wall=time.time, mono=time.monotonic, reads: int = 5) -> tuple[float, float]:
    """(t0 on the monotonic clock, error bound in ms). Of `reads` wall-clock reads, each bracketed by two monotonic
    reads, the one with the tightest bracket is used."""
    best = None
    for _ in range(reads):
        a = mono()
        w = wall()
        b = mono()
        if best is None or b - a < best[0]:
            best = (b - a, w, (a + b) / 2)
    gap, w, m = best
    return m + (t0_wall - w), gap * 1e3


def timeline(args, wall=time.time, mono=time.monotonic) -> tuple[float, float, float | None]:
    """(t0 local monotonic, t0 wall clock, conversion error ms). --t0-wall wins over --t0; with neither the run
    starts 2 s from now. wall_due of a tick is t0_wall + t_s."""
    t0_wall = opt(args, "t0_wall")
    if t0_wall is not None:
        t0, err = wall_to_monotonic(t0_wall, wall, mono)
        return t0, t0_wall, err
    t0 = args.t0 if getattr(args, "t0", None) is not None else mono() + 2.0
    return t0, wall() + (t0 - mono()), None


def device_name(args) -> str:
    return opt(args, "device") or socket.gethostname().split(".")[0]


def base_fields(args, slot: int, real: bool) -> dict:
    """Fields every frame of one sensor carries."""
    rid = args.run_id
    parsed = layout.parse_stem(rid) or {}
    return dict(run_id=rid, policy=args.policy, n=args.n, rep=args.rep, discipline=opt(args, "discipline", parsed.get("disc")),
                copy=opt(args, "copy", 0), attempt_k=layout.parse_run_id(rid)[1], sensor=slot, real=real,
                device=device_name(args))


def ports(args, slot: int) -> tuple[int | None, int | None]:
    """(source port, reconnect source port) of a slot; None leaves the choice to the kernel."""
    sport, alt = opt(args, "sport"), opt(args, "sport_alt")
    return (None if sport is None else sport + slot), (None if alt is None else alt + slot)


class Probe:
    """TCP and receive counters around one frame. Reads only /proc files and getsockopt, never forks."""

    def __init__(self, iface: str = "eth0"):
        self.iface = iface
        self.retrans0 = self.tlp0 = None
        self.last = dict(tcp_rtt_us=None, tcp_rto_us=None, tcp_retrans=None, tcp_total_rto=None, tlp_probes=None,
                         rx_pkts=None, rx_mcast=None, net_rx=None)

    def before(self, sock) -> None:
        self.retrans0 = wire.tcp_info(sock)["tcp_total_retrans"]
        self.tlp0 = loss_probes()

    def after(self, sock) -> dict:
        info, tlp = wire.tcp_info(sock), loss_probes()
        delta = lambda a, b: None if a is None or b is None else a - b
        self.last = dict(tcp_rtt_us=info["tcp_rtt_us"], tcp_rto_us=info["tcp_rto_us"],
                         tcp_retrans=delta(info["tcp_total_retrans"], self.retrans0), tcp_total_rto=info["tcp_total_rto"],
                         tlp_probes=delta(tlp, self.tlp0), **rx_counters(self.iface))
        return dict(self.last)

    def idle(self) -> dict:
        """For a tick with no frame: the last values read, with no deltas."""
        return dict(self.last, tcp_retrans=None, tlp_probes=None)


class LineLog:
    """A JSONL log written and flushed line by line from its own thread, so a slow SD-card write (ext4 journal commit,
    flash housekeeping: measured up to 69 ms idle on the router, and the replay process stalled 0.5-1.3 s with its CPU
    idle) never blocks the timed loop. close() drains every line; a killed process loses at most the queued lines."""

    def __init__(self, path: Path):
        self._f = Path(path).open("w")
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def _work(self) -> None:
        while (line := self._q.get()) is not None:
            self._f.write(line)
            self._f.flush()

    def write(self, line: str) -> None:
        self._q.put(line)

    def close(self) -> None:
        self._q.put(None)
        self._thread.join()
        self._f.close()

    def __enter__(self) -> "LineLog":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


@contextlib.contextmanager
def no_gc_pauses():
    """The timed loop without cyclic-GC pauses: collect once, freeze every object that exists (the store, torch, the
    model) so no later collection scans it, and keep the cyclic collector off until the run ends. A full collection
    over the imported heap takes about 0.3 s on a Pi 3 and grows with the records kept, which stalled every replay
    sensor of the process at once. Reference counting still frees everything without cycles; a sensor lives minutes."""
    was = gc.isenabled()
    gc.collect()
    gc.freeze()
    gc.disable()
    try:
        yield
    finally:
        if was:
            gc.enable()
        gc.unfreeze()


class NodeSampler:
    """Node state from sysfs: before the first tick, then right after each block's last tick (in the gap), or every
    STATE_EVERY_S after a frame in runs without gaps. One sampler may serve many sensors of one process."""

    def __init__(self, gapless: bool, clock=time.monotonic, read=None, background: bool = False):
        self.gapless, self.clock, self.read = gapless, clock, read or node_sample
        self.background, self._thread = background, None
        self.done: set[int] = set()
        self.state = self.read()
        self.at = clock()

    def _refresh(self) -> None:
        """Read the node state; in the background (a thread), the reading never delays a tick of any sensor."""
        self.at = self.clock()
        if not self.background:
            self.state = self.read()
            return
        if self._thread is not None and self._thread.is_alive():
            return

        def work():
            self.state = self.read()
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    def after(self, t: Tick, last_of_block: bool) -> None:
        if self.gapless:
            if self.clock() - self.at >= STATE_EVERY_S:
                self._refresh()
        elif last_of_block and t.block not in self.done:
            self.done.add(t.block)
            self._refresh()


def choose_kind(p: dict, last: adaptive.Last | None, theta_ms: float, int4_bytes: float) -> str:
    return adaptive.choose(last, theta_ms, int4_bytes) if p["kind"] == "adaptive" else p["kind"]


def failed(last: adaptive.Last | None) -> adaptive.Last:
    """The adaptive sensor's memory after a dropped or missed frame."""
    last = last or adaptive.Last()
    last.failed = True
    return last


class Link:
    """The physical sensor's connection to the hub: a bound source port, and one reconnect from the alternate port."""

    def __init__(self, host: str, port: int, label: str, timeout_s: float, sport: int | None, sport_alt: int | None):
        self.host, self.port, self.label, self.timeout_s = host, port, label, timeout_s
        self.sport, self.sport_alt = sport, sport_alt
        self.sock: socket.socket | None = None
        self.reconnected = False

    def open(self, sock: socket.socket | None = None, connect_s: float = 60.0) -> None:
        from fjord import edge
        self.sock = sock or edge.connect(self.host, self.port, connect_s, source_port=self.sport)
        self.sock.settimeout(self.timeout_s)
        self.sock.sendall(wire.hello_bytes(self.label))

    @property
    def local_port(self) -> int | None:
        try:
            return self.sock.getsockname()[1] if self.sock else None
        except (OSError, IndexError):
            return None

    def reconnect(self) -> bool:
        """Close and connect again from the alternate port. False if already reconnected once or it fails."""
        self.close()
        if self.reconnected:
            return False
        self.reconnected = True
        try:
            self.open(connect_s=self.timeout_s) if self.sport_alt is None else self._open_alt()
            return True
        except OSError as e:
            print(f"uplink: reconnect failed: {e}", file=sys.stderr, flush=True)
            self.close()
            return False

    def _open_alt(self) -> None:
        from fjord import edge
        self.open(edge.connect(self.host, self.port, self.timeout_s, source_port=self.sport_alt))

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None


def run_sensor(args, node=None, items=None, sock: socket.socket | None = None, clock=time.monotonic, sleep=time.sleep,
               wall=time.time) -> list[dict]:
    """The physical sensor's loop. node, items and sock can be passed in for tests."""
    import torch

    from fjord import data, edge

    if node is None:
        torch.set_num_threads(args.threads)
        codec.ZLIB_LEVEL = args.zlib_level
        node = edge.Node(args.split, args.calib, args.prog_calib)
    if items is None:
        items = sorted(data.samples(args.samples), key=lambda s: image_number(s.sample_id))
    p = POLICIES[args.policy]
    theta = opt(args, "theta_ms", 420.0)
    ids = wire_ids(node.split, node.calib, node.prog_calib)
    ticks = schedule(args.seed, args.rep, args.slot, len(items), args.blocks, args.block_s, args.gap_s, args.ticks, args.period_s,
                     opt(args, "copy", 0))
    base = base_fields(args, args.slot, True)
    link = Link(args.host, args.port, f"{args.run_id}/s{args.slot}/real", args.timeout_s, *ports(args, args.slot))
    link.open(sock)
    t0, t0_wall, err_ms = timeline(args, wall, clock)
    sampler = NodeSampler(args.gap_s == 0, clock, background=True)
    probe = Probe()
    records, free_at, gave_up = [], 0.0, False
    last: adaptive.Last | None = None
    int4_bytes = adaptive.INT4_MEAN_BYTES
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with LineLog(args.out) as log, no_gc_pauses():
            for rid, t in enumerate(ticks):
                sample = items[t.image]
                im = data.crop(sample)  # decoded before the tick, as a camera would already hold the frame
                x = data.normalize(im).unsqueeze(0)
                due = t0 + t.t_s
                kind = choose_kind(p, last, theta, int4_bytes)
                common = dict(sample_id=sample.sample_id, label=sample.label, kind_sent=kind, wall_due=t0_wall + t.t_s,
                              t0_conv_err_ms=err_ms, **sampler.state)
                if gave_up:
                    rec = frame_record(base, t, image_number(sample.sample_id), **MISSED, error="gave_up",
                                       sport=link.local_port, **common, **probe.idle())
                elif free_at > due:
                    rec = frame_record(base, t, image_number(sample.sample_id), dropped=True, sport=link.local_port,
                                       **common, **probe.idle())
                    last = failed(last)
                else:
                    ready = clock()  # the sensor is free and holds the frame; it may already be past the tick
                    if (wait := due - clock()) > SPIN_S:
                        sleep(wait - SPIN_S)
                    while clock() < due:  # the last stretch is spun, since a sleep can overshoot by milliseconds
                        pass
                    start = clock()
                    # tick_late_ms is scheduling lateness only (start after the later of tick and ready); a sensor still
                    # busy at its tick shows in ready_late_ms, and its latency is counted from the tick either way
                    rec = frame_record(base, t, image_number(sample.sample_id), tick_late_ms=(start - max(due, ready)) * 1e3,
                                       ready_late_ms=max(0.0, ready - due) * 1e3, sport=link.local_port, **common)
                    probe.before(link.sock)
                    try:
                        payload, t_send, now = send_first(args, p, node, link.sock, im, x, kind, rid, ids, start, due, rec, clock)
                        if kind == "int4":
                            int4_bytes = len(payload)
                        last = adaptive.Last(rec["t_first_ms"], (now - t_send) * 1e3, len(payload))
                        rec.update(probe.after(link.sock))
                    except LINK_ERRORS as e:
                        rec.update(MISSED, error=link_error(e), **probe.after(link.sock))
                        last = failed(last)
                        gave_up = not link.reconnect()
                    free_at = clock()
                records.append(rec)
                log.write(json.dumps(rec) + "\n")
                sampler.after(t, t.tick == args.ticks - 1)
    finally:
        link.close()
    return records


def send_first(args, p: dict, node, sock: socket.socket, im, x, kind: str, rid: int, ids, start: float, due: float, rec: dict,
               clock) -> tuple[bytes, float, float]:
    """Encode and send one frame, wait for the answer, and serve a pull. Fills rec; returns (first payload, send time,
    first answer time)."""
    import torch

    from fjord import edge

    a = scale = None
    if kind.startswith("jpeg"):
        hdr, payload = edge.encode_input(im, kind, rid)
        t_pre = start
    else:
        with torch.inference_mode():
            a = node.prefix(x).numpy()
        t_pre = clock()
        scale, payload = encode_activation(node, a, kind)
        hdr = activation_header(kind, a.shape, scale, a.size, len(payload), ids, rid, args.policy, args.tau)
    t_send = clock()
    rec.update(t_compute_ms=(t_send - start) * 1e3, t_prefix_ms=(t_pre - start) * 1e3)
    wire.send_frame(sock, hdr, payload)
    r = wire.recv_response(sock)
    now = clock()
    if r.request_id != rid:
        raise wire.FrameError(f"reply for request {r.request_id}, expected {rid}")
    rec.update(t_first_ms=(now - due) * 1e3, confidence_first=r.confidence, pred_first=r.top5[0], pred_final=r.top5[0],
               payload_bytes=len(payload), srv_t_decode_ns=r.t_decode_ns, srv_t_suffix_ns=r.t_suffix_ns, pulled=r.pull)
    if r.pull:
        if p.get("load") and loadctl.declines((now - due) * 1e3, args.veto_ms):
            sock.sendall(wire.decline_bytes(rid))
            rec["declined"] = True
        else:
            bits = encode_refinement(a, scale)
            hdr2 = activation_header("refine", a.shape, scale, a.size, len(bits), ids, rid)
            rec["t_refine_encode_ms"] = (clock() - now) * 1e3
            wire.send_frame(sock, hdr2, bits)
            r2 = wire.recv_response(sock)
            rec.update(t_refined_ms=(clock() - due) * 1e3, pred_final=r2.top5[0], payload_bytes=len(payload) + len(bits))
    return payload, t_send, now


def parser() -> argparse.ArgumentParser:
    """Options shared by the physical sensor and the replay sensors."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, choices=list(POLICIES))
    ap.add_argument("--n", type=int, required=True, help="sensors in this run, for the log")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--split", default="layer2")
    ap.add_argument("--t0", type=float, default=None, help="run start on time.monotonic(); shared by every sensor on this machine")
    ap.add_argument("--blocks", type=int, default=BLOCKS)
    ap.add_argument("--block-s", type=float, default=BLOCK_S)
    ap.add_argument("--gap-s", type=float, default=GAP_S)
    ap.add_argument("--ticks", type=int, default=TICKS)
    ap.add_argument("--period-s", type=float, default=PERIOD_S)
    ap.add_argument("--tau", type=float, default=TAU)
    ap.add_argument("--veto-ms", type=float, default=loadctl.VETO_AFTER_MS)
    ap.add_argument("--timeout-s", type=float, default=10.0, help="a frame unanswered this long is missed")
    ap.add_argument("--run-id", default="run")
    ap.add_argument("--t0-wall", type=float, default=None, help="run start on time.time(); converted once to the local monotonic clock")
    ap.add_argument("--sport", type=int, default=None, help="source port base: sensor s binds sport + s")
    ap.add_argument("--sport-alt", type=int, default=None, help="source port base of the one reconnect")
    ap.add_argument("--device", default=None, help="this machine's name in the log (default: the host name)")
    ap.add_argument("--discipline", default=None, help="queue discipline of the run, for the log (default: from the run id)")
    ap.add_argument("--copy", type=int, default=0, help="copy of the run: copies after 0 draw fresh schedules")
    ap.add_argument("--theta-ms", type=float, default=420.0, help="adaptive: send INT4 when its predicted time is under this")
    ap.add_argument("--out", type=Path, required=True)
    return ap


def main() -> None:
    ap = parser()
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--samples", default="imagenet-sub")
    ap.add_argument("--calib", default="mse")
    ap.add_argument("--prog-calib", default="p99.9")
    ap.add_argument("--zlib-level", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    from fjord.edge import PortInUse
    try:
        records = run_sensor(args)
    except PortInUse as e:
        sys.exit(f"uplink: {e}")
    done = [r for r in records if r["scored"] and not r["dropped"] and not r["missed"]]
    print(f"{args.policy} slot {args.slot}: {len(records)} ticks, {sum(r['dropped'] for r in records)} dropped, "
          f"{sum(r['missed'] for r in records)} missed, "
          f"first answer p50 {np.median([r['t_first_ms'] for r in done]) if done else float('nan'):.0f} ms")


if __name__ == "__main__":
    main()
