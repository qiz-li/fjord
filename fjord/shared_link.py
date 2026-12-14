"""Simulate many sensors sharing one uplink and one hub, using measured timings and per-image results.

Each sensor captures a frame every period, runs its own prefix, and sends over a link shared equally between the
sensors sending at that moment. The hub serves requests one at a time. Timings come from the Pi logs and sizes and
correctness from the offline sweep, so only the sharing is modelled. Check it with `validate`, which compares one
sensor against the Pi's measured latency.

A second, paced mode (`schedule`, `paced`, `score`, `predict`) follows a block schedule with one frame in flight per
sensor, a choice of link model and the hub's load control, and writes its result as a prediction. Its link is either
fluid (`link="fifo"|"fair"`: equal shares, or whole payloads in order) or packet-level (`discipline="fifo"|"fair"`): MSS
segments behind one shaped link with a shared packet buffer, tail drop or longest-queue drop, a TCP-like window per
sensor and a simple loss-recovery cost (SACK retransmission, tail-loss probe, RTO).
"""

import argparse
import heapq
import json
import math
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fjord import adaptive, loadctl

RESULTS = Path(__file__).resolve().parent.parent / "results"
GOODPUT = 0.93
ONE_WAY_MS = 10.0  # the shaped direction, as in the Pi runs
RETURN_MS = 0.5
TAU = 0.63
LOAD_LIMIT = 2
ACCURACY_LIMIT_PP = 0.3
GRID = (1, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32)
DEVICE_KIB = {"z_first": 12.0, "z_refine": 18.5, "z_int2_mse": 16.1, "z_int4_mse": 29.0}  # mean payloads at the device's zlib level


@dataclass(frozen=True)
class Timings:
    prefix_ms: float = 295.0
    encode_ms: float = 3.5
    suffix_ms: float = 15.0
    full_ms: float = 19.0
    jpeg_encode_ms: float = 2.3
    local_ms: float = 561.0
    zlib_ms: float = 5.0
    decode_ms: float = 2.0
    refine_encode_ms: float = 13.7  # sensor, from the pull reply to the refinement being ready to send
    refine_ms: float = 21.0  # hub, one refinement
    hub_idle_ms: float = 0.0  # added to a request the hub starts after being idle for longer than hub_idle_gap_ms
    hub_idle_gap_ms: float = 100.0


@dataclass(frozen=True)
class Policy:
    name: str
    first: str | None = None  # hit column for the first answer
    second: str | None = None
    bytes_first: str | None = None
    bytes_second: str | None = None
    mode: str = "fixed"  # fixed, pull, stream or local
    prefix: bool = True
    compressed: bool = True
    load_control: bool = False


POLICIES = {
    "int2z": Policy("int2z", "hit_int2_mse", None, "z_int2_mse"),
    "int4z": Policy("int4z", "hit_int4_mse", None, "z_int4_mse"),
    "pull": Policy("pull", "hit_first", "hit_refined", "z_first", "z_refine", "pull"),
    "pull-load": Policy("pull-load", "hit_first", "hit_refined", "z_first", "z_refine", "pull", load_control=True),
    "stream": Policy("stream", "hit_first", "hit_refined", "z_first", "z_refine", "stream"),
    "jpeg90": Policy("jpeg90", "hit_jpeg90", None, "z_jpeg90", prefix=False, compressed=False),
    "local": Policy("local", "hit_fp32", mode="local", prefix=False, compressed=False),
}


def load_data(path: Path = RESULTS / "refine-sweep-dev.npz") -> dict:
    z = np.load(path)
    keep = ~z["reserved"]
    return {k: z[k][keep] for k in z.files if k != "reserved"}


def night_timings(name: str = "night", results: Path = RESULTS) -> Timings:
    """Medians from the Pi's logs, at 10 Mbit/s, where nothing is starved."""
    def rows(config):
        out = []
        for p in sorted((results / "runs" / name).glob(f"const_10__{config}__r*.jsonl")):
            out += [r for r in map(json.loads, p.read_text().splitlines()) if not r["warmup"]]
        return out

    def ms(config, key):
        return float(np.median([r[key] for r in rows(config)])) / 1e6

    return Timings(ms("static-int4", "t_prefix_ns"), ms("static-int4", "t_encode_ns"), ms("static-int4", "srv_t_suffix_ns"),
                   ms("base-jpeg90", "srv_t_suffix_ns"), ms("base-jpeg90", "t_encode_ns"), ms("base-local", "t_e2e_ns"),
                   decode_ms=ms("static-int4", "srv_t_decode_ns"))


class Link:
    """Fluid fair sharing. Each sensor sends one segment at a time, in order, at an equal share of the capacity."""

    def __init__(self, mbit: float):
        self.bytes_per_ms = mbit * GOODPUT * 1e3 / 8
        self.queues: dict[int, list] = {}

    def add(self, sensor: int, seg: dict) -> None:
        self.queues.setdefault(sensor, []).append(seg)

    def active(self) -> list[int]:
        return [s for s, q in self.queues.items() if q]

    def next_finish(self) -> float:
        active = self.active()
        if not active:
            return float("inf")
        share = self.bytes_per_ms / len(active)
        return min(self.queues[s][0]["left"] for s in active) / share

    def advance(self, dt: float) -> list[dict]:
        active = self.active()
        if not active:
            return []
        share = self.bytes_per_ms / len(active)
        done = []
        for s in active:
            seg = self.queues[s][0]
            seg["left"] -= share * dt
            if seg["left"] <= 1e-6:
                done.append(self.queues[s].pop(0))
        return done


def simulate(policy: Policy, n: int, mbit: float, period_ms: float, data: dict, t: Timings = Timings(), duration_s: float = 120.0,
             warmup_s: float = 20.0, seed: int = 0, sizes: dict | None = None) -> list[dict]:
    """One run. Returns a record per frame captured after warm-up. sizes overrides the byte columns, for validation."""
    rng = np.random.default_rng(seed)
    horizon = duration_s * 1e3
    images = data["conf_first"].size
    link = Link(mbit)
    events: list = []
    order = 0
    now = 0.0
    hub_free = 0.0
    prefix_free = [0.0] * n
    frames: list[dict] = []
    extra = t.zlib_ms if policy.compressed else 0.0

    def at(when, fn, *args):
        nonlocal order
        order += 1
        heapq.heappush(events, (when, order, fn, args))

    def size(column, i):
        return sizes[column] if sizes and column in sizes else float(data[column][i])

    def to_hub(frame, stage):
        def arrive():
            nonlocal hub_free
            start = max(now, hub_free)
            hub_free = start + (t.full_ms if not policy.prefix else t.suffix_ms + t.decode_ms)
            at(hub_free + RETURN_MS, answered, frame, stage)
        at(now + ONE_WAY_MS, arrive)

    def answered(frame, stage):
        if stage == 1:
            frame["first"] = now
            frame["last"] = now
            if policy.mode == "fixed":
                return
            unsure = frame["conf"] < TAU
            if policy.mode == "pull":
                if unsure and not (policy.load_control and len(link.active()) >= LOAD_LIMIT):
                    frame["refined"] = True
                    at(now + extra, send, frame, policy.bytes_second, 2)
            elif policy.mode == "stream":
                frame["refined"] = unsure
        else:
            frame["last"] = now
            frame["second"] = now

    def send(frame, column, stage):
        seg = dict(left=size(column, frame["image"]), frame=frame, stage=stage)
        frame["bytes"] += seg["left"]
        link.add(frame["sensor"], seg)

    def uplink_done(seg):
        frame = seg["frame"]
        if policy.mode == "stream" and seg["stage"] == 2 and frame["conf"] >= TAU:
            return  # the hub already said stop; these bits go unused
        to_hub(frame, seg["stage"])

    def capture(sensor):
        if now + period_ms < horizon:
            at(now + period_ms, capture, sensor)
        i = int(rng.integers(images))
        frame = dict(sensor=sensor, image=i, t0=now, conf=float(data["conf_first"][i]), first=None, second=None, last=None, refined=False, bytes=0.0)
        if now >= warmup_s * 1e3:
            frames.append(frame)
        if policy.mode == "local":
            start = max(now, prefix_free[sensor])
            prefix_free[sensor] = start + t.local_ms
            at(prefix_free[sensor], answered, frame, 1)
            frame["refined"] = False
            return
        if policy.prefix:
            start = max(now, prefix_free[sensor])
            prefix_free[sensor] = start + t.prefix_ms
            ready = prefix_free[sensor] + t.encode_ms + extra
        else:
            ready = now + t.jpeg_encode_ms
        at(ready, send, frame, policy.bytes_first, 1)
        if policy.mode == "stream":
            at(ready, send, frame, policy.bytes_second, 2)

    for sensor in range(n):
        at(float(rng.uniform(0, period_ms)), capture, sensor)
    while events or link.active():
        wait = link.next_finish()
        next_event = events[0][0] if events else float("inf")
        if now + wait <= next_event:
            finished = link.advance(wait)
            now += wait
            for seg in finished:
                uplink_done(seg)
        else:
            link.advance(next_event - now)
            now = next_event
            _, _, fn, args = heapq.heappop(events)
            fn(*args)
        if now > horizon * 3:
            break
    return frames


def tail(values: np.ndarray, q: float) -> float:
    """A percentile that stays infinite when requests never finished, rather than turning into nan."""
    return float(np.percentile(values, q, method="higher"))


def summarize(frames: list[dict], policy: Policy, data: dict, deadlines=(450.0, 500.0, 550.0)) -> dict:
    first = np.array([(f["first"] - f["t0"]) if f["first"] is not None else np.inf for f in frames])
    last = np.array([(f["last"] - f["t0"]) if f["last"] is not None else np.inf for f in frames])
    idx = np.array([f["image"] for f in frames])
    h1 = data[policy.first][idx].astype(bool)
    refined = np.array([f["refined"] and f["second"] is not None for f in frames])
    h2 = data[policy.second][idx].astype(bool) if policy.second else h1
    final = np.where(refined, h2, h1)
    second = np.array([(f["second"] - f["t0"]) if f["second"] is not None else np.inf for f in frames])
    out = dict(frames=len(frames), p50_first=tail(first, 50), p95_first=tail(first, 95), p95_last=tail(last, 95),
               accuracy=100 * float(final.mean()), refined=100 * float(refined.mean()), kib=float(np.mean([f["bytes"] for f in frames])) / 1024)
    for d in deadlines:
        by_d = np.where(refined & (second <= d), h2, np.where(first <= d, h1, False))
        out[f"a{d:.0f}"] = 100 * float(by_d.mean())
    return out


def one(args):
    name, n, mbit, period, t, seed = args
    return summarize(simulate(POLICIES[name], n, mbit, period, DATA, t, seed=seed), POLICIES[name], DATA)


DATA: dict = {}


def init_worker():
    global DATA
    DATA = load_data()


def capacity(rows: dict[int, dict], deadline: float, key: str = "p95_first", floor: dict[int, float] | None = None) -> int:
    """The largest sensor count with the percentile within the deadline, counting up from one.

    floor optionally gives the lowest acceptable accuracy at each sensor count.
    """
    best = 0
    for n in sorted(rows):
        if rows[n][key] > deadline or (floor and rows[n]["accuracy"] < floor[n]):
            break
        best = n
    return best


def sweep(rates, periods, zlib_costs, sensors, seeds, t: Timings, pool, policies=tuple(POLICIES)) -> list[dict]:
    jobs = [(p, n, r, per, Timings(**{**t.__dict__, "zlib_ms": z}), s, z)
            for p in policies for r in rates for per in periods for z in zlib_costs for n in sensors for s in seeds]
    out = list(pool.map(one, [j[:6] for j in jobs], chunksize=8))
    return [dict(policy=j[0], n=j[1], mbit=j[2], period_ms=j[3], seed=j[5], zlib_ms=j[6], **o) for j, o in zip(jobs, out)]


def validate(t: Timings) -> str:
    """One sensor, raw sizes, against the Pi's measured medians at each rate. The 2-stage row uses tau 0.6's actual logs."""
    data = load_data()
    lines = ["| Rate | Format | Pi median ms | Simulated median ms | Gap |", "|---:|---|---:|---:|---:|"]
    cases = [("static-int4", Policy("int4", "hit_int4_mse", None, "b", compressed=False), 50176), ("static-int2", Policy("int2", "hit_int2_mse", None, "b", compressed=False), 25088)]
    gaps = []
    for rate in (1, 2, 3, 5, 10, 50):
        for config, policy, size in cases:
            rows = []
            for p in sorted((RESULTS / "runs" / "night").glob(f"const_{rate}__{config}__r*.jsonl")):
                rows += [r for r in map(json.loads, p.read_text().splitlines()) if not r["warmup"]]
            real = float(np.median([r["t_e2e_ns"] for r in rows])) / 1e6
            frames = simulate(policy, 1, rate, 2000.0, data, t, duration_s=60, warmup_s=2, sizes={"b": size})
            sim = float(np.median([f["first"] - f["t0"] for f in frames]))
            gaps.append(abs(sim - real) / real)
            lines.append(f"| {rate} | {config} | {real:.0f} | {sim:.0f} | {100 * (sim - real) / real:+.1f}% |")
    lines.append(f"\nLargest gap {100 * max(gaps):.1f}%, median {100 * float(np.median(gaps)):.1f}%.")
    return "\n".join(lines)


def cap_table(rows, deadline, key, limit_pp=None):
    """{policy: [capacity per seed]}. With limit_pp, also no further than that below fixed INT4 on the same images."""
    int4 = {(r["seed"], r["n"]): r["accuracy"] - limit_pp for r in rows if r["policy"] == "int4z"} if limit_pp is not None else None
    out = {}
    for p in {r["policy"] for r in rows}:
        per_seed = {}
        for r in rows:
            if r["policy"] == p:
                per_seed.setdefault(r["seed"], {})[r["n"]] = r
        out[p] = [capacity(v, deadline, key, {n: int4[(s, n)] for n in v} if int4 else None) for s, v in sorted(per_seed.items())]
    return out


def report(rows: list[dict], zlib_rows: list[dict]) -> list[str]:
    order = list(POLICIES)
    lines = ["## Sensors supported", "", "Most sensors with the 95th-percentile first answer within the deadline, median of seeds. In brackets, the same for the last answer.", ""]
    deadlines = (450.0, 500.0, 550.0)
    lines += ["| Link | Frame every | Deadline | " + " | ".join(order) + " |", "|---|---|---|" + "---:|" * len(order)]
    passes = []
    for mbit in sorted({r["mbit"] for r in rows}):
        for per in sorted({r["period_ms"] for r in rows}):
            sub = [r for r in rows if r["mbit"] == mbit and r["period_ms"] == per]
            for d in deadlines:
                first, last = cap_table(sub, d, "p95_first"), cap_table(sub, d, "p95_last")
                cell = lambda p: f"{np.median(first[p]):.0f} ({np.median(last[p]):.0f})"
                lines.append(f"| {mbit} Mbit/s | {per / 1000:g} s | {d:.0f} ms | " + " | ".join(cell(p) for p in order) + " |")
                best_fixed = np.maximum(first["int2z"], first["int4z"])
                limited = cap_table(sub, d, "p95_first", ACCURACY_LIMIT_PP)
                for p in ("pull", "pull-load", "stream"):
                    clear = bool(np.median(limited[p]) >= np.median(best_fixed) + 1 and min(limited[p]) >= max(best_fixed))
                    passes.append(dict(mbit=mbit, per=per, d=d, policy=p, clear=clear))
    lines += ["", "## Accuracy, as sensors are added (5 Mbit/s, one frame a second)", "",
              "| Sensors | Policy | Top-1 % | Correct by 500 ms % | P95 first ms | P95 last ms | KiB | Refined % |", "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for n in (1, 5, 10, 15, 20, 25, 30):
        for p in order:
            s = [r for r in rows if r["mbit"] == 5 and r["period_ms"] == 1000 and r["n"] == n and r["policy"] == p]
            m = lambda k: float(np.median([r[k] for r in s]))
            lines.append(f"| {n} | {p} | {m('accuracy'):.2f} | {m('a500'):.1f} | {m('p95_first'):.0f} | {m('p95_last'):.0f} | {m('kib'):.1f} | {m('refined'):.0f} |")
    lines += ["", "## How slow can zlib get? (5 Mbit/s, one frame a second, 500 ms)", "", "| Each compress | int2z | int4z | pull | pull-load |", "|---:|---:|---:|---:|---:|"]
    for z in sorted({r["zlib_ms"] for r in zlib_rows} | {5.0}):
        src = [r for r in (zlib_rows if z != 5.0 else rows) if r["zlib_ms"] == z and r["mbit"] == 5 and r["period_ms"] == 1000]
        c = cap_table(src, 500.0, "p95_first")
        lines.append(f"| {z:g} ms | " + " | ".join(f"{np.median(c[p]):.0f}" for p in ("int2z", "int4z", "pull", "pull-load")) + " |")
    lines += ["", "## Stage result (simulation only)", "", "Refinement must support clearly more sensors than the better of fixed INT2 and INT4: at least one more at the median, and in every seed at least as many as the best fixed result in any seed, while no more than 0.3 pp below fixed INT4 on the same images. Runs see few images, so that limit is noisy.", ""]
    for p in ("pull", "pull-load", "stream"):
        hits = [x for x in passes if x["policy"] == p]
        wins = [x for x in hits if x["clear"]]
        lines.append(f"- {p}: clearly more in {len(wins)} of {len(hits)} settings" + (": " + ", ".join(f"{x['mbit']} Mbit/s, {x['per'] / 1000:g} s, {x['d']:.0f} ms" for x in wins) if wins else "."))
    return lines


PACED = {
    "int2-mse": Policy("int2-mse", "hit_int2_mse", None, "z_int2_mse"),
    "int2-p999": Policy("int2-p999", "hit_first", None, "z_first"),
    "int4": Policy("int4", "hit_int4_mse", None, "z_int4_mse"),
    "jpeg90": Policy("jpeg90", "hit_jpeg90", None, "z_jpeg90", prefix=False, compressed=False),
    "pull": Policy("pull", "hit_first", "hit_refined", "z_first", "z_refine", "pull"),
    "pull-load": Policy("pull-load", "hit_first", "hit_refined", "z_first", "z_refine", "pull", load_control=True),
}
ADAPTIVE = Policy("adaptive", "hit_int4_mse", "hit_int2_mse", "z_int4_mse", "z_int2_mse", "adaptive")
KIND_COLUMNS = {"int4": ("hit_int4_mse", "z_int4_mse"), "int2-mse": ("hit_int2_mse", "z_int2_mse")}
LINKS = ("fifo", "fair")
DISCIPLINES = LINKS

# Packet model and the shared3 testbed, as measured on the router: 5 Mbit/s HTB on the wire, 10 ms one way.
PAYLOAD_MBIT = 4.767  # TCP payload rate in full segments
MSS = 1448
HEADER_BYTES = 66  # Ethernet, IP and TCP with timestamps
BUFFER_PKTS = 170
RTO_MS = 200.0  # Linux minimum RTO
INITCWND = 10
THETA_MS = 420.0  # frozen 2026-12-06 from the sweep with measured TLP/RTO constants
THETAS = (420.0, 440.0, 460.0, 480.0)
RULE_GRID = (4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32)
SHARED3_GRID = (1,) + RULE_GRID
INT4_EXTRA = (5, 7)
TOLERANCE_PP = 0.5
# Device and hub timings and device payload sizes of the earlier single-Pi prediction (the hub is unchanged).
SHARED3_TIMINGS = Timings(prefix_ms=294.73651, encode_ms=3.448542, suffix_ms=0.544625, full_ms=4.586292, jpeg_encode_ms=2.348854,
                          local_ms=560.957396, zlib_ms=5.0, decode_ms=2.008875, refine_encode_ms=13.7, refine_ms=7.0, hub_idle_ms=14.0,
                          hub_idle_gap_ms=50.0)
SHARED3_KIB = {"z_first": 11.8, "z_refine": 18.3, "z_int2_mse": 16.1, "z_int4_mse": 29.1}


def resize(data: dict, kib: dict[str, float]) -> dict:
    """A copy of the table with each named size column scaled to the given mean, in KiB."""
    return {**data, **{c: data[c] * (k * 1024 / data[c].mean()) for c, k in kib.items()}}


def device_timings(name: str = "night", results: Path = RESULTS) -> Timings:
    """Timings from the device logs when they are there, the defaults otherwise."""
    logs = results / "runs" / name
    if all(any(logs.glob(f"const_10__{c}__r*.jsonl")) for c in ("static-int4", "base-jpeg90", "base-local")):
        return night_timings(name, results)
    return Timings()


def schedule(seed: int, rep: int, sensors: int, blocks: int, images: int, period_ms: float = 1000.0, block_ms: float = 7000.0,
             gap_ms: float = 1000.0) -> dict:
    """Tick times and image indices for one run: a warm-up block (block 0), then `blocks` scored blocks.

    Each block is a gap and then one tick per period, with a phase drawn per sensor per block. Returns `t_ms` and
    `image`, both (sensors, blocks + 1, ticks), and `scored`, (blocks + 1, ticks): false for the warm-up block and for
    the first tick of every block. Each sensor has its own stream, so sensor s is the same for any sensor count above s.
    """
    ticks = int(round((block_ms - gap_ms) / period_ms))
    t = np.empty((sensors, blocks + 1, ticks))
    image = np.empty((sensors, blocks + 1, ticks), np.int64)
    for s in range(sensors):
        rng = np.random.default_rng([seed, rep, s])
        phase = rng.uniform(0, period_ms, blocks + 1)
        image[s] = rng.integers(0, images, (blocks + 1, ticks))
        t[s] = (np.arange(blocks + 1) * block_ms + gap_ms + phase)[:, None] + np.arange(ticks) * period_ms
    scored = np.ones((blocks + 1, ticks), bool)
    scored[0] = False
    scored[:, 0] = False
    return dict(t_ms=t, image=image, scored=scored)


class Channel:
    """The fluid shared link of the paced mode: an equal share for every payload being sent, or whole payloads in order.

    `started` is called when a payload first gets capacity: when it is added under fair sharing, when it reaches the
    head under first-in-first-out.
    """

    def __init__(self, mbit: float, fifo: bool, started=None):
        self.bytes_per_ms = mbit * GOODPUT * 1e3 / 8
        self.fifo = fifo
        self.started = started
        self.segs: list[dict] = []

    def add(self, seg: dict) -> None:
        self.segs.append(seg)
        if self.started and (not self.fifo or len(self.segs) == 1):
            self.started(seg)

    def served(self) -> list[dict]:
        return self.segs[:1] if self.fifo else self.segs

    def next_finish(self) -> float:
        s = self.served()
        return min(x["left"] for x in s) * len(s) / self.bytes_per_ms if s else float("inf")

    def advance(self, dt: float) -> list[dict]:
        s = self.served()
        if not s or dt <= 0:
            return []
        share = self.bytes_per_ms / len(s) * dt
        for x in s:
            x["left"] -= share
        done = [x for x in s if x["left"] <= 1e-6]
        if done:
            self.segs = [x for x in self.segs if x["left"] > 1e-6]
            if self.fifo and self.segs and self.started:
                self.started(self.segs[0])
        return done


def tx_ms(payload: float, mbit: float = PAYLOAD_MBIT, mss: int = MSS, header: int = HEADER_BYTES) -> float:
    """Time on the wire of one packet with `payload` bytes, when full segments carry `mbit` of payload."""
    return (payload + header) / (mbit * 1e3 / 8 * (mss + header) / mss)


def default_tlp_ms(one_way_ms: float = ONE_WAY_MS, mbit: float = PAYLOAD_MBIT, mss: int = MSS, header: int = HEADER_BYTES) -> float:
    """Tail-loss probe timeout, 2 x SRTT (RFC 8985), with SRTT the unloaded round trip: twice the one-way delay plus one
    full packet's serialization."""
    return 2.0 * (2.0 * one_way_ms + tx_ms(mss, mbit, mss, header))


class PacketLink:
    """Packet-level bottleneck of the paced mode, driven by the caller's event queue.

    A payload is cut into segments of at most `mss` bytes. Each sensor (flow) sends with a window that restarts at
    `initcwnd` after an idle period longer than the RTO, grows by one segment per ACK (slow start) and halves at each
    recovery. Packets wait in one buffer of `buffer_pkts` (the packet being serialized is not counted):

    - "fifo": one queue; a packet arriving at a full buffer is dropped;
    - "fair": one queue per flow, served round robin one packet at a time; when the buffer overflows the last packet of
      the longest flow queue is dropped (on a tie, the arriving packet's flow).

    The link serializes at the wire rate (payload plus `header` bytes per packet). ACKs return one way plus
    `return_ms` after a packet leaves. Recovery: a lost packet followed by a delivered one of the same payload is
    retransmitted when that packet's ACK (a SACK) arrives, about one round trip plus the queue later. Lost packets with
    nothing delivered after them wait for the timer, re-armed at every send and ACK: `tlp_ms` for the payload's first
    recovery, `rto_ms` once it has already recovered once. Retransmissions are not limited by the window.

    `started(seg)` is called when a payload's first packet starts serialization, `finished(seg)` when its last packet
    has left the link.
    """

    def __init__(self, at, clock, mbit: float = PAYLOAD_MBIT, discipline: str = "fifo", buffer_pkts: int = BUFFER_PKTS,
                 started=None, finished=None, mss: int = MSS, header: int = HEADER_BYTES, one_way_ms: float = ONE_WAY_MS,
                 return_ms: float = RETURN_MS, tlp_ms: float | None = None, rto_ms: float = RTO_MS, initcwnd: int = INITCWND):
        if discipline not in DISCIPLINES:
            raise ValueError(f"discipline must be one of {DISCIPLINES}")
        self.at, self.clock, self.started, self.finished = at, clock, started, finished
        self.mbit, self.mss, self.header = mbit, mss, header
        self.fair, self.buffer = discipline == "fair", buffer_pkts
        self.ack_ms = one_way_ms + return_ms
        self.tlp_ms = default_tlp_ms(one_way_ms, mbit, mss, header) if tlp_ms is None else tlp_ms
        self.rto_ms, self.initcwnd = rto_ms, initcwnd
        self.fifo: deque = deque()
        self.flows: dict = {}
        self.rr: deque = deque()
        self.queued = 0
        self.busy = False
        self.cwnd: dict = {}
        self.ssthresh: dict = {}
        self.idle_since: dict = {}
        self.stats = dict(packets=0, drops=0, sack=0, tlp=0, rto=0)

    def add(self, seg: dict, flow) -> None:
        """Start sending a payload of seg["left"] bytes for `flow` (one payload per flow at a time)."""
        now = self.clock()
        size = max(1, int(math.ceil(seg["left"])))
        n = -(-size // self.mss)
        sizes = [self.mss] * (n - 1) + [size - self.mss * (n - 1)]
        seg["pk"] = dict(flow=flow, sizes=sizes, next=0, got=[False] * n, delivered=0, inflight=0, lost=[], retx=deque(),
                         episodes=0, gen=0, started=False, done=False, drops=0, recoveries=[])
        if flow not in self.cwnd or now - self.idle_since.get(flow, now) > self.rto_ms:
            self.cwnd[flow], self.ssthresh[flow] = float(self.initcwnd), float("inf")
        self._push(seg)

    def _push(self, seg: dict) -> None:
        st = seg["pk"]
        while st["retx"] or (st["next"] < len(st["sizes"]) and st["inflight"] < int(self.cwnd[st["flow"]])):
            if st["retx"]:
                i = st["retx"].popleft()
            else:
                i, st["next"] = st["next"], st["next"] + 1
            st["inflight"] += 1
            self._enqueue(seg, i)
        self._arm(seg)

    def _enqueue(self, seg: dict, i: int) -> None:
        self.stats["packets"] += 1
        if not self.busy and not self.queued:
            self._start(seg, i)
        elif not self.fair:
            if self.queued >= self.buffer:
                self._drop(seg, i)
            else:
                self.fifo.append((seg, i))
                self.queued += 1
        else:
            flow = seg["pk"]["flow"]
            q = self.flows.setdefault(flow, deque())
            if not q:
                self.rr.append(flow)
            q.append((seg, i))
            self.queued += 1
            if self.queued > self.buffer:
                longest = max(self.flows, key=lambda f: (len(self.flows[f]), f == flow))
                victim = self.flows[longest].pop()
                self.queued -= 1
                if not self.flows[longest]:
                    self.rr.remove(longest)
                self._drop(*victim)

    def _drop(self, seg: dict, i: int) -> None:
        self.stats["drops"] += 1
        seg["pk"]["drops"] += 1
        seg["pk"]["lost"].append(i)

    def _start(self, seg: dict, i: int) -> None:
        self.busy = True
        if not seg["pk"]["started"]:
            seg["pk"]["started"] = True
            if self.started:
                self.started(seg)
        self.at(self.clock() + tx_ms(seg["pk"]["sizes"][i], self.mbit, self.mss, self.header), self._sent, seg, i)

    def _sent(self, seg: dict, i: int) -> None:
        self.busy = False
        st = seg["pk"]
        if not st["got"][i]:
            st["got"][i] = True
            st["delivered"] += 1
        self.at(self.clock() + self.ack_ms, self._ack, seg, i)
        if st["delivered"] == len(st["sizes"]) and not st["done"]:
            st["done"] = True
            self.idle_since[st["flow"]] = self.clock()
            if self.finished:
                self.finished(seg)
        self._serve()

    def _serve(self) -> None:
        if self.busy or not self.queued:
            return
        if self.fair:
            flow = self.rr.popleft()
            seg, i = self.flows[flow].popleft()
            if self.flows[flow]:
                self.rr.append(flow)
        else:
            seg, i = self.fifo.popleft()
        self.queued -= 1
        self._start(seg, i)

    def _ack(self, seg: dict, i: int) -> None:
        st, flow = seg["pk"], seg["pk"]["flow"]
        st["inflight"] -= 1
        self.cwnd[flow] += 1.0 if self.cwnd[flow] < self.ssthresh[flow] else 1.0 / self.cwnd[flow]
        if st["done"]:
            return
        holes = [j for j in st["lost"] if j < i]
        if holes:
            st["lost"] = [j for j in st["lost"] if j > i]
            self._recover(seg, holes, "sack")
        self._push(seg)

    def _recover(self, seg: dict, lost: list[int], kind: str) -> None:
        st, flow = seg["pk"], seg["pk"]["flow"]
        st["episodes"] += 1
        st["recoveries"].append(kind)
        self.stats[kind] += 1
        st["inflight"] -= len(lost)
        st["retx"].extend(sorted(lost))
        self.ssthresh[flow] = max(2.0, self.cwnd[flow] / 2)
        self.cwnd[flow] = self.ssthresh[flow]

    def _arm(self, seg: dict) -> None:
        st = seg["pk"]
        if st["done"] or st["inflight"] <= 0:
            return
        st["gen"] += 1
        self.at(self.clock() + (self.tlp_ms if st["episodes"] == 0 else self.rto_ms), self._timer, seg, st["gen"])

    def _timer(self, seg: dict, gen: int) -> None:
        st = seg["pk"]
        if gen != st["gen"] or st["done"]:
            return
        if st["lost"]:
            lost, st["lost"] = st["lost"], []
            self._recover(seg, lost, "tlp" if st["episodes"] == 0 else "rto")
            self._push(seg)
        else:
            self._arm(seg)


def paced(policy: Policy, n: int, mbit: float, data: dict, t: Timings = Timings(), seed: int = 0, rep: int = 0, blocks: int = 16,
          link: str = "fifo", period_ms: float = 1000.0, block_ms: float = 7000.0, gap_ms: float = 1000.0, base: float = TAU,
          discipline: str | None = None, buffer_pkts: int = BUFFER_PKTS, tlp_ms: float | None = None, rto_ms: float = RTO_MS,
          mss: int = MSS, theta_ms: float = THETA_MS) -> dict:
    """One paced run: one frame in flight per sensor, ticks from `schedule`, hub states as in `loadctl`.

    With `discipline` None the link is the fluid `Channel` named by `link` and `mbit` is the nominal rate (times
    GOODPUT). With `discipline` "fifo" or "fair" it is a `PacketLink` with `buffer_pkts`, `tlp_ms`, `rto_ms` and `mss`,
    and `mbit` is the payload rate. The adaptive policy picks INT4 or INT2 (MSE) per frame with `adaptive.choose` at
    `theta_ms`, from the sensor's previous frame; a frame during which a tick was dropped marks the next as failed.

    Returns `frames`, a record per tick (times in ms from the tick, None when there was no such answer), and over the
    scored blocks `hub_busy`, the share of time the hub was computing, and `load_average`, the time-mean of the hub's
    load average. The packet link adds `link_stats` (packets, drops and recoveries by kind) and per-frame `lost` and
    `recoveries`; the adaptive policy adds `kind_sent` per frame.
    """
    sch = schedule(seed, rep, n, blocks, data["conf_first"].size, period_ms, block_ms, gap_ms)
    lo, hi = block_ms, (blocks + 1) * block_ms
    mon = loadctl.Monitor()
    mon.advance(0.0)
    events: list = []
    order = 0
    now = 0.0
    hub_free = 0.0
    hub_busy = 0.0
    load_area = 0.0
    busy = [False] * n
    skipped = [False] * n  # a tick was dropped while this sensor's frame was in flight
    last: list[adaptive.Last | None] = [None] * n
    frames: list[dict] = []
    pre = t.prefix_ms + t.encode_ms + (t.zlib_ms if policy.compressed else 0.0) if policy.prefix else t.jpeg_encode_ms
    first_ms = t.suffix_ms + t.decode_ms if policy.prefix else t.full_ms
    packets = discipline is not None

    def at(when, fn, *args):
        nonlocal order
        order += 1
        heapq.heappush(events, (when, order, fn, args))

    def watch(when):
        """Add the load average's exact integral from the monitor's time to `when`, inside the scored blocks."""
        nonlocal load_area
        a, b = max(mon.t * 1e3, lo), min(when, hi)
        if b > a:
            start = mon.busy + (mon.average - mon.busy) * math.exp(-(a / 1e3 - mon.t) / mon.tc)
            load_area += mon.busy * (b - a) + (start - mon.busy) * mon.tc * 1e3 * (1.0 - math.exp(-(b - a) / 1e3 / mon.tc))

    def state(sensor, value):
        watch(now)
        mon.set(sensor, value, now / 1e3)

    def tick(s, b, k):
        f = dict(policy=policy.name, n=n, sensor=s, rep=rep, block=b, tick=k, scored=bool(sch["scored"][b, k]),
                 image=int(sch["image"][s, b, k]), dropped=busy[s], t_first_ms=None, t_refined_ms=None, pulled=False, declined=False)
        if policy.mode == "adaptive":
            f["kind_sent"] = None
        if packets:
            f["lost"], f["recoveries"] = 0, []
        frames.append(f)
        if busy[s]:
            skipped[s] = True
            return
        busy[s] = True
        column = policy.bytes_first
        if policy.mode == "adaptive":
            f["kind_sent"] = adaptive.choose(last[s], theta_ms, float(data["z_int4_mse"][f["image"]]))
            column = KIND_COLUMNS[f["kind_sent"]][1]
        at(now + pre, send, f, now, 1, column)

    def send(f, t0, stage, column):
        seg = dict(left=float(data[column][f["image"]]), f=f, t0=t0, stage=stage, sent=now)
        seg["bytes"] = seg["left"]
        if packets:
            channel.add(seg, f["sensor"])
        else:
            channel.add(seg)

    def started(seg):
        at(now + ONE_WAY_MS, state, seg["f"]["sensor"], loadctl.ARRIVING)

    def finished(seg):
        if packets:
            seg["f"]["lost"] += seg["pk"]["drops"]
            seg["f"]["recoveries"] += seg["pk"]["recoveries"]
        at(now + ONE_WAY_MS, arrive, seg)

    def arrive(seg):
        nonlocal hub_free, hub_busy
        state(seg["f"]["sensor"], loadctl.QUEUED)
        start = max(now, hub_free)
        service = (first_ms if seg["stage"] == 1 else t.refine_ms) + (t.hub_idle_ms if start - hub_free > t.hub_idle_gap_ms else 0.0)
        hub_free = start + service
        hub_busy += max(0.0, min(hub_free, hi) - max(start, lo))
        at(hub_free, done, seg)

    def done(seg):
        pull = False
        if seg["stage"] == 1 and policy.mode == "pull":
            watch(now)
            pull = mon.decide(float(data["conf_first"][seg["f"]["image"]]), base, now / 1e3, policy.load_control)[0]
        state(seg["f"]["sensor"], loadctl.PULLED if pull else loadctl.IDLE)
        at(now + RETURN_MS, answered, seg, pull)

    def free(s):
        busy[s] = False

    def answered(seg, pull):
        f, age = seg["f"], now - seg["t0"]
        s = f["sensor"]
        if seg["stage"] == 2:
            f["t_refined_ms"] = age
            free(s)
            return
        f["t_first_ms"] = age
        f["pulled"] = pull
        if policy.mode == "adaptive":
            last[s] = adaptive.Last(age, now - seg["sent"], int(seg["bytes"]), skipped[s])
            skipped[s] = False
        if pull and policy.load_control and loadctl.declines(age):
            f["declined"] = True
            at(now + ONE_WAY_MS, state, s, loadctl.IDLE)
        elif pull:
            at(now + t.refine_encode_ms, send, f, seg["t0"], 2, policy.bytes_second)
            return
        free(s)

    if packets:
        channel = PacketLink(at, lambda: now, mbit, discipline, buffer_pkts, started, finished, mss, tlp_ms=tlp_ms, rto_ms=rto_ms)
    elif link in LINKS:
        channel = Channel(mbit, link == "fifo", started)
    else:
        raise ValueError(f"link must be one of {LINKS}")
    for s, b, k in np.ndindex(sch["t_ms"].shape):
        at(float(sch["t_ms"][s, b, k]), tick, s, b, k)
    if packets:
        while events:
            now, _, fn, args = heapq.heappop(events)
            fn(*args)
    else:
        while events or channel.segs:
            wait = channel.next_finish()
            next_event = events[0][0] if events else float("inf")
            if now + wait <= next_event:
                now += wait
                for seg in channel.advance(wait):
                    finished(seg)
            else:
                channel.advance(next_event - now)
                now = next_event
                _, _, fn, args = heapq.heappop(events)
                fn(*args)
    watch(hi)
    out = dict(frames=frames, hub_busy=hub_busy / (hi - lo), load_average=load_area / (hi - lo))
    if packets:
        out["link_stats"] = dict(channel.stats)
    return out


def groups(conf: np.ndarray, base: float = TAU, low: float = loadctl.LOW_THRESHOLD) -> np.ndarray:
    """Confidence group of each image: 0 at least `base`, 1 from `low` to `base`, 2 below `low`."""
    return np.where(conf >= base, 0, np.where(conf >= low, 1, 2))


def shares(frames: list[dict], data: dict, deadline: float = 500.0, base: float = TAU, low: float = loadctl.LOW_THRESHOLD) -> dict:
    """Timing-only summary of scored frames, from which any accuracy table gives the plug-in estimate: per confidence
    group, the share of frames and the shares with a first and with a refined answer by the deadline; the overall
    on-time share; and, for the adaptive policy, the share of frames by kind sent and on time."""
    scored = [f for f in frames if f["scored"]]
    first = np.array([f["t_first_ms"] is not None and f["t_first_ms"] <= deadline for f in scored])
    refined = np.array([f["t_refined_ms"] is not None and f["t_refined_ms"] <= deadline for f in scored])
    g = groups(data["conf_first"][[f["image"] for f in scored]], base, low)
    out = dict(frames=len(scored), on_time=float(first.mean()) if scored else float("nan"),
               group=[float((g == k).mean()) for k in range(3)],
               first=[float(first[g == k].mean()) if (g == k).any() else None for k in range(3)],
               refined=[float(refined[g == k].mean()) if (g == k).any() else None for k in range(3)])
    if scored and "kind_sent" in scored[0]:
        out["kinds"] = {k: float(np.mean([f["kind_sent"] == k and ok for f, ok in zip(scored, first)])) for k in KIND_COLUMNS}
    return out


def score(frames: list[dict], policy: Policy, data: dict, deadline: float = 500.0, low: float = loadctl.LOW_THRESHOLD, base: float = TAU) -> float:
    """Plug-in share of scored frames with a correct answer in hand by the deadline, in percent.

    Timing comes from the frames and accuracy from the whole table. A fixed policy is its accuracy times the share
    answered in time. The adaptive policy scores each frame on time at the accuracy of the kind it sent. A pull policy
    is summed over three groups of first-stage confidence (at least `base`, `low` to `base`, below `low`), each weighted
    by its share of the table: the frames whose first answer is the one in hand count at the group's first-stage
    accuracy and those refined in time at its refined accuracy. Dropped frames miss.
    """
    scored = [f for f in frames if f["scored"]]
    if not scored:
        return float("nan")
    first = np.array([f["t_first_ms"] is not None and f["t_first_ms"] <= deadline for f in scored])
    if policy.mode == "adaptive":
        acc = {k: float(np.mean(data[c])) for k, (c, _) in KIND_COLUMNS.items()}
        return 100 * float(np.mean([acc[f["kind_sent"]] if ok else 0.0 for f, ok in zip(scored, first)]))
    if policy.mode != "pull":
        return 100 * float(np.mean(data[policy.first])) * float(first.mean())
    refined = np.array([f["t_refined_ms"] is not None and f["t_refined_ms"] <= deadline for f in scored])
    table, mine = groups(data["conf_first"], base, low), groups(data["conf_first"][[f["image"] for f in scored]], base, low)
    total = 0.0
    for g in range(3):
        m, rows = mine == g, table == g
        if m.any() and rows.any():
            a1, a2 = float(np.mean(data[policy.first][rows])), float(np.mean(data[policy.second][rows]))
            total += rows.mean() * ((first[m].mean() - refined[m].mean()) * a1 + refined[m].mean() * a2)
    return 100 * float(total)


def isotonic(y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Weighted least-squares non-decreasing fit (pool adjacent violators)."""
    y = np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    blocks: list[list[float]] = []  # [mean, weight, count]
    for v, wt in zip(y, w):
        blocks.append([v, wt, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, w2, c2 = blocks.pop()
            m1, w1, c1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    return np.concatenate([np.full(c, m) for m, _, c in blocks]) if blocks else y


def capacity_of(ns, a_pp, ref_pp: float, tol_pp: float = TOLERANCE_PP, weights=None) -> float:
    """Sensor count where the deficit against the reference (ref - A, pp) crosses the tolerance, after weighted isotonic
    smoothing over N, with linear interpolation between grid points. 0 when over at the smallest N, inf when never."""
    ns = np.asarray(ns, float)
    d = isotonic(ref_pp - np.asarray(a_pp, float), weights if weights is not None else ns)
    if d[0] > tol_pp:
        return 0.0
    over = np.nonzero(d > tol_pp)[0]
    if not over.size:
        return float("inf")
    j = int(over[0])
    return float(ns[j - 1] + (tol_pp - d[j - 1]) * (ns[j] - ns[j - 1]) / (d[j] - d[j - 1]))


def init_paced(kib: dict[str, float]):
    global DATA
    DATA = resize(load_data(), kib)


def paced_one(args) -> dict:
    """All repetitions of one cell, pooled: scores at three deadlines and the per-run means. The last argument, if
    present, holds keyword options for `paced` (packet model, adaptive theta)."""
    link, name, n, mbit, seed, reps, blocks, t, *rest = args
    opts = rest[0] if rest else {}
    policy = ADAPTIVE if name == "adaptive" else PACED[name]
    runs = [paced(policy, n, mbit, DATA, t, seed, rep, blocks, link if not opts else "fifo", **opts) for rep in range(reps)]
    frames = [f for r in runs for f in r["frames"] if f["scored"]]
    share = lambda key: 100 * float(np.mean([f[key] for f in frames]))
    out = {f"a{d:.0f}": score(frames, policy, DATA, d) for d in (450.0, 500.0, 550.0)}
    row = dict(link=link, policy=name, n=n, seed=seed, **out, dropped=share("dropped"), pulled=share("pulled"), declined=share("declined"),
               hub_busy=100 * float(np.mean([r["hub_busy"] for r in runs])), load_average=float(np.mean([r["load_average"] for r in runs])))
    if opts:
        row["lost_pkts"] = float(np.mean([f["lost"] for f in frames]))
        for kind in ("sack", "tlp", "rto"):
            row[kind] = 100 * float(np.mean([kind in f["recoveries"] for f in frames]))
        row["shares"] = shares(frames, DATA)
        if name == "adaptive":
            row["int4_sent"] = 100 * float(np.mean([f["kind_sent"] == "int4" for f in frames if f["kind_sent"]] or [0.0]))
    return row


def average(cells: list[dict]) -> dict:
    """Mean of seed rows; nested share summaries are averaged element-wise (None where a group had no frames)."""
    def mean(values):
        values = [v for v in values if v is not None]
        if not values:
            return None
        if isinstance(values[0], dict):
            return {k: mean([v.get(k) for v in values]) for k in values[0]}
        if isinstance(values[0], list):
            return [mean([v[i] for v in values]) for i in range(len(values[0]))]
        return float(np.mean(values))
    keys = [k for k in cells[0] if k not in ("link", "policy", "n", "seed")]
    return {k: mean([c.get(k) for c in cells]) for k in keys}


def predict_fluid(seeds: int = 5, links=LINKS, workers: int = 6, sensors=GRID, mbit: float = 5.0, reps: int = 3, blocks: int = 16,
                  t: Timings | None = None, kib: dict[str, float] = DEVICE_KIB, out: Path | None = RESULTS) -> dict:
    """The earlier fluid paced grid for every fixed and pull policy. Writes shared-link-prediction.json and .md into `out`."""
    t = t or device_timings()
    jobs = [(link, p, n, mbit, s, reps, blocks, t) for link in links for p in PACED for n in sensors for s in range(seeds)]
    with ProcessPoolExecutor(workers, initializer=init_paced, initargs=(kib,)) as pool:
        cells = list(pool.map(paced_one, jobs, chunksize=4))
    rows = [dict(link=link, policy=p, n=n, **average([x for x in cells if (x["link"], x["policy"], x["n"]) == (link, p, n)]))
            for link in links for p in PACED for n in sensors]
    result = dict(mbit=mbit, seeds=seeds, reps=reps, blocks=blocks, sensors=list(sensors), links=list(links), timings=t.__dict__, kib=kib,
                  rows=rows)
    if out is not None:
        (out / "shared-link-prediction.json").write_text(json.dumps(result, indent=1))
        (out / "shared-link-prediction.md").write_text("\n".join(prediction_report(result)) + "\n")
    return result


def cells_for(policies, sensors=SHARED3_GRID, extra=INT4_EXTRA) -> list[tuple[str, int]]:
    """(policy, N) cells of the shared3 grid: every policy at `sensors`, INT4 also at `extra`."""
    return [(p, n) for p in policies for n in sorted(set(sensors) | (set(extra) if p == "int4" else set()))]


def run_grid(cells, disciplines, seeds: int, reps: int, blocks: int, workers: int, opts: dict, mbit: float, t: Timings,
             kib: dict[str, float], theta: dict | None = None) -> list[dict]:
    """Packet-model rows, averaged over seeds, for each discipline and (policy, N) cell. theta maps a tag to an adaptive
    theta; adaptive cells are then run once per tag and the row carries `theta_ms`."""
    jobs = []
    for disc in disciplines:
        for p, n in cells:
            for th in (theta or {None: opts.get("theta_ms", THETA_MS)}).items() if p == "adaptive" else [(None, None)]:
                o = {**opts, "discipline": disc} | ({"theta_ms": th[1]} if th[1] is not None else {})
                jobs += [((disc, p, n, th[1]), (disc, p, n, mbit, s, reps, blocks, t, o)) for s in range(seeds)]
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=init_paced, initargs=(kib,)) as pool:
            out = list(pool.map(paced_one, [j for _, j in jobs], chunksize=2))
    else:
        init_paced(kib)
        out = [paced_one(j) for _, j in jobs]
    by: dict = {}
    for (key, _), row in zip(jobs, out):
        by.setdefault(key, []).append(row)
    return [dict(discipline=k[0], policy=k[1], n=k[2], **({"theta_ms": k[3]} if k[3] is not None else {}), **average(v))
            for k, v in by.items()]


def capacities(rows: list[dict], ref_pp: float, tol_pp: float = TOLERANCE_PP) -> dict:
    """{discipline: {policy: capacity}} over the rule grid (and INT4's extra points), from a500."""
    out: dict = {}
    for r in rows:
        out.setdefault(r["discipline"], {}).setdefault(r["policy"], {})[r["n"]] = r["a500"]
    return {d: {p: capacity_of(sorted(c := {n: a for n, a in v.items() if n >= RULE_GRID[0]}), [c[n] for n in sorted(c)], ref_pp, tol_pp)
                for p, v in pol.items()} for d, pol in out.items()}


def predict(seeds: int = 16, disciplines=DISCIPLINES, workers: int = 6, mbit: float = PAYLOAD_MBIT, reps: int = 3, blocks: int = 16,
            buffer_pkts: int = BUFFER_PKTS, tlp_ms: float | None = None, rto_ms: float = RTO_MS, theta_ms: float = THETA_MS,
            t: Timings = SHARED3_TIMINGS, kib: dict[str, float] = SHARED3_KIB, sensors=SHARED3_GRID, out: Path | None = RESULTS) -> dict:
    """The shared3 prediction: packet model, both disciplines, every policy including adaptive at `theta_ms`, the grid
    plus INT4 at 5 and 7. Writes shared3-prediction.json and .md into `out`."""
    opts = dict(buffer_pkts=buffer_pkts, tlp_ms=tlp_ms, rto_ms=rto_ms, theta_ms=theta_ms)
    rows = run_grid(cells_for(list(PACED) + ["adaptive"], sensors), disciplines, seeds, reps, blocks, workers, opts, mbit, t, kib)
    ref = 100 * float(np.mean(load_data()["hit_int4_mse"]))
    result = dict(model="packet", mbit_payload=mbit, buffer_pkts=buffer_pkts, tlp_ms=tlp_ms if tlp_ms is not None else default_tlp_ms(mbit=mbit),
                  rto_ms=rto_ms, mss=MSS, one_way_ms=ONE_WAY_MS, theta_ms=theta_ms, seeds=seeds, reps=reps, blocks=blocks,
                  disciplines=list(disciplines), sensors=sorted(set(sensors) | set(INT4_EXTRA)), timings=t.__dict__, kib=kib,
                  reference_pp=ref, capacity={tol: capacities(rows, ref, tol) for tol in (TOLERANCE_PP - 0.2, TOLERANCE_PP, TOLERANCE_PP + 0.2)},
                  rows=rows)
    if out is not None:
        (out / "shared3-prediction.json").write_text(json.dumps(result, indent=1, default=str))
        (out / "shared3-prediction.md").write_text("\n".join(shared3_report(result)) + "\n")
    return result


def theta_sweep(thetas=THETAS, seeds: int = 16, disciplines=DISCIPLINES, workers: int = 6, mbit: float = PAYLOAD_MBIT, reps: int = 3,
                blocks: int = 16, buffer_pkts: int = BUFFER_PKTS, tlp_ms: float | None = None, rto_ms: float = RTO_MS,
                t: Timings = SHARED3_TIMINGS, kib: dict[str, float] = SHARED3_KIB, sensors=RULE_GRID, out: Path | None = RESULTS) -> dict:
    """A(adaptive) per N for each theta, both disciplines. The chosen theta maximises C(adaptive), the capacity the rules
    use (deficit against offline INT4 crossing TOLERANCE_PP), averaged over the disciplines; ties (to 0.01) go to the
    larger mean A. Mean A alone is not the criterion: it is maximised by a theta so low that adaptive never sends INT4
    and collapses into fixed INT2-MSE. Writes shared3-theta.json and .md into `out`."""
    opts = dict(buffer_pkts=buffer_pkts, tlp_ms=tlp_ms, rto_ms=rto_ms)
    rows = run_grid(cells_for(["adaptive"], sensors, ()), disciplines, seeds, reps, blocks, workers, opts, mbit, t, kib,
                    theta={th: th for th in thetas})
    mean = {th: float(np.mean([r["a500"] for r in rows if r["theta_ms"] == th])) for th in thetas}
    ref = 100 * float(np.mean(load_data()["hit_int4_mse"]))
    cap = {th: {d: c["adaptive"] for d, c in capacities([r for r in rows if r["theta_ms"] == th], ref).items()} for th in thetas}
    mean_cap = {th: float(np.mean(list(cap[th].values()))) for th in thetas}
    best = max(thetas, key=lambda th: (round(mean_cap[th], 2), round(mean[th], 3), th))
    result = dict(thetas=list(thetas), mean_a500=mean, capacity=cap, mean_capacity=mean_cap, reference_pp=ref, best_theta_ms=best, seeds=seeds, reps=reps, blocks=blocks, buffer_pkts=buffer_pkts,
                  tlp_ms=tlp_ms if tlp_ms is not None else default_tlp_ms(mbit=mbit), rto_ms=rto_ms, disciplines=list(disciplines),
                  sensors=list(sensors), rows=rows)
    if out is not None:
        (out / "shared3-theta.json").write_text(json.dumps(result, indent=1, default=str))
        (out / "shared3-theta.md").write_text("\n".join(theta_report(result)) + "\n")
    return result


def theta_report(result: dict) -> list[str]:
    thetas, cell = result["thetas"], {(r["discipline"], r["theta_ms"], r["n"]): r for r in result["rows"]}
    lines = ["# Adaptive theta sweep (simulator, packet model)", "",
             f"Buffer {result['buffer_pkts']} packets, TLP {result['tlp_ms']:.1f} ms, RTO {result['rto_ms']:.0f} ms; "
             f"{result['reps']} repetitions of {result['blocks']} blocks, mean of {result['seeds']} seeds.", ""]
    for disc in result["disciplines"]:
        lines += [f"## {disc}", "", "Correct by 500 ms, % (INT4 share of sent frames in brackets).", "",
                  "| Sensors | " + " | ".join(f"theta {th:g}" for th in thetas) + " |", "|---:|" + "---:|" * len(thetas)]
        lines += [f"| {n} | " + " | ".join(f"{cell[disc, th, n]['a500']:.2f} ({cell[disc, th, n].get('int4_sent') or 0:.0f})" for th in thetas) + " |"
                  for n in result["sensors"]]
        lines += ["", "Mean over the grid: " + ", ".join(
            f"{th:g}: {np.mean([cell[disc, th, n]['a500'] for n in result['sensors']]):.3f}" for th in thetas), ""]
    lines += [f"Mean over the grid and both disciplines: " + ", ".join(f"{th:g}: {result['mean_a500'][th]:.3f}" for th in thetas), "",
              ""]
    if "mean_capacity" in result:
        lines += [f"Capacity of adaptive at {TOLERANCE_PP:g} pp against offline INT4 ({result['reference_pp']:.2f}%): " + ", ".join(
            f"{th:g}: " + " / ".join(f"{result['capacity'][th][d]:.2f}" for d in result["disciplines"]) +
            f" (mean {result['mean_capacity'][th]:.2f})" for th in thetas), ""]
    lines += [f"**Chosen theta: {result['best_theta_ms']:g} ms** (largest mean capacity over the disciplines; ties go to the "
              "larger mean A). A low theta that never sends INT4 maximises mean A but is fixed INT2-MSE, not an adaptive baseline."]
    return lines


def shared3_report(result: dict) -> list[str]:
    cell = {(r["discipline"], r["policy"], r["n"]): r for r in result["rows"]}
    names = list(PACED) + ["adaptive"]
    lines = ["# Shared3 prediction (simulator, packet model)", "",
             f"{result['mbit_payload']:g} Mbit/s payload ({MSS} B segments, {HEADER_BYTES} B headers), {result['one_way_ms']:g} ms one way, "
             f"buffer {result['buffer_pkts']} packets, TLP {result['tlp_ms']:.1f} ms, RTO {result['rto_ms']:.0f} ms, adaptive theta "
             f"{result['theta_ms']:g} ms. {result['reps']} repetitions of {result['blocks']} scored blocks, mean of {result['seeds']} seeds.",
             "", f"Timings: {result['timings']}", "", f"Mean payload sizes, KiB: {result['kib']}", "",
             f"Offline INT4 accuracy (reference): {result['reference_pp']:.2f}%. Accuracy comes from the dev tables; the test "
             "tables may shift every policy's offline accuracy, so capacities are also given at tolerances 0.2 pp either side."]
    for disc in result["disciplines"]:
        lines += ["", f"## {disc}", "", "Correct by 500 ms, %.", "", "| Sensors | " + " | ".join(names) + " |", "|---:|" + "---:|" * len(names)]
        for n in result["sensors"]:
            lines.append(f"| {n} | " + " | ".join(f"{cell[disc, p, n]['a500']:.2f}" if (disc, p, n) in cell else "" for p in names) + " |")
        lines += ["", "Capacity (deficit against offline INT4 crosses the tolerance), by tolerance in pp.", "",
                  "| Tolerance | " + " | ".join(names) + " |", "|---:|" + "---:|" * len(names)]
        for tol, caps in result["capacity"].items():
            lines.append(f"| {float(tol):.1f} | " + " | ".join(f"{caps[disc].get(p, float('nan')):.1f}" for p in names) + " |")
        lines += ["", "Link and hub: lost packets per frame, frames with a tail-loss probe / RTO, %, pull-load's load average, "
                  "adaptive's INT4 share.", "", "| Sensors | Lost/frame int4 | TLP % int4 | RTO % int4 | Lost/frame pull-load | "
                  "Load avg pull-load | INT4 sent % adaptive |", "|---:|---:|---:|---:|---:|---:|---:|"]
        for n in result["sensors"]:
            i4, pl, ad = cell.get((disc, "int4", n)), cell.get((disc, "pull-load", n)), cell.get((disc, "adaptive", n))
            if not (i4 and pl and ad):
                continue
            lines.append(f"| {n} | {i4['lost_pkts']:.2f} | {i4['tlp']:.1f} | {i4['rto']:.1f} | {pl['lost_pkts']:.2f} | {pl['load_average']:.2f} | "
                         f"{ad.get('int4_sent') or 0:.0f} |")
    return lines


def prediction_report(result: dict) -> list[str]:
    names = list(PACED)
    cell = {(r["link"], r["policy"], r["n"]): r for r in result["rows"]}
    lines = ["# Shared-link prediction, paced mode", "",
             f"{result['mbit']:g} Mbit/s, one frame a second per sensor, one frame in flight, {result['reps']} repetitions of "
             f"{result['blocks']} scored blocks, mean of {result['seeds']} seeds.", "", f"Timings: {result['timings']}", "",
             f"Mean payload sizes, KiB: {result['kib']}"]
    for link in result["links"]:
        lines += ["", f"## Link model: {link}", "", "Correct by 500 ms, %.", "", "| Sensors | " + " | ".join(names) + " |",
                  "|---:|" + "---:|" * len(names)]
        lines += [f"| {n} | " + " | ".join(f"{cell[link, p, n]['a500']:.2f}" for p in names) + " |" for n in result["sensors"]]
        lines += ["", "Mean hub load average with load control, and the share of time the hub is computing, %.", "",
                  "| Sensors | Load average, pull-load | " + " | ".join(names) + " |", "|---:|---:|" + "---:|" * len(names)]
        lines += [f"| {n} | {cell[link, 'pull-load', n]['load_average']:.2f} | " + " | ".join(f"{cell[link, p, n]['hub_busy']:.1f}" for p in names)
                  + " |" for n in result["sensors"]]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=None, help="seeds per cell (default 5 for the free-running sweep and the fluid grid, 16 for shared3)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--predict", action="store_true", help="shared3 prediction, packet model: results/shared3-prediction.*")
    ap.add_argument("--theta", type=float, nargs="+", help="adaptive theta sweep, e.g. 420 440 460 480: results/shared3-theta.*")
    ap.add_argument("--predict-fluid", action="store_true", help="the earlier fluid paced grid: results/shared-link-prediction.*")
    ap.add_argument("--link", choices=("fifo", "fair", "both"), default="both")
    ap.add_argument("--tlp-ms", type=float, default=None, help="tail-loss probe timeout (default 2 x unloaded SRTT)")
    ap.add_argument("--rto-ms", type=float, default=RTO_MS)
    ap.add_argument("--buffer-pkts", type=int, default=BUFFER_PKTS)
    ap.add_argument("--mbit", type=float, default=PAYLOAD_MBIT, help="payload rate of the packet model")
    ap.add_argument("--adaptive-theta", type=float, default=THETA_MS)
    args = ap.parse_args()
    discs = LINKS if args.link == "both" else (args.link,)
    packet = dict(workers=args.workers, reps=args.reps, disciplines=discs, buffer_pkts=args.buffer_pkts, tlp_ms=args.tlp_ms,
                  rto_ms=args.rto_ms, mbit=args.mbit, seeds=args.seeds or 16)
    if args.theta:
        print("\n".join(theta_report(theta_sweep(tuple(args.theta), **packet))))
        return
    if args.predict:
        print("\n".join(shared3_report(predict(theta_ms=args.adaptive_theta, **packet))))
        return
    if args.predict_fluid:
        print("\n".join(prediction_report(predict_fluid(args.seeds or 5, discs, args.workers))))
        return
    t = night_timings()
    seeds = list(range(args.seeds or 5))
    sensors = list(range(1, 41))
    text = ["# Shared-link simulation", "", f"Timings from the Pi logs: {t}", "", "## Check against the Pi, one sensor", "", validate(t), ""]
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        main_rows = sweep((2, 5, 10), (1000.0, 2000.0), (5.0,), sensors, seeds, t, pool)
        zlib_rows = sweep((5,), (1000.0,), (1.0, 2.0, 10.0, 20.0, 40.0), sensors, seeds, t, pool, ("int2z", "int4z", "pull", "pull-load"))
    (RESULTS / "shared-link.json").write_text(json.dumps(main_rows + zlib_rows))  # infinite latencies become Infinity
    text += report(main_rows, zlib_rows)
    out = "\n".join(text) + "\n"
    (RESULTS / "shared-link.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
