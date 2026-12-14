"""Edge node: prefix -> encode -> send -> await top-5. Logs one JSONL line per request.

Three ways to choose what each request sends:
  --formats    fixed list, interleaved per image, so link or thermal drift hits each equally.
               Also takes the baselines: jpeg75, jpeg90, raw (input offload) and local (edge-only).
               prog sends INT2, then 2 refinement bits only if the hub's confidence is below --tau.
               A trailing z (int2z, int4z, progz) compresses each payload with zlib.
               stream compresses too, and starts on the refinement bits without waiting for the hub.
  --policy     a controller picks the format per request (one request per image).
  --trace      replays a bandwidth trace through netem and stops when it ends.

The first --warmup images are sent but excluded from stats. Images are decoded outside the
timed section, one at a time, so run length isn't limited by the Pi's memory.
"""

import argparse
import errno
import io
import itertools
import json
import os
import select
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from fjord import codec, controller, data, trace, wire
from fjord.calib import CALIB_IDS, DEFAULT_CALIB, load_calib
from fjord.hub import peak_rss_mib
from fjord.model import ARTIFACTS, SPLIT_IDS, load_full, load_part

RESULTS = Path(__file__).resolve().parent.parent / "results"
JPEG_QUALITY = {"jpeg75": 75, "jpeg90": 90}
INPUT_FORMATS = (*JPEG_QUALITY, "raw")
BASELINES = (*INPUT_FORMATS, controller.LOCAL)
PROG = "prog"
PROG_Z = "progz"
STREAM = "stream"
PROG_FORMATS = (PROG, PROG_Z, STREAM)
CHUNK_BYTES = 4096
TCP_NOTSENT_LOWAT = 25  # Linux. Keeps little unsent data in the kernel, so a stop takes effect sooner.
THERMAL_EVERY = 20
POLICIES = ("threshold", "cost", "deadline", "robust", "oracle")


class PortInUse(OSError):
    """The fixed source port is taken. Raised at once: a retry would only hide a clash between runs."""


def connect(host: str, port: int, timeout_s: float = 60.0, source_port: int | None = None) -> socket.socket:
    """Connect, retrying until timeout_s while the hub is not up yet. With source_port, bind it first
    (without SO_REUSEADDR, so a port still in use or in TIME_WAIT fails fast with PortInUse)."""
    deadline = time.monotonic() + timeout_s
    while True:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if source_port is not None:
                try:
                    sock.bind(("", source_port))
                except OSError as e:
                    if e.errno == errno.EADDRINUSE:
                        raise PortInUse(e.errno, f"source port {source_port} is already in use") from e
                    raise
            sock.settimeout(max(0.1, deadline - time.monotonic()))
            sock.connect((host, port))
            sock.settimeout(None)
            return wire.configure(sock)
        except PortInUse:
            sock.close()
            raise
        except OSError:
            sock.close()
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def node_state() -> dict:
    """Temperature, clock and throttle flags, read between requests. Empty off a Pi."""
    out = {}
    try:
        out["pi_temp_c"] = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
        out["pi_clock_hz"] = int(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").read_text()) * 1000
        flags = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        out["throttled_flags"] = flags.strip().split("=")[-1]
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return out


def encode_input(im, fmt: str, rid: int) -> tuple[wire.Header, bytes]:
    """Input offload: send the uint8 crop, as JPEG or raw."""
    if fmt == "raw":
        payload = np.asarray(im, dtype=np.uint8).tobytes()
        wire_fmt = wire.FMT_RAW
    else:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=JPEG_QUALITY[fmt])
        payload = buf.getvalue()
        wire_fmt = wire.FMT_JPEG
    return wire.Header(wire_fmt, 8, (1, 3, *im.size[::-1]), 1.0, 0, 3 * im.size[0] * im.size[1],
                       len(payload), request_id=rid), payload


class Node:
    """Models are loaded only if a run uses them, so memory numbers stay honest."""

    def __init__(self, split: str, calib: str, prog_calib: str = "p99.9"):
        self.split, self.calib, self.prog_calib = split, calib, prog_calib
        table = load_calib()[split]
        self.clips, self.prog_clip = table[calib], table[prog_calib]["2"]
        self._prefix = self._full = None

    @property
    def prefix(self):
        if self._prefix is None:
            self._prefix = load_part(self.split, "prefix")
        return self._prefix

    @property
    def full(self):
        if self._full is None:
            self._full = load_full(self.split)
        return self._full

    def local(self, x: torch.Tensor) -> dict:
        t0 = time.perf_counter_ns()
        with torch.inference_mode():
            top5 = self.full(x)[0].topk(5).indices.tolist()
        t = time.perf_counter_ns() - t0
        return dict(bits=32, payload_bytes=0, t_prefix_ns=t, t_encode_ns=0, t_e2e_ns=t, srv_t_decode_ns=0,
                    srv_t_suffix_ns=0, t_transfer_ns=0, dispersion_bytes=0, dispersion_ns=0, top5=top5)

    def offload(self, sock: socket.socket, sample_x, sample_im, fmt: str, rid: int) -> dict:
        t0 = time.perf_counter_ns()
        if fmt in INPUT_FORMATS:
            t1 = t0
            hdr, payload = encode_input(sample_im, fmt, rid)
            bits = 8
        else:
            with torch.inference_mode():
                a = self.prefix(sample_x).numpy()
            t1 = time.perf_counter_ns()
            zipped = fmt.endswith("z")
            base = fmt[:-1] if zipped else fmt
            e = codec.encode(a, base, self.clips.get(str(codec.BITS[base])))
            payload = codec.compress(e.payload) if zipped else e.payload
            hdr = wire.Header(e.fmt, e.bits, a.shape, e.scale, e.zero_point, e.n_elems, len(payload),
                              SPLIT_IDS[self.split], CALIB_IDS[self.calib], rid, wire.FLAG_ZLIB if zipped else 0)
            bits = e.bits
        t2 = time.perf_counter_ns()
        wire.send_frame(sock, hdr, payload)
        r = wire.recv_response(sock)
        t3 = time.perf_counter_ns()
        if r.request_id != rid:
            raise wire.FrameError(f"reply for request {r.request_id}, expected {rid}")
        return dict(bits=bits, payload_bytes=len(payload), t_prefix_ns=t1 - t0, t_encode_ns=t2 - t1, t_e2e_ns=t3 - t0,
                    srv_t_decode_ns=r.t_decode_ns, srv_t_suffix_ns=r.t_suffix_ns,
                    t_transfer_ns=(t3 - t2) - r.t_decode_ns - r.t_suffix_ns,
                    dispersion_bytes=r.dispersion_bytes, dispersion_ns=r.dispersion_ns, top5=r.top5)


    def progressive(self, sock: socket.socket, x, rid: int, tau: float, deadline_ms: float | None,
                    est: controller.Estimator, zipped: bool = False) -> dict:
        """Stage 1 sends INT2. Stage 2 sends only the extra bits, reusing the prefix output, if the hub is
        unsure and, when there is a deadline, the estimated round trip still fits."""
        t0 = time.perf_counter_ns()
        with torch.inference_mode():
            a = self.prefix(x).numpy()
        t1 = time.perf_counter_ns()
        e = codec.encode(a, "int2", self.prog_clip)
        flags = wire.FLAG_ZLIB if zipped else 0
        first = codec.compress(e.payload) if zipped else e.payload
        hdr = wire.Header(e.fmt, e.bits, a.shape, e.scale, e.zero_point, e.n_elems, len(first),
                          SPLIT_IDS[self.split], CALIB_IDS[self.prog_calib], rid, flags)
        t2 = time.perf_counter_ns()
        wire.send_frame(sock, hdr, first)
        r1 = wire.recv_response(sock)
        t3 = time.perf_counter_ns()
        transfer1 = (t3 - t2) - r1.t_decode_ns - r1.t_suffix_ns
        est.update(controller.Sample(len(first), transfer1 / 1e6, r1.dispersion_bytes, r1.dispersion_ns / 1e6))
        out = dict(bits=2, stages=1, confidence_first=r1.confidence, pred_first=r1.top5[0], t_first_ns=t3 - t0,
                   payload_bytes=len(first), t_prefix_ns=t1 - t0, t_encode_ns=t2 - t1, t_e2e_ns=t3 - t0,
                   srv_t_decode_ns=r1.t_decode_ns, srv_t_suffix_ns=r1.t_suffix_ns, t_transfer_ns=transfer1,
                   dispersion_bytes=r1.dispersion_bytes, dispersion_ns=r1.dispersion_ns, top5=r1.top5)
        if r1.confidence >= tau:
            return out
        if deadline_ms is not None:
            mbit = est.mbit()
            cost = len(first) * 8 / (mbit * 1e3) + est.rtt_ms(0.0) + r1.t_suffix_ns / 1e6 if mbit else float("inf")
            if (t3 - t0) / 1e6 + cost > deadline_ms:
                out["skipped_for_deadline"] = True
                return out
        t4 = time.perf_counter_ns()
        _, q2 = codec.refine_quantize(a, e.scale)
        payload = codec.pack(q2, 2).tobytes()
        payload = codec.compress(payload) if zipped else payload
        hdr2 = wire.Header(wire.FMT_REFINE, 2, a.shape, e.scale, 0, e.n_elems, len(payload),
                           SPLIT_IDS[self.split], CALIB_IDS[self.prog_calib], rid, flags)
        t5 = time.perf_counter_ns()
        wire.send_frame(sock, hdr2, payload)
        r2 = wire.recv_response(sock)
        t6 = time.perf_counter_ns()
        if r2.request_id != rid:
            raise wire.FrameError(f"reply for request {r2.request_id}, expected {rid}")
        transfer2 = (t6 - t5) - r2.t_decode_ns - r2.t_suffix_ns
        est.update(controller.Sample(len(payload), transfer2 / 1e6, r2.dispersion_bytes, r2.dispersion_ns / 1e6))
        out.update(stages=2, payload_bytes=out["payload_bytes"] + len(payload), t_encode_ns=out["t_encode_ns"] + t5 - t4,
                   t_e2e_ns=t6 - t0, srv_t_decode_ns=r1.t_decode_ns + r2.t_decode_ns,
                   srv_t_suffix_ns=r1.t_suffix_ns + r2.t_suffix_ns, t_transfer_ns=transfer1 + transfer2, top5=r2.top5)
        return out

    def streamed(self, sock: socket.socket, x, rid: int, tau: float, chunk_bytes: int = CHUNK_BYTES,
                 window_bytes: int | None = None) -> dict:
        """Send INT2, then start on the refinement bits at once. The hub's reply to the first stage says whether to go on.

        window_bytes caps the send buffer during refinement. Data already in the kernel can't be recalled, so a
        smaller window makes a stop take effect sooner, but limits the rate to about window / RTT.
        """
        if sys.platform == "linux" and sock.family != socket.AF_UNIX:
            sock.setsockopt(socket.IPPROTO_TCP, TCP_NOTSENT_LOWAT, chunk_bytes)
        timeout = sock.gettimeout()
        t0 = time.perf_counter_ns()
        with torch.inference_mode():
            a = self.prefix(x).numpy()
        t1 = time.perf_counter_ns()
        e = codec.encode(a, "int2", self.prog_clip)
        first = codec.compress(e.payload)
        ids = (SPLIT_IDS[self.split], CALIB_IDS[self.prog_calib], rid)
        hdr = wire.Header(e.fmt, e.bits, a.shape, e.scale, e.zero_point, e.n_elems, len(first), *ids,
                          wire.FLAG_ZLIB | wire.FLAG_STREAM, tau)
        t2 = time.perf_counter_ns()
        wire.send_frame(sock, hdr, first)
        t3 = time.perf_counter_ns()
        if window_bytes:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, window_bytes)
        _, q2 = codec.refine_quantize(a, e.scale)
        bits = codec.compress(codec.pack(q2, 2).tobytes())
        t4 = time.perf_counter_ns()

        def chunk(data: bytes) -> bytes:
            return wire.Header(wire.FMT_REFINE_CHUNK, 2, a.shape, e.scale, 0, e.n_elems, len(data), *ids).pack() + data

        pending = [chunk(bits[i:i + chunk_bytes]) for i in range(0, len(bits), chunk_bytes)]
        total, sent, frames = len(bits), 0, 0
        current = None
        r1 = None
        t_first = 0
        while True:
            if current is None and pending and not (r1 and r1.stop):
                data = pending.pop(0)
                current, current_payload = memoryview(data), len(data) - wire.HEADER.size
            if r1 is not None and current is None:
                break
            readable, writable, _ = select.select([sock] if r1 is None else [], [sock] if current is not None else [], [], timeout)
            if not readable and not writable:
                raise TimeoutError(f"no progress on request {rid}")
            if readable:
                r1 = wire.recv_response(sock)
                t_first = time.perf_counter_ns()
                if r1.request_id != rid:
                    raise wire.FrameError(f"reply for request {r1.request_id}, expected {rid}")
            if writable:
                current = current[sock.send(current):]
                if not len(current):
                    current = None
                    sent += current_payload
                    frames += 1
        cancelled = sent < total
        wire.send_frame(sock, wire.Header(wire.FMT_REFINE_END, 2, a.shape, e.scale, 0, e.n_elems, 0, *ids,
                                          wire.FLAG_CANCELLED if cancelled else 0), b"")
        transfer1 = (t_first - t2) - r1.t_decode_ns - r1.t_suffix_ns
        out = dict(bits=2, stages=1, confidence_first=r1.confidence, pred_first=r1.top5[0], t_first_ns=t_first - t0,
                   payload_bytes=len(first) + sent, first_bytes=len(first), refine_bytes_sent=sent, refine_bytes_total=total,
                   cancelled=cancelled, wire_bytes=len(first) + sent + (frames + 2) * wire.HEADER.size,
                   t_prefix_ns=t1 - t0, t_encode_ns=t2 - t1, t_encode_refine_ns=t4 - t3, t_e2e_ns=t_first - t0,
                   srv_t_decode_ns=r1.t_decode_ns, srv_t_suffix_ns=r1.t_suffix_ns, t_transfer_ns=transfer1,
                   dispersion_bytes=r1.dispersion_bytes, dispersion_ns=r1.dispersion_ns, top5=r1.top5)
        if r1.stop:
            return out
        r2 = wire.recv_response(sock)
        t5 = time.perf_counter_ns()
        if r2.request_id != rid:
            raise wire.FrameError(f"reply for request {r2.request_id}, expected {rid}")
        out.update(stages=2, t_e2e_ns=t5 - t0, srv_t_decode_ns=r1.t_decode_ns + r2.t_decode_ns,
                   srv_t_suffix_ns=r1.t_suffix_ns + r2.t_suffix_ns, top5=r2.top5)
        return out


def make_controller(args) -> controller.Controller | None:
    if not args.policy:
        return None
    kn = controller.Knowledge.load(args.knowledge)
    return controller.build(args.policy, kn, args.delta_pp, args.deadline_ms, naive=args.naive_estimator,
                            hysteresis=not args.no_hysteresis, allow_local=args.allow_local)


def run(args, out: Path) -> list[dict]:
    torch.set_num_threads(args.threads)
    codec.ZLIB_LEVEL = args.zlib_level
    node = Node(args.split, args.calib, args.prog_calib)
    prog_est = controller.Estimator(robust=True)
    items = data.samples(args.samples, limit=None if args.trace else args.n + args.warmup)
    ctl = make_controller(args)
    segments = trace.load(args.trace) if args.trace else None
    trace_id = args.trace.stem if args.trace else None
    env_link = {"rate": os.environ.get("RATE"), "delay": os.environ.get("DELAY")}
    run_id = args.run_id or uuid.uuid4().hex[:12]
    config_id = args.config_id or args.policy or "+".join(args.formats)

    records = []
    rid = 0
    state = node_state()
    player = None
    needs_link = ctl is not None or any(f != controller.LOCAL for f in args.formats)
    sock = connect(args.host, args.port) if needs_link else None
    out.parent.mkdir(parents=True, exist_ok=True)
    # Append each record as it completes so a run can be followed live (fjord.ui tails this file).
    try:
        with out.open("w") as log:
            for i, sample in enumerate(itertools.cycle(items) if args.trace else items):
                warmup = i < args.warmup
                if segments and player is None and not warmup:
                    player = trace.Player(segments, args.iface).start()
                if player and player.finished():
                    break
                im = data.crop(sample)
                x = data.normalize(im).unsqueeze(0)
                true = player.now() if player else None
                t_c0 = time.perf_counter_ns()
                choices = [ctl.next_format(true.rate_mbit if true else None)] if ctl and not warmup else None
                t_control = time.perf_counter_ns() - t_c0
                if ctl and warmup:
                    choices = [ctl.current]
                for fmt in choices or args.formats:
                    if rid % THERMAL_EVERY == 0:
                        state = node_state()
                    switched = bool(records) and ctl is not None and records[-1]["fmt"] != fmt
                    est = (ctl.estimator.mbit(), ctl.estimator.rtt_ms(0.0)) if ctl else (None, None)
                    predicted = None
                    if ctl and est[0] and fmt in ctl.policy.kn.options:
                        predicted = ctl.policy.kn.predict_ms(fmt, est[0], est[1])
                    try:
                        if fmt == controller.LOCAL:
                            m = node.local(x)
                        else:
                            if sock is None:
                                sock = connect(args.host, args.port, timeout_s=args.link_timeout_s)
                            sock.settimeout(args.link_timeout_s)
                            if fmt == STREAM:
                                m = node.streamed(sock, x, rid, args.tau, window_bytes=args.stream_window)
                            elif fmt in (PROG, PROG_Z):
                                m = node.progressive(sock, x, rid, args.tau, args.prog_deadline_ms, prog_est, fmt == PROG_Z)
                            else:
                                m = node.offload(sock, x, im, fmt, rid)
                    except (OSError, wire.FrameError, ConnectionError):
                        # Without --allow-local a lost link fails the run, rather than quietly logging
                        # local answers under a config that doesn't use them.
                        if ctl is None or not args.allow_local or ctl.policy.kn.local_ms is None:
                            raise
                        # Link unusable: answer locally so the request still gets a result.
                        ctl.on_link_failure()
                        if sock:
                            sock.close()
                        sock = None
                        m = node.local(x)
                        fmt = controller.LOCAL
                    top5 = m.pop("top5")
                    records.append(dict(
                        run_id=run_id, config_id=config_id, trace_id=trace_id, policy=args.policy or "fixed",
                        request_id=rid, sample_id=sample.sample_id, split=args.split, fmt=fmt, calib=args.calib, **m,
                        header_bytes=0 if fmt == controller.LOCAL else wire.HEADER.size, t_control_ns=t_control,
                        est_bw_mbit=est[0], est_rtt_ms=est[1], predicted_latency_ms=predicted,
                        true_rate_mbit=true.rate_mbit if true else None, t_trace_s=player.elapsed() if player else None,
                        tau=args.tau if fmt in PROG_FORMATS else None, switched=switched, pred_top1=top5[0], pred_top5=top5, label=sample.label, warmup=warmup,
                        **env_link, **state,
                    ))
                    log.write(json.dumps(records[-1]) + "\n")
                    log.flush()
                    if ctl and not warmup and fmt != controller.LOCAL:  # warm-up may run on another link state
                        ctl.observe(controller.Sample(m["payload_bytes"], m["t_transfer_ns"] / 1e6,
                                                      m["dispersion_bytes"], m["dispersion_ns"] / 1e6))
                    rid += 1
    finally:
        if player:
            player.stop()
        if sock:
            sock.close()
    print(f"peak RSS {peak_rss_mib():.0f} MiB" + (f", {ctl.switches} switches" if ctl else ""))
    return records


def stats(records: list[dict], formats: list[str]) -> list[dict]:
    """Per-format medians (ms) after warm-up; formats with no records yet are skipped."""
    rows = []
    for fmt in formats:
        rs = [r for r in records if r["fmt"] == fmt and not r["warmup"]]
        if not rs:
            continue
        ms = lambda k, q=50: float(np.percentile([r[k] for r in rs], q)) / 1e6
        rows.append(dict(
            fmt=fmt, n=len(rs), payload_kib=float(np.median([r["payload_bytes"] for r in rs])) / 1024,
            prefix_ms=ms("t_prefix_ns"), encode_ms=ms("t_encode_ns"),
            transfer_ms=ms("t_transfer_ns"), transfer_p95_ms=ms("t_transfer_ns", 95),
            decode_ms=ms("srv_t_decode_ns"), suffix_ms=ms("srv_t_suffix_ns"),
            e2e_ms=ms("t_e2e_ns"), e2e_p95_ms=ms("t_e2e_ns", 95),
            top1=float(np.mean([r["pred_top1"] == r["label"] for r in rs])),
        ))
    return rows


def summarize(records: list[dict], formats: list[str]) -> None:
    rows = stats(records, formats)
    print("\n| fmt | payload KiB | prefix ms | encode ms | transfer p50 | transfer p95 "
          "| decode ms | suffix ms | E2E p50 | E2E p95 | top-1 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['fmt']} | {r['payload_kib']:.1f} | {r['prefix_ms']:.2f} | {r['encode_ms']:.2f} | "
              f"{r['transfer_ms']:.2f} | {r['transfer_p95_ms']:.2f} | {r['decode_ms']:.2f} | "
              f"{r['suffix_ms']:.2f} | {r['e2e_ms']:.2f} | {r['e2e_p95_ms']:.2f} | {100 * r['top1']:.1f}% |")
    print(f"(n={rows[-1]['n'] if rows else 0} per format after warm-up; times are medians unless marked)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--split", default="layer2")
    ap.add_argument("--calib", default=DEFAULT_CALIB, choices=list(CALIB_IDS))
    ap.add_argument("--formats", nargs="+", default=list(codec.FORMATS), choices=(*codec.FORMATS, *BASELINES, *PROG_FORMATS, "int2z", "int4z"))
    ap.add_argument("--samples", default="dev", choices=("dev", "test", "val", "imagenet-sub"))
    ap.add_argument("--tau", type=float, default=0.6, help="prog, progz, stream: refine when confidence is below this")
    ap.add_argument("--stream-window", type=int, default=None, help="stream: send buffer during refinement, in bytes")
    ap.add_argument("--zlib-level", type=int, default=codec.ZLIB_LEVEL, help="for formats that compress")
    ap.add_argument("--prog-calib", default="p99.9", choices=list(CALIB_IDS),
                    help="prog: one clip for both stages, wide enough to leave refinement something to recover")
    ap.add_argument("--prog-deadline-ms", type=float, default=None, help="prog: skip refinement that would miss this")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--config-id", default=None)
    ap.add_argument("--policy", choices=POLICIES, default=None)
    ap.add_argument("--knowledge", type=Path, default=ARTIFACTS / "knowledge.json")
    ap.add_argument("--delta-pp", type=float, default=1.0, help="accuracy budget against the best format")
    ap.add_argument("--deadline-ms", type=float, default=400.0)
    ap.add_argument("--naive-estimator", action="store_true", help="ablation: payload/transfer time")
    ap.add_argument("--no-hysteresis", action="store_true", help="ablation")
    ap.add_argument("--allow-local", action="store_true", help="fall back to edge-only when the link can't help")
    ap.add_argument("--link-timeout-s", type=float, default=30.0)
    ap.add_argument("--trace", type=Path, default=None)
    ap.add_argument("--iface", default="eth0")
    args = ap.parse_args()
    if args.policy == "oracle" and not args.trace:
        ap.error("--policy oracle needs --trace: it reads the true rate from it")

    out = args.out or RESULTS / f"edge-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    records = run(args, out)
    rate = os.environ.get("RATE", "unshaped")
    print(f"\nlink: rate={rate} delay={os.environ.get('DELAY', '-')}  trace={args.trace}  split={args.split}  "
          f"calib={args.calib}  log={out}")
    summarize(records, sorted({r["fmt"] for r in records}, key=lambda f: -(codec.BITS.get(f) or 0)))


if __name__ == "__main__":
    main()
