"""Edge node: prefix -> encode -> send -> await top-5. Logs one JSONL line per request.

Formats are interleaved per image (round-robin), so link or thermal drift hits
every format equally. The first --warmup images are sent but excluded from stats.
"""

import argparse
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch

from fjord import codec, data, wire
from fjord.calib import load_calib
from fjord.model import SPLIT_IDS, load_part

RESULTS = Path(__file__).resolve().parent.parent / "results"
CALIB_IDS = {"minmax": 0, "p99.99": 1}


def connect(host: str, port: int, timeout_s: float = 60.0) -> socket.socket:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return wire.configure(socket.create_connection((host, port)))
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def run(args, out: Path) -> list[dict]:
    torch.set_num_threads(args.threads)
    prefix = load_part(args.split, "prefix")
    clips = load_calib()[args.split][args.calib]
    items = data.samples("val", limit=args.n + args.warmup)
    images = [data.load(s).unsqueeze(0) for s in items]  # decode JPEGs outside the timed loop
    link = {"rate": os.environ.get("RATE"), "delay": os.environ.get("DELAY")}

    records = []
    rid = 0
    out.parent.mkdir(exist_ok=True)
    # Append each record as it completes so a run can be followed live (fjord.ui tails this file).
    with connect(args.host, args.port) as sock, out.open("w") as log:
        for i, (sample, x) in enumerate(zip(items, images)):
            for fmt in args.formats:
                t0 = time.perf_counter_ns()
                with torch.inference_mode():
                    a = prefix(x).numpy()
                t1 = time.perf_counter_ns()
                e = codec.encode(a, fmt, clips.get(str(codec.BITS[fmt])))
                hdr = wire.Header(e.fmt, e.bits, a.shape, e.scale, e.zero_point, e.n_elems,
                                  len(e.payload), SPLIT_IDS[args.split], CALIB_IDS[args.calib], rid)
                t2 = time.perf_counter_ns()
                wire.send_frame(sock, hdr, e.payload)
                resp_id, top5, srv_dec, srv_suf = wire.recv_response(sock)
                t3 = time.perf_counter_ns()
                assert resp_id == rid
                records.append(dict(
                    request_id=rid, sample_id=sample.sample_id, split=args.split, fmt=fmt,
                    bits=e.bits, calib=args.calib, payload_bytes=len(e.payload),
                    t_prefix_ns=t1 - t0, t_encode_ns=t2 - t1, t_e2e_ns=t3 - t0,
                    srv_t_decode_ns=srv_dec, srv_t_suffix_ns=srv_suf,
                    t_transfer_ns=(t3 - t2) - srv_dec - srv_suf,
                    pred_top1=top5[0], label=sample.label, warmup=i < args.warmup, **link,
                ))
                log.write(json.dumps(records[-1]) + "\n")
                log.flush()
                rid += 1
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
            fmt=fmt, n=len(rs), payload_kib=rs[0]["payload_bytes"] / 1024,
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
    ap.add_argument("--calib", default="p99.99", choices=list(CALIB_IDS))
    ap.add_argument("--formats", nargs="+", default=list(codec.FORMATS), choices=codec.FORMATS)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out = args.out or RESULTS / f"edge-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    records = run(args, out)
    rate = os.environ.get("RATE", "unshaped")
    print(f"\nlink: rate={rate} delay={os.environ.get('DELAY', '-')}  split={args.split}  "
          f"calib={args.calib}  log={out}")
    summarize(records, args.formats)


if __name__ == "__main__":
    main()
