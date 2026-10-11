"""Offline accuracy sweep: split x format x calibration, using the same codec as the wire.

Prints a markdown table and writes results/accuracy.json. Reports 1000-way top-1
(plain ImageNet argmax) and 10-way top-1 (argmax restricted to Imagenette classes).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from fjord import codec, data
from fjord.calib import load_calib
from fjord.model import SPLITS, build_split, full_model

RESULTS = Path(__file__).resolve().parent.parent / "results"


def configs(calib_split: dict):
    yield "fp32", "-", None
    yield "fp16", "-", None
    for method in ("minmax", "p99.99"):
        for fmt in ("int8", "int4", "int2"):
            yield fmt, method, calib_split[method][str(codec.BITS[fmt])]


def sweep(limit: int | None, splits: list[str]) -> list[dict]:
    model = full_model()
    calib = load_calib()
    items = data.samples("val", limit=limit)
    nette = torch.tensor(data.IMAGENETTE_IDX)
    rows = []
    for split in splits:
        prefix, suffix = build_split(split, model)
        cfgs = list(configs(calib[split]))
        hits = {(f, m): [0, 0] for f, m, _ in cfgs}
        t0 = time.perf_counter()
        with torch.inference_mode():
            for _, x, y in data.batches(items):
                a = prefix(x).numpy()
                for fmt, method, clip in cfgs:
                    a_hat = np.stack([codec.roundtrip(ai, fmt, clip) for ai in a])
                    logits = suffix(torch.from_numpy(a_hat))
                    h = hits[(fmt, method)]
                    h[0] += (logits.argmax(1) == y).sum().item()
                    h[1] += (nette[logits[:, nette].argmax(1)] == y).sum().item()
        n = len(items)
        base = hits[("fp32", "-")]
        for fmt, method, clip in cfgs:
            h = hits[(fmt, method)]
            rows.append(dict(
                split=split, fmt=fmt, calib=method, clip=clip, n=n,
                payload_bytes=codec.packed_len(int(np.prod(a.shape[1:])), codec.BITS[fmt]),
                top1_1000=h[0] / n, top1_10=h[1] / n,
                d_top1_1000_pp=100 * (h[0] - base[0]) / n,
                d_top1_10_pp=100 * (h[1] - base[1]) / n,
            ))
        print(f"[{split}] {n} images in {time.perf_counter() - t0:.1f}s")
    return rows


def print_table(rows: list[dict]) -> None:
    print("\n| split | fmt | calib | payload KiB | top-1 (1000) | Δ pp | top-1 (10) | Δ pp |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['split']} | {r['fmt']} | {r['calib']} | {r['payload_bytes'] / 1024:.1f} | "
              f"{100 * r['top1_1000']:.2f} | {r['d_top1_1000_pp']:+.2f} | "
              f"{100 * r['top1_10']:.2f} | {r['d_top1_10_pp']:+.2f} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="number of val images (default: all)")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    args = ap.parse_args()
    rows = sweep(args.limit, args.splits)
    print_table(rows)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "accuracy.json").write_text(json.dumps(rows, indent=2))
