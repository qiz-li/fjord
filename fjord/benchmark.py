"""Compute-cost profile of this node: prefix, codec, suffix, full model and JPEG, per split x format.

Timing protocol: fixed thread count, warm-up discarded, repeated passes over real images,
p50/p95 reported. Parts whose weights aren't on this node are skipped. Writes
results/profile-<node>.json, which fjord.selection combines across nodes.
"""

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fjord import codec, data
from fjord.calib import DEFAULT_CALIB, load_calib
from fjord.edge import JPEG_QUALITY, node_state
from fjord.hub import peak_rss_mib
from fjord.model import ACT_SHAPES, ARTIFACTS, SPLITS, load_full, load_part

RESULTS = Path(__file__).resolve().parent.parent / "results"


def timed(fn, inputs, warmup: int, reps: int) -> dict:
    for x in (inputs[i % len(inputs)] for i in range(warmup)):
        fn(x)
    ts = []
    for _ in range(reps):
        for x in inputs:
            t0 = time.perf_counter_ns()
            fn(x)
            ts.append((time.perf_counter_ns() - t0) / 1e6)
    return dict(p50_ms=float(np.percentile(ts, 50)), p95_ms=float(np.percentile(ts, 95)), n=len(ts))



def profile(n_images: int, warmup: int, reps: int, threads: int, calib: str) -> dict:
    torch.set_num_threads(threads)
    items = data.samples("dev", limit=n_images)
    crops = [data.crop(s) for s in items]
    xs = [data.normalize(c).unsqueeze(0) for c in crops]
    clips = load_calib()
    out = dict(threads=threads, calib=calib, torch=torch.__version__, before=node_state(), splits={}, input={})

    def run(fn, inputs):
        with torch.inference_mode():
            return timed(fn, inputs, warmup, reps)

    acts = {}
    for split in SPLITS:
        row = {}
        prefix_path, suffix_path = ARTIFACTS / f"prefix_{split}.pt", ARTIFACTS / f"suffix_{split}.pt"
        if prefix_path.exists():
            prefix = load_part(split, "prefix")
            row["prefix"] = run(prefix, xs)
            with torch.inference_mode():
                acts[split] = [prefix(x).numpy() for x in xs]
        elif suffix_path.exists():
            acts[split] = [np.zeros(ACT_SHAPES[split], dtype=np.float32) + 0.5 for _ in xs]
        if split not in acts:
            continue
        row["codec"] = {}
        for fmt in codec.FORMATS:
            clip = clips[split][calib].get(str(codec.BITS[fmt]))
            encoded = [codec.encode(a, fmt, clip) for a in acts[split]]
            row["codec"][fmt] = dict(
                payload_bytes=len(encoded[0].payload),
                encode=timed(lambda a: codec.encode(a, fmt, clip), acts[split], warmup, reps),
                decode=timed(lambda e: codec.decode(e.fmt, e.bits, e.scale, e.n_elems, e.payload), encoded, warmup, reps),
            )
        if suffix_path.exists():
            suffix = load_part(split, "suffix")
            row["suffix"] = run(suffix, [torch.from_numpy(a) for a in acts[split]])
        out["splits"][split] = row
        print(f"{split}: done; {node_state()}", flush=True)
    if (ARTIFACTS / "suffix_layer2.pt").exists() and (ARTIFACTS / "prefix_layer2.pt").exists():
        out["full"] = run(load_full("layer2"), xs)
    for name, q in JPEG_QUALITY.items():
        def enc(im):
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=q)
            return buf.getvalue()
        blobs = [enc(c) for c in crops]
        out["input"][name] = dict(payload_bytes=int(np.median([len(b) for b in blobs])),
                                  encode=timed(enc, crops, warmup, reps),
                                  decode=timed(lambda b: data.normalize(Image.open(io.BytesIO(b)).convert("RGB")), blobs, warmup, reps))
    out["peak_rss_mib"] = peak_rss_mib()
    out["after"] = node_state()
    return out


def zlib_profile(samples: str, n_images: int, warmup: int, reps: int, threads: int, split: str = "layer2") -> dict:
    """zlib cost and size on real activations, per level, for the payloads the refining formats send."""
    torch.set_num_threads(threads)
    prefix = load_part(split, "prefix")
    clips = load_calib()[split]
    with torch.inference_mode():
        acts = [prefix(data.normalize(data.crop(s)).unsqueeze(0)).numpy() for s in data.samples(samples, limit=n_images)]
    s2, s2m, s4m = (codec.scale_for(clips[m][str(b)], b) for m, b in (("p99.9", 2), ("mse", 2), ("mse", 4)))
    payloads = {"first": [], "refine": [], "int2_mse": [], "int4_mse": []}
    for a in acts:
        q1, q2 = codec.refine_quantize(a, s2)
        payloads["first"].append(codec.pack(q1, 2).tobytes())
        payloads["refine"].append(codec.pack(q2, 2).tobytes())
        payloads["int2_mse"].append(codec.pack(codec.quantize(a, 2, s2m), 2).tobytes())
        payloads["int4_mse"].append(codec.pack(codec.quantize(a, 4, s4m), 4).tobytes())
    out = dict(samples=samples, images=len(acts), threads=threads, before=node_state(), levels={})
    for level in (1, 6):
        row = {}
        for name, blobs in payloads.items():
            packed = [codec.compress(b, level) for b in blobs]
            row[name] = dict(raw_bytes=len(blobs[0]), kib=float(np.mean([len(b) for b in packed])) / 1024,
                             compress=timed(lambda b: codec.compress(b, level), blobs, warmup, reps),
                             decompress=timed(codec.decompress, packed, warmup, reps))
        out["levels"][str(level)] = row
    out["after"] = node_state()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", required=True, choices=("edge", "hub"))
    ap.add_argument("--zlib", action="store_true", help="time zlib on real activations and stop")
    ap.add_argument("--samples", default="imagenet-sub")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--calib", default=DEFAULT_CALIB)
    args = ap.parse_args()
    if args.zlib:
        path = RESULTS / f"profile-zlib-{args.node}.json"
        RESULTS.mkdir(exist_ok=True)
        path.write_text(json.dumps(zlib_profile(args.samples, args.n, args.warmup, args.reps, args.threads), indent=2))
        print(f"wrote {path}")
        raise SystemExit
    res = profile(args.n, args.warmup, args.reps, args.threads, args.calib)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"profile-{args.node}.json"
    path.write_text(json.dumps(res, indent=2))
    print(f"wrote {path}")
