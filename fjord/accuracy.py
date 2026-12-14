"""Offline accuracy sweep: split x format x calibration, using the same codec as the wire.

Also scores JPEG input offload at the qualities used as baselines. Reports 1000-way top-1
and top-5 (plain ImageNet) and 10-way top-1 (argmax restricted to Imagenette classes), each
against FP32 on the same images: a bootstrap CI on the paired difference and a McNemar p.
Settings are chosen from --samples dev; test is for final reporting.

The ImageNet test split is scored one parquet shard at a time (--shard), so only one shard needs
to be on disk; --merge then joins the shard results in shard order and writes the same tables as dev.
"""

import argparse
import io
import json
from math import comb
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fjord import codec, data
from fjord.calib import PERCENTILES, load_calib
from fjord.model import ACT_SHAPES, SPLITS, build_split, full_model

RESULTS = Path(__file__).resolve().parent.parent / "results"
SHARDS = RESULTS / "test-shards"  # per-shard results of the test pass, merged in shard order
JPEG_QUALITIES = (75, 90)


ALL_METHODS = ("minmax", *PERCENTILES, "mse")


def configs(calib_split: dict, methods=ALL_METHODS):
    yield "fp32", "-", None
    yield "fp16", "-", None
    for method in methods:
        for fmt in ("int8", "int4", "int2"):
            yield fmt, method, calib_split[method][str(codec.BITS[fmt])]


def paired_ci(a: np.ndarray, base: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI on the accuracy difference in percentage points, resampling images."""
    d = a.astype(np.int8) - base.astype(np.int8)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, (n_boot, d.size))].mean(1)
    return tuple(100 * np.percentile(means, [2.5, 97.5]))


def mcnemar_p(a: np.ndarray, base: np.ndarray) -> float:
    """Exact two-sided McNemar p from the images on which the two configs disagree."""
    b, c = int((a & ~base).sum()), int((~a & base).sum())
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def row(split, fmt, method, clip, payload, hits, base):
    t1, t5, t10 = hits
    b1, b5, b10 = base
    lo, hi = paired_ci(t1, b1)
    return dict(split=split, fmt=fmt, calib=method, clip=clip, n=int(t1.size), payload_bytes=payload,
                top1_1000=float(t1.mean()), top5_1000=float(t5.mean()), top1_10=float(t10.mean()),
                d_top1_1000_pp=100 * float(t1.mean() - b1.mean()), d_top5_1000_pp=100 * float(t5.mean() - b5.mean()),
                d_top1_10_pp=100 * float(t10.mean() - b10.mean()), ci95_pp=[float(lo), float(hi)],
                mcnemar_p=mcnemar_p(t1, b1))


def score(logits: torch.Tensor, y: torch.Tensor, nette: torch.Tensor):
    return ((logits.argmax(1) == y).numpy(), (logits.topk(5, 1).indices == y[:, None]).any(1).numpy(),
            (nette[logits[:, nette].argmax(1)] == y).numpy())


def collect_split(split, model, items, calib, nette, methods=ALL_METHODS):
    """Per-image (top-1, top-5, 10-way) correctness of every config at one split."""
    prefix, suffix = build_split(split, model)
    cfgs = list(configs(calib[split], methods))
    hits = {(f, m): [[], [], []] for f, m, _ in cfgs}
    with torch.inference_mode():
        for _, x, y in data.batches(items):
            a = prefix(x).numpy()
            for fmt, method, clip in cfgs:
                a_hat = np.stack([codec.roundtrip(ai, fmt, clip) for ai in a])
                for store, s in zip(hits[(fmt, method)], score(suffix(torch.from_numpy(a_hat)), y, nette)):
                    store.append(s)
    return cfgs, {k: [np.concatenate(s) for s in v] for k, v in hits.items()}


def split_rows(split, cfgs, joined):
    n_elems = int(np.prod(ACT_SHAPES[split][1:]))
    base = joined[("fp32", "-")]
    hits_top1 = {f"{split}/{f}/{m}": joined[(f, m)][0] for f, m, _ in cfgs}
    return ([row(split, f, m, c, codec.packed_len(n_elems, codec.BITS[f]), joined[(f, m)], base) for f, m, c in cfgs],
            base, hits_top1)


def sweep_split(split, model, items, calib, nette, methods=ALL_METHODS):
    return split_rows(split, *collect_split(split, model, items, calib, nette, methods))


def collect_jpeg(model, items, nette) -> dict[int, tuple[list[np.ndarray], np.ndarray]]:
    """Per-image correctness and encoded size of JPEG input offload at each quality."""
    out = {}
    for q in JPEG_QUALITIES:
        store, sizes = [[], [], []], []
        with torch.inference_mode():
            for i in range(0, len(items), 64):
                chunk = items[i:i + 64]
                xs = []
                for s in chunk:
                    buf = io.BytesIO()
                    data.crop(s).save(buf, "JPEG", quality=q)
                    sizes.append(buf.tell())
                    buf.seek(0)
                    xs.append(data.normalize(Image.open(buf).convert("RGB")))
                y = torch.tensor([s.label for s in chunk])
                for st, r in zip(store, score(model(torch.stack(xs)), y, nette)):
                    st.append(r)
        out[q] = ([np.concatenate(s) for s in store], np.asarray(sizes))
    return out


def jpeg_rows(jpeg, base):
    return [row("input", f"jpeg{q}", "-", None, int(np.median(sizes)), hits, base) for q, (hits, sizes) in jpeg.items()]


def sweep_jpeg(model, items, nette, base):
    return jpeg_rows(collect_jpeg(model, items, nette), base)


def sweep(limit: int | None, splits: list[str], samples: str, calib_path=None, methods=ALL_METHODS):
    model = full_model()
    calib = load_calib(calib_path) if calib_path else load_calib()
    items = data.samples(samples, limit=limit)
    nette = torch.tensor(data.IMAGENETTE_IDX)
    rows, base, hits = [], None, {}
    for split in splits:
        r, base, h = sweep_split(split, model, items, calib, nette, methods)
        rows += r
        hits |= h
        print(f"[{split}] {len(items)} images", flush=True)
    rows += sweep_jpeg(model, items, nette, base)
    return rows, hits


def print_table(rows: list[dict]) -> None:
    print("\n| split | fmt | calib | payload KiB | top-1 | Δ pp | 95% CI | McNemar p | top-5 | top-1 (10) |")
    print("|---|---|---|---:|---:|---:|---|---:|---:|---:|")
    for r in rows:
        lo, hi = r["ci95_pp"]
        print(f"| {r['split']} | {r['fmt']} | {r['calib']} | {r['payload_bytes'] / 1024:.1f} | "
              f"{100 * r['top1_1000']:.2f} | {r['d_top1_1000_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
              f"{r['mcnemar_p']:.3f} | {100 * r['top5_1000']:.2f} | {100 * r['top1_10']:.2f} |")


TOPS = ("top1", "top5", "top10")


def shard_file(shard: int, root: Path = SHARDS) -> Path:
    return root / f"accuracy-s{shard:02d}.npz"


def shard_arrays(shard: int, splits, methods, calib: dict, joined: dict, jpeg: dict) -> dict[str, np.ndarray]:
    """Flat per-image arrays of one shard: correctness of every config at every split, and JPEG."""
    out = {"meta/shard": np.array(shard), "meta/splits": np.array(list(splits)), "meta/methods": np.array(list(methods)),
           "meta/calib": np.array(json.dumps({sp: calib[sp] for sp in splits}, sort_keys=True))}
    for split, by_cfg in joined.items():
        for (fmt, method), hits in by_cfg.items():
            for top, h in zip(TOPS, hits):
                out[f"{top}/{split}/{fmt}/{method}"] = h
    for q, (hits, sizes) in jpeg.items():
        for top, h in zip(TOPS, hits):
            out[f"{top}/input/jpeg{q}/-"] = h
        out[f"size/input/jpeg{q}/-"] = sizes
    return out


def score_shard(shard: int, splits, methods, calib_path: Path, out_dir: Path = SHARDS) -> Path:
    """Score every image of one test shard and save its per-image arrays."""
    model = full_model()
    calib = load_calib(calib_path)
    items = data.imagenet_samples("imagenet-test", shards=[shard])
    nette = torch.tensor(data.IMAGENETTE_IDX)
    joined = {}
    for split in splits:
        joined[split] = collect_split(split, model, items, calib, nette, methods)[1]
        print(f"[shard {shard} {split}] {len(items)} images", flush=True)
    arrays = shard_arrays(shard, splits, methods, calib, joined, collect_jpeg(model, items, nette))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = shard_file(shard, out_dir)
    tmp = path.with_suffix(".tmp.npz")  # renamed when complete, so a crash never leaves a partial shard
    np.savez_compressed(tmp, **arrays)
    tmp.rename(path)
    return path


def merge_shards(paths: list[Path]) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Join shard results in the given order into the rows and per-image top-1 table of a single run."""
    parts = [dict(np.load(p)) for p in paths]
    meta = {k: parts[0][k].tolist() for k in ("meta/splits", "meta/methods", "meta/calib")}
    for p, d in zip(paths, parts):
        if {k: d[k].tolist() for k in meta} != meta or set(d) != set(parts[0]):
            raise ValueError(f"{p} was scored with different settings from {paths[0]}")
    keys = [k for k in parts[0] if not k.startswith("meta/")]
    joined = {k: np.concatenate([d[k] for d in parts]) for k in keys}
    calib = json.loads(meta["meta/calib"])
    rows, hits, base = [], {}, None
    for split in meta["meta/splits"]:
        cfgs = list(configs(calib[split], meta["meta/methods"]))
        by_cfg = {(f, m): [joined[f"{top}/{split}/{f}/{m}"] for top in TOPS] for f, m, _ in cfgs}
        r, base, h = split_rows(split, cfgs, by_cfg)
        rows += r
        hits |= h
    jpeg = {q: ([joined[f"{top}/input/jpeg{q}/-"] for top in TOPS], joined[f"size/input/jpeg{q}/-"])
            for q in JPEG_QUALITIES}
    return rows + jpeg_rows(jpeg, base), hits


def write_tables(rows: list[dict], hits: dict, samples: str, results: Path = RESULTS) -> None:
    results.mkdir(exist_ok=True)
    (results / f"accuracy-{samples}.json").write_text(json.dumps(rows, indent=2))
    # Per-image correctness, so any two configs can be compared on the same images later.
    np.savez_compressed(results / f"accuracy-{samples}.npz", **hits)


def merge(shards=data.IMAGENET_TEST_SHARDS, shard_dir: Path = SHARDS, results: Path = RESULTS) -> list[dict]:
    """Merge every test shard, refusing if any is missing or the merged tables already exist."""
    out = results / "accuracy-imagenet-test.npz"
    if out.exists():
        raise SystemExit(f"{out} exists; the test tables are written once")
    paths = [shard_file(i, shard_dir) for i in shards]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing shard results: {', '.join(missing)}")
    rows, hits = merge_shards(paths)
    write_tables(rows, hits, "imagenet-test", results)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="number of images (default: all)")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--samples", default="dev", choices=("dev", "test", "val", "imagenet-dev", "imagenet-test"))
    ap.add_argument("--calib", type=Path, default=None, help="calibration file (default: artifacts/calib.json)")
    ap.add_argument("--methods", nargs="+", default=list(ALL_METHODS), choices=ALL_METHODS)
    ap.add_argument("--shard", type=int, default=None, help="imagenet-test only: score this one shard")
    ap.add_argument("--merge", action="store_true", help="imagenet-test only: merge the scored shards")
    args = ap.parse_args()
    if args.samples == "imagenet-test":
        if args.merge:
            print_table(merge())
        elif args.shard is not None:
            if args.calib is None:
                ap.error("imagenet-test needs --calib (the calibration used for dev)")
            print(f"wrote {score_shard(args.shard, args.splits, args.methods, args.calib)}")
        else:
            ap.error("imagenet-test is scored one shard at a time: give --shard N or --merge")
    else:
        rows, hits = sweep(args.limit, args.splits, args.samples, args.calib, args.methods)
        print_table(rows)
        write_tables(rows, hits, args.samples)
