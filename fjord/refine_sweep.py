"""Offline comparison of gated two-stage schemes on measured compressed bytes.

`collect` runs each image through every scheme once and keeps per-image correctness, confidence,
top-2 margin and zlib sizes. `report` then compares the schemes with cross-fitting: thresholds are
chosen on one half of the images and scored on the other, so no image is scored with a threshold
it helped choose. Channel orderings for the feature-subset schemes come from a reserved set of
images, which is left out of the comparison.

The test split is collected one parquet shard at a time (`collect --samples imagenet-test --shard N`)
with channel orderings from the reserved dev images, so no test image is reserved; `merge` joins the
shards in order.
"""

import argparse
import io
import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fjord import codec, data
from fjord.calib import load_calib
from fjord.model import ACT_SHAPES, build_split, full_model

RESULTS = Path(__file__).resolve().parent.parent / "results"
SPLIT = "layer2"
RESERVED = 4000
SEED = 7
FRACTIONS = (25, 50, 75)
GATES = ("conf", "margin")
N_FOLD_REPS = 10
N_BOOT = 2000
MAX_LOSS_PP = 0.3
MAX_BYTES_RATIO = 0.65
CALIB = RESULTS.parent / "artifacts" / "calib-imagenet.json"
SHARDS = RESULTS / "test-shards"
ORDERINGS = "orderings-dev.npz"


def zsize(codes: np.ndarray, bits: int, level: int = 6) -> int:
    return len(zlib.compress(codec.pack(codes.ravel(), bits).tobytes(), level))


def fisher_ratio(features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Between-class over within-class variance per feature, a discriminant gain for many classes."""
    total = features.mean(0)
    between, within, used = np.zeros(features.shape[1]), np.zeros(features.shape[1]), 0
    for c in np.unique(labels):
        group = features[labels == c]
        between += group.shape[0] * (group.mean(0) - total) ** 2
        within += ((group - group.mean(0)) ** 2).sum(0)
        used += group.shape[0]
    return between / np.maximum(within, 1e-12)


def channel_stats(prefix, items) -> dict[str, np.ndarray]:
    pooled, energy, mean_map, ys = [], 0.0, 0.0, []
    with torch.inference_mode():
        for _, x, y in data.batches(items):
            a = prefix(x).numpy()
            pooled.append(a.mean((2, 3)))
            energy = energy + (a**2).sum((0, 2, 3))
            mean_map = mean_map + a.sum(0)
            ys.append(y.numpy())
    features, labels = np.concatenate(pooled), np.concatenate(ys)
    return {"fisher": np.argsort(-fisher_ratio(features, labels)), "energy": np.argsort(-energy),
            "mean_map": (mean_map / len(features)).astype(np.float32)}


class Store:
    """Per-image correctness, confidence and margin for each decoded representation."""

    def __init__(self):
        self.parts: dict[str, list[np.ndarray]] = {}

    def add(self, name: str, value: np.ndarray) -> None:
        self.parts.setdefault(name, []).append(np.asarray(value))

    def score(self, name: str, logits: torch.Tensor, y: torch.Tensor) -> None:
        top = logits.softmax(1).topk(2, 1)
        self.add(f"hit_{name}", (top.indices[:, 0] == y).numpy())
        self.add(f"conf_{name}", top.values[:, 0].numpy())
        self.add(f"margin_{name}", (top.values[:, 0] - top.values[:, 1]).numpy())

    def arrays(self) -> dict[str, np.ndarray]:
        return {k: np.concatenate(v) for k, v in self.parts.items()}


def subset_mask(order: np.ndarray, fraction: int) -> np.ndarray:
    return order[:len(order) * fraction // 100]


def reserved_picks(n: int) -> np.ndarray:
    """The seeded image order of the dev collect; its first RESERVED images set the channel orderings."""
    return np.random.default_rng(SEED).permutation(n)


def dev_orderings(prefix, cache: Path, dev_npz: Path | None = None) -> dict[str, np.ndarray]:
    """Channel orderings from the reserved dev images, computed once and cached for every test shard.

    Nothing here looks at test images. If the dev collect's output is given, its reserved mask must
    match the images used here.
    """
    if cache.exists():
        return dict(np.load(cache))
    items = data.samples("imagenet-dev")
    picked = reserved_picks(len(items))
    if dev_npz is not None and dev_npz.exists():
        mask = np.zeros(len(items), bool)
        mask[picked[:RESERVED]] = True
        if not np.array_equal(np.load(dev_npz)["reserved"], mask):
            raise SystemExit(f"reserved images differ from {dev_npz}")
    stats = channel_stats(prefix, [items[i] for i in picked[:RESERVED]])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **stats)
    print(f"channel orderings from {RESERVED} reserved dev images, cached in {cache}", flush=True)
    return stats


def collect_items(model, prefix, suffix, items, clips: dict, stats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-image correctness, confidence, margin and compressed sizes (zlib levels 6 and 1) of every scheme."""
    s2 = codec.scale_for(clips["p99.9"]["2"], 2)
    s4p = codec.scale_for(clips["p99.9"]["4"], 4)
    s2m = codec.scale_for(clips["mse"]["2"], 2)
    s4m = codec.scale_for(clips["mse"]["4"], 4)
    channels = ACT_SHAPES[SPLIT][1]
    orders = {f"{name}{f}": subset_mask(stats[name], f) for name in ("fisher", "energy") for f in FRACTIONS}
    rests = {name: np.setdiff1d(np.arange(channels), kept) for name, kept in orders.items()}
    store = Store()

    def sizes(name: str, codes: np.ndarray, bits: int) -> None:
        store.add(f"z_{name}", [zsize(codes, bits)])
        store.add(f"z1_{name}", [zsize(codes, bits, 1)])

    with torch.inference_mode():
        for batch, (chunk, x, y) in enumerate(data.batches(items)):
            a = prefix(x).numpy()
            q1, q2 = codec.refine_quantize(a, s2)
            q1, q2 = q1.reshape(a.shape), q2.reshape(a.shape)
            q2m = codec.quantize(a, 2, s2m).reshape(a.shape)
            q4m = codec.quantize(a, 4, s4m).reshape(a.shape)
            q4p = codec.quantize(a, 4, s4p).reshape(a.shape)
            recon = {
                "fp32": a,
                "first": codec.dequantize(q1, s2).reshape(a.shape),
                "refined": codec.refine_reconstruct(q1, q2, s2).reshape(a.shape),
                "int2_mse": codec.dequantize(q2m, s2m).reshape(a.shape),
                "int4_mse": codec.dequantize(q4m, s4m).reshape(a.shape),
                "int4_p": codec.dequantize(q4p, s4p).reshape(a.shape),
            }
            for name, kept in orders.items():
                mixed = np.broadcast_to(stats["mean_map"], a.shape).copy()
                mixed[:, kept] = recon["int4_mse"][:, kept]
                recon[f"subset_{name}"] = mixed
            for name, value in recon.items():
                store.score(name, suffix(torch.from_numpy(np.asarray(value, dtype=np.float32))), y)

            for i in range(a.shape[0]):
                sizes("first", q1[i], 2)
                sizes("refine", q2[i], 2)
                sizes("int2_mse", q2m[i], 2)
                sizes("int4_mse", q4m[i], 4)
                sizes("int4_p", q4p[i], 4)
                for name, kept in orders.items():
                    sizes(f"subset_{name}", q4m[i][kept], 4)
                    sizes(f"rest_{name}", q4m[i][rests[name]], 4)

            for q in (75, 90):
                xs, jpeg = [], []
                for sample in chunk:
                    buf = io.BytesIO()
                    data.crop(sample).save(buf, "JPEG", quality=q)
                    jpeg.append(buf.tell())
                    buf.seek(0)
                    xs.append(data.normalize(Image.open(buf).convert("RGB")))
                store.score(f"jpeg{q}", model(torch.stack(xs)), y)
                store.add(f"z_jpeg{q}", jpeg)
                store.add(f"z1_jpeg{q}", jpeg)  # JPEG is not zlib-compressed; the same bytes at either level
            if batch % 8 == 0:
                print(f"batch {batch} of {len(items) // 64}", flush=True)
    return store.arrays()


def collect(samples: str, limit: int | None, out: Path) -> None:
    model = full_model()
    prefix, suffix = build_split(SPLIT, model)
    clips = load_calib(CALIB)[SPLIT]
    items = data.samples(samples)
    picked = reserved_picks(len(items))
    reserved = np.zeros(len(items), bool)
    reserved[picked[:RESERVED]] = True
    stats = channel_stats(prefix, [items[i] for i in picked[:RESERVED]])
    print(f"channel orderings from {RESERVED} reserved images", flush=True)
    if limit:
        keep = picked[RESERVED:RESERVED + limit]
        items, reserved = [items[i] for i in sorted(keep)], reserved[sorted(keep)]
    arrays = collect_items(model, prefix, suffix, items, clips, stats)
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, reserved=reserved, **arrays)
    print(f"wrote {out}", flush=True)


def shard_file(shard: int, root: Path = SHARDS) -> Path:
    return root / f"refine-s{shard:02d}.npz"


def collect_shard(shard: int, shard_dir: Path = SHARDS, dev_npz: Path | None = RESULTS / "refine-sweep-dev.npz") -> Path:
    """Collect one test shard, with channel orderings from the reserved dev images (none reserved here)."""
    model = full_model()
    prefix, suffix = build_split(SPLIT, model)
    clips = load_calib(CALIB)[SPLIT]
    stats = dev_orderings(prefix, shard_dir / ORDERINGS, dev_npz)
    items = data.imagenet_samples("imagenet-test", shards=[shard])
    arrays = collect_items(model, prefix, suffix, items, clips, stats)
    shard_dir.mkdir(parents=True, exist_ok=True)
    path = shard_file(shard, shard_dir)
    tmp = path.with_suffix(".tmp.npz")  # renamed when complete, so a crash never leaves a partial shard
    np.savez_compressed(tmp, reserved=np.zeros(len(items), bool), **arrays)
    tmp.rename(path)
    print(f"wrote {path} ({len(items)} images)", flush=True)
    return path


def merge_shards(paths: list[Path]) -> dict[str, np.ndarray]:
    parts = [dict(np.load(p)) for p in paths]
    for p, d in zip(paths, parts):
        if set(d) != set(parts[0]):
            raise ValueError(f"{p} has different arrays from {paths[0]}")
    return {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}


def merge(shards=data.IMAGENET_TEST_SHARDS, shard_dir: Path = SHARDS, results: Path = RESULTS) -> dict[str, np.ndarray]:
    """Join the test shards in shard order and write the sweep table and the refinement table once."""
    sweep, refine = results / "refine-sweep-test.npz", results / "refine-imagenet-test.npz"
    for out in (sweep, refine):
        if out.exists():
            raise SystemExit(f"{out} exists; the test tables are written once")
    paths = [shard_file(i, shard_dir) for i in shards]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing shard results: {', '.join(missing)}")
    d = merge_shards(paths)
    d["reserved"] = np.zeros(d["hit_fp32"].size, bool)
    results.mkdir(exist_ok=True)
    np.savez_compressed(sweep, **d)
    np.savez_compressed(refine, hit_first=d["hit_first"], hit_second=d["hit_refined"], conf_first=d["conf_first"],
                        note=np.array(f"INT2 at the p99.9 clip then 2 refinement bits, {SPLIT}, "
                                      f"{d['hit_first'].size} ImageNet validation test images"))
    print(f"wrote {sweep} and {refine}", flush=True)
    return d


@dataclass(frozen=True)
class Scheme:
    name: str
    first: str
    second: str
    bytes_first: str
    bytes_second: str


def schemes(level: int = 6) -> list[Scheme]:
    """The gated schemes, with bytes measured at zlib level 6 or 1."""
    z = {6: "z_", 1: "z1_"}[level]
    out = [
        Scheme("refine", "first", "refined", f"{z}first", f"{z}refine"),
        Scheme("resend-mse", "int2_mse", "int4_mse", f"{z}int2_mse", f"{z}int4_mse"),
        Scheme("resend-p99.9", "first", "int4_p", f"{z}first", f"{z}int4_p"),
        Scheme("jpeg-gated", "jpeg75", "jpeg90", f"{z}jpeg75", f"{z}jpeg90"),
    ]
    for order in ("fisher", "energy"):
        for f in FRACTIONS:
            key = f"{order}{f}"
            out.append(Scheme(f"subset-{key}", f"subset_{key}", "int4_mse", f"{z}subset_{key}", f"{z}rest_{key}"))
    return out


def outcome(d: dict, s: Scheme, gate: str, t: float, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-image correctness and bytes when images scoring below t go on to the second stage."""
    go = d[f"{gate}_{s.first}"][idx] < t
    hits = np.where(go, d[f"hit_{s.second}"][idx], d[f"hit_{s.first}"][idx])
    return hits.astype(np.float64), d[s.bytes_first][idx] + go * d[s.bytes_second][idx]


def thresholds(scores: np.ndarray, n_grid: int = 101) -> np.ndarray:
    return np.concatenate([[-np.inf], np.quantile(scores, np.linspace(0, 1, n_grid)), [np.inf]])


def options(d: dict, s: Scheme, tune: np.ndarray, gates=GATES, n_grid: int = 101) -> list[tuple[float, float, str, float]]:
    """Mean bytes, accuracy, gate and threshold of every setting, measured on the tuning images."""
    out = []
    for gate in gates:
        for t in thresholds(d[f"{gate}_{s.first}"][tune], n_grid):
            hits, size = outcome(d, s, gate, t, tune)
            out.append((float(size.mean()), float(hits.mean()), gate, float(t)))
    return out


def cheapest_reaching(opts: list[tuple], target: float) -> tuple:
    """The fewest bytes at or above the target accuracy, or the most accurate setting if none reach it."""
    reached = [o for o in opts if o[1] >= target]
    return min(reached, key=lambda o: o[0]) if reached else max(opts, key=lambda o: o[1])


def best_within(opts: list[tuple], budget: float) -> tuple:
    """The most accurate setting within budget, or the cheapest setting if none fit."""
    fit = [o for o in opts if o[0] <= budget]
    return max(fit, key=lambda o: o[1]) if fit else min(opts, key=lambda o: o[0])


def mix_within(d: dict, budget: float, tune: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expected correctness of randomly mixing fixed INT2 and INT4 to spend the budget."""
    low, high = d["z_int2_mse"][tune].mean(), d["z_int4_mse"][tune].mean()
    p = float(np.clip((budget - low) / (high - low), 0, 1))
    hits = (1 - p) * d["hit_int2_mse"][score].astype(float) + p * d["hit_int4_mse"][score].astype(float)
    return hits, (1 - p) * d["z_int2_mse"][score] + p * d["z_int4_mse"][score]


def bootstrap(diff: np.ndarray, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(N_BOOT)
    for i in range(N_BOOT):
        means[i] = diff[rng.integers(0, diff.size, diff.size)].mean()
    return tuple(100 * np.percentile(means, [2.5, 97.5]))


def folds(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    p = np.random.default_rng(seed).permutation(n)
    return p[:n // 2], p[n // 2:]


def crossfit(d: dict, seed: int, gates=GATES) -> dict:
    """Pick refinement's setting on each half to match INT4, and each rival's to match those bytes."""
    n = d["hit_fp32"].size
    int4 = d["hit_int4_mse"].astype(float)
    refine = next(s for s in schemes() if s.name == "refine")
    out: dict[str, dict] = {}
    rows: dict[str, list] = {}
    for tune, score in (folds(n, seed), folds(n, seed)[::-1]):
        pick = cheapest_reaching(options(d, refine, tune, gates), float(int4[tune].mean()))
        budget = pick[0]
        hits, size = outcome(d, refine, pick[2], pick[3], score)
        rows.setdefault("refine", []).append((score, hits, size, pick[2]))
        for s in schemes():
            if s.name == "refine":
                continue
            o = best_within(options(d, s, tune, gates), budget)
            h, b = outcome(d, s, o[2], o[3], score)
            rows.setdefault(s.name, []).append((score, h, b, o[2]))
        h, b = mix_within(d, budget, tune, score)
        rows.setdefault("fixed-mix", []).append((score, h, b, "-"))
    for name, parts in rows.items():
        hits, size = np.empty(n), np.empty(n)
        for score, h, b, _ in parts:
            hits[score], size[score] = h, b
        out[name] = {"hits": hits, "bytes": size, "gates": [p[3] for p in parts]}
    return out


def plain(d: dict, name: str) -> dict:
    return {"top1": 100 * float(d[f"hit_{name}"].mean()), "kib": float(d[f"z_{name}"].mean()) / 1024}


def check_known(d: dict, known: Path | None) -> list[str]:
    """Compare with the earlier raw-byte refinement run on the same images."""
    if known is None or not known.exists():
        return ["earlier run not available"]
    old = np.load(known)
    pairs = (("first", "hit_int2_p99.9"), ("refined", "hit_res2"), ("int4_mse", "hit_int4_mse"), ("fp32", "hit_fp32"))
    lines = []
    for new, previous in pairs:
        here, earlier = d[f"hit_{new}"], old[previous]
        if here.size != earlier.size:
            lines.append(f"{new}: {here.size} images here vs {earlier.size} earlier, not compared")
            continue
        lines.append(f"{new}: {100 * here.mean():.2f}% here, {100 * earlier.mean():.2f}% earlier, "
                     f"{100 * (here == earlier).mean():.2f}% of images agree")
    return lines


def report(path: Path, known: Path | None) -> str:
    full = dict(np.load(path))
    lines = ["# Refinement comparison on compressed bytes", "", "## Reproduction check"]
    lines += [f"- {x}" for x in check_known(full, known)]
    keep = ~full["reserved"]
    d = {k: v[keep] for k, v in full.items() if k != "reserved"}
    n = keep.sum()
    z4 = d["z_int4_mse"].mean()
    lines += ["", f"Compared on {n} images ({full['reserved'].sum()} reserved for channel orderings). "
              f"Fixed INT4: {100 * d['hit_int4_mse'].mean():.2f}% at {z4 / 1024:.1f} KiB.", ""]

    reps = [crossfit(d, 100 + r) for r in range(N_FOLD_REPS)]
    summary = {}
    int4 = d["hit_int4_mse"].astype(float)
    lines += ["## Refinement against fixed INT4 (cross-fitted)", "",
              "| Rep | Top-1 | KiB | vs INT4 pp | 95% CI | Bytes vs INT4 | Gates |", "|---:|---:|---:|---:|---|---:|---|"]
    for r, rep in enumerate(reps):
        x = rep["refine"]
        lo, hi = bootstrap(x["hits"] - int4, r)
        ratio = x["bytes"].mean() / z4
        summary.setdefault("lo", []).append(lo)
        summary.setdefault("ratio", []).append(ratio)
        lines.append(f"| {r} | {100 * x['hits'].mean():.2f} | {x['bytes'].mean() / 1024:.1f} | "
                     f"{100 * (x['hits'] - int4).mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | {ratio:.2f} | {'/'.join(x['gates'])} |")
    lines += ["", "## Against rivals at refinement's bytes (median over repetitions)", "",
              "| Scheme | Top-1 | KiB | Refinement above it, pp | 95% CI | Clearly above? |", "|---|---:|---:|---:|---|---|"]
    names = [k for k in reps[0] if k != "refine"]
    clear = {}
    for name in names:
        rows = []
        for r, rep in enumerate(reps):
            diff = rep["refine"]["hits"] - rep[name]["hits"]
            rows.append((100 * rep[name]["hits"].mean(), rep[name]["bytes"].mean() / 1024, 100 * diff.mean(), *bootstrap(diff, r)))
        top, kib, delta, lo, hi = np.median(np.array(rows), 0)
        clear[name] = bool(lo > 0)
        lines.append(f"| {name} | {top:.2f} | {kib:.1f} | {delta:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {'yes' if lo > 0 else 'no'} |")

    lines += ["", "## Plain formats (not gates)", "", "| Format | Top-1 | Mean KiB |", "|---|---:|---:|"]
    for name in ("int2_mse", "int4_mse", "jpeg75", "jpeg90"):
        p = plain(d, name)
        lines.append(f"| {name} | {p['top1']:.2f} | {p['kib']:.1f} |")
    lines.append(f"| first stage | {100 * d['hit_first'].mean():.2f} | {d['z_first'].mean() / 1024:.1f} |")
    lines.append(f"| all refined | {100 * d['hit_refined'].mean():.2f} | {(d['z_first'] + d['z_refine']).mean() / 1024:.1f} |")

    lo_vs_int4, ratio_vs_int4 = float(np.median(summary["lo"])), float(np.median(summary["ratio"]))
    must = ["resend-mse", "resend-p99.9", *[k for k in names if k.startswith("subset-")]]
    rivals = all(clear[k] for k in must)
    verdict = lo_vs_int4 >= -MAX_LOSS_PP and ratio_vs_int4 <= MAX_BYTES_RATIO and rivals
    lines += ["", "## Stage result", "",
              f"- Lower CI bound vs INT4: {lo_vs_int4:+.2f} pp (needs at least {-MAX_LOSS_PP:+.2f}).",
              f"- Bytes vs INT4: {ratio_vs_int4:.2f} (needs at most {MAX_BYTES_RATIO}).",
              f"- Clearly above all re-send and feature-subset rivals: {rivals}. Not cleared: "
              f"{', '.join(k for k in must if not clear[k]) or 'none'}.",
              f"- **{'PASS' if verdict else 'FAIL'}**"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("collect", "report", "orderings", "merge"))
    ap.add_argument("--samples", default="imagenet-dev", choices=("imagenet-dev", "imagenet-test"))
    ap.add_argument("--shard", type=int, default=None, help="imagenet-test collect: the one shard to collect")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=RESULTS / "refine-sweep-dev.npz")
    ap.add_argument("--known", type=Path, default=None, help="earlier per-image results on the same images")
    args = ap.parse_args()
    if args.command == "orderings":
        dev_orderings(build_split(SPLIT, full_model())[0], SHARDS / ORDERINGS, RESULTS / "refine-sweep-dev.npz")
    elif args.command == "merge":
        merge()
    elif args.command == "collect" and args.samples == "imagenet-test":
        if args.shard is None or args.limit:
            ap.error("imagenet-test is collected one whole shard at a time: give --shard N and no --limit")
        collect_shard(args.shard)
    elif args.command == "collect":
        collect(args.samples, args.limit, args.out)
    else:
        text = report(args.out, args.known)
        args.out.with_suffix(".md").write_text(text)
        print(text)


if __name__ == "__main__":
    main()
