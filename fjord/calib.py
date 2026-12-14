"""Per split x bit-depth clip values for the affine codec, from a held-out calibration set.

Methods: min-max (max activation seen), percentile (pooled over all elements), and
MSE (the clip minimizing reconstruction error at that bit depth). Low bit depths want
a much tighter clip than high ones, so only MSE is bit-dependent.

Results go to artifacts/calib.json as {split: {method: {bits: clip}}}; the hub and
edge only ever read this file, never the calibration images.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fjord import data
from fjord.model import ARTIFACTS, SPLITS, build_split, full_model

CALIB_PATH = ARTIFACTS / "calib.json"
PERCENTILES = {"p99.9": 99.9, "p99.99": 99.99, "p99.999": 99.999}
QBITS = (8, 4, 2)
# Stable ids carried in the wire header. Append only.
CALIB_IDS = {"minmax": 0, "p99.99": 1, "mse": 2, "p99.9": 3, "p99.999": 4}
DEFAULT_CALIB = "mse"
PER_IMAGE_SAMPLES = 20_000  # enough for the p99.999 tail without holding every activation
MSE_SAMPLES = 4_000_000
MSE_GRID = 160


def quant_mse(x: np.ndarray, clip: float, bits: int) -> float:
    s = clip / (2**bits - 1)
    return float(np.mean((np.clip(np.rint(x / s), 0, 2**bits - 1) * s - x) ** 2))


def mse_clip(x: np.ndarray, bits: int) -> float:
    """Grid search on a log scale, so low-bit clips (small) and INT8 clips (large) both resolve."""
    top = float(x.max())
    if not top > 0:
        return 1.0
    grid = np.geomspace(top / 100, top, MSE_GRID)
    return float(min(grid, key=lambda c: quant_mse(x, c, bits)))


def clip_values(acts: np.ndarray, top: float | None = None, seed: int = 0) -> dict[str, dict[str, float]]:
    """acts may be a subsample; top is the true max when it is."""
    acts = acts.astype(np.float32)
    minmax = float(acts.max()) if top is None else top
    out = {"minmax": {str(b): minmax for b in QBITS}}
    for name, q in PERCENTILES.items():
        out[name] = {str(b): float(np.percentile(acts, q)) for b in QBITS}
    rng = np.random.default_rng(seed)
    sub = acts if acts.size <= MSE_SAMPLES else rng.choice(acts, MSE_SAMPLES, replace=False)
    out["mse"] = {str(b): mse_clip(sub, b) for b in QBITS}
    return out


def calibrate(n_images: int = 1000, seed: int = 0, source: str = "train") -> dict:
    model = full_model()
    # Calibration images never overlap the images it is evaluated on.
    items = data.samples(source, limit=n_images)
    out = {"n_images": len(items), "source": source}
    rng = np.random.default_rng(seed)
    for split in SPLITS:
        prefix, _ = build_split(split, model)
        chunks, top = [], 0.0
        with torch.inference_mode():
            for _, x, _ in data.batches(items):
                a = prefix(x).numpy()
                top = max(top, float(a.max()))
                for ai in a:
                    chunks.append(rng.choice(ai.ravel(), min(PER_IMAGE_SAMPLES, ai.size), replace=False))
        out[split] = clip_values(np.concatenate(chunks), top, seed)
        print(f"{split}: " + "  ".join(f"{m}={ {b: round(c, 3) for b, c in v.items()} }" for m, v in out[split].items()))
    return out


def load_calib(path: Path = CALIB_PATH) -> dict:
    return json.loads(Path(path).read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--source", default="train", choices=("train", "imagenet-calib"))
    ap.add_argument("--out", type=Path, default=CALIB_PATH)
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(calibrate(args.n, source=args.source), indent=2))
    print(f"wrote {args.out}")
