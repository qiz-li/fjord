"""Per split x bit-depth clip values for the affine codec, from a held-out calibration set.

Methods: min-max (max activation seen) and percentile (pooled over all elements).
Results go to artifacts/calib.json as {split: {method: {bits: clip}}}; the hub and
edge only ever read this file, never the calibration images.
"""

import argparse
import json

import numpy as np
import torch

from fjord import data
from fjord.model import ARTIFACTS, SPLITS, build_split, full_model

CALIB_PATH = ARTIFACTS / "calib.json"
METHODS = ("minmax", "p99.99")
QBITS = (8, 4, 2)


def clip_values(acts: np.ndarray) -> dict[str, dict[str, float]]:
    # Both current methods are bit-independent; keep the per-bits structure so
    # MSE/ACIQ (which do depend on b) slot in later.
    minmax = float(acts.max())
    p = float(np.percentile(acts, 99.99))
    return {
        "minmax": {str(b): minmax for b in QBITS},
        "p99.99": {str(b): p for b in QBITS},
    }


def calibrate(n_images: int = 256) -> dict:
    model = full_model()
    # Calibration comes from the train split; evaluation uses val.
    items = data.samples("train", limit=n_images)
    out = {"n_images": len(items), "source": "imagenette2-320/train"}
    for split in SPLITS:
        prefix, _ = build_split(split, model)
        chunks = []
        with torch.inference_mode():
            for _, x, _ in data.batches(items):
                chunks.append(prefix(x).numpy().ravel())
        out[split] = clip_values(np.concatenate(chunks))
        print(f"{split}: minmax={out[split]['minmax']['8']:.4f}  p99.99={out[split]['p99.99']['8']:.4f}")
    return out


def load_calib() -> dict:
    return json.loads(CALIB_PATH.read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    CALIB_PATH.write_text(json.dumps(calibrate(args.n), indent=2))
    print(f"wrote {CALIB_PATH}")
