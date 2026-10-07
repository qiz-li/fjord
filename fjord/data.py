"""Imagenette2-320 loader with labels mapped to ImageNet-1k class indices.

Imagenette class folders are ImageNet WordNet IDs; the ImageNet index is the
wnid's position in the sorted list of all 1000 wnids.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torchvision.models import ResNet18_Weights

DATA = Path(__file__).resolve().parent.parent / "data" / "imagenette2-320"

WNID_TO_IMAGENET = {
    "n01440764": 0,    # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}
IMAGENETTE_IDX = sorted(WNID_TO_IMAGENET.values())

preprocess = ResNet18_Weights.IMAGENET1K_V1.transforms()


@dataclass(frozen=True)
class Sample:
    sample_id: str
    path: Path
    label: int  # ImageNet-1k index


def samples(split: str = "val", limit: int | None = None, root: Path = DATA) -> list[Sample]:
    """Deterministic list, interleaved across classes so any prefix is class-balanced."""
    split_dir = root / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"{split_dir} missing; run `make data`")
    folders = {p.name for p in split_dir.iterdir() if p.is_dir()}
    if folders != set(WNID_TO_IMAGENET):
        raise ValueError(f"class folders do not match WNID_TO_IMAGENET: {folders ^ set(WNID_TO_IMAGENET)}")
    per_class = [
        [Sample(f"{split}/{wnid}/{p.name}", p, idx) for p in sorted((split_dir / wnid).glob("*.JPEG"))]
        for wnid, idx in sorted(WNID_TO_IMAGENET.items())
    ]
    out = [s for group in _interleave(per_class) for s in group]
    return out[:limit] if limit else out


def _interleave(groups):
    for i in range(max(len(g) for g in groups)):
        yield [g[i] for g in groups if i < len(g)]


def load(sample: Sample) -> torch.Tensor:
    """Preprocessed (3, 224, 224) float tensor."""
    with Image.open(sample.path) as im:
        return preprocess(im.convert("RGB"))


def batches(items: list[Sample], batch_size: int = 64):
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        yield chunk, torch.stack([load(s) for s in chunk]), torch.tensor([s.label for s in chunk])
