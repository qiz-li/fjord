"""Imagenette2-320 loader with labels mapped to ImageNet-1k class indices.

Imagenette class folders are ImageNet WordNet IDs; the ImageNet index is the
wnid's position in the sorted list of all 1000 wnids.
"""

import hashlib
import io
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torchvision.models import ResNet18_Weights
from torchvision.transforms import functional as TF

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


# ImageNet validation parquet shards. Only these are ever stored; the others are the final test set.
IMAGENET = DATA.parent / "imagenet"
IMAGENET_DEV_SHARDS = 4
IMAGENET_N_SHARDS = 14
IMAGENET_TEST_SHARDS = tuple(range(IMAGENET_DEV_SHARDS, IMAGENET_N_SHARDS))  # scored one at a time, then deleted
IMAGENET_CALIB_IMAGES = 1000
IMAGENET_SUB = DATA.parent / "imagenet-sub"  # dev images unpacked to files, for the edge node


@dataclass(frozen=True)
class Sample:
    sample_id: str
    path: Path | bytes  # a file, or the encoded image itself
    label: int  # ImageNet-1k index


def in_test_set(sample_id: str) -> bool:
    """Stable hash partition of val: settings are tuned on dev, test is for final reporting only."""
    return hashlib.sha256(sample_id.encode()).digest()[0] < 128


def samples(split: str = "val", limit: int | None = None, root: Path = DATA) -> list[Sample]:
    """Deterministic list, interleaved across classes so any prefix is class-balanced.

    split is a folder ("train", "val"), a disjoint half of val ("dev", "test"), or part of real
    ImageNet validation ("imagenet-calib", "imagenet-dev", "imagenet-test"). Imagenette is mostly drawn from ImageNet's
    training images, so a pretrained model has seen them; only ImageNet validation is unseen.
    """
    if split in ("imagenet-calib", "imagenet-dev", "imagenet-test"):
        keep = imagenet_samples(split)
        return keep[:limit] if limit else keep
    if split == "imagenet-sub":
        labels = json.loads((IMAGENET_SUB / "labels.json").read_text())
        keep = [Sample(f"imagenet-sub/{name}", IMAGENET_SUB / name, y) for name, y in labels.items()]
        return keep[:limit] if limit else keep
    if split in ("dev", "test"):
        keep = [s for s in samples("val", root=root) if in_test_set(s.sample_id) == (split == "test")]
        return keep[:limit] if limit else keep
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


def shard_path(shard: int, root: Path = IMAGENET) -> Path:
    return root / "data" / f"validation-{shard:05d}-of-{IMAGENET_N_SHARDS:05d}.parquet"


def shard_samples(shard: int, root: Path = IMAGENET) -> list[Sample]:
    """Every image of one validation shard, in file order. Ids are stable: imagenet/<shard>/<row>."""
    import pyarrow.parquet as pq

    path = shard_path(shard, root)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/fetch_imagenet.sh")
    table = pq.read_table(path, columns=["image", "label"])
    images, labels = table["image"].to_pylist(), table["label"].to_pylist()
    return [Sample(f"imagenet/{shard:02d}/{j}", im["bytes"], y) for j, (im, y) in enumerate(zip(images, labels))]


def iter_shards(shards: Sequence[int], root: Path = IMAGENET) -> Iterator[tuple[int, list[Sample]]]:
    """One shard's samples at a time, so only one shard is held in memory."""
    for shard in shards:
        yield shard, shard_samples(shard, root)


def imagenet_samples(split: str, root: Path = IMAGENET, n_shards: int = IMAGENET_DEV_SHARDS,
                     n_calib: int = IMAGENET_CALIB_IMAGES, first_shard: int = 0,
                     shards: Sequence[int] | None = None) -> list[Sample]:
    """Calibration is the first n_calib images of the dev shards and dev is the rest.

    The test split is every image of the test shards (all of them, or the given shards), in shard order.
    """
    if split == "imagenet-test":
        out = []
        for shard in IMAGENET_TEST_SHARDS if shards is None else shards:
            if shard not in IMAGENET_TEST_SHARDS:
                raise ValueError(f"shard {shard} is not a test shard {IMAGENET_TEST_SHARDS}")
            out += shard_samples(shard, root)
        return out
    out = []
    for i in range(first_shard, first_shard + n_shards) if shards is None else shards:
        out += shard_samples(i, root)
    return out[:n_calib] if split == "imagenet-calib" else out[n_calib:]


def _interleave(groups):
    for i in range(max(len(g) for g in groups)):
        yield [g[i] for g in groups if i < len(g)]


def load(sample: Sample) -> torch.Tensor:
    """Preprocessed (3, 224, 224) float tensor."""
    return normalize(crop(sample))


def crop(sample: Sample) -> Image.Image:
    """The 224x224 uint8 image the model sees, before normalization (what input offload sends)."""
    source = io.BytesIO(sample.path) if isinstance(sample.path, bytes) else sample.path
    with Image.open(source) as im:
        im = TF.resize(im.convert("RGB"), preprocess.resize_size, preprocess.interpolation,
                       antialias=preprocess.antialias)
        return TF.center_crop(im, preprocess.crop_size)


def normalize(im: Image.Image) -> torch.Tensor:
    return TF.normalize(TF.to_tensor(im), preprocess.mean, preprocess.std)


def batches(items: list[Sample], batch_size: int = 64):
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        yield chunk, torch.stack([load(s) for s in chunk]), torch.tensor([s.label for s in chunk])
