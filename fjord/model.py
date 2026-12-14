"""Split torchvision ResNet-18 at a residual-stage boundary into prefix (edge) and suffix (hub).

Splitting only after layer{1,2,3} guarantees exactly one tensor crosses the link,
and that tensor is post-ReLU (non-negative), which the codec relies on.
"""

from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

SPLITS = ("layer1", "layer2", "layer3")
SPLIT_IDS = {name: i for i, name in enumerate(SPLITS)}
ACT_SHAPES = {"layer1": (1, 64, 56, 56), "layer2": (1, 128, 28, 28), "layer3": (1, 256, 14, 14)}
ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def _stages(m: nn.Module) -> list[tuple[str, nn.Module]]:
    return [
        ("conv1", m.conv1), ("bn1", m.bn1), ("relu", m.relu), ("maxpool", m.maxpool),
        ("layer1", m.layer1), ("layer2", m.layer2), ("layer3", m.layer3), ("layer4", m.layer4),
        ("avgpool", m.avgpool), ("flatten", nn.Flatten(1)), ("fc", m.fc),
    ]


def _cut(m: nn.Module, split: str) -> tuple[nn.Sequential, nn.Sequential]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    stages = _stages(m)
    k = [name for name, _ in stages].index(split) + 1
    prefix = nn.Sequential(OrderedDict(stages[:k])).eval()
    suffix = nn.Sequential(OrderedDict(stages[k:])).eval()
    return prefix, suffix


def full_model() -> nn.Module:
    return resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()


def build_split(split: str, model: nn.Module | None = None) -> tuple[nn.Sequential, nn.Sequential]:
    return _cut(model if model is not None else full_model(), split)


def save_split(split: str, out_dir: Path = ARTIFACTS) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix, suffix = build_split(split)
    torch.save(prefix.state_dict(), out_dir / f"prefix_{split}.pt")
    torch.save(suffix.state_dict(), out_dir / f"suffix_{split}.pt")


def load_part(split: str, part: str, out_dir: Path = ARTIFACTS) -> nn.Sequential:
    """Load only one partition's weights, so each node holds just its half."""
    prefix, suffix = _cut(resnet18(weights=None), split)
    module = {"prefix": prefix, "suffix": suffix}[part]
    module.load_state_dict(torch.load(out_dir / f"{part}_{split}.pt", weights_only=True))
    return module.eval()


def load_full(split: str = "layer2", out_dir: Path = ARTIFACTS) -> nn.Sequential:
    """The whole model, for the edge-only and input-offload baselines."""
    return nn.Sequential(load_part(split, "prefix", out_dir), load_part(split, "suffix", out_dir)).eval()


if __name__ == "__main__":
    for s in SPLITS:
        save_split(s)
        print(f"saved prefix_{s}.pt / suffix_{s}.pt -> {ARTIFACTS}")
