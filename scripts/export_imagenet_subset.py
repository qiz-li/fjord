"""Unpack dev images from the ImageNet shards to plain files for the edge node, bytes untouched,
so it needs neither pyarrow nor the shards. Usage: export_imagenet_subset.py [n_images]"""

import json
import sys

from fjord import data

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
data.IMAGENET_SUB.mkdir(parents=True, exist_ok=True)
labels = {}
for i, s in enumerate(data.samples("imagenet-dev", limit=n)):
    name = f"{i:05d}.JPEG"
    (data.IMAGENET_SUB / name).write_bytes(s.path)
    labels[name] = s.label
(data.IMAGENET_SUB / "labels.json").write_text(json.dumps(labels))
print(f"wrote {len(labels)} images to {data.IMAGENET_SUB}")
