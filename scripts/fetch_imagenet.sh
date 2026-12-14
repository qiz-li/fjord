#!/bin/bash
# Download the ImageNet validation shards used for calibration and dev (about 1.9 GB, git-ignored).
# The other 10 shards (4-13) are the final test set. They are never fetched here: scripts/test_pass.sh
# fetches them one at a time, scores each and deletes it, once.
# Needs accepted terms on huggingface.co/datasets/ILSVRC/imagenet-1k and `hf auth login`.
set -euo pipefail
cd "$(dirname "$0")/.."
uvx --from huggingface_hub hf download ILSVRC/imagenet-1k --repo-type dataset \
    --include "data/validation-0000[0-3]-of-00014.parquet" --local-dir data/imagenet
