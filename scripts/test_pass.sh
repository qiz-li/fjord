#!/bin/bash
# The one-time test-set pass. Each test shard (validation 4-13, about 455 MB) is downloaded alone,
# scored by accuracy and refine_sweep, and deleted, so at most one is ever on disk. Then the shard
# results are merged, the tables hashed into results/tables-test.json, and the offline test run once.
# Refuses to start if results/tables-test.json exists. An interrupted pass can be rerun: shards whose
# results are already saved are skipped. Needs the dev shards (scripts/fetch_imagenet.sh) for the
# channel orderings, and `hf auth login`.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -e results/tables-test.json ]; then
    echo "results/tables-test.json exists: the test pass has already run" >&2
    exit 1
fi
mkdir -p results/test-shards
exec > >(tee -a results/test-pass.log) 2>&1
echo "test pass started $(date -u +%FT%TZ)"

# Orderings come from the reserved dev images, computed before any test shard is fetched.
uv run python -m fjord.refine_sweep orderings

for i in 4 5 6 7 8 9 10 11 12 13; do
    shard=$(printf "validation-%05d-of-00014.parquet" "$i")
    acc=$(printf "results/test-shards/accuracy-s%02d.npz" "$i")
    ref=$(printf "results/test-shards/refine-s%02d.npz" "$i")
    if [ -e "$acc" ] && [ -e "$ref" ]; then
        echo "shard $i already scored"
        continue
    fi
    echo "shard $i: fetch $(date -u +%FT%TZ)"
    uvx --from huggingface_hub hf download ILSVRC/imagenet-1k --repo-type dataset \
        --include "data/$shard" --local-dir data/imagenet
    [ -e "$acc" ] || uv run python -m fjord.accuracy --samples imagenet-test --shard "$i" \
        --calib artifacts/calib-imagenet.json --methods p99.9 p99.99 mse
    [ -e "$ref" ] || uv run python -m fjord.refine_sweep collect --samples imagenet-test --shard "$i"
    rm -f "data/imagenet/data/$shard"
    echo "shard $i: done $(date -u +%FT%TZ)"
done

uv run python -m fjord.accuracy --samples imagenet-test --merge
uv run python -m fjord.refine_sweep merge
uv run python -m fjord.offline_test hash
uv run python -m fjord.offline_test run
echo "test pass finished $(date -u +%FT%TZ)"
