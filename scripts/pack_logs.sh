#!/bin/bash
# Pack the raw logs of the confirmatory nights and the dynamics night into dist/fjord-shared3-logs.tar.zst.
# The archive unpacks to results/. The working directory's absolute path is removed from the text logs.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
STAGE=dist/stage
rm -rf "$STAGE"
mkdir -p "$STAGE/results/runs"
cp -R results/runs/shared3 results/runs/shared3_dynamics "$STAGE/results/runs/"
cp results/hub-shared3.jsonl results/hub-shared3_dynamics.jsonl "$STAGE/results/"
cp results/night-shared3-r?.log results/night-shared3-r?.out results/night-shared3-r?-check.log "$STAGE/results/"
cp results/night-shared3_dynamics-r?.log results/night-shared3_dynamics-r?.out results/night-shared3_dynamics-r?-check.log "$STAGE/results/"
cp results/shared3-runner-r?.log results/shared3_dynamics-runner-r?.log "$STAGE/results/"
grep -rlIF "$ROOT/" "$STAGE" | while read -r f; do
    sed -i.bak "s|$ROOT/||g" "$f" && rm "$f.bak"
done
if grep -rqIF "$HOME" "$STAGE"; then
    echo "home directory path still present in the staged logs" >&2
    exit 1
fi
# No owner names, ids or macOS extended attributes in the archive.
if tar --version | grep -q bsdtar; then
    OWNER=(--no-xattrs --no-mac-metadata --uid 0 --gid 0 --uname "" --gname "")
else
    OWNER=(--owner=0 --group=0 --numeric-owner)
fi
COPYFILE_DISABLE=1 tar "${OWNER[@]}" -C "$STAGE" -cf - results | zstd -12 -T0 -q -o dist/fjord-shared3-logs.tar.zst -f
rm -rf "$STAGE"
ls -lh dist/fjord-shared3-logs.tar.zst
