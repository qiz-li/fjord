#!/bin/bash
# Download the public throughput logs behind the real_* traces into data/traces/raw (git-ignored),
# then convert them. The converted traces are git-ignored too: regenerate rather than redistribute.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=data/traces/raw
mkdir -p "$RAW/hsdpa" "$RAW/ghent"

HSDPA=https://datasets.simula.no/downloads/hsdpa-tcp-logs
curl -fsSL "$HSDPA/bus.ljansbakken-oslo/report.2010-09-28_1407CEST.log" -o "$RAW/hsdpa/bus.log"
curl -fsSL "$HSDPA/tram.jernbanetorget-ljabru/report.2010-11-23_1515CET.log" -o "$RAW/hsdpa/tram.log"

curl -fsSL https://users.ugent.be/~jvdrhoof/dataset-4g/logs/logs_bus.zip -o "$RAW/ghent/logs_bus.zip"
unzip -qo "$RAW/ghent/logs_bus.zip" -d "$RAW/ghent"

python3 -m fjord.trace
