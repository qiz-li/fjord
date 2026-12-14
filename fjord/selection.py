"""Choose the fixed split, and write the controller's knowledge for it.

For each split, formats within the accuracy budget are admissible. Over a bandwidth grid the
latency model gives each split's best admissible latency; the chosen split minimizes the worst
relative regret against the best split at each bandwidth, so it is a good compromise before the
runtime controller picks the format. Also reports the per-format best split, to answer whether
the best split depends on bit depth. Edge-only and JPEG offload appear for comparison and never
influence the choice.

    L(s, f, B) = prefix(s) + encode(s, f) + bytes(s, f) / B + RTT + decode(s, f) + suffix(s)
"""

import argparse
import json
from pathlib import Path

import numpy as np

from fjord.calib import DEFAULT_CALIB
from fjord.model import ARTIFACTS, SPLITS

RESULTS = Path(__file__).resolve().parent.parent / "results"
GRID = tuple(float(b) for b in np.geomspace(1, 100, 25))
FORMATS = ("fp32", "fp16", "int8", "int4", "int2")


def accuracy_of(rows: list[dict], split: str, fmt: str, calib: str) -> float | None:
    for r in rows:
        if r["split"] == split and r["fmt"] == fmt and r["calib"] in ("-", calib):
            return r["top1_1000"]
    return None


# The benchmark runs the hub flat out. Between real requests its CPU goes idle, and the suffix then
# takes about 25 ms rather than 6 at any thread count, so live predictions add the difference.
HUB_WAKE_MS = 20.0


def fixed_ms(edge: dict, hub: dict, split: str, fmt: str) -> float:
    e, h = edge["splits"][split], hub["splits"][split]
    return (e["prefix"]["p50_ms"] + e["codec"][fmt]["encode"]["p50_ms"]
            + h["codec"][fmt]["decode"]["p50_ms"] + h["suffix"]["p50_ms"] + HUB_WAKE_MS)


def latency(edge, hub, split, fmt, mbit, rtt_ms) -> float:
    return fixed_ms(edge, hub, split, fmt) + rtt_ms + edge["splits"][split]["codec"][fmt]["payload_bytes"] * 8 / (mbit * 1e3)


def admissible(rows, split, calib, delta_pp) -> list[str]:
    base = accuracy_of(rows, split, "fp32", calib)
    return [f for f in FORMATS if base - accuracy_of(rows, split, f, calib) <= delta_pp / 100]


def select(rows, edge, hub, calib, delta_pp, rtt_ms, splits=SPLITS) -> dict:
    best = {s: [min(latency(edge, hub, s, f, b, rtt_ms) for f in admissible(rows, s, calib, delta_pp)) for b in GRID]
            for s in splits}
    oracle = np.min([best[s] for s in splits], axis=0)
    regret = {s: float(np.max(np.array(best[s]) / oracle)) for s in splits}
    by_format = {f: {f"{b:.3g}": min(splits, key=lambda s: latency(edge, hub, s, f, b, rtt_ms)) for b in (1, 10, 100)}
                 for f in FORMATS}
    return dict(delta_pp=delta_pp, rtt_ms=rtt_ms, grid_mbit=GRID, admissible={s: admissible(rows, s, calib, delta_pp) for s in splits},
                best_ms=best, worst_regret=regret, chosen=min(regret, key=regret.get), best_split_by_format=by_format)


def knowledge(rows, edge, hub, split, calib, rtt_ms) -> dict:
    options = [dict(name=f, payload_bytes=edge["splits"][split]["codec"][f]["payload_bytes"],
                    top1=accuracy_of(rows, split, f, calib), fixed_ms=fixed_ms(edge, hub, split, f)) for f in FORMATS]
    return dict(split=split, calib=calib, options=options, local_ms=edge.get("full", {}).get("p50_ms"), default_rtt_ms=rtt_ms)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default=DEFAULT_CALIB)
    ap.add_argument("--delta-pp", type=float, default=1.0)
    ap.add_argument("--rtt-ms", type=float, default=10.0)
    ap.add_argument("--accuracy", default="accuracy-imagenet-dev.json")
    ap.add_argument("--freeze", default=None, help="write knowledge for this split rather than the chosen one")
    args = ap.parse_args()
    rows = json.loads((RESULTS / args.accuracy).read_text())
    edge = json.loads((RESULTS / "profile-edge.json").read_text())
    hub = json.loads((RESULTS / "profile-hub.json").read_text())
    res = select(rows, edge, hub, args.calib, args.delta_pp, args.rtt_ms)
    (RESULTS / "split_selection.json").write_text(json.dumps(res, indent=2))
    print("| split | admissible | worst regret | best ms at 1 / 10 / 100 Mbit/s |\n|---|---|---:|---|")
    at = [GRID.index(min(GRID, key=lambda g: abs(g - b))) for b in (1, 10, 100)]
    for s in SPLITS:
        print(f"| {s} | {' '.join(res['admissible'][s])} | {res['worst_regret'][s]:.3f} | "
              + " / ".join(f"{res['best_ms'][s][i]:.0f}" for i in at) + " |")
    print(f"chosen by regret: {res['chosen']}; best split by format: {res['best_split_by_format']}")
    if "full" in edge:
        print(f"edge-only: {edge['full']['p50_ms']:.0f} ms")
    frozen = args.freeze or res["chosen"]
    k = knowledge(rows, edge, hub, frozen, args.calib, args.rtt_ms)
    (ARTIFACTS / "knowledge.json").write_text(json.dumps(k, indent=2))
    print(f"wrote knowledge for {frozen}")
