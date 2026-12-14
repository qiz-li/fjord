"""Check an experiment's logs before trusting them or committing to a long run. Prints PASS/WARN/FAIL per check.

Run on the machine holding results/. Compares against known answers wherever one exists:
predictions must match the offline sweep image by image, payloads must match the format,
measured rate must follow the trace, the latency breakdown must add up, and the clock must hold.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from fjord import codec
from fjord.controller import GOODPUT
from fjord.experiment import matrix

RESULTS = Path(__file__).resolve().parent.parent / "results"
# Bits 0-3 of vcgencmd get_throttled: under-voltage, frequency capped, throttled, soft temp limit.
ACTIVE_NOW = 0xF
LAYER2_BYTES = {f: codec.packed_len(100352, b) for f, b in codec.BITS.items()}
# (config prefix, sweep column whose correctness it must reproduce, field holding the prediction)
REFERENCE = {"static-int4": ("layer2/int4/mse", "pred_top1"), "static-int2": ("layer2/int2/mse", "pred_top1"),
             "static-int4z": ("layer2/int4/mse", "pred_top1"), "static-int2z": ("layer2/int2/mse", "pred_top1"),
             "static-int2z-p999": ("layer2/int2/p99.9", "pred_top1"),
             "prog-t0.6": ("layer2/int2/p99.9", "pred_first"), "base-local": ("layer2/fp32/-", "pred_top1")}
REFINING = ("prog", "pull", "stream")


def read(path: Path) -> list[dict]:
    return [r for r in map(json.loads, path.read_text().splitlines()) if not r["warmup"]]


def check_breakdown(rows) -> float:
    """Largest gap, in ms, between E2E and the sum of its parts."""
    gaps = [abs(r["t_e2e_ns"] - r["t_prefix_ns"] - r["t_encode_ns"] - r["t_transfer_ns"] - r["srv_t_decode_ns"]
                - r["srv_t_suffix_ns"]) / 1e6 for r in rows if r.get("stages", 1) == 1]
    return float(np.percentile(gaps, 99)) if gaps else 0.0


def rate_tracking(rows, settle_s: float = 2.0) -> dict[float, float]:
    """Median measured rate over configured goodput, per trace rate, skipping the settling time after a step."""
    out, prev_rate, step_t = {}, None, 0.0
    groups = {}
    for r in rows:
        if r["true_rate_mbit"] is None:  # no trace in this run
            continue
        if r["true_rate_mbit"] != prev_rate:
            prev_rate, step_t = r["true_rate_mbit"], r["t_trace_s"]
        if r["t_trace_s"] - step_t >= settle_s and r["dispersion_ns"] > 0 and r["dispersion_bytes"] > 0:
            groups.setdefault(r["true_rate_mbit"], []).append(r["dispersion_bytes"] * 8e3 / r["dispersion_ns"])
    for rate, v in groups.items():
        out[rate] = float(np.median(v)) / (rate * GOODPUT)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--reference", default="accuracy-imagenet-dev.npz")
    ap.add_argument("--deadline-ms", type=float, default=400)
    args = ap.parse_args()
    config = args.config or Path("experiments") / f"{args.name}.json"
    cfg = json.loads(config.read_text())
    ref = np.load(RESULTS / args.reference) if (RESULTS / args.reference).exists() else None
    runs = {p.stem: read(p) for p in sorted((RESULTS / "runs" / args.name).glob("*__*.jsonl"))}
    results = []

    def report(level, what, detail=""):
        results.append(level)
        print(f"{level:4s}  {what}" + (f": {detail}" if detail else ""))

    want = {f"{t}__{c['id']}__r{r}" for t, c, r in matrix(cfg)}
    missing = sorted(want - set(runs))
    report("PASS" if not missing else "FAIL", f"all {len(want)} runs completed", ", ".join(missing))
    partial = [*(RESULTS / "runs" / args.name).glob("*.partial"), *(RESULTS / "runs" / args.name).glob("*.failed")]
    report("PASS" if not partial else "FAIL", "no failed runs left behind", ", ".join(p.name for p in partial))

    for stem, rows in runs.items():
        cid = stem.split("__")[1]
        print(f"\n[{stem}] {len(rows)} requests")
        if not rows:
            report("FAIL", "has requests")
            continue
        fmts = sorted({r["fmt"] for r in rows})
        for f in fmts:
            if f in LAYER2_BYTES:
                sizes = {r["payload_bytes"] for r in rows if r["fmt"] == f}
                report("PASS" if sizes == {LAYER2_BYTES[f]} else "FAIL", f"{f} payload is exact", f"{sizes}")
        gap = check_breakdown(rows)
        report("PASS" if gap < 5 else "WARN", "latency parts add up to E2E", f"p99 gap {gap:.2f} ms")
        if "base-local" not in cid:
            track = rate_tracking(rows)
            bad = {k: round(v, 2) for k, v in track.items() if not 0.75 <= v <= 1.25}
            report("PASS" if track and not bad else "WARN", "measured rate follows the trace",
                   " ".join(f"{k:g}Mbit:{v:.2f}" for k, v in sorted(track.items())))
        clocks = {r["pi_clock_hz"] for r in rows if r.get("pi_clock_hz")}
        temps = [r["pi_temp_c"] for r in rows if r.get("pi_temp_c")]
        flags = {int(r["throttled_flags"], 16) & ACTIVE_NOW for r in rows if r.get("throttled_flags")}
        if clocks:
            spread = (max(clocks) - min(clocks)) / max(clocks)
            report("PASS" if spread < 0.01 else "FAIL", "clock held steady", f"{min(clocks) / 1e6:.0f}-{max(clocks) / 1e6:.0f} MHz")
            report("PASS" if flags <= {0} else "FAIL", "no throttling while running",
                   f"flags {sorted(hex(f) for f in flags)}, max {max(temps):.1f} C")
        else:
            report("WARN", "no Pi telemetry in the log")
        pre = np.array([r["t_prefix_ns"] for r in rows if r["t_prefix_ns"] and r["fmt"] not in ("jpeg75", "jpeg90", "raw")]) / 1e6
        if pre.size:
            drift = pre[-len(pre) // 4:].mean() / pre[: len(pre) // 4 or 1].mean()
            report("PASS" if 0.97 <= drift <= 1.03 else "WARN", "compute time didn't drift", f"last/first quarter {drift:.3f}, p50 {np.median(pre):.0f} ms")
        ref_key = "prog-t0.6" if cid.startswith(REFINING) else cid
        if ref is not None and ref_key in REFERENCE:
            col, field = REFERENCE[ref_key]
            ok = wrong = 0
            for r in rows:
                i = int(r["sample_id"].split("/")[-1].split(".")[0])
                if bool(ref[col][i]) == (r[field] == r["label"]):
                    ok += 1
                else:
                    wrong += 1
            report("PASS" if wrong == 0 else "WARN", f"predictions match offline {col}", f"{ok} match, {wrong} differ")
        if cid.startswith(REFINING):
            n2 = np.mean([r["stages"] == 2 for r in rows])
            kib = np.mean([r["payload_bytes"] for r in rows]) / 1024
            report("PASS" if rows[0].get("tau") != 0.6 or 0.2 <= n2 <= 0.55 or "-d" in cid else "WARN", "refinement rate is plausible", f"{100 * n2:.0f}% refined, {kib:.1f} KiB mean")
        if cid.startswith("stream"):
            over = [r["refine_bytes_sent"] for r in rows if r["refine_bytes_sent"] > r["refine_bytes_total"]]
            report("PASS" if not over else "FAIL", "stream never sends more than its refinement bits")
            short = [r for r in rows if r["stages"] == 2 and r["refine_bytes_sent"] != r["refine_bytes_total"]]
            report("PASS" if not short else "FAIL", "every refined request got all its bits")
        if rows[0].get("policy") not in (None, "fixed"):
            sw = sum(r["switched"] for r in rows)
            multi = len({r["true_rate_mbit"] for r in rows}) > 1
            report("PASS" if sw > 0 or not multi else "WARN", "controller switched on a changing link", f"{sw} switches, formats {fmts}")
            over = np.median([r["t_control_ns"] for r in rows]) / 1e3
            report("PASS" if over < 1000 else "WARN", "controller overhead is small", f"{over:.0f} us")
    fails, warns = results.count("FAIL"), results.count("WARN")
    print(f"\n{results.count('PASS')} passed, {warns} warnings, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
