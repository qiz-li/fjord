"""One-time offline test of the frozen refinement setting on the ImageNet test split.

The setting is fixed in advance: INT2 at the p99.9 clip first, 2 refinement bits when the first
stage's top-1 confidence is below a fixed threshold, bytes measured at zlib level 1. It passes when

- the lower 95% paired bootstrap bound of its top-1 minus fixed INT4 (MSE clip) is at least -0.30 pp,
- its mean bytes are at most 65% of compressed INT4's at the same zlib level, and
- it is clearly above (lower bound > 0) re-send (MSE and p99.9 first stages) and every feature
  subset at equal bytes.

Rivals are tuned on the test images themselves (gate, threshold) to be as accurate as possible
within refinement's bytes, which favours them. Level 6 figures are reported alongside but do not
decide anything.

`hash` writes results/tables-test.json once with the sha256 of the three test tables. `run` checks
those hashes, evaluates once and writes results/offline-test.md; it refuses if that file exists.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fjord import refine_sweep as rs

RESULTS = rs.RESULTS
TAU = 0.63
LEVEL = 1
N_GRID = 1001  # thresholds per gate when tuning rivals: fine enough to spend the budget closely
TABLES = ("accuracy-imagenet-test.npz", "refine-imagenet-test.npz", "refine-sweep-test.npz")
REQUIRED = ("resend-mse", "resend-p99.9", *[f"subset-{o}{f}" for o in ("fisher", "energy") for f in rs.FRACTIONS])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_tables(results: Path = RESULTS) -> dict[str, str]:
    """Hash the test tables into tables-test.json, once."""
    out = results / "tables-test.json"
    if out.exists():
        raise SystemExit(f"{out} exists; it is written once")
    missing = [f for f in TABLES if not (results / f).exists()]
    if missing:
        raise SystemExit(f"missing test tables: {', '.join(missing)}")
    sums = {f: sha256(results / f) for f in TABLES}
    out.write_text(json.dumps(sums, indent=2) + "\n")
    return sums


def verify_tables(results: Path = RESULTS) -> dict[str, str]:
    path = results / "tables-test.json"
    if not path.exists():
        raise SystemExit(f"{path} missing; hash the test tables first")
    sums = json.loads(path.read_text())
    bad = [f for f in TABLES if f not in sums or sha256(results / f) != sums[f]]
    if bad:
        raise SystemExit(f"test tables changed since they were hashed: {', '.join(bad)}")
    return sums


def evaluate(d: dict, tau: float = TAU, level: int = LEVEL, seed: int = 0, n_grid: int = N_GRID) -> dict:
    """The frozen rule on per-image arrays (the refine-sweep keys), all images scored."""
    z = {6: "z_", 1: "z1_"}[level]
    idx = np.arange(d["hit_first"].size)
    by_name = {s.name: s for s in rs.schemes(level)}
    hits, size = rs.outcome(d, by_name["refine"], "conf", tau, idx)
    int4 = d["hit_int4_mse"].astype(float)
    z4 = float(d[f"{z}int4_mse"].mean())
    budget = float(size.mean())
    lo, hi = rs.bootstrap(hits - int4, seed)
    out = {
        "level": level, "tau": tau, "n": int(idx.size), "top1": 100 * float(hits.mean()), "bytes": budget,
        "refined_share": float((d["conf_first"] < tau).mean()), "int4_top1": 100 * float(int4.mean()),
        "int4_bytes": z4, "vs_int4_pp": 100 * float((hits - int4).mean()), "vs_int4_ci": (lo, hi),
        "bytes_ratio": budget / z4, "rivals": {},
    }
    for name, s in by_name.items():
        if name == "refine":
            continue
        o = rs.best_within(rs.options(d, s, idx, rs.GATES, n_grid), budget)
        h, b = rs.outcome(d, s, o[2], o[3], idx)
        out["rivals"][name] = _versus(hits, h, b, o[2], o[3], seed)
    h, b = mix_at(d, budget, z)
    out["rivals"]["fixed-mix"] = _versus(hits, h, b, "-", float("nan"), seed)
    out["loss_ok"] = lo >= -rs.MAX_LOSS_PP
    out["bytes_ok"] = out["bytes_ratio"] <= rs.MAX_BYTES_RATIO
    out["not_cleared"] = [k for k in REQUIRED if not out["rivals"][k]["clear"]]
    out["rivals_ok"] = not out["not_cleared"]
    out["passed"] = out["loss_ok"] and out["bytes_ok"] and out["rivals_ok"]
    return out


def _versus(hits: np.ndarray, rival: np.ndarray, size: np.ndarray, gate: str, t: float, seed: int) -> dict:
    lo, hi = rs.bootstrap(hits - rival, seed)
    return {"top1": 100 * float(rival.mean()), "bytes": float(size.mean()), "gate": gate, "threshold": float(t),
            "delta_pp": 100 * float((hits - rival).mean()), "ci": (lo, hi), "clear": bool(lo > 0)}


def mix_at(d: dict, budget: float, z: str) -> tuple[np.ndarray, np.ndarray]:
    """Expected correctness of randomly mixing fixed INT2 and INT4 (MSE clips) to spend the budget."""
    low, high = d[f"{z}int2_mse"].mean(), d[f"{z}int4_mse"].mean()
    p = float(np.clip((budget - low) / (high - low), 0, 1))
    hits = (1 - p) * d["hit_int2_mse"].astype(float) + p * d["hit_int4_mse"].astype(float)
    return hits, (1 - p) * d[f"{z}int2_mse"] + p * d[f"{z}int4_mse"]


def cross_checks(d: dict, acc: dict, refine: dict) -> list[str]:
    """Agreement between the three test tables on the representations they share."""
    pairs = ((acc, "layer2/fp32/-", "hit_fp32"), (acc, "layer2/int2/p99.9", "hit_first"),
             (acc, "layer2/int2/mse", "hit_int2_mse"), (acc, "layer2/int4/mse", "hit_int4_mse"),
             (refine, "hit_first", "hit_first"), (refine, "hit_second", "hit_refined"))
    lines = []
    for table, key, ours in pairs:
        if key not in table or table[key].size != d[ours].size:
            lines.append(f"{key} vs {ours}: not comparable")
            continue
        lines.append(f"{key} vs {ours}: {100 * (table[key] == d[ours]).mean():.2f}% of images agree")
    return lines


def render(primary: dict, secondary: dict, d: dict, checks: list[str], sums: dict[str, str]) -> str:
    p = primary
    lo, hi = p["vs_int4_ci"]
    lines = ["# Offline test of the frozen refinement setting", "",
             f"{p['n']} ImageNet validation test images, scored once. Threshold {p['tau']} on the first stage's "
             f"confidence; bytes at zlib level {p['level']}. Rivals tuned on these images at refinement's bytes.", "",
             "## Tables", ""]
    lines += [f"- `{f}` sha256 `{h}`" for f, h in sums.items()]
    lines += ["", "## Cross-checks", ""] + [f"- {c}" for c in checks]
    for r in (primary, secondary):
        lo_r, hi_r = r["vs_int4_ci"]
        lines += ["", f"## zlib level {r['level']}{'' if r is primary else ' (reported only)'}", "",
                  f"- Refinement: {r['top1']:.2f}% at {r['bytes'] / 1024:.1f} KiB, {100 * r['refined_share']:.1f}% refined.",
                  f"- Fixed INT4 (MSE clip): {r['int4_top1']:.2f}% at {r['int4_bytes'] / 1024:.1f} KiB.",
                  f"- Refinement minus INT4: {r['vs_int4_pp']:+.2f} pp [{lo_r:+.2f}, {hi_r:+.2f}]; "
                  f"bytes {r['bytes_ratio']:.3f} of INT4.", "",
                  "| Rival | Top-1 | KiB | Gate | Refinement above it, pp | 95% CI | Clearly above? |",
                  "|---|---:|---:|---|---:|---|---|"]
        for name, v in r["rivals"].items():
            a, b = v["ci"]
            lines.append(f"| {name} | {v['top1']:.2f} | {v['bytes'] / 1024:.1f} | {v['gate']} | {v['delta_pp']:+.2f} | "
                         f"[{a:+.2f}, {b:+.2f}] | {'yes' if v['clear'] else 'no'} |")
    lines += ["", "## Plain formats", "", "| Format | Top-1 | Mean KiB (level 1) | Mean KiB (level 6) |", "|---|---:|---:|---:|"]
    for name, key in (("INT2 p99.9 (first stage)", "first"), ("INT2 MSE", "int2_mse"), ("INT4 MSE", "int4_mse"),
                      ("INT4 p99.9", "int4_p"), ("JPEG Q75", "jpeg75"), ("JPEG Q90", "jpeg90")):
        lines.append(f"| {name} | {100 * d[f'hit_{key}'].mean():.2f} | {d[f'z1_{key}'].mean() / 1024:.1f} | "
                     f"{d[f'z_{key}'].mean() / 1024:.1f} |")
    lines.append(f"| FP32 | {100 * d['hit_fp32'].mean():.2f} | - | - |")
    lines += ["", "## Rule", "",
              f"- Lower 95% bound vs INT4: {lo:+.2f} pp (needs at least {-rs.MAX_LOSS_PP:+.2f}): {_ok(p['loss_ok'])}.",
              f"- Bytes vs INT4 at level {p['level']}: {p['bytes_ratio']:.3f} (needs at most {rs.MAX_BYTES_RATIO}): "
              f"{_ok(p['bytes_ok'])}.",
              f"- Clearly above re-send and every feature subset at equal bytes: {_ok(p['rivals_ok'])}. "
              f"Not cleared: {', '.join(p['not_cleared']) or 'none'}.", "",
              verdict_line(p)]
    return "\n".join(lines) + "\n"


def _ok(flag: bool) -> str:
    return "pass" if flag else "fail"


def verdict_line(result: dict) -> str:
    return f"**Verdict: {'PASS' if result['passed'] else 'FAIL'}**"


def run(results: Path = RESULTS) -> str:
    out = results / "offline-test.md"
    if out.exists():
        raise SystemExit(f"{out} exists; the offline test is run once")
    sums = verify_tables(results)
    d = dict(np.load(results / "refine-sweep-test.npz"))
    if d["reserved"].any():
        raise SystemExit("test tables reserve images; channel orderings must come from dev")
    checks = cross_checks(d, dict(np.load(results / "accuracy-imagenet-test.npz")),
                          dict(np.load(results / "refine-imagenet-test.npz")))
    text = render(evaluate(d, level=LEVEL), evaluate(d, level=6), d, checks, sums)
    out.write_text(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("hash", "run"))
    args = ap.parse_args()
    if args.command == "hash":
        print(json.dumps(write_tables(), indent=2))
    else:
        print(run())


if __name__ == "__main__":
    main()
