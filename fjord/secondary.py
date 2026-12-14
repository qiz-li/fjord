"""Reported analyses of night D's non-dynamics runs (they do not change the verdict): the 300-packet buffer
sensitivity and the JPEG Q75 baseline. Same plug-in estimate and bootstrap as uplink_criteria; night D's
repetition 0 only (the planned single repetition), against the confirmatory nights' 170-packet cells.

    python -m fjord.secondary shared3_dynamics shared3 --tables test
"""
import argparse
from pathlib import Path

import numpy as np

from fjord import uplink_criteria as uc

BUFFER = 300
SENS_POLICIES = ("pull-load", "int4", "int2-p999")
SENS_NS = (12, 24, 32)


def boot_cells(name: str, results: Path, t: uc.Tables, reps: set[int] | None, st_b: dict, n_boot: int, seed: int):
    """(data, {(disc, buffer): (point A [policy, N], boot A [resample, policy, N])}) of an experiment."""
    vs = uc.read_verdicts(name, results)
    invalid = [s for v in vs for s in v["invalid_runs"]]
    covered = {v["rep"] for v in vs if v["valid"]}
    reps = covered if reps is None else reps & covered
    data = uc.load(name, results, invalid, set(t.hits) | set(uc.PULLS) | {uc.ADAPTIVE}, reps=reps)
    times = uc.unit_draws(len(data.reps), data.per_night, n_boot, np.random.default_rng(seed))
    st = uc.image_stats(t)
    out = {}
    for disc in data.discs:
        for buf in sorted({k[5] for k in data.frames if k[0] == disc}, key=lambda b: b or 0):
            c = uc.counts(data, t, disc, buffer=buf)
            out[disc, buf] = (uc.estimate(c.sum(2), st, data.policies), uc.boot_estimate(times, c, st_b, data.policies))
    return data, out


def cell(data, cells, disc, buf, policy, n):
    if (disc, buf) not in cells or policy not in data.policies or n not in data.ns:
        return None
    a, b = cells[disc, buf]
    i, j = data.policies.index(policy), data.ns.index(n)
    return None if not np.isfinite(a[i, j]) else (a[i, j], b[:, i, j])


def fmt(x):
    if x is None:
        return "-"
    a, b = x
    lo, hi = uc.interval(b)
    return f"{100 * a:.2f} [{100 * lo:.2f}, {100 * hi:.2f}]"


def diff(x, y):
    if x is None or y is None:
        return None
    return x[0] - y[0], x[1] - y[1]


def fmt_pp(x):
    if x is None:
        return "-"
    a, b = x
    lo, hi = uc.interval(b)
    return f"{100 * a:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"


def report(night: str, main: str, results: Path = uc.RESULTS, which: str = "test", rep: int = 0,
           n_boot: int = uc.N_BOOT, seed: int = uc.SEED) -> str:
    t = uc.Tables.load(results, which)
    st_b, _ = uc.draws(t, 1, 1, n_boot, seed)  # one image resample per bootstrap draw, shared by every cell
    dn, dc = boot_cells(night, results, t, {rep}, st_b, n_boot, seed + 1)
    mn, mc = boot_cells(main, results, t, None, st_b, n_boot, seed + 2)
    lines = [f"# Secondary analyses: {night} (repetition {rep}) against {main}", "",
             f"Tables: **{t.which}**, {t.n} images. Reported only; they do not change the verdict. A % with 95% bootstrap "
             f"intervals over images and (night, block) units ({n_boot} resamples, the image resample shared by every cell). "
             f"{main} cells pool its nights {mn.reps}; {night} uses repetition {rep} only.", "",
             f"## {BUFFER}-packet buffer sensitivity", "",
             "| Discipline | Policy | N | A at 170 | A at 300 | 300 minus 170, pp |", "|---|---|---:|---|---|---|"]
    for disc in uc.layout.DISCIPLINES:
        for policy in SENS_POLICIES:
            for n in SENS_NS:
                a170, a300 = cell(mn, mc, disc, None, policy, n), cell(dn, dc, disc, BUFFER, policy, n)
                lines.append(f"| {disc} | {policy} | {n} | {fmt(a170)} | {fmt(a300)} | {fmt_pp(diff(a300, a170))} |")
    lines += ["", f"Pull-load minus the better of int4 and int2-p999 at the same buffer, pp:", "",
              "| Discipline | N | At 170 | At 300 |", "|---|---:|---|---|"]
    for disc in uc.layout.DISCIPLINES:
        for n in SENS_NS:
            row = []
            for data, cells, buf in ((mn, mc, None), (dn, dc, BUFFER)):
                pl = cell(data, cells, disc, buf, "pull-load", n)
                fixed = [x for x in (cell(data, cells, disc, buf, p, n) for p in ("int4", "int2-p999")) if x is not None]
                best = max(fixed, key=lambda x: x[0]) if fixed else None
                row.append(fmt_pp(diff(pl, best)))
            lines.append(f"| {disc} | {n} | {row[0]} | {row[1]} |")
    ns = sorted({k[2] for k in dn.frames if k[1] == "jpeg75" and k[5] is None})
    lines += ["", "## JPEG Q75 baseline", "",
              f"Offline accuracy: JPEG Q75 {100 * t.hits['jpeg75'].mean():.2f}%, JPEG Q90 {100 * t.hits['jpeg90'].mean():.2f}%, "
              f"INT4 {100 * t.hits['int4'].mean():.2f}%.", "",
              "| Discipline | N | JPEG Q75 | JPEG Q90 | Pull-load | Pull-load minus JPEG Q75, pp |", "|---|---:|---|---|---|---|"]
    for disc in uc.layout.DISCIPLINES:
        for n in ns:
            j75 = cell(dn, dc, disc, None, "jpeg75", n)
            j90, pl = cell(mn, mc, disc, None, "jpeg90", n), cell(mn, mc, disc, None, "pull-load", n)
            lines.append(f"| {disc} | {n} | {fmt(j75)} | {fmt(j90)} | {fmt(pl)} | {fmt_pp(diff(pl, j75))} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("night")
    ap.add_argument("main")
    ap.add_argument("--tables", choices=("dev", "test"), default="dev")
    ap.add_argument("--rep", type=int, default=0)
    args = ap.parse_args()
    text = report(args.night, args.main, which=args.tables, rep=args.rep)
    out = uc.RESULTS / f"secondary-{args.night}-{args.tables}.md"
    out.write_text(text)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
