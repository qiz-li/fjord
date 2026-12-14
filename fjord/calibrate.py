"""Calibration and power of the shared3 rules on synthetic nights.

Each simulation builds a full results directory of synthetic runs (both disciplines, three nights, every rule policy
on the grid, INT4 also at 5 and 7, doubled blocks at 28 and 32) and scores it with `uplink_criteria.score`, exactly as
the real nights will be scored.

- **Noise.** By default the earlier single-Pi night (`results/runs/uplink`, old `nNN__policy__rR` stems) supplies the
  noise: every (policy, N) cell's blocks, with each frame's answer times, are a population of block patterns. A
  synthetic block is one of them, drawn at random, with its sensors subsampled (or topped up by resampling) to the
  run's N. So correlation between the sensors of a block, and between blocks, is the measured one. With the old night
  the block pattern comes from the same policy's cell whose level is closest above the truth (below).
- **Shared3 noise.** `--noise NAME` pointing at a shared3-format directory (`results/runs/NAME`, stems with a
  discipline) uses per-(discipline, policy, N) block patterns instead, every night and copy of a cell pooled
  (main-buffer runs only; missed frames count as dropped, inactive rows are left out). A synthetic (discipline,
  policy, N) cell draws from the measured cell of the same discipline, policy and N. Fallbacks, in order: the
  nearest measured N of that discipline and policy (the larger on a tie, so sensors are subsampled rather than
  topped up); if the discipline has no run of that policy, both disciplines pooled; if neither has the policy, the
  nearest related policy (POLICY_FALLBACK) by the same rules. Every fallback used is listed in the report.
- **Truth.** Each synthetic cell has a true A(policy, N). A drawn frame is kept, made late (with probability q) or made
  ideal, answered and refined in time (with probability r); the plug-in A is linear in both, so q or r sets the cell's
  expected A to the truth exactly. With the old night the block pattern comes from the same policy's cell whose own A
  is closest above the truth, so q stays small. Truth curves come from the simulator's prediction (`shared3-prediction.json`, its
  timing shares scored on the tables) when present, else from the noise night itself.
- **Images.** The true accuracies are the tables' own. Each simulation scores against tables resampled by image (each
  frame keeps its confidence group), so image sampling noise is in the data as well as in the bootstrap.
- **Scenarios.** Truth at each rule's boundary: H1 with C(pull-load) exactly max(1.25 x C(int4), C(int4) + 3) (the
  pull-load curve is stretched along N); H2a with the worst-N gain over the best fixed policy exactly -1.0 pp; H2b with
  the mean gain exactly 0; H2c with A(pull-load) - A(pull) at N = 32 exactly 1.0 pp (set in all three boundary
  scenarios, since it touches only pull at N = 32). Power: the predicted curves unchanged.

The pass share at a boundary is the type-I rate (a "clear" rule should pass in at most 2.5% of simulations); at the
predicted effects it is the power. `--controller-lo-q` (one or more percentiles) and `--floor-lo-q` set the
percentiles of H2c's and H2a's one-sided lower bounds passed to the scorer; with several controller percentiles each
synthetic night is scored once per percentile (same data, same bootstrap seed) and H2c's type-I is reported for each.
Writes results/shared3-calibration.md (and the rates as .json).
"""

import argparse
import json
import math
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fjord import layout
from fjord.shared_link import INT4_EXTRA, RULE_GRID, capacity_of

RESULTS = Path(__file__).resolve().parent.parent / "results"
NOISE = "uplink"
FIXED = ("int2-mse", "int2-p999", "int4")
PULLS = ("pull", "pull-load")
POLICIES = FIXED + PULLS
DOUBLED = {"pull-load", "int2-mse", "int2-p999"}  # two copies (32 blocks) at the doubled Ns
DOUBLED_NS = (28, 32)
DEVICES = ("fjord2", "fjord3")
BLOCKS = 16
TICKS = 6
NIGHTS = 3
DEADLINE_MS = 500.0
CONF_GROUPS = (0.63, 0.39)
RATIO, PLUS = 1.25, 3.0
TOLERANCE_PP = 0.5
MARGIN = -0.010  # H2a, as a fraction
CONTROLLER = 0.010  # H2c
TYPE1 = 0.025
ON_MS, REFINED_MS, LATE_MS = 350.0, 450.0, 900.0  # times given to frames made ideal or late
KIND = {"int2-mse": "int2-mse", "int2-p999": "first", "int4": "int4", "pull": "first", "pull-load": "first"}
RULES = ("capacity", "floor", "mean_gain", "controller")
TARGET = {"h1": "capacity", "h2a": "floor", "h2b": "mean_gain"}
SCENARIOS = ("h1", "h2a", "h2b", "power")
OUTER = 100
N_BOOT = 1000
LO_Q = 2.5  # default percentile of the H2a and H2c lower bounds
POLICY_FALLBACK = {"pull-load": ("pull",), "pull": ("pull-load",), "int2-mse": ("int2-p999", "int4"), "int2-p999": ("int2-mse", "int4"),
                   "int4": ("int2-mse", "int2-p999")}


@dataclass
class Population:
    """Per-image correctness and first-stage confidence, the same fields as `uplink_criteria.Tables`."""
    hits: dict
    first: np.ndarray
    second: np.ndarray
    conf: np.ndarray

    @classmethod
    def of(cls, t) -> "Population":
        return cls({k: np.asarray(v, bool) for k, v in t.hits.items()}, np.asarray(t.first, bool), np.asarray(t.second, bool), np.asarray(t.conf))

    @property
    def group(self) -> np.ndarray:
        return np.where(self.conf >= CONF_GROUPS[0], 0, np.where(self.conf >= CONF_GROUPS[1], 1, 2))

    def resample(self, rng: np.random.Generator) -> "Population":
        i = rng.integers(0, self.conf.size, self.conf.size)
        return Population({k: v[i] for k, v in self.hits.items()}, self.first[i], self.second[i], self.conf[i])

    def stats(self) -> dict:
        g = self.group
        w = np.array([(g == k).mean() for k in range(3)])
        mean = lambda x, k: float(x[g == k].mean()) if (g == k).any() else 0.0
        a1, a2 = np.array([mean(self.first, k) for k in range(3)]), np.array([mean(self.second, k) for k in range(3)])
        acc = {"int2-mse": float(self.hits["int2-mse"].mean()), "int2-p999": float(self.hits["int2-p999"].mean()),
               "int4": float(self.hits["int4"].mean())}
        return dict(w=w, a1=a1, a2=a2, acc=acc, ideal_pull=float(w[0] * a1[0] + w[1] * a2[1] + w[2] * a2[2]))


def plugin(st: dict, policy: str, on_time: float, first=None, refined=None) -> float:
    """A (fraction) from timing shares: fixed policies accuracy x on-time share; pull policies per confidence group
    weight x ((first - refined) x first-stage accuracy + refined x refined accuracy)."""
    if policy in FIXED:
        return st["acc"][policy] * on_time
    f = np.array([on_time if x is None else x for x in first])
    r = np.array([0.0 if x is None else x for x in refined])
    return float((st["w"] * ((f - r) * st["a1"] + r * st["a2"])).sum())


def ideal(st: dict, policy: str) -> float:
    return st["acc"][policy] if policy in FIXED else st["ideal_pull"]


# ---- noise model -------------------------------------------------------------------------------------------------

def load_noise(name: str = NOISE, results: Path = RESULTS, policies=POLICIES) -> dict:
    """{(disc, policy, N): {field: array [block, sensor, tick]}} over the scored blocks of every repetition (and copy)
    of the night. disc is None for old single-Pi stems. For shared3 stems every (policy, N) is also pooled over the
    disciplines under disc None. Fields: image, t_first, t_refined (NaN when there was none), pulled, declined,
    dropped (missed frames count as dropped). Missing rows are dropped; inactive rows are left out."""
    runs: dict = {}
    for p in sorted((results / "runs" / name).glob("*.jsonl")):
        info = layout.parse_stem(p.stem)
        if not info or info["policy"] not in policies or info["dynamics"] or not info["n"] or info["n"] < 2 or info["buffer"] is not None:
            continue
        rows = [r for r in (json.loads(x) for x in p.read_text().splitlines() if x.strip()) if r.get("active", True) is not False]
        if not rows:
            continue
        n = info["n"]
        blocks = max(r["block"] for r in rows)
        ticks = max(r["tick"] for r in rows) + 1
        shape = (blocks, n, ticks)
        out = dict(image=np.zeros(shape, np.int64), t_first=np.full(shape, np.nan), t_refined=np.full(shape, np.nan),
                   pulled=np.zeros(shape, bool), declined=np.zeros(shape, bool), dropped=np.ones(shape, bool))
        for r in rows:
            if r["block"] < 1 or r["sensor"] >= n:
                continue
            at = (r["block"] - 1, r["sensor"], r["tick"])
            out["image"][at] = r["image"]
            out["dropped"][at] = bool(r.get("dropped")) or bool(r.get("missed")) or r.get("t_first_ms") is None
            for k in ("t_first", "t_refined"):
                v = r.get(f"{k}_ms")
                out[k][at] = np.nan if v is None or out["dropped"][at] else v
            out["pulled"][at], out["declined"][at] = bool(r.get("pulled")), bool(r.get("declined"))
        runs.setdefault((info["disc"], info["policy"], n), []).append(out)
    for disc, policy, n in [k for k in runs if k[0] is not None]:
        runs.setdefault((None, policy, n), []).extend(runs[disc, policy, n])
    return {key: concat(blocks) for key, blocks in runs.items()}


def concat(blocks: list[dict]) -> dict:
    """Blocks of several runs of one cell stacked; runs with fewer ticks than the most common are left out."""
    ticks = max({b["t_first"].shape[2] for b in blocks}, key=[b["t_first"].shape[2] for b in blocks].count)
    same = [b for b in blocks if b["t_first"].shape[2] == ticks]
    return {k: np.concatenate([b[k] for b in same]) for k in same[0]}


def by_n(pool: dict) -> bool:
    """True for shared3 noise (cells have a discipline): block patterns are matched by discipline, policy and N."""
    return any(k[0] is not None for k in pool)


def resolve(pool: dict, disc: str, policy: str, n: int) -> tuple:
    """The shared3 noise cell for a synthetic (disc, policy, N): the same discipline and policy at the nearest N (the
    larger on a tie); both disciplines pooled when the discipline has no run of the policy; then related policies."""
    for p in (policy, *POLICY_FALLBACK.get(policy, ())):
        for d in (disc, None):
            ns = [k[2] for k in pool if k[:2] == (d, p)]
            if ns:
                return d, p, min(ns, key=lambda m: (abs(m - n), -m))
    raise KeyError(f"no noise cell for {policy}")


def frame_shares(cell: dict, group: np.ndarray, deadline: float = DEADLINE_MS) -> dict:
    """Timing shares of a pool cell's scored ticks (tick 0 of each block is not scored)."""
    sl = (slice(None), slice(None), slice(1, None))
    first = np.nan_to_num(cell["t_first"][sl], nan=np.inf) <= deadline
    refined = first & (np.nan_to_num(cell["t_refined"][sl], nan=np.inf) <= deadline)
    g = group[cell["image"][sl]]
    return dict(on_time=float(first.mean()), first=[float(first[g == k].mean()) if (g == k).any() else None for k in range(3)],
                refined=[float(refined[g == k].mean()) if (g == k).any() else None for k in range(3)])


def pool_levels(pool: dict, pop: Population) -> dict:
    """{(disc, policy, N): A of the cell's own frames on the population tables}."""
    st, g = pop.stats(), pop.group
    return {key: plugin(st, key[1], **frame_shares(cell, g)) for key, cell in pool.items()}


# ---- truth curves ------------------------------------------------------------------------------------------------

def cells(n_grid=RULE_GRID) -> list[tuple[str, int, int]]:
    """(policy, N, copies) of one discipline in one night."""
    out = [(p, n, 2 if p in DOUBLED and n in DOUBLED_NS else 1) for p in POLICIES for n in n_grid]
    return out + [("int4", n, 1) for n in INT4_EXTRA]


def interp(curve: dict, x: float, top: float) -> float:
    """Linear interpolation over N, extrapolated linearly from the last two points, clipped to [0, top]."""
    ns = sorted(curve)
    if x <= ns[-1]:
        return float(np.clip(np.interp(x, ns, [curve[n] for n in ns]), 0.0, top))
    a, b = ns[-2], ns[-1]
    return float(np.clip(curve[b] + (curve[b] - curve[a]) * (x - b) / (b - a), 0.0, top))


def base_truth(pop: Population, disc: str, prediction: dict | None, levels: dict) -> dict:
    """{policy: {N: A}} for one discipline: the prediction's timing shares scored on the population tables, else the
    noise night's own cell levels (INT4 at 5 and 7 interpolated when absent)."""
    st = pop.stats()
    truth: dict = {p: {} for p in POLICIES}
    if prediction:
        for r in prediction["rows"]:
            if r.get("discipline") == disc and r["policy"] in POLICIES and r.get("shares"):
                s = r["shares"]
                truth[r["policy"]][r["n"]] = plugin(st, r["policy"], s["on_time"], s.get("first"), s.get("refined"))
    for p in POLICIES:
        mine = [k for k in levels if k[1] == p and k[0] == disc] or [k for k in levels if k[1] == p and k[0] is None]
        own = {k[2]: levels[k] for k in mine}
        for n in [n for q, n, _ in cells() if q == p]:
            if n not in truth[p]:
                src = {**own, **truth[p]}
                truth[p][n] = src[n] if n in src else interp(src, n, ideal(st, p))
    return {p: {n: a for n, a in v.items() if n in RULE_GRID or (p == "int4" and n in INT4_EXTRA)} for p, v in truth.items()}


def capacity(curve: dict, ref: float, ns=None) -> float:
    ns = sorted(curve) if ns is None else ns
    return capacity_of(ns, [100 * curve[n] for n in ns], 100 * ref, TOLERANCE_PP)


def gains(truth: dict) -> np.ndarray:
    return np.array([truth["pull-load"][n] - max(truth[p][n] for p in FIXED) for n in RULE_GRID])


def stretch(curve: dict, s: float, top: float) -> dict:
    return {n: interp(curve, n * s, top) for n in curve}


def scenario(name: str, base: dict, st: dict) -> tuple[dict | None, dict]:
    """Truth curves for one scenario, and a description of what was set. None when the boundary cannot be built."""
    t = {p: dict(v) for p, v in base.items()}
    ref, top = st["acc"]["int4"], st["ideal_pull"]
    info: dict = {}
    if name == "h1":
        c4 = capacity(t["int4"], ref)
        if not 0 < c4 < math.inf:
            return None, dict(reason=f"C(int4) = {c4} is not a finite positive capacity")
        target = max(RATIO * c4, c4 + PLUS)
        f = lambda s: capacity(stretch(base["pull-load"], s, top), ref)
        lo, hi = 0.05, 20.0
        if not (f(lo) > target > f(hi)):
            return None, dict(reason=f"cannot stretch pull-load to capacity {target:.2f}", c4=c4)
        for _ in range(60):
            mid = math.sqrt(lo * hi)
            lo, hi = (mid, hi) if f(mid) > target else (lo, mid)
        t["pull-load"] = stretch(base["pull-load"], hi, top)
        info = dict(c4=c4, target=target, c_load=capacity(t["pull-load"], ref), stretch=hi)
    elif name in ("h2a", "h2b"):
        g = gains(t)
        shift = (g.min() - MARGIN) if name == "h2a" else g.mean()
        t["pull-load"] = {n: a - shift for n, a in t["pull-load"].items()}
        info = dict(shift_pp=100 * float(shift))
    elif name != "power":
        raise ValueError(f"unknown scenario {name!r}")
    if name != "power":
        t["pull"] = {**t["pull"], 32: t["pull-load"][32] - CONTROLLER}
    for p in t:
        t[p] = {n: float(np.clip(a, 0.0, ideal(st, p))) for n, a in t[p].items()}
    g = gains(t)
    info |= dict(c4=capacity(t["int4"], ref), c_load=capacity(t["pull-load"], ref), worst_gain_pp=100 * float(g.min()),
                 mean_gain_pp=100 * float(g.mean()), controller_pp=100 * (t["pull-load"][32] - t["pull"][32]))
    return t, info


# ---- synthetic runs ----------------------------------------------------------------------------------------------

def source(policy: str, target: float, levels: dict) -> tuple:
    """The same policy's noise cell (old night) whose level is closest above the target (else the highest)."""
    mine = {k: a for k, a in levels.items() if k[1] == policy and k[0] is None}
    above = {k: a for k, a in mine.items() if a >= target}
    return min(above, key=above.get) if above else max(mine, key=mine.get)


def synth_cell(rng: np.random.Generator, cell: dict, n: int, blocks: int, q: float, r: float, pull: bool, group: np.ndarray) -> dict:
    """[block, sensor, tick] arrays for one synthetic run of `blocks` blocks (plus a warm-up block 0): blocks drawn from
    the noise cell, sensors subsampled or topped up to n, each frame then made late with probability q or ideal with r."""
    nb, ns, ticks = cell["t_first"].shape
    pick = rng.integers(0, nb, blocks + 1)
    sens = np.stack([rng.permutation(ns)[:n] if n <= ns else np.concatenate([np.arange(ns), rng.integers(0, ns, n - ns)])
                     for _ in range(blocks + 1)])
    take = lambda a: a[pick[:, None], sens]
    out = {k: take(v).copy() for k, v in cell.items()}
    u = rng.random(out["t_first"].shape)
    late, good = u < q, (u >= q) & (u < q + r)
    out["t_first"][late], out["t_refined"][late] = LATE_MS, np.nan
    out["pulled"][late] = out["declined"][late] = out["dropped"][late] = False
    out["t_first"][good], out["dropped"][good], out["declined"][good] = ON_MS, False, False
    refine = good & (group[out["image"]] != 0) if pull else np.zeros_like(good)
    out["pulled"][good] = refine[good]
    out["t_refined"][good] = np.where(refine[good], REFINED_MS, np.nan)
    return out


def mixture(target: float, level: float, top: float) -> tuple[float, float]:
    """(q, r) that move a cell at `level` to an expected `target` (top = A of ideal frames)."""
    if target <= level:
        return (1.0 - target / level if level > 0 else 0.0), 0.0
    return 0.0, (target - level) / (top - level) if top > level else 0.0


def remap(rng: np.random.Generator, images: np.ndarray, pop_group: np.ndarray, sample_group: np.ndarray) -> np.ndarray:
    """Each frame's image replaced by a random image of the same confidence group in the resampled tables."""
    out = np.empty_like(images)
    g = pop_group[images]
    for k in range(3):
        idx = np.nonzero(sample_group == k)[0]
        m = g == k
        if m.any():
            out[m] = rng.choice(idx, m.sum()) if idx.size else rng.integers(0, sample_group.size, m.sum())
    return out


ROW = ('{{"run_id": "{run_id}", "policy": "{policy}", "n": {n}, "rep": {rep}, "discipline": "{disc}", "copy": {copy}, '
       '"attempt_k": 0, "block": {block}, "tick": {tick}, "scored": {scored}, "image": {image}, "active": true, "dropped": {dropped}, '
       '"missed": false, "error": null, "wall_due": {wall}, "t_first_ms": {t1}, "t_refined_ms": {t2}, "pulled": {pulled}, '
       '"declined": {declined}, "confidence_first": {conf}, "pred_first": {p1}, "pred_final": {p2}, "label": 0, "payload_bytes": 0, '
       '"tick_late_ms": 0.0, "t_compute_ms": 300.0, "kind_sent": "{kind}", "sensor": {sensor}, "real": {real}, "device": "{device}"}}')


def write_run(path: Path, arr: dict, sample: Population, disc: str, policy: str, n: int, rep: int, copy: int, t0: float) -> None:
    stem = layout.stem(disc, n, policy, rep, copy)
    rid = layout.run_id(stem, 0)
    real = {s: d for d, s in layout.real_slots(n, rep, list(DEVICES)).items()}
    kind = KIND[policy]
    hit1 = sample.hits[policy] if policy in FIXED and policy != "int2-p999" else sample.first
    js = lambda x: "null" if np.isnan(x) else f"{x:.3f}"
    jb = lambda x: "true" if x else "false"
    lines = []
    nb, _, ticks = arr["t_first"].shape
    for b in range(nb):
        for s in range(n):
            for k in range(ticks):
                i = int(arr["image"][b, s, k])
                drop = bool(arr["dropped"][b, s, k])
                t1, t2 = (np.nan, np.nan) if drop else (arr["t_first"][b, s, k], arr["t_refined"][b, s, k])
                p1 = -1 if drop else (0 if hit1[i] else 1)
                p2 = p1 if np.isnan(t2) else (0 if sample.second[i] else 1)
                lines.append(ROW.format(run_id=rid, policy=policy, n=n, rep=rep, disc=disc, copy=copy, block=b, tick=k,
                                        scored=jb(b > 0 and k > 0), image=i, dropped=jb(drop), wall=f"{t0 + b * 7.0 + 1.0 + k:.3f}",
                                        t1=js(t1), t2=js(t2), pulled=jb(arr["pulled"][b, s, k] and not drop),
                                        declined=jb(arr["declined"][b, s, k] and not drop), conf=f"{sample.conf[i]:.6f}", p1=p1, p2=p2,
                                        kind=kind, sensor=s, real=jb(s in real), device=real.get(s, "fjord")))
    path.write_text("\n".join(lines) + "\n")


def synthesize(root: Path, name: str, truths: dict, pool: dict, levels: dict, pop: Population, sample: Population,
               rng: np.random.Generator, nights: int | None = None, blocks: int | None = None) -> list[Path]:
    """Writes results/runs/<name>/ under root for {disc: truth curves}, and a validity verdict per night. Returns the
    verdict paths. nights and blocks default to NIGHTS and BLOCKS."""
    nights, blocks = nights or NIGHTS, blocks or BLOCKS
    runs = root / "runs" / name
    runs.mkdir(parents=True, exist_ok=True)
    st, pg, sg = pop.stats(), pop.group, sample.group
    matched = by_n(pool)
    for disc, truth in truths.items():
        for rep in range(nights):
            for policy, n, copies in cells():
                target = truth[policy][n]
                key = resolve(pool, disc, policy, n) if matched else source(policy, target, levels)
                q, r = mixture(target, levels[key], ideal(st, policy))
                for copy in range(copies):
                    arr = synth_cell(rng, pool[key], n, blocks, q, r, policy in PULLS, pg)
                    arr["image"] = remap(rng, arr["image"], pg, sg)
                    write_run(runs / f"{layout.stem(disc, n, policy, rep, copy)}.jsonl", arr, sample, disc, policy, n, rep, copy,
                              1.8e9 + 1e5 * rep)
    verdicts = []
    for rep in range(nights):
        v = runs / f"validity-r{rep}.json"
        v.write_text(json.dumps(dict(valid=True, invalid_runs=[]), indent=1) + "\n")
        verdicts.append(v)
    return verdicts


# ---- simulation loop ---------------------------------------------------------------------------------------------

STATE: dict = {}


def init_worker(state: dict) -> None:
    STATE.clear()
    STATE.update(state)


def default_score(name, **kw):
    from fjord import uplink_criteria
    return uplink_criteria.score(name, **kw)


def default_tables(sample: Population):
    from fjord import uplink_criteria
    return uplink_criteria.Tables(sample.hits, sample.first, sample.second, sample.conf)


def one(job: tuple) -> dict:
    """One outer simulation: synthesize, score, keep each discipline's rule statuses and outcome. With several
    controller percentiles the same synthetic night is scored once per percentile; the first is the main result."""
    scen, k, seed, n_boot = job
    s = STATE
    qs, floor_q = tuple(s.get("controller_lo_q", (LO_Q,))), s.get("floor_lo_q", LO_Q)
    rng = np.random.default_rng([seed, SCENARIOS.index(scen) if scen in SCENARIOS else 99, k])
    sample = s["pop"].resample(rng)
    root = Path(tempfile.mkdtemp(prefix="fjord-calib-", dir=s.get("tmp")))
    try:
        name = "calib"
        verdicts = synthesize(root, name, s["truths"][scen], s["pool"], s["levels"], s["pop"], sample, rng)
        tables = s.get("tables", default_tables)(sample)
        res = {q: s.get("score", default_score)(name, verdicts=verdicts, results=root, which="dev", n_boot=n_boot, seed=seed * 100003 + k,
                                                tables=tables, controller_lo_q=q, floor_lo_q=floor_q) for q in qs}
    finally:
        shutil.rmtree(root, ignore_errors=True)
    out = {}
    for disc, d in res[qs[0]]["disciplines"].items():
        out[disc] = dict(outcome=d.get("outcome"), **{r: (d.get("rules", {}).get(r) or {}).get("status") for r in RULES})
    by_q = {q: {disc: (d.get("rules", {}).get("controller") or {}).get("status") for disc, d in r["disciplines"].items()} for q, r in res.items()}
    return dict(scenario=scen, k=k, result=out, controller_by_q=by_q)


def passed(rule: str, status: str | None) -> bool:
    return status == "clear" if rule == "capacity" else status in ("clear", "pass")


def prepare(noise: str = NOISE, results: Path = RESULTS, prediction: Path | None = None, pop: Population | None = None,
            scenarios=SCENARIOS) -> dict:
    """Noise pool, its levels, each scenario's truth per discipline, and (shared3 noise) the fallbacks used."""
    if pop is None:
        from fjord import uplink_criteria
        pop = Population.of(uplink_criteria.Tables.load(results, which="dev"))
    pool = load_noise(noise, results)
    if not pool:
        raise SystemExit(f"no noise runs in {results / 'runs' / noise}")
    levels = pool_levels(pool, pop)
    pred_path = prediction if prediction is not None else results / "shared3-prediction.json"
    pred = json.loads(pred_path.read_text()) if pred_path and Path(pred_path).is_file() else None
    st = pop.stats()
    truths, info = {}, {}
    for scen in scenarios:
        truths[scen], info[scen] = {}, {}
        for disc in layout.DISCIPLINES:
            t, i = scenario(scen, base_truth(pop, disc, pred, levels), st)
            info[scen][disc] = i
            if t is not None:
                truths[scen][disc] = t
    fallbacks = []
    if by_n(pool):
        for disc in layout.DISCIPLINES:
            for policy, n, _ in cells():
                got = resolve(pool, disc, policy, n)
                if got != (disc, policy, n):
                    fallbacks.append(f"{disc} {policy} N={n}: " + ("both disciplines pooled, " if got[0] is None else "") + f"{got[1]} N={got[2]}")
    return dict(pop=pop, pool=pool, levels=levels, truths=truths, info=info, prediction=str(pred_path) if pred else None,
                matched=by_n(pool), fallbacks=fallbacks)


def run(outer: int = OUTER, n_boot: int = N_BOOT, seed: int = 0, workers: int = 4, scenarios=SCENARIOS, noise: str = NOISE,
        results: Path = RESULTS, prediction: Path | None = None, out: Path | None = None, tmp: str | None = None,
        pop: Population | None = None, score=None, tables=None, controller_lo_q=(LO_Q,), floor_lo_q: float = LO_Q) -> dict:
    """Runs every scenario `outer` times and writes the report. `score` and `tables` replace `uplink_criteria.score`
    and `uplink_criteria.Tables` (tests); with them, or with workers = 1, everything runs in this process.
    controller_lo_q is one percentile or several (the first decides the main tables); floor_lo_q is H2a's."""
    t0 = time.time()
    qs = tuple(float(q) for q in (controller_lo_q if isinstance(controller_lo_q, (list, tuple)) else (controller_lo_q,)))
    state = prepare(noise, results, prediction, pop, scenarios)
    state |= dict(tmp=tmp, controller_lo_q=qs, floor_lo_q=float(floor_lo_q))
    if score is not None:
        state["score"] = score
    if tables is not None:
        state["tables"] = tables
    jobs = [(scen, k, seed, n_boot) for scen in scenarios if state["truths"][scen] for k in range(outer)]
    if workers > 1 and score is None:
        with ProcessPoolExecutor(workers, initializer=init_worker, initargs=({k: v for k, v in state.items() if k not in ("info", "fallbacks")},)) as ex:
            sims = list(ex.map(one, jobs))
    else:
        init_worker(state)
        sims = [one(j) for j in jobs]
    summary = dict(outer=outer, n_boot=n_boot, seed=seed, seconds=time.time() - t0, prediction=state["prediction"], noise=noise,
                   info=state["info"], rates=rates(sims, scenarios), matched=state["matched"], fallbacks=state["fallbacks"],
                   quantiles=dict(controller_lo=list(qs), floor_lo=float(floor_lo_q)), controller_by_q=controller_rates(sims, qs))
    if out is not None:
        out.write_text("\n".join(report(summary)) + "\n")
        out.with_suffix(".json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    return summary


def rates(sims: list[dict], scenarios=SCENARIOS) -> dict:
    """{scenario: {disc: {rule or "supported": {"pass": share, "n": sims, "statuses": {status: count}}}}}."""
    out: dict = {}
    for scen in scenarios:
        mine = [s["result"] for s in sims if s["scenario"] == scen]
        for disc in sorted({d for r in mine for d in r}):
            rows = [r[disc] for r in mine if disc in r]
            cell = out.setdefault(scen, {}).setdefault(disc, {})
            for rule in RULES:
                st = [x[rule] for x in rows]
                cell[rule] = dict(pass_=float(np.mean([passed(rule, x) for x in st])), n=len(st),
                                  statuses={k: st.count(k) for k in sorted(set(map(str, st)))})
            cell["supported"] = dict(pass_=float(np.mean([x["outcome"] == "supported" for x in rows])), n=len(rows), statuses={})
    return out


def controller_rates(sims: list[dict], qs) -> dict:
    """{scenario: {disc: {q: {"pass_", "n", "statuses"}}}} of H2c at each controller percentile."""
    out: dict = {}
    for s in sims:
        for q, by_disc in (s.get("controller_by_q") or {}).items():
            for disc, status in by_disc.items():
                out.setdefault(s["scenario"], {}).setdefault(disc, {}).setdefault(f"{q:g}", []).append(status)
    return {scen: {disc: {q: dict(pass_=float(np.mean([passed("controller", x) for x in st])), n=len(st),
                                  statuses={k: st.count(k) for k in sorted(set(map(str, st)))}) for q, st in v.items()}
                   for disc, v in d.items()} for scen, d in out.items()}


def half_width(p: float, n: int) -> float:
    return 1.96 * math.sqrt(max(p * (1 - p), 1e-12) / max(n, 1))


def report(s: dict) -> list[str]:
    qd = s.get("quantiles") or dict(controller_lo=[LO_Q], floor_lo=LO_Q)
    qs = qd["controller_lo"]
    noise = (f"the `{s['noise']}` shared3 runs, block patterns matched by discipline, policy and N" if s.get("matched")
             else f"the `{s['noise']}` night's block patterns")
    lines = ["# Shared3 rules: calibration and power (synthetic nights)", "",
             f"{s['outer']} simulations per scenario, {s['n_boot']} bootstrap resamples each, seed {s['seed']}; "
             f"{s['seconds'] / 60:.1f} min. Noise: {noise}. Truth curves: "
             + (f"`{Path(s['prediction']).name}` timing shares on the dev tables." if s["prediction"] else "the noise night's own levels (no prediction file).")
             + f" One-sided lower bounds: H2a at the {qd['floor_lo']:g}th percentile, H2c at the {qs[0]:g}th"
             + (f" (also scored at {', '.join(f'{q:g}' for q in qs[1:])}; see below)." if len(qs) > 1 else "."),
             "", "A rule passes when its status is clear (H1) or pass/clear (H2a-c). At a boundary the pass share is the type-I "
             f"rate and should be at most {100 * TYPE1:.1f}%; with the predicted effects it is the power. +- is the 95% Monte Carlo "
             "half-width.", ""]
    lines += ["## Type-I rate at each rule's boundary", "", "| Scenario | Discipline | Rule | Truth | Pass % | +- | Statuses | Within 2.5% |",
              "|---|---|---|---|---:|---:|---|---|"]
    for scen in ("h1", "h2a", "h2b"):
        for disc in layout.DISCIPLINES:
            i = s["info"].get(scen, {}).get(disc, {})
            cell = s["rates"].get(scen, {}).get(disc)
            if cell is None:
                if scen in s["info"]:
                    lines.append(f"| {scen} | {disc} | {TARGET[scen]} | not built: {i.get('reason', 'skipped')} | | | | |")
                continue
            truth = (f"C(int4) {i['c4']:.2f}, C(pull-load) {i['c_load']:.2f}" if scen == "h1" else
                     f"worst gain {i['worst_gain_pp']:+.2f} pp" if scen == "h2a" else f"mean gain {i['mean_gain_pp']:+.2f} pp")
            lines.append(row(scen, disc, TARGET[scen], truth, cell[TARGET[scen]]))
            lines.append(row(scen, disc, "controller", f"H2c gap {i['controller_pp']:+.2f} pp", cell["controller"]))
    for disc in layout.DISCIPLINES:
        merged = [s["rates"][sc][disc]["controller"] for sc in ("h1", "h2a", "h2b") if disc in s["rates"].get(sc, {})]
        if merged:
            n = sum(m["n"] for m in merged)
            p = sum(m["pass_"] * m["n"] for m in merged) / n
            statuses: dict = {}
            for m in merged:
                for k, v in m["statuses"].items():
                    statuses[k] = statuses.get(k, 0) + v
            lines.append(row("all three", disc, "controller", "A(pull-load) - A(pull) at 32 = +1.00 pp", dict(pass_=p, n=n, statuses=statuses)))
    by_q = s.get("controller_by_q") or {}
    if len(qs) > 1 and by_q:
        lines += ["", "## H2c type-I by lower-bound percentile", "",
                  "Same synthetic nights and bootstrap seeds at every percentile; truth A(pull-load) - A(pull) at 32 = +1.00 pp.", "",
                  "| Scenario | Discipline | Percentile | Pass % | +- | Statuses | Within 2.5% |", "|---|---|---:|---:|---:|---|---|"]
        for disc in layout.DISCIPLINES:
            for q in qs:
                key = f"{q:g}"
                merged = [by_q[sc][disc][key] for sc in ("h1", "h2a", "h2b") if key in by_q.get(sc, {}).get(disc, {})]
                for sc in ("h1", "h2a", "h2b"):
                    cell = by_q.get(sc, {}).get(disc, {}).get(key)
                    if cell:
                        lines.append(qrow(sc, disc, key, cell))
                if merged:
                    n = sum(m["n"] for m in merged)
                    statuses: dict = {}
                    for m in merged:
                        for k, v in m["statuses"].items():
                            statuses[k] = statuses.get(k, 0) + v
                    lines.append(qrow("all three", disc, key, dict(pass_=sum(m["pass_"] * m["n"] for m in merged) / n, n=n, statuses=statuses)))
    if s["rates"].get("power"):
        lines += ["", "## Power at the predicted effects", "", "| Discipline | Truth | H1 clear % | H2a % | H2b % | H2c % | Supported % |",
                  "|---|---|---:|---:|---:|---:|---:|"]
    for disc in layout.DISCIPLINES:
        cell = s["rates"].get("power", {}).get(disc)
        if cell is None:
            continue
        i = s["info"]["power"][disc]
        truth = (f"C(int4) {i['c4']:.1f}, C(pull-load) {i['c_load']:.1f}, worst gain {i['worst_gain_pp']:+.2f} pp, "
                 f"mean gain {i['mean_gain_pp']:+.2f} pp, H2c {i['controller_pp']:+.2f} pp")
        lines.append(f"| {disc} | {truth} | " + " | ".join(f"{100 * cell[r]['pass_']:.1f}" for r in RULES + ("supported",)) + " |")
    lines += ["", "## Notes", "",
              "- Frames made late or ideal are independent within a block, so a large shift from the source cell's level "
              "slightly understates block-level correlation; the source cell is chosen to keep that shift small.",
              "- The truth uses the dev tables; each simulation scores against an image-resampled copy of them.",
              "- Simulations at the boundary hold every other rule at its predicted value, except H2c, which is at its "
              "boundary in all three boundary scenarios."]
    if s.get("matched"):
        fb = s.get("fallbacks") or []
        lines += [f"- Noise fallbacks (no measured cell of that discipline, policy and N): {len(fb)}" + (":" if fb else ".")]
        lines += [f"  - {x}" for x in fb]
    return lines


def qrow(scen: str, disc: str, q: str, cell: dict) -> str:
    p, n = cell["pass_"], cell["n"]
    ok = "yes" if p <= TYPE1 else ("within MC error" if p - half_width(p, n) <= TYPE1 else "**no**")
    statuses = ", ".join(f"{k} {v}" for k, v in cell["statuses"].items())
    return f"| {scen} | {disc} | {q} | {100 * p:.1f} | {100 * half_width(p, n):.1f} | {statuses} | {ok} |"


def row(scen: str, disc: str, rule: str, truth: str, cell: dict) -> str:
    p, n = cell["pass_"], cell["n"]
    ok = "yes" if p <= TYPE1 else ("within MC error" if p - half_width(p, n) <= TYPE1 else "**no**")
    statuses = ", ".join(f"{k} {v}" for k, v in cell["statuses"].items())
    return f"| {scen} | {disc} | {rule} | {truth} | {100 * p:.1f} | {100 * half_width(p, n):.1f} | {statuses} | {ok} |"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outer", type=int, default=OUTER, help="simulations per scenario")
    ap.add_argument("--n-boot", type=int, default=N_BOOT, help="bootstrap resamples per simulation")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    ap.add_argument("--noise", default=NOISE, help="results/runs/<noise> holds the noise: the old single-Pi night (default) or a "
                    "shared3-format run directory, matched by discipline, policy and N")
    ap.add_argument("--controller-lo-q", type=float, nargs="+", default=[LO_Q], help="percentile(s) of H2c's lower bound; the first decides")
    ap.add_argument("--floor-lo-q", type=float, default=LO_Q, help="percentile of H2a's lower bound")
    ap.add_argument("--prediction", type=Path, default=None, help="default results/shared3-prediction.json")
    ap.add_argument("--tmp", default=None, help="directory for the synthetic results (default the system temp)")
    ap.add_argument("--out", type=Path, default=RESULTS / "shared3-calibration.md")
    args = ap.parse_args()
    s = run(args.outer, args.n_boot, args.seed, args.workers, tuple(args.scenarios), args.noise, RESULTS, args.prediction, args.out, args.tmp,
            controller_lo_q=tuple(args.controller_lo_q), floor_lo_q=args.floor_lo_q)
    print("\n".join(report(s)))


if __name__ == "__main__":
    main()
