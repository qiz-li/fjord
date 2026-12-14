"""Scores the shared-uplink experiment (three Pis, two queue disciplines): accuracy by the deadline, capacity, and
four rules per discipline.

A(policy, N) is the share of scheduled frames with a correct answer in hand at the deadline, with N sensors on the
link. Timing comes from the runs, accuracy from per-image offline tables (dev, or the hashed test tables), so every
policy is scored on the same images. Missed and dropped frames count as misses; inactive rows are not frames.

- Capacity: the N where the deficit against INT4's offline accuracy, made non-decreasing in N (frame-weighted) over
  that policy's own grid, crosses 0.5 pp, linearly interpolated.
- H1 (capacity): C(pull-load) >= 1.25 x C(int4) and >= C(int4) + 3; "clear" in >= 97.5% of resamples, "inconclusive"
  on the point estimate only, "void" when C(int4) is below the grid.
- H2a (floor): at every N, the one-sided lower bound (2.5th percentile, FLOOR_LO_Q) of A(pull-load) minus the best
  fixed policy >= -1.0 pp.
- H2b (mean gain): the 97.5% lower bound of that gain's mean over the grid > 0.
- H2c (controller): A(pull-load) - A(pull) at N = 32 (else 28, else void) has its lower bound (1st percentile,
  CONTROLLER_LO_Q) >= 1.0 pp.

Intervals come from a bootstrap that resamples images once per resample (shared by every policy and N) and
(night, block) units within each night. A night has one unit per scored block index: block u of copy 0 and block u
of copy 1 share unit u, so a cell with two copies pools both copies' block u in that unit and a cell with one copy
contributes its single block. Each resample draws `blocks` unit indices per night, the same draw for every policy and
N. Scoring needs the validity verdict files written by fjord.uplink_check; their hashes are recorded.

    python -m fjord.uplink_criteria <name> [--tables dev|test] [--verdicts PATH ...]
"""

import argparse
import hashlib
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from fjord import layout

RESULTS = Path(__file__).resolve().parent.parent / "results"
DEADLINE_MS = 500.0
SECONDARY_MS = (450.0, 550.0)
CONF_GROUPS = (0.63, 0.39)  # group 0: >= 0.63, group 1: 0.39 to 0.63, group 2: < 0.39
TOLERANCE_PP = 0.50
RATIO = 1.25
MIN_SENSORS = 3.0
FLOOR_PP = -1.0  # H2a non-inferiority margin on the lower bound
POINT_FLOOR_PP = -0.5  # reported on point estimates only
CONTROLLER_PP = 1.0
CONTROLLER_NS = (32, 28)
CONTROLLER_LO_Q = 1.0  # percentile of H2c's one-sided lower bound (1st: type-I <= 2% on rehearsal noise)
FLOOR_LO_Q = 2.5  # percentile of H2a's one-sided lower bound
CLEAR_SHARE = 0.975
LOWER_Q, UPPER_Q = 2.5, 97.5
N_BOOT = 10_000
MC_BOOT, MC_BAND = 50_000, 0.005  # rerun with more resamples when a pass share is this close to CLEAR_SHARE
SEED = 0
GRID = (4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32)
REF_EXTRA = (5, 7)  # INT4 is also run here, where its capacity is expected
BLOCKS, SCORED_TICKS = 16, 5
FLAG_PP = 1.0
BELOW = 0.0  # capacity value when the deficit is over the tolerance at the smallest N
FIXED = ("int2-mse", "int2-p999", "int4")
REFERENCE, LOAD, PULL, ADAPTIVE = "int4", "pull-load", "pull", "adaptive"
PULLS = (LOAD, PULL)
ADAPTIVE_KINDS = ("int4", "int2-mse")  # group 0 and 1 of an adaptive cell; group 2 is anything else
RULE_POLICIES = FIXED + PULLS
RULES = ("capacity", "floor", "mean_gain", "controller")
I_REF, I_LOAD, I_PULL = (RULE_POLICIES.index(p) for p in (REFERENCE, LOAD, PULL))
FIDELITY_PP, TAIL_PP, TAIL_MS, FIDELITY_Q = 0.5, 1.0, 450.0, (5.0, 95.0)
SLOW_MS, SLOW_WINDOW_S = 320.0, 1.0
TABLE_FILES = ("accuracy-imagenet-{}.npz", "refine-imagenet-{}.npz", "refine-sweep-{}.npz")
TEST_HASHES = "tables-test.json"
SINGLE = "single"  # discipline label of the earlier single-Pi runs (no discipline in their names)
INTS = ("sensor", "block", "tick", "image", "label")
FLAGS = ("real", "dropped", "missed", "pulled", "declined")
POLICY_KIND = {"int2-mse": "int2-mse", "int2-p999": "first", "int4": "int4", "pull": "first", "pull-load": "first",
               "jpeg90": "jpeg90", "jpeg75": "jpeg75"}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def conf_group(conf: np.ndarray) -> np.ndarray:
    conf = np.asarray(conf)
    return np.where(conf >= CONF_GROUPS[0], 0, np.where(conf >= CONF_GROUPS[1], 1, 2))


class Tables:
    """Per-image correctness of every policy on the same images, and the first stage's confidence.

    sent_conf is the first stage's confidence of the images the sensors actually send, indexed by a frame's `image`
    (the dev store). It defaults to conf, which is right when the tables are of those same images (dev). Test tables
    are of other images, so a frame's confidence group comes from sent_group and the per-group accuracies from the
    test images."""

    def __init__(self, hits: dict[str, np.ndarray], first: np.ndarray, second: np.ndarray, conf: np.ndarray,
                 sent_conf: np.ndarray | None = None):
        self.hits = {k: np.asarray(v, bool) for k, v in hits.items()}
        self.first, self.second, self.conf = np.asarray(first, bool), np.asarray(second, bool), np.asarray(conf)
        self.n = self.first.size
        self.group = conf_group(self.conf)
        self.sent_conf = self.conf if sent_conf is None else np.asarray(sent_conf)
        self.sent_group = conf_group(self.sent_conf)
        self.which = "custom"

    @classmethod
    def load(cls, results: Path = RESULTS, which: str = "dev") -> "Tables":
        """Dev tables, or the test tables after checking every file against the hashes in results/tables-test.json."""
        if which not in ("dev", "test"):
            raise ValueError(f"tables are 'dev' or 'test', not {which!r}")
        paths = [results / f.format(which) for f in TABLE_FILES]
        if which == "test":
            verify_tables(results, paths)
        z, r, s = (np.load(p) for p in paths)
        hits = {"int2-mse": z["layer2/int2/mse"], "int2-p999": z["layer2/int2/p99.9"], "int4": z["layer2/int4/mse"],
                "jpeg90": s["hit_jpeg90"], "jpeg75": s["hit_jpeg75"]}
        sent = None
        if which == "test":
            with np.load(results / TABLE_FILES[1].format("dev")) as d:
                sent = d["conf_first"]
        out = cls(hits, r["hit_first"], r["hit_second"], r["conf_first"], sent)
        out.which = which
        return out


def verify_tables(results: Path, paths: list[Path]) -> None:
    """Refuses (raises) unless every file is listed in the hash file with a matching SHA-256."""
    manifest = results / TEST_HASHES
    if not manifest.is_file():
        raise FileNotFoundError(f"no {manifest}; test tables are not scored without their hashes")
    want = {Path(k).name: v for k, v in json.loads(manifest.read_text()).items()}
    for p in paths:
        if p.name not in want:
            raise ValueError(f"{p.name} is not listed in {manifest}")
        if not p.is_file() or sha256(p) != want[p.name]:
            raise ValueError(f"{p} does not match its hash in {manifest}; refusing to score")


@dataclass
class Runs:
    """Scored frames of every valid run, keyed by (discipline, policy, N, night, copy, buffer); buffer is None for
    the experiment's main buffer. A unit is one (night, block index); a night has `blocks` indices, shared by the
    copies of a cell."""
    frames: dict[tuple, dict[str, np.ndarray]]
    schedule: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]]  # (N, night, copy) -> frame keys, images
    reals: dict[tuple[int, int, int], set]  # (N, night, copy) -> slots of the real sensors
    discs: list[str]
    policies: list[str]
    ns: list[int]
    reps: list[int]
    blocks: int
    ticks: int
    missing: list[str]
    ignored: list[str]
    unverified: list[str]

    @property
    def per_night(self) -> int:
        return self.blocks

    @property
    def units(self) -> int:
        return len(self.reps) * self.per_night

    def copies(self, disc: str, policy: str, n: int, rep: int, buffer: int | None = None) -> list[int]:
        return sorted(k[4] for k in self.frames if k[:4] == (disc, policy, n, rep) and k[5] == buffer)

    def placement(self, key: tuple, actual: bool = False) -> list[tuple[int, float]]:
        """(first unit, weight) where a run's blocks land: block b of every copy goes to unit b of its night, so a
        two-copy cell pools both copies in each unit and sums over units are frame counts. Only the first two copies
        are used. actual is kept for callers; the weight is always 1."""
        disc, policy, n, rep, copy, buffer = key
        if copy not in self.copies(disc, policy, n, rep, buffer)[:2]:
            return []
        return [(self.reps.index(rep) * self.per_night, 1.0)]

    def reps_of(self, disc: str) -> list[int]:
        return sorted({k[3] for k in self.frames if k[0] == disc})


def write_verdict(path: Path, valid: bool, invalid_runs: list[str] | tuple[str, ...] = (), rep: int | None = None) -> str:
    """Writes a validity verdict file (one per night when rep is given) and returns its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = dict(valid=bool(valid), invalid_runs=list(invalid_runs)) | ({} if rep is None else dict(rep=int(rep)))
    path.write_text(json.dumps(body, indent=1) + "\n")
    return sha256(path)


def read_verdict(path: Path) -> tuple[dict, str]:
    """The verdict and the SHA-256 of its file. Raises when the file is absent or malformed."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no validity verdict at {path}; nothing is scored without one")
    raw = path.read_bytes()
    verdict = json.loads(raw)
    if not isinstance(verdict, dict) or not isinstance(verdict.get("valid"), bool) or not isinstance(verdict.get("invalid_runs"), list):
        raise ValueError(f"{path} needs a boolean 'valid' and a list 'invalid_runs'")
    return verdict, hashlib.sha256(raw).hexdigest()


def read_verdicts(name: str, results: Path = RESULTS, verdicts: list[Path] | None = None) -> list[dict]:
    """Every verdict to score with: the given files, else validity-r*.json (and validity.json) of the experiment.
    Each is {path, sha256, rep (None: every night), valid, invalid_runs}."""
    run_dir = results / "runs" / name
    if verdicts is None:
        verdicts = sorted(run_dir.glob("validity-r*.json")) + ([run_dir / "validity.json"] if (run_dir / "validity.json").is_file() else [])
        if not verdicts:
            raise FileNotFoundError(f"no validity verdict in {run_dir}; nothing is scored without one")
    out = []
    for p in verdicts:
        v, digest = read_verdict(p)
        m = re.search(r"validity-r(\d+)\.json$", str(p))
        rep = v.get("rep", int(m[1]) if m else None)
        out.append(dict(path=str(p), sha256=digest, rep=rep, valid=v["valid"], invalid_runs=list(v["invalid_runs"])))
    return out


def columns(path: Path, policy: str = "") -> dict[str, np.ndarray]:
    """One run's scored, active frames as arrays. Null times are NaN, null predictions -1; dropped and missed frames
    have no times."""
    rows = []
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("scored") and r.get("block", 0) > 0 and r.get("active", True) is not False:
            rows.append(r)
    col = lambda k, null, dtype=None: np.array([null if r.get(k) is None else r[k] for r in rows], dtype=dtype or type(null))
    f = {k: col(k, 0) for k in INTS} | {k: col(k, False) for k in FLAGS}
    f |= {"pred_first": col("pred_first", -1), "pred_final": col("pred_final", -1), "bytes": col("payload_bytes", 0.0),
          "t_compute": col("t_compute_ms", np.nan, float), "wall_due": col("wall_due", np.nan, float),
          "device": col("device", "", object).astype(str), "kind": np.array([r.get("kind_sent") or POLICY_KIND.get(policy, "") for r in rows], dtype=object).astype(str)}
    gone = f["dropped"] | f["missed"]
    for k in ("t_first", "t_refined"):
        f[k] = np.where(gone, np.nan, col(f"{k}_ms", np.nan, float))
    f["key"] = (f["block"] * 1000 + f["sensor"]) * 1000 + f["tick"]
    return f


def run_name(key: tuple) -> str:
    disc, policy, n, rep, copy, buffer = key
    return layout.stem(disc, n, policy, rep, copy, buffer) if disc in layout.DISCIPLINES else f"n{n:02d}__{policy}__r{rep}"


def load(name: str, results: Path = RESULTS, invalid: list[str] | tuple[str, ...] = (), known: set[str] | None = None,
         blocks: int | None = None, ticks: int | None = None, reps: set[int] | None = None) -> Runs:
    """Reads the runs in results/runs/<name>/ (shared3 stems; the earlier single-Pi nNN__policy__rR form loads with
    discipline 'single'). Leaves out runs named in invalid (stems or run ids), and runs of nights not in reps
    (no verdict). blocks and scored ticks per block are read from the frames unless given."""
    bad = {layout.parse_run_id(Path(s).name.removesuffix(".jsonl"))[0] for s in invalid}
    frames, seen, ignored, unverified = {}, set(), set(), []
    for p in sorted((results / "runs" / name).glob("*.jsonl")):
        s = layout.parse_stem(p.stem)
        if not s or s["dynamics"] or s["n"] is None:
            continue
        key = (s["disc"] or SINGLE, s["policy"], s["n"], s["rep"], s["copy"], s["buffer"])
        if known is not None and key[1] not in known:
            ignored.add(key[1])
            continue
        if reps is not None and key[3] not in reps:
            unverified.append(p.stem)
            continue
        seen.add(key)
        if p.stem not in bad:
            frames[key] = columns(p, key[1])
    discs = sorted({k[0] for k in seen})
    policies = list(RULE_POLICIES) + sorted({k[1] for k in seen} - set(RULE_POLICIES))
    ns, nights = sorted(set(GRID) | {k[2] for k in seen}), sorted({k[3] for k in seen})
    missing = [run_name(k) + " (invalid)" for k in sorted(seen, key=str) if k not in frames]
    for disc in discs:
        for rep in nights:
            for p in RULE_POLICIES:
                for n in GRID + (REF_EXTRA if p == REFERENCE else ()):
                    if not any(k[:4] == (disc, p, n, rep) and k[5] is None for k in seen):
                        missing.append(run_name((disc, p, n, rep, 0, None)))
    schedule, reals = {}, {}
    for n, r, c in {(k[2], k[3], k[4]) for k in frames}:
        same = [f for k, f in frames.items() if (k[2], k[3], k[4]) == (n, r, c)]
        keys, at = np.unique(np.concatenate([f["key"] for f in same]), return_index=True)
        schedule[n, r, c] = (keys, np.concatenate([f["image"] for f in same])[at])
        reals[n, r, c] = {int(x) for f in same for x in f["sensor"][f["real"]]}
    logged = [f for f in frames.values() if f["block"].size]
    blocks = blocks or max([int(f["block"].max()) for f in logged] or [BLOCKS])
    ticks = ticks or (len({int(x) for f in logged for x in np.unique(f["tick"])}) if logged else SCORED_TICKS)
    return Runs(frames, schedule, reals, discs, policies, ns, nights, blocks, ticks, missing, sorted(ignored), unverified)


Select = Callable[[tuple, dict, Runs], tuple[np.ndarray, set]]


def everyone(key: tuple, f: dict, data: Runs) -> tuple[np.ndarray, set]:
    return np.ones(f["sensor"].size, bool), set(range(key[2]))


def real_only(key: tuple, f: dict, data: Runs) -> tuple[np.ndarray, set]:
    return f["real"].copy(), data.reals.get((key[2], key[3], key[4]), set())


def slow_pairs(f: dict, slow_ms: float = SLOW_MS, window_s: float = SLOW_WINDOW_S) -> np.ndarray:
    """Rows to drop for the correlated-slowdown sensitivity: every row due in the window_s window that starts at the
    earlier of two slow real frames (compute over slow_ms) from different devices less than window_s apart."""
    drop = np.zeros(f["sensor"].size, bool)
    slow = f["real"] & (f["t_compute"] > slow_ms) & np.isfinite(f["wall_due"])
    devices = sorted(set(f["device"][slow]))
    for i, a in enumerate(devices):
        for b in devices[i + 1:]:
            wa, wb = f["wall_due"][slow & (f["device"] == a)], f["wall_due"][slow & (f["device"] == b)]
            near = np.abs(wa[:, None] - wb[None, :]) < window_s
            for start in np.minimum(wa[:, None], wb[None, :])[near]:
                drop |= (f["wall_due"] >= start) & (f["wall_due"] < start + window_s)
    return drop


def no_slowdowns(key: tuple, f: dict, data: Runs) -> tuple[np.ndarray, set]:
    return ~slow_pairs(f), set(range(key[2]))


def counts(data: Runs, t: Tables, disc: str, deadline: float = DEADLINE_MS, select: Select = everyone, buffer: int | None = None,
           actual: bool = False) -> np.ndarray:
    """[policy, N, unit, group, (frames, first answer by the deadline, refined answer by the deadline)] of one
    discipline.

    The group is the first stage's confidence group of the image sent (Tables.sent_group), or for the adaptive policy the format the frame was
    sent in (ADAPTIVE_KINDS, then other). Frames a run did not log count as frames without an answer: their image
    comes from the same slot in another run of that N, night and copy; any still unknown are spread over the groups
    by the tables' weights. Rows a selection leaves out are not frames. Units follow Runs.placement, so the sums over
    units are frame counts (actual is kept for callers and changes nothing).
    """
    out = np.zeros((len(data.policies), len(data.ns), data.units, 3, 3))
    weight = np.bincount(t.group, minlength=3) / t.n
    B = data.blocks
    for key, f in data.frames.items():
        if key[0] != disc or key[5] != buffer:
            continue
        place = data.placement(key, actual)
        if not place:
            continue
        policy, n = key[1], key[2]
        keep, sensors = select(key, f, data)
        adaptive = policy == ADAPTIVE
        group = np.select([f["kind"] == k for k in ADAPTIVE_KINDS], list(range(len(ADAPTIVE_KINDS))), 2) if adaptive else t.sent_group[f["image"]]
        inb = (f["block"] >= 1) & (f["block"] <= B)
        k = keep & inb
        blk = np.zeros((B, 3, 3))
        first = f["t_first"] <= deadline
        at = (f["block"][k] - 1, group[k])
        for j, v in enumerate((np.ones(k.sum()), first[k], (first & (f["t_refined"] <= deadline))[k])):
            np.add.at(blk[..., j], at, v)
        keys, images = data.schedule[n, key[3], key[4]]
        sens = keys // 1000 % 1000
        gone = ~np.isin(keys, f["key"]) & np.isin(sens, list(sensors)) & (keys // 10**6 >= 1) & (keys // 10**6 <= B)
        np.add.at(blk[..., 0], (keys[gone] // 10**6 - 1, 2 if adaptive else t.sent_group[images[gone]]), 1)
        out_rows = ~keep & inb & np.isin(f["sensor"], list(sensors))
        excluded = np.bincount(f["block"][out_rows] - 1, minlength=B)[:B]
        short = np.maximum(len(sensors) * data.ticks - excluded - blk[..., 0].sum(1), 0)
        blk[..., 0] += short[:, None] * (np.array([0.0, 0.0, 1.0]) if adaptive else weight)
        cell = out[data.policies.index(policy), data.ns.index(n)]
        for start, w in place:
            cell[start:start + B] += w * blk
    return out


def image_matrix(t: Tables) -> tuple[np.ndarray, np.ndarray]:
    """Distinct per-image rows of (hit per table, group, first hit in group, refined hit in group), and their counts."""
    g = np.eye(3, dtype=bool)[t.group]
    rows, n = np.unique(np.column_stack([*t.hits.values(), g, g & t.first[:, None], g & t.second[:, None]]), axis=0, return_counts=True)
    return rows.astype(float), n


def image_stats(t: Tables, sums: np.ndarray | None = None) -> dict:
    """Accuracy per table, group weights, and first-stage and refined accuracy per group, from column sums."""
    if sums is None:
        rows, n = image_matrix(t)
        sums = n @ rows
    k = len(t.hits)
    grp = sums[..., k:k + 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        first, second = (np.nan_to_num(sums[..., i:i + 3] / grp) for i in (k + 3, k + 6))
    return dict(acc={p: sums[..., i] / t.n for i, p in enumerate(t.hits)}, w=grp / t.n, first=first, second=second)


def estimate(c: np.ndarray, st: dict, policies: list[str]) -> np.ndarray:
    """A as a fraction, [..., policy, N], from counts summed over units [..., policy, N, group, 3] and image statistics.

    Fixed policy: accuracy x share answered by the deadline. Pull policy: per group, weight x ((first - refined) x
    first-stage accuracy + refined x refined accuracy); a group without frames takes the cell's overall shares.
    Adaptive: per format sent, that format's accuracy x its frames answered by the deadline, over all frames.
    """
    tot = c.sum(-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        overall = tot[..., 1:] / tot[..., :1]
        share = np.where(c[..., :1] > 0, c[..., 1:] / c[..., :1], overall[..., None, :])
        out = np.empty(c.shape[:-2])
        for i, p in enumerate(policies):
            if p in PULLS:
                w, a1, a2 = (st[k][..., None, :] for k in ("w", "first", "second"))
                s1, s2 = share[..., i, :, :, 0], share[..., i, :, :, 1]
                out[..., i, :] = (w * ((s1 - s2) * a1 + s2 * a2)).sum(-1)
            elif p == ADAPTIVE:
                hit = sum(np.asarray(st["acc"][k])[..., None] * c[..., i, :, g, 1] for g, k in enumerate(ADAPTIVE_KINDS) if k in st["acc"])
                out[..., i, :] = hit / tot[..., i, :, 0]
            elif p in st["acc"]:
                out[..., i, :] = np.asarray(st["acc"][p])[..., None] * overall[..., i, :, 0]
            else:
                out[..., i, :] = np.nan
    return out


def isotonic(d: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least-squares non-decreasing fit along the last axis: max over starts of min over ends of span means."""
    k = d.shape[-1]
    w = w + 1e-12
    cw, cd = np.cumsum(w, -1), np.cumsum(w * d, -1)
    before = lambda x: np.concatenate([np.zeros_like(x[..., :1]), x[..., :-1]], -1)
    start, end = np.indices((k, k))
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = (cd[..., None, :] - before(cd)[..., :, None]) / (cw[..., None, :] - before(cw)[..., :, None])  # [start, end]
    mean = np.where(end >= start, mean, np.inf)
    low = np.minimum.accumulate(mean[..., ::-1], -1)[..., ::-1]
    return np.where(start <= end, low, -np.inf).max(-2)


def crossing(f: np.ndarray, ns, tol: float = TOLERANCE_PP) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(capacity, over at the first N, never over) of non-decreasing curves f over ns. BELOW when over at the first
    N, the last N when it never crosses."""
    x = np.asarray(ns, float)
    over = f > tol
    i = np.maximum(over.argmax(-1), min(1, len(ns) - 1))
    lo, hi = (np.take_along_axis(f, j[..., None], -1)[..., 0] for j in (i - 1, i))
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = x[i - 1] + (tol - lo) / (hi - lo) * (x[i] - x[i - 1])
    return np.where(over[..., 0], BELOW, np.where(over.any(-1), cross, x[-1])), over[..., 0], ~over.any(-1)


def capacity(d: np.ndarray, w: np.ndarray, ns: list[int] | tuple[int, ...], tol: float = TOLERANCE_PP) -> tuple[np.ndarray, np.ndarray]:
    """Where the isotonic fit of d over ns crosses tol, interpolated, and whether it is already over at the first N."""
    cap, below, _ = crossing(isotonic(d, w), ns, tol)
    return cap, below


def interval(boot: np.ndarray, axis: int = 0, q=(LOWER_Q, UPPER_Q)) -> np.ndarray:
    """Percentiles (default 2.5th and 97.5th), ignoring resamples without data."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanpercentile(boot, list(q), axis=axis)


def num(x) -> float | None:
    x = float(x)
    return x if np.isfinite(x) else None


def unit_draws(nights: int, per_night: int, n_boot: int, rng: np.random.Generator, two_stage: bool = False) -> np.ndarray:
    """How often each unit is drawn [resample, unit]: per_night indices (the night's scored blocks) drawn with
    replacement within each night (nights are strata), or with two_stage, nights drawn first and then per_night
    indices within each drawn night."""
    times = np.zeros((n_boot, nights * per_night))
    if not nights or not per_night:
        return times
    b = np.arange(n_boot)[:, None]
    pick = rng.integers(0, nights, (n_boot, nights)) if two_stage else np.tile(np.arange(nights), (n_boot, 1))
    for j in range(nights):
        np.add.at(times, (b, pick[:, j:j + 1] * per_night + rng.integers(0, per_night, (n_boot, per_night))), 1)
    return times


def draws(t: Tables, nights: int, per_night: int, n_boot: int = N_BOOT, seed: int = SEED, two_stage: bool = False) -> tuple[dict, np.ndarray]:
    """Per-resample image statistics, and how often each unit is drawn [resample, unit].

    Drawing images with replacement is drawn as multinomial counts of the distinct per-image rows, so one draw
    serves every policy and the reference. One unit draw serves every policy and N.
    """
    rng = np.random.default_rng(seed)
    rows, n = image_matrix(t)
    sums = rng.multinomial(t.n, n / t.n, size=n_boot) @ rows
    return image_stats(t, sums), unit_draws(nights, per_night, n_boot, rng, two_stage)


def boot_estimate(times: np.ndarray, c: np.ndarray, st_b: dict, policies: list[str], chunk: int = 2000) -> np.ndarray:
    """A per resample [resample, policy, N], in chunks so a large number of resamples fits in memory."""
    out = []
    for s in range(0, len(times), chunk):
        sl = slice(s, s + chunk)
        sub = dict(acc={k: v[sl] for k, v in st_b["acc"].items()}, w=st_b["w"][sl], first=st_b["first"][sl], second=st_b["second"][sl])
        out.append(estimate(np.tensordot(times[sl], c, axes=(1, 2)), sub, policies))
    return np.concatenate(out) if out else np.zeros((0, *c.shape[:2]))


def present(data: Runs, disc: str, policy: str, n: int) -> bool:
    nights = data.reps_of(disc)
    return bool(nights) and all(data.copies(disc, policy, n, r) for r in nights)


def grids(data: Runs, disc: str) -> tuple[list[int], dict[str, list[int]], dict[str, list[int]]]:
    """(rule grid, each policy's capacity grid, each policy's design grid). An N missing for any rule policy in any
    night leaves the grid for every policy of the discipline."""
    grid = [n for n in GRID if all(present(data, disc, p, n) for p in RULE_POLICIES)]
    gone = set(GRID) - set(grid)
    own, design = {}, {}
    for p in data.policies:
        design[p] = sorted(GRID + (REF_EXTRA if p == REFERENCE else ()))
        if p in RULE_POLICIES:
            own[p] = sorted(grid + [n for n in (REF_EXTRA if p == REFERENCE else ()) if present(data, disc, p, n)])
        else:
            own[p] = [n for n in data.ns if n >= GRID[0] and n not in gone and present(data, disc, p, n)]
    return grid, own, design


def controller_n(grid: list[int]) -> int | None:
    return next((n for n in CONTROLLER_NS if n in grid), None)


def point_rules(a: np.ndarray, w: np.ndarray, ref, ns: list[int], own: dict[str, list[int]], grid: list[int], policies: list[str]) -> dict:
    """Rule quantities from A [..., policy, N over ns] and frame weights of that shape: each policy's capacity on its
    own grid (with its isotonic fit), the gain of load control over the best fixed policy per rule-grid N, its mean,
    and load control minus plain pull at the controller's N."""
    ref = np.asarray(ref)
    caps = {}
    for p, g in own.items():
        if not g:
            continue
        i, idx = policies.index(p), [ns.index(n) for n in g]
        fit = isotonic(100 * (ref[..., None] - a[..., i, idx]), w[..., i, idx])
        cap, below, never = crossing(fit, g)
        caps[p] = dict(cap=cap, below=below, never=never, fit=fit)
    gi = [ns.index(n) for n in grid]
    gain = 100 * (a[..., I_LOAD, gi] - a[..., :len(FIXED), :][..., gi].max(-2))
    j = controller_n(grid)
    ctrl = 100 * (a[..., I_LOAD, ns.index(j)] - a[..., I_PULL, ns.index(j)]) if j else np.full(a.shape[:-2], np.nan)
    shape = a.shape[:-2]
    if REFERENCE in caps and LOAD in caps:
        cl, cr = caps[LOAD]["cap"], caps[REFERENCE]["cap"]
        void = caps[REFERENCE]["below"]
        ok = ~void & (cl >= RATIO * cr) & (cl - cr >= MIN_SENSORS)
    else:
        void, ok = np.ones(shape, bool), np.zeros(shape, bool)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_gain = gain.mean(-1) if gain.shape[-1] else np.full(shape, np.nan)
    return dict(caps=caps, void=void, cap_ok=ok, gain=gain, mean_gain=mean_gain, ctrl=ctrl, ctrl_n=j)


def gap_crossing(pt: dict, own: dict, design: dict) -> list[str]:
    """Rule policies whose crossing interval (on the point estimate) contains a design N missing from their grid."""
    out = []
    for p in (LOAD, REFERENCE):
        g, c = own.get(p, []), pt["caps"].get(p)
        if not g or c is None:
            continue
        gone = [n for n in design[p] if n not in g]
        if c["below"]:
            lo, hi = -np.inf, g[0]
        elif c["never"]:
            lo, hi = g[-1], np.inf
        else:
            i = int(np.argmax(c["fit"] > TOLERANCE_PP))
            lo, hi = g[i - 1], g[i]
        if any(lo < n < hi for n in gone):
            out.append(p)
    return out


def outcome_of(status: dict) -> tuple[str, list[str]]:
    """Outcome from rule statuses: supported needs a clear H1 and H2a-c passing; inconclusive when H1 holds on the
    point estimate only or H2c is void; otherwise not supported, naming what failed."""
    failed = [k for k in RULES if status[k] in ("fail",) or (k == "capacity" and status[k] == "void")]
    if failed:
        return "not supported", [f"{k} (void)" if status[k] == "void" else k for k in failed]
    if status["capacity"] == "clear" and status["controller"] == "pass":
        return "supported", []
    return "inconclusive", []


def rules(a: np.ndarray, w: np.ndarray, ref: float, a_boot: np.ndarray, w_boot: np.ndarray, ref_boot: np.ndarray, ns: list[int],
          own: dict[str, list[int]], design: dict[str, list[int]], grid: list[int], policies: list[str],
          floor_lo_q: float = FLOOR_LO_Q, controller_lo_q: float = CONTROLLER_LO_Q) -> dict:
    """The four rules and the outcome of one discipline. a, w: [policy, N over ns]; *_boot add a leading resample axis.
    floor_lo_q and controller_lo_q are the percentiles of H2a's and H2c's one-sided lower bounds."""
    if not grid:
        status = dict(capacity="void", floor="fail", mean_gain="fail", controller="void")
        return dict(grid=[], status=status, outcome="not supported", failed=["no complete N"],
                    rules={k: dict(status=v) for k, v in status.items()}, capacity={}, pt=None, bt=None)
    pt, bt = point_rules(a, w, ref, ns, own, grid, policies), point_rules(a_boot, w_boot, ref_boot, ns, own, grid, policies)
    share = float(bt["cap_ok"].mean()) if len(a_boot) else 0.0
    gaps = gap_crossing(pt, own, design)
    cap_status = "void" if pt["void"] else "fail" if not pt["cap_ok"] else "clear" if share >= CLEAR_SHARE and not gaps else "inconclusive"
    cl, cr = pt["caps"][LOAD]["cap"], pt["caps"][REFERENCE]["cap"]
    cap = dict(status=cap_status, point_pass=bool(pt["cap_ok"]), share=share, void_share=float(bt["void"].mean()) if len(a_boot) else 0.0,
               ratio=num(cl / cr) if not pt["void"] else None, extra=float(cl - cr), load=float(cl), reference=float(cr),
               gap_crossing=gaps, near_threshold=abs(share - CLEAR_SHARE) <= MC_BAND)
    lower = interval(bt["gain"], q=(floor_lo_q,))[0]
    floor = dict(status="pass" if (lower >= FLOOR_PP).all() else "fail", margin_pp=FLOOR_PP, point_margin_pp=POINT_FLOOR_PP,
                 point_pass=bool((pt["gain"] >= POINT_FLOOR_PP).all()),
                 rows=[dict(n=n, gain_pp=float(g), lo_pp=float(lo), ok=bool(lo >= FLOOR_PP), point_ok=bool(g >= POINT_FLOOR_PP))
                       for n, g, lo in zip(grid, pt["gain"], lower)])
    lo, hi = interval(bt["mean_gain"])
    mean_gain = dict(status="pass" if lo > 0 else "fail", pp=float(pt["mean_gain"]), lo_pp=float(lo), hi_pp=float(hi))
    if pt["ctrl_n"] is None:
        ctrl = dict(status="void", n=None, pp=None, lo_pp=None, hi_pp=None)
    else:
        lo, hi = interval(bt["ctrl"], q=(controller_lo_q, UPPER_Q))
        ctrl = dict(status="pass" if lo >= CONTROLLER_PP else "fail", n=pt["ctrl_n"], pp=float(pt["ctrl"]), lo_pp=float(lo), hi_pp=float(hi))
    out_rules = dict(capacity=cap, floor=floor, mean_gain=mean_gain, controller=ctrl)
    status = {k: v["status"] for k, v in out_rules.items()}
    outcome, failed = outcome_of(status)
    capacities = {}
    for p, c in pt["caps"].items():
        b = bt["caps"][p]
        ends = interval(b["cap"]) if len(a_boot) else np.full(2, np.nan)
        upper = interval(b["fit"], q=(UPPER_Q,))[0] if len(a_boot) else c["fit"]
        lb = crossing(upper, own[p])[0]  # test inversion: Ns whose deficit is clearly under the tolerance
        g = own[p]
        hist = [dict(lo=g[k], hi=g[k + 1], share=float(((b["cap"] >= g[k]) & (b["cap"] < g[k + 1]) & ~b["never"]).mean())) for k in range(len(g) - 1)]
        capacities[p] = dict(value=float(c["cap"]), below=bool(c["below"]), never=bool(c["never"]), lo=num(ends[0]), hi=num(ends[1]),
                             grid=list(g), lower_bound=float(lb), never_share=float(b["never"].mean()), below_share=float(b["below"].mean()),
                             histogram=hist)
    return dict(grid=list(grid), status=status, outcome=outcome, failed=failed, rules=out_rules, capacity=capacities, pt=pt, bt=bt)


def point_verdict(pt: dict) -> dict:
    """The rules on point estimates only (per night)."""
    if pt is None:
        return dict(outcome="not supported", failed=["no complete N"], status={})
    cap = "void" if pt["void"] else "pass" if pt["cap_ok"] else "fail"
    status = dict(capacity=cap, floor="pass" if (pt["gain"] >= FLOOR_PP).all() else "fail",
                  mean_gain="pass" if pt["mean_gain"] > 0 else "fail",
                  controller="void" if pt["ctrl_n"] is None else "pass" if pt["ctrl"] >= CONTROLLER_PP else "fail")
    failed = [k for k, v in status.items() if v == "fail" or (k == "capacity" and v == "void")]
    outcome = "not supported" if failed else "inconclusive" if status["controller"] == "void" else "supported"
    caps = pt["caps"]
    return dict(outcome=outcome, failed=failed, status=status, capacity_load=num(caps[LOAD]["cap"]) if LOAD in caps else None,
                capacity_ref=num(caps[REFERENCE]["cap"]) if REFERENCE in caps else None, worst_gain_pp=num(pt["gain"].min()) if pt["gain"].size else None,
                point_floor=bool((pt["gain"] >= POINT_FLOOR_PP).all()), mean_gain_pp=num(pt["mean_gain"]), controller_pp=num(pt["ctrl"]))


def fairness(data: Runs, disc: str, deadline: float = DEADLINE_MS) -> list[dict]:
    """Per cell: the worst sensor's on-time share and Jain's index over the sensors' on-time shares."""
    out = []
    for p in data.policies:
        for n in data.ns:
            runs = [f for k, f in data.frames.items() if k[:3] == (disc, p, n) and k[5] is None]
            if not runs:
                continue
            s = np.concatenate([f["sensor"] for f in runs])
            ok = np.concatenate([f["t_first"] <= deadline for f in runs])
            shares = np.array([ok[s == x].mean() for x in np.unique(s)])
            jain = float(shares.sum() ** 2 / (shares.size * (shares ** 2).sum())) if (shares ** 2).sum() > 0 else None
            out.append(dict(policy=p, n=n, sensors=int(shares.size), worst=float(shares.min()), jain=jain))
    return out


def cell_rows(data: Runs, disc: str, c: np.ndarray, a: np.ndarray, ends: np.ndarray, grid: list[int], deadline: float = DEADLINE_MS) -> list[dict]:
    """Per cell: the estimate, the direct count of correct answers in hand at the deadline, and descriptive statistics."""
    rows = []
    for i, p in enumerate(data.policies):
        for j, n in enumerate(data.ns):
            runs = [f for k, f in data.frames.items() if k[:3] == (disc, p, n) and k[5] is None]
            if not runs:
                continue
            f = {k: np.concatenate([r[k] for r in runs]) for k in runs[0]}
            total = float(c[i, j, :, :, 0].sum())
            first = f["t_first"] <= deadline
            refined = first & (f["t_refined"] <= deadline)
            hit = first & (np.where(refined, f["pred_final"], f["pred_first"]) == f["label"])
            last = np.where(np.isnan(f["t_refined"]), f["t_first"], f["t_refined"])
            p95 = lambda x: float(np.percentile(x[~np.isnan(x)], 95)) if (~np.isnan(x)).any() else None
            share = lambda x: float(x.mean()) if x.size else None
            est = num(100 * a[i, j])
            direct = 100 * float(hit.sum()) / total if total else None
            rows.append(dict(policy=p, n=n, in_rules=p in RULE_POLICIES and n in grid, frames=total, logged=int(first.size), a_pp=est,
                             lo_pp=num(100 * ends[0, i, j]), hi_pp=num(100 * ends[1, i, j]), direct_pp=direct,
                             flag=direct is not None and est is not None and abs(direct - est) > FLAG_PP, p95_first_ms=p95(f["t_first"]),
                             p95_last_ms=p95(last), bytes=share(f["bytes"]), pulled=share(f["pulled"]), refined_in_time=share(refined),
                             dropped=share(f["dropped"]), missed=share(f["missed"]), declined=share(f["declined"]),
                             int4_sent=share(f["kind"] == "int4") if p == ADAPTIVE else None))
    return rows


def evaluate(data: Runs, t: Tables, disc: str, st: dict, boot: tuple[dict, np.ndarray], deadline: float = DEADLINE_MS,
             select: Select = everyone, full: bool = True, quantiles: dict | None = None) -> dict:
    """One discipline at one deadline: the rules, and with full also gains, per-night verdicts, cells and fairness.
    quantiles: {"floor_lo": q, "controller_lo": q} percentiles of the one-sided lower bounds (default the constants)."""
    st_b, times = boot
    c = counts(data, t, disc, deadline, select)
    a, ab = estimate(c.sum(2), st, data.policies), boot_estimate(times, c, st_b, data.policies)
    fr, fr_b = c[..., 0].sum((2, 3)), np.tensordot(times, c[..., 0].sum(-1), axes=(1, 2))
    grid, own, design = grids(data, disc)
    ref = st["acc"][REFERENCE]
    q = quantiles or {}
    r = rules(a, fr, ref, ab, fr_b, st_b["acc"][REFERENCE], data.ns, own, design, grid, data.policies,
              q.get("floor_lo", FLOOR_LO_Q), q.get("controller_lo", CONTROLLER_LO_Q))
    pt = r.pop("pt")
    r.pop("bt")
    out = dict(deadline_ms=deadline, dropped=[n for n in GRID if n not in grid], reference_pp=100 * float(ref), **r)
    if not full:
        return out
    ends = interval(ab)

    def gap(x: np.ndarray, xb: np.ndarray, j: int) -> dict | None:
        d = a[I_LOAD, j] - x[j]
        if not np.isfinite(d):
            return None
        lo, hi = interval(ab[:, I_LOAD, j] - xb[:, j])
        return dict(pp=100 * float(d), lo_pp=num(100 * lo), hi_pp=num(100 * hi))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        versus = {"best": (np.fmax.reduce(a[:len(FIXED)]), np.fmax.reduce(ab[:, :len(FIXED)], axis=1))}
    versus |= {p: (a[i], ab[:, i]) for i, p in enumerate(data.policies) if p != LOAD}
    out["gains"] = [dict(n=n, **{name: gap(x, xb, j) for name, (x, xb) in versus.items()}) for j, n in enumerate(data.ns) if np.isfinite(a[I_LOAD, j])]
    out["per_night"] = {}
    for i, rep in enumerate(data.reps):
        if rep not in data.reps_of(disc) or not grid:
            continue
        cr = c[:, :, i * data.per_night:(i + 1) * data.per_night]
        ar = estimate(cr.sum(2), st, data.policies)
        out["per_night"][rep] = point_verdict(point_rules(ar, cr[..., 0].sum((2, 3)), ref, data.ns, own, grid, data.policies))
    nights = [v["outcome"] for v in out["per_night"].values()]
    out["nights_agree"] = len(set(nights)) <= 1
    out["label"] = out["outcome"] + (", but not in every night" if out["outcome"] == "supported" and any(x != "supported" for x in nights) else "")
    out["cells"] = cell_rows(data, disc, counts(data, t, disc, deadline, select, actual=True), a, ends, grid, deadline)
    out["fairness"] = fairness(data, disc, deadline)
    out["point"] = point_verdict(pt)
    return out


def paired(data: Runs, times: np.ndarray, event: Callable[[dict], np.ndarray], keep: Callable[[tuple], bool] = lambda k: True,
           device: str | None = None, q=FIDELITY_Q) -> dict | None:
    """Real minus replay share of an event (per frame, over scored active frames), block-paired within cells (same
    discipline, policy, N and unit) and weighted by the real frames, pooled over every cell keep accepts."""
    cells = sorted({k[:3] + (k[5],) for k in data.frames if keep(k)}, key=str)
    x = np.zeros((len(cells), data.units, 4))
    B = data.blocks
    for key, f in data.frames.items():
        if not keep(key):
            continue
        real = f["real"] & ((f["device"] == device) if device else True)
        e = event(f)
        blk = np.zeros((B, 4))
        inb = (f["block"] >= 1) & (f["block"] <= B)
        for j, v in enumerate((real, real & e, ~f["real"], ~f["real"] & e)):
            np.add.at(blk[:, j], f["block"][inb] - 1, v[inb])
        for start, w in data.placement(key, actual=True):
            x[cells.index(key[:3] + (key[5],)), start:start + B] += w * blk

    both = (x[..., 0] > 0) & (x[..., 2] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(both, x[..., 1] - x[..., 0] * x[..., 3] / x[..., 2], 0.0).sum(0)  # per unit, summed over cells
    w = np.where(both, x[..., 0], 0.0).sum(0)
    if w.sum() <= 0:
        return None
    point = d.sum() / w.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        lo, hi = interval((times @ d) / (times @ w), q=q) if len(times) else (np.nan, np.nan)
    return dict(diff_pp=100 * float(point), lo_pp=num(100 * lo), hi_pp=num(100 * hi), real_frames=float(w.sum()),
                replay_frames=float(np.where(both, x[..., 2], 0).sum()))


def fidelity(data: Runs, times: np.ndarray, deadline: float = DEADLINE_MS) -> dict:
    """Replay fidelity (not part of the verdict): pooled TOST on the on-time share (+-0.5 pp, 90% interval) and on
    the tail P(t_first > 450 ms) (+-1.0 pp), over both devices, both disciplines and every night; per device and
    per discipline reported, not tested. Only main-buffer runs. Unit draws of another width (an old caller drawing
    2 x blocks per night) are replaced by a fresh draw of the right width, with a warning."""
    if times.ndim != 2 or times.shape[1] != data.units:
        warnings.warn(f"unit draws have {times.shape[-1]} columns, not {data.units}; redrawing {data.per_night} per night")
        times = unit_draws(len(data.reps), data.per_night, len(times), np.random.default_rng(SEED))
    main = lambda k: k[5] is None
    on_time = lambda f: f["t_first"] <= deadline
    tail = lambda f: ~(f["t_first"] <= TAIL_MS)
    within = lambda r, m: r is not None and r["lo_pp"] is not None and -m < r["lo_pp"] and r["hi_pp"] < m
    pooled, tails = paired(data, times, on_time, main), paired(data, times, tail, main)
    devices = sorted({d for f in data.frames.values() for d in f["device"][f["real"]]})
    out = dict(margin_pp=FIDELITY_PP, tail_margin_pp=TAIL_PP, tail_ms=TAIL_MS, level=0.90, on_time=pooled, tail=tails,
               on_time_equivalent=within(pooled, FIDELITY_PP), tail_equivalent=within(tails, TAIL_PP),
               per_device={d: paired(data, times, on_time, main, d) for d in devices},
               per_discipline={disc: paired(data, times, on_time, lambda k, disc=disc: main(k) and k[0] == disc) for disc in data.discs})
    out["equivalent"] = out["on_time_equivalent"] and out["tail_equivalent"]
    out["label"] = "replay fidelity demonstrated" if out["equivalent"] else "replay fidelity not demonstrated"
    return out


def fidelity_lines(fid: dict) -> list[str]:
    ci = lambda r: "no cell has both" if r is None else f"{r['diff_pp']:+.2f} pp [{r['lo_pp']:+.2f}, {r['hi_pp']:+.2f}] ({r['real_frames']:.0f} real, {r['replay_frames']:.0f} replay frames)"
    lines = [f"{'PASS' if fid['on_time_equivalent'] else 'FAIL'}  on-time share, real minus replay, 90%: {ci(fid['on_time'])}; margin +-{fid['margin_pp']:g} pp",
             f"{'PASS' if fid['tail_equivalent'] else 'FAIL'}  P(t_first > {fid['tail_ms']:g} ms), real minus replay, 90%: {ci(fid['tail'])}; margin +-{fid['tail_margin_pp']:g} pp"]
    lines += [f"      device {d}: {ci(r)}" for d, r in fid["per_device"].items()]
    lines += [f"      discipline {d}: {ci(r)}" for d, r in fid["per_discipline"].items()]
    return lines + [fid["label"]]


def statuses(res: dict) -> dict:
    return dict(outcome=res["outcome"], failed=res["failed"], rules=res["status"])


def headline(outcomes: dict[str, str]) -> str:
    """Supported under both bottlenecks only if both disciplines are supported (an intersection-union test)."""
    if all(outcomes.get(d) == "supported" for d in layout.DISCIPLINES):
        return "supported under both bottlenecks"
    return "not supported under both bottlenecks (" + ", ".join(f"{d}: {outcomes.get(d, 'not run')}" for d in layout.DISCIPLINES) + ")"


def score(name: str, verdicts: list[Path] | None = None, results: Path = RESULTS, which: str = "dev", n_boot: int = N_BOOT,
          seed: int = SEED, tables: Tables | None = None, deadline_ms: float = DEADLINE_MS, controller_lo_q: float | None = None,
          floor_lo_q: float | None = None) -> dict:
    """Scores experiment <name> per discipline. Refuses without validity verdict files; runs they list as invalid are
    left out, and so are runs of nights without a verdict. With n_boot at its default, a capacity pass share within
    0.5 pp of 97.5% is rerun with 50,000 resamples. controller_lo_q and floor_lo_q override the percentiles of H2c's
    and H2a's lower bounds (None: CONTROLLER_LO_Q, FLOOR_LO_Q)."""
    q = dict(floor_lo=FLOOR_LO_Q if floor_lo_q is None else float(floor_lo_q),
             controller_lo=CONTROLLER_LO_Q if controller_lo_q is None else float(controller_lo_q))
    vs = read_verdicts(name, results, verdicts)
    covered = None if any(v["rep"] is None for v in vs) else {v["rep"] for v in vs}
    invalid = [s for v in vs for s in v["invalid_runs"]]
    t = tables or Tables.load(results, which)
    known = set(t.hits) | set(PULLS) | {ADAPTIVE}
    data = load(name, results, invalid, known, reps=covered)
    st = image_stats(t)
    boot = draws(t, len(data.reps), data.per_night, n_boot, seed)
    out = dict(name=name, which=which if tables is None else t.which, n_boot=n_boot, seed=seed, deadline_ms=deadline_ms, images=t.n,
               verdicts=vs, valid=all(v["valid"] for v in vs), invalid_runs=invalid, unverified_runs=data.unverified, reps=data.reps,
               blocks=data.blocks, ticks=data.ticks, missing=data.missing, ignored_policies=data.ignored, monte_carlo=[], quantiles=q)
    discs = {}
    for disc in data.discs:
        res = evaluate(data, t, disc, st, boot, deadline_ms, quantiles=q)
        if n_boot == N_BOOT and res["rules"].get("capacity", {}).get("near_threshold"):
            res = evaluate(data, t, disc, st, draws(t, len(data.reps), data.per_night, MC_BOOT, seed), deadline_ms, quantiles=q)
            out["monte_carlo"].append(dict(discipline=disc, n_boot=MC_BOOT))
        res["secondary"] = {f"{d:g}": statuses(evaluate(data, t, disc, st, boot, d, full=False, quantiles=q)) for d in SECONDARY_MS}
        discs[disc] = res
    out["disciplines"] = discs
    out["headline"] = headline({d: r["outcome"] for d, r in discs.items()})
    out["fidelity"] = fidelity(data, boot[1], deadline_ms)
    two = draws(t, len(data.reps), data.per_night, n_boot, seed, two_stage=True)
    dropped = sum(int(slow_pairs(f).sum()) for f in data.frames.values())
    sens = dict(capacity_lower_bound={d: {p: c["lower_bound"] for p, c in r["capacity"].items()} for d, r in discs.items()},
                capacity_histogram={d: {p: dict(bins=c["histogram"], never_cross=c["never_share"], below=c["below_share"])
                                        for p, c in r["capacity"].items()} for d, r in discs.items()},
                two_stage={d: statuses(evaluate(data, t, d, st, two, deadline_ms, full=False, quantiles=q)) for d in data.discs},
                real_only={d: statuses(evaluate(data, t, d, st, boot, deadline_ms, real_only, full=False, quantiles=q)) for d in data.discs},
                no_correlated_slowdowns=dict(dropped_frames=dropped, **{d: statuses(evaluate(data, t, d, st, boot, deadline_ms, no_slowdowns, full=False, quantiles=q))
                                                                         for d in data.discs}),
                dev=None)
    if tables is None and which == "test":
        dev = Tables.load(results, "dev")
        dst, dboot = image_stats(dev), draws(dev, len(data.reps), data.per_night, n_boot, seed)
        sens["dev"] = {d: statuses(evaluate(data, dev, d, dst, dboot, deadline_ms, full=False, quantiles=q)) for d in data.discs}
    out["sensitivity"] = sens
    return out


def render(res: dict) -> str:
    """The markdown report of a score() result."""
    f = lambda v, spec="+.2f": "-" if v is None else format(v, spec)
    ci = lambda g: "-" if g is None else f"{g['pp']:+.2f} [{f(g['lo_pp'])}, {f(g['hi_pp'])}]"
    pct = lambda v: "-" if v is None else f"{100 * v:.1f}%"
    qs = res.get("quantiles") or {}
    lines = [f"# Shared-uplink criteria results: {res['name']}", "",
             f"Tables: **{res['which']}**, {res['images']} images. Deadline {res['deadline_ms']:g} ms, tolerance {TOLERANCE_PP:.2f} pp. "
             f"Intervals are bootstrap over images and (night, block) units within nights, {res['n_boot']} resamples, seed {res['seed']}. "
             "Inference is conditional on these nights; the two-stage bootstrap below adds night-to-night variance. "
             f"One-sided lower bounds: H2a at the {qs.get('floor_lo', FLOOR_LO_Q):g}th percentile, H2c at the {qs.get('controller_lo', CONTROLLER_LO_Q):g}th.", "",
             f"Validity: {'valid' if res['valid'] else 'NOT valid; the numbers below do not decide anything'}.",
             *[f"- verdict {v['path']} (night {v['rep'] if v['rep'] is not None else 'all'}): sha256 `{v['sha256']}`" for v in res["verdicts"]],
             f"Runs left out as invalid: {', '.join(res['invalid_runs']) or 'none'}.",
             f"Runs of nights without a verdict: {', '.join(res['unverified_runs']) or 'none'}.",
             f"Missing runs: {', '.join(res['missing']) or 'none'}.",
             *([f"Monte Carlo reruns: {res['monte_carlo']}."] if res["monte_carlo"] else []), "",
             "## Headline", f"**{res['headline']}**; {res['fidelity']['label']}.", ""]
    for disc, r in res["disciplines"].items():
        lines += [f"## {disc}", f"**{r['label']}**" + (f" (failed: {', '.join(r['failed'])})" if r["failed"] else ""), "",
                  f"Rule grid: {', '.join(map(str, r['grid'])) or 'none'}; N dropped for every policy: {', '.join(map(str, r['dropped'])) or 'none'}.", ""]
        if r["grid"]:
            c, fl, m, k = (r["rules"][x] for x in RULES)
            worst = min(fl["rows"], key=lambda x: x["lo_pp"])
            lines += [f"- H1 capacity: {LOAD} {c['load']:.1f}, {REFERENCE} {c['reference']:.1f}; needs {RATIO:g}x and {MIN_SENSORS:g} more. "
                      f"**{c['status']}** (holds in {100 * c['share']:.1f}% of resamples" + (f"; a missing N lies in the crossing of {', '.join(c['gap_crossing'])}" if c["gap_crossing"] else "") + ").",
                      f"- H2a floor: lower bound of {LOAD} minus the best fixed policy at least {FLOOR_PP:+.1f} pp at every N. **{fl['status']}** "
                      f"(worst lower bound {worst['lo_pp']:+.2f} pp at N={worst['n']}; point estimates all at least {POINT_FLOOR_PP:+.1f}: {'yes' if fl['point_pass'] else 'no'}).",
                      f"- H2b mean gain: {m['pp']:+.2f} pp [{m['lo_pp']:+.2f}, {m['hi_pp']:+.2f}]. **{m['status']}**",
                      f"- H2c controller: {LOAD} minus {PULL} at N={k['n']}: " + (f"{k['pp']:+.2f} pp [{k['lo_pp']:+.2f}, {k['hi_pp']:+.2f}]" if k["n"] else "no N=32 or 28")
                      + f". **{k['status']}**", "",
                      "| Policy | Capacity | 95% CI | Test-inversion lower bound | Never crosses | Grid |", "|---|---:|---|---:|---:|---|"]
            lines += [f"| {p} | {v['value']:.1f}{' (below)' if v['below'] else ''} | [{f(v['lo'], '.1f')}, {f(v['hi'], '.1f')}] | {v['lower_bound']:.1f} | "
                      f"{pct(v['never_share'])} | {','.join(map(str, v['grid']))} |" for p, v in r["capacity"].items()]
            lines += ["", "| N | Gain pp | Lower bound | Point >= -0.5 |", "|---:|---:|---:|---|"]
            lines += [f"| {x['n']} | {x['gain_pp']:+.2f} | {x['lo_pp']:+.2f} | {'yes' if x['point_ok'] else 'no'} |" for x in fl["rows"]]
        lines += ["", "Per night (point estimates):", "", "| Night | Outcome | Capacity load | Capacity ref | Worst gain | Mean gain | Controller |", "|---:|---|---:|---:|---:|---:|---:|"]
        lines += [f"| {rep} | {v['outcome']} | {f(v.get('capacity_load'), '.1f')} | {f(v.get('capacity_ref'), '.1f')} | {f(v.get('worst_gain_pp'))} | "
                  f"{f(v.get('mean_gain_pp'))} | {f(v.get('controller_pp'))} |" for rep, v in r.get("per_night", {}).items()]
        lines += ["", "Secondary deadlines: " + "; ".join(f"{d} ms {s['outcome']}" for d, s in r["secondary"].items()), ""]
        others = [k for k in (r["gains"][0] if r.get("gains") else {}) if k != "n"]
        lines += [f"{LOAD} minus other policies, pp:", "", "| N | " + " | ".join(others) + " |", "|---:|" + "---|" * len(others)]
        lines += [f"| {g['n']} | " + " | ".join(ci(g[k]) for k in others) + " |" for g in r.get("gains", [])]
        lines += ["", "| Policy | N | Rules | Frames | A % | 95% CI | Direct % | Flag | p95 first ms | KiB | Pulled | Dropped | Missed | Worst sensor | Jain |",
                  "|---|---:|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
        fair = {(x["policy"], x["n"]): x for x in r.get("fairness", [])}
        for x in r.get("cells", []):
            fx = fair.get((x["policy"], x["n"]), {})
            lines.append(f"| {x['policy']} | {x['n']} | {'yes' if x['in_rules'] else 'no'} | {x['frames']:.0f} | {f(x['a_pp'], '.2f')} | [{f(x['lo_pp'], '.2f')}, {f(x['hi_pp'], '.2f')}] | "
                         f"{f(x['direct_pp'], '.2f')} | {'FLAG' if x['flag'] else ''} | {f(x['p95_first_ms'], '.0f')} | {f(None if x['bytes'] is None else x['bytes'] / 1024, '.1f')} | "
                         f"{pct(x['pulled'])} | {pct(x['dropped'])} | {pct(x['missed'])} | {pct(fx.get('worst'))} | {f(fx.get('jain'), '.3f')} |")
        lines.append("")
    lines += ["## Replay fidelity (not part of the verdict)", "", *[f"- {x}" for x in fidelity_lines(res["fidelity"])], "",
              "## Sensitivity analyses (reported; they do not change the verdict)", ""]
    s = res["sensitivity"]
    for label, key in (("Two-stage bootstrap (nights, then blocks)", "two_stage"), ("Real-device frames only", "real_only"),
                       (f"Correlated slowdowns dropped ({s['no_correlated_slowdowns']['dropped_frames']} frames)", "no_correlated_slowdowns"),
                       ("Dev-table scoring", "dev")):
        v = s[key]
        if v is None:
            lines.append(f"- {label}: not run (main scoring is not on the test tables).")
            continue
        lines.append(f"- {label}: " + "; ".join(f"{d} {x['outcome']}" for d, x in v.items() if isinstance(x, dict)))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tables", choices=("dev", "test"), default="dev")
    ap.add_argument("--verdicts", type=Path, nargs="*", default=None, help="validity files; default results/runs/<name>/validity-r*.json")
    args = ap.parse_args()
    text = render(score(args.name, args.verdicts or None, RESULTS, which=args.tables))
    (RESULTS / f"criteria-{args.name}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
