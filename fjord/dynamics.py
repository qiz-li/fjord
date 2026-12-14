"""Response to steps in the sensor count: windows and SASO metrics of the dynamics runs.

A dynamics run ({disc}__dyn__{policy}__r{rep}) keeps the real sensors on and switches replay sensors on and off in
steps (for example N = 8 -> 24 -> 12 -> 32 -> 8, 100 s each). For each run this reads the frames and the hub log,
joins every frame to the hub's record of its first stage by connection label (<run_id>/s<slot>/<real|replay>) and
request id (never by wall time), and computes:

- **2 s windows** over the active frames: the plug-in A (the same per-image tables and estimate as the criteria),
  on-time and late frames, the pulled share (also over a trailing 10 s), and the controller's state from the hub's
  decisions (load average, threshold, tier: 0 below loadctl.FULL_BELOW, 1 below loadctl.NONE_FROM, else 2);
- **per step** (SASO): the steady state (mean over the last 50 s of the step) of load average, pulled share and A;
  the settling time (after a step up) or recovery time (after a step down): from the step until both the load
  average stays within 10% of its steady state (at least LOAD_FLOOR) and the 10 s pulled share within 5 pp of its
  own; the peak deficit, the largest shortfall of a 2 s window's A below the steady A; tier flips per minute over
  the last 50 s; and late frames in the first 10 s after the step and per 10 s at steady state.

Writes results/dynamics-<name>.md and one CSV of windows per run in results/dynamics-<name>/.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fjord import layout, loadctl

RESULTS = Path(__file__).resolve().parent.parent / "results"
STEPS = [[100, 8], [100, 24], [100, 12], [100, 32], [100, 8]]
WINDOW_S = 2.0
PULL_WINDOW_S = 10.0
STEADY_S = 50.0
LOAD_BAND = 0.10
LOAD_FLOOR = 0.05  # the load band never narrows below this, so a near-idle hub can settle
PULL_BAND = 0.05
EARLY_S = 10.0
DEADLINE_MS = 500.0
CONF_GROUPS = (0.63, 0.39)
FIXED_KIND = {"int2-mse": "int2-mse", "int2-p999": "first", "int4": "int4", "jpeg90": "jpeg90", "jpeg75": "jpeg75"}
PULLS = ("pull", "pull-load")
TICKS = 10  # ticks per block in dynamics runs
COLUMNS = ("t_start", "t_end", "n_active", "frames", "on_time", "late", "dropped", "missed", "pulled_share", "pulled_share_10s",
           "a_pp", "load_average", "threshold", "decisions", "tier")


def label(row: dict) -> str:
    return f"{row['run_id']}/s{row['sensor']}/{'real' if row.get('real') else 'replay'}"


def request_id(row: dict, ticks: int) -> int:
    """The sensor numbers its requests by tick in schedule order, so request id = block x ticks + tick."""
    return int(row["request_id"]) if row.get("request_id") is not None else int(row["block"]) * ticks + int(row["tick"])


def tier(load_average: float) -> int:
    return 0 if load_average < loadctl.FULL_BELOW else 1 if load_average < loadctl.NONE_FROM else 2


def join(frames: list[dict], hub: list[dict], ticks: int | None = None) -> list[dict]:
    """Each frame with `decision` set to the hub's first-stage request record of it (None if the hub has none).
    ticks is the number of ticks per block; by default each run's largest tick + 1."""
    per_run: dict = {}
    for f in frames:
        per_run[f["run_id"]] = max(per_run.get(f["run_id"], 0), int(f["tick"]) + 1)
    records = {(r["label"], int(r["request_id"])): r for r in hub if r.get("event") == "request" and not r.get("refinement")}
    return [{**f, "decision": records.get((label(f), request_id(f, ticks or per_run[f["run_id"]])))} for f in frames]


class Accuracy:
    """Plug-in estimate from the per-image tables (any object with hits, first, second and conf, like
    uplink_criteria.Tables): fixed policies accuracy x on-time share, the adaptive policy each on-time frame at the
    accuracy of the kind it sent, pull policies per confidence group as in the criteria (a group without frames takes
    the overall shares). A frame's group is that of the image sent (tables.sent_conf if given, else conf)."""

    def __init__(self, tables):
        conf = np.asarray(tables.conf)
        self.group = np.where(conf >= CONF_GROUPS[0], 0, np.where(conf >= CONF_GROUPS[1], 1, 2))
        first, second = np.asarray(tables.first, bool), np.asarray(tables.second, bool)
        self.w = np.array([(self.group == g).mean() for g in range(3)])
        mean = lambda x, g: float(x[self.group == g].mean()) if (self.group == g).any() else 0.0
        self.a1 = np.array([mean(first, g) for g in range(3)])
        self.a2 = np.array([mean(second, g) for g in range(3)])
        sent = np.asarray(getattr(tables, "sent_conf", conf))  # confidence of the images sent, by frame `image`
        self.sent_group = np.where(sent >= CONF_GROUPS[0], 0, np.where(sent >= CONF_GROUPS[1], 1, 2))
        self.acc = {k: float(np.mean(v)) for k, v in tables.hits.items()} | {"first": float(first.mean())}

    def estimate(self, frames: list[dict], policy: str, deadline: float = DEADLINE_MS) -> float | None:
        if not frames:
            return None
        on = np.array([on_time(f, deadline) for f in frames])
        if policy in PULLS:
            ref = on & np.array([f.get("t_refined_ms") is not None and f["t_refined_ms"] <= deadline for f in frames])
            g = self.sent_group[[int(f["image"]) for f in frames]]
            share = lambda x, k: x[g == k].mean() if (g == k).any() else x.mean()
            s1, s2 = np.array([share(on, k) for k in range(3)]), np.array([share(ref, k) for k in range(3)])
            return float((self.w * ((s1 - s2) * self.a1 + s2 * self.a2)).sum())
        if policy == "adaptive":
            return float(np.mean([self.acc.get(f.get("kind_sent") or "", 0.0) if ok else 0.0 for f, ok in zip(frames, on)]))
        return self.acc[FIXED_KIND.get(policy, policy)] * float(on.mean())


def on_time(f: dict, deadline: float = DEADLINE_MS) -> bool:
    return not f.get("dropped") and not f.get("missed") and f.get("t_first_ms") is not None and f["t_first_ms"] <= deadline


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def windows(frames: list[dict], policy: str, steps: list, acc: Accuracy, window_s: float = WINDOW_S,
            deadline: float = DEADLINE_MS) -> list[dict]:
    """2 s windows over the run. A frame belongs to the window of its tick; a decision to the window of the answer
    (tick plus first-answer time). The trailing pulled share does not reach back past the start of the step."""
    total = float(sum(d for d, _ in steps))
    count = int(np.ceil(total / window_s - 1e-9))
    by: list[list[dict]] = [[] for _ in range(count)]
    dec: list[list[dict]] = [[] for _ in range(count)]
    for f in frames:
        if f.get("active", True) and 0 <= f["t_s"] < total:
            by[int(f["t_s"] // window_s)].append(f)
            if f.get("decision") and f.get("t_first_ms") is not None:
                k = int((f["t_s"] + f["t_first_ms"] / 1e3) // window_s)
                if k < count:
                    dec[k].append(f["decision"])
    answered = lambda fs: [f for f in fs if f.get("t_first_ms") is not None and not f.get("missed")]
    out = []
    for k in range(count):
        a, b = k * window_s, (k + 1) * window_s
        mine = by[k]
        first = max(int(round((b - PULL_WINDOW_S) / window_s)), int(round(step_start(steps, a) / window_s)), 0)
        trail = [f for j in range(first, k + 1) for f in by[j]]
        la = mean([d.get("load_average") for d in dec[k]])
        out.append(dict(t_start=float(a), t_end=float(b), n_active=layout.active_slots(steps, a), frames=len(mine),
                        on_time=sum(on_time(f, deadline) for f in mine), late=sum(not on_time(f, deadline) for f in mine),
                        dropped=sum(bool(f.get("dropped")) for f in mine), missed=sum(bool(f.get("missed")) for f in mine),
                        pulled_share=mean([float(bool(f.get("pulled"))) for f in answered(mine)]),
                        pulled_share_10s=mean([float(bool(f.get("pulled"))) for f in answered(trail)]),
                        a_pp=None if not mine else 100 * acc.estimate(mine, policy, deadline), load_average=la,
                        threshold=mean([d.get("threshold") for d in dec[k]]), decisions=len(dec[k]), tier=None if la is None else tier(la)))
    return out


def step_start(steps: list, t: float) -> float:
    end = 0.0
    for dur, _ in steps:
        if t < end + dur:
            return end
        end += dur
    return end - steps[-1][0]


def intervals(frames: list[dict], wins: list[dict], policy: str, steps: list, acc: Accuracy, steady_s: float = STEADY_S,
              deadline: float = DEADLINE_MS) -> list[dict]:
    """SASO metrics per step of the schedule."""
    active = [f for f in frames if f.get("active", True)]
    decisions = sorted((f["t_s"] + f["t_first_ms"] / 1e3, f["decision"]) for f in active if f.get("decision") and f.get("t_first_ms") is not None)
    out, start = [], 0.0
    for i, (dur, n) in enumerate(steps):
        end = start + dur
        lo = end - steady_s
        dec = [(t, d) for t, d in decisions if lo <= t < end]
        steady_frames = [f for f in active if lo <= f["t_s"] < end]
        answered = [f for f in steady_frames if f.get("t_first_ms") is not None and not f.get("missed")]
        load = mean([d.get("load_average") for _, d in dec])
        pull = mean([float(bool(f.get("pulled"))) for f in answered])
        a = acc.estimate(steady_frames, policy, deadline)
        a = None if a is None else 100 * a
        tiers = [tier(d["load_average"]) for _, d in dec if d.get("load_average") is not None]
        flips = sum(x != y for x, y in zip(tiers, tiers[1:]))
        mine = [w for w in wins if start <= w["t_start"] and w["t_end"] <= end + 1e-9]
        row = dict(step=i, n=int(n), start_s=start, end_s=end, direction=None if i == 0 else ("up" if n > steps[i - 1][1] else "down"),
                   steady_load=load, steady_pulled=pull, steady_a_pp=a, flips_per_min=flips * 60.0 / steady_s if tiers else None,
                   late_early=sum(w["late"] for w in mine if w["t_start"] < start + EARLY_S),
                   late_steady_per_10s=sum(w["late"] for w in mine if w["t_start"] >= lo) * 10.0 / steady_s)
        row["settle_s"] = settling(mine, load, pull, start) if i else None
        deficits = [(a - w["a_pp"], w["t_start"]) for w in mine if a is not None and w["a_pp"] is not None]
        worst = max(deficits, key=lambda d: (d[0], -d[1]), default=(None, None))  # the first window on a tie
        row["peak_deficit_pp"] = None if worst[0] is None else max(0.0, worst[0])
        row["peak_at_s"] = None if worst[0] is None else worst[1] - start
        out.append(row)
        start = end
    return out


def settling(wins: list[dict], load: float | None, pull: float | None, start: float) -> float | None:
    """Seconds from the step to the end of the first window of the final stretch in which every window has the load
    average within the band of its steady state and the 10 s pulled share within PULL_BAND of its own (the first time
    the signals are seen settled). 0 if they never leave the bands, None if they are not settled at the end."""
    def inside(w):
        ok_load = load is None or w["load_average"] is None or abs(w["load_average"] - load) <= max(LOAD_BAND * load, LOAD_FLOOR)
        ok_pull = pull is None or w["pulled_share_10s"] is None or abs(w["pulled_share_10s"] - pull) <= PULL_BAND
        return ok_load and ok_pull
    flags = [inside(w) for w in wins]
    if not flags or not flags[-1]:
        return None
    k = len(flags)
    while k > 0 and flags[k - 1]:
        k -= 1
    return 0.0 if k == 0 else wins[k]["t_end"] - start


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def analyze(frames: list[dict], hub: list[dict], steps: list, tables, t0_wall: float | None = None, steady_s: float = STEADY_S,
            deadline: float = DEADLINE_MS, ticks: int | None = TICKS) -> dict:
    """Windows and per-step metrics of one run. Frame times come from wall_due relative to t0_wall (default: the
    earliest wall_due, floored to the second)."""
    if not frames:
        return dict(windows=[], intervals=[], joined=0, frames=0)
    t0 = t0_wall if t0_wall is not None else float(np.floor(min(f["wall_due"] for f in frames)))
    rows = [{**f, "t_s": f["wall_due"] - t0} for f in join(frames, hub, ticks)]
    policy = rows[0]["policy"]
    acc = Accuracy(tables)
    wins = windows(rows, policy, steps, acc, deadline=deadline)
    sent = [f for f in rows if f.get("active", True) and not f.get("dropped") and not f.get("missed")]
    return dict(windows=wins, intervals=intervals(rows, wins, policy, steps, acc, steady_s, deadline), policy=policy,
                joined=sum(f["decision"] is not None for f in sent), frames=len(sent))


def run(name: str, results: Path = RESULTS, steps: list | None = None, which: str = "dev", tables=None, hub: Path | None = None,
        out: Path | None = None, steady_s: float = STEADY_S, ticks: int = TICKS) -> dict:
    """Every dynamics run of experiment <name>: CSV of windows per run and the markdown report."""
    if tables is None:
        from fjord import uplink_criteria
        tables = uplink_criteria.Tables.load(results, which)
    steps = steps or STEPS
    hub_rows = read_jsonl(hub or results / f"hub-{name}.jsonl") if (hub or results / f"hub-{name}.jsonl").is_file() else []
    csv_dir = (out or results) / f"dynamics-{name}"
    runs = {}
    for p in sorted((results / "runs" / name).glob("*.jsonl")):
        info = layout.parse_stem(p.stem)
        if not info or not info["dynamics"]:
            continue
        frames = read_jsonl(p)
        meta = p.with_name(p.stem + ".meta.json")
        t0 = json.loads(meta.read_text()).get("t0_wall") if meta.is_file() else None
        rid = frames[0]["run_id"] if frames else ""
        res = analyze(frames, [r for r in hub_rows if str(r.get("label", "")).startswith(rid + "/")], steps, tables, t0, steady_s, ticks=ticks)
        res |= dict(stem=p.stem, disc=info["disc"], rep=info["rep"])
        csv_dir.mkdir(parents=True, exist_ok=True)
        with (csv_dir / f"{p.stem}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, COLUMNS)
            w.writeheader()
            w.writerows(res["windows"])
        runs[p.stem] = res
    dest = out or results
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"dynamics-{name}.md").write_text("\n".join(report(name, runs, steps, steady_s)) + "\n")
    return runs


def fmt(v, spec: str = ".2f") -> str:
    return "-" if v is None else format(v, spec)


def report(name: str, runs: dict, steps: list, steady_s: float = STEADY_S) -> list[str]:
    lines = [f"# Dynamics: {name}", "", "Steps (s, N): " + ", ".join(f"{d:g} s at {n}" for d, n in steps) + ".", "",
             f"Steady state: last {steady_s:g} s of a step. Settling (after a step up) or recovery (after a step down): until "
             f"the load average stays within {100 * LOAD_BAND:.0f}% of its steady state (at least {LOAD_FLOOR:g}) and the "
             f"{PULL_WINDOW_S:g} s pulled share within {100 * PULL_BAND:.0f} pp. Peak deficit: largest shortfall of a "
             f"{WINDOW_S:g} s window's plug-in A below the steady A. Flips: tier changes per minute over the steady span. Late: "
             f"frames not answered by the deadline, in the first {EARLY_S:g} s after the step and per 10 s at steady state.", ""]
    lines += ["## Mean over repetitions", "", "| Discipline | Policy | Step | N | Dir | Load | Pulled % | A % | Settle/recover s | "
              "Peak deficit pp | Flips/min | Late, first 10 s | Late per 10 s, steady | Runs |", "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    groups: dict = {}
    for r in runs.values():
        groups.setdefault((r["disc"], r.get("policy")), []).append(r)
    for (disc, policy), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        for i in range(len(steps)):
            iv = [r["intervals"][i] for r in rs if len(r["intervals"]) > i]
            m = lambda k: mean([x[k] for x in iv])
            settled = [x["settle_s"] for x in iv if x["settle_s"] is not None]
            settle = "-" if i == 0 else (fmt(np.mean(settled), ".0f") + ("" if len(settled) == len(iv) else f" ({len(iv) - len(settled)} never)")
                                         if settled else "never")
            pulled = m("steady_pulled")
            lines.append(f"| {disc} | {policy} | {i} | {iv[0]['n']} | {iv[0]['direction'] or '-'} | {fmt(m('steady_load'))} | "
                         f"{fmt(None if pulled is None else 100 * pulled, '.1f')} | {fmt(m('steady_a_pp'))} | {settle} | {fmt(m('peak_deficit_pp'))} | "
                         f"{fmt(m('flips_per_min'), '.1f')} | {fmt(m('late_early'), '.1f')} | {fmt(m('late_steady_per_10s'), '.1f')} | {len(iv)} |")
    lines += ["", "## Runs", "", "| Run | Frames sent | Joined to a hub decision |", "|---|---:|---:|"]
    lines += [f"| {s} | {r['frames']} | {r['joined']} |" for s, r in sorted(runs.items())]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", help="experiment name: results/runs/<name>/ and results/hub-<name>.jsonl")
    ap.add_argument("--config", type=Path, default=None, help="experiment config with dynamics.steps and .ticks (default the design's)")
    ap.add_argument("--tables", choices=("dev", "test"), default="dev")
    ap.add_argument("--hub", type=Path, default=None, help="hub log (default results/hub-<name>.jsonl)")
    args = ap.parse_args()
    dyn = json.loads(args.config.read_text())["dynamics"] if args.config else {}
    runs = run(args.name, RESULTS, dyn.get("steps"), args.tables, hub=args.hub, ticks=int(dyn.get("ticks", TICKS)))
    print(f"{len(runs)} dynamics runs -> {RESULTS / f'dynamics-{args.name}.md'}")


if __name__ == "__main__":
    main()
