"""Summarize experiment logs and draw the report figures. Reads results/, never edits it.

Adaptation counts as helping on a trace when it lands outside the convex hull of the fixed
formats in (deadline-miss rate, accuracy loss): a mix of fixed formats couldn't have matched it.

A fast config gets through more images than a slow one in the same trace, and a few hundred images
can't resolve differences under about 2 pp anyway. So a run's accuracy loss is expected, not observed:
each request counts the loss of its format in the offline sweep, weighted by how often the run used it.
These runs measure latency and misses. Progressive runs have no single format, so they show no expected
loss and sit outside the hull: compare them to fixed formats directly.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
# Fixed slot per entity, so a format keeps its color across every figure.
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e7e6e1"
COLORS = {"fp32": "#2a78d6", "fp16": "#eb6834", "int8": "#1baf7a", "int4": "#eda100", "int2": "#e87ba4",
          "local": "#008300", "prog": "#52514e", "jpeg75": "#6250d6", "jpeg90": "#6250d6", "raw": MUTED,
          "int4z": "#eda100", "int2z": "#e87ba4", "progz": "#52514e", "stream": "#c4321b"}


def read_run(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if not r["warmup"]:
            rows.append(r)
    return rows


def offline_loss(calib: str = "mse", split: str = "layer2") -> dict[str, float]:
    """Accuracy loss per format from the offline sweep, as a fraction."""
    path = RESULTS / "accuracy-imagenet-dev.json"
    if not path.exists():
        return {}
    swept = json.loads(path.read_text())
    out = {r["fmt"]: -r["d_top1_1000_pp"] / 100 for r in swept
           if (r["split"] == split and r["calib"] in ("-", calib)) or r["split"] == "input"}
    out["local"] = out["raw"] = 0.0  # the unmodified image through the full model
    out |= {f"{f}z": out[f] for f in ("int2", "int4") if f in out}  # zlib is lossless
    return out


def expected_loss(rows: list[dict]) -> float | None:
    table = offline_loss()
    if not table or any(r["fmt"] not in table for r in rows):
        return None
    return float(np.mean([table[r["fmt"]] for r in rows]))


def summarize(rows: list[dict], deadline_ms: float) -> dict:
    e2e = np.array([r["t_e2e_ns"] for r in rows]) / 1e6
    correct = np.array([r["pred_top1"] == r["label"] for r in rows])
    fmts, counts = np.unique([r["fmt"] for r in rows], return_counts=True)
    rate_err = [abs(r["est_bw_mbit"] - r["true_rate_mbit"] * 0.93) / (r["true_rate_mbit"] * 0.93) for r in rows
                if r.get("est_bw_mbit") and r.get("true_rate_mbit")]
    temps = [r["pi_temp_c"] for r in rows if r.get("pi_temp_c") is not None]
    clocks = [r["pi_clock_hz"] for r in rows if r.get("pi_clock_hz") is not None]
    return dict(
        n=len(rows), top1=float(correct.mean()), loss=expected_loss(rows), p50_ms=float(np.percentile(e2e, 50)), p95_ms=float(np.percentile(e2e, 95)),
        p99_ms=float(np.percentile(e2e, 99)), miss_rate=float((e2e > deadline_ms).mean()),
        mean_kib=float(np.mean([r["payload_bytes"] for r in rows])) / 1024,
        switches=int(sum(r["switched"] for r in rows)), occupancy={str(f): int(c) for f, c in zip(fmts, counts)},
        est_error=float(np.median(rate_err)) if rate_err else None,
        control_us=float(np.median([r["t_control_ns"] for r in rows])) / 1e3,
        refined=float(np.mean([r["stages"] == 2 for r in rows])) if "stages" in rows[0] else None,
        first_p50_ms=float(np.median([r["t_first_ns"] for r in rows])) / 1e6 if "t_first_ns" in rows[0] else None,
        max_temp_c=max(temps, default=None), min_clock_hz=min(clocks, default=None),
    )


def reaction_time_s(rows: list[dict], fmt_after_drop: str | None = None) -> float | None:
    """Seconds from the first rate drop until the policy first leaves its format."""
    prev = None
    for i, r in enumerate(rows):
        rate = r.get("true_rate_mbit")
        if prev is not None and rate is not None and rate < prev:
            for later in rows[i:]:
                if later["switched"]:
                    return later["t_trace_s"] - r["t_trace_s"]
            return None
        prev = rate if rate is not None else prev
    return None


def load_experiment(name: str) -> dict:
    """{trace: {config: [rows per repetition]}}"""
    out = defaultdict(lambda: defaultdict(list))
    for p in sorted((RESULTS / "runs" / name).glob("*__*.jsonl")):
        trace, config, _ = p.stem.split("__")
        out[trace][config].append(read_run(p))
    return out


def in_hull(point: tuple[float, float], fixed: list[tuple[float, float]]) -> bool:
    """Whether a mix of fixed formats reaches at least as low a miss rate and accuracy loss."""
    x, y = point
    best = float("inf")
    for ax, ay in fixed:
        if ax <= x:
            best = min(best, ay)
        for bx, by in fixed:
            if ax < x < bx:
                best = min(best, ay + (by - ay) * (x - ax) / (bx - ax))
    return best <= y


def table(name: str, deadline_ms: float) -> list[dict]:
    rows = []
    for trace, configs in load_experiment(name).items():
        summaries = {c: [summarize(r, deadline_ms) for r in reps] for c, reps in configs.items()}
        mean = lambda ss, k: float(np.mean([s[k] for s in ss]))
        loss = lambda ss: mean(ss, "loss") if ss[0]["loss"] is not None else None
        fixed = {c: ss for c, ss in summaries.items() if c.startswith("static-") and loss(ss) is not None}
        hindsight = min(fixed, key=lambda c: (mean(fixed[c], "miss_rate"), loss(fixed[c])), default=None)
        hull = [(mean(ss, "miss_rate"), loss(ss)) for ss in fixed.values()]
        for c, ss in summaries.items():
            point = (mean(ss, "miss_rate"), loss(ss))
            rows.append(dict(trace=trace, config=c, reps=len(ss), n=sum(s["n"] for s in ss), top1=mean(ss, "top1"), loss=point[1],
                             p50_ms=mean(ss, "p50_ms"), p95_ms=mean(ss, "p95_ms"), p99_ms=mean(ss, "p99_ms"),
                             miss_rate=point[0], mean_kib=mean(ss, "mean_kib"), switches=mean(ss, "switches"),
                             refined=ss[0]["refined"], first_p50_ms=ss[0]["first_p50_ms"], est_error=ss[0]["est_error"], control_us=mean(ss, "control_us"),
                             max_temp_c=max((s["max_temp_c"] or 0) for s in ss), occupancy=ss[0]["occupancy"],
                             hindsight=c == hindsight,
                             beats_fixed_hull=bool(hull) and point[1] is not None and not c.startswith("static-")
                             and not in_hull(point, hull)))
    return rows


def print_table(rows: list[dict]) -> None:
    print("| trace | config | n | loss pp | p50 | p95 | p99 | miss | KiB | switches | est err | beats hull |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in sorted(rows, key=lambda r: (r["trace"], r["miss_rate"])):
        err = "-" if r["est_error"] is None else f"{100 * r['est_error']:.0f}%"
        mark = "*" if r["hindsight"] else ""
        print(f"| {r['trace']} | {r['config']}{mark} | {r['n']} | {'-' if r['loss'] is None else f"{100 * r['loss']:.2f}"} | {r['p50_ms']:.0f} | {r['p95_ms']:.0f} | "
              f"{r['p99_ms']:.0f} | {100 * r['miss_rate']:.1f}% | {r['mean_kib']:.0f} | {r['switches']:.0f} | {err} | "
              f"{'yes' if r['beats_fixed_hull'] else ''} |")
    print("(* best fixed format in hindsight on that trace)")


def _axes(title: str, xlabel: str, ylabel: str, figsize=(7, 4)):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    return fig, ax


def fig_timeseries(name: str, trace: str, config: str, deadline_ms: float, out: Path) -> None:
    import matplotlib.pyplot as plt
    rows = load_experiment(name)[trace][config][0]
    t = [r["t_trace_s"] for r in rows]
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(8, 6), sharex=True, layout="constrained")
    fig.suptitle(f"{config} on {trace}", x=0.01, ha="left", color=INK, fontsize=12)
    a.step(t, [r["true_rate_mbit"] for r in rows], where="post", color=MUTED, linewidth=2, label="true rate")
    a.plot(t, [r["est_bw_mbit"] or np.nan for r in rows], color=COLORS["fp32"], linewidth=2, label="estimate")
    a.set_ylabel("Mbit/s", color=MUTED)
    a.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncols=2)
    order = sorted({r["fmt"] for r in rows}, key=lambda f: list(COLORS).index(f))
    for f in order:
        pts = [(x, order.index(f)) for x, r in zip(t, rows) if r["fmt"] == f]
        b.scatter(*zip(*pts), s=14, color=COLORS[f], linewidths=0)
    b.set_yticks(range(len(order)), order)
    b.set_ylabel("format", color=MUTED)
    c.plot(t, [r["t_e2e_ns"] / 1e6 for r in rows], color=COLORS["fp32"], linewidth=1.5, label="latency")
    c.axhline(deadline_ms, color=MUTED, linewidth=1, linestyle="--", label="deadline")
    c.set_ylabel("ms", color=MUTED)
    c.set_xlabel("seconds into trace", color=MUTED)
    c.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncols=2)
    for ax in (a, b, c):
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_cdf(name: str, trace: str, deadline_ms: float, out: Path) -> None:
    import matplotlib.pyplot as plt
    fig, ax = _axes(f"Latency on {trace}", "end-to-end latency (ms)", "fraction of requests")
    policies = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#52514e"]
    configs = sorted(load_experiment(name)[trace].items())[:8]
    for color, (c, reps) in zip(policies, configs):
        e2e = np.sort([r["t_e2e_ns"] / 1e6 for rep in reps for r in rep])
        ax.plot(e2e, np.linspace(0, 1, e2e.size), color=color, linewidth=2, label=c)
    ax.axvline(deadline_ms, color=MUTED, linewidth=1, linestyle="--")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_breakeven(name: str, deadline_ms: float, out: Path) -> None:
    """Median latency against bandwidth per fixed format, from the const_* traces."""
    import matplotlib.pyplot as plt
    series = defaultdict(list)
    for trace, configs in load_experiment(name).items():
        if not trace.startswith("const_"):
            continue
        for c, reps in configs.items():
            if c.startswith("static-"):
                series[c.removeprefix("static-")].append(
                    (float(trace.removeprefix("const_")), summarize([r for rep in reps for r in rep], deadline_ms)["p50_ms"]))
    if not series:
        return
    fig, ax = _axes("Latency against bandwidth, per format", "link rate (Mbit/s)", "median latency (ms)")
    for f, pts in sorted(series.items(), key=lambda kv: list(COLORS).index(kv[0])):
        pts.sort()
        ax.plot(*zip(*pts), color=COLORS[f], linewidth=2, marker="o", markersize=5, label=f)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(frameon=False)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_pareto(samples: str, out: Path) -> None:
    """Accuracy against bytes, one line per split (MSE clips), with JPEG as reference points."""
    import matplotlib.pyplot as plt
    rows = json.loads((RESULTS / f"accuracy-{samples}.json").read_text())
    fig, ax = _axes("Accuracy against payload size", "payload (KiB)", "top-1 (%)")
    for color, split in zip(("#2a78d6", "#eb6834", "#1baf7a"), ("layer1", "layer2", "layer3")):
        pts = sorted((r["payload_bytes"] / 1024, 100 * r["top1_1000"], r["fmt"]) for r in rows
                     if r["split"] == split and r["calib"] in ("-", "mse"))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=2, marker="o", markersize=5, label=split)
    for r in rows:
        if r["split"] == "input":
            ax.scatter(r["payload_bytes"] / 1024, 100 * r["top1_1000"], color="#6250d6", s=40, zorder=3)
            ax.annotate(r["fmt"], (r["payload_bytes"] / 1024, 100 * r["top1_1000"]), textcoords="offset points",
                        xytext=(6, -10), fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_regret(out: Path) -> None:
    import matplotlib.pyplot as plt
    res = json.loads((RESULTS / "split_selection.json").read_text())
    fig, ax = _axes(f"Best admissible latency per split (budget {res['delta_pp']:g} pp)", "link rate (Mbit/s)", "predicted latency (ms)")
    for color, (s, ys) in zip(("#2a78d6", "#eb6834", "#1baf7a"), res["best_ms"].items()):
        ax.plot(res["grid_mbit"], ys, color=color, linewidth=2, label=f"{s} (worst regret {res['worst_regret'][s]:.2f})")
    ax.set_xscale("log")
    ax.legend(frameon=False)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", help="experiment name (results/runs/<name>)")
    ap.add_argument("--deadline-ms", type=float, default=400)
    ap.add_argument("--samples", default="dev")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    figs = RESULTS / "figures" / (args.name or "offline")
    if not args.no_figures:
        figs.mkdir(parents=True, exist_ok=True)
        if (RESULTS / f"accuracy-{args.samples}.json").exists():
            fig_pareto(args.samples, figs / "pareto.png")
        if (RESULTS / "split_selection.json").exists():
            fig_regret(figs / "regret.png")
    if not args.name:
        return
    rows = table(args.name, args.deadline_ms)
    print_table(rows)
    (RESULTS / f"summary-{args.name}.json").write_text(json.dumps(rows, indent=2))
    if args.no_figures:
        return
    fig_breakeven(args.name, args.deadline_ms, figs / "breakeven.png")
    for trace, configs in load_experiment(args.name).items():
        if not trace.startswith("const_"):
            fig_cdf(args.name, trace, args.deadline_ms, figs / f"cdf_{trace}.png")
            for c in configs:
                if not c.startswith("static-") and any(r.get("true_rate_mbit") for r in configs[c][0]):
                    fig_timeseries(args.name, trace, c, args.deadline_ms, figs / f"ts_{trace}_{c}.png")


if __name__ == "__main__":
    main()
