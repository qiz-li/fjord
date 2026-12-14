"""The evaluation's primary metric and claims, fixed before the long runs.

A(t) is the fraction of requests with a correct answer in hand by time t, per link condition. It needs no
deadline: any deadline is one point on the curve. Latency comes from the edge's runs. Accuracy comes from the
offline sweep, because a run sees few images and fast configs see different images from slow ones.

Latency and correctness are independent for a fixed format, so A(t) = accuracy x P(latency <= t). For
progressive runs they are not, since unsure images take longer and are wrong more often, so the confident and
refined groups are combined separately. Intervals are 95% bootstrap, resampling images and requests.

    python -m fjord.criteria <experiment>
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
GRID = np.arange(0.0, 1200.0, 2.0)
MIN_SPAN_MS = 25.0
REFINING_FORMATS = ("prog", "progz", "stream")
REFINING_CONFIGS = ("prog-t", "pull-t", "stream-t")
N_BOOT = 200
COLORS = {"static-int2": "#e87ba4", "static-int4": "#eda100", "base-jpeg90": "#6250d6", "base-jpeg75": "#9085e9", "base-local": "#008300",
          "prog": "#2a78d6", "P3": "#eb6834", "oracle": "#52514e"}


class Offline:
    """Per-image correctness from the sweep and the refinement test, on the same images, so comparisons are paired."""

    def __init__(self, results: Path = RESULTS):
        z = np.load(results / "accuracy-imagenet-dev.npz")
        r = np.load(results / "refine-imagenet-dev.npz")
        self.hits = {f: z[f"layer2/{f}/{'-' if f in ('fp32', 'fp16') else 'mse'}"] for f in ("fp32", "fp16", "int8", "int4", "int2")}
        self.first, self.second, self.conf = r["hit_first"], r["hit_second"], r["conf_first"]
        rows = json.loads((results / "accuracy-imagenet-dev.json").read_text())
        self.jpeg = {x["fmt"]: x["top1_1000"] for x in rows if x["split"] == "input"}
        self.n = self.first.size


def ecdf(values: np.ndarray, grid: np.ndarray = GRID) -> np.ndarray:
    return np.searchsorted(np.sort(values), grid, side="right") / max(values.size, 1)


def format_accuracy(off: Offline, fmt: str, idx: np.ndarray) -> float:
    fmt = fmt.removesuffix("z")  # zlib is lossless
    if fmt == "local" or fmt == "raw":
        return float(off.hits["fp32"][idx].mean())
    if fmt in off.jpeg:
        return off.jpeg[fmt]
    return float(off.hits[fmt][idx].mean())


def curve(rows: list[dict], off: Offline, idx: np.ndarray | None = None, rng=None) -> np.ndarray:
    """A(t) for one config. Pass idx and rng to bootstrap."""
    idx = np.arange(off.n) if idx is None else idx
    e2e = np.array([r["t_e2e_ns"] for r in rows]) / 1e6
    fmts = np.array([r["fmt"] for r in rows])
    if rng is not None:
        pick = rng.integers(0, e2e.size, e2e.size)
        e2e, fmts = e2e[pick], fmts[pick]
        rows = [rows[i] for i in pick]
    if fmts[0] not in REFINING_FORMATS:
        out = np.zeros(GRID.size)
        for f in np.unique(fmts):
            mask = fmts == f
            out += format_accuracy(off, str(f), idx) * ecdf(e2e[mask]) * mask.mean()
        return out
    tau = rows[0]["tau"]
    low = off.conf[idx] < tau
    first, second = off.first[idx], off.second[idx]
    p_sure = (first & ~low).mean()
    p_unsure_first, p_unsure_second = (first & low).mean(), (second & low).mean()
    f1 = ecdf(np.array([r["t_first_ns"] for r in rows]) / 1e6)
    refined = np.array([r["t_e2e_ns"] for r in rows if r["stages"] == 2]) / 1e6
    f2 = ecdf(refined) if refined.size else np.zeros(GRID.size)
    # Of the images that wanted refinement, how many got it. Under a deadline, some are skipped.
    unsure = sum(r["confidence_first"] < tau for r in rows)
    share = refined.size / unsure if unsure else 0.0
    return p_sure * f1 + p_unsure_first * f1 * (1 - share * f2) + share * p_unsure_second * f2


def load(name: str, results: Path = RESULTS) -> dict[str, dict[str, list[dict]]]:
    """{trace: {config: requests from every repetition}}"""
    out = defaultdict(lambda: defaultdict(list))
    for p in sorted((results / "runs" / name).glob("*.jsonl")):
        if p.name == "manifest.jsonl":
            continue
        trace, config, _ = p.stem.split("__")
        out[trace][config] += [r for r in map(json.loads, p.read_text().splitlines()) if not r["warmup"]]
    return out


def diff_with_ci(a: list[dict], b_list: list[list[dict]], off: Offline, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """a's A(t) minus the best of b_list at each t, with a pointwise 95% interval. Same images in both."""
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, off.n, off.n)
        boots.append(curve(a, off, idx, rng) - np.max([curve(b, off, idx, rng) for b in b_list], axis=0))
    boots = np.array(boots)
    point = curve(a, off) - np.max([curve(b, off) for b in b_list], axis=0)
    return point, np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)


def spans(mask: np.ndarray) -> list[tuple[float, float]]:
    """Contiguous stretches of the grid where mask holds, as (start, end) ms."""
    out, start = [], None
    for t, m in zip(GRID, mask):
        if m and start is None:
            start = t
        if not m and start is not None:
            out.append((float(start), float(t)))
            start = None
    if start is not None:
        out.append((float(start), float(GRID[-1])))
    return out


def longest(s: list[tuple[float, float]]) -> float:
    return max((b - a for a, b in s), default=0.0)


def fixed_pair(configs: dict) -> list[str] | None:
    """The fixed formats to beat: the compressed pair when the run has it."""
    for pair in (["static-int2z", "static-int4z"], ["static-int2", "static-int4"]):
        if all(k in configs for k in pair):
            return pair
    return None


def settled_ms(curves: list[np.ndarray]) -> float:
    """When every fixed format has reached 99.5% of its final accuracy. Later gaps are about accuracy, not timing."""
    return float(max(GRID[int(np.argmax(c >= 0.995 * c[-1]))] for c in curves))


def refinement_claim(data: dict, off: Offline) -> dict:
    """Refinement is worthwhile if clearly above both fixed formats for 25+ ms at 2+ rates, one under 5 Mbit/s.

    timing_passes applies the same rule counting only the time before the fixed formats settle, so a constant
    gap in final accuracy doesn't count as being faster.
    """
    rows = []
    for trace, configs in sorted(data.items()):
        pair = fixed_pair(configs)
        if not trace.startswith("const_") or pair is None:
            continue
        rate = float(trace.split("_")[1])
        fixed = [configs[k] for k in pair]
        settled = settled_ms([curve(f, off) for f in fixed])
        for c in sorted(k for k in configs if k.startswith(REFINING_CONFIGS) and "-d" not in k):
            point, lo, hi = diff_with_ci(configs[c], fixed, off)
            ahead, behind = spans(lo > 0), spans(hi < 0)
            early = [(a, min(b, settled)) for a, b in ahead if a < settled]
            rows.append(dict(rate=rate, config=c, ahead=ahead, behind=behind, longest_ahead=longest(ahead), longest_early=longest(early), settled_ms=settled,
                             max_gain_pp=100 * float(point.max()), worst_loss_pp=100 * float(point.min()),
                             kib=float(np.mean([r["payload_bytes"] for r in configs[c]])) / 1024))
    verdict = {}
    for c in {r["config"] for r in rows}:
        clear = [r["rate"] for r in rows if r["config"] == c and r["longest_ahead"] >= MIN_SPAN_MS]
        early = [r["rate"] for r in rows if r["config"] == c and r["longest_early"] >= MIN_SPAN_MS]
        verdict[c] = dict(clear_rates=sorted(clear), passes=len(clear) >= 2 and min(clear, default=99) < 5,
                          early_rates=sorted(early), timing_passes=len(early) >= 2 and min(early, default=99) < 5)
    return dict(rows=rows, verdict=verdict)


def stream_bytes(data: dict) -> list[dict]:
    """What cancelling saves on each link: refinement bits sent on requests the hub was sure about."""
    rows = []
    for trace, configs in sorted(data.items()):
        for c, reqs in sorted(configs.items()):
            stopped = [r for r in reqs if r.get("fmt") == "stream" and r["stages"] == 1]
            if stopped:
                rows.append(dict(trace=trace, config=c, kib=float(np.mean([r["payload_bytes"] for r in reqs])) / 1024,
                                 sent_share=float(np.mean([r["refine_bytes_sent"] / r["refine_bytes_total"] for r in stopped])),
                                 cancelled=float(np.mean([r["cancelled"] for r in stopped])), refined=float(np.mean([r["stages"] == 2 for r in reqs]))))
    return rows


def deadline_of(config: str) -> float | None:
    return float(config.rsplit("-d", 1)[1]) if "-d" in config else None


def adaptation_claim(data: dict, off: Offline) -> list[dict]:
    """On changing links, a deadline policy helps at D only if clearly above the best fixed format's A(D)."""
    rows = []
    for trace, configs in sorted(data.items()):
        pair = fixed_pair(configs) or ("static-int2", "static-int4")
        fixed = [configs[k] for k in pair if k in configs]
        if trace.startswith(("const_", "gate_const")) or not fixed:
            continue
        for c in sorted(configs):
            d = deadline_of(c)
            if d is None:
                continue
            i = int(np.searchsorted(GRID, d))
            point, lo, hi = diff_with_ci(configs[c], fixed, off)
            e2e = np.array([r["t_e2e_ns"] for r in configs[c]]) / 1e6
            rows.append(dict(trace=trace, config=c, deadline_ms=d, gain_pp=100 * float(point[i]), lo_pp=100 * float(lo[i]), hi_pp=100 * float(hi[i]),
                             clear=bool(lo[i] > 0), a_at_d=100 * float(curve(configs[c], off)[i]), miss_rate=float((e2e > d).mean()), n=e2e.size))
    return rows


def raw_check(data: dict, off: Offline) -> list[dict]:
    """Compares the estimate's end value with what runs measured, using only what each run actually saw."""
    out = []
    for trace, configs in sorted(data.items()):
        for c, rows in sorted(configs.items()):
            hit = np.mean([r["pred_top1"] == r["label"] for r in rows])
            est = curve(rows, off)[-1]
            out.append(dict(trace=trace, config=c, n=len(rows), measured=100 * float(hit), estimated=100 * float(est)))
    return out


def plot(data: dict, off: Offline, out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    for trace, configs in sorted(data.items()):
        fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
        ax.set_title(f"Correct answers by time, {trace}", loc="left", fontsize=12, color="#0b0b0b")
        shown = sorted(k for k in configs if not (k.startswith("oracle") or k.startswith("P3") or "-d" in k))
        shown += sorted(k for k in configs if k.endswith("-d500"))
        slot = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#52514e"]
        for color, k in zip(slot, shown[:8]):
            ax.plot(GRID, 100 * curve(configs[k], off), color=color, linewidth=2, label=k)
        ax.set_xlabel("time since the image was captured (ms)", color="#52514e")
        ax.set_ylabel("requests with a correct answer (%)", color="#52514e")
        ax.set_xlim(0, 1000)
        ax.set_ylim(0, 80)
        ax.grid(True, color="#e7e6e1", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.savefig(out_dir / f"timely_{trace}.png", dpi=200)
        plt.close(fig)


def report(name: str, results: Path = RESULTS) -> str:
    off = Offline(results)
    data = load(name, results)
    lines = [f"# Evaluation criteria results: {name}", "", "Dev data only. Intervals are 95% bootstrap.", ""]
    ref = refinement_claim(data, off)
    lines += ["## Is refinement worthwhile?", "Needs A(t) clearly above both fixed INT2 and INT4 for at least 25 ms, at 2+ rates, one under 5 Mbit/s.", "",
              "| Config | Rate | Clearly ahead (ms) | Clearly behind (ms) | Max gain pp | Worst loss pp | KiB |", "|---|---:|---|---|---:|---:|---:|"]
    fmt = lambda s: ", ".join(f"{a:.0f}-{b:.0f}" for a, b in s) or "none"
    for r in sorted(ref["rows"], key=lambda r: (r["config"], r["rate"])):
        lines.append(f"| {r['config']} | {r['rate']:g} | {fmt(r['ahead'])} | {fmt(r['behind'])} | {r['max_gain_pp']:+.2f} | {r['worst_loss_pp']:+.2f} | {r['kib']:.1f} |")
    lines += ["", "Verdict: " + ("; ".join(f"{c}: {'PASSES' if v['passes'] else 'does not pass'} (clear at {v['clear_rates']})" for c, v in sorted(ref["verdict"].items())) or "no data"), ""]
    lines += ["Same rule counting only the time before the fixed formats settle, so a constant accuracy gap doesn't count: "
              + ("; ".join(f"{c}: {'PASSES' if v['timing_passes'] else 'does not pass'} (clear at {v['early_rates']})" for c, v in sorted(ref["verdict"].items())) or "no data"), ""]
    sb = stream_bytes(data)
    if sb:
        lines += ["## What stopping saves", "On requests the hub was sure about: how much of the refinement went out anyway.", "",
                  "| Trace | Config | Mean KiB | Refined | Stopped before the end | Share of bits sent anyway |", "|---|---|---:|---:|---:|---:|"]
        lines += [f"| {r['trace']} | {r['config']} | {r['kib']:.1f} | {100 * r['refined']:.0f}% | {100 * r['cancelled']:.0f}% | {100 * r['sent_share']:.0f}% |" for r in sb]
        lines.append("")
    ada = adaptation_claim(data, off)
    lines += ["## Does adaptation help on changing links?", "Needs A(D) clearly above the best fixed format at the same D.", "",
              "| Trace | Config | D | A(D) % | Gain pp | 95% CI | Clear? | Miss | n |", "|---|---|---:|---:|---:|---|---|---:|---:|"]
    for r in ada:
        lines.append(f"| {r['trace']} | {r['config']} | {r['deadline_ms']:.0f} | {r['a_at_d']:.1f} | {r['gain_pp']:+.2f} | [{r['lo_pp']:+.2f}, {r['hi_pp']:+.2f}] | {'yes' if r['clear'] else 'no'} | {100 * r['miss_rate']:.1f}% | {r['n']} |")
    lines += ["", "## A(t), percent, at sample times", ""]
    times = (100, 200, 350, 400, 450, 500, 600, 700, 1000)
    lines += ["| Trace | Config | n | " + " | ".join(str(t) for t in times) + " |", "|---|---|---:|" + "---:|" * len(times)]
    for trace, configs in sorted(data.items()):
        for c, rows in sorted(configs.items()):
            a = curve(rows, off)
            lines.append(f"| {trace} | {c} | {len(rows)} | " + " | ".join(f"{100 * a[int(np.searchsorted(GRID, t))]:.1f}" for t in times) + " |")
    raw = raw_check(data, off)
    gaps = [abs(r["measured"] - r["estimated"]) for r in raw if r["n"] >= 100]
    lines += ["", "## Check of the estimate", f"Measured vs estimated final accuracy over {len(gaps)} configs with 100+ requests: median gap {np.median(gaps) if gaps else float('nan'):.1f} pp. Runs see few images, so expect a few points of noise."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    text = report(args.name)
    (RESULTS / f"criteria-{args.name}.md").write_text(text)
    print(text)
    if not args.no_figures:
        plot(load(args.name), Offline(), RESULTS / "figures" / args.name)


if __name__ == "__main__":
    main()
