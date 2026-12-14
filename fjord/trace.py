"""Bandwidth traces and their replay through netem.

A trace is a CSV of dur_s,rate_mbit,delay_ms. The player re-sends every option on each
step, because `tc qdisc change` resets whatever it isn't given. The queue limit follows
the rate so a slow step doesn't sit behind seconds of queue.
"""

import csv
import math
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

TRACES = Path(__file__).resolve().parent.parent / "traces"
MTU = 1500


@dataclass(frozen=True)
class Segment:
    dur_s: float
    rate_mbit: float
    delay_ms: float


def load(path: Path) -> list[Segment]:
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r and not r[0].startswith("#") and r[0] != "dur_s"]
    return [Segment(float(a), float(b), float(c)) for a, b, c in rows]


def save(path: Path, segments: list[Segment]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dur_s", "rate_mbit", "delay_ms"])
        w.writerows((s.dur_s, s.rate_mbit, s.delay_ms) for s in segments)


def duration(segments: list[Segment]) -> float:
    return sum(s.dur_s for s in segments)


def rate_at(segments: list[Segment], t: float) -> Segment:
    """The segment active t seconds in; holds the last one past the end."""
    for s in segments:
        if t < s.dur_s:
            return s
        t -= s.dur_s
    return segments[-1]


def queue_limit(rate_mbit: float, delay_ms: float) -> int:
    """netem limit in packets: rate * (delay + 100 ms) / MTU, floored so bursts survive."""
    return max(300, math.ceil(rate_mbit * 1e6 / 8 * (delay_ms + 100) / 1000 / MTU))


def tc_line(iface: str, s: Segment, verb: str = "change") -> str:
    return (f"qdisc {verb} dev {iface} root netem delay {s.delay_ms:g}ms "
            f"rate {s.rate_mbit:g}mbit limit {queue_limit(s.rate_mbit, s.delay_ms)}\n")


class TcShell:
    """A long-lived `tc -batch -`, so a step costs a pipe write rather than a process spawn."""

    def __init__(self):
        cmd = ["tc", "-force", "-batch", "-"]
        if os.geteuid() != 0:
            cmd = ["sudo", "-n", *cmd]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True)

    def __call__(self, line: str) -> None:
        self.proc.stdin.write(line)
        self.proc.stdin.flush()

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait(timeout=5)


class Player:
    """Plays a trace on a background thread. rate_now() is ground truth for the oracle and the log."""

    def __init__(self, segments: list[Segment], iface: str = "eth0", apply=None):
        self.segments, self.iface = segments, iface
        self.apply = apply or TcShell()
        self.t0 = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "Player":
        self.apply(tc_line(self.iface, self.segments[0], "replace"))
        self.t0 = time.monotonic()
        self._thread.start()
        return self

    def _run(self) -> None:
        deadline = self.t0
        for i, s in enumerate(self.segments):
            if i:
                self.apply(tc_line(self.iface, s))
            deadline += s.dur_s
            if self._stop.wait(max(0.0, deadline - time.monotonic())):
                return

    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def finished(self) -> bool:
        return self.elapsed() >= duration(self.segments)

    def now(self) -> Segment:
        return rate_at(self.segments, self.elapsed())

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        if hasattr(self.apply, "close"):
            self.apply.close()


def generate(delay_ms: float = 10.0) -> dict[str, list[Segment]]:
    """Synthetic traces. Dev tunes the controller; the held-out ones are for final reporting."""
    def square(lo, hi, period, total):
        return [Segment(period / 2, r, delay_ms) for _ in range(int(total / period)) for r in (hi, lo)]

    out = {f"const_{r}": [Segment(100, r, delay_ms)] for r in (1, 2, 3, 5, 10, 20, 50, 100)}
    out["square_1_4_20s"] = square(1, 4, 20, 120)  # straddles INT2 / INT4 / refinement at a 500 ms deadline
    out["gate_const_2"] = [Segment(15, 2, delay_ms)]
    out["gate_square"] = square(2, 8, 10, 20)
    out["step_50_5_50"] = [Segment(40, 50, delay_ms), Segment(40, 5, delay_ms), Segment(40, 50, delay_ms)]
    out["heldout_step_20_3_20"] = [Segment(40, 20, delay_ms), Segment(40, 3, delay_ms), Segment(40, 20, delay_ms)]
    out["window_3_8_10s"] = square(3, 8, 10, 120)  # straddles where INT4 and INT2 trade places at a 400 ms deadline
    out["preflight_50_5_2"] = [Segment(20, r, delay_ms) for r in (50, 5, 2)]
    for period in (2, 10, 30):
        out[f"square_4_20_{period}s"] = square(4, 20, period, 120)
    out["heldout_square_3_15_20s"] = square(3, 15, 20, 120)
    return out


def from_report(path: Path, scale: float = 1.0, lo: float = 0.5, hi: float = 100.0, limit_s: float = 120.0,
                delay_ms: float = 10.0) -> list[Segment]:
    """Convert a mobile throughput log (epoch, elapsed_ms, lat, lon, bytes, dur_ms; other columns are
    dropped, including location). Cellular rates stand in for a variable edge link, so they are
    scaled into the range where formats differ, and clipped, since netem needs a positive rate."""
    out, total = [], 0.0
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if len(f) < 6 or float(f[5]) <= 0:
            continue
        dur_s = float(f[5]) / 1000
        rate = float(f[4]) * 8 / (dur_s * 1e6) * scale
        out.append(Segment(round(dur_s, 3), round(min(hi, max(lo, rate)), 3), delay_ms))
        total += dur_s
        if total >= limit_s:
            break
    return out


# name -> (raw log under data/traces/raw, scale). heldout_ ones are for final reporting.
REAL = {
    "real_hsdpa_bus": ("hsdpa/bus.log", 4.0),
    "real_hsdpa_bus_low": ("hsdpa/bus.log", 1.5),
    "heldout_real_hsdpa_tram": ("hsdpa/tram.log", 4.0),
    "real_ghent_bus": ("ghent/report_bus_0011.log", 1.0),
    "heldout_real_ghent_bus": ("ghent/report_bus_0005.log", 1.0),
}
RAW = TRACES.parent / "data" / "traces" / "raw"


if __name__ == "__main__":
    for name, segments in generate().items():
        save(TRACES / f"{name}.csv", segments)
        print(f"{name}: {duration(segments):.0f} s")
    for name, (raw, scale) in REAL.items():
        if (RAW / raw).exists():
            segments = from_report(RAW / raw, scale)
            save(TRACES / f"{name}.csv", segments)
            rates = sorted(s.rate_mbit for s in segments)
            print(f"{name}: {duration(segments):.0f} s, median {rates[len(rates) // 2]:.1f} Mbit/s, "
                  f"range {rates[0]:.1f}-{rates[-1]:.1f}")
