"""Precision controller, laid out as a MAPE-K loop.

Monitor   Estimator: link rate and RTT from per-request measurements.
Analyze   Knowledge.predict_ms: expected latency of each format at that estimate.
Plan      Policy.plan: choose a format, with hysteresis so noise doesn't cause flapping.
Execute   the edge encodes with the choice; each frame names its format, so a switch costs nothing.
Knowledge offline accuracy and compute profiles. Never test labels or per-input correctness.
"""

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

LOCAL = "local"
# Payload goodput as a fraction of the configured netem rate (headers, retransmits); fit from
# measured transfer times. Only the oracle needs it: estimates are measured as goodput already.
GOODPUT = 0.93
STARTUP = "fp16"


@dataclass(frozen=True)
class Option:
    name: str
    payload_bytes: int
    top1: float
    fixed_ms: float  # prefix + encode + decode + suffix


@dataclass
class Knowledge:
    options: dict[str, Option]
    local_ms: float | None = None
    default_rtt_ms: float = 10.0

    @classmethod
    def load(cls, path: Path) -> "Knowledge":
        d = json.loads(Path(path).read_text())
        return cls({o["name"]: Option(**o) for o in d["options"]}, d.get("local_ms"), d.get("default_rtt_ms", 10.0))

    def predict_ms(self, name: str, mbit: float, rtt_ms: float) -> float:
        o = self.options[name]
        return o.fixed_ms + rtt_ms + o.payload_bytes * 8 / (mbit * 1e3)

    def admissible(self, delta_pp: float) -> list[Option]:
        """Formats within delta_pp of the best accuracy, smallest payload first."""
        best = max(o.top1 for o in self.options.values())
        keep = [o for o in self.options.values() if best - o.top1 <= delta_pp / 100]
        return sorted(keep, key=lambda o: o.payload_bytes)

    def preference(self, delta_pp: float, tie_pp: float) -> list[Option]:
        """Admissible formats, most accurate first. Differences under tie_pp are noise, so the
        smaller payload wins them."""
        return sorted(self.admissible(delta_pp), key=lambda o: (-round(o.top1 * 100 / tie_pp), o.payload_bytes))


@dataclass(frozen=True)
class Sample:
    payload_bytes: int
    transfer_ms: float
    dispersion_bytes: int = 0
    dispersion_ms: float = 0.0


class Estimator:
    """Harmonic mean of recent rate samples, optionally discounted by recent prediction error
    and reset when the rate jumps.

    Dividing payload by transfer time (naive=True) under-reads small payloads, since RTT
    dominates them: the estimate falls, the policy shrinks the payload, and it falls further.
    Arrival dispersion takes RTT out, so it is the default.
    """

    def __init__(self, window: int = 5, naive: bool = False, robust: bool = False, change_factor: float | None = None):
        self.samples = deque(maxlen=window)
        self.errors = deque(maxlen=window)
        self.rtts = deque(maxlen=20)
        self.naive, self.robust, self.change_factor = naive, robust, change_factor
        self._jumps = 0

    def rate(self, s: Sample) -> float | None:
        if not self.naive and s.dispersion_ms > 0 and s.dispersion_bytes > 0:
            return s.dispersion_bytes * 8 / (s.dispersion_ms * 1e3)
        return s.payload_bytes * 8 / (s.transfer_ms * 1e3) if s.transfer_ms > 0 else None

    def update(self, s: Sample) -> None:
        r = self.rate(s)
        if r is None or r <= 0:
            return
        if self.samples:
            prev = self._harmonic()
            self.errors.append(abs(prev - r) / r)
            if self.change_factor:
                self._jumps = self._jumps + 1 if max(r / prev, prev / r) >= self.change_factor else 0
                if self._jumps >= 2:  # two in a row: the link changed, this isn't noise
                    last = self.samples[-1]
                    self.samples.clear()
                    self.errors.clear()
                    self.samples.append(last)
                    self._jumps = 0
        self.samples.append(r)
        self.rtts.append(max(0.0, s.transfer_ms - s.payload_bytes * 8 / (r * 1e3)))

    def _harmonic(self) -> float:
        return len(self.samples) / sum(1 / r for r in self.samples)

    def mbit(self) -> float | None:
        if not self.samples:
            return None
        est = self._harmonic()
        return est / (1 + max(self.errors, default=0.0)) if self.robust else est

    def rtt_ms(self, default: float) -> float:
        return min(self.rtts) if self.rtts else default


@dataclass
class Policy:
    """Maps a rate estimate to a format. Subclasses implement plan()."""
    kn: Knowledge
    delta_pp: float = 1.0
    current: str = STARTUP
    name: str = field(default="static", init=False)

    def plan(self, mbit: float, rtt_ms: float) -> str:
        raise NotImplementedError


@dataclass
class Static(Policy):
    name = "static"

    def plan(self, mbit, rtt_ms):
        return self.current


@dataclass
class Threshold(Policy):
    """P1: a rate -> format table, read off the latency model once for the deadline."""
    deadline_ms: float = 400.0
    tie_pp: float = 0.5
    name = "threshold"

    def __post_init__(self):
        rtt = self.kn.default_rtt_ms
        self.table = []
        for o in self.kn.preference(self.delta_pp, self.tie_pp):
            room = self.deadline_ms - o.fixed_ms - rtt
            self.table.append((o.payload_bytes * 8 / (room * 1e3) if room > 0 else float("inf"), o.name))

    def plan(self, mbit, rtt_ms):
        for need, name in self.table:
            if mbit >= need:
                return name
        return self.table[-1][1]


@dataclass
class CostModel(Policy):
    """P2: lowest predicted latency among admissible formats. Switch only for a gain over margin,
    and only after holding the current format for dwell requests. The margin is on network time:
    compute dominates total latency on a slow edge, so a margin on the total would swallow real
    savings and leave a far too large format in place."""
    margin: float = 0.1
    dwell: int = 5
    name = "cost"
    _held: int = 0

    def plan(self, mbit, rtt_ms):
        self._held += 1
        options = self.kn.admissible(self.delta_pp)
        best = min(options, key=lambda o: self.kn.predict_ms(o.name, mbit, rtt_ms)).name
        if best == self.current:
            return best
        names = [o.name for o in options]
        if self.current in names:
            o = self.kn.options[self.current]
            now = self.kn.predict_ms(self.current, mbit, rtt_ms)
            network = now - o.fixed_ms
            if self._held < self.dwell or now - self.kn.predict_ms(best, mbit, rtt_ms) < network * self.margin:
                return self.current
        self._held = 0
        return best


@dataclass
class Deadline(Policy):
    """P3: the most accurate format predicted to meet the deadline. Go down at once; go up only
    after `dwell` consecutive requests would still fit with the rate `margin` lower. The margin is
    on rate, not latency: compute dominates latency on a slow edge, so a latency margin could
    exceed the whole transfer budget and block upgrades forever. Falls back to local compute when
    allowed and no format can make it."""
    deadline_ms: float = 400.0
    tie_pp: float = 0.5
    margin: float = 0.15
    dwell: int = 3
    allow_local: bool = False
    hysteresis: bool = True
    name = "deadline"
    _streak: int = 0

    def __post_init__(self):
        if self.current == STARTUP:  # no estimate yet, so start with the format least likely to miss
            self.current = min(self._order(), key=lambda n: self.kn.options[n].payload_bytes)

    def _order(self) -> list[str]:
        return [o.name for o in self.kn.preference(self.delta_pp, self.tie_pp)]

    def plan(self, mbit, rtt_ms):
        order = self._order()
        fits = lambda n, rate_scale=1.0: self.kn.predict_ms(n, mbit * rate_scale, rtt_ms) <= self.deadline_ms
        target = next((n for n in order if fits(n)), None)
        if target is None:
            smallest = min(order, key=lambda n: self.kn.options[n].payload_bytes)
            if self.allow_local and self.kn.local_ms is not None \
                    and self.kn.local_ms < self.kn.predict_ms(smallest, mbit, rtt_ms):
                target = LOCAL
            else:
                target = smallest
        if not self.hysteresis or target == LOCAL or self.current not in order:
            self._streak = 0
            return target
        smaller = self.kn.options[target].payload_bytes <= self.kn.options[self.current].payload_bytes
        if smaller or order.index(target) >= order.index(self.current):
            self._streak = 0  # same or lower cost, or same or lower precision: act immediately
            return target
        # Candidate is more precise than the current format: require a sustained, clear margin.
        self._streak = self._streak + 1 if fits(target, 1 - self.margin) else 0
        if self._streak >= self.dwell:
            self._streak = 0
            return target
        return self.current


@dataclass
class Oracle(Deadline):
    """Knows the true rate at every request. Upper bound: its gap to P3/P4 is estimator loss."""
    hysteresis: bool = False
    name = "oracle"


class Controller:
    """Runs the loop. next_format() before a request, observe() after it."""
    PROBE_EVERY = 10

    def __init__(self, policy: Policy, estimator: Estimator | None = None):
        self.policy, self.estimator = policy, estimator or Estimator()
        self.current = policy.current
        self.switches = 0
        self._local_for = 0

    def next_format(self, true_mbit: float | None = None) -> str:
        if isinstance(self.policy, Oracle):
            if true_mbit is None:
                raise ValueError("oracle needs the true rate")
            mbit, rtt = true_mbit * GOODPUT, self.policy.kn.default_rtt_ms
        else:
            mbit, rtt = self.estimator.mbit(), self.estimator.rtt_ms(self.policy.kn.default_rtt_ms)
        if self.current == LOCAL and not isinstance(self.policy, Oracle):
            # Local compute produces no link samples, so try the smallest format now and then.
            self._local_for += 1
            if self._local_for < self.PROBE_EVERY:
                return LOCAL
            self._local_for = 0
            return min(self.policy.kn.options.values(), key=lambda o: o.payload_bytes).name
        if mbit is None:
            return self.current
        self.policy.current = self.current
        choice = self.policy.plan(mbit, rtt)
        if choice != self.current:
            self.switches += 1
        self.current = choice
        return choice

    def observe(self, s: Sample) -> None:
        self.estimator.update(s)
        if self.current == LOCAL:  # a successful probe puts the link back in play
            self.current = self.policy.current
            self.policy.current = self.current

    def on_link_failure(self) -> None:
        """No reply: drop stale link data and stay local until a probe gets through."""
        self.estimator.samples.clear()
        self.estimator.errors.clear()
        if self.policy.kn.local_ms is not None:
            self.current = LOCAL
            self._local_for = 0


def build(name: str, kn: Knowledge, delta_pp: float, deadline_ms: float, tie_pp: float = 0.5, naive: bool = False,
          hysteresis: bool = True, allow_local: bool = False, start: str = STARTUP) -> Controller:
    if start not in kn.options:
        start = max(kn.options.values(), key=lambda o: o.payload_bytes).name
    kw = dict(kn=kn, delta_pp=delta_pp, current=start)
    dl = dict(deadline_ms=deadline_ms, tie_pp=tie_pp)
    if name == "threshold":
        return Controller(Threshold(**kw, **dl), Estimator(naive=naive))
    if name == "cost":
        return Controller(CostModel(**kw), Estimator(naive=naive))
    if name == "deadline":
        return Controller(Deadline(**kw, **dl, hysteresis=hysteresis, allow_local=allow_local),
                          Estimator(naive=naive, robust=True))
    if name == "robust":
        return Controller(Deadline(**kw, **dl, hysteresis=hysteresis, allow_local=allow_local),
                          Estimator(naive=naive, robust=True, change_factor=2.0))
    if name == "oracle":
        return Controller(Oracle(**kw, **dl, allow_local=allow_local))
    raise ValueError(f"unknown policy {name!r}")
