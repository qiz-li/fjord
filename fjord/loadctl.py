"""Hub load control for pulled refinement: how busy the hub has been decides how sure it must be to skip refinement.

The hub tracks each connection as idle, arriving (a frame has started to come in), queued (waiting or being
computed) or pulled (refinement asked for, not yet fully here). The load is the number of connections that are not
idle, averaged over time with an exponential window. All of it is visible at the hub without knowing the link.

    average < FULL_BELOW          refine when confidence is below the request's threshold
    average < NONE_FROM           refine only when confidence is below LOW_THRESHOLD
    otherwise                     do not refine

The sensor has its own veto: it declines a pull that could not be answered before its deadline.
"""

import math

IDLE, ARRIVING, QUEUED, PULLED = range(4)
LOW_THRESHOLD = 0.39
FULL_BELOW = 1.0
NONE_FROM = 2.0
TIME_CONSTANT_S = 1.0
VETO_AFTER_MS = 415.0


def threshold(average: float, base: float) -> float:
    """The confidence below which to refine, given the load average and the request's own threshold."""
    if average < FULL_BELOW:
        return base
    if average < NONE_FROM:
        return min(base, LOW_THRESHOLD)
    return 0.0


def declines(age_ms: float, veto_after_ms: float = VETO_AFTER_MS) -> bool:
    """Sensor side: too late for the refined answer to arrive in time."""
    return age_ms > veto_after_ms


class Monitor:
    """Connection states and their time-weighted running average. Times are seconds on any monotonic clock."""

    def __init__(self, time_constant_s: float = TIME_CONSTANT_S):
        self.tc = time_constant_s
        self.states: dict[object, int] = {}
        self.busy = 0
        self.average = 0.0
        self.t: float | None = None

    def advance(self, now: float) -> float:
        if self.t is not None and now > self.t:
            self.average += (1.0 - math.exp(-(now - self.t) / self.tc)) * (self.busy - self.average)
        if self.t is None or now > self.t:
            self.t = now
        return self.average

    def set(self, conn: object, state: int, now: float) -> None:
        self.advance(now)
        was = self.states.get(conn, IDLE)
        self.busy += (state != IDLE) - (was != IDLE)
        if state == IDLE:
            self.states.pop(conn, None)
        else:
            self.states[conn] = state

    def remove(self, conn: object, now: float) -> None:
        self.set(conn, IDLE, now)

    def decide(self, confidence: float, base: float, now: float, controlled: bool) -> tuple[bool, float, float]:
        """(pull?, threshold used, load average). Uncontrolled requests always use their own threshold."""
        average = self.advance(now)
        tau = threshold(average, base) if controlled else base
        return confidence < tau, tau, average
