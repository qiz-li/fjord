import math

import pytest

from fjord import loadctl
from fjord.loadctl import ARRIVING, IDLE, PULLED, QUEUED, Monitor


def test_threshold_tiers():
    assert loadctl.threshold(0.0, 0.63) == 0.63
    assert loadctl.threshold(0.999, 0.63) == 0.63
    assert loadctl.threshold(1.0, 0.63) == loadctl.LOW_THRESHOLD
    assert loadctl.threshold(1.999, 0.63) == loadctl.LOW_THRESHOLD
    assert loadctl.threshold(2.0, 0.63) == 0.0
    assert loadctl.threshold(1.5, 0.2) == 0.2  # never above the request's own threshold


def test_veto_edge():
    assert not loadctl.declines(415.0)
    assert loadctl.declines(415.1)


def test_average_follows_a_hand_computed_series():
    m = Monitor(time_constant_s=1.0)
    m.set("a", ARRIVING, 0.0)          # busy 1 from t=0
    assert m.advance(1.0) == pytest.approx(1 - math.exp(-1))
    m.set("b", QUEUED, 1.0)            # busy 2 from t=1
    expect = (1 - math.exp(-1)) + (1 - math.exp(-0.5)) * (2 - (1 - math.exp(-1)))
    assert m.advance(1.5) == pytest.approx(expect)
    m.set("a", IDLE, 1.5)
    m.set("b", IDLE, 1.5)
    assert m.advance(2.5) == pytest.approx(expect * math.exp(-1))


def test_states_count_each_connection_once():
    m = Monitor()
    m.set("a", ARRIVING, 0.0)
    m.set("a", QUEUED, 0.1)
    m.set("a", PULLED, 0.2)
    assert m.busy == 1
    m.set("a", ARRIVING, 0.3)  # the refinement starts to arrive
    assert m.busy == 1
    m.set("a", IDLE, 0.4)
    m.set("a", IDLE, 0.5)
    assert m.busy == 0 and not m.states


def test_remove_clears_a_closed_connection():
    m = Monitor()
    m.set("a", PULLED, 0.0)
    m.remove("a", 1.0)
    m.remove("never-seen", 1.0)
    assert m.busy == 0


def test_time_never_runs_backwards():
    m = Monitor()
    m.set("a", QUEUED, 5.0)
    before = m.advance(6.0)
    assert m.advance(5.5) == before and m.t == 6.0


def test_decide_uses_the_tiers_only_when_controlled():
    m = Monitor()
    for i in range(3):
        m.set(i, QUEUED, 0.0)
    pull, tau, avg = m.decide(0.3, 0.63, 10.0, controlled=True)   # average ~3: no refinement
    assert not pull and tau == 0.0 and avg == pytest.approx(3.0, abs=1e-3)
    pull, tau, _ = m.decide(0.3, 0.63, 10.0, controlled=False)
    assert pull and tau == 0.63
