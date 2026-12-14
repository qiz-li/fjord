import json

import numpy as np

from fjord import criteria


class Off:
    n = 100
    def __init__(self):
        self.hits = {"int2": np.arange(100) < 69, "int4": np.arange(100) < 70, "fp32": np.arange(100) < 71}
        self.jpeg = {"jpeg90": 0.69}
        self.first = np.arange(100) < 69
        self.second = np.arange(100) < 71
        self.conf = np.where(np.arange(100) < 60, 0.9, 0.3)


def rec(ms, fmt="int2", **kw):
    return dict(t_e2e_ns=ms * 1e6, fmt=fmt, **kw)


def at(a, t):
    return a[int(np.searchsorted(criteria.GRID, t))]


def test_fixed_format_is_accuracy_times_latency_cdf():
    a = criteria.curve([rec(300), rec(400)], Off())
    assert at(a, 200) == 0
    assert at(a, 300) == 0.69 / 2 or abs(at(a, 300) - 0.345) < 1e-9
    assert abs(at(a, 500) - 0.69) < 1e-9


def test_progressive_steps_up_when_refined_answers_arrive():
    rows = [dict(rec(300, "prog"), tau=0.6, stages=1, t_first_ns=300e6, confidence_first=0.9),
            dict(rec(500, "prog"), tau=0.6, stages=2, t_first_ns=300e6, confidence_first=0.3)]
    a = criteria.curve(rows, Off())
    assert at(a, 200) == 0
    assert abs(at(a, 400) - 0.69) < 1e-9  # everyone has a first answer, at INT2 accuracy
    assert abs(at(a, 600) - 0.71) < 1e-9  # the unsure ones now use the refined answer


def test_skipped_refinement_keeps_the_first_answer():
    rows = [dict(rec(300, "prog"), tau=0.6, stages=1, t_first_ns=300e6, confidence_first=0.3)]
    assert abs(at(criteria.curve(rows, Off()), 900) - 0.69) < 1e-9


def test_spans_and_deadline_parsing():
    mask = (criteria.GRID >= 100) & (criteria.GRID < 150)
    assert criteria.spans(mask) == [(100.0, 150.0)]
    assert criteria.longest(criteria.spans(mask)) == 50
    assert criteria.deadline_of("P3-d500") == 500 and criteria.deadline_of("prog-t0.6-d400") == 400
    assert criteria.deadline_of("prog-t0.6") is None and criteria.deadline_of("static-int2") is None
