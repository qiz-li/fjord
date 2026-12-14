import pytest

from fjord import controller as c


def kn(local=None):
    opts = [c.Option("fp32", 392 * 1024, 0.780, 330), c.Option("fp16", 196 * 1024, 0.780, 330),
            c.Option("int8", 98 * 1024, 0.780, 330), c.Option("int4", 49 * 1024, 0.781, 330),
            c.Option("int2", 24 * 1024 + 512, 0.761, 330)]
    return c.Knowledge({o.name: o for o in opts}, local)


def sample(mbit, payload=49 * 1024, rtt=10.0):
    ms = payload * 8 / (mbit * 1e3)
    return c.Sample(payload, ms + rtt, payload, ms)


def test_admissible_respects_budget_and_preference_breaks_ties_by_size():
    k = kn()
    assert "int2" not in [o.name for o in k.admissible(1.0)]
    assert [o.name for o in k.preference(3.0, 0.5)][:1] == ["int4"]
    assert [o.name for o in k.preference(3.0, 0.5)][-1] == "int2"


def test_dispersion_estimate_has_no_rtt_bias_but_naive_does():
    good, naive = c.Estimator(), c.Estimator(naive=True)
    for e in (good, naive):
        e.update(sample(50, payload=24 * 1024, rtt=20))
    assert good.mbit() == pytest.approx(50)
    assert naive.mbit() < 25


def test_robust_estimate_discounts_recent_error():
    plain, robust = c.Estimator(), c.Estimator(robust=True)
    for r in (20, 5, 20, 5):
        plain.update(sample(r)), robust.update(sample(r))
    assert robust.mbit() < plain.mbit()


def test_change_point_resets_window():
    e = c.Estimator(change_factor=2.0)
    for _ in range(5):
        e.update(sample(50))
    for _ in range(2):
        e.update(sample(5))
    assert e.mbit() == pytest.approx(5, rel=0.05)


def test_deadline_goes_down_at_once_and_up_only_after_dwell():
    p = c.Deadline(kn(), delta_pp=3.0, current="int4", deadline_ms=400)
    assert p.plan(3, 10) == "int2"
    p.current = "int2"
    assert [p.plan(50, 10) for _ in range(2)] == ["int2", "int2"]
    assert p.plan(50, 10) == "int4"


def test_deadline_no_upgrade_without_margin():
    # int4 meets the deadline but not by 15%, so int2 is held.
    k = kn()
    need = k.options["int4"].payload_bytes * 8 / ((400 - 340) * 1e3)
    p = c.Deadline(k, delta_pp=3.0, current="int2", deadline_ms=400)
    assert [p.plan(need * 1.05, 10) for _ in range(6)] == ["int2"] * 6


def test_deadline_local_fallback_only_when_allowed_and_better():
    assert c.Deadline(kn(450), delta_pp=3.0, current="int2", deadline_ms=400, allow_local=True).plan(0.2, 10) == c.LOCAL
    assert c.Deadline(kn(450), delta_pp=3.0, current="int2", deadline_ms=400).plan(0.2, 10) == "int2"


def test_threshold_table_is_ordered_and_picks_by_rate():
    p = c.Threshold(kn(), delta_pp=3.0, deadline_ms=400)
    assert p.plan(50, 10) == "int4"
    assert p.plan(4, 10) == "int2"
    assert p.plan(0.1, 10) == "int2"


def test_cost_model_dwell_and_margin():
    k = c.Knowledge({"a": c.Option("a", 100 * 1024, .8, 100), "b": c.Option("b", 50 * 1024, .8, 100)})
    p = c.CostModel(k, current="a", dwell=3, margin=0.1)
    assert p.plan(10, 10) == "a"  # b is better, but dwell hasn't elapsed
    assert p.plan(10, 10) == "a"
    assert p.plan(10, 10) == "b"
    p = c.CostModel(k, current="a", dwell=0, margin=0.1)
    assert p.plan(10000, 0) == "b"  # all the network time is transfer, so halving it clears the margin
    p = c.CostModel(k, current="a", dwell=0, margin=0.1)
    assert p.plan(10000, 10) == "a"  # transfer is tiny next to RTT: the gain is under margin


def test_cost_model_margin_ignores_compute():
    # At 50 Mbit/s, 196 to 49 KiB saves about 23 ms: under 10% of 340 ms total, far over 10% of network time.
    k = c.Knowledge({"fp16": c.Option("fp16", 196 * 1024, .8, 330), "int4": c.Option("int4", 49 * 1024, .8, 330)})
    assert c.CostModel(k, current="fp16", dwell=0, margin=0.1).plan(50, 10) == "int4"


def test_controller_uses_startup_until_samples_then_counts_switches():
    ctl = c.build("threshold", kn(), 3.0, 400)
    assert ctl.next_format() == "fp16"
    ctl.observe(sample(2))
    assert ctl.next_format() == "int2"
    assert ctl.switches == 1


def test_deadline_starts_on_the_smallest_format():
    assert c.build("deadline", kn(), 3.0, 500).next_format() == "int2"


def test_deadline_moves_to_a_smaller_format_without_waiting():
    p = c.Deadline(kn(), 3.0, current="int8", deadline_ms=500)
    assert p.plan(8.0, 10.0) == "int4"


def test_oracle_needs_truth_and_tracks_it():
    ctl = c.build("oracle", kn(), 3.0, 400)
    with pytest.raises(ValueError):
        ctl.next_format()
    assert ctl.next_format(true_mbit=50) == "int4"
    assert ctl.next_format(true_mbit=2) == "int2"


def test_local_probes_and_recovers():
    ctl = c.build("deadline", kn(450), 3.0, 400, allow_local=True, start="int2")
    ctl.observe(sample(0.2, payload=24 * 1024))
    assert ctl.next_format() == c.LOCAL
    seen = [ctl.next_format() for _ in range(ctl.PROBE_EVERY)]
    assert seen[:-1] == [c.LOCAL] * (ctl.PROBE_EVERY - 1) and seen[-1] == "int2"
    ctl.observe(sample(50, payload=24 * 1024))
    assert ctl.current != c.LOCAL


def test_link_failure_goes_local():
    ctl = c.build("deadline", kn(450), 3.0, 400, allow_local=True)
    ctl.observe(sample(50))
    ctl.on_link_failure()
    assert ctl.current == c.LOCAL and ctl.estimator.mbit() is None


def test_link_failure_recovers_through_probe_with_empty_estimator():
    ctl = c.build("deadline", kn(450), 3.0, 400, allow_local=True)
    ctl.observe(sample(50))
    ctl.on_link_failure()
    seen = [ctl.next_format() for _ in range(ctl.PROBE_EVERY)]
    assert seen[-1] == "int2"
    ctl.observe(sample(50, payload=24 * 1024))
    assert ctl.next_format() != c.LOCAL
