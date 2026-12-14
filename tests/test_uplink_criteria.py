import hashlib
import json

import numpy as np
import pytest

from fjord import layout
from fjord import uplink_criteria as uc

GRID = list(uc.GRID)


def tables(**hits):
    """100 images. Groups: 0-49 sure, 50-79 middle, 80-99 unsure. First-stage accuracy .9/.6/.2, refined .9/.7/.5."""
    i = np.arange(100)
    base = {"int2-mse": i < 68, "int2-p999": i < 68, "int4": i < 70, "jpeg90": i < 69, "jpeg75": i < 66}
    conf = np.where(i < 50, 0.9, np.where(i < 80, 0.5, 0.2))
    first = (i < 45) | ((i >= 50) & (i < 68)) | ((i >= 80) & (i < 84))
    second = (i < 45) | ((i >= 50) & (i < 71)) | ((i >= 80) & (i < 90))
    return uc.Tables(base | hits, first, second, conf)


def frame(sensor, tick, image, block=1, t_first=100.0, t_refined=None, **kw):
    row = dict(sensor=sensor, block=block, tick=tick, image=image, label=1, scored=True, active=True, real=False, dropped=False, missed=False,
               error=None, t_first_ms=t_first, t_refined_ms=t_refined, pulled=t_refined is not None, declined=False, pred_first=None,
               pred_final=None, payload_bytes=2048, tick_late_ms=0.1, t_compute_ms=30.0, device="fjord", wall_due=1000.0 + 7 * block + tick,
               kind_sent="first", extra="ignored")
    return row | kw


def write(root, policy, n, rows, rep=0, name="x", disc="fifo", copy=0, buffer=None):
    d = root / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    stem = layout.stem(disc, n, policy, rep, copy, buffer)
    (d / f"{stem}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / f"{stem}.meta.json").write_text(json.dumps(dict(stem=stem, n=n, policy=policy, rep=rep, copy=copy, discipline=disc, frames=len(rows))))
    return stem


def point(root, t, policy, n, disc="fifo", **kw):
    data = uc.load("x", root, **({"blocks": 1} | kw))
    a = uc.estimate(uc.counts(data, t, disc).sum(2), uc.image_stats(t), data.policies)
    return a[data.policies.index(policy), data.ns.index(n)]


def test_fixed_policy_is_accuracy_times_on_time_share(tmp_path):
    rows = [frame(s, k, 10 * s + k, t_first=100.0 if (s, k) < (1, 3) else 501.0) for s in range(2) for k in range(5)]
    write(tmp_path, "int4", 2, rows)
    assert point(tmp_path, tables(), "int4", 2) == pytest.approx(0.70 * 0.8)


def test_pull_policy_combines_three_groups(tmp_path):
    sure = [frame(0, k, k) for k in range(4)]  # all first answers in time, none refined
    middle = [frame(1, k, 50 + k, t_refined=300.0 if k < 2 else 700.0) for k in range(4)]  # half refined in time
    unsure = [frame(0, 4, 80, t_refined=400.0), frame(1, 4, 81, t_first=600.0, t_refined=900.0)]  # one in time and refined, one late
    write(tmp_path, "pull-load", 2, sure + middle + unsure)
    expected = 0.5 * 0.9 + 0.3 * (0.5 * 0.6 + 0.5 * 0.7) + 0.2 * (0.0 * 0.2 + 0.5 * 0.5)
    assert point(tmp_path, tables(), "pull-load", 2) == pytest.approx(expected)


def test_group_without_frames_takes_the_cells_overall_shares(tmp_path):
    rows = [frame(0, k, k) for k in range(5)] + [frame(1, k, 50 + k, t_first=100.0 if k < 3 else 900.0, t_refined=200.0 if k < 1 else None) for k in range(5)]
    write(tmp_path, "pull", 2, rows)
    s1, s2 = 0.8, 0.1  # overall: 8 of 10 first in time, 1 of 10 refined in time
    expected = 0.5 * 0.9 + 0.3 * ((0.6 - 0.2) * 0.6 + 0.2 * 0.7) + 0.2 * ((s1 - s2) * 0.2 + s2 * 0.5)
    assert point(tmp_path, tables(), "pull", 2) == pytest.approx(expected)


def test_dropped_missed_and_absent_frames_are_misses_and_unscored_or_inactive_are_ignored(tmp_path):
    rows = [frame(s, k, 10 * s + k) for s in range(2) for k in range(5)]
    rows[0] |= dict(dropped=True)  # has a time, still a miss
    rows[1] |= dict(missed=True, error="timeout")  # has a time, still a miss
    rows[2] |= dict(t_first_ms=None)
    del rows[3]  # absent from the log
    rows += [frame(0, 9, 5, scored=False), frame(0, 0, 6, block=0), frame(1, 7, 7, active=False)]
    write(tmp_path, "int4", 2, rows)
    assert point(tmp_path, tables(), "int4", 2, ticks=5) == pytest.approx(0.70 * 0.6)


def test_absent_frames_take_their_group_from_the_shared_schedule(tmp_path):
    t = tables()
    write(tmp_path, "pull", 2, [frame(0, k, k) for k in range(4)])
    write(tmp_path, "int4", 2, [frame(0, k, k) for k in range(4)] + [frame(1, 0, 85)], disc="fair")  # same schedule, other discipline
    data = uc.load("x", tmp_path, blocks=1, ticks=5)
    c = uc.counts(data, t, "fifo", actual=True)[data.policies.index("pull"), data.ns.index(2)]
    assert c.sum(0)[:, 0] == pytest.approx([4 + 5 * 0.5, 5 * 0.3, 1 + 5 * 0.2])  # one known unsure, five unknown spread by weight
    assert c.sum(0)[:, 1] == pytest.approx([4, 0, 0])


def test_adaptive_is_scored_per_frame_by_the_format_sent(tmp_path):
    rows = [frame(0, k, k, kind_sent="int4") for k in range(4)] + [frame(1, k, 50 + k, kind_sent="int2-mse") for k in range(4)]
    rows += [frame(2, 0, 90, kind_sent="int4", t_first=700.0), frame(2, 1, 91, kind_sent="int4", missed=True)]
    write(tmp_path, "adaptive", 3, rows)
    t = tables()
    assert point(tmp_path, t, "adaptive", 3, ticks=4) == pytest.approx((0.70 * 4 + 0.68 * 4) / 12)  # two frames absent
    data = uc.load("x", tmp_path, blocks=1, ticks=4)
    st_b, times = uc.draws(t, 1, data.per_night, 50, 0)
    ab = uc.boot_estimate(times, uc.counts(data, t, "fifo"), st_b, data.policies, chunk=7)
    i = data.policies.index("adaptive"), data.ns.index(3)
    assert np.allclose(ab[:, i[0], i[1]], (st_b["acc"]["int4"] * 4 + st_b["acc"]["int2-mse"] * 4) / 12)


def test_copies_share_units_so_two_copies_pool_and_one_copy_fills_its_blocks(tmp_path):
    for copy in (0, 1):
        write(tmp_path, "pull-load", 2, [frame(s, k, 10 * s + k + 3 * copy, block=b) for b in (1, 2) for s in range(2) for k in range(3) if (b, copy) != (2, 1) or s == 0],
              copy=copy)
    write(tmp_path, "int4", 2, [frame(s, k, 10 * s + k, block=b, t_first=100.0 if b == 1 else 900.0) for b in (1, 2) for s in range(2) for k in range(3)])
    data = uc.load("x", tmp_path)
    assert (data.blocks, data.ticks, data.per_night, data.units) == (2, 3, 2, 2)
    c = uc.counts(data, tables(), "fifo")
    load, ref = (c[data.policies.index(p), data.ns.index(2)].sum(-2) for p in ("pull-load", "int4"))
    assert load[:, 0] == pytest.approx([12, 12])  # unit u holds block u of copy 0 and of copy 1 (copy 1's block 2 has absent frames, still 6)
    assert ref[:, 0] == pytest.approx([6, 6]) and ref[:, 1] == pytest.approx([6, 0])  # one copy: unit u is its block u only
    assert uc.counts(data, tables(), "fifo", actual=True) == pytest.approx(c)
    assert data.placement(("fifo", "pull-load", 2, 0, 1, None)) == data.placement(("fifo", "pull-load", 2, 0, 0, None)) == [(0, 1.0)]
    assert data.placement(("fifo", "int4", 2, 0, 0, None)) == [(0, 1.0)] and data.placement(("fifo", "int4", 2, 0, 1, None)) == []


def test_unit_draws_stay_within_each_night_and_two_stage_draws_nights():
    rng = np.random.default_rng(0)
    times = uc.unit_draws(3, 16, 400, rng)
    assert times.shape == (400, 48) and (times.reshape(400, 3, 16).sum(-1) == 16).all()
    two = uc.unit_draws(3, 16, 400, rng, two_stage=True)
    per_night = two.reshape(400, 3, 16).sum(-1)
    assert (two.sum(1) == 48).all() and (per_night % 16 == 0).all() and (per_night == 0).any()


def boot_on_time(tmp_path, copies, values, n_boot=4000):
    """Bootstrap of an INT4 cell (one night, 16 blocks of 10 frames) whose block b of copy c has values[c][b] of its
    frames on time, with the image statistics held fixed so only the unit draw varies."""
    t = tables()
    for copy in range(copies):
        rows = [frame(s, k, s, block=b + 1, t_first=100.0 if 2 * s + (k > 0) < values[copy][b] else 900.0)
                for b in range(16) for s in range(5) for k in range(2)]
        write(tmp_path, "int4", 5, rows, copy=copy)
    data = uc.load("x", tmp_path, ticks=2)
    assert data.per_night == 16 and data.units == 16
    st = uc.image_stats(t)
    st_b = dict(acc={k: np.full(n_boot, v) for k, v in st["acc"].items()}, **{k: np.tile(st[k], (n_boot, 1)) for k in ("w", "first", "second")})
    times = uc.unit_draws(1, data.per_night, n_boot, np.random.default_rng(1))
    ab = uc.boot_estimate(times, uc.counts(data, t, "fifo"), st_b, data.policies)
    return ab[:, data.policies.index("int4"), data.ns.index(5)] / st["acc"]["int4"]


def test_one_copy_bootstrap_sd_is_that_of_a_mean_of_its_16_blocks(tmp_path):
    values = np.random.default_rng(4).integers(0, 11, (1, 16))
    share = values[0] / 10
    got = boot_on_time(tmp_path, 1, values)
    assert got.mean() == pytest.approx(share.mean(), abs=0.01)
    assert got.std() == pytest.approx(share.std() / np.sqrt(16), rel=0.10)  # not / sqrt(32): 16 units, not 32


def test_two_copy_cell_pools_both_copies_per_unit(tmp_path):
    values = np.random.default_rng(5).integers(0, 11, (2, 16))
    got = boot_on_time(tmp_path, 2, values)
    unit = values.sum(0) / 20  # unit u: block u of both copies
    assert got.mean() == pytest.approx(unit.mean(), abs=0.01)
    assert got.std() == pytest.approx(unit.std() / np.sqrt(16), rel=0.10)


def test_draws_are_reproducible():
    t = tables()
    (s1, u1), (s2, u2), (s3, u3) = uc.draws(t, 2, 3, 50, 0), uc.draws(t, 2, 3, 50, 0), uc.draws(t, 2, 3, 50, 1)
    assert (u1 == u2).all() and (s1["w"] == s2["w"]).all() and (s1["acc"]["int4"] == s2["acc"]["int4"]).all()
    assert (u1 != u3).any() and (s1["acc"]["int4"] != s3["acc"]["int4"]).any()
    assert s1["w"].sum(1) == pytest.approx(1) and abs(s1["acc"]["int4"].mean() - 0.70) < 0.03


def pava(d, w):
    blocks = []
    for x, wt in zip(d, w):
        blocks.append([x * wt, wt, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, wt2, k = blocks.pop()
            blocks[-1] = [blocks[-1][0] + s, blocks[-1][1] + wt2, blocks[-1][2] + k]
    return np.concatenate([np.full(k, s / wt) for s, wt, k in blocks])


def test_isotonic_matches_pool_adjacent_violators():
    rng = np.random.default_rng(1)
    d, w = rng.normal(size=(50, 11)), rng.uniform(1, 9, size=(50, 11))
    fit = uc.isotonic(d, w)
    assert np.allclose(fit, [pava(x, y) for x, y in zip(d, w)])
    assert (np.diff(fit, axis=-1) >= -1e-12).all()


def test_capacity_on_hand_made_deficits():
    one = np.ones(11)
    cap = lambda d, w=one: tuple(float(x) for x in uc.capacity(np.array(d), w, GRID))
    assert cap([0, .1, .2, .3, .4, .6, 1, 2, 3, 4, 5]) == pytest.approx((13.0, 0))  # monotone: halfway from 12 to 14
    dip = [.1, .7, .1, .9, .9, .9, .9, .9, .9, .9, .9]
    assert cap(dip) == pytest.approx((8.4, 0))  # N=6 and 8 pool to .4, then .9 at 10
    heavy = one.copy()
    heavy[1] = 3
    assert cap(dip, heavy) == pytest.approx((4 + 0.4 / 0.45 * 2, 0))  # they pool to .55, so the crossing moves before 6
    assert cap([.6] + [.7] * 10) == (uc.BELOW, 1.0)
    assert cap([.2] * 11) == (32.0, 0.0)


REF = 0.70
NS = sorted(GRID + [5, 7])
OWN = {p: list(GRID) for p in uc.RULE_POLICIES} | {"int4": NS}
DESIGN = {p: list(GRID) for p in uc.RULE_POLICIES} | {"int4": NS}


def curves(**over):
    """A [rule policy, N over NS] with capacities 10.5 (int4) and 21 (load), load never under the best fixed, pull 2 pp under load
    at 32. int4's values at 5 and 7 are 0."""
    d = {"int2-mse": [1, 1, 1, 1, 1, 1, 1, 1, 3, 5, 7], "int2-p999": [1, 1, 1, 1, 1, 1, 1, 1, 3, 5, 7],
         "int4": [0, 0, 0, .4, .8, 2, 3, 4, 5, 6, 7], "pull-load": [0, 0, 0, 0, 0, 0, .2, .4, .8, 1.2, 2], "pull": [0, 0, 0, 0, 0, .2, .4, .8, 2, 3, 4]}
    d |= over
    out = np.zeros((len(uc.RULE_POLICIES), len(NS)))
    for i, p in enumerate(uc.RULE_POLICIES):
        v = dict(zip(GRID, d[p])) | {5: 0, 7: 0}
        out[i] = REF - np.array([v[n] for n in NS]) / 100
    return out


def decide(a, a_boot=None, own=OWN, grid=GRID):
    a_boot = np.repeat(a[None], 200, 0) if a_boot is None else a_boot
    return uc.rules(a, np.ones_like(a), REF, a_boot, np.ones_like(a_boot), np.full(len(a_boot), REF), NS, own, DESIGN, list(grid),
                    list(uc.RULE_POLICIES))


def jitter(a, sd_pp, n=400, seed=0):
    return a[None] + np.random.default_rng(seed).normal(0, sd_pp / 100, (n, *a.shape))


def test_all_rules_pass_and_outcome_is_supported():
    r = decide(curves())
    c = r["rules"]["capacity"]
    assert r["capacity"]["int4"]["value"] == pytest.approx(10.5) and r["capacity"]["pull-load"]["value"] == pytest.approx(21.0)
    assert r["capacity"]["int4"]["grid"] == NS and r["capacity"]["pull"]["grid"] == GRID
    assert c["status"] == "clear" and c["share"] == 1.0 and c["ratio"] == pytest.approx(2.0) and c["extra"] == pytest.approx(10.5)
    assert r["status"] == dict(capacity="clear", floor="pass", mean_gain="pass", controller="pass")
    assert r["rules"]["controller"]["pp"] == pytest.approx(2.0) and r["rules"]["controller"]["n"] == 32
    assert r["outcome"] == "supported" and r["failed"] == []


def test_capacity_true_on_point_only_is_inconclusive():
    a = curves()
    boot = np.repeat(a[None], 200, 0)
    boot[:20, uc.I_REF] = curves(int4=[0, 0, 0, 0, 0, 0, .2, .6, 2, 4, 6])[uc.I_REF]  # capacity 19: 21 < 1.25 x 19
    r = decide(a, boot)
    assert r["rules"]["capacity"]["status"] == "inconclusive" and r["rules"]["capacity"]["point_pass"]
    assert r["rules"]["capacity"]["share"] == pytest.approx(0.9) and r["outcome"] == "inconclusive" and r["failed"] == []
    boot[:20] = a
    boot[:4, uc.I_REF] = boot[:4, uc.I_LOAD]  # 98% of resamples is enough
    assert decide(a, boot)["rules"]["capacity"]["status"] == "clear"


def test_capacity_fails_on_ratio_or_on_sensor_count():
    close = decide(curves(**{"pull-load": [0, 0, 0, .2, .6, 1, 1, 1, 1, 1, 2]}))  # capacity 11.5 against 10.5
    assert close["rules"]["capacity"]["status"] == "fail" and close["outcome"] == "not supported" and close["failed"][0] == "capacity"
    a = curves(**{"int4": [0, .6, 1, 1, 1, 2, 3, 4, 5, 6, 7], "pull-load": [0, .2, .6, .6, .6, .6, .6, .6, .8, 1.2, 2], "int2-mse": [3] * 11, "int2-p999": [3] * 11})
    r = decide(a, own={q: list(GRID) for q in uc.RULE_POLICIES})  # 5.67 against 7.5: ratio 1.32 but under 3 sensors more
    c = r["rules"]["capacity"]
    assert c["ratio"] > uc.RATIO and c["extra"] < uc.MIN_SENSORS and c["status"] == "fail"


def test_reference_below_the_grid_makes_the_capacity_rule_void():
    a = curves(**{"int4": [.6, .7, .8, .9, 1, 2, 3, 4, 5, 6, 7]})
    a[uc.I_REF, NS.index(5)] = a[uc.I_REF, NS.index(7)] = REF - 0.007
    r = decide(a)
    assert r["rules"]["capacity"]["status"] == "void" and r["capacity"]["int4"]["below"] and r["rules"]["capacity"]["ratio"] is None
    assert r["outcome"] == "not supported" and r["failed"] == ["capacity (void)"]


def test_int4_extra_points_move_its_capacity():
    a = curves(**{"int4": [0, .8, .8, .8, .8, 2, 3, 4, 5, 6, 7]})
    assert decide(a)["capacity"]["int4"]["value"] == pytest.approx(7.25)  # 6 (.8) and 7 (0) pool to .4, then .8 at 8
    no_extra = {p: list(GRID) for p in uc.RULE_POLICIES}
    assert decide(a, own=no_extra)["capacity"]["int4"]["value"] == pytest.approx(4 + 0.5 / 0.8 * 2)


def test_floor_is_non_inferiority_on_the_lower_bound():
    a = curves(**{"pull-load": [0, 0, .8, 0, 0, 0, .2, .4, .8, 1.2, 2]})  # 0.8 pp under int4 at N=8
    tight = decide(a, jitter(a, 0.05))
    assert tight["rules"]["floor"]["status"] == "pass" and not tight["rules"]["floor"]["point_pass"]  # passes -1.0, misses -0.5 on the point
    assert [x["n"] for x in tight["rules"]["floor"]["rows"] if not x["point_ok"]] == [8]
    wide = decide(a, jitter(a, 0.3))  # the lower bound at N=8 goes under -1.0
    assert wide["rules"]["floor"]["status"] == "fail" and [x["n"] for x in wide["rules"]["floor"]["rows"] if not x["ok"]] == [8]
    assert wide["outcome"] == "not supported" and "floor" in wide["failed"]


def test_mean_gain_needs_its_lower_bound_above_zero():
    under = decide(curves(**{"pull-load": [.1, .1, .1, .5, .9, 1.1, 1.1, 1.1, 3.1, 5.1, 7.1]}))  # 0.1 pp under the best fixed everywhere
    assert under["rules"]["floor"]["status"] == "pass" and under["rules"]["mean_gain"]["status"] == "fail" and "mean_gain" in under["failed"]
    a = curves()
    boot = np.repeat(a[None], 200, 0)
    boot[:10, uc.I_LOAD] -= 0.05  # 5% of resamples far under: the lower end goes negative, the point stays positive
    r = decide(a, boot)
    assert r["rules"]["mean_gain"]["pp"] > 0 and r["rules"]["mean_gain"]["lo_pp"] < 0 and r["rules"]["mean_gain"]["status"] == "fail"


def test_controller_at_32_then_28_then_void():
    assert decide(curves(**{"pull": [0, 0, 0, 0, 0, .2, .4, .8, 2, 2.2, 2.5]}))["rules"]["controller"]["status"] == "fail"  # 0.5 pp
    a = curves()
    boot = np.repeat(a[None], 200, 0)
    boot[:10, uc.I_PULL, -1] = boot[:10, uc.I_LOAD, -1]
    r = decide(a, boot)
    assert r["rules"]["controller"]["pp"] == pytest.approx(2.0) and r["rules"]["controller"]["lo_pp"] < 1.0
    assert r["outcome"] == "not supported" and r["failed"] == ["controller"]
    no32 = [n for n in GRID if n != 32]
    own = {p: [n for n in g if n != 32] for p, g in OWN.items()}
    r = decide(curves(), own=own, grid=no32)
    assert r["rules"]["controller"]["n"] == 28 and r["rules"]["controller"]["pp"] == pytest.approx(1.8) and r["outcome"] == "supported"
    neither = [n for n in GRID if n < 28]
    own = {p: [n for n in g if n < 28] for p, g in OWN.items()}
    r = decide(curves(), own=own, grid=neither)
    assert r["rules"]["controller"]["status"] == "void" and r["rules"]["capacity"]["status"] == "clear"
    assert r["outcome"] == "inconclusive" and r["failed"] == []  # a void controller rule caps the outcome


def test_lower_bound_quantiles_are_configurable_and_default_to_frozen_values():
    a = curves()
    boot = np.repeat(a[None], 1000, 0)
    boot[:20, uc.I_PULL, -1] = boot[:20, uc.I_LOAD, -1]  # 2% of resamples show no controller gain
    boot[:20, uc.I_LOAD, NS.index(10)] -= 0.03  # and the same 2% put load 2 pp under the best fixed policy at N = 10
    args = (a, np.ones_like(a), REF, boot, np.ones_like(boot), np.full(len(boot), REF), NS, OWN, DESIGN, GRID, list(uc.RULE_POLICIES))
    assert uc.CONTROLLER_LO_Q == 1.0 and uc.FLOOR_LO_Q == 2.5
    r = uc.rules(*args, controller_lo_q=2.5)
    assert r["rules"]["controller"]["status"] == "pass" and r["rules"]["floor"]["status"] == "pass"
    assert r["rules"]["controller"]["lo_pp"] == pytest.approx(2.0)
    strict = uc.rules(*args, floor_lo_q=1.0, controller_lo_q=1.0)
    assert strict["rules"]["controller"]["status"] == "fail" and strict["rules"]["controller"]["lo_pp"] == pytest.approx(0.0)
    assert strict["rules"]["floor"]["status"] == "fail" and strict["rules"]["controller"]["hi_pp"] == r["rules"]["controller"]["hi_pp"]
    assert uc.rules(*args, controller_lo_q=1.0)["rules"]["floor"]["status"] == "pass"


def test_missing_n_in_the_crossing_caps_capacity_at_inconclusive():
    gone10 = [n for n in GRID if n != 10]
    own = {p: [n for n in g if n != 10] for p, g in OWN.items()}
    r = decide(curves(), own=own, grid=gone10)  # int4 crosses between 8 and 12 now
    assert r["rules"]["capacity"]["gap_crossing"] == ["int4"] and r["rules"]["capacity"]["status"] == "inconclusive"
    assert r["capacity"]["int4"]["value"] == pytest.approx(8 + 0.5 / 0.8 * 4)  # interpolated across the gap
    assert r["outcome"] == "inconclusive"
    gone4 = [n for n in GRID if n != 4]
    own = {p: [n for n in g if n != 4] for p, g in OWN.items()}
    r = decide(curves(), own=own, grid=gone4)  # far from both crossings
    assert r["rules"]["capacity"]["gap_crossing"] == [] and r["outcome"] == "supported"


def test_no_complete_n_is_not_supported():
    r = decide(np.zeros((5, len(NS))), grid=[], own={})
    assert r["outcome"] == "not supported" and r["failed"] == ["no complete N"]


def test_outcome_and_headline():
    ok = dict(capacity="clear", floor="pass", mean_gain="pass", controller="pass")
    assert uc.outcome_of(ok) == ("supported", [])
    assert uc.outcome_of(ok | dict(capacity="inconclusive")) == ("inconclusive", [])
    assert uc.outcome_of(ok | dict(capacity="void", controller="void")) == ("not supported", ["capacity (void)"])
    assert uc.outcome_of(ok | dict(floor="fail", mean_gain="fail")) == ("not supported", ["floor", "mean_gain"])
    assert uc.headline(dict(fifo="supported", fair="supported")) == "supported under both bottlenecks"
    assert uc.headline(dict(fifo="supported", fair="inconclusive")) == "not supported under both bottlenecks (fifo: supported, fair: inconclusive)"
    assert uc.headline(dict(fifo="supported")).endswith("fair: not run)")


def test_point_verdict_per_night():
    a = curves()
    pt = uc.point_rules(a, np.ones_like(a), REF, NS, OWN, GRID, list(uc.RULE_POLICIES))
    v = uc.point_verdict(pt)
    assert v["outcome"] == "supported" and v["capacity_load"] == pytest.approx(21.0) and v["controller_pp"] == pytest.approx(2.0)
    bad = curves(**{"pull-load": [0, 0, 1.5, 0, 0, 0, .2, .4, .8, 1.2, 2]})
    v = uc.point_verdict(uc.point_rules(bad, np.ones_like(a), REF, NS, OWN, GRID, list(uc.RULE_POLICIES)))
    assert v["outcome"] == "not supported" and v["failed"] == ["floor"] and v["worst_gain_pp"] == pytest.approx(-1.5)


def test_slow_pairs_drop_ticks_where_both_leaves_were_slow():
    f = dict(real=np.array([1, 1, 1, 1, 0, 0], bool), device=np.array(["a", "b", "a", "b", "r", "r"]),
             t_compute=np.array([330, 340, 330, 300, 30, 30.0]), wall_due=np.array([10.2, 10.9, 20.0, 20.1, 10.5, 11.5]),
             sensor=np.arange(6))
    assert uc.slow_pairs(f).tolist() == [True, True, False, False, True, False]  # window [10.2, 11.2); b at 20.1 was not slow
    f["wall_due"][1] = 11.3
    assert not uc.slow_pairs(f).any()  # more than 1 s apart


def night(root, name="x", reps=(0, 1), blocks=2, ticks=2, discs=("fifo", "fair"), policies=uc.RULE_POLICIES + ("jpeg90", "adaptive"),
          ns=(1, 5, 7, *GRID), skip=()):
    """Sensors beyond a policy's limit answer late. Low-confidence images are refined, in time while few sensors share the link.
    Load control and both INT2s get a second copy at 28 and 32."""
    limit = {"int2-mse": 99, "int2-p999": 99, "int4": 10, "pull-load": 99, "pull": 20, "jpeg90": 6, "adaptive": 14}
    rng = np.random.default_rng(3)
    for disc in discs:
        for n in ns:
            for rep in reps:
                for copy in (0, 1):
                    slots = [(b, s, k, int(rng.integers(100))) for b in range(1, blocks + 1) for s in range(n) for k in range(ticks)]
                    real = layout.real_slots(n, rep, ["fjord2", "fjord3"], {"0": "fjord2", "1": "fjord3"})
                    by_slot = {v: d for d, v in real.items()}
                    for p in policies:
                        if (n in (5, 7) and p != "int4") or (copy and (n < 28 or p not in ("pull-load", "int2-mse", "int2-p999"))):
                            continue
                        if (disc, p, n, rep, copy) in skip:
                            continue
                        rows = []
                        for b, s, k, image in slots:
                            pull = p in uc.PULLS and image >= 50
                            kind = ("int4" if s < 10 else "int2-mse") if p == "adaptive" else "first"
                            rows.append(frame(s, k, image, block=b, t_first=120.0 if s < limit[p] else 800.0, real=s in by_slot,
                                              device=by_slot.get(s, "fjord"), label=image, kind_sent=kind,
                                              t_refined=(300.0 if n <= 16 else 650.0) if pull else None, pred_first=image, pred_final=image if pull else None))
                        rows.append(frame(0, 0, 0, block=0, scored=False))
                        write(root, p, n, rows, rep, name, disc, copy)


def test_score_end_to_end_per_discipline(tmp_path):
    night(tmp_path)
    d = tmp_path / "runs" / "x"
    digests = [uc.write_verdict(d / "validity-r0.json", True, rep=0), uc.write_verdict(d / "validity-r1.json", True, ["fair__n08__pull__r1__c0"], rep=1)]
    kw = dict(results=tmp_path, tables=tables(), n_boot=100)
    res = uc.score("x", **kw)
    assert [v["sha256"] for v in res["verdicts"]] == digests == [hashlib.sha256((d / f"validity-r{r}.json").read_bytes()).hexdigest() for r in (0, 1)]
    assert set(res["disciplines"]) == {"fifo", "fair"} and res["reps"] == [0, 1] and res["blocks"] == 2 and res["ticks"] == 2
    fifo, fair = res["disciplines"]["fifo"], res["disciplines"]["fair"]
    assert fifo["grid"] == GRID and fair["grid"] == [n for n in GRID if n != 8] and fair["dropped"] == [8]  # missing N: only in its discipline
    assert "fair__n08__pull__r1__c0 (invalid)" in res["missing"]
    assert fifo["capacity"]["int4"]["grid"] == NS and fair["capacity"]["int4"]["grid"] == sorted([5, 7] + fair["grid"])
    assert 8 < fifo["capacity"]["int4"]["value"] < 14 and fifo["capacity"]["pull-load"]["value"] > fifo["capacity"]["int4"]["value"]
    assert set(fifo["rules"]) == set(uc.RULES) and all("status" in v for v in fifo["rules"].values())
    assert fifo["outcome"] in ("supported", "inconclusive", "not supported") and res["headline"].startswith(("supported", "not supported"))
    assert set(fifo["per_night"]) == {0, 1} and set(fifo["secondary"]) == {"450", "550"}
    assert {c["policy"] for c in fifo["cells"]} >= {"adaptive", "jpeg90"} and not any(c["in_rules"] for c in fifo["cells"] if c["policy"] == "adaptive")
    adaptive = next(c for c in fifo["cells"] if c["policy"] == "adaptive" and c["n"] == 12)
    assert adaptive["int4_sent"] == pytest.approx(10 / 12)
    fair_rows = {(x["policy"], x["n"]): x for x in fifo["fairness"]}
    assert fair_rows["int4", 12]["worst"] == 0.0 and fair_rows["int4", 4]["jain"] == pytest.approx(1.0)
    jpeg = fair_rows["jpeg90", 8]  # six of eight sensors on time: shares 1 x 6, 0 x 2
    assert jpeg["jain"] == pytest.approx(36 / (8 * 6))
    s = res["sensitivity"]
    assert set(s) == {"capacity_lower_bound", "capacity_histogram", "two_stage", "real_only", "no_correlated_slowdowns", "dev"}
    assert s["dev"] is None and s["no_correlated_slowdowns"]["dropped_frames"] == 0
    assert s["capacity_lower_bound"]["fifo"]["int4"] <= fifo["capacity"]["int4"]["value"] + 1e-9
    h = s["capacity_histogram"]["fifo"]["pull-load"]
    assert sum(b["share"] for b in h["bins"]) + h["never_cross"] + h["below"] == pytest.approx(1.0)
    assert set(s["two_stage"]) == {"fifo", "fair"} and "outcome" in s["real_only"]["fifo"]
    assert res["fidelity"]["on_time"] is not None and set(res["fidelity"]["per_device"]) == {"fjord2", "fjord3"}
    json.dumps(res)
    assert res == uc.score("x", **kw)  # same seed, same result
    assert res["quantiles"] == dict(floor_lo=2.5, controller_lo=1.0)
    assert uc.score("x", **kw, controller_lo_q=None, floor_lo_q=None) == res
    strict = uc.score("x", **kw, controller_lo_q=0.5, floor_lo_q=1.0)
    assert strict["quantiles"] == dict(floor_lo=1.0, controller_lo=0.5)
    for d in ("fifo", "fair"):
        c, cs = res["disciplines"][d]["rules"]["controller"], strict["disciplines"][d]["rules"]["controller"]
        assert c["lo_pp"] is None or cs["lo_pp"] <= c["lo_pp"]
        assert all(x["lo_pp"] <= y["lo_pp"] for x, y in zip(strict["disciplines"][d]["rules"]["floor"]["rows"], res["disciplines"][d]["rules"]["floor"]["rows"]))
    assert "H2c at the 0.5th" in uc.render(strict)
    text = uc.render(res)
    assert "## fifo" in text and "## fair" in text and digests[1] in text and "Replay fidelity" in text


def test_scoring_refuses_without_verdicts_and_leaves_out_unverified_nights(tmp_path):
    night(tmp_path, ns=(4, 6), discs=("fifo",))
    with pytest.raises(FileNotFoundError):
        uc.score("x", results=tmp_path, tables=tables(), n_boot=20)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"valid": True}))
    with pytest.raises(ValueError):
        uc.score("x", [bad], results=tmp_path, tables=tables(), n_boot=20)
    v = uc.write_verdict(tmp_path / "runs" / "x" / "validity-r0.json", False, ["fifo__n04__int4__r0__c0__k7"], rep=0)
    res = uc.score("x", results=tmp_path, tables=tables(), n_boot=20)
    assert res["reps"] == [0] and len(res["unverified_runs"]) == 14 and all("__r1__" in s for s in res["unverified_runs"])
    assert not res["valid"] and "NOT valid" in uc.render(res) and res["verdicts"][0]["sha256"] == v and "fifo__n04__int4__r0__c0 (invalid)" in res["missing"]
    assert res["disciplines"]["fifo"]["grid"] == [6] and 4 in res["disciplines"]["fifo"]["dropped"]
    uc.write_verdict(tmp_path / "runs" / "x" / "validity-r0.json", True, ["fifo__n04__int4__r0__c0", "fifo__n06__pull__r0__c0"], rep=0)
    res = uc.score("x", results=tmp_path, tables=tables(), n_boot=20)
    assert res["disciplines"]["fifo"]["outcome"] == "not supported" and res["disciplines"]["fifo"]["failed"] == ["no complete N"]
    assert "No complete N" not in uc.render(res) and "Rule grid: none" in uc.render(res)


def test_controller_falls_back_to_28_when_32_is_invalid(tmp_path):
    night(tmp_path, reps=(0,), policies=uc.RULE_POLICIES, ns=(5, 7, *GRID))
    uc.write_verdict(tmp_path / "runs" / "x" / "validity-r0.json", True, ["fifo__n32__pull__r0__c0"], rep=0)
    res = uc.score("x", results=tmp_path, tables=tables(), n_boot=50)
    assert res["disciplines"]["fifo"]["dropped"] == [32] and res["disciplines"]["fifo"]["rules"]["controller"]["n"] == 28
    assert res["disciplines"]["fair"]["rules"]["controller"]["n"] == 32


def test_fidelity_tost_passes_when_real_matches_replay_and_fails_otherwise(tmp_path):
    def put(late_real):
        for p in (tmp_path / "runs" / "x").glob("*") if (tmp_path / "runs" / "x").exists() else []:
            p.unlink()
        for rep in (0, 1):
            for disc in ("fifo", "fair"):
                rows = [frame(s, k, k, block=b, real=s < 2, device=("fjord2", "fjord3")[s] if s < 2 else "fjord",
                              t_first=(470.0 if s < 2 and late_real and k == 0 else 120.0) if k < 3 else 800.0)
                        for b in (1, 2) for s in range(6) for k in range(4)]
                write(tmp_path, "int4", 6, rows, rep, disc=disc)
        data = uc.load("x", tmp_path)
        return uc.fidelity(data, uc.unit_draws(len(data.reps), data.per_night, 300, np.random.default_rng(0)))

    same = put(False)
    assert same["on_time"]["diff_pp"] == pytest.approx(0.0) and same["equivalent"] and same["label"] == "replay fidelity demonstrated"
    assert same["tail"]["diff_pp"] == pytest.approx(0.0) and set(same["per_discipline"]) == {"fifo", "fair"}
    assert same["on_time"]["real_frames"] == 2 * 2 * 2 * 2 * 4  # nights x disciplines x blocks x real sensors x ticks
    late = put(True)
    assert late["on_time"]["diff_pp"] == pytest.approx(0.0) and late["on_time_equivalent"]  # 470 ms is still in time
    assert late["tail"]["diff_pp"] == pytest.approx(25.0) and not late["tail_equivalent"] and not late["equivalent"]
    assert late["label"] == "replay fidelity not demonstrated"


def test_real_only_and_slowdown_selections_change_what_counts(tmp_path):
    rows = [frame(s, k, k, real=s < 2, device=("fjord2", "fjord3")[s] if s < 2 else "fjord", t_first=120.0 if s < 2 else 800.0,
                  t_compute_ms=330.0 if s < 2 and k == 1 else 30.0, wall_due=100.0 + k + 0.1 * s) for s in range(4) for k in range(4)]
    write(tmp_path, "int4", 4, rows)
    data = uc.load("x", tmp_path)
    t = tables()
    i = data.policies.index("int4"), data.ns.index(4)
    allc = uc.counts(data, t, "fifo", actual=True)[i].sum((0, 1))
    real = uc.counts(data, t, "fifo", select=uc.real_only, actual=True)[i].sum((0, 1))
    slow = uc.counts(data, t, "fifo", select=uc.no_slowdowns, actual=True)[i].sum((0, 1))
    assert allc[:2] == pytest.approx([16, 8]) and real[:2] == pytest.approx([8, 8])
    assert slow[:2] == pytest.approx([12, 6])  # tick 1 of every sensor falls in the window of the two slow real frames


def test_old_single_pi_runs_still_load(tmp_path):
    d = tmp_path / "runs" / "old"
    d.mkdir(parents=True)
    rows = [dict(sensor=s, block=1, tick=k, image=k, label=1, scored=True, real=s == 0, dropped=False, t_first_ms=100.0, t_refined_ms=None,
                 pulled=False, declined=False, pred_first=1, pred_final=None, payload_bytes=10) for s in range(2) for k in range(3)]
    (d / "n02__int4__r0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    data = uc.load("old", tmp_path)
    assert data.discs == [uc.SINGLE] and list(data.frames) == [(uc.SINGLE, "int4", 2, 0, 0, None)]
    assert uc.counts(data, tables(), uc.SINGLE, actual=True)[..., 0].sum() == pytest.approx(6)


def fake_tables(root, which):
    i = np.arange(100)
    np.savez(root / f"accuracy-imagenet-{which}.npz", **{"layer2/int2/mse": i < 68, "layer2/int2/p99.9": i < 68, "layer2/int4/mse": i < 70})
    np.savez(root / f"refine-imagenet-{which}.npz", hit_first=i < 68, hit_second=i < 71, conf_first=np.where(i < 50, 0.9, 0.2))
    np.savez(root / f"refine-sweep-{which}.npz", hit_jpeg90=i < 69, hit_jpeg75=i < 66)


def test_pull_groups_come_from_the_image_sent_not_the_table_row(tmp_path):
    # Test tables are of other images: row i of a test table is not the dev image i a sensor sent. Reversing every
    # table keeps the per-group statistics, so with sent_conf (the dev confidences) the estimate must not change.
    sure = [frame(0, k, k) for k in range(4)]
    middle = [frame(1, k, 50 + k, t_refined=300.0 if k < 2 else 700.0) for k in range(4)]
    unsure = [frame(0, 4, 80, t_refined=400.0), frame(1, 4, 81, t_first=600.0, t_refined=900.0)]
    write(tmp_path, "pull-load", 2, sure + middle + unsure)
    dev = tables()
    other = uc.Tables({k: v[::-1] for k, v in dev.hits.items()}, dev.first[::-1], dev.second[::-1], dev.conf[::-1], sent_conf=dev.conf)
    assert point(tmp_path, other, "pull-load", 2) == pytest.approx(point(tmp_path, dev, "pull-load", 2))
    wrong = uc.Tables({k: v[::-1] for k, v in dev.hits.items()}, dev.first[::-1], dev.second[::-1], dev.conf[::-1])
    assert point(tmp_path, wrong, "pull-load", 2) != pytest.approx(point(tmp_path, dev, "pull-load", 2))


def test_test_tables_take_the_sent_confidence_from_the_dev_tables(tmp_path):
    fake_tables(tmp_path, "dev")
    fake_tables(tmp_path, "test")
    names = [f.format("test") for f in uc.TABLE_FILES]
    (tmp_path / uc.TEST_HASHES).write_text(json.dumps({n: hashlib.sha256((tmp_path / n).read_bytes()).hexdigest() for n in names}))
    dev, test = uc.Tables.load(tmp_path, "dev"), uc.Tables.load(tmp_path, "test")
    with np.load(tmp_path / uc.TABLE_FILES[1].format("dev")) as d:
        assert np.array_equal(test.sent_conf, d["conf_first"])
    assert np.array_equal(dev.sent_conf, dev.conf)


def test_test_tables_are_refused_unless_their_hashes_match(tmp_path):
    fake_tables(tmp_path, "dev")
    fake_tables(tmp_path, "test")
    assert uc.Tables.load(tmp_path, "dev").which == "dev"
    with pytest.raises(FileNotFoundError):
        uc.Tables.load(tmp_path, "test")
    names = [f.format("test") for f in uc.TABLE_FILES]
    good = {n: hashlib.sha256((tmp_path / n).read_bytes()).hexdigest() for n in names}
    (tmp_path / uc.TEST_HASHES).write_text(json.dumps(good | {names[1]: "0" * 64}))
    with pytest.raises(ValueError):
        uc.Tables.load(tmp_path, "test")
    (tmp_path / uc.TEST_HASHES).write_text(json.dumps({f"results/{n}": h for n, h in good.items()}))
    t = uc.Tables.load(tmp_path, "test")
    assert t.which == "test" and t.n == 100
    with pytest.raises(ValueError):
        uc.Tables.load(tmp_path, "train")

    night(tmp_path, reps=(0,), discs=("fifo",), ns=(4, 6), policies=uc.RULE_POLICIES)
    uc.write_verdict(tmp_path / "runs" / "x" / "validity-r0.json", True, rep=0)
    res = uc.score("x", results=tmp_path, which="test", n_boot=20)
    assert res["which"] == "test" and set(res["sensitivity"]["dev"]) == {"fifo"}


def test_main_writes_the_report_and_near_threshold_shares_are_rerun(tmp_path, monkeypatch):
    import sys
    fake_tables(tmp_path, "dev")
    night(tmp_path, reps=(0,), discs=("fifo",), ns=(4, 6), policies=uc.RULE_POLICIES)
    uc.write_verdict(tmp_path / "runs" / "x" / "validity-r0.json", True, rep=0)
    monkeypatch.setattr(uc, "RESULTS", tmp_path)
    monkeypatch.setattr(uc, "N_BOOT", 30)
    monkeypatch.setattr(uc, "MC_BOOT", 40)
    monkeypatch.setattr(uc, "MC_BAND", 1.0)  # every share counts as near the threshold
    monkeypatch.setattr(sys, "argv", ["uplink_criteria", "x", "--tables", "dev"])
    uc.main()
    text = (tmp_path / "criteria-x.md").read_text()
    assert text.startswith("# Shared-uplink criteria results: x") and "Tables: **dev**" in text
    res = uc.score("x", results=tmp_path, n_boot=30)
    assert res["monte_carlo"] == [dict(discipline="fifo", n_boot=40)] and "Monte Carlo reruns" in uc.render(res)
    assert uc.score("x", results=tmp_path, n_boot=31)["monte_carlo"] == []  # only at the default number of resamples
