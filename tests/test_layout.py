import pytest

from fjord import adaptive, layout

CFG = dict(seed=1, buffer_pkts=170, leaves=[dict(name="fjord2"), dict(name="fjord3")],
           groups=[dict(disciplines=["fifo", "fair"], policies=["int4", "pull-load"], ns=[4, 8]),
                   dict(disciplines=["fifo", "fair"], policies=["pull-load"], ns=[32], copies=2, reps=[0, 1]),
                   dict(disciplines=["fifo"], policies=["int4"], ns=[12], buffer_pkts=300)])


def test_stems_round_trip():
    s = layout.stem("fair", 8, "pull-load", 2, 1)
    assert s == "fair__n08__pull-load__r2__c1"
    assert layout.parse_stem(s) == dict(disc="fair", n=8, policy="pull-load", rep=2, copy=1, buffer=None, dynamics=False, k=None)
    assert layout.parse_stem(layout.run_id(s, 17))["k"] == 17
    assert layout.parse_stem(layout.stem("fifo", 12, "int4", 0, 0, 300))["buffer"] == 300
    assert layout.parse_stem(layout.dyn_stem("fifo", "pull", 1))["dynamics"]


def test_old_single_pi_names_still_parse():
    assert layout.parse_stem("n32__pull-load__r2") == dict(disc=None, n=32, policy="pull-load", rep=2, copy=0, buffer=None,
                                                           dynamics=False, k=None)
    assert layout.parse_stem("manifest") is None


def test_bad_names_rejected():
    with pytest.raises(ValueError):
        layout.stem("red", 4, "int4", 0)
    with pytest.raises(ValueError):
        layout.stem("fifo", 4, "int8", 0)


def test_sport_keeps_slot_in_low_bits_and_rotates_blocks():
    for k in range(40):
        for s in (0, 1, 31):
            p, alt = layout.sport(k, s), layout.sport(k, s, alt=True)
            assert 51200 <= p <= 65535 and 51200 <= alt <= 65535
            assert p & 0x3FF == s and alt & 0x3FF == s
            assert p != alt
    assert layout.sport(0, 3) != layout.sport(1, 3)
    assert layout.sport(0, 3) == layout.sport(14, 3)  # 14 attempts, at least 14 runs (~35 min) apart: TIME_WAIT is 60 s
    with pytest.raises(ValueError):
        layout.sport(0, 1024)


def test_schedule_seed_fresh_for_copies():
    assert layout.schedule_seed(5, 1, 3, 0) == [5, 1, 3]
    assert layout.schedule_seed(5, 1, 3, 1) != layout.schedule_seed(5, 1, 3, 0)


def test_real_slots_rotate_and_swap():
    devs = ["fjord2", "fjord3"]
    assert layout.real_slots(8, 0, devs) == {"fjord2": 0, "fjord3": 1}
    assert layout.real_slots(8, 1, devs) == {"fjord2": 3, "fjord3": 2}
    assert layout.real_slots(8, 2, devs) == {"fjord2": 4, "fjord3": 5}
    for n in (2, 4, 5, 7, 32):
        for r in range(3):
            slots = layout.real_slots(n, r, devs)
            assert len(set(slots.values())) == 2 and all(0 <= s < n for s in slots.values())
    assert layout.real_slots(1, 1, devs, {"0": "fjord2", "1": "fjord3"}) == {"fjord3": 0}
    assert layout.real_slots(1, 2, devs) == {"fjord2": 0}
    assert layout.real_slots(16, 1, ["fjord3"]) == {"fjord3": 2}
    assert set(layout.real_slots(32, 2, devs, dynamics=True).values()) == {4, 5}


def test_matrix_groups_copies_buffers_and_reps():
    r0 = layout.matrix(CFG, 0)
    stems = {r["stem"] for r in r0}
    assert len(r0) == 2 * 2 * 2 + 2 * 2 + 1
    assert "fair__n32__pull-load__r0__c1" in stems and "fifo__n12__int4__r0__c0__b300" in stems
    assert len(layout.matrix(CFG, 2)) == 8 + 1  # the copies group runs on nights 0 and 1 only
    assert [r["stem"] for r in layout.matrix(CFG, 0)] == [r["stem"] for r in r0]  # seeded
    assert [r["stem"] for r in layout.matrix(CFG, 1)] != [r["stem"].replace("__r0", "__r1") for r in r0]  # shuffled per night
    dup = dict(CFG, groups=CFG["groups"] + [dict(disciplines=["fifo"], policies=["int4"], ns=[4])])
    with pytest.raises(ValueError):
        layout.matrix(dup, 0)


def test_matrix_dynamics_and_active_slots():
    cfg = dict(seed=1, buffer_pkts=170, leaves=CFG["leaves"], dynamics=dict(steps=[[100, 8], [100, 24], [100, 12]]),
               groups=[dict(disciplines=["fifo", "fair"], policies=["pull-load", "int4"], dynamics=True)])
    runs = layout.matrix(cfg, 0)
    assert {r["stem"] for r in runs} == {"fifo__dyn__pull-load__r0", "fair__dyn__pull-load__r0", "fifo__dyn__int4__r0",
                                         "fair__dyn__int4__r0"}
    assert all(r["n"] == 24 and r["dynamics"] for r in runs)
    steps = cfg["dynamics"]["steps"]
    assert [layout.active_slots(steps, t) for t in (0, 99.9, 100, 250, 400)] == [8, 8, 24, 12, 12]


def test_adaptive_choice():
    assert adaptive.choose(None, 460) == "int4"
    assert adaptive.choose(adaptive.Last(failed=True), 460) == "int2-mse"
    # last frame: INT2 16 KiB answered 360 ms after its tick, 60 ms from send to answer -> INT4 adds ~49 ms
    fast = adaptive.Last(tick_to_answer_ms=360, send_to_answer_ms=60, payload_bytes=16 * 1024)
    assert adaptive.predict_int4_ms(fast, 29 * 1024) == pytest.approx(360 + 13 * 1024 * 8 / (16 * 1024 * 8 / 60))
    assert adaptive.choose(fast, 460, 29 * 1024) == "int4"
    slow = adaptive.Last(tick_to_answer_ms=430, send_to_answer_ms=130, payload_bytes=16 * 1024)
    assert adaptive.choose(slow, 460, 29 * 1024) == "int2-mse"
