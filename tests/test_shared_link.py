import numpy as np
import pytest

from fjord import loadctl
from fjord import shared_link as sl


def data(n=50):
    conf = np.linspace(0, 1, n)
    d = {"conf_first": conf, "z_first": np.full(n, 10000.0), "z_refine": np.full(n, 20000.0), "z_int4_mse": np.full(n, 30000.0),
         "z_int2_mse": np.full(n, 15000.0), "z_jpeg90": np.full(n, 16000.0)}
    for k in ("hit_first", "hit_refined", "hit_int4_mse", "hit_int2_mse", "hit_jpeg90", "hit_fp32"):
        d[k] = np.ones(n, bool)
    return d


T = sl.Timings(prefix_ms=100, encode_ms=0, suffix_ms=10, decode_ms=0, zlib_ms=0)


def latency(policy, n=1, mbit=10, **kw):
    return sl.simulate(sl.POLICIES[policy], n, mbit, 2000.0, kw.pop("d", data()), T, duration_s=30, warmup_s=2, **kw)


def test_one_sensor_latency_adds_up():
    f = latency("int4z")
    expected = 100 + 30000 * 8 / (10 * sl.GOODPUT * 1e3) + sl.ONE_WAY_MS + 10 + sl.RETURN_MS
    assert np.median([x["first"] - x["t0"] for x in f]) == pytest.approx(expected, rel=1e-6)


def test_two_senders_at_once_each_get_half_the_link():
    link = sl.Link(10)
    link.add(0, dict(left=1000.0))
    link.add(1, dict(left=1000.0))
    both = 2 * 1000 / link.bytes_per_ms
    assert link.next_finish() == pytest.approx(both)
    assert len(link.advance(both)) == 2


def test_pull_refines_only_unsure_images():
    f = latency("pull")
    assert all(x["refined"] == (x["conf"] < sl.TAU) for x in f)
    assert all((x["bytes"] > 10000) == x["refined"] for x in f)
    assert all(x["second"] > x["first"] for x in f if x["refined"])


def test_stream_always_sends_the_refinement_but_answers_unsure_sooner():
    p, s = latency("pull"), latency("stream")
    assert all(x["bytes"] == 30000 for x in s)
    last = lambda fr: np.median([x["second"] - x["t0"] for x in fr if x["second"]])
    assert last(s) < last(p)
    assert not any(x["second"] for x in s if x["conf"] >= sl.TAU)


def test_load_control_refines_less_when_busy():
    busy = lambda p: np.mean([x["refined"] for x in sl.simulate(sl.POLICIES[p], 12, 2, 1000.0, data(), T, duration_s=30, warmup_s=2)])
    assert busy("pull-load") < busy("pull")


def test_latency_grows_with_sensors_on_a_slow_link():
    p95 = lambda n: np.percentile([x["first"] - x["t0"] for x in latency("int4z", n=n, mbit=2)], 95)
    assert p95(8) > p95(1)


def test_local_ignores_the_link():
    assert np.median([x["first"] - x["t0"] for x in latency("local", n=20, mbit=1)]) == pytest.approx(T.local_ms)


def test_capacity_stops_at_first_miss():
    rows = {1: dict(p95_first=100), 2: dict(p95_first=200), 3: dict(p95_first=900), 4: dict(p95_first=100)}
    assert sl.capacity(rows, 500) == 2


def test_unfinished_requests_count_as_a_miss():
    assert sl.tail(np.array([1.0, np.inf, np.inf, np.inf]), 95) == np.inf
    assert sl.capacity({1: dict(p95_first=sl.tail(np.array([np.inf, np.inf]), 95))}, 500) == 0


def run(policy, n=1, mbit=10, d=None, **kw):
    p = sl.ADAPTIVE if policy == "adaptive" else sl.PACED[policy]
    return sl.paced(p, n, mbit, d if d is not None else data(), T, blocks=kw.pop("blocks", 3), **kw)


def unsure(n=50):
    return {**data(n), "conf_first": np.full(n, 0.1)}


def test_schedule_is_reproducible_and_nested_in_sensors():
    a, b, more = sl.schedule(3, 1, 4, 5, 100), sl.schedule(3, 1, 4, 5, 100), sl.schedule(3, 1, 9, 5, 100)
    for k in ("t_ms", "image"):
        assert np.array_equal(a[k], b[k])
        assert np.array_equal(a[k], more[k][:4])
    assert not np.array_equal(a["t_ms"], sl.schedule(4, 1, 4, 5, 100)["t_ms"])
    assert not np.array_equal(a["t_ms"], sl.schedule(3, 2, 4, 5, 100)["t_ms"])


def test_schedule_blocks_start_unscored_after_a_gap():
    s = sl.schedule(0, 0, 6, 4, 100)
    assert s["t_ms"].shape == s["image"].shape == (6, 5, 6)
    assert not s["scored"][0].any() and not s["scored"][:, 0].any() and s["scored"][1:, 1:].all()
    assert np.allclose(np.diff(s["t_ms"], axis=2), 1000.0)
    assert (s["t_ms"][:, 1:, 0] - s["t_ms"][:, :-1, -1] >= 1000.0).all()
    assert (s["t_ms"][:, :, 0] >= np.arange(5) * 7000.0 + 1000.0).all() and (s["t_ms"][:, :, -1] < (np.arange(5) + 1) * 7000.0).all()
    phase = s["t_ms"][:, :, 0] - np.arange(5) * 7000.0
    assert np.unique(phase).size == phase.size


def test_schedule_does_not_depend_on_the_policy():
    key = lambda r: [(f["sensor"], f["block"], f["tick"], f["image"], f["scored"]) for f in r["frames"]]
    assert key(run("int4", n=3, seed=5)) == key(run("pull-load", n=3, seed=5)) == key(run("jpeg90", n=3, seed=5, link="fair"))


def test_a_tick_while_a_frame_is_in_flight_is_dropped():
    f = run("int4", mbit=0.1)["frames"]  # about 2.7 s for one answer, so two ticks in three find the sensor busy
    assert [x["dropped"] for x in f] == [False, True, True] * (len(f) // 3)
    assert all((x["t_first_ms"] is None) == x["dropped"] for x in f)
    assert sl.score(f, sl.PACED["int4"], data()) == 0.0


def test_one_sensor_on_a_fast_link_is_never_late():
    for policy in sl.PACED:
        r = run(policy, mbit=50)
        assert len(r["frames"]) == 4 * 6 and sum(x["scored"] for x in r["frames"]) == 3 * 5
        assert not any(x["dropped"] for x in r["frames"])
        assert all(x["t_first_ms"] <= 500 for x in r["frames"])
        assert all(x["t_refined_ms"] <= 500 for x in r["frames"] if x["pulled"])
        assert sl.score(r["frames"], sl.PACED[policy], data()) == pytest.approx(100.0)
        assert 0 < r["hub_busy"] < 0.1 and 0 < r["load_average"] < 1


def test_paced_latency_adds_up_and_fields_are_named_as_the_logs():
    f = run("int4")["frames"]
    assert set(f[0]) == {"policy", "n", "sensor", "rep", "block", "tick", "scored", "image", "dropped", "t_first_ms", "t_refined_ms", "pulled", "declined"}
    assert f[0]["t_first_ms"] == pytest.approx(100 + 30000 * 8 / (10 * sl.GOODPUT * 1e3) + sl.ONE_WAY_MS + 10 + sl.RETURN_MS)


def test_without_control_every_unsure_frame_is_pulled():
    for n, mbit in ((1, 10), (12, 0.5)):
        f = [x for x in run("pull", n=n, mbit=mbit, d=unsure(), link="fair")["frames"] if not x["dropped"]]
        assert f and all(x["pulled"] and not x["declined"] and x["t_refined_ms"] > x["t_first_ms"] for x in f)
    assert not any(x["pulled"] for x in run("pull", d={**data(), "conf_first": np.full(50, 0.9)})["frames"])


def test_load_control_stops_pulling_under_a_very_high_load():
    r = run("pull-load", n=12, mbit=0.5, d=unsure(), link="fair")  # twelve sensors offer twice what the link carries
    assert r["load_average"] >= loadctl.NONE_FROM
    assert not any(x["pulled"] for x in r["frames"] if x["scored"])
    assert all(x["pulled"] for x in run("pull-load", d=unsure())["frames"])


def test_load_control_uses_the_low_threshold_between_the_two_limits(monkeypatch):
    monkeypatch.setattr(loadctl, "FULL_BELOW", 0.0)
    monkeypatch.setattr(loadctl, "NONE_FROM", 1e9)
    f = run("pull-load", mbit=50, d=data(200), blocks=8)["frames"]
    conf = data(200)["conf_first"]
    assert all(x["pulled"] == (conf[x["image"]] < loadctl.LOW_THRESHOLD) for x in f) and any(x["pulled"] for x in f)


def test_sensor_declines_a_pull_that_comes_too_late():
    late = run("pull-load", mbit=0.25, d=unsure())["frames"]  # 10 kB takes about 344 ms, the first answer about 465 ms
    assert all(x["t_first_ms"] > loadctl.VETO_AFTER_MS and x["pulled"] and x["declined"] and x["t_refined_ms"] is None for x in late)
    assert not any(x["dropped"] for x in late)
    assert not any(x["declined"] for x in run("pull-load", mbit=10, d=unsure())["frames"])
    assert not any(x["declined"] for x in run("pull", mbit=0.25, d=unsure())["frames"])


def test_fifo_and_fair_sharing_finish_in_different_orders():
    order, seen = {}, {}
    for fifo in (True, False):
        seen[fifo] = []
        link = sl.Channel(10, fifo, lambda seg: seen[fifo].append(seg["id"]))
        link.add(dict(id="big", left=3000.0))
        link.add(dict(id="small", left=1000.0))
        first = link.next_finish()
        order[fifo] = [(x["id"], first) for x in link.advance(first)]
        second = link.next_finish()
        order[fifo] += [(x["id"], first + second) for x in link.advance(second)]
    ms = lambda b: b / (10 * sl.GOODPUT * 1e3 / 8)
    assert order[True] == [("big", pytest.approx(ms(3000))), ("small", pytest.approx(ms(4000)))]
    assert order[False] == [("small", pytest.approx(ms(2000))), ("big", pytest.approx(ms(4000)))]
    assert seen[False] == ["big", "small"] and seen[True] == ["big", "small"]
    waiting = sl.Channel(10, True, lambda seg: seen.setdefault("head", []).append(seg["id"]))
    waiting.add(dict(id="a", left=1.0))
    waiting.add(dict(id="b", left=1.0))
    assert seen["head"] == ["a"]  # only the payload being served is visible


def test_two_sensors_are_answered_in_a_different_order_on_each_link():
    seed = next(s for s in range(100) if abs(np.subtract(*sl.schedule(s, 0, 2, 1, 50)["t_ms"][:, 0, 0])) < 300
                and len(set(sl.schedule(s, 0, 2, 1, 50)["image"][:, 0, 0])) == 2)
    sch = sl.schedule(seed, 0, 2, 1, 50)
    lead = int(np.argmin(sch["t_ms"][:, 0, 0]))
    size = np.full(50, 10000.0)
    size[sch["image"][lead, 0, 0]] = 90000.0  # the earlier sensor sends a payload that takes about 774 ms alone
    d = {**data(), "z_int4_mse": size}

    def answered(link):
        f = [x for x in sl.paced(sl.PACED["int4"], 2, 1, d, T, seed=seed, blocks=1, link=link)["frames"] if x["block"] == 0 and x["tick"] == 0]
        return {x["sensor"]: sch["t_ms"][x["sensor"], 0, 0] + x["t_first_ms"] for x in f}

    fifo, fair = answered("fifo"), answered("fair")
    assert fifo[lead] < fifo[1 - lead] and fair[1 - lead] < fair[lead]
    assert fair[lead] - sch["t_ms"][lead, 0, 0] == pytest.approx(100 + 100000 * 8 / (sl.GOODPUT * 1e3) + sl.ONE_WAY_MS + 10 + sl.RETURN_MS)


def test_resize_scales_sizes_to_the_given_mean():
    d = {**data(4), "z_first": np.array([1024.0, 3072.0, 2048.0, 2048.0])}
    out = sl.resize(d, {"z_first": 4.0})
    assert out["z_first"].mean() == pytest.approx(4096.0) and out["z_first"][1] == pytest.approx(3 * out["z_first"][0])
    assert d["z_first"].mean() == 2048.0 and out["z_refine"] is d["z_refine"]


def scoring_table():
    conf = np.array([0.9, 0.9, 0.9, 0.9, 0.5, 0.5, 0.5, 0.5, 0.1, 0.1])  # weights 0.4, 0.4, 0.2
    first = np.array([1, 1, 1, 0, 1, 1, 0, 0, 0, 0], bool)  # 0.75, 0.5, 0.0 by group
    refined = np.array([1, 1, 1, 1, 1, 1, 1, 0, 1, 0], bool)  # 1.0, 0.75, 0.5
    return {"conf_first": conf, "hit_first": first, "hit_refined": refined, "hit_int4_mse": refined}


def frame(image, first=None, refined=None, scored=True):
    return dict(image=image, scored=scored, dropped=first is None, t_first_ms=first, t_refined_ms=refined)


def test_score_of_a_fixed_policy_is_accuracy_times_on_time_share():
    frames = [frame(0, 100.0), frame(1, 499.0), frame(2, 501.0), frame(3), frame(4, 100.0, scored=False)]
    assert sl.score(frames, sl.PACED["int4"], scoring_table()) == pytest.approx(100 * 0.8 * 2 / 4)
    assert sl.score(frames, sl.PACED["int4"], scoring_table(), deadline=550.0) == pytest.approx(100 * 0.8 * 3 / 4)


def test_score_of_a_pull_policy_matches_a_hand_computed_value():
    frames = [frame(0, 300.0), frame(1, 600.0),  # sure: one of two on time, none refined
              frame(4, 300.0, 450.0), frame(5, 300.0, 520.0), frame(6, 300.0), frame(7),  # middle: three first, one refined, one dropped
              frame(8, 300.0, 400.0), frame(9, 300.0, 400.0),  # unsure: both refined on time
              frame(9, 300.0, 400.0, scored=False)]
    expected = 0.4 * (0.5 * 0.75) + 0.4 * ((0.75 - 0.25) * 0.5 + 0.25 * 0.75) + 0.2 * (0.0 * 0.0 + 1.0 * 0.5)
    for name in ("pull", "pull-load"):
        assert sl.score(frames, sl.PACED[name], scoring_table()) == pytest.approx(100 * expected)


class Loop:
    """A minimal event loop for driving a PacketLink by hand."""

    def __init__(self):
        import heapq
        self.heapq, self.events, self.now, self.order = heapq, [], 0.0, 0
        self.started, self.finished = {}, {}

    def at(self, when, fn, *args):
        self.order += 1
        self.heapq.heappush(self.events, (when, self.order, fn, args))

    def link(self, **kw):
        return sl.PacketLink(self.at, lambda: self.now, started=lambda s: self.started.setdefault(s["id"], self.now),
                             finished=lambda s: self.finished.setdefault(s["id"], self.now), **kw)

    def run(self):
        while self.events:
            self.now, _, fn, args = self.heapq.heappop(self.events)
            fn(*args)


S = sl.tx_ms(sl.MSS)  # one full packet on the wire
ACK = sl.ONE_WAY_MS + sl.RETURN_MS


def test_packet_time_carries_the_headers():
    assert S == pytest.approx((sl.MSS + sl.HEADER_BYTES) * 8 / (sl.PAYLOAD_MBIT * 1e3 * (sl.MSS + sl.HEADER_BYTES) / sl.MSS))
    assert sl.MSS * 8 / S / 1e3 == pytest.approx(sl.PAYLOAD_MBIT)  # full segments carry the payload rate
    assert sl.default_tlp_ms() == pytest.approx(2 * (2 * sl.ONE_WAY_MS + S))


def test_single_flow_is_never_dropped_and_keeps_the_link_busy():
    loop = Loop()
    link = loop.link(discipline="fifo")
    seg = dict(id="a", left=21 * sl.MSS)
    link.add(seg, 0)
    loop.run()
    assert loop.started["a"] == 0.0
    assert loop.finished["a"] == pytest.approx(21 * S)  # slow start keeps the queue non-empty, so it is pure serialization
    assert link.stats["drops"] == 0 and link.stats["packets"] == 21


def test_last_segment_is_shorter():
    loop = Loop()
    loop.link().add(dict(id="a", left=sl.MSS + 100), 0)
    loop.run()
    assert loop.finished["a"] == pytest.approx(S + sl.tx_ms(100))


def test_fifo_burst_over_the_buffer_drops_the_arriving_tail():
    loop = Loop()
    link = loop.link(discipline="fifo", buffer_pkts=5)
    a, b = dict(id="a", left=10 * sl.MSS), dict(id="b", left=10 * sl.MSS)
    link.add(a, 0)
    link.add(b, 1)
    assert sorted(a["pk"]["lost"]) == [6, 7, 8, 9]  # one in service, five waiting, the rest dropped on arrival
    assert sorted(b["pk"]["lost"]) == list(range(10))
    loop.run()
    assert link.stats["drops"] >= 14 and {"a", "b"} <= set(loop.finished)  # retransmissions can be dropped again


def test_fair_queue_drops_from_the_longest_flow():
    loop = Loop()
    link = loop.link(discipline="fair", buffer_pkts=5)
    a, b = dict(id="a", left=10 * sl.MSS), dict(id="b", left=10 * sl.MSS)
    link.add(a, 0)
    assert sorted(a["pk"]["lost"]) == [6, 7, 8, 9]
    link.add(b, 1)
    # b's packets push out a's queued tail until the two queues are even; on a tie the arriving flow loses
    assert sorted(a["pk"]["lost"]) == [4, 5, 6, 7, 8, 9] and sorted(b["pk"]["lost"]) == list(range(2, 10))
    assert [len(link.flows[f]) for f in (0, 1)] == [3, 2]
    loop.run()
    assert {"a", "b"} <= set(loop.finished)


def test_fair_queue_serves_flows_in_turn():
    loop = Loop()
    link = loop.link(discipline="fair")
    link.add(dict(id="big", left=3 * sl.MSS), 0)
    link.add(dict(id="small", left=sl.MSS), 1)
    loop.run()
    # big's first packet goes straight to the wire; then the queues take turns: big, small, big
    assert loop.finished["small"] == pytest.approx(3 * S) and loop.finished["big"] == pytest.approx(4 * S)
    loop = Loop()
    link = loop.link(discipline="fifo")
    link.add(dict(id="big", left=3 * sl.MSS), 0)
    link.add(dict(id="small", left=sl.MSS), 1)
    loop.run()
    assert loop.finished["small"] == pytest.approx(4 * S) and loop.finished["big"] == pytest.approx(3 * S)


def test_tail_loss_waits_for_the_probe():
    loop = Loop()
    link = loop.link(discipline="fifo", buffer_pkts=1, tlp_ms=40.0)
    link.add(dict(id="a", left=3 * sl.MSS), 0)
    loop.run()
    last_ack = 2 * S + ACK  # the timer is re-armed at every ACK
    assert loop.finished["a"] == pytest.approx(last_ack + 40.0 + S)
    assert link.stats["tlp"] == 1 and link.stats["rto"] == 0 and link.stats["drops"] == 1


def test_a_second_loss_in_the_same_frame_waits_for_the_rto():
    loop = Loop()
    link = loop.link(discipline="fifo", buffer_pkts=0, tlp_ms=40.0, rto_ms=200.0)
    link.add(dict(id="a", left=3 * sl.MSS), 0)  # 1 and 2 dropped; the probe resends both and 2 is dropped again
    loop.run()
    probe = S + ACK + 40.0
    assert loop.finished["a"] == pytest.approx(probe + S + ACK + 200.0 + S)
    assert link.stats["tlp"] == 1 and link.stats["rto"] == 1 and link.stats["drops"] == 3


def test_mid_frame_loss_is_resent_on_the_sack():
    loop = Loop()
    link = loop.link(discipline="fifo", buffer_pkts=1, tlp_ms=45.0)
    a = dict(id="a", left=12 * sl.MSS)
    link.add(a, 0)  # window 10: 0 on the wire, 1 waiting, 2-9 dropped
    assert sorted(a["pk"]["lost"]) == list(range(2, 10))
    loop.run()
    # the first ACK opens the window: 10 and 11 go out, 10 is delivered and its SACK resends 2-9 one round trip later
    assert a["pk"]["recoveries"][0] == "sack" and link.stats["tlp"] == 0
    sack = (S + ACK) + S + ACK
    assert loop.finished["a"] >= sack + 8 * S - 1e-9


def test_packet_model_paced_latency_adds_up():
    f = run("int4", mbit=sl.PAYLOAD_MBIT, discipline="fifo")["frames"]  # slow enough that slow start never idles the link
    pkts = -(-30000 // sl.MSS)
    wire = (pkts - 1) * sl.tx_ms(sl.MSS) + sl.tx_ms(30000 - (pkts - 1) * sl.MSS)
    assert f[0]["t_first_ms"] == pytest.approx(100 + wire + sl.ONE_WAY_MS + 10 + sl.RETURN_MS)
    assert f[0]["lost"] == 0 and f[0]["recoveries"] == []
    fair = run("int4", mbit=sl.PAYLOAD_MBIT, discipline="fair")["frames"]
    assert [x["t_first_ms"] for x in fair] == pytest.approx([x["t_first_ms"] for x in f])


def test_packet_model_keeps_the_schedule_and_counts_losses():
    key = lambda r: [(x["sensor"], x["block"], x["tick"], x["image"]) for x in r["frames"]]
    fluid, packet = run("int4", n=3, seed=2), run("int4", n=3, seed=2, discipline="fair", buffer_pkts=4)
    assert key(fluid) == key(packet)
    assert packet["link_stats"]["drops"] == sum(x["lost"] for x in packet["frames"])


def test_adaptive_sends_int4_first_then_int2_when_slow():
    slow = run("adaptive", mbit=0.6, discipline="fifo", theta_ms=460.0, blocks=2)["frames"]
    sent = [x["kind_sent"] for x in slow if not x["dropped"]]
    assert sent[0] == "int4" and set(sent[1:]) == {"int2-mse"}
    fast = run("adaptive", mbit=50, discipline="fifo", theta_ms=460.0)["frames"]
    assert all(x["kind_sent"] == "int4" for x in fast)
    assert sl.score(fast, sl.ADAPTIVE, data()) == pytest.approx(100.0)


def test_adaptive_follows_the_shared_rule_and_scores_per_frame():
    f = run("adaptive", n=4, mbit=1.5, discipline="fifo", theta_ms=420.0, blocks=4)["frames"]
    sent = [x for x in f if not x["dropped"]]
    assert {x["kind_sent"] for x in sent} == {"int4", "int2-mse"}  # contention moves the prediction across theta
    assert all(x["kind_sent"] is None for x in f if x["dropped"])
    d = {**data(), "hit_int2_mse": np.zeros(50, bool)}
    scored = [x for x in f if x["scored"]]
    expected = 100 * np.mean([x["kind_sent"] == "int4" and x["t_first_ms"] is not None and x["t_first_ms"] <= 500 for x in scored])
    assert sl.score(f, sl.ADAPTIVE, d) == pytest.approx(expected)


def test_capacity_of_interpolates_the_crossing_after_smoothing():
    assert sl.capacity_of([4, 6, 8], [70.0, 69.8, 69.0], 70.0) == pytest.approx(6 + (0.5 - 0.2) / (1.0 - 0.2) * 2)
    assert sl.capacity_of([4, 6], [60.0, 60.0], 70.0) == 0.0
    assert sl.capacity_of([4, 6], [70.0, 70.0], 70.0) == float("inf")
    assert list(sl.isotonic(np.array([0.0, 2.0, 1.0, 3.0]))) == [0.0, 1.5, 1.5, 3.0]
