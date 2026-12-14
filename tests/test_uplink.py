"""Paced sensors, replay sensors and the shared hub over real sockets, with stub models and short periods."""
import argparse
import asyncio
import json
import os
import random
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from fjord import adaptive, codec, data, edge, hub, loadctl, record, replay, uplink, wire
from fjord.model import ACT_SHAPES


IDS = uplink.wire_ids("layer2", "mse", "p99.9")
SLOW = float(os.environ.get("FJORD_TEST_SLOW", "1"))  # stretch every period on a slow machine


class Node(edge.Node):
    def __init__(self):
        self.split, self.calib, self.prog_calib = "layer2", "mse", "p99.9"
        self.clips, self.prog_clip = {"2": 1.0, "4": 2.0}, 2.1
        self._prefix, self._full = lambda x: x, None


def suffix(conf, delay=0.0):
    def f(a):
        time.sleep(delay)
        logits = torch.full((1, 6), float(np.log((1 - conf) / 5)))
        logits[0, 0] = float(np.log(conf))
        return logits
    return f


def activation(seed=0):
    return torch.from_numpy(np.maximum(np.random.default_rng(seed).laplace(0, .6, ACT_SHAPES["layer2"]), 0).astype(np.float32))


@pytest.fixture
def serve():
    started = []

    def start(conf=0.9, delay=0.0, log=None, monitor=None):
        srv = socket.create_server(("127.0.0.1", 0))
        h = hub.SharedHub(suffix(conf, delay), "layer2", full=suffix(conf, delay), log=log, monitor=monitor)
        t = threading.Thread(target=h.serve, args=(srv,), daemon=True)
        t.start()
        started.append((h, t, srv))
        return h, srv.getsockname()[1]

    yield start
    for h, t, srv in started:
        h.stop.set()
        t.join(timeout=5)
        srv.close()


def options(tmp_path, policy, port, **kw):
    d = dict(policy=policy, n=2, rep=0, seed=1, host="127.0.0.1", port=port, split="layer2", t0=time.monotonic() + 0.1, blocks=1, block_s=0.5, gap_s=0.05,
             ticks=3, period_s=0.12, tau=0.63, veto_ms=loadctl.VETO_AFTER_MS, timeout_s=5.0, run_id="t", out=tmp_path / f"{policy}.jsonl", slot=0)
    d.update(kw)
    for k in ("block_s", "gap_s", "period_s"):
        d[k] *= SLOW
    return argparse.Namespace(**d)


@pytest.fixture
def stub_images(monkeypatch):
    monkeypatch.setattr(data, "crop", lambda s: Image.new("RGB", (32, 32), (s.label, 0, 0)))
    monkeypatch.setattr(data, "normalize", lambda im: activation(im.getpixel((0, 0))[0])[0])
    monkeypatch.setattr(edge, "node_state", lambda: {})
    return [data.Sample(f"x/{i:05d}.JPEG", b"", i) for i in range(4)]


def make_store(tmp_path, n=4):
    node, images, blobs = Node(), [], {k: bytearray() for k in uplink.KINDS}
    for i in range(n):
        a = activation(i).numpy()
        im = Image.new("RGB", (32, 32), (i, 0, 0))
        kinds = {}
        got = {k: (uplink.encode_activation(node, a, k)) for k in ("first", "int2-mse", "int4")}
        got["refine"] = (got["first"][0], uplink.encode_refinement(a, got["first"][0]))
        for q in ("jpeg90", "jpeg75"):
            got[q] = (1.0, edge.encode_input(im, q, 0)[1])
        for kind, (scale, payload) in got.items():
            kinds[kind] = dict(offset=len(blobs[kind]), length=len(payload), scale=scale, ms=5.0)
            blobs[kind] += payload
        images.append(dict(image=i, sample_id=f"x/{i:05d}.JPEG", label=i, shape=list(a.shape), n_elems=a.size, size=[32, 32], kinds=kinds))
    record.write_store(tmp_path / "store", dict(split="layer2", calib="mse", prog_calib="p99.9", wire_ids=list(IDS)), images, blobs)
    return record.Store(tmp_path / "store")


def test_schedule_is_fixed_by_seed_rep_and_slot():
    a, b = uplink.schedule(3, 1, 5, 100), uplink.schedule(3, 1, 5, 100)
    assert a == b and a != uplink.schedule(3, 1, 6, 100) and a != uplink.schedule(3, 2, 5, 100)
    assert len(a) == 17 * 6 and sum(t.scored for t in a) == 16 * 5
    assert not any(t.scored for t in a if t.block == 0 or t.tick == 0)
    by_block = {}
    for t in a:
        by_block.setdefault(t.block, []).append(t.t_s)
    for blk in range(16):  # at least the gap between a block's last tick and the next block's first
        assert min(by_block[blk + 1]) - max(by_block[blk]) >= 1.0 - 1e-9
    assert max(t.t_s for t in a) < uplink.run_seconds()


def test_the_physical_sensor_moves_slot_each_repetition():
    assert [uplink.real_slot(4, r) for r in range(5)] == [0, 1, 2, 3, 0]


@pytest.mark.parametrize("policy", ["int2-mse", "int2-p999", "int4", "jpeg90"])
def test_fixed_policies_get_one_answer_per_tick(tmp_path, serve, stub_images, policy):
    _, port = serve(conf=0.2)
    recs = uplink.run_sensor(options(tmp_path, policy, port), node=Node(), items=stub_images)
    assert len(recs) == 6 and not any(r["dropped"] or r["pulled"] for r in recs)
    assert all(r["t_first_ms"] is not None and r["t_refined_ms"] is None and r["pred_first"] == 0 for r in recs)
    assert [r["scored"] for r in recs] == [False] * 3 + [False, True, True]
    assert json.loads((tmp_path / f"{policy}.jsonl").read_text().splitlines()[0])["policy"] == policy


def test_hub_pulls_when_unsure_and_not_when_sure(tmp_path, serve, stub_images):
    _, port = serve(conf=0.3)
    recs = uplink.run_sensor(options(tmp_path, "pull", port), node=Node(), items=stub_images)
    assert all(r["pulled"] and r["t_refined_ms"] > r["t_first_ms"] for r in recs)
    assert recs[0]["payload_bytes"] > len(uplink.encode_activation(Node(), activation(recs[0]["label"]).numpy(), "first")[1])
    _, port = serve(conf=0.9)
    recs = uplink.run_sensor(options(tmp_path, "pull", port), node=Node(), items=stub_images)
    assert not any(r["pulled"] for r in recs)


def test_a_busy_hub_stops_pulling_only_under_load_control(tmp_path, serve, stub_images):
    busy = loadctl.Monitor()
    for i in range(5):
        busy.set(f"other{i}", loadctl.QUEUED, 0.0)  # five other connections that never finish
    busy.advance(1e12)
    _, port = serve(conf=0.3, monitor=busy)
    assert not any(r["pulled"] for r in uplink.run_sensor(options(tmp_path, "pull-load", port), node=Node(), items=stub_images))
    assert all(r["pulled"] for r in uplink.run_sensor(options(tmp_path, "pull", port), node=Node(), items=stub_images))


def test_the_sensor_declines_a_late_pull_and_the_hub_forgets_it(tmp_path, serve, stub_images):
    log = (tmp_path / "hub.jsonl").open("w")
    h, port = serve(conf=0.3, log=log)
    recs = uplink.run_sensor(options(tmp_path, "pull-load", port, veto_ms=-1.0), node=Node(), items=stub_images)
    assert all(r["pulled"] and r["declined"] and r["t_refined_ms"] is None for r in recs)
    time.sleep(0.1)
    assert h.monitor.busy == 0
    events = [json.loads(x)["event"] for x in (tmp_path / "hub.jsonl").read_text().splitlines()]
    assert events.count("decline") == 6 and events.count("request") == 6
    plain = uplink.run_sensor(options(tmp_path, "pull", port, veto_ms=-1.0), node=Node(), items=stub_images)
    assert not any(r["declined"] for r in plain)  # only load control lets the sensor decline


def test_a_tick_that_fires_while_busy_is_dropped(tmp_path, serve, stub_images):
    _, port = serve(conf=0.9, delay=0.16 * SLOW)  # each answer takes longer than one period, less than two
    recs = uplink.run_sensor(options(tmp_path, "int4", port), node=Node(), items=stub_images)
    assert [r["dropped"] for r in recs if r["block"] == 0] == [False, True, False]
    assert all(r["t_first_ms"] is None for r in recs if r["dropped"])


def test_replay_sends_the_same_bytes_as_the_device(tmp_path):
    store = make_store(tmp_path)
    node, a = Node(), activation(2).numpy()
    scale, payload = uplink.encode_activation(node, a, "int4")
    assert store.payload(2, "int4") == payload
    want = uplink.activation_header("first", a.shape, uplink.encode_activation(node, a, "first")[0], a.size,
                                    len(store.payload(2, "first")), IDS, 7, "pull-load", 0.63)
    assert replay.first_header(store, 2, "first", 7, "pull-load", 0.63) == want
    assert want.flags == wire.FLAG_ZLIB | wire.FLAG_HUB_PULL | wire.FLAG_LOAD and want.tau == pytest.approx(0.63)
    assert replay.first_header(store, 2, "first", 7, "int2-p999", 0.63).flags == wire.FLAG_ZLIB
    assert replay.first_header(store, 2, "jpeg90", 7, "jpeg90", 0.63).fmt == wire.FMT_JPEG


def test_a_stalled_recording_is_replayed_at_the_median(tmp_path):
    store = make_store(tmp_path)
    store.images[1]["kinds"]["int4"]["ms"] = 400.0
    assert store.compute_ms(1, "int4") == store.median["int4"] == 5.0 and store.compute_ms(0, "int4") == 5.0


@pytest.mark.parametrize("policy,conf,pulled", [("int4", 0.3, False), ("jpeg90", 0.3, False), ("pull", 0.3, True), ("pull-load", 0.9, False)])
def test_replay_sensors_follow_the_protocol(tmp_path, serve, policy, conf, pulled):
    h, port = serve(conf=conf)
    args = options(tmp_path, policy, port, slots=[1, 2, 3], n=4)
    recs = asyncio.run(replay.run(args, make_store(tmp_path)))
    assert len(recs) == 18 and {r["sensor"] for r in recs} == {1, 2, 3} and not any(r["real"] or r["dropped"] for r in recs)
    assert all(r["pulled"] == pulled and (r["t_refined_ms"] is not None) == pulled and r["pred_first"] == 0 for r in recs)
    assert all(r["t_first_ms"] >= r["t_compute_ms"] for r in recs)
    want = [(t.block, t.tick, t.image) for t in uplink.schedule(1, 0, 2, 4, 1, 0.5 * SLOW, 0.05 * SLOW, 3, 0.12 * SLOW)]
    assert [(r["block"], r["tick"], r["image"]) for r in recs if r["sensor"] == 2] == want


def test_many_connections_are_served_one_at_a_time_in_arrival_order(tmp_path, serve):
    log = (tmp_path / "hub.jsonl").open("w")
    h, port = serve(conf=0.9, delay=0.02, log=log)
    args = options(tmp_path, "int4", port, slots=list(range(8)), n=8, period_s=0.3, block_s=1.0)
    recs = asyncio.run(replay.run(args, make_store(tmp_path)))
    assert len(recs) == 48 and not any(r["dropped"] for r in recs)
    time.sleep(0.1)
    reqs = [json.loads(x) for x in (tmp_path / "hub.jsonl").read_text().splitlines()]
    reqs = sorted((r for r in reqs if r["event"] == "request"), key=lambda r: r["t_dequeue_ns"])
    assert len(reqs) == 48
    assert all(a["t_done_ns"] <= b["t_dequeue_ns"] for a, b in zip(reqs, reqs[1:]))  # never two at once
    assert [r["t_last_ns"] for r in reqs] == sorted(r["t_last_ns"] for r in reqs)  # in order of arrival
    assert {r["label"] for r in reqs} == {f"t/s{i}/replay" for i in range(8)}
    assert h.monitor.busy == 0


def test_a_refinement_without_a_first_stage_closes_only_that_connection(serve):
    h, port = serve(conf=0.9)
    bad, good = socket.create_connection(("127.0.0.1", port)), socket.create_connection(("127.0.0.1", port))
    a = activation().numpy()
    bits = uplink.encode_refinement(a, 0.7)
    wire.send_frame(bad, uplink.activation_header("refine", a.shape, 0.7, a.size, len(bits), IDS, 1), bits)
    bad.settimeout(5)
    assert bad.recv(1) == b""
    scale, payload = uplink.encode_activation(Node(), a, "int4")
    wire.send_frame(good, uplink.activation_header("int4", a.shape, scale, a.size, len(payload), IDS, 2), payload)
    assert wire.recv_response(good).request_id == 2
    bad.close(), good.close()
    time.sleep(0.1)
    assert h.monitor.busy == 0


def test_streams_are_refused_on_a_shared_hub(serve):
    _, port = serve()
    s = socket.create_connection(("127.0.0.1", port))
    wire.send_frame(s, wire.Header(codec.FMT_AFFINE_U, 2, (1, 1, 1, 4), 1.0, 0, 4, 1, flags=wire.FLAG_STREAM), b"\x00")
    s.settimeout(5)
    assert s.recv(1) == b""
    s.close()


def test_calibration_measures_the_sensor_against_the_recording(tmp_path):
    store = make_store(tmp_path)
    rows = [dict(real=True, n=1, dropped=False, scored=True, image=i, policy="int4", t_compute_ms=5.0 + 4.0 + i) for i in range(3)]
    rows += [dict(real=True, n=1, dropped=False, scored=True, image=0, policy="pull", t_compute_ms=6.0, t_refine_encode_ms=7.5)]
    rows += [dict(real=False, n=1, dropped=False, scored=True, image=0, policy="int4", t_compute_ms=99.0),   # not the device
             dict(real=True, n=4, dropped=False, scored=True, image=0, policy="int4", t_compute_ms=99.0),    # not alone
             dict(real=True, n=1, dropped=False, scored=False, image=0, policy="int4", t_compute_ms=99.0)]   # warm-up
    log = tmp_path / "n01__x__r0.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert record.offsets(store, [log]) == {"first": 1.0, "int4": 5.0, "refine": 2.5}
    store.offset = {"int4": 5.0}
    assert store.compute_ms(0, "int4") == 10.0 and store.compute_ms(0, "first") == 5.0


# --- shared3 sensor runtime: ports, wall-clock start, missed frames, adaptive, per-frame state ----------------------

FIXTURE = Path(__file__).parent / "fixtures" / "shared3"
FRAMES = [json.loads(x) for x in (FIXTURE / "frames.jsonl").read_text().splitlines()]
EXTRA_KEYS = {"t0_conv_err_ms"}  # logged on every row, not in the fixture rows


def free_base(n: int) -> int:
    """A port p with p .. p+n-1 all free on this machine."""
    rng = random.Random()
    while True:
        base = rng.randrange(20000, 30000)
        socks = []
        try:
            for i in range(n):
                s = socket.socket()
                socks.append(s)
                s.bind(("", base + i))
            return base
        except OSError:
            continue
        finally:
            for s in socks:
                s.close()


def check_schema(recs):
    """Every row carries the fields common to the golden rows and only fields some golden row has."""
    common = set.intersection(*(set(r) for r in FRAMES))
    union = set.union(*(set(r) for r in FRAMES)) | EXTRA_KEYS
    for r in recs:
        assert common | EXTRA_KEYS <= set(r), sorted(common | EXTRA_KEYS - set(r))
        assert set(r) <= union, sorted(set(r) - union)


class StallHub:
    """A hub that answers every frame except where act(attempt, label, request_id) says "stall" (never answer) or
    "close" (drop the connection). attempt counts the hellos already seen for that label."""

    def __init__(self, act=lambda attempt, label, rid: None):
        self.act = act
        self.srv = socket.create_server(("127.0.0.1", 0))
        self.port = self.srv.getsockname()[1]
        self.hellos, self.requests, self.conns = [], [], []
        self.lock = threading.Lock()
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self):
        while True:
            try:
                conn, addr = self.srv.accept()
            except OSError:
                return
            self.conns.append(conn)
            threading.Thread(target=self.handle, args=(conn, addr[1]), daemon=True).start()

    def handle(self, conn, peer_port):
        label, attempt = None, 0
        try:
            while True:
                hdr, payload = wire.recv_frame(conn)
                if hdr.fmt == wire.FMT_HELLO:
                    label = payload.decode()
                    with self.lock:
                        attempt = sum(h[0] == label for h in self.hellos)
                        self.hellos.append((label, peer_port))
                    continue
                with self.lock:
                    self.requests.append((label, hdr.request_id, hdr.bits, attempt))
                what = self.act(attempt, label, hdr.request_id)
                if what == "stall":
                    continue
                if what == "close":
                    conn.close()
                    return
                wire.send_response(conn, hdr.request_id, [0, 1, 2, 3, 4], 0, 0, confidence=0.9)
        except (OSError, wire.FrameError):
            pass

    def close(self):
        self.srv.close()
        for c in self.conns:
            try:
                c.close()
            except OSError:
                pass


@pytest.fixture
def stall_hub():
    hubs = []

    def start(act):
        h = StallHub(act)
        hubs.append(h)
        return h

    yield start
    for h in hubs:
        h.close()


def test_the_sensor_binds_its_source_port_and_logs_the_run_fields(tmp_path, serve, stub_images):
    log = (tmp_path / "hub.jsonl").open("w")
    _, port = serve(conf=0.9, log=log)
    base = free_base(4)
    rid = "fifo__n02__int4__r0__c1__k3"
    recs = uplink.run_sensor(options(tmp_path, "int4", port, slot=1, sport=base, sport_alt=base + 2, run_id=rid, device="pi-a",
                                     copy=1), node=Node(), items=stub_images)
    time.sleep(0.1)
    opens = [e for e in map(json.loads, (tmp_path / "hub.jsonl").read_text().splitlines()) if e["event"] == "open"]
    assert [e["peer"] for e in opens] == [f"127.0.0.1:{base + 1}"] and opens[0]["label"] == f"{rid}/s1/real"
    assert all(r["sport"] == base + 1 and r["device"] == "pi-a" and r["attempt_k"] == 3 and r["discipline"] == "fifo"
               and r["copy"] == 1 and r["kind_sent"] == "int4" and r["active"] and not r["missed"] for r in recs)
    want = uplink.schedule(1, 0, 1, 4, 1, 0.5 * SLOW, 0.05 * SLOW, 3, 0.12 * SLOW, copy=1)
    assert [r["image"] for r in recs] == [t.image for t in want]
    check_schema(recs)


def test_copy_zero_keeps_the_original_draws():
    assert uplink.schedule(3, 1, 5, 100) == uplink.schedule(3, 1, 5, 100, copy=0) != uplink.schedule(3, 1, 5, 100, copy=1)
    rng = np.random.default_rng([3, 1, 5])
    assert uplink.schedule(3, 1, 5, 100)[0].t_s == pytest.approx(1.0 + rng.uniform(0, 1))


def test_a_source_port_in_use_fails_fast_naming_the_port(tmp_path, stub_images):
    base = free_base(1)
    holder = socket.socket()
    holder.bind(("", base))
    holder.listen()
    try:
        t = time.monotonic()
        with pytest.raises(edge.PortInUse, match=str(base)):
            edge.connect("127.0.0.1", 1, timeout_s=30.0, source_port=base)
        with pytest.raises(edge.PortInUse, match=str(base)):
            uplink.run_sensor(options(tmp_path, "int4", 1, sport=base), node=Node(), items=stub_images)
        assert time.monotonic() - t < 2.0
    finally:
        holder.close()


def test_wall_clock_start_is_converted_with_the_tightest_read():
    walls = iter([1000.0, 2000.0, 3000.0, 4000.0, 5000.0])
    monos = iter([0.0, 0.010, 1.0, 1.002, 2.0, 2.001, 3.0, 3.004, 4.0, 4.003])  # read 3 has the tightest bracket
    t0, err = uplink.wall_to_monotonic(3010.0, wall=lambda: next(walls), mono=lambda: next(monos))
    assert err == pytest.approx(1.0) and t0 == pytest.approx(2.0005 + 10.0)
    args = argparse.Namespace(t0_wall=time.time() + 3.0, t0=None)
    t0, t0_wall, err = uplink.timeline(args)
    assert t0 - time.monotonic() == pytest.approx(3.0, abs=0.05) and t0_wall == args.t0_wall and 0 <= err < 5


def test_the_sensor_starts_at_the_wall_clock_time(tmp_path, serve, stub_images):
    _, port = serve(conf=0.9)
    t0_wall = time.time() + 0.2
    recs = uplink.run_sensor(options(tmp_path, "int4", port, t0=None, t0_wall=t0_wall), node=Node(), items=stub_images)
    want = uplink.schedule(1, 0, 0, 4, 1, 0.5 * SLOW, 0.05 * SLOW, 3, 0.12 * SLOW)
    assert [r["wall_due"] for r in recs] == pytest.approx([t0_wall + t.t_s for t in want])
    assert all(r["t0_conv_err_ms"] is not None and r["tick_late_ms"] < 20 for r in recs)


def test_a_stalled_reply_is_missed_then_the_sensor_reconnects_and_goes_on(tmp_path, stall_hub, stub_images):
    hub_ = stall_hub(lambda attempt, label, rid: "stall" if attempt == 0 and rid == 1 else None)
    base, alt = free_base(1), free_base(1)
    recs = uplink.run_sensor(options(tmp_path, "int4", hub_.port, timeout_s=0.3 * SLOW, sport=base, sport_alt=alt), node=Node(),
                             items=stub_images)
    assert recs[1]["missed"] and recs[1]["error"] == "timeout" and recs[1]["t_first_ms"] is None
    assert recs[2]["dropped"] and recs[2]["sport"] == alt  # due while waiting
    assert all(r["t_first_ms"] is not None and r["sport"] == alt for r in recs[3:])
    assert recs[0]["sport"] == base and [p for _, p in hub_.hellos] == [base, alt]
    check_schema(recs)


def test_a_second_failure_gives_up_on_the_remaining_ticks(tmp_path, stall_hub, stub_images):
    hub_ = stall_hub(lambda attempt, label, rid: "close" if (attempt, rid) in ((0, 0), (1, 3)) else None)
    recs = uplink.run_sensor(options(tmp_path, "int4", hub_.port, timeout_s=0.3 * SLOW), node=Node(), items=stub_images)
    assert recs[0]["missed"] and recs[0]["error"] == "reset"
    assert recs[1]["t_first_ms"] is not None
    assert recs[3]["error"] == "reset" and all(r["missed"] and r["error"] == "gave_up" for r in recs[4:])
    assert len(recs) == 6 and len(hub_.hellos) == 2


def test_adaptive_sends_int4_while_it_fits_and_int2_after_a_drop(tmp_path, serve, stub_images):
    log = (tmp_path / "hub.jsonl").open("w")
    _, port = serve(conf=0.9, log=log)
    fits = uplink.run_sensor(options(tmp_path, "adaptive", port, theta_ms=1e6, run_id="a"), node=Node(), items=stub_images)
    assert [r["kind_sent"] for r in fits] == ["int4"] * 6
    tight = uplink.run_sensor(options(tmp_path, "adaptive", port, theta_ms=1.0, run_id="b"), node=Node(), items=stub_images)
    assert [r["kind_sent"] for r in tight] == ["int4"] + ["int2-mse"] * 5
    time.sleep(0.1)
    bits = [e["bits"] for e in map(json.loads, (tmp_path / "hub.jsonl").read_text().splitlines())
            if e["event"] == "request" and e["label"] == "b/s0/real"]
    assert bits == [4, 2, 2, 2, 2, 2]
    _, slow = serve(conf=0.9, delay=0.16 * SLOW)
    dropped = uplink.run_sensor(options(tmp_path, "adaptive", slow, theta_ms=1e6, run_id="c"), node=Node(), items=stub_images)
    assert [r["dropped"] for r in dropped[:3]] == [False, True, False]
    assert [r["kind_sent"] for r in dropped[:4]] == ["int4", "int4", "int2-mse", "int4"]


def test_adaptive_uses_the_size_of_the_last_int4_sent():
    last = adaptive.Last(300.0, 100.0, 20000)
    small, big = uplink.choose_kind(uplink.POLICIES["adaptive"], last, 400.0, 22000), \
        uplink.choose_kind(uplink.POLICIES["adaptive"], last, 400.0, 60000)
    assert (small, big) == ("int4", "int2-mse")
    assert uplink.choose_kind(uplink.POLICIES["adaptive"], uplink.failed(last), 1e9, 1) == "int2-mse"
    assert uplink.choose_kind(uplink.POLICIES["pull"], None, 0.0, 1) == "first"


def test_node_state_is_sampled_before_the_run_and_once_per_block():
    calls, now = [], [0.0]
    read = lambda: calls.append(now[0]) or dict(pi_temp_c=50.0, pi_clock_hz=1, throttled_flags="0x0")
    s = uplink.NodeSampler(False, lambda: now[0], read)
    for t in uplink.schedule(0, 0, 0, 4, blocks=2, ticks=3):
        s.after(t, t.tick == 2)
    assert len(calls) == 1 + 3 and s.state["pi_temp_c"] == 50.0
    calls.clear()
    g = uplink.NodeSampler(True, lambda: now[0], read)
    for i in range(30):
        now[0] = float(i)
        g.after(uplink.Tick(i, 0, i, True, 0), False)
    assert calls == [0.0, 10.0, 20.0]


NETSTAT = """TcpExt: SyncookiesSent SyncookiesRecv TCPLossProbes TCPLossProbeRecovery
TcpExt: 0 0 17 3
IpExt: InNoRoutes InTruncatedPkts
IpExt: 0 0
"""
NET_DEV = """Inter-|   Receive                                                |  Transmit
 face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed
    lo:    1000      10    0    0    0     0          0         0     1000      10    0    0    0     0       0          0
  eth0: 123456789  98765    0    1    0     0          0        42     5555      66    0    0    0     0       0          0
"""
SOFTIRQS = """                    CPU0       CPU1       CPU2       CPU3
          HI:          0          1          0          0
      NET_TX:          5          6          7          8
      NET_RX:        100        200        300        400
"""


def test_proc_parsers_read_the_counters():
    assert uplink.parse_netstat(NETSTAT) == 17 and uplink.parse_netstat(NETSTAT, name="Nope") is None and uplink.parse_netstat(None) is None
    assert uplink.parse_net_dev(NET_DEV) == (98765, 42) and uplink.parse_net_dev(NET_DEV, "wlan0") == (None, None)
    assert uplink.parse_softirqs(SOFTIRQS) == 1000 and uplink.parse_softirqs("") is None
    assert uplink.parse_throttled("50005\n") == "0x50005" and uplink.parse_throttled("0x0") == "0x0" and uplink.parse_throttled(None) == "unknown"


def test_node_sample_reads_sysfs_and_is_null_off_a_pi(tmp_path, monkeypatch):
    monkeypatch.setattr(uplink, "vcgencmd_throttled", lambda timeout_s=2.0: "unknown")  # no firmware in the test
    (tmp_path / "temp").write_text("58500\n")
    (tmp_path / "freq").write_text("1200000\n")
    got = uplink.node_sample(tmp_path / "temp", tmp_path / "freq", tmp_path / "missing")
    assert got == dict(pi_temp_c=58.5, pi_clock_hz=1200000000, throttled_flags="unknown")
    (tmp_path / "thr").write_text("0\n")
    assert uplink.node_sample(tmp_path / "temp", tmp_path / "freq", tmp_path / "thr")["throttled_flags"] == "0x0"
    assert uplink.node_sample(tmp_path / "x", tmp_path / "y", tmp_path / "z") == dict(pi_temp_c=None, pi_clock_hz=None, throttled_flags=None)


def test_node_sample_falls_back_to_the_firmware_when_sysfs_lacks_the_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(uplink, "vcgencmd_throttled", lambda timeout_s=2.0: "0x50005")
    (tmp_path / "temp").write_text("58500\n")
    (tmp_path / "freq").write_text("1200000\n")
    assert uplink.node_sample(tmp_path / "temp", tmp_path / "freq", tmp_path / "missing")["throttled_flags"] == "0x50005"


def test_no_gc_pauses_freezes_and_restores():
    import gc
    assert gc.isenabled()
    with uplink.no_gc_pauses():
        assert not gc.isenabled() and gc.get_freeze_count() > 0
    assert gc.isenabled() and gc.get_freeze_count() == 0


def test_line_log_writes_every_line_in_order(tmp_path):
    out = tmp_path / "x.jsonl"
    with uplink.LineLog(out) as log:
        for i in range(1000):
            log.write(f"{i}\n")
    assert out.read_text().splitlines() == [str(i) for i in range(1000)]
