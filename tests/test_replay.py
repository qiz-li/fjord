"""Replay sensors in shared3 runs: bound ports, missed frames, adaptive, dynamics gating, explicit offsets, flushing."""
import asyncio
import json
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from fjord import record, replay
from test_uplink import SLOW, StallHub, check_schema, free_base, make_store, options, serve, stall_hub  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent


def run(args, store):
    return asyncio.run(replay.run(args, store))


def hub_events(path: Path) -> list[dict]:
    time.sleep(0.1)
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_replay_sensors_bind_their_source_ports(tmp_path, serve):
    log = (tmp_path / "hub.jsonl").open("w")
    _, port = serve(conf=0.9, log=log)
    base = free_base(4)
    recs = run(options(tmp_path, "int4", port, slots=[1, 3], n=4, sport=base, run_id="fair__n04__int4__r0__c0__k2",
                       device="router", offsets={}), make_store(tmp_path))
    opens = {e["label"]: e["peer"] for e in hub_events(tmp_path / "hub.jsonl") if e["event"] == "open"}
    assert opens == {f"fair__n04__int4__r0__c0__k2/s{s}/replay": f"127.0.0.1:{base + s}" for s in (1, 3)}
    assert {(r["sensor"], r["sport"]) for r in recs} == {(1, base + 1), (3, base + 3)}
    assert all(r["attempt_k"] == 2 and r["discipline"] == "fair" and r["device"] == "router" and not r["real"] for r in recs)
    check_schema(recs)


def test_a_replay_port_in_use_fails_fast(tmp_path, serve):
    _, port = serve(conf=0.9)
    base = free_base(3)
    holder = socket.socket()
    holder.bind(("", base + 2))
    try:
        t = time.monotonic()
        with pytest.raises(replay.PortInUse, match=str(base + 2)):
            run(options(tmp_path, "int4", port, slots=[1, 2], sport=base), make_store(tmp_path))
        assert time.monotonic() - t < 2.0
    finally:
        holder.close()


def test_one_stalled_replay_sensor_reconnects_and_one_that_fails_twice_gives_up_alone(tmp_path, stall_hub):
    def act(attempt, label, rid):
        if label.endswith("/s1/replay") and attempt == 0 and rid == 1:
            return "stall"
        if label.endswith("/s2/replay") and rid in (1, 3):
            return "close"
        return None

    h = stall_hub(act)
    base, alt = free_base(4), free_base(4)
    recs = run(options(tmp_path, "int4", h.port, slots=[1, 2, 3], n=4, timeout_s=0.3 * SLOW, sport=base, sport_alt=alt),
               make_store(tmp_path))
    by = {s: [r for r in recs if r["sensor"] == s] for s in (1, 2, 3)}
    assert all(len(v) == 6 for v in by.values())
    s1 = by[1]
    assert s1[1]["missed"] and s1[1]["error"] == "timeout" and s1[2]["dropped"]
    assert all(r["t_first_ms"] is not None and r["sport"] == alt + 1 for r in s1[3:])
    s2 = by[2]
    assert s2[1]["error"] == "reset" and s2[3]["error"] == "reset" and all(r["error"] == "gave_up" for r in s2[4:])
    assert not any(r["missed"] or r["dropped"] for r in by[3])
    assert sorted(p for _, p in h.hellos) == sorted([base + 1, base + 2, base + 3, alt + 1, alt + 2])
    check_schema(recs)


def test_replay_adaptive_follows_the_rule_with_the_stored_int4_size(tmp_path, serve):
    log = (tmp_path / "hub.jsonl").open("w")
    _, port = serve(conf=0.9, log=log)
    store = make_store(tmp_path)
    fits = run(options(tmp_path, "adaptive", port, slots=[1], theta_ms=1e6, run_id="a"), store)
    tight = run(options(tmp_path, "adaptive", port, slots=[1], theta_ms=1.0, run_id="b"), store)
    assert [r["kind_sent"] for r in fits] == ["int4"] * 6
    assert [r["kind_sent"] for r in tight] == ["int4"] + ["int2-mse"] * 5
    reqs = [e for e in hub_events(tmp_path / "hub.jsonl") if e["event"] == "request" and e["label"] == "b/s1/replay"]
    assert [e["bits"] for e in reqs] == [4, 2, 2, 2, 2, 2]
    assert [r["payload_bytes"] for r in tight] == [len(store.payload(r["image"], r["kind_sent"])) for r in tight]


def test_inactive_slots_keep_their_connection_and_log_without_sending(tmp_path, serve):
    log = (tmp_path / "hub.jsonl").open("w")
    _, port = serve(conf=0.9, log=log)
    switch = 0.5 * SLOW  # warm-up block: slots 0..1 active; then slots 0..2
    recs = run(options(tmp_path, "int4", port, slots=[1, 2], n=3, active=[[switch, 2], [10.0, 3]]), make_store(tmp_path))
    s2 = [r for r in recs if r["sensor"] == 2]
    assert [r["active"] for r in s2] == [r["block"] == 1 for r in s2]
    assert all(r["t_first_ms"] is None and r["payload_bytes"] == 0 and not r["dropped"] and not r["missed"] for r in s2 if not r["active"])
    assert all(r["active"] for r in recs if r["sensor"] == 1)
    events = hub_events(tmp_path / "hub.jsonl")
    assert sum(e["event"] == "request" and e["label"] == "t/s2/replay" for e in events) == 3
    assert sum(e["event"] == "open" and e["label"] == "t/s2/replay" for e in events) == 1
    check_schema(recs)


def test_offsets_are_taken_from_the_command_line_not_the_index(tmp_path, serve, monkeypatch):
    store = make_store(tmp_path)
    index = json.loads((tmp_path / "store" / "index.json").read_text())
    index["offsets"] = {"int4": 900.0}
    (tmp_path / "store" / "index.json").write_text(json.dumps(index))
    assert record.Store(tmp_path / "store").compute_ms(0, "int4") == 905.0  # the old behaviour, without a dict
    assert record.Store(tmp_path / "store", offsets={}).compute_ms(0, "int4") == 5.0
    assert record.Store(tmp_path / "store", offsets={"int4": 2.0}).compute_ms(0, "int4") == 7.0
    _, port = serve(conf=0.9)
    recs = run(options(tmp_path, "int4", port, slots=[1], offsets={"int4": 7.0}), record.Store(tmp_path / "store"))
    assert {r["t_compute_ms"] for r in recs} == {12.0}
    monkeypatch.setattr(sys, "argv", ["replay", "--policy", "int4", "--n", "2", "--slots", "1", "--out", str(tmp_path / "x.jsonl")])
    with pytest.raises(SystemExit):
        replay.main()  # --offsets is required


def test_offsets_per_device(tmp_path):
    store = make_store(tmp_path)
    rows = [dict(real=True, n=1, dropped=False, scored=True, image=i, policy="int4", kind_sent="int4", device=d,
                 t_compute_ms=5.0 + gap) for i in range(3) for d, gap in (("pi-a", 2.0), ("pi-b", 4.0))]
    rows += [dict(real=True, n=1, dropped=False, scored=True, image=0, policy="adaptive", kind_sent="int2-mse", device="pi-a",
                  t_compute_ms=6.0)]
    log = tmp_path / "fifo__n01__int4__r0__c0.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert record.offsets(store, [log], "pi-a") == {"int2-mse": 1.0, "int4": 2.0}
    assert record.offsets(store, [log], "pi-b") == {"int4": 4.0}
    rep = record.calibrate(store, [log])
    assert rep["mean"] == {"int2-mse": 1.0, "int4": 3.0} and set(rep["devices"]) == {"pi-a", "pi-b"}


def test_the_replay_log_is_flushed_after_every_row(tmp_path, serve):
    _, port = serve(conf=0.9)
    make_store(tmp_path)
    out = tmp_path / "replay.jsonl"
    cmd = [sys.executable, "-m", "fjord.replay", "--policy", "int4", "--n", "3", "--slots", "1,2", "--host", "127.0.0.1",
           "--port", str(port), "--store", str(tmp_path / "store"), "--offsets", "{}", "--out", str(out), "--blocks", "50",
           "--block-s", "0.3", "--gap-s", "0.05", "--ticks", "2", "--period-s", "0.1", "--t0-wall", repr(time.time() + 0.5)]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and (not out.exists() or len(out.read_text().splitlines()) < 6):
            time.sleep(0.05)
    finally:
        proc.send_signal(signal.SIGKILL)
        proc.wait()
    lines = out.read_text().splitlines()
    assert len(lines) >= 6, proc.stderr.read().decode()
    rows = [json.loads(x) for x in lines]  # every line written so far is whole
    assert {r["sensor"] for r in rows} == {1, 2} and len(rows) < 2 * 51 * 2
