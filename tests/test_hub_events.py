"""The shared hub's log: start, open, close (with who closed it) and decline events, as the golden hub log."""
import json
import os
import socket
import time
from pathlib import Path

from fjord import uplink, wire
from test_uplink import IDS, Node, activation, options, serve, stub_images  # noqa: F401

GOLDEN = {e["event"]: e for e in map(json.loads, (Path(__file__).parent / "fixtures" / "shared3" / "hub.jsonl").read_text().splitlines())}


def events(path: Path) -> list[dict]:
    time.sleep(0.15)
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_the_hub_logs_start_open_close_and_decline_like_the_golden_log(tmp_path, serve, stub_images):
    log = (tmp_path / "hub.jsonl").open("w")
    _, port = serve(conf=0.3, log=log)
    uplink.run_sensor(options(tmp_path, "pull-load", port, veto_ms=-1.0, run_id="r"), node=Node(), items=stub_images)
    got = events(tmp_path / "hub.jsonl")
    kinds = [e["event"] for e in got]
    assert kinds[0] == "start" and got[0]["pid"] == os.getpid()
    assert kinds.count("open") == 1 and kinds.count("close") == 1 and kinds.count("decline") == 6
    for e in got:
        assert set(e) == set(GOLDEN[e["event"]]), e["event"]
    opened, closed = next(e for e in got if e["event"] == "open"), next(e for e in got if e["event"] == "close")
    assert opened["label"] == closed["label"] == "r/s0/real" and opened["peer"] == closed["peer"]
    assert closed["by_hub"] is False and closed["served"] == 6 and closed["t_ns"] > opened["t_ns"] and closed["wall"] >= opened["wall"]


def test_a_connection_the_hub_drops_is_closed_by_hub(tmp_path, serve):
    log = (tmp_path / "hub.jsonl").open("w")
    h, port = serve(conf=0.9, log=log)
    bad = socket.create_connection(("127.0.0.1", port))
    bad.sendall(wire.hello_bytes("bad"))
    a = activation().numpy()
    bits = uplink.encode_refinement(a, 0.7)
    wire.send_frame(bad, uplink.activation_header("refine", a.shape, 0.7, a.size, len(bits), IDS, 1), bits)  # no first stage
    bad.settimeout(5)
    assert bad.recv(1) == b""
    bad.close()
    garbage = socket.create_connection(("127.0.0.1", port))
    garbage.sendall(wire.hello_bytes("garbage") + b"X" * 64)  # bad magic: dropped on the reading thread
    garbage.settimeout(5)
    assert garbage.recv(1) == b""
    garbage.close()
    closes = {e["label"]: e for e in events(tmp_path / "hub.jsonl") if e["event"] == "close"}
    assert closes["bad"]["by_hub"] is True and closes["garbage"]["by_hub"] is True


def test_open_connections_are_closed_by_hub_when_it_stops(tmp_path, serve):
    log = (tmp_path / "hub.jsonl").open("w")
    h, port = serve(conf=0.9, log=log)
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(wire.hello_bytes("idle"))
    time.sleep(0.1)
    h.stop.set()
    s.settimeout(5)
    assert s.recv(1) == b""
    s.close()
    closes = [e for e in events(tmp_path / "hub.jsonl") if e["event"] == "close"]
    assert [(e["label"], e["by_hub"]) for e in closes] == [("idle", True)]
