import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from fjord import layout, netsetup, uplink_check, uplink_criteria

FIXTURES = Path(__file__).parent / "fixtures" / "shared3"
GOLDEN_META = json.loads((FIXTURES / "meta.json").read_text())
LEAVES = [dict(name="fjord2", addr="192.168.2.3"), dict(name="fjord3", addr="192.168.2.4")]
CFG = dict(seed=1, blocks=1, ticks=2, rate_mbit=5, delay_ms=10, buffer_pkts=170, hub_ports=[5555, 5557],
           router=dict(name="fjord", addr="192.168.2.2", replay_ns="replay", replay_addr="192.168.2.12"), leaves=LEAVES,
           n1_device={"0": "fjord2", "1": "fjord3"}, dynamics=dict(steps=[[20, 4], [20, 2]], block_s=10, gap_s=0, ticks=2),
           groups=[dict(disciplines=["fifo"], policies=["int4"], ns=[4])])
TABLES = dict(int4=np.array([True, True, False]), int2_mse=np.array([True, False, False]), first=np.array([True, True, True]),
              refined=np.array([False, True, True]), confidence=np.array([0.2, 0.9, 0.5], np.float32),
              jpeg90=np.array([True, True, True]), jpeg75=np.array([True, True, True]))
RID = "fifo__n04__int4__r0__c0__k3"
ADDR = {"fjord2": "192.168.2.3", "fjord3": "192.168.2.4", "fjord": "192.168.2.12"}


@pytest.fixture(autouse=True)
def network_checks(monkeypatch):
    """The parsers belong to the network module; here a tree is good unless marked bad, a route is good when it goes
    via the router, and a clock is good when its tracking line names the router."""
    monkeypatch.setattr(netsetup, "tree_ok", lambda state, *a, **k: (not state.get("bad"), "tree differs"))
    monkeypatch.setattr(netsetup, "route_ok", lambda text, via: f" via {via} " in text)
    monkeypatch.setattr(netsetup, "chrony_ok", lambda tracking, sources, server, *a, **k: (server in tracking, "not synced"))


def rows(n=4, rep=0, policy="int4", rid=RID, blocks=1, ticks=2, dynamics=False, **over):
    slots = layout.real_slots(n, rep, ["fjord2", "fjord3"], CFG["n1_device"], dynamics)
    by_slot = {s: d for d, s in slots.items()}
    out = []
    for s in range(n):
        for b in range(blocks + 1):
            for k in range(ticks):
                dev = by_slot.get(s, "fjord")
                r = dict(run_id=rid, policy=policy, sensor=s, block=b, tick=k, scored=b > 0 and k > 0, active=True, real=s in by_slot,
                         device=dev, dropped=False, missed=False, error=None, t_first_ms=350.0, t_refined_ms=None, tick_late_ms=0.1,
                         image=0, label=7, pred_first=7, pred_final=7, confidence_first=0.2, kind_sent=uplink_check.POLICY_KIND[policy]
                         if policy in uplink_check.POLICY_KIND else "int4", pi_clock_hz=1.2e9, throttled_flags="0x0")
                out.append(dict(r, **over))
    return out


def meta(n=4, rep=0, policy="int4", **over):
    m = copy.deepcopy(GOLDEN_META)
    m.update(stem=layout.parse_run_id(RID)[0], run_id=RID, n=n, rep=rep, policy=policy, discipline="fifo",
             real_slots=layout.real_slots(n, rep, ["fjord2", "fjord3"], CFG["n1_device"]))
    return {**m, **over}


def hub(rid=RID, **close_over):
    ev = [dict(event="start", pid=1, wall=GOLDEN_META["wall_start"] - 3600)]
    for dev, b in (("fjord2", 400000), ("fjord3", 400000), ("fjord", 1200000), ("fjord", 1100000)):
        lab = f"{rid}/s0/{'replay' if dev == 'fjord' else 'real'}"
        ev.append(dict(event="open", label=lab, peer=f"{ADDR[dev]}:54272", t_ns=1, wall=GOLDEN_META["wall_start"] + 1))
        ev.append(dict(dict(event="close", label=lab, peer=f"{ADDR[dev]}:54272", served=10, bytes_in=b, by_hub=False, t_ns=2,
                            wall=GOLDEN_META["wall_end"] + 1), **close_over))
    return ev


def failed(result):
    return [what for level, what, _ in result if level == "FAIL"]


def run(r=None, m=None, h="default", tables=TABLES, cfg=CFG):
    return failed(uplink_check.check_run(rows() if r is None else r, meta() if m is None else m, cfg, tables, hub() if h == "default" else h))


def test_a_clean_run_passes_every_check():
    got = uplink_check.check_run(rows(), meta(), CFG, TABLES, hub())
    assert failed(got) == []
    assert len(got) == 15
    ratio = next(d for _, w, d in got if w == "router counted every source's bytes")
    assert "192.168.2.3 1.025" in ratio and "192.168.2.12 1.043" in ratio  # the ratio is logged


def test_process_tree_route_and_clock_faults():
    assert run(m=meta(exit_codes={"fjord2": 0, "fjord3": -9, "fjord": 0})) == ["sensors exited cleanly"]
    assert run(m=meta(exit_codes={})) == ["sensors exited cleanly"]
    assert run(m=meta(tree_after=dict(GOLDEN_META["tree_after"], bad=True))) == ["shaping tree in place before and after"]
    assert run(m=meta(tree_before=None)) == ["shaping tree in place before and after"]
    routes = dict(GOLDEN_META["routes_after"], fjord3="192.168.2.1 dev eth0 src 192.168.2.4 uid 1000")  # rebooted: no /32 route
    assert run(m=meta(routes_after=routes)) == ["leaf routes go via the router"]
    chrony = dict(GOLDEN_META["chrony_before"], fjord2=dict(tracking_csv="", sources_csv=""))  # chrony stopped
    assert run(m=meta(chrony_before=chrony)) == ["leaf clocks in sync with the router"]


def test_throttling_on_any_row_or_in_node_state():
    r = rows()
    r[3]["throttled_flags"] = "0x50005"
    assert run(r=r) == ["no throttling"]
    assert run(r=rows(throttled_flags="0x50000")) == []  # only past events: the low bits are clear
    node = copy.deepcopy(GOLDEN_META["node_after"])
    node["fjord3"]["throttled_flags"] = "0x4"
    assert run(m=meta(node_after=node)) == ["no throttling"]
    blind = rows(throttled_flags=None)
    m = meta(node_before={}, node_after={})
    assert run(r=blind, m=m) == ["no throttling"]  # no reading at all from a device is not a pass


def test_tick_lateness_per_device():
    r = rows()
    for x in r:
        if x["device"] == "fjord2" and x["scored"]:
            x["tick_late_ms"] = 9.0
    got = uplink_check.check_run(r, meta(), CFG, TABLES, hub())
    assert failed(got) == ["ticks fired on time"]
    assert "fjord2 100.0% late" in next(d for _, w, d in got if w == "ticks fired on time")
    r = rows()  # one isolated stall on a device is measured noise, not a scheduling failure
    first = next(x for x in r if x["device"] == "fjord2" and x["scored"] and not x["dropped"])
    first["tick_late_ms"] = 300.0
    n_dev = sum(1 for x in r if x["device"] == "fjord2" and x["scored"] and not x["dropped"])
    if 1 / n_dev <= uplink_check.LATE_SHARE:
        assert run(r=r) == []
    r = rows()
    r[0].update(tick_late_ms=50.0, dropped=True)  # dropped rows are not judged
    r[1].update(tick_late_ms=50.0, scored=False)
    assert run(r=r) == []


def test_answers_are_checked_by_the_format_sent():
    assert run(r=rows(pred_first=3)) == ["answers match the offline tables"]
    adaptive = rows(policy="adaptive", image=1, kind_sent="int2-mse")  # int2-mse table says image 1 is wrong
    assert run(r=adaptive, m=meta(policy="adaptive")) == ["answers match the offline tables"]
    assert run(r=rows(policy="adaptive", image=1, kind_sent="int4"), m=meta(policy="adaptive")) == []
    pull = rows(policy="pull-load", t_refined_ms=420.0, pred_final=7)  # image 0: refined wrong in the table
    assert run(r=pull, m=meta(policy="pull-load")) == ["answers match the offline tables"]
    assert run(r=rows(policy="pull-load", t_refined_ms=420.0, pred_final=1), m=meta(policy="pull-load")) == []
    assert run(r=rows(policy="pull", confidence_first=0.25), m=meta(policy="pull")) == ["confidence matches the offline table"]
    r = rows()
    r[2].update(missed=True, error="timeout", pred_first=None, t_first_ms=None)
    r[3].update(dropped=True, pred_first=3)  # a dropped frame has no answer to check
    assert run(r=r) == []
    assert run(r=rows(pred_first=3), tables=None) == []  # without tables the comparison is skipped


def test_row_count_counts_every_tick_and_rejects_strays():
    assert run(r=rows()[:-1]) == ["every scheduled frame is logged once"]
    assert run(r=rows() + [rows()[-1]]) == ["every scheduled frame is logged once"]
    r = rows()
    r[5]["run_id"] = "fifo__n04__int4__r0__c0__k2"  # a row of an earlier attempt
    assert run(r=r) == ["every scheduled frame is logged once"]
    r = rows()
    r[6].update(missed=True, error="gave_up", t_first_ms=None, pred_first=None)
    r[7].update(dropped=True, t_first_ms=None)
    assert run(r=r) == []  # missed and dropped rows are rows


def test_real_sensors_must_sit_in_their_slots():
    swapped = [dict(x, device={"fjord2": "fjord3", "fjord3": "fjord2"}.get(x["device"], x["device"])) for x in rows()]
    assert run(r=swapped) == ["real sensors in their slots"]
    assert run(m=meta(real_slots={"fjord2": 1, "fjord3": 0})) == ["real sensors in their slots"]
    r = rows()
    r[0]["real"] = False
    assert run(r=r) == ["real sensors in their slots"]
    one = [x for x in rows(n=1, rep=1)]
    assert {x["device"] for x in one} == {"fjord3"}  # N = 1 runs the night's device
    m = meta(n=1, rep=1, real_slots={"fjord3": 0})
    assert run(r=one, m=m) == []


def test_hub_restart_and_early_close_and_missing_log():
    h = hub() + [dict(event="start", pid=2, wall=GOLDEN_META["wall_start"] + 50)]
    assert run(h=h) == ["hub did not restart during the run"]
    assert run(m=meta(hub_starts_seen=[GOLDEN_META["wall_start"] + 10])) == ["hub did not restart during the run"]
    early = hub()
    early[2] = dict(early[2], by_hub=True, wall=GOLDEN_META["wall_end"] - 20)
    assert run(h=early) == ["hub closed no connection of the run early"]
    late = hub(by_hub=True)  # closed by the hub at the stop, after the run ended
    assert run(h=late) == []
    other = hub() + [dict(event="close", label="fifo__n04__int4__r0__c0__k2/s0/real", peer="192.168.2.3:1", bytes_in=5, by_hub=True,
                          wall=GOLDEN_META["wall_start"] + 5)]
    assert run(h=other) == []  # another attempt's connection is not this run's
    assert set(run(h=None)) == {"hub log covers the run"}


def test_router_bytes_against_the_hub():
    after = copy.deepcopy(GOLDEN_META["router_counters_after"])
    after["192.168.2.4"]["bytes"] = 300000  # the leaf bypassed the shaper for part of the run
    got = uplink_check.check_run(rows(), meta(router_counters_after=after), CFG, TABLES, hub())
    assert failed(got) == ["router counted every source's bytes"]
    assert "192.168.2.4 router 300000 of hub 400000" in next(d for _, w, d in got if w == "router counted every source's bytes")
    no_leaf = [e for e in hub() if not str(e.get("peer", "")).startswith("192.168.2.4")]
    assert run(h=no_leaf) == ["router counted every source's bytes"]


def test_sysctls_offloads_and_redirects():
    s = copy.deepcopy(GOLDEN_META["sysctls"])
    s["fjord3"]["net.ipv4.tcp_early_retrans"] = "1"
    assert run(m=meta(sysctls=s)) == ["TCP settings equal on every host"]
    s = copy.deepcopy(GOLDEN_META["sysctls"])
    s["fjord/replay"]["net.ipv4.ip_local_reserved_ports"] = "51200-65535\n"
    s["fjord2"]["net.ipv4.tcp_wmem"] = "4096\t16384\t4194304"
    assert run(m=meta(sysctls=s)) == []  # formatting is not a difference
    off = copy.deepcopy(GOLDEN_META["offloads"])
    off["fjord:ve-replay"]["gro"] = True
    assert run(m=meta(offloads=off)) == ["offloads off"]
    assert run(m=meta(icmp_out_redirects=2)) == ["router sent no ICMP redirects"]
    m = meta(icmp_out_redirects_before=10, icmp_out_redirects_after=10)
    del m["icmp_out_redirects"]
    assert run(m=m) == []


def test_dynamics_runs_use_their_own_schedule_and_count_inactive_rows():
    rid = "fair__dyn__pull-load__r0__k5"
    r = rows(n=4, policy="pull-load", rid=rid, blocks=4, ticks=2, dynamics=True)
    for x in r:
        if x["sensor"] >= 2 and x["block"] >= 2:
            x.update(active=False, t_first_ms=None, pred_first=None)
    m = meta(run_id=rid, stem="fair__dyn__pull-load__r0", dynamics=True, discipline="fair", policy="pull-load",
             real_slots=layout.real_slots(4, 0, ["fjord2", "fjord3"], dynamics=True))
    assert len(r) == 4 * 5 * 2
    assert run(r=r, m=m, h=hub(rid)) == []
    assert run(r=[x for x in r if x["active"]], m=m, h=hub(rid)) == ["every scheduled frame is logged once"]
    assert run(r=r, m={k: v for k, v in m.items() if k != "dynamics"}, h=hub(rid)) == []  # known from the stem alone


def test_golden_frames_parse():
    golden = [json.loads(x) for x in (FIXTURES / "frames.jsonl").read_text().splitlines()]
    tables = {k: np.zeros(100, bool) for k in TABLES} | dict(confidence=np.zeros(100))
    tables["first"][40] = True  # sensor 2's answer is right
    got = uplink_check.check_run([g for g in golden if g["run_id"] == GOLDEN_META["run_id"]], GOLDEN_META, CFG, tables,
                                 uplink_check.read_jsonl(FIXTURES / "hub.jsonl"))
    level = {w: lv for lv, w, _ in got}
    assert level["answers match the offline tables"] == "PASS"
    assert level["every scheduled frame is logged once"] == "FAIL"  # only a handful of rows in the fixture


def write_run(d, stem, r, m):
    (d / f"{stem}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in r))
    (d / f"{stem}.meta.json").write_text(json.dumps(m))


def test_check_scopes_to_the_night_and_writes_the_verdict(tmp_path, monkeypatch):
    cfg = dict(CFG, groups=[dict(disciplines=["fifo"], policies=["int4"], ns=[4]), dict(disciplines=["fair"], policies=["int4"], ns=[4])])
    d = tmp_path / "runs" / "x"
    d.mkdir(parents=True)
    stem = "fifo__n04__int4__r0__c0"
    write_run(d, stem, rows(), meta())
    write_run(d, "fifo__n04__int4__r1__c0", rows()[:3], meta(rep=1))  # another night: not looked at
    (tmp_path / "hub-x.jsonl").write_text("".join(json.dumps(e) + "\n" for e in hub()) + "{torn line\n")
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    lines, bad = uplink_check.check("x", tmp_path, tmp_path / "cfg.json", TABLES, rep=0)
    assert bad == ["fair__n04__int4__r0__c0"] and "FAIL  fair__n04__int4__r0__c0: run is missing" in lines
    assert f"PASS  {stem}: 15 checks pass" in lines and sum(x.startswith("  PASS") for x in lines) == 15
    other = tmp_path / "elsewhere.jsonl"
    other.write_text("")
    lines, bad = uplink_check.check("x", tmp_path, cfg, TABLES, rep=0, hub_log=other)
    assert stem in bad  # an empty hub log cannot show the router's bytes were the hub's

    monkeypatch.setattr(uplink_check, "RESULTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["uplink_check", "x", "--rep", "0", "--config", str(tmp_path / "cfg.json"), "--no-tables"])
    assert uplink_check.main() == 1
    verdict, digest = uplink_criteria.read_verdict(d / "validity-r0.json")
    assert verdict == dict(valid=True, invalid_runs=["fair__n04__int4__r0__c0"], rep=0)
    assert uplink_check.reps_present(d) == [0, 1]


def test_fidelity_reports_the_pooled_real_against_replay_difference(tmp_path):
    d = tmp_path / "runs" / "x"
    d.mkdir(parents=True)

    r = rows(n=4, blocks=2, ticks=3)
    for x in r:
        x["t_first_ms"] = 600.0 if not x["real"] and x["tick"] == 2 and x["sensor"] == 3 else 350.0
    (d / "fifo__n04__int4__r0__c0.jsonl").write_text("".join(json.dumps(x) + "\n" for x in r))
    lines, ok = uplink_check.fidelity("x", tmp_path, n_boot=200)
    assert not ok and lines[-1] == "replay fidelity not demonstrated"  # replay is late on a quarter of its scored frames
    for p in d.glob("*.jsonl"):
        p.unlink()
    r = rows(n=4, blocks=2, ticks=3)
    (d / "fifo__n04__int4__r0__c0.jsonl").write_text("".join(json.dumps(x) + "\n" for x in r))
    lines, ok = uplink_check.fidelity("x", tmp_path, n_boot=200)
    assert ok and lines[0].startswith("PASS") and lines[-1] == "replay fidelity demonstrated"
