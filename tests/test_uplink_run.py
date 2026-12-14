import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from fjord import experiment, layout, remote, uplink_run

EXP = Path(__file__).resolve().parent.parent / "experiments"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "shared3" / "meta.json"


def config(name: str = "shared3_smoke", **kw) -> dict:
    return dict(json.loads((EXP / f"{name}.json").read_text()), **kw)


def run_of(cfg: dict, stem: str, rep: int = 0) -> dict:
    return next(r for r in layout.matrix(cfg, rep) if r["stem"] == stem)


def flag(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


# --- configs ----------------------------------------------------------------------------------------------------

def test_shared3_is_184_runs_every_night():
    cfg = config("shared3")
    for rep in range(3):
        runs = layout.matrix(cfg, rep)
        assert len(runs) == 184 and len({r["stem"] for r in runs}) == 184
        assert {r["disc"] for r in runs} == {"fifo", "fair"}
        assert sum(r["copy"] == 1 for r in runs) == 12 and not any(r["policy"] == "jpeg75" for r in runs)
        assert sum(r["n"] == 1 for r in runs) == 14 and sum(r["n"] in (5, 7) for r in runs) == 4
    assert cfg["adaptive_theta_ms"] > 0 and isinstance(cfg["replay_offsets"], dict) and cfg["blocks"] == 16


@pytest.mark.parametrize("name, runs", [("shared3_rehearsal", 38), ("shared3_gate", 12), ("shared3_smoke", 12),
                                        ("shared3_dynamics", 52), ("shared3", 184)])
def test_configs_are_complete(name, runs):
    cfg = config(name)
    uplink_run.check_config(cfg)
    assert len(layout.matrix(cfg, 0)) == runs
    assert cfg["router"]["replay_ns"] == "replay" and [x["name"] for x in cfg["leaves"]] == ["fjord2", "fjord3"]
    assert cfg["hub_ports"] == [5555, 5557] and cfg["buffer_pkts"] == 170 and cfg["lead_s"] == 25


def test_small_configs():
    assert config("shared3_gate")["blocks"] == 4 and config("shared3_smoke")["blocks"] == 2
    assert {r["policy"] for r in layout.matrix(config("shared3_smoke"), 0)} == {"int4", "pull-load", "adaptive"}
    dyn = config("shared3_dynamics")
    runs = layout.matrix(dyn, 0)
    assert sum(r["dynamics"] for r in runs) == 10 and sum(r["buffer"] == 300 for r in runs) == 18
    assert sum(r["policy"] == "jpeg75" for r in runs) == 24


def test_rehearsal_keeps_each_board_at_n1():
    cfg = config("shared3_rehearsal")
    n1 = [r for r in layout.matrix(cfg, 0) if r["n"] == 1]
    assert len(n1) == 16
    for r in n1:
        real, replay = uplink_run.run_slots(cfg, r, 0)
        assert real == {r["devices"][0]: 0} and replay == []
    assert {list(uplink_run.run_slots(cfg, r, 0)[0])[0] for r in n1} == {"fjord2", "fjord3"}
    shared = config("shared3")  # on the default leaves the night's rotation applies
    r = run_of(shared, "fifo__n01__int4__r1__c0", 1)
    assert uplink_run.run_slots(shared, r, 1)[0] == {"fjord3": 0}


def test_offsets_are_required():
    cfg = config()
    del cfg["replay_offsets"]
    with pytest.raises(SystemExit):
        uplink_run.check_config(cfg)


# --- identity, commands, timing ---------------------------------------------------------------------------------

def test_attempt_counter_persists_and_increments(tmp_path):
    assert [uplink_run.next_k(tmp_path) for _ in range(3)] == [1, 2, 3]
    assert json.loads((tmp_path / "state.json").read_text()) == {"k": 3}


def test_leaf_command_flags_ports_and_output():
    cfg = config(replay_offsets={"first": 3.6})
    run = run_of(cfg, "fifo__n08__pull-load__r0__c0")
    cmd = uplink_run.leaf_command(cfg, run, 0, 3, 1796500000.0, "fjord2", 0)
    assert cmd[:6] == ["env", "-C", "fjord", ".venv/bin/python", "-m", "fjord.uplink"]
    assert flag(cmd, "--sport") == "54272" and flag(cmd, "--sport-alt") == "61440"
    assert flag(cmd, "--t0-wall") == "1796500000.0" and flag(cmd, "--run-id") == "fifo__n08__pull-load__r0__c0__k3"
    assert flag(cmd, "--device") == "fjord2" and flag(cmd, "--discipline") == "fifo" and flag(cmd, "--copy") == "0"
    assert flag(cmd, "--slot") == "0" and flag(cmd, "--host") == "192.168.2.1" and flag(cmd, "--timeout-s") == "10"
    assert flag(cmd, "--out") == "/dev/shm/fifo__n08__pull-load__r0__c0__k3.jsonl"
    assert "--theta-ms" not in cmd and "--offsets" not in cmd and "--t0" not in cmd
    ad = uplink_run.leaf_command(cfg, run_of(cfg, "fair__n04__adaptive__r0__c0"), 0, 1, 1.0, "fjord3", 1)
    assert flag(ad, "--theta-ms") == "420"


def test_replay_command_plays_every_other_slot_with_config_offsets():
    cfg = config(replay_offsets={"first": 3.6, "int4": 4.1})
    run = run_of(cfg, "fair__n08__int4__r1__c0", 1)
    real, slots = uplink_run.run_slots(cfg, run, 1)
    assert real == {"fjord2": 3, "fjord3": 2} and slots == [0, 1, 4, 5, 6, 7]
    cmd = uplink_run.replay_command(cfg, run, 1, 5, 2.0, slots, Path("/x/replay.jsonl"), "fjord")
    assert cmd[:9] == ["sudo", "-n", "ip", "netns", "exec", "replay", "chrt", "-f", "1"]
    assert cmd[cmd.index("-m") + 1] == "fjord.replay" and flag(cmd, "--slots") == "0,1,4,5,6,7"
    assert json.loads(flag(cmd, "--offsets")) == {"first": 3.6, "int4": 4.1} and "--active" not in cmd
    assert flag(cmd, "--device") == "fjord" and flag(cmd, "--sport") == str(layout.sport_base(5))
    assert flag(cmd, "--sport-alt") == str(layout.sport_base(5, alt=True)) and flag(cmd, "--out") == "/x/replay.jsonl"


def test_dynamics_runs_one_schedule_with_active_steps():
    cfg = config("shared3_dynamics")
    run = run_of(cfg, "fifo__dyn__pull-load__r2", 2)
    t = uplink_run.timing(cfg, run)
    assert (t["blocks"], t["block_s"], t["gap_s"], t["ticks"]) == (50, 10.0, 0.0, 10) and t["run_s"] == 510
    real, slots = uplink_run.run_slots(cfg, run, 2)
    assert set(real.values()) == {4, 5} and len(slots) == 30 and max(slots) == 31
    cmd = uplink_run.replay_command(cfg, run, 2, 1, 1.0, slots, Path("r.jsonl"), "u")
    assert json.loads(flag(cmd, "--active")) == cfg["dynamics"]["steps"]
    assert flag(cmd, "--blocks") == "50" and flag(cmd, "--gap-s") == "0.0" and flag(cmd, "--ticks") == "10"


def test_limit_counts_the_lead_once():
    cfg = config()
    t = uplink_run.timing(cfg, run_of(cfg, "fifo__n04__int4__r0__c0"))
    assert t["run_s"] == 3 * 7.0
    limit, deadline = uplink_run.limits(cfg, t["run_s"], 1000.0)
    assert limit == 25 + 21 + 60 and deadline == 1000.0 + 21 + 60


def test_parse_node():
    assert uplink_run.parse_node("58500\n1200000\n50005\n") == dict(pi_temp_c=58.5, pi_clock_hz=1200000000, throttled_flags="0x50005")
    assert uplink_run.parse_node("") == dict(pi_temp_c=None, pi_clock_hz=None, throttled_flags="unknown")


# --- whole attempts with fake Pis -------------------------------------------------------------------------------

class Proc:
    def __init__(self, code=0, hang=False):
        self.code, self.hang, self.killed = code, hang, False

    def wait(self, timeout=None):
        if self.hang and not self.killed:
            raise subprocess.TimeoutExpired("x", timeout)
        return self.code

    def kill(self):
        self.killed = True


def rows(slot: int, blocks: int = 1, ticks: int = 2) -> str:
    return "".join(json.dumps(dict(block=b, tick=t, sensor=slot)) + "\n" for b in range(blocks + 1) for t in range(ticks))


class Pis:
    """Fake leaves, router network state and local commands; records every external effect in order."""

    def __init__(self, monkeypatch, leaf_codes=None, pkill_ok=True, hang=False):
        self.events, self.leaf_codes, self.pkill_ok, self.hang = [], leaf_codes or {}, pkill_ok, hang
        self.slots, self.lost = {}, set()
        monkeypatch.setattr(uplink_run, "remote", SimpleNamespace(run=self.run, popen=self.popen, pkill=self.pkill,
                                                                   fetch=self.fetch, quote=remote.quote,
                                                                   open_master=lambda h: True))
        monkeypatch.setattr(uplink_run, "netsetup", SimpleNamespace(
            apply_tree=lambda cfg, d, b: self.events.append(("tree", d, b)),
            tree_state=lambda iface: dict(qdiscs=[], iface=iface), router_counters=lambda: {"192.168.2.3": dict(bytes=1, packets=1)},
            icmp_out_redirects=lambda: 7, sysctl_command=lambda: "SYSCTL", parse_sysctls=lambda t: {"k": t.strip()},
            route_ok=lambda text, via: f"via {via} " in text, offloads_command=lambda dev: f"ETHTOOL {dev}", parse_offloads=lambda t: dict(gro=False, gso=False, tso=False)))
        monkeypatch.setattr(uplink_run, "sh", self.sh)
        monkeypatch.setattr(uplink_run, "start_local", self.start_local)
        real_phase = uplink_run.write_phase
        monkeypatch.setattr(uplink_run, "write_phase", lambda d, p, s=None: (self.events.append(("phase", p)), real_phase(d, p, s)))

    def sh(self, cmd, timeout_s=30.0):
        if cmd == uplink_run.NODE_CMD:
            return "58500\n1200000\n0\n"
        return "SYSCTL-local" if "SYSCTL" in cmd else ""

    def run(self, host, cmd, timeout_s=30.0):
        self.events.append(("run", host, cmd))
        if "pi_uplink.sh leaf" in cmd:
            self.lost.discard(host)
        route = "192.168.2.1 dev eth0" if host in self.lost else f"192.168.2.1 via 192.168.2.2 dev eth0 src {host}"
        out = {"ip route get 192.168.2.1": route,
               "chronyc -n -c tracking": "C0A80202,192.168.2.2,Normal", "chronyc -n -c sources": "^,*,192.168.2.2",
               uplink_run.NODE_CMD: "60000\n1200000\n0", "SYSCTL": "SYSCTL-leaf"}.get(cmd, "")
        return subprocess.CompletedProcess(cmd, 0, out, "")

    def popen(self, host, cmd, limit_s, stdout):
        self.events.append(("popen", host, limit_s))
        self.slots[cmd[cmd.index("--out") + 1]] = int(cmd[cmd.index("--slot") + 1])
        return Proc(self.leaf_codes.get(host, 0), self.hang)

    def start_local(self, cmd, stdout):
        self.events.append(("replay", cmd))
        slots = [int(s) for s in cmd[cmd.index("--slots") + 1].split(",")]
        Path(cmd[cmd.index("--out") + 1]).write_text("".join(rows(s) for s in slots))
        return Proc(0, self.hang)

    def pkill(self, host, pattern):
        self.events.append(("pkill", host, pattern))
        return self.pkill_ok

    def fetch(self, host, remote_path, local_path):
        self.events.append(("fetch", host))
        Path(local_path).write_text(rows(self.slots[remote_path]))
        return True


def small(cfg_name="shared3_smoke", **kw) -> dict:
    return config(cfg_name, lead_s=0, blocks=1, block_s=0.01, **kw)


def test_attempt_writes_merged_log_and_full_meta(tmp_path, monkeypatch):
    pis = Pis(monkeypatch)
    cfg = small(replay_offsets={"first": 3.6})
    run = run_of(cfg, "fifo__n08__pull-load__r0__c0")
    (tmp_path / f"{run['stem']}.k1.meta.failed.json").write_text("{}")
    (tmp_path / f"{run['stem']}.k1.failed").mkdir()
    assert uplink_run.run_attempt(cfg, run, 0, 3, tmp_path, "fjord")
    meta = json.loads((tmp_path / f"{run['stem']}.meta.json").read_text())
    missing = set(json.loads(FIXTURE.read_text())) - set(meta)
    assert not missing, missing
    assert meta["run_id"] == f"{run['stem']}__k3" and meta["sport_base"] == 54272 and meta["sport_alt_base"] == 61440
    assert meta["devices"] == ["fjord2", "fjord3", "fjord"] and meta["real_slots"] == {"fjord2": 0, "fjord3": 1}
    assert meta["exit_codes"] == {"fjord2": 0, "fjord3": 0, "fjord": 0} and meta["replay_offsets_applied"] == {"first": 3.6}
    assert meta["routes_before"]["fjord2"].startswith("192.168.2.1 via 192.168.2.2") and "fjord3" in meta["routes_after"]
    assert meta["chrony_after"]["fjord3"] == dict(tracking_csv="C0A80202,192.168.2.2,Normal", sources_csv="^,*,192.168.2.2")
    assert set(meta["node_before"]) == {"fjord", "fjord2", "fjord3"} and meta["node_after"]["fjord2"]["pi_temp_c"] == 60.0
    assert set(meta["sysctls"]) == {"fjord", "fjord/replay", "fjord2", "fjord3"} and set(meta["sysctls_after"]) == set(meta["sysctls"])
    assert set(meta["offloads"]) == {"fjord:eth0", "fjord:ve-replay"} and meta["icmp_out_redirects"] == 0
    assert meta["tree_before"]["iface"] == "eth0" and meta["router_counters_after"] and meta["check_errors"] == []
    assert meta["sensors_cleared_before"] == {"fjord2": True, "fjord3": True} and meta["frames"] == 8 * 2 * 2
    out = [json.loads(x) for x in (tmp_path / f"{run['stem']}.jsonl").read_text().splitlines()]
    assert [(r["block"], r["tick"], r["sensor"]) for r in out] == sorted((r["block"], r["tick"], r["sensor"]) for r in out)
    assert not list(tmp_path.glob("*.k1.*")) and not (tmp_path / f"{run['stem']}.parts").exists()
    assert ("tree", "fifo", 170) in pis.events and json.loads((tmp_path / "phase.json").read_text())["phase"] == "between"


def test_phase_brackets_the_run_and_no_ssh_inside(tmp_path, monkeypatch):
    pis = Pis(monkeypatch)
    cfg = small()
    uplink_run.run_attempt(cfg, run_of(cfg, "fair__n04__int4__r0__c0"), 0, 1, tmp_path, "u")
    kinds = [e[0] for e in pis.events]
    running, between = kinds.index("phase"), len(kinds) - 1 - kinds[::-1].index("phase")
    assert pis.events[running] == ("phase", "running") and pis.events[between] == ("phase", "between")
    inside = kinds[running + 1:]
    first_check_after = inside.index("pkill")  # post-checks start with clearing the leaves
    assert set(inside[:first_check_after]) == {"popen", "replay"}
    assert kinds.index("tree") < kinds.index("pkill") < running  # tree, pre-checks, then running
    assert {e[1:] for e in pis.events if e[0] == "pkill"} == {("192.168.2.3", "[f]jord.uplink"), ("192.168.2.4", "[f]jord.uplink")}
    assert max(i for i, k in enumerate(kinds) if k in ("fetch", "run")) < between
    limits = {e[2] for e in pis.events if e[0] == "popen"}
    assert limits == {0 + (1 + 1) * 0.01 + 60}  # lead + run + margin, counted once


def test_leaf_failure_keeps_attempt_files_and_retries_with_new_k(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "cool_down", lambda *a, **k: None)
    monkeypatch.setattr(experiment, "wait_for_hub", lambda *a, **k: None)
    cfg = small(groups=[dict(disciplines=["fifo"], policies=["int4"], ns=[4])])
    Pis(monkeypatch, leaf_codes={"192.168.2.3": 1})
    assert uplink_run.run_night(cfg, "x", 0, "h", tmp_path, "u") == ["fifo__n04__int4__r0__c0"]
    stem = "fifo__n04__int4__r0__c0"
    assert sorted(p.name for p in tmp_path.glob("*.meta.failed.json")) == [f"{stem}.k{k}.meta.failed.json" for k in (1, 2, 3)]
    failed = json.loads((tmp_path / f"{stem}.k2.meta.failed.json").read_text())
    assert failed["exit_codes"]["fjord2"] == 1 and failed["attempt_k"] == 2 and "exit codes" in failed["failure"]
    assert (tmp_path / f"{stem}.k1.failed" / "replay.jsonl").exists() and not (tmp_path / f"{stem}.parts").exists()
    assert (tmp_path / f"{stem}.failed").exists() and not (tmp_path / f"{stem}.jsonl").exists()
    Pis(monkeypatch)  # the leaf works again: a restart runs it once more (k = 4) and clears the stale files
    assert uplink_run.run_night(cfg, "x", 0, "h", tmp_path, "u") == []
    assert json.loads((tmp_path / f"{stem}.meta.json").read_text())["attempt_k"] == 4
    assert not list(tmp_path.glob(f"{stem}.k*")) and not (tmp_path / f"{stem}.failed").exists()
    assert json.loads((tmp_path / "state.json").read_text()) == {"k": 4}


def test_surviving_sensor_aborts_before_the_run(tmp_path, monkeypatch):
    pis = Pis(monkeypatch, pkill_ok=False)
    cfg = small()
    assert not uplink_run.run_attempt(cfg, run_of(cfg, "fifo__n04__int4__r0__c0"), 0, 1, tmp_path, "u")
    assert not any(e[0] in ("popen", "replay") for e in pis.events) and ("phase", "running") not in pis.events
    assert "survived" in json.loads((tmp_path / "fifo__n04__int4__r0__c0.k1.meta.failed.json").read_text())["failure"]


def test_overrun_is_killed_at_the_deadline(tmp_path, monkeypatch):
    Pis(monkeypatch, hang=True)
    monkeypatch.setattr(uplink_run, "MARGIN_S", 0.0)
    cfg = small()
    assert not uplink_run.run_attempt(cfg, run_of(cfg, "fifo__n04__int4__r0__c0"), 0, 1, tmp_path, "u")
    failed = json.loads((tmp_path / "fifo__n04__int4__r0__c0.k1.meta.failed.json").read_text())
    assert failed["exit_codes"] == {"fjord2": -9, "fjord3": -9, "fjord": -9}


def test_lost_leaf_route_is_set_up_again_before_the_run(tmp_path, monkeypatch):
    pis = Pis(monkeypatch)
    pis.lost.add("192.168.2.4")
    cfg = small()
    run = run_of(cfg, "fifo__n04__int4__r0__c0")
    assert uplink_run.run_attempt(cfg, run, 0, 1, tmp_path, "u")
    meta = json.loads((tmp_path / f"{run['stem']}.meta.json").read_text())
    assert meta["leaves_set_up_again"] == ["fjord3"] and "via 192.168.2.2" in meta["routes_before"]["fjord3"]
    assert ("run", "192.168.2.4", "cd fjord && sudo -n scripts/pi_uplink.sh leaf") in pis.events


def test_n1_runs_only_the_leaf(tmp_path, monkeypatch):
    pis = Pis(monkeypatch)
    cfg = small()
    cfg["groups"] = [dict(disciplines=["fair"], policies=["int4"], ns=[1])]
    run = run_of(cfg, "fair__n01__int4__r0__c0")
    assert uplink_run.run_attempt(cfg, run, 0, 1, tmp_path, "u")
    meta = json.loads((tmp_path / f"{run['stem']}.meta.json").read_text())
    assert meta["devices"] == ["fjord2"] and meta["exit_codes"] == {"fjord2": 0} and meta["replay_offsets_applied"] == {}
    assert not any(e[0] == "replay" for e in pis.events) and meta["frames"] == 2 * 2


def test_merge_orders_frames_and_counts_them(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(json.dumps(dict(block=1, tick=0, sensor=1)) + "\n" + json.dumps(dict(block=0, tick=1, sensor=1)) + "\n")
    b.write_text(json.dumps(dict(block=0, tick=1, sensor=0)) + "\n")
    assert uplink_run.merge([a, b, tmp_path / "missing.jsonl"], tmp_path / "out.jsonl") == 3
    out = [json.loads(x) for x in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert [(r["block"], r["tick"], r["sensor"]) for r in out] == [(0, 1, 0), (0, 1, 1), (1, 0, 1)]


def test_dry_run_prints_matrix_and_hours(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["x", str(EXP / "shared3.json"), "--rep", "1", "--dry-run"])
    uplink_run.main()
    out = capsys.readouterr().out
    assert out.startswith("shared3 r1: 184 runs, about 7.8 h") and out.count("__r1__") == 184


STAT = """cpu  10 0 10 70 10 0 0 0 0 0
cpu0 {u} 0 0 {i} 0 0 {s} 0 0 0
cpu1 1 0 0 {i} 0 0 0 0 0 0
intr 1 2 3
"""


def test_read_cpu_and_shares_per_core():
    a = uplink_run.read_cpu(STAT.format(u=10, i=100, s=0))
    b = uplink_run.read_cpu(STAT.format(u=60, i=120, s=20))
    assert a["busy"] == [10, 1] and a["total"] == [110, 101]
    busy, sirq = uplink_run.cpu_shares(a, b)
    assert busy == [pytest.approx(70 / 90 * 100, abs=0.1), 0.0] and sirq == [pytest.approx(20 / 90 * 100, abs=0.1), 0.0]


def test_cpu_log_samples_until_stopped():
    seq = iter([uplink_run.read_cpu(STAT.format(u=10 * i, i=100 + 10 * i, s=i)) for i in range(1000)])
    log = uplink_run.CpuLog(every_s=0.01, read=lambda: next(seq)).start()
    time.sleep(0.1)
    out = log.stop()
    assert len(out["wall"]) >= 3 and len(out["busy"][0]) == 2 and out["max_core_busy"] == pytest.approx(52.4)  # core 0: (10 user + 1 softirq) of 21
    json.dumps(out)
