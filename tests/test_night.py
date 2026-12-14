import json

from fjord import night

CFG = dict(iface="eth1", hub_addr="10.0.0.1", router=dict(name="pi-router"), leaves=[dict(name="pi-a"), dict(name="pi-b")],
           remote_root="fjord", remote_python=".venv/bin/python")


def shared(rep=0) -> night.Night:
    return night.Night("shared3", CFG, True, rep)


def test_settings_come_from_the_config():
    n = shared(2)
    assert (n.pi, n.hub_ip, n.iface, n.leaves) == ("pi-router", "10.0.0.1", "eth1", ["pi-a", "pi-b"])
    assert n.runner_log == "shared3-runner-r2.log" and n.done_file == "DONE-r2"
    old = night.Night("night", {}, False, None)
    assert (old.pi, old.hub_ip, old.iface, old.leaves) == ("fjord", "192.168.2.1", "eth0", [])
    assert old.runner_log == "night-runner.log" and old.done_file == "DONE"
    assert "eth1" in night.stop_command(n) and "eth0" not in night.stop_command(n)


def test_runner_gets_the_rep_and_its_own_log(monkeypatch):
    sent = []
    monkeypatch.setattr(night, "ssh", lambda cmd, timeout=30, host=night.PI: (sent.append((host, cmd)), (0, ""))[1])
    night.start_runner(shared(1), lambda m: None, "fjord.uplink_run")
    host, cmd = sent[0]
    assert host == "pi-router" and cmd.endswith("-m fjord.uplink_run experiments/shared3.json --host 10.0.0.1 --rep 1")
    assert "append:/home/fjord/fjord/results/shared3-runner-r1.log" in cmd
    night.start_runner(night.Night("night", {}, False, None), lambda m: None)
    assert sent[1][1].endswith("-m fjord.experiment experiments/night.json --host 192.168.2.1") and "night-runner.log" in sent[1][1]


def test_status_runs_only_between_runs():
    cmd = night.status_command(shared(0))
    guard = night.phase_guard(shared(0))
    assert cmd.startswith(guard) and "fjord/results/runs/shared3/phase.json" in guard and "DONE-r0" in cmd
    assert cmd.index("phase-running") < cmd.index("vcgencmd")
    assert not night.status_command(night.Night("night", {}, False, None)).startswith("if")
    assert night.parse_status("phase-running") == dict(phase="running")
    s = night.parse_status("active\nrunning\n12\n30\ntemp=50.0'C\nthrottled=0x0\n5G\n0\nlast line")
    assert s["phase"] == "between" and s["finished"] == 12 and not s["done"] and s["restarts"] == 0
    assert night.parse_status("garbage") is None


def test_status_never_falls_back(monkeypatch):
    monkeypatch.setattr(night, "ssh", lambda cmd, timeout=30, host=night.PI: (0, "phase-running"))
    assert night.status(shared()) == dict(phase="running")
    monkeypatch.setattr(night, "ssh", lambda cmd, timeout=30, host=night.PI: (255, ""))
    assert night.status(shared()) is None


def test_fingerprints_checked_on_router_and_every_leaf(monkeypatch):
    hosts = []
    local = night.code_fingerprint()

    def ssh(cmd, timeout=30, host=night.PI):
        hosts.append(host)
        return 0, "warning\n" + (local if host != "pi-b" else "other")

    monkeypatch.setattr(night, "ssh", ssh)
    assert not night.check_fingerprints(shared(), lambda m: None)
    assert hosts == ["pi-router", "pi-a", "pi-b"]
    monkeypatch.setattr(night, "ssh", lambda cmd, timeout=30, host=night.PI: (0, local))
    assert night.check_fingerprints(shared(), lambda m: None)
    assert "cd fjord && .venv/bin/python -c" in night.fingerprint_command(shared())


def test_hub_starts_are_recorded(tmp_path):
    log, out = tmp_path / "hub.jsonl", tmp_path / "runs" / "x" / "hub-starts.jsonl"
    log.write_text(json.dumps(dict(event="start", pid=1, wall=1.0)) + "\n")  # an earlier night's start
    w = night.HubStarts("x", log, out)
    assert w.poll() == [] and not out.exists()
    with log.open("a") as f:
        f.write(json.dumps(dict(event="open", label="a")) + "\n" + json.dumps(dict(event="start", pid=2, wall=5.0)) + "\n")
        f.write('{"event": "start", "pid": 3')  # still being written
    assert [s["pid"] for s in w.poll()] == [2]
    with log.open("a") as f:
        f.write(', "wall": 9.0}\n')
    assert [s["pid"] for s in w.poll()] == [3]
    assert [json.loads(x)["pid"] for x in out.read_text().splitlines()] == [2, 3]


def test_finish_checks_the_night():
    steps = night.finish_steps(shared(2))
    assert steps[0][0] == "check" and steps[0][1][-4:] == ["fjord.uplink_check", "shared3", "--rep", "2"]
    assert [s[0] for s in night.finish_steps(night.Night("night", {}, False, None))] == ["preflight", "criteria", "analyze"]


def test_wait_between_only_proceeds_on_between(monkeypatch):
    answers = iter([(0, "phase-running"), (255, ""), (0, "between")])
    monkeypatch.setattr(night, "ssh", lambda cmd, timeout=30, host=night.PI: next(answers))
    monkeypatch.setattr(night.time, "sleep", lambda s: None)
    assert night.wait_between(shared(), lambda m: None)


def test_invalid_runs_are_moved_aside_and_rerun_once(tmp_path, monkeypatch):
    import json as _json
    import time as _time
    from fjord import night as nt
    monkeypatch.setattr(nt, "ROOT", tmp_path)
    runs = tmp_path / "results" / "runs" / "shared3"
    runs.mkdir(parents=True)
    for stem in ("fifo__n04__int4__r0__c0", "fair__n04__int4__r0__c0"):
        (runs / f"{stem}.jsonl").write_text("{}\n")
        (runs / f"{stem}.meta.json").write_text("{}")
    (runs / "validity-r0.json").write_text(_json.dumps(dict(valid=True, invalid_runs=["fifo__n04__int4__r0__c0"], rep=0)))
    sent = []
    monkeypatch.setattr(nt, "ssh", lambda cmd, timeout=30, host=None: (sent.append((host, cmd)), (0, ""))[1])
    n = nt.Night("shared3", dict(router=dict(name="fjord"), leaves=[]), True, 0)
    logs = []
    assert nt.rerun_invalid(n, logs.append, _time.time() + 3600)
    assert (runs / "pass1-validity-r0.json").exists() and not (runs / "validity-r0.json").exists()
    assert (runs / "invalid-pass1" / "fifo__n04__int4__r0__c0.jsonl").exists()
    assert (runs / "fair__n04__int4__r0__c0.jsonl").exists()
    assert "invalid-pass1" in sent[0][1] and "DONE-r0" in sent[0][1]
    assert not nt.rerun_invalid(n, logs.append, _time.time() + 3600)  # no verdict yet for the second pass
    (runs / "validity-r0.json").write_text(_json.dumps(dict(valid=True, invalid_runs=[], rep=0)))
    assert not nt.rerun_invalid(n, logs.append, _time.time() + 3600)
