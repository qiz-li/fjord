import json

from fjord import analyze, experiment


CFG = {"traces": ["a", "b"], "configs": [{"id": "static-int4", "formats": ["int4"]}, {"id": "p", "policy": "deadline", "naive_estimator": True}], "reps": 3, "seed": 1, "samples": "test"}


def test_matrix_is_complete_shuffled_and_reproducible():
    runs = experiment.matrix(CFG)
    assert len(runs) == 12
    key = [(t, c["id"], r) for t, c, r in runs]
    assert key == [(t, c["id"], r) for t, c, r in experiment.matrix(CFG)]
    assert key != sorted(key)


def test_groups_finish_each_repetition_before_the_next():
    cfg = {"seed": 1, "groups": [{"traces": ["a", "b"], "configs": [{"id": "x"}, {"id": "y"}], "reps": 2},
                                 {"traces": ["c"], "configs": [{"id": "z"}], "reps": 1}]}
    runs = experiment.matrix(cfg)
    assert len(runs) == 9
    reps = [r for _, _, r in runs]
    assert reps == sorted(reps) and reps.count(0) == 5
    assert runs == experiment.matrix(cfg)


def test_fingerprint_depends_on_code_and_not_on_results(tmp_path):
    (tmp_path / "fjord").mkdir()
    (tmp_path / "fjord" / "a.py").write_text("1")
    first = experiment.code_fingerprint(tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "x").write_text("anything")
    assert experiment.code_fingerprint(tmp_path) == first
    (tmp_path / "fjord" / "a.py").write_text("2")
    assert experiment.code_fingerprint(tmp_path) != first


def test_edge_args_carry_samples_trace_and_flags(tmp_path):
    a = experiment.edge_args(CFG, CFG["configs"][1], "a", 0, tmp_path / "o", "1.2.3.4")
    assert "--naive-estimator" in a and "--policy" in a and a[a.index("--samples") + 1] == "test"
    assert experiment.edge_args(CFG, CFG["configs"][0], "a", 0, tmp_path / "o", "h")[-2:] == ["--formats", "int4"]


def rec(ms, fmt="int4", correct=True, switched=False, warmup=False):
    return dict(sample_id="x", t_e2e_ns=ms * 1e6, pred_top1=1, label=1 if correct else 2, fmt=fmt, payload_bytes=1024, switched=switched,
                t_control_ns=1000, warmup=warmup, est_bw_mbit=10, true_rate_mbit=10, pi_temp_c=50, pi_clock_hz=1, t_trace_s=0)


def test_summarize_counts_misses_and_occupancy():
    s = analyze.summarize([rec(100), rec(500, "int2", correct=False, switched=True)], 400)
    assert s["miss_rate"] == 0.5 and s["top1"] == 0.5 and s["switches"] == 1
    assert s["occupancy"] == {"int2": 1, "int4": 1}


def test_hull_detects_points_a_mix_cannot_reach():
    fixed = [(0.0, 0.03), (0.5, 0.0)]
    assert analyze.in_hull((0.3, 0.02), fixed)  # above the line between them
    assert not analyze.in_hull((0.1, 0.0), fixed)  # below it


def test_expected_loss_uses_format_occupancy(monkeypatch):
    monkeypatch.setattr(analyze, "offline_loss", lambda: {"int4": 0.0, "int2": 0.01})
    assert analyze.expected_loss([rec(1, "int4"), rec(1, "int2")]) == 0.005
    assert analyze.expected_loss([rec(1, "prog")]) is None


def test_read_run_skips_warmup(tmp_path):
    p = tmp_path / "t__c__r0.jsonl"
    p.write_text("\n".join(json.dumps(rec(1, warmup=w)) for w in (True, False)))
    assert len(analyze.read_run(p)) == 1


def test_manifest_has_one_entry_per_device(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import subprocess

    calls = []

    def run(host, cmd, timeout_s=30.0):
        calls.append((host, cmd))
        info = dict(fingerprint="f" + host[-1], kernel="6.6", model="Pi", governor="performance", arm_freq="arm_freq=1200",
                    pi_tune_sha256="a", config_txt_sha256="b")
        return subprocess.CompletedProcess(cmd, 0, "noise\n" + json.dumps(info) + "\n", "")

    monkeypatch.setattr(experiment, "remote", SimpleNamespace(run=run, quote=experiment.remote.quote))
    cfg = dict(router=dict(name="fjord"), leaves=[dict(name="fjord2", addr="10.0.0.3"), dict(name="fjord3", addr="10.0.0.4")],
               remote_python=".venv/bin/python", remote_root="fjord")
    experiment.write_manifest(tmp_path, cfg, rep=1)
    entries = [json.loads(x) for x in (tmp_path / "manifest-r1.jsonl").read_text().splitlines()]
    assert [e["device"] for e in entries] == ["fjord", "fjord2", "fjord3"] and all(e["rep"] == 1 for e in entries)
    for e in entries:
        assert {"fingerprint", "kernel", "model", "governor", "arm_freq", "pi_tune_sha256", "config_txt_sha256"} <= set(e)
    assert entries[0]["fingerprint"] == experiment.code_fingerprint() and entries[0]["config"] == cfg
    assert entries[0]["pi_tune_sha256"] == experiment.sha256_file(experiment.ROOT / "scripts" / "pi_tune.sh")
    assert entries[1]["fingerprint"] == "f3" and [h for h, _ in calls] == ["10.0.0.3", "10.0.0.4"]
    assert calls[0][1].startswith("cd fjord && .venv/bin/python -c ") and "device_info" in calls[0][1]
    monkeypatch.setattr(experiment, "remote", SimpleNamespace(run=lambda *a, **k: subprocess.CompletedProcess("", 255, "", "down"),
                                                             quote=experiment.remote.quote))
    experiment.write_manifest(tmp_path, cfg, rep=1, devices=[dict(name="fjord2", addr="x")])
    last = json.loads((tmp_path / "manifest-r1.jsonl").read_text().splitlines()[-1])
    assert last["device"] == "fjord2" and "error" in last


def test_device_info_runs_without_torch():
    info = experiment.device_info()
    assert info["fingerprint"] == experiment.code_fingerprint() and len(info["pi_tune_sha256"]) == 64


def test_cool_down_waits_for_the_leaves(monkeypatch):
    temps = iter([80.0, 75.0, 60.0])
    monkeypatch.setattr(experiment, "node_state", lambda: {"pi_temp_c": 50.0})
    monkeypatch.setattr(experiment, "remote_temp_c", lambda host: next(temps))
    slept = []
    monkeypatch.setattr(experiment.time, "sleep", slept.append)
    experiment.cool_down(72, hosts=["fjord2"])
    assert len(slept) == 2
    experiment.cool_down(None, hosts=["never"])
