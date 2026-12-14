import csv
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from fjord import dynamics as dy
from fjord import layout

STEPS = [[20, 2], [20, 6], [20, 2]]
T0 = 1_800_000_000.0
RID = "fair__dyn__pull-load__r0__k2"


def tables(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return SimpleNamespace(hits={"int4": rng.random(n) < 0.7, "int2-mse": rng.random(n) < 0.69}, first=rng.random(n) < 0.68,
                           second=rng.random(n) < 0.71, conf=rng.random(n))


def synthetic_run(seed=1):
    """Six slots, two real; ticks every second (10 per 10 s block). After the step up at 20 s: frames late until 26 s,
    nothing pulled until 28 s, load 3.0 until 24 s and then alternating 1.9 / 2.1 by tick. Load 0.5 otherwise."""
    rng = np.random.default_rng(seed)
    frames, hub = [], []
    for s in range(6):
        real = s < 2
        for b in range(6):
            for k in range(10):
                t = b * 10 + k + 0.25 * s / 6
                active = real or s < layout.active_slots(STEPS, t)
                late = 20 <= t < 26
                pulled = not (20 <= t < 28)
                f = dict(run_id=RID, policy="pull-load", n=6, rep=0, discipline="fair", sensor=s, real=real, block=b, tick=k,
                         scored=b > 0 and k > 0, image=int(rng.integers(0, 300)), active=active, dropped=False, missed=False,
                         wall_due=T0 + t, t_first_ms=(600.0 if late else 300.0) if active else None,
                         t_refined_ms=(350.0 if pulled else None) if active else None, pulled=active and pulled, declined=False)
                frames.append(f)
                if not active:
                    continue
                load = 0.5 if not 20 <= t < 40 else 3.0 if t < 24 else (1.9 if k % 2 == 0 else 2.1)
                lab = f"{RID}/s{s}/{'real' if real else 'replay'}"
                hub.append(dict(event="request", label=lab, request_id=b * 10 + k, refinement=False, load_average=load,
                                threshold=0.63, wall=0.0))
                hub.append(dict(event="request", label=lab, request_id=b * 10 + k, refinement=True, load_average=99.0, wall=0.0))
    hub.append(dict(event="request", label=f"other__k1/s0/real", request_id=0, refinement=False, load_average=99.0))
    random.Random(0).shuffle(hub)  # order and wall time carry no information
    return frames, hub


def test_join_uses_label_and_request_id_only():
    frames, hub = synthetic_run()
    joined = dy.join(frames, hub)
    sent = [f for f in joined if f["active"]]
    assert all(f["decision"] is not None and not f["decision"]["refinement"] for f in sent)
    assert all(f["decision"]["request_id"] == f["block"] * 10 + f["tick"] for f in sent)
    assert all(f["decision"]["label"].endswith(("/real" if f["real"] else "/replay")) for f in sent)


def test_windows_count_active_frames_and_late_ones():
    frames, hub = synthetic_run()
    res = dy.analyze(frames, hub, STEPS, tables(), T0, steady_s=10.0)
    w = {x["t_start"]: x for x in res["windows"]}
    assert len(res["windows"]) == 30 and res["joined"] == res["frames"]
    assert w[10.0]["frames"] == 2 * 2 and w[10.0]["n_active"] == 2 and w[30.0]["frames"] == 6 * 2 and w[30.0]["n_active"] == 6
    assert w[22.0]["late"] == 12 and w[22.0]["on_time"] == 0 and w[22.0]["a_pp"] == 0.0 and w[26.0]["late"] == 0
    assert w[22.0]["tier"] == 2 and w[50.0]["tier"] == 0 and w[50.0]["load_average"] == pytest.approx(0.5)
    with_csv = {k for k in w[0.0]}
    assert with_csv == set(dy.COLUMNS)


def test_saso_metrics_of_the_step_up_and_down():
    frames, hub = synthetic_run()
    t = tables()
    res = dy.analyze(frames, hub, STEPS, t, T0, steady_s=10.0)
    up, down = res["intervals"][1], res["intervals"][2]
    assert up["direction"] == "up" and down["direction"] == "down" and res["intervals"][0]["settle_s"] is None
    assert up["steady_load"] == pytest.approx(2.0) and up["steady_pulled"] == 1.0
    # load is inside its band from 24 s; the 10 s pulled share only once its window starts at 28 s, i.e. ends at 38 s
    assert up["settle_s"] == pytest.approx(18.0)
    acc = dy.Accuracy(t)
    assert up["steady_a_pp"] == pytest.approx(100 * float((acc.w * acc.a2).sum()))
    assert up["peak_deficit_pp"] == pytest.approx(up["steady_a_pp"]) and up["peak_at_s"] == 0.0
    assert up["flips_per_min"] == pytest.approx(9 * 60 / 10.0)  # ten ticks alternate tiers 1 and 2 in the steady span
    assert up["late_early"] == 6 * 6 and up["late_steady_per_10s"] == 0
    assert down["settle_s"] == 0.0 and down["flips_per_min"] == 0.0


def test_run_writes_report_and_a_csv_per_run(tmp_path):
    frames, hub = synthetic_run()
    runs = tmp_path / "runs" / "dyn"
    runs.mkdir(parents=True)
    stem = layout.dyn_stem("fair", "pull-load", 0)
    (runs / f"{stem}.jsonl").write_text("\n".join(map(json.dumps, frames)) + "\n")
    (runs / f"{stem}.meta.json").write_text(json.dumps(dict(t0_wall=T0)))
    (runs / f"{layout.stem('fair', 8, 'int4', 0)}.jsonl").write_text("")  # not a dynamics run: ignored
    (tmp_path / "hub-dyn.jsonl").write_text("\n".join(map(json.dumps, hub)) + "\n")
    out = dy.run("dyn", tmp_path, STEPS, tables=tables(), steady_s=10.0)
    assert list(out) == [stem]
    rows = list(csv.DictReader((tmp_path / "dynamics-dyn" / f"{stem}.csv").open()))
    assert len(rows) == 30 and rows[11]["late"] == "12"
    text = (tmp_path / "dynamics-dyn.md").read_text()
    assert "| fair | pull-load | 1 | 6 | up |" in text and "18" in text


def test_pull_groups_come_from_the_image_sent():
    t = tables()
    f = lambda image, refined: dict(image=image, t_first_ms=300.0, t_refined_ms=400.0 if refined else None, dropped=False, missed=False)
    frames = [f(i, t.conf[i] < 0.63) for i in range(40)]  # pulled exactly when the sent image is below 0.63
    flipped = SimpleNamespace(hits={k: v[::-1] for k, v in t.hits.items()}, first=t.first[::-1], second=t.second[::-1],
                              conf=t.conf[::-1], sent_conf=t.conf)
    assert dy.Accuracy(flipped).estimate(frames, "pull") == pytest.approx(dy.Accuracy(t).estimate(frames, "pull"))


def test_adaptive_and_fixed_estimates():
    t = tables()
    acc = dy.Accuracy(t)
    f = lambda kind, ms: dict(image=0, t_first_ms=ms, kind_sent=kind, dropped=False, missed=False)
    est = acc.estimate([f("int4", 300.0), f("int2-mse", 300.0), f("int4", 700.0), f("int4", 300.0)], "adaptive")
    assert est == pytest.approx((2 * t.hits["int4"].mean() + t.hits["int2-mse"].mean()) / 4)
    assert acc.estimate([f("int4", 300.0), f("int4", 900.0)], "int4") == pytest.approx(t.hits["int4"].mean() / 2)


def test_join_matches_the_golden_hub_log():
    from pathlib import Path
    fixtures = Path(__file__).parent / "fixtures" / "shared3"
    frames = [json.loads(x) for x in (fixtures / "frames.jsonl").read_text().splitlines()]
    hub = [json.loads(x) for x in (fixtures / "hub.jsonl").read_text().splitlines()]
    joined = dy.join([f for f in frames if f["run_id"].startswith("fifo__n08")], hub, ticks=6)
    real = [f for f in joined if f["real"] and f["sensor"] == 0]
    assert real and real[0]["decision"]["request_id"] == 7 and real[0]["decision"]["load_average"] == 0.42
    assert all(f["decision"] is None for f in joined if not (f["real"] and f["sensor"] == 0))
