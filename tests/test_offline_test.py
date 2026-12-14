import json

import numpy as np
import pytest

from fjord import accuracy
from fjord import offline_test as ot
from fjord import refine_sweep as rs

N = 4000
RIVAL_REPS = ("int2_mse", "int4_p", *[f"subset_{o}{f}" for o in ("fisher", "energy") for f in rs.FRACTIONS],
              "jpeg75", "jpeg90")


def fake(seed=0):
    """Refinement is exact on the images it refines and the first stage is exact above the threshold."""
    rng = np.random.default_rng(seed)
    conf = rng.random(N).astype(np.float32)
    d = {"reserved": np.zeros(N, bool), "hit_fp32": np.ones(N, bool), "hit_int4_mse": np.ones(N, bool),
         "hit_first": conf >= ot.TAU, "hit_refined": np.ones(N, bool)}
    for name in RIVAL_REPS:
        d[f"hit_{name}"] = rng.random(N) < 0.5
    for name in ("first", "refined", "int4_mse", *RIVAL_REPS):
        d[f"conf_{name}"] = conf if name == "first" else rng.random(N).astype(np.float32)
        d[f"margin_{name}"] = d[f"conf_{name}"] / 2
    sizes = {"first": 100, "refine": 100, "int2_mse": 100, "int4_mse": 300, "int4_p": 300, "jpeg75": 120, "jpeg90": 200}
    for o in ("fisher", "energy"):
        for f in rs.FRACTIONS:
            sizes[f"subset_{o}{f}"], sizes[f"rest_{o}{f}"] = 150, 200
    for name, z in sizes.items():
        d[f"z1_{name}"] = np.full(N, z)
        d[f"z_{name}"] = np.full(N, z - 10)
    return d


def test_frozen_setting_passes_when_every_condition_holds():
    r = ot.evaluate(fake(), n_grid=101)
    assert r["refined_share"] == pytest.approx(0.63, abs=0.03)
    assert r["bytes_ratio"] == pytest.approx((100 + 100 * r["refined_share"]) / 300)
    assert r["loss_ok"] and r["bytes_ok"] and r["rivals_ok"] and r["passed"]
    assert ot.verdict_line(r) == "**Verdict: PASS**"
    assert set(ot.REQUIRED) <= set(r["rivals"])
    for name in ot.REQUIRED:
        assert r["rivals"][name]["bytes"] <= r["bytes"] + 1e-9


def test_gate_refines_strictly_below_the_threshold():
    d = fake()
    d["conf_first"][:] = ot.TAU
    assert ot.evaluate(d, n_grid=11)["refined_share"] == 0.0


def test_accuracy_loss_fails():
    d = fake()
    d["hit_refined"][: N // 10] = False
    r = ot.evaluate(d, n_grid=101)
    assert not r["loss_ok"] and r["bytes_ok"] and not r["passed"]
    assert ot.verdict_line(r) == "**Verdict: FAIL**"


def test_bytes_over_the_limit_fail():
    d = fake()
    d["z1_refine"][:] = 400
    r = ot.evaluate(d, n_grid=101)
    assert r["loss_ok"] and not r["bytes_ok"] and not r["passed"]


def test_bytes_limit_uses_level_one():
    d = fake()
    d["z_refine"][:] = 1000  # level 6 sizes do not decide anything
    assert ot.evaluate(d, n_grid=101)["passed"]
    assert not ot.evaluate(d, level=6, n_grid=101)["bytes_ok"]


def test_a_rival_that_is_not_clearly_below_fails():
    d = fake()
    d["hit_subset_energy75"][:] = True
    d["z1_subset_energy75"][:] = 50
    r = ot.evaluate(d, n_grid=101)
    assert r["loss_ok"] and r["bytes_ok"] and not r["rivals_ok"] and not r["passed"]
    assert r["not_cleared"] == ["subset-energy75"]


def test_rivals_are_tuned_on_the_scored_images_to_the_budget():
    d = fake()
    # A re-send whose gate is perfectly informative: tuned on these images it reaches 100% within budget.
    d["conf_int2_mse"] = d["hit_int2_mse"].astype(np.float32)
    d["z1_int4_mse"][:] = 120
    r = ot.evaluate(d, n_grid=101)
    assert "resend-mse" in r["not_cleared"]
    assert r["rivals"]["resend-mse"]["bytes"] <= r["bytes"]


def _tables(results):
    results.mkdir()
    for i, name in enumerate(ot.TABLES):
        np.savez(results / name, x=np.arange(i + 1))


def test_tables_are_hashed_once_and_checked(tmp_path):
    results = tmp_path / "results"
    _tables(results)
    sums = ot.write_tables(results)
    assert set(sums) == set(ot.TABLES)
    assert json.loads((results / "tables-test.json").read_text()) == sums
    with pytest.raises(SystemExit):
        ot.write_tables(results)
    assert ot.verify_tables(results) == sums
    np.savez(results / ot.TABLES[1], x=np.arange(9))
    with pytest.raises(SystemExit):
        ot.verify_tables(results)


def test_hashing_refuses_when_a_table_is_missing(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    with pytest.raises(SystemExit):
        ot.write_tables(results)
    assert not (results / "tables-test.json").exists()


def test_run_refuses_when_the_report_exists(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "offline-test.md").write_text("done")
    with pytest.raises(SystemExit):
        ot.run(results)


def test_run_writes_a_verdict(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    d = fake()
    np.savez(results / "refine-sweep-test.npz", **d)
    np.savez(results / "refine-imagenet-test.npz", hit_first=d["hit_first"], hit_second=d["hit_refined"],
             conf_first=d["conf_first"])
    np.savez(results / "accuracy-imagenet-test.npz", **{"layer2/fp32/-": d["hit_fp32"], "layer2/int4/mse": d["hit_int4_mse"]})
    ot.write_tables(results)
    text = ot.run(results)
    assert text.rstrip().endswith("**Verdict: PASS**")
    assert "layer2/int4/mse vs hit_int4_mse: 100.00% of images agree" in text
    assert (results / "offline-test.md").read_text() == text


def _acc_shard(path, shard, n, offset):
    calib = {"layer2": {m: {"2": 1.0, "4": 2.0, "8": 3.0} for m in ("mse",)}}
    rng = np.random.default_rng(shard)
    joined = {"layer2": {k: [rng.random(n) < 0.7 for _ in accuracy.TOPS] for k in
                         [(f, m) for f, m, _ in accuracy.configs(calib["layer2"], ("mse",))]}}
    joined["layer2"][("fp32", "-")][0] = np.arange(offset, offset + n) % 2 == 0
    jpeg = {q: ([rng.random(n) < 0.6 for _ in accuracy.TOPS], np.full(n, q)) for q in accuracy.JPEG_QUALITIES}
    np.savez(path, **accuracy.shard_arrays(shard, ["layer2"], ["mse"], calib, joined, jpeg))


def test_accuracy_merge_keeps_shard_order_and_dev_keys(tmp_path):
    shards, results = tmp_path / "shards", tmp_path / "results"
    shards.mkdir()
    _acc_shard(accuracy.shard_file(4, shards), 4, 3, 0)
    _acc_shard(accuracy.shard_file(5, shards), 5, 2, 3)
    with pytest.raises(SystemExit):
        accuracy.merge((4, 5, 6), shards, results)
    rows = accuracy.merge((4, 5), shards, results)
    hits = np.load(results / "accuracy-imagenet-test.npz")
    assert sorted(hits) == sorted(["layer2/fp32/-", "layer2/fp16/-", "layer2/int8/mse", "layer2/int4/mse",
                                   "layer2/int2/mse"])
    assert hits["layer2/fp32/-"].tolist() == [True, False, True, False, True]
    assert {r["fmt"] for r in rows if r["split"] == "input"} == {"jpeg75", "jpeg90"}
    assert all(r["n"] == 5 for r in rows)
    assert json.loads((results / "accuracy-imagenet-test.json").read_text()) == rows
    with pytest.raises(SystemExit):
        accuracy.merge((4, 5), shards, results)
