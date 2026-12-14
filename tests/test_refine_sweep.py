import numpy as np

from fjord import refine_sweep as rs


def fake(n=400, seed=0):
    rng = np.random.default_rng(seed)
    conf = rng.random(n).astype(np.float32)
    first = rng.random(n) < 0.3 + 0.6 * conf
    second = first | (rng.random(n) < 0.3)
    d = {"reserved": np.zeros(n, bool), "hit_fp32": second}
    for name, hits in (("first", first), ("refined", second)):
        d[f"hit_{name}"] = hits
        d[f"conf_{name}"] = conf
        d[f"margin_{name}"] = conf / 2
    d["z_first"] = np.full(n, 100)
    d["z_refine"] = np.full(n, 50)
    return d


REFINE = rs.Scheme("refine", "first", "refined", "z_first", "z_refine")


def test_outcome_pays_for_the_second_stage_only_when_used():
    d = fake()
    idx = np.arange(400)
    hits, size = rs.outcome(d, REFINE, "conf", -np.inf, idx)
    assert (hits == d["hit_first"]).all() and (size == 100).all()
    hits, size = rs.outcome(d, REFINE, "conf", np.inf, idx)
    assert (hits == d["hit_refined"]).all() and (size == 150).all()


def test_cheapest_reaching_prefers_fewest_bytes_and_falls_back_to_most_accurate():
    opts = [(10.0, 0.5, "conf", 0.1), (20.0, 0.7, "conf", 0.2), (15.0, 0.7, "margin", 0.3)]
    assert rs.cheapest_reaching(opts, 0.7)[0] == 15.0
    assert rs.cheapest_reaching(opts, 0.9)[1] == 0.7


def test_best_within_respects_budget_and_falls_back_to_cheapest():
    opts = [(10.0, 0.5, "conf", 0.1), (20.0, 0.7, "conf", 0.2)]
    assert rs.best_within(opts, 15.0)[0] == 10.0
    assert rs.best_within(opts, 5.0)[0] == 10.0


def test_folds_are_disjoint_and_complete():
    a, b = rs.folds(101, 3)
    assert set(a).isdisjoint(b) and len(set(a) | set(b)) == 101


def test_fisher_ratio_ranks_the_class_signal_first():
    labels = np.repeat(np.arange(4), 50)
    rng = np.random.default_rng(0)
    features = np.stack([labels + rng.normal(0, 0.1, 200), rng.normal(0, 1, 200)], 1)
    assert np.argmax(rs.fisher_ratio(features, labels)) == 0


def test_mix_spends_the_budget():
    n = 10
    d = {"z_int2_mse": np.full(n, 100), "z_int4_mse": np.full(n, 200),
         "hit_int2_mse": np.zeros(n, bool), "hit_int4_mse": np.ones(n, bool)}
    hits, size = rs.mix_within(d, 150.0, np.arange(5), np.arange(5, 10))
    assert np.allclose(hits, 0.5) and np.allclose(size, 150)


def test_level_one_schemes_use_level_one_sizes():
    for s in rs.schemes(1):
        assert s.bytes_first.startswith("z1_") and s.bytes_second.startswith("z1_")
    assert [s.name for s in rs.schemes(1)] == [s.name for s in rs.schemes()]
    assert all(s.bytes_first.startswith("z_") for s in rs.schemes())


def test_reserved_picks_match_the_dev_collect_permutation():
    assert (rs.reserved_picks(50) == np.random.default_rng(rs.SEED).permutation(50)).all()


def _shard(path, n, start):
    ids = np.arange(start, start + n)
    np.savez(path, reserved=np.zeros(n, bool), hit_fp32=ids % 2 == 0, hit_first=ids % 3 == 0,
             hit_refined=ids % 5 != 0, conf_first=(ids / 100).astype(np.float32), z1_first=ids)


def test_merge_joins_shards_in_shard_order_and_writes_once(tmp_path):
    import pytest

    shards, results = tmp_path / "shards", tmp_path / "results"
    shards.mkdir()
    _shard(rs.shard_file(5, shards), 3, 10)
    _shard(rs.shard_file(4, shards), 2, 0)
    with pytest.raises(SystemExit):
        rs.merge((4, 5, 6), shards, results)
    rs.merge((4, 5), shards, results)
    d = np.load(results / "refine-sweep-test.npz")
    assert d["z1_first"].tolist() == [0, 1, 10, 11, 12]
    assert not d["reserved"].any()
    r = np.load(results / "refine-imagenet-test.npz")
    assert (r["hit_first"] == d["hit_first"]).all() and (r["hit_second"] == d["hit_refined"]).all()
    assert (r["conf_first"] == d["conf_first"]).all()
    with pytest.raises(SystemExit):
        rs.merge((4, 5), shards, results)


def test_merge_rejects_shards_with_different_arrays(tmp_path):
    import pytest

    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, x=np.zeros(2))
    np.savez(b, y=np.zeros(2))
    with pytest.raises(ValueError):
        rs.merge_shards([a, b])


def test_dev_orderings_come_from_the_cache_when_present(tmp_path):
    cache = tmp_path / "orderings.npz"
    np.savez(cache, fisher=np.arange(4), energy=np.arange(4)[::-1], mean_map=np.zeros((4, 2, 2), np.float32))
    got = rs.dev_orderings(None, cache)
    assert got["energy"].tolist() == [3, 2, 1, 0]
