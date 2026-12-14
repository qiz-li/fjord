import json

import numpy as np
import pytest

from fjord import calibrate as c
from fjord import layout
from fjord.shared_link import INT4_EXTRA, RULE_GRID


def population(n=400, seed=0):
    rng = np.random.default_rng(seed)
    conf = rng.random(n)
    hits = {p: rng.random(n) < a for p, a in (("int2-mse", 0.69), ("int2-p999", 0.68), ("int4", 0.70))}
    return c.Population(hits, rng.random(n) < 0.68, rng.random(n) < 0.71, conf)


def noise_dir(root, pop, blocks=3, ticks=6, seed=1):
    """A small earlier-style night: nNN__policy__r0 for every rule policy and grid N, slower as N grows."""
    rng = np.random.default_rng(seed)
    runs = root / "runs" / "uplink"
    runs.mkdir(parents=True)
    for p in c.POLICIES:
        for n in RULE_GRID:
            rows = []
            for b in range(blocks + 1):
                for s in range(n):
                    for k in range(ticks):
                        i = int(rng.integers(0, pop.conf.size))
                        t1 = 300 + 8 * n * rng.random()
                        drop = bool(rng.random() < 0.01 * n / 32)
                        pulled = bool(p in c.PULLS and pop.conf[i] < 0.63)
                        rows.append(dict(run_id=f"n{n:02d}__{p}__r0", policy=p, n=n, rep=0, sensor=s, block=b, tick=k, scored=b > 0 and k > 0,
                                         image=i, dropped=drop, t_first_ms=None if drop else t1,
                                         t_refined_ms=t1 + 60 if pulled and not drop else None, pulled=pulled and not drop, declined=False))
            (runs / f"n{n:02d}__{p}__r0.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    return root


def test_load_noise_reads_old_stems_into_block_arrays(tmp_path):
    pop = population()
    pool = c.load_noise("uplink", noise_dir(tmp_path, pop))
    assert set(pool) == {(None, p, n) for p in c.POLICIES for n in RULE_GRID} and not c.by_n(pool)
    cell = pool[None, "pull", 8]
    assert cell["t_first"].shape == (3, 8, 6)  # scored blocks only
    assert np.isnan(cell["t_first"][cell["dropped"]]).all()
    assert cell["pulled"][~np.isnan(cell["t_refined"])].all() and cell["pulled"].any()


def test_mixture_sets_the_expected_level_exactly():
    pop = population(2000)
    st, g = pop.stats(), pop.group
    rng = np.random.default_rng(3)
    shape = (40, 10, 6)
    t1 = rng.uniform(300, 650, shape)
    image = rng.integers(0, 2000, shape)
    pulled = g[image] != 0
    cell = dict(image=image, t_first=t1, t_refined=np.where(pulled, t1 + 80, np.nan), pulled=pulled, declined=np.zeros(shape, bool),
                dropped=np.zeros(shape, bool))
    for policy in ("int4", "pull-load"):
        level = c.plugin(st, policy, **c.frame_shares(cell, g))
        for target in (level - 0.05, level + 0.03):
            q, r = c.mixture(target, level, c.ideal(st, policy))
            got = []
            for _ in range(40):
                arr = c.synth_cell(rng, cell, 10, 16, q, r, policy in c.PULLS, g)
                got.append(c.plugin(st, policy, **c.frame_shares({k: v[1:] for k, v in arr.items()}, g)))
            assert np.mean(got) == pytest.approx(target, abs=0.004)


def curves(st, c4_drop=9, load_drop=24):
    """Truth curves shaped like the prediction: int4 falls after c4_drop, pull-load after load_drop, INT2 flat."""
    def fall(top, at, n, slope=0.02):
        return top - max(0.0, n - at) * slope
    ns = sorted(set(RULE_GRID))
    t = {p: {n: st["acc"][p] for n in ns} for p in ("int2-mse", "int2-p999")}
    t["int4"] = {n: fall(st["acc"]["int4"], c4_drop, n) for n in sorted(set(ns) | set(INT4_EXTRA))}
    t["pull-load"] = {n: fall(st["ideal_pull"], load_drop, n, 0.004) for n in ns}
    t["pull"] = {n: fall(st["ideal_pull"], 20, n) for n in ns}
    return t


def test_boundary_scenarios_hit_their_rule_exactly():
    pop = population(3000)
    st = pop.stats()
    base = curves(st)
    t, info = c.scenario("h1", base, st)
    assert info["c_load"] == pytest.approx(max(c.RATIO * info["c4"], info["c4"] + c.PLUS), abs=1e-3)
    assert c.capacity(t["int4"], st["acc"]["int4"]) == pytest.approx(info["c4"])
    t, info = c.scenario("h2a", base, st)
    assert c.gains(t).min() == pytest.approx(c.MARGIN)
    t, info = c.scenario("h2b", base, st)
    assert c.gains(t).mean() == pytest.approx(0.0, abs=1e-12)
    for name in ("h1", "h2a", "h2b"):
        t, info = c.scenario(name, base, st)
        assert t["pull-load"][32] - t["pull"][32] == pytest.approx(c.CONTROLLER)
    t, info = c.scenario("power", base, st)
    assert t == base


def test_base_truth_scores_prediction_shares_on_the_tables():
    pop = population()
    st = pop.stats()
    rows = [dict(discipline="fair", policy=p, n=n, shares=dict(on_time=0.9, first=[0.9, 0.8, 0.7], refined=[0.0, 0.5, 0.6]))
            for p in c.POLICIES for n in RULE_GRID] + [dict(discipline="fair", policy="int4", n=n, shares=dict(on_time=0.5)) for n in INT4_EXTRA]
    t = c.base_truth(pop, "fair", dict(rows=rows), {})
    assert t["int4"][5] == pytest.approx(st["acc"]["int4"] * 0.5)
    assert t["int2-mse"][8] == pytest.approx(st["acc"]["int2-mse"] * 0.9)
    expect = (st["w"] * ((np.array([0.9, 0.8, 0.7]) - [0.0, 0.5, 0.6]) * st["a1"] + np.array([0.0, 0.5, 0.6]) * st["a2"])).sum()
    assert t["pull-load"][32] == pytest.approx(expect)


def test_run_scores_synthetic_nights_and_reports_rates(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "BLOCKS", 2)
    monkeypatch.setattr(c, "NIGHTS", 2)
    pop = population()
    noise_dir(tmp_path, pop)
    seen = []

    def fake_score(name, verdicts=None, results=None, which="dev", n_boot=0, seed=0, tables=None, controller_lo_q=None, floor_lo_q=None):
        runs = results / "runs" / name
        assert [v.name for v in verdicts] == ["validity-r0.json", "validity-r1.json"] and all(v.is_file() for v in verdicts)
        assert which == "dev" and n_boot == 50 and isinstance(tables, c.Population)
        files = sorted(runs.glob("*.jsonl"))
        stems = {f.stem for f in files}
        assert layout.stem("fifo", 32, "pull-load", 1, 1) in stems and layout.stem("fair", 5, "int4", 0, 0) in stems
        assert layout.stem("fair", 5, "pull", 0, 0) not in stems
        rows = [json.loads(x) for x in (runs / f"{layout.stem('fifo', 8, 'pull', 1, 0)}.jsonl").read_text().splitlines()]
        assert len(rows) == 8 * 3 * 6 and {r["discipline"] for r in rows} == {"fifo"}
        assert {r["sensor"] for r in rows if r["real"]} == set(layout.real_slots(8, 1, list(c.DEVICES)).values())
        assert all(r["scored"] == (r["block"] > 0 and r["tick"] > 0) for r in rows)
        assert all(r["confidence_first"] == pytest.approx(tables.conf[r["image"]], abs=1e-6) for r in rows)
        assert all(r["t_first_ms"] is None for r in rows if r["dropped"])
        assert floor_lo_q == 2.5 and controller_lo_q == 2.5
        seen.append(seed)
        status = "clear" if len(seen) % 4 == 0 else "inconclusive"
        rules = dict(capacity=dict(status=status), floor=dict(status="pass"), mean_gain=dict(status="fail"), controller=dict(status="void"))
        return {"disciplines": {d: dict(outcome="not supported", rules=rules) for d in layout.DISCIPLINES}, "headline": ""}

    out = tmp_path / "cal.md"
    s = c.run(outer=4, n_boot=50, workers=1, scenarios=("h1", "h2b", "power"), results=tmp_path, prediction=tmp_path / "none.json",
              out=out, tmp=str(tmp_path), pop=pop, score=fake_score, tables=lambda x: x)
    assert len(seen) == 12 and len(set(seen)) == 4  # bootstrap seeds differ between simulations
    h1 = s["rates"]["h1"]["fifo"]
    assert h1["capacity"]["pass_"] == pytest.approx(0.25) and h1["capacity"]["statuses"] == {"clear": 1, "inconclusive": 3}
    assert s["rates"]["h2b"]["fair"]["floor"]["pass_"] == 1.0 and s["rates"]["power"]["fair"]["mean_gain"]["pass_"] == 0.0
    text = out.read_text()
    assert "Type-I rate" in text and "Power at the predicted effects" in text and "within MC error" in text  # 1 of 4 is over 2.5% but not beyond Monte Carlo error
    assert not list(tmp_path.glob("fjord-calib-*"))  # temporary results are removed


def shared3_noise(root, pop, cells, blocks=2, ticks=4, seed=2):
    """A small shared3-format noise directory: {(disc, policy, N): copies}, a fixed time per discipline so the source
    of a block shows, plus an inactive row, a missed row and a non-main-buffer run that must be ignored."""
    rng = np.random.default_rng(seed)
    runs = root / "runs" / "s3noise"
    runs.mkdir(parents=True)
    t_of = {"fifo": 310.0, "fair": 420.0}
    for (disc, p, n), copies in cells.items():
        for copy in range(copies):
            for buffer in (None, 300):
                rows = [dict(block=b, sensor=s, tick=k, image=int(rng.integers(0, pop.conf.size)), active=True, dropped=False,
                             missed=(b, s, k) == (1, 0, 1), t_first_ms=t_of[disc] + n + (0 if buffer is None else 5000), t_refined_ms=None,
                             pulled=False, declined=False) for b in range(blocks + 1) for s in range(n) for k in range(ticks)]
                rows.append(dict(block=1, sensor=0, tick=ticks + 3, image=0, active=False, t_first_ms=None))
                (runs / f"{layout.stem(disc, n, p, 0, copy, buffer)}.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    return root


def test_shared3_noise_is_kept_per_discipline_policy_and_n_with_documented_fallbacks(tmp_path):
    pop = population()
    cells = {("fifo", "pull", 8): 1, ("fair", "pull", 8): 1, ("fifo", "pull", 16): 2, ("fifo", "int4", 8): 1}
    pool = c.load_noise("s3noise", shared3_noise(tmp_path, pop, cells))
    assert c.by_n(pool)
    assert set(pool) == set(cells) | {(None, "pull", 8), (None, "pull", 16), (None, "int4", 8)}
    assert pool["fifo", "pull", 16]["t_first"].shape == (4, 16, 4)  # two copies of two scored blocks; inactive row left out
    assert pool[None, "pull", 8]["t_first"].shape == (4, 8, 4)  # both disciplines pooled
    fifo = pool["fifo", "pull", 8]
    assert fifo["dropped"][0, 0, 1] and np.isnan(fifo["t_first"][0, 0, 1])  # missed counts as dropped
    assert np.nanmax(fifo["t_first"]) < 1000  # the non-main buffer run is not noise
    assert c.resolve(pool, "fifo", "pull", 8) == ("fifo", "pull", 8)
    assert c.resolve(pool, "fifo", "pull", 12) == ("fifo", "pull", 16)  # nearest N, larger on a tie
    assert c.resolve(pool, "fair", "pull", 32) == ("fair", "pull", 8)  # the discipline's own runs before pooling
    assert c.resolve(pool, "fair", "int4", 6) == (None, "int4", 8)  # discipline missing: pooled
    assert c.resolve(pool, "fifo", "pull-load", 16) == ("fifo", "pull", 16)  # policy missing: related policy
    assert c.resolve(pool, "fair", "int2-mse", 4) == (None, "int4", 8)
    rng = np.random.default_rng(0)
    sample = pop.resample(rng)
    st = pop.stats()
    truths = {d: {p: {n: 0.5 for n in RULE_GRID + INT4_EXTRA} for p in c.POLICIES} for d in ("fair",)}
    levels = c.pool_levels(pool, pop)
    c.synthesize(tmp_path / "out", "syn", truths, pool, levels, pop, sample, rng, nights=1, blocks=2)
    rows = [json.loads(x) for x in (tmp_path / "out" / "runs" / "syn" / f"{layout.stem('fair', 8, 'pull', 0, 0)}.jsonl").read_text().splitlines()]
    times = {r["t_first_ms"] for r in rows} - {None, c.LATE_MS, c.ON_MS}
    assert times == {428.0}  # the fair pull N=8 cell's own times
    pred = tmp_path / "pred.json"
    pred.write_text(json.dumps(dict(rows=[dict(discipline=d, policy=p, n=n, shares=dict(on_time=0.9, first=[0.9] * 3, refined=[0.1] * 3))
                                          for d in layout.DISCIPLINES for p, n, _ in c.cells()])))
    state = c.prepare("s3noise", tmp_path, pred, pop, ("power",))
    assert state["matched"] and "fair int4 N=5: both disciplines pooled, int4 N=8" in state["fallbacks"]
    assert not any(x.startswith("fifo pull N=8:") for x in state["fallbacks"])


def test_controller_percentiles_are_passed_to_the_scorer_and_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "BLOCKS", 2)
    monkeypatch.setattr(c, "NIGHTS", 1)
    pop = population()
    noise_dir(tmp_path, pop)
    calls = []

    def fake_score(name, verdicts=None, results=None, which="dev", n_boot=0, seed=0, tables=None, controller_lo_q=None, floor_lo_q=None):
        calls.append((seed, controller_lo_q, floor_lo_q))
        ctrl = "pass" if controller_lo_q > 1.5 else "fail"
        rules = dict(capacity=dict(status="fail"), floor=dict(status="fail"), mean_gain=dict(status="fail"), controller=dict(status=ctrl))
        return {"disciplines": {d: dict(outcome="not supported", rules=rules) for d in layout.DISCIPLINES}}

    out = tmp_path / "cal.md"
    s = c.run(outer=2, n_boot=20, workers=1, scenarios=("h2b",), results=tmp_path, prediction=tmp_path / "none.json", out=out,
              tmp=str(tmp_path), pop=pop, score=fake_score, tables=lambda x: x, controller_lo_q=(2.5, 1.0), floor_lo_q=1.0)
    assert sorted(calls) == sorted((seed, q, 1.0) for seed in {x[0] for x in calls} for q in (2.5, 1.0)) and len(calls) == 4
    assert s["quantiles"] == dict(controller_lo=[2.5, 1.0], floor_lo=1.0)
    assert s["rates"]["h2b"]["fifo"]["controller"]["pass_"] == 1.0  # the first percentile is the main result
    assert s["controller_by_q"]["h2b"]["fair"]["1"]["pass_"] == 0.0 and s["controller_by_q"]["h2b"]["fair"]["2.5"]["pass_"] == 1.0
    text = out.read_text()
    assert "H2a at the 1th percentile, H2c at the 2.5th" in text and "H2c type-I by lower-bound percentile" in text
    assert "| all three | fair | 1 | 0.0 |" in text and "Power at the predicted effects" not in text
