import time

from fjord import trace


def test_csv_roundtrip_and_lookup(tmp_path):
    segs = [trace.Segment(2, 50, 10), trace.Segment(3, 5, 10)]
    path = tmp_path / "t.csv"
    trace.save(path, segs)
    assert trace.load(path) == segs
    assert trace.duration(segs) == 5
    assert trace.rate_at(segs, 1.9).rate_mbit == 50
    assert trace.rate_at(segs, 2.1).rate_mbit == 5
    assert trace.rate_at(segs, 99).rate_mbit == 5


def test_queue_limit_scales_and_has_floor():
    assert trace.queue_limit(1, 10) == 300
    assert trace.queue_limit(1000, 10) > 300


def test_tc_line_always_resends_every_option():
    line = trace.tc_line("eth0", trace.Segment(1, 20, 10))
    for part in ("change", "dev eth0", "delay 10ms", "rate 20mbit", "limit"):
        assert part in line


def test_player_applies_steps_in_order():
    lines = []
    p = trace.Player([trace.Segment(0.05, 50, 10), trace.Segment(0.05, 5, 10)], apply=lines.append).start()
    time.sleep(0.15)
    assert p.finished()
    p.stop()
    assert "replace" in lines[0] and "rate 50mbit" in lines[0]
    assert "change" in lines[1] and "rate 5mbit" in lines[1]


def test_generated_traces_include_held_out_set():
    names = trace.generate()
    assert "step_50_5_50" in names and any(n.startswith("heldout_") for n in names)


def test_from_report_converts_scales_clips_and_drops_location(tmp_path):
    log = tmp_path / "r.log"
    log.write_text("1 0 59.8 10.7 0 0\n2 1000 59.8 10.7 1250000 1000\n3 2000 59.8 10.7 10 1000\n4 3000 59.8 10.7 125000000 1000\n")
    segs = trace.from_report(log, scale=2.0, hi=100, lo=0.5)
    assert [s.rate_mbit for s in segs] == [20.0, 0.5, 100.0]
    assert all(s.dur_s == 1.0 for s in segs)
    out = tmp_path / "t.csv"
    trace.save(out, segs)
    assert "59.8" not in out.read_text()
