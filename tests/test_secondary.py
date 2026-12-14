from test_uplink_criteria import fake_tables, frame, write

from fjord import secondary
from fjord import uplink_criteria as uc


def test_report_compares_the_300_packet_cells_and_jpeg75(tmp_path):
    fake_tables(tmp_path, "dev")
    on_time = lambda n: [frame(s, k, 5 * s + k) for s in range(n) for k in range(5)]
    late = lambda n: [frame(s, k, 5 * s + k, t_first=600.0 if s % 2 else 100.0) for s in range(n) for k in range(5)]
    for disc in ("fifo", "fair"):
        write(tmp_path, "int4", 12, on_time(12), name="main", disc=disc)
        write(tmp_path, "jpeg90", 4, on_time(4), name="main", disc=disc)
        write(tmp_path, "int4", 12, late(12), name="d", disc=disc, buffer=300)
        write(tmp_path, "jpeg75", 4, on_time(4), name="d", disc=disc)
        write(tmp_path, "jpeg75", 4, late(4), name="d", disc=disc, rep=1)  # another repetition: left out
    for name, reps in (("main", (0,)), ("d", (0, 1))):
        for r in reps:
            uc.write_verdict(tmp_path / "runs" / name / f"validity-r{r}.json", True, rep=r)
    text = secondary.report("d", "main", results=tmp_path, which="dev", n_boot=50)
    assert "| fifo | int4 | 12 | 70.00 [" in text and "| 35.00 [" in text and "| -35.00 [" in text
    assert "| fair | 4 | 66.00 [" in text  # jpeg75 from repetition 0 only, all on time
