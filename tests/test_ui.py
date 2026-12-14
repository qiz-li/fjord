import json

import pytest

from fjord import ui
from fjord.edge import stats


def record(rid, fmt, warmup=False, transfer_ms=10.0, correct=True, **kw):
    return dict(
        request_id=rid, sample_id=f"val/x/{rid // 2}.JPEG", split="layer2", fmt=fmt, bits=8,
        calib="p99.99", payload_bytes=1024, t_prefix_ns=2_000_000, t_encode_ns=100_000,
        t_e2e_ns=int((transfer_ms + 5) * 1e6), srv_t_decode_ns=200_000, srv_t_suffix_ns=3_000_000,
        t_transfer_ns=int(transfer_ms * 1e6), pred_top1=1 if correct else 2, label=1, warmup=warmup, **kw,
    )


def test_stats_skips_warmup_and_missing_formats():
    recs = [record(0, "fp32", warmup=True, transfer_ms=999), record(1, "fp32", transfer_ms=10),
            record(2, "fp32", transfer_ms=30, correct=False)]
    (row,) = stats(recs, ["fp32", "int8"])
    assert row["fmt"] == "fp32" and row["n"] == 2
    assert row["transfer_ms"] == pytest.approx(20)
    assert row["top1"] == 0.5
    assert row["payload_kib"] == 1.0


def test_read_records_ignores_partial_last_line(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps(record(0, "fp32")) + "\n" + '{"request_id": 1, "fm')
    assert [r["request_id"] for r in ui.read_records(path)] == [0]
    assert ui.read_records(tmp_path / "missing.jsonl") == []


def test_describe_shaped_and_unshaped(tmp_path):
    shaped = tmp_path / "a.jsonl"
    shaped.write_text("".join(json.dumps(record(i, f, warmup=i < 2, rate="10mbit", delay="5ms")) + "\n"
                              for i, f in enumerate(["int8", "fp32"] * 3)))
    d = ui.describe(shaped)
    assert (d["rate"], d["delay"], d["split"]) == ("10mbit", "5ms", "layer2")
    assert d["formats"] == ["fp32", "int8"]  # codec order, not arrival order
    assert d["requests"] == 6 and d["n"] == 2

    unshaped = tmp_path / "b.jsonl"
    unshaped.write_text(json.dumps(record(0, "fp32", rate=None, delay=None)) + "\n")
    assert ui.describe(unshaped)["rate"] is None


GOOD = dict(rate_mbit="10", delay_ms=5, n=200, split="layer2", calib="p99.99", formats=["int8", "fp32"])


def test_parse_request_normalizes():
    req = ui.parse_request(GOOD)
    assert req["formats"] == ["fp32", "int8"]
    assert req["rate_mbit"] == 10.0 and req["n"] == 200


@pytest.mark.parametrize("bad", [
    {"split": "layer4"}, {"calib": "nope"}, {"formats": []}, {"formats": ["int3"]},
    {"rate_mbit": "fast"}, {"rate_mbit": 0}, {"delay_ms": -1}, {"n": 0},
])
def test_parse_request_rejects(bad):
    with pytest.raises(ValueError):
        ui.parse_request(GOOD | bad)
