import numpy as np

from fjord import calib


def activations():
    rng = np.random.default_rng(0)
    return np.maximum(rng.laplace(0.0, 0.5, 500_000), 0).astype(np.float32)


def test_mse_clip_tightens_at_low_bits_and_beats_minmax():
    x = activations()
    c = calib.clip_values(x)
    assert c["mse"]["2"] < c["mse"]["4"] < c["mse"]["8"] <= c["minmax"]["8"]
    for b in calib.QBITS:
        assert calib.quant_mse(x, c["mse"][str(b)], b) <= calib.quant_mse(x, c["minmax"][str(b)], b)


def test_percentile_order_and_true_max_override():
    x = activations()
    c = calib.clip_values(x, top=99.0)
    assert c["minmax"]["2"] == 99.0
    assert c["p99.9"]["8"] < c["p99.99"]["8"] < c["p99.999"]["8"]


def test_all_zero_tensor_has_positive_clip():
    assert calib.mse_clip(np.zeros(100, dtype=np.float32), 2) > 0
