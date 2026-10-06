import numpy as np
import pytest

from fjord import codec

QBITS = (8, 4, 2)


@pytest.mark.parametrize("bits", QBITS)
@pytest.mark.parametrize("n", [1, 3, 7, 8, 1001, 100352])
def test_pack_unpack_roundtrip(bits, n):
    rng = np.random.default_rng(n)
    q = rng.integers(0, 2**bits, n, dtype=np.uint8)
    packed = codec.pack(q, bits)
    assert packed.size == codec.packed_len(n, bits)
    np.testing.assert_array_equal(codec.unpack(packed, n, bits), q)


@pytest.mark.parametrize("bits", QBITS)
def test_lsb_first_layout(bits):
    per = 8 // bits
    q = np.array([(3 * i + 1) % 2**bits for i in range(per)], dtype=np.uint8)
    expected = sum(int(v) << (i * bits) for i, v in enumerate(q))
    assert codec.pack(q, bits).tolist() == [expected]


@pytest.mark.parametrize("bits", QBITS)
def test_reconstruction_error_bounded(bits):
    rng = np.random.default_rng(bits)
    clip = 3.0
    x = rng.uniform(0, clip, 10_001).astype(np.float32)
    s = codec.scale_for(clip, bits)
    x_hat = codec.roundtrip(x, f"int{bits}", clip)
    assert np.abs(x_hat - x).max() <= s / 2 + 1e-6


@pytest.mark.parametrize("bits", QBITS)
def test_edge_values(bits):
    clip = 2.0
    qmax = 2**bits - 1
    x = np.array([0.0, clip, 10 * clip, -1.0, 1e-30], dtype=np.float32)
    s = codec.scale_for(clip, bits)
    q = codec.quantize(x, bits, s)
    assert q.tolist() == [0, qmax, qmax, 0, 0]


def test_round_half_even():
    # x/s == k + 0.5 exactly: ties go to the even code (matches C lrintf).
    q = codec.quantize(np.array([0.5, 1.5, 2.5], dtype=np.float32), 8, 1.0)
    assert q.tolist() == [0, 2, 2]


@pytest.mark.parametrize("fmt", codec.FORMATS)
def test_all_zero_tensor(fmt):
    x = np.zeros((1, 8, 3, 3), dtype=np.float32)
    clip = 0.0 if fmt.startswith("int") else None
    np.testing.assert_array_equal(codec.roundtrip(x, fmt, clip), x)


@pytest.mark.parametrize("fmt", codec.FORMATS)
def test_payload_sizes_and_shape(fmt):
    x = np.abs(np.random.default_rng(0).standard_normal((1, 128, 28, 28))).astype(np.float32)
    e = codec.encode(x, fmt, clip=4.0)
    assert len(e.payload) == codec.packed_len(x.size, codec.BITS[fmt])
    out = codec.decode(e.fmt, e.bits, e.scale, e.n_elems, e.payload).reshape(x.shape)
    if fmt == "fp32":
        np.testing.assert_array_equal(out, x)
    assert out.shape == x.shape and out.dtype == np.float32
