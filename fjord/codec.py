"""Transmission codec for the split activation.

Formats: FP32 (reference), FP16 (cast), and unsigned affine INT8/INT4/INT2 with
zero-point 0, since split activations are post-ReLU:

    s = clip / (2^b - 1)
    q = clip(rint(x / s), 0, 2^b - 1)        # rint = round-half-even
    x_hat = q * s

All arithmetic is float32. Sub-byte codes are packed LSB-first: element i lives at
bit (i % (8/b)) * b of byte i // (8/b); the final byte is zero-padded and the
decoder reads exactly n elements.

This module is the swappable interface: a C implementation can replace
encode/decode later, with this one as its byte-exact test oracle.
"""

from dataclasses import dataclass

import numpy as np

FORMATS = ("fp32", "fp16", "int8", "int4", "int2")
FMT_FP32, FMT_FP16, FMT_AFFINE_U = 0, 1, 2
BITS = {"fp32": 32, "fp16": 16, "int8": 8, "int4": 4, "int2": 2}


@dataclass(frozen=True)
class Encoded:
    fmt: int
    bits: int
    scale: float
    zero_point: int
    n_elems: int
    payload: bytes


def packed_len(n: int, bits: int) -> int:
    if bits in (32, 16):
        return n * bits // 8
    per = 8 // bits
    return (n + per - 1) // per


def scale_for(clip: float, bits: int) -> float:
    if not clip > 0:  # all-zero tensor or bad calibration; any positive scale decodes to 0
        clip = 1.0
    return float(np.float32(clip) / np.float32(2**bits - 1))


def quantize(x: np.ndarray, bits: int, scale: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).ravel()
    q = np.rint(x / np.float32(scale))
    return np.clip(q, 0, 2**bits - 1).astype(np.uint8)


def dequantize(q: np.ndarray, scale: float) -> np.ndarray:
    return q.astype(np.float32) * np.float32(scale)


def pack(q: np.ndarray, bits: int) -> np.ndarray:
    per = 8 // bits
    if per == 1:
        return q
    q = np.pad(q, (0, (-q.size) % per)).reshape(-1, per)
    out = np.zeros(q.shape[0], dtype=np.uint8)
    for j in range(per):
        out |= q[:, j] << np.uint8(j * bits)
    return out


def unpack(packed: np.ndarray, n: int, bits: int) -> np.ndarray:
    per = 8 // bits
    if per == 1:
        return packed[:n]
    shifts = np.arange(per, dtype=np.uint8) * np.uint8(bits)
    return ((packed[:, None] >> shifts) & np.uint8(2**bits - 1)).reshape(-1)[:n]


def encode(x: np.ndarray, fmt: str, clip: float | None = None) -> Encoded:
    x = np.ascontiguousarray(x, dtype=np.float32).ravel()
    bits = BITS[fmt]
    if fmt == "fp32":
        return Encoded(FMT_FP32, 32, 1.0, 0, x.size, x.tobytes())
    if fmt == "fp16":
        return Encoded(FMT_FP16, 16, 1.0, 0, x.size, x.astype(np.float16).tobytes())
    if clip is None:
        raise ValueError(f"{fmt} needs a calibrated clip value")
    s = scale_for(clip, bits)
    return Encoded(FMT_AFFINE_U, bits, s, 0, x.size, pack(quantize(x, bits, s), bits).tobytes())


def decode(fmt: int, bits: int, scale: float, n: int, payload: bytes) -> np.ndarray:
    buf = np.frombuffer(payload, dtype=np.uint8)
    if fmt == FMT_FP32:
        return buf.view(np.float32)[:n].copy()
    if fmt == FMT_FP16:
        return buf.view(np.float16)[:n].astype(np.float32)
    if fmt == FMT_AFFINE_U:
        return dequantize(unpack(buf, n, bits), scale)
    raise ValueError(f"unknown fmt {fmt}")


def roundtrip(x: np.ndarray, fmt: str, clip: float | None = None) -> np.ndarray:
    """Encode then decode, preserving shape. Used by the offline accuracy sweep."""
    e = encode(x, fmt, clip)
    return decode(e.fmt, e.bits, e.scale, e.n_elems, e.payload).reshape(np.shape(x))
