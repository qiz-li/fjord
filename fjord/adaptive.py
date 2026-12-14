"""Sensor-side adaptive bit-width baseline, in the style of QuantPipe / COACH: before each frame the sensor predicts
INT4's tick-to-answer time from its previous frame and sends INT4 only if that prediction is under theta, else INT2
(MSE clip). Shared by the physical sensor, the replay sensors and the simulator so all three decide identically.

The prediction adds INT4's extra bytes at the goodput the last frame saw from send to answer (which includes the hub's
compute and the return path, so it errs towards INT2). theta is chosen on the simulator before the freeze.
"""

from dataclasses import dataclass

INT4_MEAN_BYTES = 29.2 * 1024  # mean compressed INT4 payload (zlib 1) over the dev images, used before the first INT4
KINDS = ("int4", "int2-mse")


@dataclass
class Last:
    """What the sensor knows about its previous frame."""
    tick_to_answer_ms: float | None = None  # None until a frame has been answered
    send_to_answer_ms: float | None = None
    payload_bytes: int | None = None
    failed: bool = False  # the previous frame was dropped or missed


def predict_int4_ms(last: Last, int4_bytes: float = INT4_MEAN_BYTES) -> float | None:
    if last.tick_to_answer_ms is None or not last.send_to_answer_ms or not last.payload_bytes:
        return None
    goodput_bits_per_ms = last.payload_bytes * 8 / max(last.send_to_answer_ms, 1e-3)
    return last.tick_to_answer_ms + (int4_bytes - last.payload_bytes) * 8 / goodput_bits_per_ms


def choose(last: Last | None, theta_ms: float, int4_bytes: float = INT4_MEAN_BYTES) -> str:
    """'int4' or 'int2-mse'. The first frame is INT4; a frame after a dropped or missed one is INT2."""
    if last is None:
        return "int4"
    if last.failed:
        return "int2-mse"
    predicted = predict_int4_ms(last, int4_bytes)
    if predicted is None:
        return "int4"
    return "int4" if predicted < theta_ms else "int2-mse"
