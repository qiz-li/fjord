import socket
import threading

import numpy as np
import pytest

from fjord import codec, wire


def make_header(**kw):
    base = dict(fmt=2, bits=4, shape=(1, 128, 28, 28), scale=0.0123, zero_point=0,
                n_elems=100352, payload_len=50176, split_id=1, calib_id=3, request_id=42)
    base.update(kw)
    return wire.Header(**base)


def test_header_is_64_bytes_and_roundtrips():
    h = make_header()
    raw = h.pack()
    assert len(raw) == 64 and raw[:4] == b"SPLQ"
    h2 = wire.Header.unpack(raw)
    assert h2 == wire.Header(**{**h.__dict__, "scale": h2.scale})
    assert h2.scale == pytest.approx(h.scale, rel=1e-7)


def test_header_rejects_bad_magic_and_huge_length():
    raw = bytearray(make_header().pack())
    raw[:4] = b"XXXX"
    with pytest.raises(wire.FrameError):
        wire.Header.unpack(bytes(raw))
    with pytest.raises(wire.FrameError):
        wire.Header.unpack(make_header(payload_len=wire.MAX_PAYLOAD + 1).pack())


def test_frame_and_response_over_socketpair():
    a, b = socket.socketpair()
    x = np.abs(np.random.default_rng(1).standard_normal((1, 128, 28, 28))).astype(np.float32)
    e = codec.encode(x, "int4", clip=3.0)
    h = make_header(fmt=e.fmt, bits=e.bits, scale=e.scale, n_elems=e.n_elems,
                    payload_len=len(e.payload))

    def hub():
        hdr, payload = wire.recv_frame(b)
        y = codec.decode(hdr.fmt, hdr.bits, hdr.scale, hdr.n_elems, payload)
        wire.send_response(b, hdr.request_id, [int(y.size), 1, 2, 3, 4], 111, 222)

    t = threading.Thread(target=hub)
    t.start()
    wire.send_frame(a, h, e.payload)
    rid, top5, t_dec, t_suf = wire.recv_response(a)
    t.join()
    assert (rid, top5, t_dec, t_suf) == (42, [x.size, 1, 2, 3, 4], 111, 222)
    a.close(); b.close()


def test_recv_exact_detects_early_close():
    a, b = socket.socketpair()
    a.sendall(b"SPLQ")
    a.close()
    with pytest.raises(ConnectionError):
        wire.recv_frame(b)
    b.close()
