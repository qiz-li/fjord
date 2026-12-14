import socket
import sys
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
    rid, top5, t_dec, t_suf, *_ = wire.recv_response(a)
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


def test_response_carries_confidence():
    a, b = socket.socketpair()
    with a, b:
        wire.send_response(a, 7, [1, 2, 3, 4, 5], 1, 2, 3, 4, 0.25)
        r = wire.recv_response(b)
    assert r.request_id == 7 and r.confidence == pytest.approx(0.25) and r.dispersion_ns == 4


def test_header_carries_tau_and_flags():
    h = wire.Header.unpack(make_header(tau=0.63, flags=wire.FLAG_ZLIB | wire.FLAG_STREAM).pack())
    assert abs(h.tau - 0.63) < 1e-6 and h.flags & wire.FLAG_STREAM and h.flags & wire.FLAG_ZLIB


def test_response_carries_stop():
    a, b = socket.socketpair()
    wire.send_response(a, 1, [1, 2, 3, 4, 5], 0, 0, confidence=0.9, stop=True)
    assert wire.recv_response(b).stop
    wire.send_response(a, 2, [1, 2, 3, 4, 5], 0, 0)
    assert not wire.recv_response(b).stop
    a.close()
    b.close()


def test_tcp_info_fields_at_their_kernel_offsets():
    import struct
    buf = bytearray(232)
    struct.pack_into("<I", buf, 8, 204000)
    struct.pack_into("<I", buf, 68, 11500)
    struct.pack_into("<I", buf, 100, 3)
    assert wire.parse_tcp_info(bytes(buf)) == dict(tcp_rtt_us=11500, tcp_rto_us=204000, tcp_total_retrans=3, tcp_total_rto=None)
    buf += bytes(16)
    struct.pack_into("<I", buf, 240, 2)
    assert wire.parse_tcp_info(bytes(buf))["tcp_total_rto"] == 2


def test_tcp_info_of_a_live_socket():
    srv = socket.create_server(("127.0.0.1", 0))
    with srv, socket.create_connection(srv.getsockname()) as c:
        info = wire.tcp_info(c)
    if sys.platform == "linux":
        assert info["tcp_rto_us"] > 0 and info["tcp_total_retrans"] == 0
    else:
        assert set(info.values()) == {None}
    assert set(info) == {"tcp_rtt_us", "tcp_rto_us", "tcp_total_retrans", "tcp_total_rto"}
