"""Framed TCP messages: a fixed 64-byte little-endian header followed by a payload.

Header layout (offset, size, field):
     0  4  magic "SPLQ"
     4  1  version
     5  1  fmt         (0 fp32, 1 fp16, 2 affine-uint, 3 jpeg input, 4 raw input, 5 refinement,
                        6 refinement chunk, 7 refinement end, 8 hello, 255 response)
     6  1  bits        (32/16/8/4/2)
     7  1  flags       (FLAG_*)
     8 16  shape       u32[4] (N, C, H, W)
    24  4  scale       f32
    28  4  zero_point  i32
    32  8  n_elems     u64
    40  8  payload_len u64
    48  2  split_id    u16
    50  2  calib_id    u16
    52  4  tau         f32, streamed requests: the hub stops refinement at or above this confidence
    56  8  request_id  u64

Response payload: top-5 class ids (i32[5]) + srv_t_decode_ns, srv_t_suffix_ns (u64),
plus the payload's arrival dispersion: how many bytes arrived after the first read, and
over how long (u64, u64), then the top-1 softmax confidence (f32). That ratio is the link rate with RTT and compute taken out.
The hub reports durations only, so edge and hub clocks never need syncing.

A streamed request sends its first stage with FLAG_STREAM and starts on the refinement chunks straight away.
The hub answers the first stage, setting FLAG_STOP if it is sure, and the edge stops at the next chunk boundary.
An end frame always closes the stream. The hub answers again only if it did not stop and the stream is complete.

A hub-pulled request sends its first stage with FLAG_HUB_PULL (and FLAG_LOAD to let the hub weigh its own load).
The hub's answer carries FLAG_PULL if it wants the refinement bits. The edge then sends them, or declines with an
end frame marked FLAG_CANCELLED, which the hub does not answer. A hello frame names the connection in the hub's log.
"""

import socket
import struct
import sys
import time
from dataclasses import dataclass
from typing import NamedTuple

MAGIC = b"SPLQ"
VERSION = 5
FMT_JPEG, FMT_RAW, FMT_REFINE, FMT_REFINE_CHUNK, FMT_REFINE_END, FMT_HELLO, FMT_RESP = 3, 4, 5, 6, 7, 8, 255
FLAG_ZLIB, FLAG_STREAM, FLAG_CANCELLED, FLAG_STOP, FLAG_HUB_PULL, FLAG_LOAD, FLAG_PULL = 1, 2, 4, 8, 16, 32, 64
HEADER = struct.Struct("<4sBBBB4IfiQQHHfQ")
RESP = struct.Struct("<5iQQQQf")
MAX_PAYLOAD = 64 << 20
assert HEADER.size == 64


class FrameError(Exception):
    pass


class Response(NamedTuple):
    request_id: int
    top5: list[int]
    t_decode_ns: int
    t_suffix_ns: int
    dispersion_bytes: int = 0
    dispersion_ns: int = 0
    confidence: float = 0.0
    stop: bool = False
    pull: bool = False


@dataclass(frozen=True)
class Header:
    fmt: int
    bits: int
    shape: tuple[int, int, int, int]
    scale: float
    zero_point: int
    n_elems: int
    payload_len: int
    split_id: int = 0
    calib_id: int = 0
    request_id: int = 0
    flags: int = 0
    tau: float = 0.0

    def pack(self) -> bytes:
        return HEADER.pack(
            MAGIC, VERSION, self.fmt, self.bits, self.flags, *self.shape, self.scale,
            self.zero_point, self.n_elems, self.payload_len, self.split_id, self.calib_id,
            self.tau, self.request_id,
        )

    @classmethod
    def unpack(cls, raw: bytes) -> "Header":
        (magic, version, fmt, bits, flags, n, c, h, w, scale, zp, n_elems, plen,
         split_id, calib_id, tau, request_id) = HEADER.unpack(raw)
        if magic != MAGIC:
            raise FrameError(f"bad magic {magic!r}")
        if version != VERSION:
            raise FrameError(f"unsupported version {version}")
        if plen > MAX_PAYLOAD:
            raise FrameError(f"payload_len {plen} exceeds limit")
        return cls(fmt, bits, (n, c, h, w), scale, zp, n_elems, plen, split_id, calib_id,
                   request_id, flags, tau)


def configure(sock: socket.socket) -> socket.socket:
    if sock.family in (socket.AF_INET, socket.AF_INET6):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


TCP_INFO = getattr(socket, "TCP_INFO", 11)  # Linux
TCP_INFO_NULL = dict(tcp_rtt_us=None, tcp_rto_us=None, tcp_total_retrans=None, tcp_total_rto=None)


def parse_tcp_info(buf: bytes) -> dict:
    """Fields of the kernel's struct tcp_info: rto at byte 8, rtt at 68, total_retrans at 100, and total_rto at 240
    (kernel 6.7 and later, else None)."""
    u32 = lambda off: struct.unpack_from("<I", buf, off)[0]
    return dict(tcp_rtt_us=u32(68), tcp_rto_us=u32(8), tcp_total_retrans=u32(100),
                tcp_total_rto=u32(240) if len(buf) >= 244 else None)


def tcp_info(sock) -> dict:
    """TCP_INFO of a connected socket (or an asyncio transport's socket). All None off Linux or on error."""
    if sys.platform != "linux" or sock is None:
        return dict(TCP_INFO_NULL)
    try:
        return parse_tcp_info(sock.getsockopt(socket.IPPROTO_TCP, TCP_INFO, 256))
    except (OSError, struct.error, ValueError):
        return dict(TCP_INFO_NULL)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError(f"peer closed after {got}/{n} bytes")
        got += k
    return bytes(buf)


def recv_timed(sock: socket.socket, n: int) -> tuple[bytes, int, int]:
    """Like recv_exact, also returning (bytes after the first read, ns from first to last read)."""
    buf = bytearray(n)
    view = memoryview(buf)
    got = first = 0
    t_first = t_last = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        t_last = time.perf_counter_ns()
        if k == 0:
            raise ConnectionError(f"peer closed after {got}/{n} bytes")
        if got == 0:
            first, t_first = k, t_last
        got += k
    return bytes(buf), n - first, t_last - t_first


def send_frame(sock: socket.socket, header: Header, payload: bytes) -> None:
    if len(payload) != header.payload_len:
        raise FrameError("payload length does not match header")
    sock.sendall(header.pack() + payload)


def recv_frame(sock: socket.socket) -> tuple[Header, bytes]:
    header = Header.unpack(recv_exact(sock, HEADER.size))
    return header, recv_exact(sock, header.payload_len)


def recv_frame_timed(sock: socket.socket) -> tuple[Header, bytes, int, int]:
    header = Header.unpack(recv_exact(sock, HEADER.size))
    return (header, *recv_timed(sock, header.payload_len))


def send_response(sock: socket.socket, request_id: int, top5: list[int], t_decode_ns: int,
                  t_suffix_ns: int, dispersion_bytes: int = 0, dispersion_ns: int = 0,
                  confidence: float = 0.0, stop: bool = False, pull: bool = False) -> None:
    sock.sendall(response_bytes(request_id, top5, t_decode_ns, t_suffix_ns, dispersion_bytes, dispersion_ns, confidence, stop, pull))


def response_bytes(request_id: int, top5: list[int], t_decode_ns: int, t_suffix_ns: int, dispersion_bytes: int = 0,
                   dispersion_ns: int = 0, confidence: float = 0.0, stop: bool = False, pull: bool = False) -> bytes:
    payload = RESP.pack(*top5, t_decode_ns, t_suffix_ns, dispersion_bytes, dispersion_ns, confidence)
    flags = (FLAG_STOP if stop else 0) | (FLAG_PULL if pull else 0)
    return Header(FMT_RESP, 0, (0, 0, 0, 0), 0.0, 0, 0, len(payload), request_id=request_id, flags=flags).pack() + payload


def hello_bytes(label: str) -> bytes:
    payload = label.encode()
    return Header(FMT_HELLO, 0, (0, 0, 0, 0), 0.0, 0, 0, len(payload)).pack() + payload


def decline_bytes(request_id: int) -> bytes:
    return Header(FMT_REFINE_END, 2, (0, 0, 0, 0), 0.0, 0, 0, 0, request_id=request_id, flags=FLAG_CANCELLED).pack()


def parse_response(header: Header, payload: bytes) -> Response:
    if header.fmt != FMT_RESP:
        raise FrameError(f"expected response frame, got fmt {header.fmt}")
    *top5, t_decode_ns, t_suffix_ns, disp_bytes, disp_ns, confidence = RESP.unpack(payload)
    return Response(header.request_id, top5, t_decode_ns, t_suffix_ns, disp_bytes, disp_ns, confidence,
                    bool(header.flags & FLAG_STOP), bool(header.flags & FLAG_PULL))


def recv_response(sock: socket.socket) -> Response:
    return parse_response(*recv_frame(sock))
