"""Framed TCP messages: a fixed 64-byte little-endian header followed by a payload.

Header layout (offset, size, field):
     0  4  magic "SPLQ"
     4  1  version
     5  1  fmt         (0 fp32, 1 fp16, 2 affine-uint, 255 response)
     6  1  bits        (32/16/8/4/2)
     7  1  flags       (reserved)
     8 16  shape       u32[4] (N, C, H, W)
    24  4  scale       f32
    28  4  zero_point  i32
    32  8  n_elems     u64
    40  8  payload_len u64
    48  2  split_id    u16
    50  2  calib_id    u16
    52  4  reserved
    56  8  request_id  u64

Response payload: top-5 class ids (i32[5]) + srv_t_decode_ns, srv_t_suffix_ns (u64).
The hub reports durations only, so edge and hub clocks never need syncing.
"""

import socket
import struct
from dataclasses import dataclass

MAGIC = b"SPLQ"
VERSION = 1
FMT_RESP = 255
HEADER = struct.Struct("<4sBBBB4IfiQQHH4xQ")
RESP = struct.Struct("<5iQQ")
MAX_PAYLOAD = 64 << 20
assert HEADER.size == 64


class FrameError(Exception):
    pass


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

    def pack(self) -> bytes:
        return HEADER.pack(
            MAGIC, VERSION, self.fmt, self.bits, self.flags, *self.shape, self.scale,
            self.zero_point, self.n_elems, self.payload_len, self.split_id, self.calib_id,
            self.request_id,
        )

    @classmethod
    def unpack(cls, raw: bytes) -> "Header":
        (magic, version, fmt, bits, flags, n, c, h, w, scale, zp, n_elems, plen,
         split_id, calib_id, request_id) = HEADER.unpack(raw)
        if magic != MAGIC:
            raise FrameError(f"bad magic {magic!r}")
        if version != VERSION:
            raise FrameError(f"unsupported version {version}")
        if plen > MAX_PAYLOAD:
            raise FrameError(f"payload_len {plen} exceeds limit")
        return cls(fmt, bits, (n, c, h, w), scale, zp, n_elems, plen, split_id, calib_id,
                   request_id, flags)


def configure(sock: socket.socket) -> socket.socket:
    if sock.family in (socket.AF_INET, socket.AF_INET6):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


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


def send_frame(sock: socket.socket, header: Header, payload: bytes) -> None:
    if len(payload) != header.payload_len:
        raise FrameError("payload length does not match header")
    sock.sendall(header.pack() + payload)


def recv_frame(sock: socket.socket) -> tuple[Header, bytes]:
    header = Header.unpack(recv_exact(sock, HEADER.size))
    return header, recv_exact(sock, header.payload_len)


def send_response(sock: socket.socket, request_id: int, top5: list[int],
                  t_decode_ns: int, t_suffix_ns: int) -> None:
    payload = RESP.pack(*top5, t_decode_ns, t_suffix_ns)
    send_frame(sock, Header(FMT_RESP, 0, (0, 0, 0, 0), 0.0, 0, 0, len(payload),
                            request_id=request_id), payload)


def recv_response(sock: socket.socket) -> tuple[int, list[int], int, int]:
    header, payload = recv_frame(sock)
    if header.fmt != FMT_RESP:
        raise FrameError(f"expected response frame, got fmt {header.fmt}")
    *top5, t_decode_ns, t_suffix_ns = RESP.unpack(payload)
    return header.request_id, top5, t_decode_ns, t_suffix_ns
