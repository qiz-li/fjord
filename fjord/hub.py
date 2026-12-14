"""Hub node: receive encoded activations or input images, run the rest of the model, reply with top-5.

Two servers. serve_connection handles one edge at a time, including streamed refinement. SharedHub (--shared)
serves many edges at once: one thread reads every socket, one thread runs the model on complete requests in the
order they finished arriving, and the hub decides whether to ask for refinement bits (see fjord.loadctl).
"""

import argparse
import io
import json
import os
import queue
import resource
import selectors
import socket
import sys
import threading
import time
import zlib

import numpy as np
import torch
from PIL import Image

from fjord import codec, data, loadctl, wire
from fjord.model import ACT_SHAPES, SPLIT_IDS, load_full, load_part


def peak_rss_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1 << 20) if sys.platform == "darwin" else rss / (1 << 10)


def decode_input(hdr: wire.Header, payload: bytes) -> torch.Tensor:
    if hdr.fmt == wire.FMT_JPEG:
        im = Image.open(io.BytesIO(payload)).convert("RGB")
    else:
        _, c, h, w = hdr.shape
        im = Image.fromarray(np.frombuffer(payload, dtype=np.uint8).reshape(h, w, c), "RGB")
    return data.normalize(im).unsqueeze(0)


def read_stream(conn: socket.socket, counters: dict) -> tuple[bytes, bool]:
    """Read refinement chunks up to the end frame. Returns the bytes and whether the edge stopped early."""
    chunks = []
    while True:
        hdr, payload = wire.recv_frame(conn)
        counters["bytes_in"] += wire.HEADER.size + len(payload)
        if hdr.fmt == wire.FMT_REFINE_END:
            return b"".join(chunks), bool(hdr.flags & wire.FLAG_CANCELLED)
        if hdr.fmt != wire.FMT_REFINE_CHUNK:
            raise wire.FrameError(f"expected a refinement chunk, got fmt {hdr.fmt}")
        chunks.append(payload)


def serve_connection(conn: socket.socket, suffix: torch.nn.Module, split: str, counters: dict | None = None) -> int:
    counters = {"bytes_in": 0} if counters is None else counters
    split_id = SPLIT_IDS[split]
    full = None  # loaded on the first input-offload request; split runs never pay for it
    first_stage = None  # the last INT2 frame, kept in case refinement bits follow it
    served = 0
    while True:
        try:
            hdr, payload, disp_bytes, disp_ns = wire.recv_frame_timed(conn)
        except ConnectionError:
            return served
        counters["bytes_in"] += wire.HEADER.size + hdr.payload_len
        t0 = time.perf_counter_ns()
        if hdr.flags & wire.FLAG_ZLIB:
            payload = codec.decompress(payload)
        if hdr.fmt in (wire.FMT_JPEG, wire.FMT_RAW):
            x = decode_input(hdr, payload)
            if full is None:
                full = load_full(split)
                t0 = time.perf_counter_ns()
                x = decode_input(hdr, payload)
            t1 = time.perf_counter_ns()
            with torch.inference_mode():
                logits = full(x)
        else:
            if hdr.split_id != split_id:
                raise wire.FrameError(f"edge split_id {hdr.split_id} != hub split_id {split_id}")
            if hdr.fmt == wire.FMT_REFINE:
                if first_stage is None or first_stage[0].request_id != hdr.request_id:
                    raise wire.FrameError(f"refinement for request {hdr.request_id} has no first stage")
                q1 = codec.unpack(np.frombuffer(first_stage[1], dtype=np.uint8), hdr.n_elems, 2)
                q2 = codec.unpack(np.frombuffer(payload, dtype=np.uint8), hdr.n_elems, 2)
                a = codec.refine_reconstruct(q1, q2, hdr.scale).reshape(hdr.shape)
            else:
                a = codec.decode(hdr.fmt, hdr.bits, hdr.scale, hdr.n_elems, payload).reshape(hdr.shape)
                first_stage = (hdr, payload) if hdr.fmt == codec.FMT_AFFINE_U and hdr.bits == 2 else None
            t1 = time.perf_counter_ns()
            with torch.inference_mode():
                logits = suffix(torch.from_numpy(a))
        top5 = logits[0].topk(5).indices.tolist()
        confidence = logits[0].softmax(0).max().item()
        t2 = time.perf_counter_ns()
        streaming = bool(hdr.flags & wire.FLAG_STREAM)
        stop = streaming and confidence >= hdr.tau
        wire.send_response(conn, hdr.request_id, top5, t1 - t0, t2 - t1, disp_bytes, disp_ns, confidence, stop)
        served += 1
        if streaming:
            bits, cancelled = read_stream(conn, counters)
            if stop or cancelled:
                continue
            t0 = time.perf_counter_ns()
            q1 = codec.unpack(np.frombuffer(payload, dtype=np.uint8), hdr.n_elems, 2)
            q2 = codec.unpack(np.frombuffer(codec.decompress(bits), dtype=np.uint8), hdr.n_elems, 2)
            a = codec.refine_reconstruct(q1, q2, hdr.scale).reshape(hdr.shape)
            t1 = time.perf_counter_ns()
            with torch.inference_mode():
                logits = suffix(torch.from_numpy(a))
            top5 = logits[0].topk(5).indices.tolist()
            confidence = logits[0].softmax(0).max().item()
            wire.send_response(conn, hdr.request_id, top5, t1 - t0, time.perf_counter_ns() - t1, 0, 0, confidence)


class Conn:
    def __init__(self, sock: socket.socket, peer: str):
        self.sock, self.peer, self.label = sock, peer, ""
        self.buf = bytearray()
        self.hdr: wire.Header | None = None
        self.t_first = self.first_len = 0  # when this frame's first bytes came, and how many
        self.first_stage: tuple[wire.Header, bytes] | None = None
        self.closed = False
        self.by_hub = False  # the hub ended it (protocol error, failed send, stop), not the edge
        self.served = self.bytes_in = 0


class SharedHub:
    """Many connections, one model. Times in the log are perf_counter_ns on this machine, plus wall-clock time.

    Log events: start (once per serve), open (on each hello), request, decline, close (by_hub true when the hub
    closed it)."""

    def __init__(self, suffix, split: str, full=None, log=None, monitor: loadctl.Monitor | None = None):
        self.suffix, self.split, self.split_id = suffix, split, SPLIT_IDS[split]
        self.full = full  # loaded on the first input-offload request when not given
        self.log = log
        self.monitor = monitor or loadctl.Monitor()
        self.lock = threading.Lock()  # guards the monitor and the log
        self.requests: queue.Queue = queue.Queue()
        self.in_system = 0
        self.sel = selectors.DefaultSelector()
        self.stop = threading.Event()
        self.conns: set[Conn] = set()

    # --- reading thread -------------------------------------------------------------------------
    def add(self, sock: socket.socket, peer: str = "") -> Conn:
        sock.setblocking(False)
        c = Conn(wire.configure(sock), peer)
        self.conns.add(c)
        self.sel.register(sock, selectors.EVENT_READ, c)
        return c

    def serve(self, listener: socket.socket | None = None) -> None:
        if listener is not None:
            listener.setblocking(False)
            self.sel.register(listener, selectors.EVENT_READ, None)
        with self.lock:
            self.write(dict(event="start", pid=os.getpid(), wall=time.time()))
        worker = threading.Thread(target=self.work, daemon=True)
        worker.start()
        try:
            while not self.stop.is_set():
                for key, _ in self.sel.select(timeout=0.05):
                    if key.data is None:
                        try:
                            sock, addr = listener.accept()
                        except OSError:
                            continue
                        self.add(sock, f"{addr[0]}:{addr[1]}" if isinstance(addr, tuple) else str(addr))
                    else:
                        self.read(key.data)
        finally:
            self.requests.put(None)
            worker.join(timeout=5)
            for c in list(self.conns):
                c.by_hub = True
                self.close(c)
            if listener is not None:
                self.sel.unregister(listener)

    def close(self, c: Conn) -> None:
        if c.closed:
            return
        c.closed = True
        self.conns.discard(c)
        try:
            self.sel.unregister(c.sock)
        except (KeyError, ValueError):
            pass
        c.sock.close()
        with self.lock:
            self.monitor.remove(c, time.perf_counter_ns() / 1e9)
            self.write(dict(event="close", label=c.label, peer=c.peer, served=c.served, bytes_in=c.bytes_in, by_hub=c.by_hub,
                            t_ns=time.perf_counter_ns(), wall=time.time()))

    def read(self, c: Conn) -> None:
        try:
            chunk = c.sock.recv(1 << 16)
        except BlockingIOError:
            return
        except OSError:
            chunk = b""
        now = time.perf_counter_ns()
        if not chunk:
            self.close(c)
            return
        if not c.buf and c.hdr is None:  # a new frame starts
            c.t_first, c.first_len = now, len(chunk)
            with self.lock:
                self.monitor.set(c, loadctl.ARRIVING, now / 1e9)
        c.buf += chunk
        c.bytes_in += len(chunk)
        try:
            while True:
                if c.hdr is None:
                    if len(c.buf) < wire.HEADER.size:
                        break
                    c.hdr = wire.Header.unpack(bytes(c.buf[:wire.HEADER.size]))
                    del c.buf[:wire.HEADER.size]
                if len(c.buf) < c.hdr.payload_len:
                    break
                hdr, c.hdr = c.hdr, None
                payload = bytes(c.buf[:hdr.payload_len])
                del c.buf[:hdr.payload_len]
                size = wire.HEADER.size + hdr.payload_len
                self.frame(c, hdr, payload, c.t_first, now, max(0, size - c.first_len))
                c.t_first, c.first_len = now, len(c.buf)  # whatever is left belongs to the next frame
        except wire.FrameError as e:
            print(f"hub: dropping {c.label or c.peer}: {e}", flush=True)
            c.by_hub = True
            self.close(c)

    def frame(self, c: Conn, hdr: wire.Header, payload: bytes, t_first: int, t_last: int, late_bytes: int) -> None:
        """A complete frame has arrived. Runs on the reading thread, so it only files it."""
        if hdr.fmt == wire.FMT_HELLO:
            c.label = payload.decode(errors="replace")
            state = loadctl.IDLE
            with self.lock:
                self.write(dict(event="open", label=c.label, peer=c.peer, t_ns=t_last, wall=time.time()))
        elif hdr.fmt == wire.FMT_REFINE_END and hdr.flags & wire.FLAG_CANCELLED:
            c.first_stage = None  # the edge declined a pull
            state = loadctl.IDLE
        elif hdr.fmt in (wire.FMT_REFINE_CHUNK, wire.FMT_REFINE_END, wire.FMT_RESP) or hdr.flags & wire.FLAG_STREAM:
            raise wire.FrameError(f"fmt {hdr.fmt} flags {hdr.flags} is not served on a shared hub")
        else:
            state = loadctl.QUEUED
        with self.lock:
            self.monitor.set(c, state, t_last / 1e9)
            if state == loadctl.IDLE:
                if hdr.fmt == wire.FMT_REFINE_END:
                    self.write(dict(event="decline", label=c.label, request_id=hdr.request_id, t_ns=t_last, wall=time.time()))
                return
            self.in_system += 1
            waiting = self.in_system
        self.requests.put((c, hdr, payload, t_first, t_last, late_bytes, waiting))

    # --- model thread ---------------------------------------------------------------------------
    def compute(self, c: Conn, hdr: wire.Header, payload: bytes) -> tuple[torch.Tensor, int]:
        """Logits and when decoding ended. Mirrors serve_connection for everything but streams."""
        if hdr.flags & wire.FLAG_ZLIB:
            payload = codec.decompress(payload)
        if hdr.fmt in (wire.FMT_JPEG, wire.FMT_RAW):
            if self.full is None:
                self.full = load_full(self.split)
            x = decode_input(hdr, payload)
            t1 = time.perf_counter_ns()
            with torch.inference_mode():
                return self.full(x), t1
        if hdr.split_id != self.split_id:
            raise wire.FrameError(f"edge split_id {hdr.split_id} != hub split_id {self.split_id}")
        if hdr.fmt == wire.FMT_REFINE:
            if c.first_stage is None or c.first_stage[0].request_id != hdr.request_id:
                raise wire.FrameError(f"refinement for request {hdr.request_id} has no first stage")
            q1 = codec.unpack(np.frombuffer(c.first_stage[1], dtype=np.uint8), hdr.n_elems, 2)
            q2 = codec.unpack(np.frombuffer(payload, dtype=np.uint8), hdr.n_elems, 2)
            a = codec.refine_reconstruct(q1, q2, hdr.scale).reshape(hdr.shape)
            c.first_stage = None
        else:
            a = codec.decode(hdr.fmt, hdr.bits, hdr.scale, hdr.n_elems, payload).reshape(hdr.shape)
            c.first_stage = (hdr, payload) if hdr.fmt == codec.FMT_AFFINE_U and hdr.bits == 2 else None
        t1 = time.perf_counter_ns()
        with torch.inference_mode():
            return self.suffix(torch.from_numpy(a)), t1

    def work(self) -> None:
        while True:
            item = self.requests.get()
            if item is None:
                return
            c, hdr, payload, t_first, t_last, late_bytes, waiting = item
            t0 = time.perf_counter_ns()
            try:
                if c.closed:
                    raise ConnectionError("closed while waiting")
                logits, t1 = self.compute(c, hdr, payload)
            except (wire.FrameError, ValueError, zlib.error, ConnectionError, OSError) as e:
                with self.lock:
                    self.in_system -= 1
                    self.monitor.set(c, loadctl.IDLE, time.perf_counter_ns() / 1e9)
                if not c.closed:
                    print(f"hub: dropping {c.label or c.peer}: {e}", flush=True)
                    self.stop_reading(c)
                continue
            top5 = logits[0].topk(5).indices.tolist()
            confidence = logits[0].softmax(0).max().item()
            t2 = time.perf_counter_ns()
            asks = bool(hdr.flags & wire.FLAG_HUB_PULL) and c.first_stage is not None
            with self.lock:
                self.in_system -= 1
                if asks:
                    pull, tau, average = self.monitor.decide(confidence, hdr.tau, t2 / 1e9, bool(hdr.flags & wire.FLAG_LOAD))
                else:
                    pull, tau, average = False, None, self.monitor.advance(t2 / 1e9)
                self.monitor.set(c, loadctl.PULLED if pull else loadctl.IDLE, t2 / 1e9)
            sent = self.send(c, wire.response_bytes(hdr.request_id, top5, t1 - t0, t2 - t1, late_bytes, t_last - t_first,
                                                    confidence, pull=pull))
            t3 = time.perf_counter_ns()
            c.served += 1
            if not sent and not c.closed:
                self.stop_reading(c)
            with self.lock:
                self.write(dict(event="request", label=c.label, peer=c.peer, request_id=hdr.request_id, fmt=hdr.fmt, bits=hdr.bits,
                                refinement=hdr.fmt == wire.FMT_REFINE, bytes=wire.HEADER.size + hdr.payload_len, late_bytes=late_bytes,
                                t_first_ns=t_first, t_last_ns=t_last, t_dequeue_ns=t0, t_decoded_ns=t1, t_done_ns=t2, t_reply_ns=t3,
                                in_system=waiting, load_average=average, threshold=tau, asked=asks,
                                controlled=bool(hdr.flags & wire.FLAG_LOAD), pull=pull, confidence=confidence, top1=top5[0],
                                sent=sent, wall=time.time()))

    def stop_reading(self, c: Conn) -> None:
        """Called from the model thread: make the reading thread see the connection end."""
        c.by_hub = True
        try:
            c.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def send(self, c: Conn, data: bytes) -> bool:
        view = memoryview(data)
        try:
            while len(view):
                try:
                    view = view[c.sock.send(view):]
                except BlockingIOError:
                    # the socket is non-blocking; wait until it takes more
                    with selectors.DefaultSelector() as s:
                        s.register(c.sock, selectors.EVENT_WRITE)
                        s.select(timeout=1.0)
            return True
        except (OSError, ValueError):
            return False

    def write(self, record: dict) -> None:
        if self.log is not None:
            self.log.write(json.dumps(record) + "\n")
            self.log.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--split", default="layer2")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--shared", action="store_true", help="serve many edges at once, with one model queue")
    ap.add_argument("--log", default=None, help="shared: append one JSON line per request here")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    suffix = load_part(args.split, "suffix")
    with torch.inference_mode():  # warm up kernels before the first timed request
        suffix(torch.zeros(ACT_SHAPES[args.split]))

    if args.shared:
        sys.setswitchinterval(0.0005)  # keep the reading thread's timestamps close to the arrivals
        log = open(args.log, "a") if args.log else None
        with socket.create_server((args.host, args.port), backlog=128) as srv:
            print(f"hub: shared, split={args.split} listening on {args.host}:{args.port}", flush=True)
            try:
                SharedHub(suffix, args.split, log=log).serve(srv)
            except KeyboardInterrupt:
                pass
        return

    with socket.create_server((args.host, args.port)) as srv:
        print(f"hub: split={args.split} listening on {args.host}:{args.port}", flush=True)
        while True:
            conn, addr = srv.accept()
            with wire.configure(conn):
                counters = {"bytes_in": 0}
                n = serve_connection(conn, suffix, args.split, counters)
            print(f"hub: {addr} disconnected after {n} requests, {counters['bytes_in']} bytes in "
                  f"(peak RSS {peak_rss_mib():.0f} MiB)", flush=True)


if __name__ == "__main__":
    main()
