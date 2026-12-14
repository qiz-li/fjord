"""The hub and edge running the two-stage exchange over a real socket, with a stub model."""
import socket
import threading

import numpy as np
import pytest
import torch

from fjord import codec, controller, edge, hub, wire
from fjord.model import ACT_SHAPES


class Node(edge.Node):
    def __init__(self):
        self.split, self.calib, self.prog_calib = "layer2", "mse", "p99.9"
        self.clips, self.prog_clip = {}, 2.1
        self._prefix, self._full = lambda x: x, None


def suffix(conf):
    """Reports a fixed top-1 confidence: class 0 gets conf and the other 5 classes share the rest."""
    def f(a):
        logits = torch.full((1, 6), float(np.log((1 - conf) / 5)))
        logits[0, 0] = float(np.log(conf))
        return logits
    return f


def run(conf, tau, deadline=None):
    a, b = socket.socketpair()
    t = threading.Thread(target=hub.serve_connection, args=(b, suffix(conf), "layer2"))
    t.start()
    x = torch.from_numpy(np.maximum(np.random.default_rng(0).laplace(0, .6, ACT_SHAPES["layer2"]), 0).astype(np.float32))
    try:
        return Node().progressive(a, x, 3, tau, deadline, controller.Estimator())
    finally:
        a.close()
        t.join(timeout=5)
        b.close()


def test_confident_first_stage_stops():
    m = run(0.9, 0.6)
    assert m["stages"] == 1 and m["confidence_first"] == pytest.approx(0.9, abs=1e-3)
    assert m["payload_bytes"] == codec.packed_len(100352, 2)
    assert m["t_e2e_ns"] == m["t_first_ns"]


def test_unsure_first_stage_refines_with_only_the_extra_bits():
    m = run(0.3, 0.6)
    assert m["stages"] == 2
    assert m["payload_bytes"] == 2 * codec.packed_len(100352, 2)
    assert m["t_e2e_ns"] > m["t_first_ns"]


def test_deadline_skips_refinement_that_cannot_fit():
    m = run(0.3, 0.6, deadline=0.0)
    assert m["stages"] == 1 and m["skipped_for_deadline"]


def test_refinement_without_first_stage_is_rejected():
    a, b = socket.socketpair()
    hdr = wire.Header(wire.FMT_REFINE, 2, ACT_SHAPES["layer2"], 0.7, 0, 4, 1, split_id=1, request_id=9)
    with a, b:
        wire.send_frame(a, hdr, b"\x00")
        with pytest.raises(wire.FrameError):
            hub.serve_connection(b, suffix(0.5), "layer2")


def exchange(conf, tau, method, **kw):
    a, b = socket.socketpair()
    counters = {"bytes_in": 0}
    t = threading.Thread(target=hub.serve_connection, args=(b, suffix(conf), "layer2", counters))
    t.start()
    x = torch.from_numpy(np.maximum(np.random.default_rng(0).laplace(0, .6, ACT_SHAPES["layer2"]), 0).astype(np.float32))
    try:
        return method(Node(), a, x, tau, **kw), counters
    finally:
        a.close()
        t.join(timeout=5)
        b.close()


def pull(node, sock, x, tau):
    return node.progressive(sock, x, 3, tau, None, controller.Estimator(), zipped=True)


def stream(node, sock, x, tau, **kw):
    return node.streamed(sock, x, 3, tau, **kw)


def test_compressed_pull_sends_fewer_bytes_and_still_refines():
    m, _ = exchange(0.3, 0.6, pull)
    assert m["stages"] == 2 and m["payload_bytes"] < 2 * codec.packed_len(100352, 2)


def test_stream_refines_when_the_hub_is_unsure():
    m, counters = exchange(0.3, 0.6, stream)
    assert m["stages"] == 2 and not m["cancelled"]
    assert m["refine_bytes_sent"] == m["refine_bytes_total"]
    assert m["t_e2e_ns"] > m["t_first_ns"]
    assert counters["bytes_in"] == m["wire_bytes"]


def test_stream_stops_when_the_hub_is_sure():
    m, counters = exchange(0.9, 0.6, stream)
    assert m["stages"] == 1 and m["t_e2e_ns"] == m["t_first_ns"]
    assert m["refine_bytes_sent"] <= m["refine_bytes_total"]
    assert counters["bytes_in"] == m["wire_bytes"]


@pytest.mark.parametrize("chunk", [64, 1000, 4096, 1 << 20])
def test_hub_byte_count_matches_edge_at_any_chunk_size(chunk):
    for conf in (0.3, 0.9):
        m, counters = exchange(conf, 0.6, stream, chunk_bytes=chunk)
        assert counters["bytes_in"] == m["wire_bytes"]


def test_stop_arriving_partway_cancels_the_rest():
    a, b = socket.socketpair()
    a.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 2048)
    x = torch.from_numpy(np.maximum(np.random.default_rng(0).laplace(0, .6, ACT_SHAPES["layer2"]), 0).astype(np.float32))
    result = {}
    t = threading.Thread(target=lambda: result.update(Node().streamed(a, x, 3, 0.6, chunk_bytes=256)))
    t.start()
    hdr, payload = wire.recv_frame(b)
    assert hdr.flags & wire.FLAG_STREAM and hdr.tau == pytest.approx(0.6)
    # Read one chunk, then answer "stop" while most of the stream has not been sent.
    chunk_hdr, _ = wire.recv_frame(b)
    assert chunk_hdr.fmt == wire.FMT_REFINE_CHUNK
    wire.send_response(b, 3, [1, 2, 3, 4, 5], 0, 0, 0, 0, 0.9, stop=True)
    bits, cancelled = hub.read_stream(b, {"bytes_in": 0})
    t.join(timeout=5)
    a.close()
    b.close()
    assert cancelled and result["cancelled"]
    assert result["refine_bytes_sent"] < result["refine_bytes_total"]
    assert result["stages"] == 1


def test_stream_answer_matches_pull_answer():
    seen = {}
    def recording(name):
        def f(a):
            seen.setdefault(name, []).append(a.clone())
            return suffix(0.3)(a)
        return f
    x = torch.from_numpy(np.maximum(np.random.default_rng(1).laplace(0, .6, ACT_SHAPES["layer2"]), 0).astype(np.float32))
    for name, call in (("pull", lambda n, s: n.progressive(s, x, 3, 0.6, None, controller.Estimator(), zipped=True)),
                       ("stream", lambda n, s: n.streamed(s, x, 3, 0.6)),
                       ("raw", lambda n, s: n.progressive(s, x, 3, 0.6, None, controller.Estimator()))):
        a, b = socket.socketpair()
        t = threading.Thread(target=hub.serve_connection, args=(b, recording(name), "layer2"))
        t.start()
        call(Node(), a)
        a.close()
        t.join(timeout=5)
        b.close()
    for name in ("pull", "stream"):
        assert len(seen[name]) == 2
        for got, want in zip(seen[name], seen["raw"]):
            assert torch.equal(got, want)
