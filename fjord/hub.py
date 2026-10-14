"""Hub node: receive encoded activations, decode, run the suffix, reply with top-5."""

import argparse
import socket
import time

import torch

from fjord import codec, wire
from fjord.model import ACT_SHAPES, SPLIT_IDS, load_part


def serve_connection(conn: socket.socket, suffix: torch.nn.Module, split_id: int) -> int:
    served = 0
    while True:
        try:
            hdr, payload = wire.recv_frame(conn)
        except ConnectionError:
            return served
        if hdr.split_id != split_id:
            raise wire.FrameError(f"edge split_id {hdr.split_id} != hub split_id {split_id}")
        t0 = time.perf_counter_ns()
        a = codec.decode(hdr.fmt, hdr.bits, hdr.scale, hdr.n_elems, payload).reshape(hdr.shape)
        t1 = time.perf_counter_ns()
        with torch.inference_mode():
            logits = suffix(torch.from_numpy(a))
        top5 = logits[0].topk(5).indices.tolist()
        t2 = time.perf_counter_ns()
        wire.send_response(conn, hdr.request_id, top5, t1 - t0, t2 - t1)
        served += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--split", default="layer2")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    suffix = load_part(args.split, "suffix")
    with torch.inference_mode():  # warm up kernels before the first timed request
        suffix(torch.zeros(ACT_SHAPES[args.split]))

    with socket.create_server((args.host, args.port)) as srv:
        print(f"hub: split={args.split} listening on {args.host}:{args.port}", flush=True)
        while True:
            conn, addr = srv.accept()
            with wire.configure(conn):
                n = serve_connection(conn, suffix, SPLIT_IDS[args.split])
            print(f"hub: {addr} disconnected after {n} requests", flush=True)


if __name__ == "__main__":
    main()
