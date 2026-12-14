"""Replay sensors: many paced sensors in one process, sending recorded payloads, with no model.

Each one follows the same schedule and protocol as the physical sensor (fjord.uplink): it waits for its tick, waits
the time the device took to compute that image's payload, sends it, and answers a pull with the recorded refinement
bits or declines when it is too late. One frame in flight per sensor. A missed frame, a reconnect or a sensor that
gives up affects only that sensor; the others go on.

The per-kind compute offsets are given on the command line (--offsets, {} for none), never taken from the store's
index. In a dynamics run, --active lists [duration_s, n] steps and slot s sends only while s is below the current n;
its connection stays open and its other ticks are logged with active=false.

    python -m fjord.replay --policy pull-load --n 8 --rep 0 --slots 1,2,3,4,5,6,7 --store data/payloads --offsets '{}' \
        --out replay.jsonl
"""

import asyncio
import errno
import json
import sys
import traceback
from pathlib import Path

from fjord import adaptive, layout, loadctl, wire
from fjord.record import Store
from fjord.uplink import (LINK_ERRORS, MISSED, POLICIES, NodeSampler, LineLog, no_gc_pauses, Probe, activation_header, base_fields, choose_kind,
                          failed, frame_record, link_error, opt, parser, ports, schedule, timeline)

CONNECT_S = 60.0  # how long to wait for the hub to come up


class PortInUse(OSError):
    pass


def first_header(store: Store, i: int, kind: str, rid: int, policy: str, tau: float) -> wire.Header:
    im, meta = store.images[i], store.index
    k = im["kinds"][kind]
    if kind.startswith("jpeg"):
        w, h = im["size"]
        return wire.Header(wire.FMT_JPEG, 8, (1, 3, h, w), 1.0, 0, 3 * w * h, k["length"], request_id=rid)
    return activation_header(kind, im["shape"], k["scale"], im["n_elems"], k["length"], tuple(meta["wire_ids"]), rid, policy, tau)


async def read_response(reader: asyncio.StreamReader) -> wire.Response:
    hdr = wire.Header.unpack(await reader.readexactly(wire.HEADER.size))
    return wire.parse_response(hdr, await reader.readexactly(hdr.payload_len))


async def open_link(host: str, port: int, sport: int | None, label: str, timeout_s: float):
    """(reader, writer) with the hello sent. Binds sport (no SO_REUSEADDR); a port in use fails at once."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while True:
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port, local_addr=("0.0.0.0", sport) if sport is not None else None),
                max(0.1, deadline - loop.time()))
            break
        except OSError as e:
            if e.errno == errno.EADDRINUSE:
                raise PortInUse(e.errno, f"source port {sport} is already in use") from e
            if loop.time() > deadline:
                raise
            await asyncio.sleep(0.5)
    wire.configure(writer.get_extra_info("socket"))
    writer.write(wire.hello_bytes(label))
    return reader, writer


class Conn:
    """One replay sensor's connection: the main source port, then one reconnect from the alternate port."""

    def __init__(self, args, slot: int):
        self.args, self.label = args, f"{args.run_id}/s{slot}/replay"
        self.sport, self.sport_alt = ports(args, slot)
        self.reader = self.writer = None
        self.reconnected = False

    async def open(self) -> None:
        self.reader, self.writer = await open_link(self.args.host, self.args.port, self.sport, self.label, CONNECT_S)

    @property
    def sock(self):
        return self.writer.get_extra_info("socket") if self.writer else None

    @property
    def local_port(self) -> int | None:
        return self.writer.get_extra_info("sockname")[1] if self.writer else None

    async def reconnect(self) -> bool:
        self.close()
        if self.reconnected:
            return False
        self.reconnected = True
        try:
            self.reader, self.writer = await open_link(self.args.host, self.args.port, self.sport_alt, self.label,
                                                       self.args.timeout_s)
            return True
        except OSError as e:
            print(f"replay: {self.label} reconnect failed: {e}", file=sys.stderr, flush=True)
            return False

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
        self.reader = self.writer = None


async def sensor(args, store: Store, slot: int, t0: float, t0_wall: float, err_ms: float | None, write, conn: Conn,
                 sampler: NodeSampler) -> None:
    loop = asyncio.get_running_loop()
    p = POLICIES[args.policy]
    theta = opt(args, "theta_ms", 420.0)
    steps = opt(args, "active")
    base = base_fields(args, slot, False)
    probe = Probe()
    free_at, gave_up = 0.0, False
    last: adaptive.Last | None = None
    ticks = schedule(args.seed, args.rep, slot, len(store.images), args.blocks, args.block_s, args.gap_s, args.ticks,
                     args.period_s, opt(args, "copy", 0))
    done = 0
    try:
        for rid, t in enumerate(ticks):
            im = store.images[t.image]
            due = t0 + t.t_s
            kind = choose_kind(p, last, theta, im["kinds"]["int4"]["length"] if "int4" in im["kinds"] else adaptive.INT4_MEAN_BYTES)
            common = dict(sample_id=im["sample_id"], label=im["label"], kind_sent=kind, wall_due=t0_wall + t.t_s,
                          t0_conv_err_ms=err_ms, **sampler.state)
            if steps and slot >= layout.active_slots(steps, t.t_s):
                await asyncio.sleep(max(0.0, due - loop.time()))
                rec = frame_record(base, t, im["image"], active=False, sport=conn.local_port, **common, **probe.idle())
            elif gave_up:
                rec = frame_record(base, t, im["image"], **MISSED, error="gave_up", sport=conn.local_port, **common, **probe.idle())
            elif free_at > due:
                rec = frame_record(base, t, im["image"], dropped=True, sport=conn.local_port, **common, **probe.idle())
                last = failed(last)
            else:
                await asyncio.sleep(max(0.0, due - loop.time()))
                start = loop.time()
                compute_ms = store.compute_ms(t.image, kind)
                rec = frame_record(base, t, im["image"], tick_late_ms=(start - due) * 1e3, t_compute_ms=compute_ms,
                                   sport=conn.local_port, **common)
                await asyncio.sleep(max(0.0, due + compute_ms / 1e3 - loop.time()))  # counted from the tick, like the device
                probe.before(conn.sock)
                try:
                    payload = store.payload(t.image, kind)
                    t_send = loop.time()
                    conn.writer.write(first_header(store, t.image, kind, rid, args.policy, args.tau).pack() + payload)
                    r = await asyncio.wait_for(read_response(conn.reader), args.timeout_s)
                    now = loop.time()
                    if r.request_id != rid:
                        raise wire.FrameError(f"reply for request {r.request_id}, expected {rid}")
                    rec.update(t_first_ms=(now - due) * 1e3, confidence_first=r.confidence, pred_first=r.top5[0],
                               pred_final=r.top5[0], payload_bytes=len(payload), pulled=r.pull)
                    if r.pull:
                        if p.get("load") and loadctl.declines((now - due) * 1e3, args.veto_ms):
                            conn.writer.write(wire.decline_bytes(rid))
                            rec["declined"] = True
                        else:
                            await asyncio.sleep(store.compute_ms(t.image, "refine") / 1e3)
                            bits = store.payload(t.image, "refine")
                            k = im["kinds"]["refine"]
                            conn.writer.write(activation_header("refine", im["shape"], k["scale"], im["n_elems"], len(bits),
                                                                tuple(store.index["wire_ids"]), rid).pack() + bits)
                            r2 = await asyncio.wait_for(read_response(conn.reader), args.timeout_s)
                            rec.update(t_refined_ms=(loop.time() - due) * 1e3, pred_final=r2.top5[0],
                                       payload_bytes=len(payload) + len(bits))
                    last = adaptive.Last(rec["t_first_ms"], (now - t_send) * 1e3, len(payload))
                    rec.update(probe.after(conn.sock))
                except LINK_ERRORS as e:
                    rec.update(MISSED, error=link_error(e), **probe.after(conn.sock))
                    last = failed(last)
                    gave_up = not await conn.reconnect()
                free_at = loop.time()
            write(rec)
            done = rid + 1
            sampler.after(t, t.tick == args.ticks - 1)
    except Exception:  # never let one sensor take the others down: log and give up on its remaining ticks
        print(f"replay: sensor {slot} failed:\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        for t in ticks[done:]:
            im = store.images[t.image]
            write(frame_record(base, t, im["image"], **MISSED, error="gave_up", sport=None, sample_id=im["sample_id"],
                               label=im["label"], kind_sent=p["kind"] if p["kind"] != "adaptive" else "int2-mse",
                               wall_due=t0_wall + t.t_s, t0_conv_err_ms=err_ms, **sampler.state, **probe.idle()))
    finally:
        conn.close()


async def run(args, store: Store) -> list[dict]:
    loop = asyncio.get_running_loop()
    if getattr(args, "offsets", None) is not None:
        store.offset = dict(args.offsets)
    conns = {s: Conn(args, s) for s in args.slots}
    try:
        await asyncio.gather(*(c.open() for c in conns.values()))  # every port bound before the run starts
    except OSError:
        for c in conns.values():
            c.close()
        raise
    t0, t0_wall, err_ms = timeline(args, mono=loop.time)
    sampler = NodeSampler(args.gap_s == 0, loop.time, background=True)
    records = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with LineLog(args.out) as log, no_gc_pauses():
        def write(rec: dict) -> None:
            records.append(rec)
            log.write(json.dumps(rec) + "\n")

        await asyncio.gather(*(sensor(args, store, s, t0, t0_wall, err_ms, write, conns[s], sampler) for s in args.slots),
                             return_exceptions=True)
    return records


def main() -> None:
    ap = parser()
    ap.add_argument("--slots", type=lambda s: [int(x) for x in s.split(",") if x], required=True)
    ap.add_argument("--store", type=Path, default=Path("data/payloads"))
    ap.add_argument("--offsets", type=json.loads, required=True,
                    help='per-kind compute offsets in ms, as JSON ({} for none); the store\'s own offsets are ignored')
    ap.add_argument("--active", type=json.loads, default=None, help="dynamics: JSON [[duration_s, n], ...]")
    args = ap.parse_args()
    try:
        records = asyncio.run(run(args, Store(args.store, offsets=args.offsets)))
    except PortInUse as e:
        sys.exit(f"replay: {e}")
    print(f"{args.policy}: {len(args.slots)} replay sensors, {len(records)} ticks, {sum(r['dropped'] for r in records)} dropped, "
          f"{sum(r['missed'] for r in records)} missed")


if __name__ == "__main__":
    main()
