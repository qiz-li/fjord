"""Record what the edge would send for each image, so sensors without a model can replay it.

One pass, paced like a real run so the clock and temperature match. For each image the prefix runs once and every
payload kind is encoded from it, each timed on its own. The store is an index plus one file of bytes per kind:

    <out>/index.json   the header ids of the split and clips; images: number, label, shape, per kind {offset, length, scale, ms}; ms is the time from
                       the tick to the payload being ready (prefix + encode, or encode alone for JPEG and refinement)
    <out>/<kind>.bin

    python -m fjord.record --out data/payloads

The physical sensor's loop is a little slower than this pass for the same image (it encodes straight after the
prefix, on a cold cache). --calibrate measures that gap per kind and per device from runs of one sensor alone, writes
it to a report and prints the mean over devices; replay sensors are given those numbers explicitly (--offsets) and
the index is never rewritten:

    python -m fjord.record --out data/payloads --calibrate results/runs/uplink_calib
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fjord import codec, layout
from fjord.uplink import KINDS, encode_activation, encode_refinement, image_number, wire_ids

STALL_MS = 60.0  # a compute time this far over the median is a hiccup of the device, not of the image


class Store:
    """offsets: per-kind ms added to every compute time. When given (even {}), the offsets in the index are ignored."""

    def __init__(self, root: Path, offsets: dict[str, float] | None = None):
        self.root = Path(root)
        self.index = json.loads((self.root / "index.json").read_text())
        self.images = self.index["images"]
        self.blobs = {k: (self.root / f"{k}.bin").read_bytes() for k in KINDS if (self.root / f"{k}.bin").exists()}
        self.median = {k: float(np.median([im["kinds"][k]["ms"] for im in self.images])) for k in self.blobs}
        self.offset = dict(offsets) if offsets is not None else self.index.get("offsets", {})

    def payload(self, i: int, kind: str) -> bytes:
        k = self.images[i]["kinds"][kind]
        return self.blobs[kind][k["offset"]:k["offset"] + k["length"]]

    def compute_ms(self, i: int, kind: str) -> float:
        """The recorded time for this image, or the median where the recording caught a stall."""
        ms = self.images[i]["kinds"][kind]["ms"]
        return (ms if ms <= self.median[kind] + STALL_MS else self.median[kind]) + self.offset.get(kind, 0.0)


def offsets(store: Store, logs: list[Path], device: str | None = None) -> dict[str, float]:
    """Median gap, per payload kind, between what the physical sensor took and what was recorded for the same image.

    Uses only runs of one sensor alone (on `device`, when given), and only its compute times: nothing about how any
    policy did. The kind is the one the frame sent.
    """
    from fjord.uplink import POLICIES

    by_image = {im["image"]: i for i, im in enumerate(store.images)}
    gaps: dict[str, list[float]] = {}
    for path in logs:
        for r in map(json.loads, Path(path).read_text().splitlines()):
            if not r["real"] or r["n"] != 1 or r["dropped"] or not r["scored"] or r.get("missed") or not r.get("active", True):
                continue
            if device is not None and r.get("device") != device:
                continue
            i, kind = by_image[r["image"]], r.get("kind_sent") or POLICIES[r["policy"]]["kind"]
            if store.images[i]["kinds"][kind]["ms"] <= store.median[kind] + STALL_MS:
                gaps.setdefault(kind, []).append(r["t_compute_ms"] - store.images[i]["kinds"][kind]["ms"])
            if r.get("t_refine_encode_ms") is not None:
                gaps.setdefault("refine", []).append(r["t_refine_encode_ms"] - store.images[i]["kinds"]["refine"]["ms"])
    return {k: float(np.median(v)) for k, v in sorted(gaps.items())}


def calibrate(store: Store, logs: list[Path]) -> dict:
    """{"devices": {device: offsets}, "mean": {kind: mean over devices}} from runs of one sensor alone."""
    devices = sorted({r.get("device") for path in logs for r in map(json.loads, Path(path).read_text().splitlines())
                      if r.get("real") and r.get("n") == 1} - {None})
    per = {d: offsets(store, logs, d) for d in devices} if devices else {"all": offsets(store, logs)}
    kinds = sorted({k for o in per.values() for k in o})
    mean = {k: float(np.mean([o[k] for o in per.values() if k in o])) for k in kinds}
    return dict(devices=per, mean=mean)


def write_store(root: Path, meta: dict, images: list[dict], blobs: dict[str, bytearray]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for kind, blob in blobs.items():
        (root / f"{kind}.bin").write_bytes(bytes(blob))
    (root / "index.json").write_text(json.dumps(dict(meta, images=images)))


def record_image(node, x, im, clock=time.perf_counter) -> dict[str, tuple[bytes, float, float]]:
    """{kind: (payload, scale, ms)} for one image."""
    import torch

    from fjord import edge

    out = {}
    t0 = clock()
    with torch.inference_mode():
        a = node.prefix(x).numpy()
    prefix_ms = (clock() - t0) * 1e3
    for kind in ("first", "int2-mse", "int4"):
        t = clock()
        scale, payload = encode_activation(node, a, kind)
        out[kind] = (payload, scale, prefix_ms + (clock() - t) * 1e3)
    t = clock()
    out["refine"] = (encode_refinement(a, out["first"][1]), out["first"][1], (clock() - t) * 1e3)
    for kind in ("jpeg90", "jpeg75"):
        t = clock()
        _, payload = edge.encode_input(im, kind, 0)
        out[kind] = (payload, 1.0, (clock() - t) * 1e3)
    return out, a.shape, prefix_ms


def main() -> None:
    import torch

    from fjord import data, edge

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/payloads"))
    ap.add_argument("--samples", default="imagenet-sub")
    ap.add_argument("--split", default="layer2")
    ap.add_argument("--calib", default="mse")
    ap.add_argument("--prog-calib", default="p99.9")
    ap.add_argument("--zlib-level", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--period-s", type=float, default=1.0, help="0 records back to back")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--calibrate", type=Path, default=None, help="a run directory: report the sensor-minus-recording gap per kind and device")
    ap.add_argument("--report", type=Path, default=None, help="--calibrate: where to write the report (default <run dir>/offsets.json)")
    args = ap.parse_args()
    if args.calibrate:
        store = Store(args.out, offsets={})
        logs = sorted(p for p in args.calibrate.glob("*.jsonl") if (layout.parse_stem(p.stem) or {}).get("n") == 1)
        report = calibrate(store, logs)
        out = args.report or args.calibrate / "offsets.json"
        out.write_text(json.dumps(dict(report, logs=[p.name for p in logs]), indent=1))
        for name, o in report["devices"].items():
            print(f"{name}, ms: " + ", ".join(f"{k} {v:+.1f}" for k, v in o.items()))
        print("mean over devices, ms: " + ", ".join(f"{k} {v:+.1f}" for k, v in report["mean"].items()))
        print(f"wrote {out}; pass the mean as the config's replay_offsets")
        return
    torch.set_num_threads(args.threads)
    codec.ZLIB_LEVEL = args.zlib_level
    node = edge.Node(args.split, args.calib, args.prog_calib)
    items = sorted(data.samples(args.samples), key=lambda s: image_number(s.sample_id))[:args.limit]
    images, blobs = [], {k: bytearray() for k in KINDS}
    record_image(node, data.normalize(data.crop(items[0])).unsqueeze(0), data.crop(items[0]))  # warm up
    start = time.monotonic()
    for i, s in enumerate(items):
        im = data.crop(s)
        x = data.normalize(im).unsqueeze(0)
        if args.period_s and (wait := start + i * args.period_s - time.monotonic()) > 0:
            time.sleep(wait)
        got, shape, prefix_ms = record_image(node, x, im)
        kinds = {}
        for kind, (payload, scale, ms) in got.items():
            kinds[kind] = dict(offset=len(blobs[kind]), length=len(payload), scale=scale, ms=ms)
            blobs[kind] += payload
        images.append(dict(image=image_number(s.sample_id), sample_id=s.sample_id, label=s.label, shape=list(shape),
                           n_elems=int(np.prod(shape)), size=list(im.size), prefix_ms=prefix_ms, kinds=kinds, **(edge.node_state() if i % 20 == 0 else {})))
        if i % 100 == 0:
            print(f"{i}/{len(items)} prefix {prefix_ms:.0f} ms", flush=True)
    meta = dict(split=args.split, calib=args.calib, prog_calib=args.prog_calib, zlib_level=args.zlib_level, period_s=args.period_s,
                samples=args.samples, wire_ids=list(wire_ids(args.split, args.calib, args.prog_calib)))
    write_store(args.out, meta, images, blobs)
    print(f"wrote {len(images)} images to {args.out}: " + ", ".join(f"{k} {len(b) / len(images) / 1024:.1f} KiB" for k, b in blobs.items()))


if __name__ == "__main__":
    main()
