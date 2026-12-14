"""Health checks for a shared-uplink experiment (three Pis). Says which runs can be trusted, and nothing about how
policies did.

Run before fjord.uplink_criteria, which refuses to score without the verdict this writes. A run fails when:

- a sensor process did not exit cleanly (a frame that timed out or was reset is a missed frame, not a failure);
- the shaping tree on the router was wrong before or after, or a leaf's route to the hub did not go via the router;
- a leaf's clock was not in sync with the router, before or after;
- any device reported throttling, on any frame or in the node state before or after;
- ticks fired late (p99 over 5 ms pooled over the run, or over 2.5% of one device's ticks later than 5 ms);
- the hub's answers or confidence differ from the offline tables (checked by the format each frame was sent in);
- frames are missing or doubled, sensors sit in the wrong slots, or rows belong to another attempt;
- the hub restarted during the run, or closed one of its connections early;
- the router counted fewer bytes from a source than the hub received from it (traffic bypassed the shaper);
- TCP settings differ between the hosts, offloads were on, or the router sent ICMP redirects.

    python -m fjord.uplink_check <experiment> --rep R [--hub-log PATH] [--config PATH]

writes results/runs/<experiment>/validity-r{R}.json and prints its hash. --fidelity instead prints the pooled
real-against-replay timing report (real minus replay on-time share, block-paired, with its equivalence test).
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from fjord import layout, netsetup, uplink_criteria

RESULTS = Path(__file__).resolve().parent.parent / "results"
ACTIVE_NOW = 0xF  # get_throttled: under-voltage, frequency capped, throttled, soft temperature limit
LATE_P99_MS = 5.0
LATE_SHARE = 0.025  # per device, share of ticks later than LATE_P99_MS
CONFIDENCE_TOLERANCE = 5e-3  # the device's arithmetic differs from the offline machine's in the last digits
BYTES_SHARE = 0.98  # router bytes per source against the hub's received bytes
DEFAULT_BLOCKS, DEFAULT_TICKS = 16, 6
KIND_TABLE = {"first": "first", "int2-mse": "int2_mse", "int4": "int4", "jpeg90": "jpeg90", "jpeg75": "jpeg75"}
POLICY_KIND = {"int2-mse": "int2-mse", "int2-p999": "first", "int4": "int4", "pull": "first", "pull-load": "first",
               "jpeg90": "jpeg90", "jpeg75": "jpeg75"}


def offline(results: Path = RESULTS) -> dict[str, np.ndarray]:
    """Dev tables, the images the sensors send."""
    a, r, s = (np.load(results / f) for f in ("accuracy-imagenet-dev.npz", "refine-imagenet-dev.npz", "refine-sweep-dev.npz"))
    return dict(int4=a["layer2/int4/mse"], int2_mse=a["layer2/int2/mse"], first=r["hit_first"], refined=r["hit_second"],
                confidence=r["conf_first"], jpeg90=s["hit_jpeg90"], jpeg75=s["hit_jpeg75"])


def read_jsonl(path: Path) -> list[dict]:
    """Records of a JSON-lines file; a torn or garbled line is skipped."""
    out = []
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def flags(value) -> int | None:
    """Throttle bits from a hex string, None when unknown."""
    if value is None or value == "unknown":
        return None
    try:
        return int(str(value), 16)
    except ValueError:
        return None


def reserved(value: str) -> tuple:
    """ip_local_reserved_ports as a set of ranges, so '51200-65535' and '51200-65535\\n' or a reordered list agree."""
    parts = [p.strip() for p in re.split(r"[,\s]+", str(value)) if p.strip()]
    return tuple(sorted(tuple(int(x) for x in p.split("-")) for p in parts))


def normal_sysctl(key: str, value) -> object:
    if key.endswith("ip_local_reserved_ports"):
        return reserved(value)
    return " ".join(str(value).split())


def icmp_delta(meta: dict) -> int | None:
    """IcmpOutRedirects over the run: from _before/_after, a {before, after} dict, or an already-taken delta."""
    if "icmp_out_redirects_before" in meta and "icmp_out_redirects_after" in meta:
        return int(meta["icmp_out_redirects_after"]) - int(meta["icmp_out_redirects_before"])
    v = meta.get("icmp_out_redirects")
    if isinstance(v, dict):
        return int(v["after"]) - int(v["before"])
    return None if v is None else int(v)


def is_dynamics(meta: dict) -> bool:
    parsed = layout.parse_stem(meta.get("run_id") or meta.get("stem") or "") or {}
    return bool(meta.get("dynamics") or parsed.get("dynamics"))


def run_shape(meta: dict, cfg: dict) -> tuple[int, int]:
    """(blocks, ticks) of a run's schedule: the config's dynamics schedule for a dynamics run."""
    if is_dynamics(meta):
        dyn = cfg["dynamics"]
        total = sum(d for d, _ in dyn["steps"])
        return int(round(total / dyn.get("block_s", 10))), int(dyn.get("ticks", 10))
    return int(cfg.get("blocks", DEFAULT_BLOCKS)), int(cfg.get("ticks", DEFAULT_TICKS))


def addresses(cfg: dict) -> dict[str, str]:
    """{device: source address seen by the router and the hub}."""
    out = {leaf["name"]: leaf["addr"] for leaf in cfg.get("leaves", [])}
    router = cfg.get("router") or {}
    if router.get("name"):
        out[router["name"]] = router.get("replay_addr", router.get("addr"))
    return out


def run_events(hub: list[dict], rid: str) -> list[dict]:
    return [e for e in hub if str(e.get("label", "")).split("/")[0] == rid]


def check_run(rows: list[dict], meta: dict, cfg: dict, tables: dict | None = None, hub: list[dict] | None = None) -> list[tuple[str, str, str]]:
    """(PASS or FAIL, what, detail) for one run. hub is the parsed hub log (None: the log is missing)."""
    out = []

    def report(ok: bool, what: str, detail: str = "") -> None:
        out.append(("PASS" if ok else "FAIL", what, detail))

    leaves = [leaf["name"] for leaf in cfg.get("leaves", [])]
    router = (cfg.get("router") or {}).get("addr", "")
    disc, buffer, n, rep = meta.get("discipline"), meta.get("buffer_pkts", cfg.get("buffer_pkts")), meta["n"], meta["rep"]
    rid = meta.get("run_id", "")

    codes = meta.get("exit_codes") or {}
    report(bool(codes) and all(c == 0 for c in codes.values()), "sensors exited cleanly", json.dumps(codes))

    why = []
    for when in ("before", "after"):
        state = meta.get(f"tree_{when}")
        if not state:
            why.append(f"{when}: not recorded")
            continue
        ok, reason = netsetup.tree_ok(state, disc, buffer, cfg.get("rate_mbit", 5), cfg.get("delay_ms", 10), cfg.get("hub_ports"))
        if not ok:
            why.append(f"{when}: {reason}")
    report(not why, "shaping tree in place before and after", "; ".join(why))

    why = []
    for when in ("before", "after"):
        routes = meta.get(f"routes_{when}") or {}
        why += [f"{leaf} {when}: {routes.get(leaf)!r}" for leaf in leaves if not routes.get(leaf) or not netsetup.route_ok(routes[leaf], router)]
    report(not why, "leaf routes go via the router", "; ".join(why))

    why = []
    for when in ("before", "after"):
        chrony = meta.get(f"chrony_{when}") or {}
        for leaf in leaves:
            c = chrony.get(leaf) or {}
            ok, reason = netsetup.chrony_ok(c.get("tracking_csv", ""), c.get("sources_csv", ""), router)
            if not ok:
                why.append(f"{leaf} {when}: {reason}")
    report(not why, "leaf clocks in sync with the router", "; ".join(why))

    seen_flags, bad_flags, unknown = {}, set(), 0
    for r in rows:
        f = flags(r.get("throttled_flags"))
        unknown += f is None and r.get("throttled_flags") is not None
        if f is not None:
            seen_flags[r.get("device")] = True
            if f & ACTIVE_NOW:
                bad_flags.add(f"{r.get('device')} 0x{f:x}")
    for when in ("before", "after"):
        for dev, state in (meta.get(f"node_{when}") or {}).items():
            f = flags((state or {}).get("throttled_flags"))
            if f is not None:
                seen_flags[dev] = True
                if f & ACTIVE_NOW:
                    bad_flags.add(f"{dev} {when} 0x{f:x}")
    blind = [d for d in meta.get("devices", []) if d not in seen_flags]
    report(not bad_flags and not blind, "no throttling",
           "; ".join(sorted(bad_flags) + [f"no reading from {d}" for d in blind] + ([f"{unknown} rows unknown"] if unknown else [])))

    done = [r for r in rows if r.get("scored") and r.get("active", True) and not r.get("dropped") and not r.get("missed")
            and r.get("tick_late_ms") is not None]
    # Pooled over every sensor of the run, p99 must stay within LATE_P99_MS (a scheduling failure shows here). Per
    # device at most LATE_SHARE of ticks may be later than that: a real device has only ~80 scored ticks per run, so its
    # own p99 is its worst tick, and one isolated stall (measured at ~0.3% of frames) is noise, not a broken harness.
    pooled = float(np.percentile([r["tick_late_ms"] for r in done], 99)) if done else 0.0
    share = {}
    for dev in sorted({str(r.get("device")) for r in done}):
        mine = [r["tick_late_ms"] for r in done if str(r.get("device")) == dev]
        share[dev] = sum(x > LATE_P99_MS for x in mine) / len(mine)
    report(bool(done) and pooled <= LATE_P99_MS and all(v <= LATE_SHARE for v in share.values()), "ticks fired on time",
           f"pooled p99 {pooled:.2f} ms; " + ", ".join(f"{d} {100 * v:.1f}% late" for d, v in share.items()))

    if tables is not None:
        answered = [r for r in rows if r.get("active", True) and not r.get("dropped") and not r.get("missed")
                    and r.get("t_first_ms") is not None and r.get("pred_first") is not None]
        wrong = checked = 0
        gaps = []
        for r in answered:
            kind = r.get("kind_sent") or POLICY_KIND.get(meta["policy"], "first")
            table = tables.get(KIND_TABLE.get(kind, ""))
            i = r.get("image")
            if table is None or not 0 <= i < len(table):
                wrong += 1
                checked += 1
                continue
            checked += 1
            wrong += bool(table[i]) != (r["pred_first"] == r["label"])
            if r.get("t_refined_ms") is not None and r.get("pred_final") is not None:
                checked += 1
                wrong += bool(tables["refined"][i]) != (r["pred_final"] == r["label"])
            if kind == "first" and r.get("confidence_first") is not None:
                gaps.append(abs(r["confidence_first"] - float(tables["confidence"][i])))
        report(wrong == 0, "answers match the offline tables", f"{wrong} differ of {checked}")
        if gaps:
            report(max(gaps) <= CONFIDENCE_TOLERANCE, "confidence matches the offline table", f"largest gap {max(gaps):.4f}")

    blocks, ticks = run_shape(meta, cfg)
    want = n * (blocks + 1) * ticks
    keys = {(r.get("sensor"), r.get("block"), r.get("tick")) for r in rows}
    other = {r.get("run_id") for r in rows} - {rid}
    report(len(rows) == len(keys) == want and {r.get("sensor") for r in rows} == set(range(n)) and not other,
           "every scheduled frame is logged once", f"{len(rows)} rows, {len(keys)} distinct, want {want}"
           + (f"; rows of other attempts {sorted(map(str, other))}" if other else ""))

    devices = [d for d in meta.get("devices", leaves) if d in leaves] or leaves
    try:
        # the night's N = 1 rotation applies only when a run uses the default leaves (as the runner does); a group
        # that names its own device keeps it
        n1 = cfg.get("n1_device") if devices == leaves else None
        expect = layout.real_slots(n, rep, devices, n1, is_dynamics(meta))
    except ValueError as e:
        expect = {"error": str(e)}
    got = {}
    for r in rows:
        if r.get("real"):
            got.setdefault(r.get("device"), set()).add(r.get("sensor"))
    slots = set(expect.values())
    stray = {r.get("sensor") for r in rows if not r.get("real") and r.get("sensor") in slots}
    ok = meta.get("real_slots") == expect and got == {d: {s} for d, s in expect.items()} and not stray
    report(ok, "real sensors in their slots", f"expected {expect}, meta {meta.get('real_slots')}, rows {({d: sorted(s) for d, s in got.items()})}"
           + (f", replay rows in real slots {sorted(stray)}" if stray else ""))

    if hub is None:
        report(False, "hub log covers the run", "hub log missing")
    else:
        w0, w1 = meta.get("wall_start"), meta.get("wall_end")
        starts = [e["wall"] for e in hub if e.get("event") == "start" and w0 is not None and w1 is not None and w0 <= e.get("wall", -1) <= w1]
        starts += list(meta.get("hub_starts_seen") or [])
        report(not starts and w0 is not None and w1 is not None, "hub did not restart during the run", f"starts at {starts}" if starts else "")
        mine = run_events(hub, rid)
        if w0 is not None and w1 is not None:  # this attempt's own window, in case a run id ever repeats in the log
            mine = [e for e in mine if e.get("wall") is None or w0 - 5 <= e["wall"] <= w1 + 120]
        early = [e.get("label") for e in mine if e.get("event") == "close" and e.get("by_hub") and (w1 is None or e.get("wall", 0) < w1)]
        report(not early, "hub closed no connection of the run early", ", ".join(map(str, early)))
        hub_bytes = {}
        for e in mine:
            if e.get("event") == "close" and e.get("peer"):
                ip = str(e["peer"]).rsplit(":", 1)[0]
                hub_bytes[ip] = hub_bytes.get(ip, 0) + int(e.get("bytes_in", 0))
        before, after = meta.get("router_counters_before") or {}, meta.get("router_counters_after") or {}
        addr = addresses(cfg)
        why, ratios = [], []
        for dev in expect if "error" not in expect else []:
            if not hub_bytes.get(addr.get(dev, "?")):
                why.append(f"no bytes from {dev} in the hub log")
        for ip, b in sorted(hub_bytes.items()):
            if not b:
                continue
            routed = (after.get(ip) or {}).get("bytes", 0) - (before.get(ip) or {}).get("bytes", 0)
            ratios.append(f"{ip} {routed / b:.3f}")
            if routed < BYTES_SHARE * b:
                why.append(f"{ip} router {routed} of hub {b}")
        report(not why, "router counted every source's bytes", "; ".join(why + ratios))

    sysctls = meta.get("sysctls") or {}
    norm = {h: {k: normal_sysctl(k, v) for k, v in s.items()} for h, s in sysctls.items()}
    differ = sorted({k for s in norm.values() for k in s if len({repr(x.get(k)) for x in norm.values()}) > 1})
    report(len(norm) > 1 and not differ, "TCP settings equal on every host", ", ".join(differ) or f"{len(norm)} hosts")

    offl = meta.get("offloads") or {}
    on = [f"{i} {k}" for i, feats in offl.items() for k, v in feats.items() if v]
    report(bool(offl) and not on, "offloads off", ", ".join(on))

    d = icmp_delta(meta)
    report(d == 0, "router sent no ICMP redirects", f"delta {d}")
    return out


def load_config(name: str, config: Path | dict | None) -> dict:
    if isinstance(config, dict):
        return config
    return json.loads(Path(config or Path("experiments") / f"{name}.json").read_text())


def reps_present(run_dir: Path) -> list[int]:
    reps = {p["rep"] for f in run_dir.glob("*.jsonl") if (p := layout.parse_stem(f.stem)) and p["disc"]}
    return sorted(reps) or [0]


def check(name: str, results: Path = RESULTS, config: Path | dict | None = None, tables: dict | None = None, rep: int = 0,
          hub_log: Path | None = None) -> tuple[list[str], list[str]]:
    """(lines to print, stems of invalid or missing runs) for night `rep`."""
    cfg = load_config(name, config)
    run_dir = results / "runs" / name
    hub_log = Path(hub_log) if hub_log else results / f"hub-{name}.jsonl"
    hub = read_jsonl(hub_log) if hub_log.exists() else None
    lines, bad = [], []
    for run in sorted(layout.matrix(cfg, rep), key=lambda r: r["stem"]):
        s = run["stem"]
        log, meta_path = run_dir / f"{s}.jsonl", run_dir / f"{s}.meta.json"
        if not log.exists() or not meta_path.exists():
            lines.append(f"FAIL  {s}: run is missing" + (" (gave up after retries)" if (run_dir / f"{s}.failed").exists() else ""))
            bad.append(s)
            continue
        got = check_run(read_jsonl(log), json.loads(meta_path.read_text()), cfg, tables, hub)
        lines += [f"  {level}  {s}: {what}" + (f" ({detail})" if detail else "") for level, what, detail in got]
        fails = [what for level, what, _ in got if level == "FAIL"]
        lines.append(f"{'FAIL' if fails else 'PASS'}  {s}: " + ("; ".join(fails) if fails else f"{len(got)} checks pass"))
        if fails:
            bad.append(s)
    return lines, bad


def fidelity(name: str, results: Path = RESULTS, n_boot: int = 2000, seed: int = uplink_criteria.SEED) -> tuple[list[str], bool]:
    """The pooled real-against-replay report over every run of the experiment (no verdict needed: timing only)."""
    data = uplink_criteria.load(name, results)
    times = uplink_criteria.unit_draws(len(data.reps), data.per_night, n_boot, np.random.default_rng(seed))
    fid = uplink_criteria.fidelity(data, times)
    return uplink_criteria.fidelity_lines(fid), bool(fid["equivalent"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--rep", type=int, default=None, help="night to check; default every night with runs")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--hub-log", type=Path, default=None, help="default results/hub-<name>.jsonl")
    ap.add_argument("--no-tables", action="store_true", help="skip the comparison with the offline tables")
    ap.add_argument("--fidelity", action="store_true", help="print the pooled real-against-replay report instead")
    args = ap.parse_args()
    if args.fidelity:
        lines, ok = fidelity(args.name, RESULTS)
        print("\n".join(lines))
        return 0 if ok else 1
    tables = None if args.no_tables else offline()
    reps = [args.rep] if args.rep is not None else reps_present(RESULTS / "runs" / args.name)
    status = 0
    for rep in reps:
        lines, bad = check(args.name, RESULTS, args.config, tables, rep, args.hub_log)
        print("\n".join(lines))
        path = RESULTS / "runs" / args.name / f"validity-r{rep}.json"
        digest = uplink_criteria.write_verdict(path, True, bad, rep=rep)
        total = sum(1 for x in lines if not x.startswith("  "))
        print(f"\nnight {rep}: {total - len(bad)} runs pass, {len(bad)} invalid or missing. Verdict {path} sha256 {digest}")
        status |= bool(bad)
    return status


if __name__ == "__main__":
    sys.exit(main())
