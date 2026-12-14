"""Run one night of the three-Pi shared-uplink matrix, on the router Pi.

Each run puts one real sensor on each leaf Pi (started over ssh through fjord.remote) and one process of replay
sensors in a network namespace on the router, all behind the router's shaped queue towards the hub. Per run:

1. cool down (all Pis) and wait for the hub; take the next attempt index k (persisted before every attempt);
2. install the queue tree for the run's discipline and buffer;
3. pre-checks: no sensor left on the leaves, leaf routes, clock sync, node state, sysctls, offloads, tree and
   counters; then write phase "running";
4. start every sensor with a wall-clock start t0_wall = now + lead, and wait up to an absolute deadline;
5. post-checks (the same list), fetch the leaf logs, merge, write the meta, then phase "between".

No ssh session opens on a Pi between phase "running" and phase "between" except the sensors' own, which start before
the lead. A failed attempt keeps its meta and part logs under its own k; a run gets three attempts, then a
<stem>.failed marker. Finished runs are skipped on a restart.

    python -m fjord.uplink_run experiments/shared3.json --rep 0 --host 192.168.2.1

Files in results/runs/<name>/: <stem>.jsonl and <stem>.meta.json per run, <stem>.k<k>.meta.failed.json and
<stem>.k<k>.failed/ per failed attempt, state.json (k), phase.json, manifest-r<rep>.jsonl, DONE-r<rep>.
"""

import argparse
import getpass
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from fjord import layout, netsetup, remote, uplink

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MAX_ATTEMPTS = 3
MARGIN_S = 60.0  # after the last tick, for the last answers and process exit
OVERHEAD_S = 8.0  # cool-down check, tree, pre- and post-checks, fetch: for the time estimate only
# Bracketed so the pattern does not match the remote shell that runs pkill/pgrep with it on its own command line.
SENSOR_PATTERN = "[f]jord.uplink"
REQUIRED = ("seed", "blocks", "lead_s", "port", "buffer_pkts", "hub_addr", "iface", "router", "leaves", "replay_offsets",
            "remote_python", "remote_root", "store")
NODE_CMD = ("cat /sys/class/thermal/thermal_zone0/temp /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq; "
            "cat /sys/devices/platform/soc/soc:firmware/get_throttled 2>/dev/null || echo unknown")


def check_config(cfg: dict) -> None:
    """Refuse to start without the keys a run depends on. replay_offsets must be given explicitly ({} = none)."""
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise SystemExit(f"config is missing {', '.join(missing)}")
    if not isinstance(cfg["replay_offsets"], dict):
        raise SystemExit("replay_offsets must be a dict of per-kind ms ({} for none)")


# --- run identity and state -------------------------------------------------------------------------------------

def write_json(path: Path, obj) -> None:
    """Write through a temporary file and a rename, so a reader never sees half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def next_k(out_dir: Path) -> int:
    """Increment and save the attempt counter (state.json) before an attempt; returns the new k. Starts at 1."""
    path = out_dir / "state.json"
    k = json.loads(path.read_text())["k"] + 1 if path.exists() else 1
    write_json(path, {"k": k})
    return k


def write_phase(out_dir: Path, phase: str, run_stem: str | None = None) -> None:
    """phase.json: "running" from just before the sensors start until every post-check is done, else "between"."""
    write_json(out_dir / "phase.json", {"phase": phase, "stem": run_stem, "since": time.time()})


# --- timing and commands ----------------------------------------------------------------------------------------

def timing(cfg: dict, run: dict) -> dict:
    """Schedule of one run. Dynamics runs are one schedule of block_s blocks with no gaps over all steps."""
    if run["dynamics"]:
        d = cfg["dynamics"]
        total = sum(dur for dur, _ in d["steps"])
        t = dict(blocks=int(round(total / d["block_s"])), block_s=float(d["block_s"]), gap_s=float(d["gap_s"]),
                 ticks=int(d["ticks"]))
    else:
        t = dict(blocks=int(cfg["blocks"]), block_s=float(cfg.get("block_s", uplink.BLOCK_S)),
                 gap_s=float(cfg.get("gap_s", uplink.GAP_S)), ticks=int(cfg.get("ticks", uplink.TICKS)))
    t["run_s"] = uplink.run_seconds(t["blocks"], t["block_s"])
    return t


def limits(cfg: dict, run_s: float, t0_wall: float) -> tuple[float, float]:
    """(limit_s for each sensor process, counted once from its start; absolute wall deadline for the whole run)."""
    return cfg["lead_s"] + run_s + MARGIN_S, t0_wall + run_s + MARGIN_S


def run_slots(cfg: dict, run: dict, rep: int) -> tuple[dict[str, int], list[int]]:
    """({real device: slot}, replay slots). The night's N = 1 device rotation applies to groups on the default
    leaves; a group that names its own device keeps it."""
    leaves = [leaf["name"] for leaf in cfg["leaves"]]
    n1 = cfg.get("n1_device") if list(run["devices"]) == leaves else None
    real = layout.real_slots(run["n"], rep, list(run["devices"]), n1, dynamics=run["dynamics"])
    return real, [s for s in range(run["n"]) if s not in real.values()]


def common_args(cfg: dict, run: dict, rep: int, k: int, t0_wall: float, device: str) -> list[str]:
    t = timing(cfg, run)
    base = cfg.get("sport_base", layout.SPORT_BASE)
    args = ["--policy", run["policy"], "--n", str(run["n"]), "--rep", str(rep), "--seed", str(cfg["seed"]),
            "--host", cfg["hub_addr"], "--port", str(cfg["port"]), "--t0-wall", repr(t0_wall),
            "--blocks", str(t["blocks"]), "--block-s", str(t["block_s"]), "--gap-s", str(t["gap_s"]),
            "--ticks", str(t["ticks"]), "--tau", str(cfg.get("tau", uplink.TAU)),
            "--run-id", layout.run_id(run["stem"], k),
            "--sport", str(layout.sport_base(k, base=base)), "--sport-alt", str(layout.sport_base(k, alt=True, base=base)),
            "--device", device, "--discipline", run["disc"], "--copy", str(run["copy"]),
            "--timeout-s", str(cfg.get("timeout_s", 10))]
    if run["policy"] == "adaptive":
        args += ["--theta-ms", str(cfg["adaptive_theta_ms"])]
    for key in ("period_s", "veto_ms"):
        if key in cfg:
            args += ["--" + key.replace("_", "-"), str(cfg[key])]
    return args


def leaf_out(run_stem: str, k: int) -> str:
    return f"/dev/shm/{layout.run_id(run_stem, k)}.jsonl"


def leaf_command(cfg: dict, run: dict, rep: int, k: int, t0_wall: float, device: str, slot: int) -> list[str]:
    """The real sensor on a leaf, run from its repo directory (env -C, since remote.popen wraps it in timeout)."""
    return ["env", "-C", cfg["remote_root"], cfg["remote_python"], "-m", "fjord.uplink",
            *common_args(cfg, run, rep, k, t0_wall, device), "--slot", str(slot),
            "--samples", cfg.get("samples", "imagenet-sub"), "--zlib-level", str(cfg.get("zlib_level", 1)),
            "--threads", str(cfg.get("threads", 4)), "--out", leaf_out(run["stem"], k)]


def in_namespace(ns: str | None, user: str, sched: list[str] | tuple[str, ...] = ()) -> list[str]:
    """sched runs as root between entering the namespace and dropping to the user, e.g. chrt, which the user may not call."""
    return ["sudo", "-n", "ip", "netns", "exec", ns, *sched, "sudo", "-n", "-u", user] if ns else []


def replay_command(cfg: dict, run: dict, rep: int, k: int, t0_wall: float, slots: list[int], out: Path,
                   user: str) -> list[str]:
    """Every replay slot in one process in the router's replay namespace. Offsets come from the config only."""
    router = cfg["router"]
    cmd = [*in_namespace(router.get("replay_ns"), user, cfg.get("replay_sched", ())), sys.executable, "-m", "fjord.replay",
           *common_args(cfg, run, rep, k, t0_wall, router["name"]), "--slots", ",".join(map(str, slots)),
           "--store", str(cfg["store"]), "--offsets", json.dumps(cfg["replay_offsets"], sort_keys=True)]
    if run["dynamics"]:
        cmd += ["--active", json.dumps(cfg["dynamics"]["steps"])]
    return cmd + ["--out", str(out)]


# --- checks -----------------------------------------------------------------------------------------------------

def sh(cmd: str, timeout_s: float = 30.0) -> str:
    """Output of a local shell command ("" on failure)."""
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout_s).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def parse_node(text: str) -> dict:
    """NODE_CMD output -> {pi_temp_c, pi_clock_hz, throttled_flags}; None for what could not be read."""
    lines = text.split()
    out = dict(pi_temp_c=None, pi_clock_hz=None, throttled_flags="unknown")
    try:
        out["pi_temp_c"] = int(lines[0]) / 1000
        out["pi_clock_hz"] = int(lines[1]) * 1000
    except (IndexError, ValueError):
        pass
    if len(lines) > 2 and lines[2] != "unknown":
        try:
            out["throttled_flags"] = hex(int(lines[2], 16))
        except ValueError:
            pass
    return out


def leaf_host(leaf: dict) -> str:
    return leaf.get("addr", leaf["name"])


def clear_leaves(cfg: dict) -> dict[str, bool]:
    """Kill any sensor left on each leaf; True where none survives."""
    return {leaf["name"]: bool(remote.pkill(leaf_host(leaf), SENSOR_PATTERN)) for leaf in cfg["leaves"]}


def wait_for_leaves(cfg: dict, timeout_s: float = 600.0) -> list[str]:
    """Open (or confirm) the kept connection to every leaf, waiting out a reboot; returns the hosts still unreachable."""
    end, pending = time.monotonic() + timeout_s, [leaf_host(leaf) for leaf in cfg["leaves"]]
    while True:
        pending = [h for h in pending if not remote.open_master(h)]
        if not pending or time.monotonic() >= end:
            return pending
        print(f"  waiting for {', '.join(pending)}", flush=True)
        time.sleep(10)


def repair_routes(cfg: dict) -> list[str]:
    """A leaf that rebooted has lost its route to the hub through the router: set it up again before the next run.
    Returns the leaves that were set up again."""
    repaired = []
    for leaf in cfg["leaves"]:
        host = leaf_host(leaf)
        text = remote.run(host, f"ip route get {cfg['hub_addr']}", timeout_s=20).stdout
        if not netsetup.route_ok(text, cfg["router"]["addr"]):
            remote.run(host, f"cd {cfg['remote_root']} && sudo -n scripts/pi_uplink.sh leaf", timeout_s=120)
            repaired.append(leaf["name"])
    return repaired


def checks(cfg: dict, when: str) -> tuple[dict, list[str]]:
    """Router, namespace and leaf state, as meta fields for when = "before" or "after"; and what could not be read.
    Recorded only: the health checker decides validity."""
    router, iface, hub = cfg["router"], cfg["iface"], cfg["hub_addr"]
    errors: list[str] = []

    def get(label: str, fn, default=None):
        try:
            return fn()
        except Exception as e:  # a missing reading is recorded, never fatal: the checker flags it
            errors.append(f"{label}: {type(e).__name__}: {e}")
            return default

    def leaf_run(leaf: dict, cmd: str) -> str:
        r = remote.run(leaf_host(leaf), cmd, timeout_s=20)
        if r.returncode:
            raise RuntimeError(f"exit {r.returncode}")
        return r.stdout.strip()

    routes, chrony, node, sysctls = {}, {}, {router["name"]: parse_node(sh(NODE_CMD))}, {}
    sysctls[router["name"]] = get("sysctls router", lambda: netsetup.parse_sysctls(sh(netsetup.sysctl_command())))
    ns = router.get("replay_ns")
    if ns:
        cmd = f"sudo -n ip netns exec {ns} sh -c {remote.quote([netsetup.sysctl_command()])}"
        sysctls[f"{router['name']}/{ns}"] = get("sysctls netns", lambda: netsetup.parse_sysctls(sh(cmd)))
    for leaf in cfg["leaves"]:
        name = leaf["name"]
        routes[name] = get(f"route {name}", lambda: leaf_run(leaf, f"ip route get {hub}"), "")
        chrony[name] = dict(tracking_csv=get(f"chrony {name}", lambda: leaf_run(leaf, "chronyc -n -c tracking"), ""),
                            sources_csv=get(f"chrony {name}", lambda: leaf_run(leaf, "chronyc -n -c sources"), ""))
        node[name] = parse_node(get(f"node {name}", lambda: leaf_run(leaf, NODE_CMD), ""))
        sysctls[name] = get(f"sysctls {name}", lambda: netsetup.parse_sysctls(leaf_run(leaf, netsetup.sysctl_command())))
    offloads = {f"{router['name']}:{dev}": get(f"offloads {dev}", lambda: netsetup.parse_offloads(sh(netsetup.offloads_command(dev))))
                for dev in (iface, router.get("veth", "ve-replay"))}
    out = {f"tree_{when}": get("tree", lambda: netsetup.tree_state(iface)),
           f"router_counters_{when}": get("router counters", netsetup.router_counters),
           f"routes_{when}": routes, f"chrony_{when}": chrony, f"node_{when}": node,
           f"icmp_out_redirects_{when}": get("icmp", netsetup.icmp_out_redirects)}
    sfx = "" if when == "before" else "_after"
    out[f"sysctls{sfx}"], out[f"offloads{sfx}"] = sysctls, offloads
    return out, errors


# --- one attempt ------------------------------------------------------------------------------------------------

def start_local(cmd: list[str], stdout) -> subprocess.Popen:
    return subprocess.Popen(cmd, cwd=ROOT, stdout=stdout, stderr=subprocess.STDOUT)


def merge(parts: list[Path], out: Path) -> int:
    rows = [json.loads(line) for p in parts if p.exists() for line in p.read_text().splitlines() if line.strip()]
    rows.sort(key=lambda r: (r["block"], r["tick"], r["sensor"]))
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return len(rows)


CPU_EVERY_S = 1.0  # router CPU sampling while the sensors run


def read_cpu(text: str | None = None) -> dict[str, list[int]] | None:
    """Per-core cumulative jiffies from /proc/stat: busy (everything but idle and iowait), softirq, total."""
    if text is None:
        try:
            text = Path("/proc/stat").read_text()
        except OSError:
            return None
    busy, sirq, total = [], [], []
    for line in text.splitlines():
        name, *vals = line.split()
        if not (name.startswith("cpu") and name[3:].isdigit()):
            continue
        v = [int(x) for x in vals[:8]] + [0] * max(0, 8 - len(vals))
        busy.append(sum(v) - v[3] - v[4])
        sirq.append(v[6])
        total.append(sum(v))
    return dict(busy=busy, sirq=sirq, total=total) if total else None


def cpu_shares(a: dict, b: dict) -> tuple[list[float], list[float]]:
    """(busy %, softirq %) per core between two read_cpu() samples."""
    busy, sirq = [], []
    for i in range(min(len(a["total"]), len(b["total"]))):
        dt = b["total"][i] - a["total"][i]
        busy.append(round(100 * (b["busy"][i] - a["busy"][i]) / dt, 1) if dt > 0 else None)
        sirq.append(round(100 * (b["sirq"][i] - a["sirq"][i]) / dt, 1) if dt > 0 else None)
    return busy, sirq


class CpuLog:
    """Router CPU per core, once a second, from this (the runner's) process while the sensors run: it explains replay
    stalls and real-vs-replay gaps under load. Off the replay process, which runs at real-time priority."""

    def __init__(self, every_s: float = CPU_EVERY_S, read=read_cpu, clock=time.time):
        self.every_s, self.read, self.clock = every_s, read, clock
        self.wall: list[float] = []
        self.busy: list[list] = []
        self.sirq: list[list] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _work(self) -> None:
        prev = self.read()
        while prev is not None and not self._stop.wait(self.every_s):
            cur = self.read()
            if cur is None:
                return
            busy, sirq = cpu_shares(prev, cur)
            self.wall.append(round(self.clock(), 3))
            self.busy.append(busy)
            self.sirq.append(sirq)
            prev = cur

    def start(self) -> "CpuLog":
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        return self.summary()

    def summary(self) -> dict:
        """The series (wall, busy %, softirq % per core) and its maxima; empty off Linux."""
        peak = [max((b for b in row if b is not None), default=None) for row in self.busy]
        peak = [x for x in peak if x is not None]
        sirq = [x for row in self.sirq for x in row if x is not None]
        return dict(every_s=self.every_s, wall=self.wall, busy=self.busy, sirq=self.sirq,
                    max_core_busy=max(peak, default=None), max_core_sirq=max(sirq, default=None),
                    secs_core_over_90=sum(x > 90 for x in peak))


def wait_all(procs: dict[str, subprocess.Popen], deadline: float) -> dict[str, int]:
    """Exit code of each process; one still running at the absolute wall deadline is killed and gets -9."""
    codes = {}
    for device, p in procs.items():
        try:
            codes[device] = p.wait(timeout=max(0.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            codes[device] = -9
    return codes


def fail(out_dir: Path, run_stem: str, k: int, meta: dict, parts: Path, reason: str) -> bool:
    """Keep this attempt's meta and part logs under its own k; never overwrite another attempt's."""
    meta["failure"] = reason
    write_json(out_dir / f"{run_stem}.k{k}.meta.failed.json", meta)
    if parts.exists():
        kept = out_dir / f"{run_stem}.k{k}.failed"
        shutil.copytree(parts, kept, dirs_exist_ok=True)
        shutil.rmtree(parts, ignore_errors=True)
    print(f"  attempt k={k} failed: {reason}", flush=True)
    return False


def clean_stale(out_dir: Path, run_stem: str) -> None:
    """After a good meta is written: drop this stem's records of earlier failed attempts."""
    for p in out_dir.glob(f"{run_stem}.k*.meta.failed.json"):
        p.unlink()
    for p in out_dir.glob(f"{run_stem}.k*.failed"):
        shutil.rmtree(p, ignore_errors=True)
    (out_dir / f"{run_stem}.failed").unlink(missing_ok=True)


def run_attempt(cfg: dict, run: dict, rep: int, k: int, out_dir: Path, user: str) -> bool:
    """One attempt of one run with attempt index k (already saved). True when the run's log and meta are written."""
    run_stem, router = run["stem"], cfg["router"]
    out = out_dir / f"{run_stem}.jsonl"
    parts = out_dir / f"{run_stem}.parts"
    shutil.rmtree(parts, ignore_errors=True)
    parts.mkdir(parents=True)
    t = timing(cfg, run)
    real, replay_slots = run_slots(cfg, run, rep)
    devices = [*real, *([router["name"]] if replay_slots else [])]
    base = cfg.get("sport_base", layout.SPORT_BASE)
    meta = dict(stem=run_stem, run_id=layout.run_id(run_stem, k), n=run["n"], policy=run["policy"], rep=rep,
                copy=run["copy"], discipline=run["disc"], buffer_pkts=run["buffer"], dynamics=run["dynamics"],
                attempt_k=k, sport_base=layout.sport_base(k, base=base), sport_alt_base=layout.sport_base(k, True, base),
                devices=devices, real_slots=real, replay_slots=replay_slots, timing=t,
                replay_offsets_applied=dict(cfg["replay_offsets"]) if replay_slots else {}, hub_starts_seen=[])
    if run["dynamics"]:
        meta["dynamics_steps"] = cfg["dynamics"]["steps"]

    try:
        netsetup.apply_tree(cfg, run["disc"], run["buffer"])  # replaced per run, never reset in between
    except Exception as e:
        return fail(out_dir, run_stem, k, meta, parts, f"could not install the queue tree: {e}")
    sh("pkill -f '[f]jord.replay'")  # a replay process left by a killed runner
    meta["sensors_cleared_before"] = clear_leaves(cfg)
    if not all(meta["sensors_cleared_before"].values()):
        return fail(out_dir, run_stem, k, meta, parts, "a sensor survived on a leaf before the run")
    try:
        meta["leaves_set_up_again"] = repair_routes(cfg)
    except Exception as e:
        meta["leaves_set_up_again"] = f"{type(e).__name__}: {e}"
    before, errors = checks(cfg, "before")
    meta.update(before)

    t0_wall = time.time() + cfg["lead_s"]
    limit_s, deadline = limits(cfg, t["run_s"], t0_wall)
    meta.update(t0_wall=t0_wall, limit_s=limit_s, deadline=deadline)
    leaves = {leaf["name"]: leaf for leaf in cfg["leaves"]}
    write_phase(out_dir, "running", run_stem)
    meta["wall_start"] = time.time()
    cpu = CpuLog().start()
    procs, logs = {}, []
    try:
        for device, slot in real.items():
            logs.append((parts / f"{device}.out").open("w"))
            procs[device] = remote.popen(leaf_host(leaves[device]), leaf_command(cfg, run, rep, k, t0_wall, device, slot),
                                         limit_s=limit_s, stdout=logs[-1])
        if replay_slots:
            logs.append((parts / "replay.out").open("w"))
            cmd = replay_command(cfg, run, rep, k, t0_wall, replay_slots, parts / "replay.jsonl", user)
            procs[router["name"]] = start_local(cmd, logs[-1])
    except OSError as e:
        for p in procs.values():
            p.kill()
        meta["exit_codes"] = wait_all(procs, time.time())
        meta["router_cpu"] = cpu.stop()
        write_phase(out_dir, "between", run_stem)
        return fail(out_dir, run_stem, k, meta, parts, f"could not start a sensor: {e}")
    finally:
        for f in logs:
            f.close()  # the children hold their own copies
    meta["exit_codes"] = wait_all(procs, deadline)
    meta["wall_end"] = time.time()
    meta["router_cpu"] = cpu.stop()

    meta["sensors_cleared_after"] = clear_leaves(cfg)
    after, errors_after = checks(cfg, "after")
    meta.update(after)
    a, b = meta.get("icmp_out_redirects_after"), meta.get("icmp_out_redirects_before")
    meta["icmp_out_redirects"] = a - b if isinstance(a, int) and isinstance(b, int) else None
    meta["check_errors"] = errors + errors_after
    fetched = {}
    for device in real:
        host = leaf_host(leaves[device])
        fetched[device] = bool(remote.fetch(host, leaf_out(run_stem, k), parts / f"{device}.jsonl"))
        remote.run(host, f"rm -f {leaf_out(run_stem, k)}", timeout_s=20)
    meta["fetched"] = fetched
    write_phase(out_dir, "between", run_stem)

    if any(meta["exit_codes"].values()):
        return fail(out_dir, run_stem, k, meta, parts, f"exit codes {meta['exit_codes']}")
    if not all(fetched.values()):
        return fail(out_dir, run_stem, k, meta, parts, f"could not fetch leaf logs {fetched}")
    if not all(meta["sensors_cleared_after"].values()):
        return fail(out_dir, run_stem, k, meta, parts, "a sensor survived on a leaf after the run")
    tmp = out.with_suffix(".tmp")
    files = [parts / f"{d}.jsonl" for d in real] + ([parts / "replay.jsonl"] if replay_slots else [])
    meta["frames"] = merge(files, tmp)
    write_json(out.with_suffix(".meta.json"), meta)
    os.replace(tmp, out)
    clean_stale(out_dir, run_stem)
    shutil.rmtree(parts, ignore_errors=True)
    return True


# --- the night --------------------------------------------------------------------------------------------------

def estimate_hours(cfg: dict, runs: list[dict]) -> float:
    return sum(cfg["lead_s"] + timing(cfg, r)["run_s"] + OVERHEAD_S for r in runs) / 3600


def run_night(cfg: dict, name: str, rep: int, hub: str, out_dir: Path, user: str) -> list[str]:
    """Every unfinished run of night rep, up to MAX_ATTEMPTS attempts each. Returns the stems that still failed."""
    from fjord.experiment import cool_down, wait_for_hub

    runs = layout.matrix(cfg, rep)
    hosts = [leaf_host(leaf) for leaf in cfg["leaves"]]
    failed = []
    for i, run in enumerate(runs, 1):
        if (out_dir / f"{run['stem']}.jsonl").exists():
            continue
        for attempt in range(1, MAX_ATTEMPTS + 1):
            wait_for_leaves(cfg)
            cool_down(cfg.get("cool_below_c"), hosts=hosts)
            wait_for_hub(hub, cfg["port"])
            k = next_k(out_dir)
            print(f"[{i}/{len(runs)}] {run['stem']} attempt {attempt} k={k}", flush=True)
            try:
                ok = run_attempt(cfg, run, rep, k, out_dir, user)
            except Exception as e:  # a harness error fails this attempt, not the night
                ok = fail(out_dir, run["stem"], k, dict(stem=run["stem"], attempt_k=k), out_dir / f"{run['stem']}.parts",
                          f"{type(e).__name__}: {e}")
            finally:
                write_phase(out_dir, "between", run["stem"])
            if ok:
                break
        else:
            failed.append(run["stem"])
            (out_dir / f"{run['stem']}.failed").write_text("")
    return failed


def main() -> None:
    from fjord.experiment import write_manifest

    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--rep", type=int, required=True, help="the night (repetition)")
    ap.add_argument("--host", default=None, help="hub address (default: the config's hub_addr)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    check_config(cfg)
    name = args.config.stem
    runs = layout.matrix(cfg, args.rep)
    print(f"{name} r{args.rep}: {len(runs)} runs, about {estimate_hours(cfg, runs):.1f} h", flush=True)
    if args.dry_run:
        for r in runs:
            print(f"  {r['stem']}  devices={','.join(r['devices'])}  {timing(cfg, r)['run_s']:.0f} s")
        return
    out_dir = RESULTS / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    # systemctl stop sends SIGTERM: unwind so the phase goes back to "between" on the way out.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    write_phase(out_dir, "between")
    try:
        store = ROOT / cfg["store"] / "index.json"
        cfg_logged = dict(cfg, rep=args.rep,
                          store_sha256=hashlib.sha256(store.read_bytes()).hexdigest()[:16] if store.exists() else None)
        write_manifest(out_dir, cfg_logged, rep=args.rep)
        failed = run_night(cfg, name, args.rep, args.host or cfg["hub_addr"], out_dir, getpass.getuser())
        write_json(out_dir / f"DONE-r{args.rep}", dict(time=time.time(), rep=args.rep, failed=failed))
        print(f"finished; {len(failed)} failed: {failed}", flush=True)
    finally:
        write_phase(out_dir, "between")


if __name__ == "__main__":
    main()
