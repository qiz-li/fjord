"""Run an experiment matrix on the edge: every config on every trace, repeated, in a fixed random order.

Each run replays the same trace over the same inputs in the same order, so configs differ only in what
they send. Built to run unattended:
- Each repetition covers every condition before the next starts, so stopping early still leaves full coverage.
- Finished runs are skipped, so a restart resumes where it stopped.
- Before each run it waits for the hub; a failed run is retried, then recorded, never silently dropped.
- A manifest records exactly what ran. Logs go to results/runs/<name>/<trace>__<config>__r<rep>.jsonl.

The manifest, hub wait and cool-down helpers are shared with the shared-uplink runner (fjord.uplink_run), which also
records the other Pis through fjord.remote.
"""

import argparse
import hashlib
import json
import platform
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

from fjord import remote
from fjord.trace import TRACES, duration, load

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MAX_ATTEMPTS = 3
HASHED = ("scripts/pi_tune.sh", "/boot/firmware/config.txt")
# Run by each other Pi from its repo directory: one JSON line, nothing heavy imported.
DEVICE_INFO_PY = "import json; from fjord.experiment import device_info; print(json.dumps(device_info()))"


def groups(cfg: dict) -> list[dict]:
    return cfg.get("groups") or [{"traces": cfg["traces"], "configs": cfg["configs"], "reps": cfg.get("reps", 3)}]


def matrix(cfg: dict) -> list[tuple[str, dict, int]]:
    """All of repetition 0, then all of repetition 1, and so on, shuffled within each by a fixed seed."""
    rng = random.Random(cfg.get("seed", 0))
    out = []
    for rep in range(max(g.get("reps", cfg.get("reps", 3)) for g in groups(cfg))):
        for g in groups(cfg):
            if rep < g.get("reps", cfg.get("reps", 3)):
                runs = [(t, c, rep) for t in g["traces"] for c in g["configs"]]
                rng.shuffle(runs)
                out += runs
    return out


def edge_args(cfg: dict, c: dict, trace_name: str, rep: int, out: Path, host: str) -> list[str]:
    args = [sys.executable, "-m", "fjord.edge", "--host", host, "--split", cfg.get("split", "layer2"),
            "--samples", cfg.get("samples", "dev"), "--warmup", str(cfg.get("warmup", 5)),
            "--trace", str(TRACES / f"{trace_name}.csv"), "--out", str(out),
            "--run-id", f"{trace_name}-{c['id']}-{rep}", "--config-id", c["id"],
            "--delta-pp", str(c.get("delta_pp", cfg.get("delta_pp", 1.0))),
            "--deadline-ms", str(c.get("deadline_ms", cfg.get("deadline_ms", 400)))]
    if "calib" in cfg:
        args += ["--calib", cfg["calib"]]
    args += ["--policy", c["policy"]] if "policy" in c else ["--formats", *c["formats"]]
    if "zlib_level" in cfg:
        args += ["--zlib-level", str(cfg["zlib_level"])]
    if "tau" in c:
        args += ["--tau", str(c["tau"])]
    if "stream_window" in c:
        args += ["--stream-window", str(c["stream_window"])]
    if "prog_deadline_ms" in c:
        args += ["--prog-deadline-ms", str(c["prog_deadline_ms"])]
    for flag in ("naive_estimator", "no_hysteresis", "allow_local"):
        if c.get(flag):
            args.append("--" + flag.replace("_", "-"))
    return args


def code_hashes(root: Path = ROOT) -> dict[str, str]:
    """What a run depends on. Mac and edge must agree on all of these."""
    files = [*sorted((root / "fjord").glob("*.py")), *sorted((root / "traces").glob("*.csv")), *sorted((root / "experiments").glob("*.json")),
             root / "uv.lock", root / "artifacts" / "calib.json", root / "artifacts" / "knowledge.json"]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in files if p.exists()}


def code_fingerprint(root: Path = ROOT) -> str:
    return hashlib.sha256(json.dumps(code_hashes(root), sort_keys=True).encode()).hexdigest()[:16]


def command_output(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


THROTTLED = Path("/sys/devices/platform/soc/soc:firmware/get_throttled")


def node_state() -> dict:
    """Temperature, clock and throttle flags from sysfs (no forks, no torch). Empty off a Pi."""
    out = {}
    try:
        out["pi_temp_c"] = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
        out["pi_clock_hz"] = int(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").read_text()) * 1000
    except (OSError, ValueError):
        return out
    try:
        out["throttled_flags"] = hex(int(THROTTLED.read_text().strip(), 16))
    except (OSError, ValueError):
        out["throttled_flags"] = "unknown"
    return out


def sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def device_info(root: Path = ROOT) -> dict:
    """What a device runs: code, kernel, board, clock settings and the tuning files, as DEVICE_INFO_PY prints it on another Pi."""
    return dict(fingerprint=code_fingerprint(root), kernel=platform.release(),
                model=command_output("cat", "/proc/device-tree/model").rstrip("\x00"),
                governor=command_output("cat", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                arm_freq=command_output("vcgencmd", "get_config", "arm_freq"),
                pi_tune_sha256=sha256_file(root / HASHED[0]), config_txt_sha256=sha256_file(Path(HASHED[1])))


def remote_device_info(cfg: dict, host: str, timeout_s: float = 120.0) -> dict:
    """device_info of another Pi, through fjord.remote (only between runs). {'error': ...} when it cannot be read."""
    cmd = f"cd {cfg.get('remote_root', 'fjord')} && {remote.quote([cfg.get('remote_python', '.venv/bin/python'), '-c', DEVICE_INFO_PY])}"
    r = remote.run(host, cmd, timeout_s=timeout_s)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return dict(error=f"exit {r.returncode}: {(r.stderr or r.stdout or '').strip()[:300]}")


def write_manifest(out_dir: Path, cfg: dict, rep: int | None = None, devices: list[dict] | None = None) -> None:
    """Append one entry per device to manifest.jsonl (manifest-r<rep>.jsonl for one night of a shared-uplink run):
    this machine first, then each listed device ({name, addr}; default the config's leaves) read over ssh."""
    path = out_dir / ("manifest.jsonl" if rep is None else f"manifest-r{rep}.jsonl")
    local = dict(time=time.time(), device=(cfg.get("router") or {}).get("name", platform.node()), rep=rep, **device_info(),
                 hashes=code_hashes(), config=cfg, python=sys.version.split()[0], node=node_state())
    if rep is None:  # the edge runner computes with torch; the shared-uplink runner stays small and never imports it
        import torch

        local.update(torch=torch.__version__, torch_threads=torch.get_num_threads())
    entries = [local]
    for d in cfg.get("leaves", []) if devices is None else devices:
        entries.append(dict(time=time.time(), device=d["name"], rep=rep, **remote_device_info(cfg, d.get("addr", d["name"]))))
    with path.open("a") as f:  # appended, so a restart mid-run shows up
        for e in entries:
            f.write(json.dumps(e) + "\n")


def reset_shaping(iface: str) -> None:
    """Leave no netem behind, so nothing inherits the last run's link."""
    subprocess.run(["sudo", "-n", "tc", "qdisc", "del", "dev", iface, "root"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait_for_hub(host: str, port: int = 5555) -> None:
    """Block until the hub accepts a connection. Better a pause than a matrix of failed runs."""
    waited = 0
    while True:
        try:
            socket.create_connection((host, port), timeout=5).close()
            if waited:
                print(f"  hub back after {waited} s", flush=True)
            return
        except OSError:
            if waited % 300 == 0:
                print(f"  waiting for hub at {host}:{port} ({waited} s)", flush=True)
            time.sleep(10)
            waited += 10


def remote_temp_c(host: str) -> float | None:
    r = remote.run(host, "cat /sys/class/thermal/thermal_zone0/temp", timeout_s=15)
    try:
        return int(r.stdout.strip()) / 1000
    except ValueError:
        return None


def cool_down(limit_c: float | None, timeout_s: float = 600, hosts: list[str] | tuple[str, ...] = ()) -> None:
    """Wait until this Pi and every host in hosts (read over ssh, so only between runs) are at or below limit_c."""
    if limit_c is None:
        return
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        temps = [node_state().get("pi_temp_c"), *(remote_temp_c(h) for h in hosts)]
        if all(t is None or t <= limit_c for t in temps):
            return
        time.sleep(5)
    print(f"warning: still above {limit_c} C after {timeout_s:.0f} s; starting anyway", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--host", default="192.168.2.1")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    name = args.config.stem
    out_dir = RESULTS / "runs" / name
    runs = matrix(cfg)
    total_s = sum(duration(load(TRACES / f"{t}.csv")) for t, _, _ in runs)
    print(f"{name}: {len(runs)} runs, at least {total_s / 3600:.1f} h of trace time", flush=True)
    if args.dry_run:
        return
    iface = cfg.get("iface", "eth0")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(out_dir, cfg)
    # Real MTU-sized packets, so netem shapes what is actually on the wire. Harmless if unsupported.
    subprocess.run(["sudo", "-n", "ethtool", "-K", iface, "tso", "off", "gso", "off", "gro", "off"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    failed = []
    for i, (t, c, r) in enumerate(runs, 1):
        out = out_dir / f"{t}__{c['id']}__r{r}.jsonl"
        if out.exists():
            continue
        tmp = out.with_suffix(".partial")
        for attempt in range(1, MAX_ATTEMPTS + 1):
            reset_shaping(iface)
            cool_down(cfg.get("cool_below_c"))
            wait_for_hub(args.host)
            print(f"[{i}/{len(runs)}] {out.name} attempt {attempt} {node_state()}", flush=True)
            done = subprocess.run(edge_args(cfg, c, t, r, tmp, args.host), cwd=ROOT, stdout=subprocess.DEVNULL)
            if done.returncode == 0:
                tmp.rename(out)
                break
            print(f"  failed with exit code {done.returncode}", flush=True)
        else:
            failed.append(out.name)
            tmp.rename(out.with_suffix(".failed"))
    reset_shaping(iface)
    (out_dir / "DONE").write_text(json.dumps(dict(time=time.time(), failed=failed)))
    print(f"finished; {len(failed)} failed: {failed}", flush=True)


if __name__ == "__main__":
    main()
