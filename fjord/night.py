"""Keep an unattended experiment alive, from the hub machine. Run under nohup and caffeinate.

Runs the hub and restarts it if it dies. Starts the runner on the router Pi as a system service, which outlives SSH and
resumes where it stopped, and restarts it if it dies or stops making progress. When the matrix finishes or the time
limit passes, pulls the logs and writes the checks (and, for the edge matrix, the criteria) reports.

Results are never copied during the run, because that traffic would share the measured link. In a shared-uplink night
(--shared) a login to a Pi stalls its sensor, so:
- the health check runs on the router only when its phase file says "between" (the remote command itself reads the
  phase and prints nothing else otherwise), and only after the hub log has gone quiet; it is skipped, never forced;
- the code fingerprints of the hub, the router and every leaf must match before the night starts;
- every hub start seen in the hub log is recorded in results/runs/<name>/hub-starts.jsonl, so the checker can
  invalidate runs that overlap one.

    python -m fjord.night shared3 --shared --rep 0 --hours 9.5
    python -m fjord.night night --hours 9.5
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from fjord.experiment import code_fingerprint

ROOT = Path(__file__).resolve().parent.parent
PI, HUB_IP, IFACE, UNIT = "fjord", "192.168.2.1", "eth0", "fjord-exp"
STALL_S = 1200
MAX_START_FAILS = 3
MAX_CRASHES = 5
HUB_POLL_S = 5
PHASE_WAIT_S = 900


class Log:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, msg: str) -> None:
        line = f"{time.strftime('%F %T')} {msg}"
        print(line, flush=True)
        with self.path.open("a") as f:
            f.write(line + "\n")


class Night:
    """Where things are, from the experiment's config: router, leaves, hub address, interface, rep."""

    def __init__(self, name: str, cfg: dict, shared: bool, rep: int | None):
        router = cfg.get("router") or {}
        self.name, self.cfg, self.shared, self.rep = name, cfg, shared, rep
        self.pi = router.get("name", PI)
        self.hub_ip = cfg.get("hub_addr", HUB_IP)
        self.iface = cfg.get("iface", IFACE)
        self.leaves = [leaf["name"] for leaf in cfg.get("leaves", [])] if shared else []
        self.remote_root = cfg.get("remote_root", "fjord")
        self.remote_python = cfg.get("remote_python", ".venv/bin/python")

    @property
    def runner_log(self) -> str:
        return f"{self.name}-runner.log" if self.rep is None else f"{self.name}-runner-r{self.rep}.log"

    @property
    def done_file(self) -> str:
        return "DONE" if self.rep is None else f"DONE-r{self.rep}"

    @property
    def runs_dir(self) -> str:
        return f"{self.remote_root}/results/runs/{self.name}"


def load_config(name: str) -> dict:
    path = ROOT / "experiments" / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def ssh(cmd: str, timeout: float = 30, host: str = PI) -> tuple[int, str]:
    try:
        # One kept-open connection per host: a fresh login costs a Pi a burst of CPU, which shows up as a slow frame.
        p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ControlMaster=auto", "-o", "ControlPersist=900",
                            "-o", "ControlPath=~/.ssh/fjord-%C", host, cmd], capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.SubprocessError as e:
        return 255, str(e)


def hub_log(name: str) -> Path:
    return ROOT / "results" / f"hub-{name}.jsonl"


class HubStarts:
    """Follows the hub log from its current end (it is shared by every night of a matrix) and appends each
    {"event": "start"} line to results/runs/<name>/hub-starts.jsonl."""

    def __init__(self, name: str, log_path: Path | None = None, out: Path | None = None):
        self.path = log_path or hub_log(name)
        self.out = out or ROOT / "results" / "runs" / name / "hub-starts.jsonl"
        self.pos = self.path.stat().st_size if self.path.exists() else 0
        self.partial = ""

    def poll(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open() as f:
            f.seek(self.pos)
            chunk = f.read()
            self.pos = f.tell()
        lines = (self.partial + chunk).split("\n")
        self.partial = lines.pop()  # an unfinished last line is read again next time
        starts = []
        for line in lines:
            if '"start"' not in line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("event") == "start":
                starts.append(dict(rec, seen=time.time()))
        if starts:
            self.out.parent.mkdir(parents=True, exist_ok=True)
            with self.out.open("a") as f:
                f.writelines(json.dumps(s) + "\n" for s in starts)
        return starts


def start_hub(log: Log, split: str, shared: str | None = None, host: str = HUB_IP) -> subprocess.Popen:
    log(f"starting hub on {host}")
    out = (ROOT / "results" / "night-hub.log").open("a")
    extra = ["--shared", "--log", str(hub_log(shared))] if shared else []
    return subprocess.Popen([sys.executable, "-m", "fjord.hub", "--host", host, "--split", split, *extra], cwd=ROOT, stdout=out, stderr=out)


def wait_for_quiet(path: Path, quiet_s: float = 4.0, limit_s: float = 400.0, tend=None) -> bool:
    """Wait until the hub has logged nothing for a while, so a health check lands between runs, not inside one.
    tend() is called while waiting (to keep watching the hub)."""
    end = time.time() + limit_s
    while time.time() < end:
        if not path.exists() or time.time() - path.stat().st_mtime >= quiet_s:
            return True
        if tend:
            tend()
        time.sleep(0.5)
    return False


def fingerprint_command(night: Night) -> str:
    return (f"cd {night.remote_root} && {night.remote_python} -c "
            "'from fjord.experiment import code_fingerprint as f; print(f())'")


def check_fingerprints(night: Night, log: Log) -> bool:
    """The hub's code fingerprint must equal the router's and every leaf's."""
    local, ok = code_fingerprint(), True
    for host in [night.pi, *night.leaves]:
        code, out = ssh(fingerprint_command(night), timeout=90, host=host)
        remote = out.splitlines()[-1] if out else ""
        log(f"code fingerprint: hub {local}, {host} {remote}")
        ok = ok and remote == local
    return ok


def start_runner(night: Night, log: Log, module: str = "fjord.experiment") -> int:
    home = f"/home/fjord/{night.remote_root}"
    rep = f" --rep {night.rep}" if night.rep is not None else ""
    log_path = f"{home}/results/{night.runner_log}"
    cmd = (f"sudo systemctl reset-failed {UNIT} 2>/dev/null; sudo systemd-run --unit={UNIT} --uid=fjord --working-directory={home} "
           f"--property=Restart=on-failure --property=RestartSec=30 --property=StandardOutput=append:{log_path} "
           f"--property=StandardError=append:{log_path} "
           f"{home}/.venv/bin/python -m {module} experiments/{night.name}.json --host {night.hub_ip}{rep}")
    code, out = ssh(cmd, host=night.pi)
    log(f"started runner: exit {code} {out[:300]}")
    return code


def phase_guard(night: Night) -> str:
    """Shell prefix that stops the remote command (printing only 'phase-running') unless the phase is "between".
    A missing phase file means no runner has started yet."""
    p = f"{night.runs_dir}/phase.json"
    return f"if [ -e {p} ] && ! grep -q '\"between\"' {p}; then echo phase-running; exit 0; fi; "


def status_command(night: Night) -> str:
    d, rl = night.runs_dir, f"{night.remote_root}/results/{night.runner_log}"
    cmd = (f"systemctl is-active {UNIT}; test -e {d}/{night.done_file} && echo done || echo running; ls {d}/*.jsonl 2>/dev/null | grep -v manifest | grep -vc hub-starts; "
           f"newest=$(ls -t {d}/* 2>/dev/null | head -1); [ -n \"$newest\" ] || newest={rl}; echo $(( $(date +%s) - $(stat -c %Y \"$newest\" 2>/dev/null || echo 0) )); "
           f"vcgencmd measure_temp; vcgencmd get_throttled; df -h / | tail -1 | awk '{{print $4}}'; systemctl show -p NRestarts --value {UNIT}; tail -1 {rl} | cut -c1-90")
    return phase_guard(night) + cmd if night.shared else cmd


def parse_status(out: str) -> dict | None:
    f = out.splitlines()
    if f[:1] == ["phase-running"]:
        return dict(phase="running")
    if len(f) < 8:
        return None
    try:
        return dict(phase="between", active=f[0], done=f[1] == "done", finished=int(f[2]), idle_s=int(f[3]), temp=f[4],
                    throttled=f[5], free=f[6], restarts=int(f[7] or 0), last=f[8] if len(f) > 8 else "")
    except ValueError:
        return None


def status(night: Night) -> dict | None:
    """The router's state; {'phase': 'running'} without any check while a run is in progress; None if unreachable."""
    code, out = ssh(status_command(night), host=night.pi)
    return None if code == 255 else parse_status(out)


def wait_between(night: Night, log: Log, limit_s: float = PHASE_WAIT_S) -> bool:
    """Before touching the Pis at start-up: wait until no run is in progress (e.g. a runner left by an earlier watchdog)."""
    end = time.time() + limit_s
    while time.time() < end:
        code, out = ssh(phase_guard(night) + "echo between", host=night.pi)
        if code != 255 and out.splitlines()[-1:] == ["between"]:
            return True
        log("a run is in progress (or the router is unreachable); waiting before any check")
        time.sleep(15)
    return False


def stop_command(night: Night) -> str:
    return f"sudo systemctl stop {UNIT}; sudo tc qdisc del dev {night.iface} root 2>/dev/null; true"


def abort(night: Night, hub: subprocess.Popen | None, log: Log, why: str) -> None:
    log(f"ABORT: {why}")
    ssh(stop_command(night), host=night.pi)
    if hub:
        hub.terminate()
    (ROOT / "results" / f"night-{night.name}.finished").write_text(f"{time.strftime('%F %T')} ABORT: {why}\n")
    sys.exit(3)


def finish_steps(night: Night) -> tuple[tuple[str, list[str]], ...]:
    if night.shared:  # health checks only: scoring is a separate, deliberate step
        rep = ["--rep", str(night.rep)] if night.rep is not None else []
        return (("check", [sys.executable, "-m", "fjord.uplink_check", night.name, *rep]),)
    return (("preflight", [sys.executable, "-m", "fjord.preflight", night.name]), ("criteria", [sys.executable, "-m", "fjord.criteria", night.name]),
            ("analyze", [sys.executable, "-m", "fjord.analyze", night.name]))


def finish(night: Night, log: Log) -> None:
    log("pulling results")
    name = night.name
    subprocess.run(["rsync", "-a", f"{night.pi}:{night.runs_dir}/", str(ROOT / "results" / "runs" / name) + "/"], check=False)
    subprocess.run(["rsync", "-a", f"{night.pi}:{night.remote_root}/results/{night.runner_log}", str(ROOT / "results") + "/"], check=False)
    suffix = "" if night.rep is None else f"-r{night.rep}"
    for label, cmd in finish_steps(night):
        with (ROOT / "results" / f"night-{name}{suffix}-{label}.log").open("w") as f:
            code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        log(f"{label}: exit {code}")


def setup_shared(night: Night, hub: subprocess.Popen, log: Log) -> None:
    """Router forwarding, the replay namespace and counters on the router; the hub route on each leaf. Between runs only."""
    for host, mode in [(night.pi, "router"), *((leaf, "leaf") for leaf in night.leaves)]:
        code, out = ssh(f"cd {night.remote_root} && sudo scripts/pi_uplink.sh {mode}", timeout=120, host=host)
        log(f"pi_uplink.sh {mode} on {host}: exit {code} {out[:200]}")
        if code:
            abort(night, hub, log, f"{host} could not be set up as {mode}")


RERUN_MIN_S = 900  # at least this much of the time limit must remain to start the re-run pass


def rerun_invalid(night: "Night", log: "Log", deadline: float) -> bool:
    """Re-run once, at the end of the night, every run the checker found invalid (decided on health checks only).

    The first verdict is kept as pass1-validity-r<rep>.json; the invalid runs' files are moved on the router into
    invalid-pass1/ (kept as evidence), so the runner's matrix redoes exactly those runs, and DONE is cleared."""
    if night.rep is None:
        return False
    local = ROOT / "results" / "runs" / night.name
    verdict = local / f"validity-r{night.rep}.json"
    if not verdict.exists():
        log("no verdict after the first pass; nothing to re-run")
        return False
    bad = json.loads(verdict.read_text()).get("invalid_runs", [])
    if not bad:
        return False
    if time.time() > deadline - RERUN_MIN_S:
        log(f"{len(bad)} invalid runs, but too little time is left for a re-run pass")
        return False
    verdict.rename(local / f"pass1-validity-r{night.rep}.json")
    names = " ".join(f"{b}.jsonl {b}.meta.json" for b in bad)
    code, out = ssh(f"cd {night.runs_dir} && mkdir -p invalid-pass1 && for f in {names}; do [ -e $f ] && mv $f invalid-pass1/; done; "
                    f"rm -f {night.done_file}", timeout=60, host=night.pi)
    for b in bad:  # the local copies too, so the second check sees only the re-run
        for ext in (".jsonl", ".meta.json"):
            f = local / f"{b}{ext}"
            if f.exists():
                (local / "invalid-pass1").mkdir(exist_ok=True)
                f.rename(local / "invalid-pass1" / f.name)
    log(f"re-running {len(bad)} invalid runs once: {', '.join(bad)} (move exit {code} {out[:120]})")
    return code == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--hours", type=float, default=9.5)
    ap.add_argument("--split", default="layer2")
    ap.add_argument("--check-every-s", type=float, default=600)
    ap.add_argument("--shared", action="store_true", help="a shared-uplink matrix: shared hub, fjord.uplink_run on the router")
    ap.add_argument("--rep", type=int, default=None, help="the night (repetition) of a shared-uplink matrix")
    args = ap.parse_args()
    if args.shared and args.rep is None:
        ap.error("--shared needs --rep")
    night = Night(args.name, load_config(args.name), args.shared, args.rep)
    module = "fjord.uplink_run" if args.shared else "fjord.experiment"
    shared = args.name if args.shared else None
    suffix = "" if args.rep is None else f"-r{args.rep}"
    log = Log(ROOT / "results" / f"night-{args.name}{suffix}.log")
    deadline = time.time() + args.hours * 3600

    if args.shared and not wait_between(night, log):
        log("ABORT: the router never left a run")
        sys.exit(2)
    if not check_fingerprints(night, log):
        log("ABORT: the hub and the Pis are not running the same code")
        sys.exit(2)

    starts = HubStarts(args.name) if shared else None
    hub = start_hub(log, args.split, shared, night.hub_ip)
    if shared:
        setup_shared(night, hub, log)
    time.sleep(10)

    def tend() -> None:
        nonlocal hub
        if starts:
            for s in starts.poll():
                log(f"hub start seen: {json.dumps(s)}")
        if hub.poll() is not None:
            log(f"hub exited with {hub.returncode}, restarting")
            hub = start_hub(log, args.split, shared, night.hub_ip)

    if start_runner(night, log, module) not in (0, 255):
        abort(night, hub, log, "the runner could not be started")
    def watch() -> None:
        """Tend hub and runner until the matrix is done or the time limit is reached."""
        nonlocal hub
        stalled_restarts = start_fails = crash_base = last_finished = 0
        unreachable_since = None
        while True:
            next_check = time.time() + args.check_every_s
            while time.time() < next_check:
                time.sleep(min(HUB_POLL_S, args.check_every_s))
                tend()
            if shared and not wait_for_quiet(hub_log(shared), tend=tend):
                log("hub never went quiet; skipping this check")
                s = dict(phase="running")
            else:
                s = status(night)
            if s is None:
                unreachable_since = unreachable_since or time.time()
                log(f"router unreachable for {time.time() - unreachable_since:.0f} s")
            elif s["phase"] == "running":
                unreachable_since = None
                log("a run is in progress; no check")
            else:
                unreachable_since = None
                log(json.dumps(s))
                if s["done"]:
                    log("matrix finished")
                    break
                if s["finished"] > last_finished:
                    last_finished, crash_base, start_fails = s["finished"], s["restarts"], 0
                if s["restarts"] - crash_base >= MAX_CRASHES:
                    abort(night, hub, log, f"runner crashed {s['restarts'] - crash_base} times without finishing a run")
                if s["active"] not in ("active", "activating"):
                    log(f"runner is {s['active']}, restarting")
                    code = start_runner(night, log, module)
                    start_fails = start_fails + 1 if code not in (0, 255) else 0
                    if start_fails >= MAX_START_FAILS:
                        abort(night, hub, log, f"runner failed to start {start_fails} times in a row")
                elif s["active"] == "active" and s["idle_s"] > STALL_S:
                    stalled_restarts += 1
                    log(f"no progress for {s['idle_s']} s, restart {stalled_restarts}")
                    ssh(f"sudo systemctl restart {UNIT} 2>/dev/null || true", host=night.pi)
            if time.time() > deadline:
                log("time limit reached; stopping the runner, finished runs are kept")
                ssh(stop_command(night), host=night.pi)
                break

    watch()
    if starts:
        starts.poll()
    finish(night, log)
    if shared and rerun_invalid(night, log, deadline):
        if start_runner(night, log, module) not in (0, 255):
            log("the runner could not be restarted for the re-run pass; keeping the first verdict")
        else:
            watch()
            if starts:
                starts.poll()
            finish(night, log)
    hub.terminate()
    (ROOT / "results" / f"night-{args.name}{suffix}.finished").write_text(time.strftime("%F %T") + "\n")
    log("done")


if __name__ == "__main__":
    main()
