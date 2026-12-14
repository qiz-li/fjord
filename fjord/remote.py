"""ssh to the other Pis for the shared-uplink runs.

Logins to a Pi stall its model by 150-500 ms, so no new session may start on any Pi while a run is in progress. The
runner therefore talks to the leaves only before a run's lead time and after the run, and starts each leaf's sensor
process before the lead; these helpers keep one multiplexed connection per host and bound every remote command with
the remote host's own `timeout`, so a killed local ssh never leaves a sensor running on a leaf.
"""

import shlex
import subprocess
from pathlib import Path

SSH_OPTS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "ControlMaster=auto",
            "-o", "ControlPath=~/.ssh/cm-fjord-%r@%h:%p", "-o", "ControlPersist=900", "-o", "ServerAliveInterval=15")


def quote(command: str | list[str]) -> str:
    return command if isinstance(command, str) else shlex.join(command)


def with_timeout(command: str | list[str], limit_s: float) -> str:
    """The command bounded on the remote host: SIGTERM after limit_s, SIGKILL 5 s later."""
    return f"timeout -k 5 {int(round(limit_s))} {quote(command)}"


def ssh_argv(host: str, command: str | list[str]) -> list[str]:
    return ["ssh", *SSH_OPTS, host, quote(command)]


def run(host: str, command: str | list[str], timeout_s: float = 30.0) -> subprocess.CompletedProcess:
    """Run a command on host and wait. Never raises on a nonzero exit or timeout; returncode -9 on a local timeout."""
    try:
        return subprocess.run(ssh_argv(host, command), capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as e:
        return subprocess.CompletedProcess(e.cmd, -9, e.stdout or "", e.stderr or "")


def popen(host: str, command: str | list[str], limit_s: float, stdout, stderr=subprocess.STDOUT) -> subprocess.Popen:
    """Start a long-running command on host, bounded there by limit_s."""
    return subprocess.Popen(ssh_argv(host, with_timeout(command, limit_s)), stdout=stdout, stderr=stderr)


def open_master(host: str) -> bool:
    """Make sure the multiplexed connection to host is up (call before a run's lead, never during a run)."""
    return run(host, "true", timeout_s=15).returncode == 0


def pkill(host: str, pattern: str) -> bool:
    """Kill every process matching pattern on host; True if none is left afterwards."""
    q = shlex.quote(pattern)
    r = run(host, f"pkill -f {q}; sleep 0.5; pkill -9 -f {q}; sleep 0.2; ! pgrep -f {q}", timeout_s=20)
    return r.returncode == 0


def fetch(host: str, remote_path: str, local_path: Path, timeout_s: float = 60.0) -> bool:
    """Copy a remote file to local_path through the existing connection (cat over ssh)."""
    r = subprocess.run(ssh_argv(host, f"cat {shlex.quote(remote_path)}"), capture_output=True, timeout=timeout_s)
    if r.returncode != 0:
        return False
    Path(local_path).write_bytes(r.stdout)
    return True
