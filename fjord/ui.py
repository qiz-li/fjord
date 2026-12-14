"""Browser console: start edge runs, follow them live, and reopen past runs.

Stdlib HTTP server on the host. Runs go through the Makefile targets (`make up`,
`make demo`, or `make local-hub` / `make local-edge` with --local), so compose env
and netem shaping stay defined in one place. The edge appends one JSONL line per
request to results/ui-<ts>.jsonl, and the page polls for new lines.
"""

import argparse
import atexit
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from fjord.codec import FORMATS
from fjord.calib import CALIB_IDS, DEFAULT_CALIB
from fjord.edge import RESULTS, stats
from fjord.model import SPLITS

ROOT = Path(__file__).resolve().parent.parent
PAGE = Path(__file__).with_name("ui.html")
WARMUP = 20
RUN_ID = re.compile(r"^[\w.-]+$")
# Imagenette classes by WordNet id, for naming images in the live request list.
CLASS_NAMES = {
    "n01440764": "tench", "n02102040": "springer", "n02979186": "cassette player", "n03000684": "chain saw",
    "n03028079": "church", "n03394916": "French horn", "n03417042": "garbage truck", "n03425413": "gas pump",
    "n03445777": "golf ball", "n03888605": "parachute",
}

# First matching pattern in the combined make output explains a failed run.
HINTS = [
    (r"Cannot connect to the Docker daemon|docker daemon is not running|docker: command not found",
     "Docker isn't running. Start Docker Desktop and try again."),
    (r"pull access denied for fjord|No such image: fjord", "The fjord image isn't built. Run make build."),
    (r"artifacts/(prefix|suffix)_\w+\.pt|calib\.json",
     "Model weights or calibration are missing. Run make weights calib."),
    (r"imagenette2-320", "The Imagenette images are missing. Run make data."),
    (r"Address already in use", "Port 5555 is taken, probably by a hub you started. Stop it and try again."),
    (r"ConnectionRefusedError|Connection refused", "The edge couldn't reach the hub. Check the hub log below."),
]


def read_records(path: Path, since: int = 0) -> list[dict]:
    """Complete lines only: the edge may be mid-write on the last one."""
    try:
        text = path.read_text()
    except FileNotFoundError:
        return []
    lines = text.split("\n")[:-1]
    return [json.loads(line) for line in lines[since:] if line]


def describe(path: Path) -> dict:
    records = read_records(path)
    first = records[0] if records else {}
    fmts = [f for f in FORMATS if any(r["fmt"] == f for r in records)]
    return dict(
        id=path.stem, created=path.stat().st_mtime, rate=first.get("rate"), delay=first.get("delay"),
        split=first.get("split"), calib=first.get("calib"), formats=fmts, requests=len(records),
        n=len({r["sample_id"] for r in records if not r["warmup"]}),
    )


def parse_request(body: dict) -> dict:
    """Validate a start-run request; raises ValueError with a message for the page."""
    split, calib = body.get("split"), body.get("calib", DEFAULT_CALIB)
    formats = [f for f in FORMATS if f in body.get("formats", [])]
    if split not in SPLITS:
        raise ValueError(f"Split must be one of {', '.join(SPLITS)}.")
    if calib not in CALIB_IDS:
        raise ValueError(f"Calibration must be one of {', '.join(CALIB_IDS)}.")
    if not formats or len(formats) != len(body.get("formats", [])):
        raise ValueError(f"Pick at least one format from {', '.join(FORMATS)}.")
    try:
        rate, delay, n = float(body["rate_mbit"]), float(body["delay_ms"]), int(body["n"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("Rate, delay and images must be numbers.") from None
    if not 0.1 <= rate <= 1000:
        raise ValueError("Rate must be between 0.1 and 1000 Mbit/s.")
    if not 0 <= delay <= 1000:
        raise ValueError("Delay must be between 0 and 1000 ms.")
    if not 1 <= n <= 3000:
        raise ValueError("Images must be between 1 and 3000.")
    return dict(split=split, calib=calib, formats=formats, rate_mbit=rate, delay_ms=delay, n=n)


class Runner:
    """At most one run at a time; keeps the active run's phase and log tail."""

    def __init__(self, local: bool):
        self.local = local
        self.lock = threading.Lock()
        self.run: dict | None = None
        self.proc: subprocess.Popen | None = None
        self.hub: subprocess.Popen | None = None
        self.hub_split: str | None = None
        atexit.register(self._stop_hub)

    def start(self, req: dict) -> dict:
        with self.lock:
            if self.run and self.run["phase"] in ("shaping link", "starting hub", "running"):
                raise RuntimeError("A run is already in progress. Stop it first.")
            run_id = f"ui-{time.strftime('%Y%m%d-%H%M%S')}"
            self.run = dict(id=run_id, request=req, phase="starting", error=None, hint=None,
                            log=deque(maxlen=200), started=time.time(), ended=None, phases=[], total=(req["n"] + WARMUP) * len(req["formats"]),
                            local=self.local, stopped=False)
        threading.Thread(target=self._work, args=(self.run,), daemon=True).start()
        return self.public(self.run)

    def stop(self) -> None:
        with self.lock:
            run, proc = self.run, self.proc
            if not run or run["phase"] not in ("shaping link", "starting hub", "running"):
                return
            run["stopped"] = True
        if proc and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
        if not self.local:
            subprocess.run(["make", "-s", "demo-stop"], cwd=ROOT, capture_output=True)

    def status(self, run_id: str) -> dict | None:
        run = self.run
        return self.public(run) if run and run["id"] == run_id else None

    @staticmethod
    def public(run: dict) -> dict:
        keys = ("id", "request", "phase", "error", "hint", "total", "local", "phases")
        elapsed = (run["ended"] or time.time()) - run["started"]
        return {k: run[k] for k in keys} | {"log": list(run["log"]), "elapsed": round(elapsed, 1)}

    @staticmethod
    def _set_phase(run: dict, phase: str) -> None:
        run["phase"] = phase
        run["phases"].append([phase, round(time.time() - run["started"], 1)])

    @staticmethod
    def _log(run: dict, line: str) -> None:
        """Log lines carry seconds since the run started; the edge's closing summary table is dropped."""
        if line.strip() and not line.startswith(("|", "(n=")):
            run["log"].append([round(time.time() - run["started"], 1), line])

    def _make(self, run: dict, target: str, **env) -> int:
        cmd = ["make", "--no-print-directory", target, *(f"{k}={v}" for k, v in env.items())]
        self._log(run, "$ " + " ".join(cmd))
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, start_new_session=True)
        for line in self.proc.stdout:
            self._log(run, line.rstrip())
        return self.proc.wait()

    def _ensure_local_hub(self, run: dict, split: str) -> bool:
        if self.hub and self.hub.poll() is None and self.hub_split == split:
            return True
        self._stop_hub()
        self._set_phase(run, "starting hub")
        self.hub = subprocess.Popen(["make", "--no-print-directory", "local-hub", f"SPLIT={split}"],
                                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, start_new_session=True)
        self.hub_split = split
        for line in self.hub.stdout:  # blocks until the hub prints "listening" or exits
            self._log(run, line.rstrip())
            if "listening" in line:
                threading.Thread(target=self.hub.stdout.read, daemon=True).start()  # keep the pipe drained
                return True
        return False

    def _stop_hub(self) -> None:
        if self.hub and self.hub.poll() is None:
            os.killpg(self.hub.pid, signal.SIGTERM)
            self.hub.wait()
        self.hub = None

    def _work(self, run: dict) -> None:
        req = run["request"]
        args = (f"--out results/{run['id']}.jsonl --calib {req['calib']} --warmup {WARMUP} "
                f"--formats {' '.join(req['formats'])}")
        link = dict(SPLIT=req["split"], N=req["n"], ARGS=args)
        if self.local:
            ok = self._ensure_local_hub(run, req["split"])
            code = 0 if ok else 1
            if ok and not run["stopped"]:
                self._set_phase(run, "running")
                code = self._make(run, "local-edge", **link)
        else:
            self._set_phase(run, "shaping link")
            code = self._make(run, "up", RATE=f"{req['rate_mbit']:g}mbit", DELAY=f"{req['delay_ms']:g}ms",
                              SPLIT=req["split"])
            if code == 0 and not run["stopped"]:
                self._set_phase(run, "running")
                code = self._make(run, "demo", **link)
        run["ended"] = time.time()
        if run["stopped"]:
            self._set_phase(run, "stopped")
        elif code == 0:
            self._set_phase(run, "done")
        else:
            self._set_phase(run, "failed")
            text = "\n".join(line for _, line in run["log"])
            run["error"] = "The run exited with an error."
            run["hint"] = next((h for pat, h in HINTS if re.search(pat, text)), "See the log below.")


def make_handler(runner: Runner):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, status: int, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            parts = url.path.strip("/").split("/")
            if url.path == "/":
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/config":
                return self._send(200, dict(local=runner.local, splits=SPLITS, formats=FORMATS,
                                            calibs=list(CALIB_IDS), warmup=WARMUP, classes=CLASS_NAMES))
            if url.path == "/api/runs":
                runs = [describe(p) for p in sorted(RESULTS.glob("*.jsonl"), key=lambda p: -p.stat().st_mtime)]
                active = runner.run
                if active and not any(r["id"] == active["id"] for r in runs):
                    req = active["request"]  # no records yet, so describe it from the request
                    shaped = not active["local"]
                    runs.insert(0, dict(id=active["id"], created=time.time(), requests=0, n=req["n"],
                                        rate=f"{req['rate_mbit']:g}mbit" if shaped else None,
                                        delay=f"{req['delay_ms']:g}ms" if shaped else None, split=req["split"]))
                return self._send(200, dict(runs=runs, active=runner.public(active) if active else None))
            if len(parts) == 3 and parts[:2] == ["api", "runs"] and RUN_ID.match(parts[2]):
                path = RESULTS / f"{parts[2]}.jsonl"
                live = runner.status(parts[2])
                if not path.exists() and not live:
                    return self._send(404, dict(error="No run with that id."))
                since = int(parse_qs(url.query).get("since", ["0"])[0])
                records = read_records(path)
                return self._send(200, dict(
                    id=parts[2], live=live, total=len(records), records=records[since:],
                    stats=stats(records, list(FORMATS)),
                    meta=describe(path) if path.exists() else None,
                ))
            self._send(404, dict(error="Not found."))

        def do_POST(self):
            if self.path == "/api/runs":
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    return self._send(201, runner.start(parse_request(body)))
                except (ValueError, json.JSONDecodeError) as e:
                    return self._send(400, dict(error=str(e)))
                except RuntimeError as e:
                    return self._send(409, dict(error=str(e)))
            if self.path == "/api/runs/current/stop":
                runner.stop()
                return self._send(200, dict(ok=True))
            self._send(404, dict(error="Not found."))

    return Handler


def _exit_on_term(*_) -> None:
    # Exit normally so atexit stops a local hub; ignore the repeat that uv forwards.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    sys.exit(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--local", action="store_true", help="run hub and edge on the host, unshaped")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(Runner(args.local)))
    mode = "local, unshaped" if args.local else "docker, netem-shaped"
    print(f"fjord console ({mode}): http://{args.host}:{args.port}", flush=True)
    signal.signal(signal.SIGTERM, _exit_on_term)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
