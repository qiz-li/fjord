#!/bin/bash
# Fault-injection gate for the three-Pi harness. Run on the hub machine from anywhere in the repo:
#   bash scripts/shared3_gate.sh
# It starts the night watchdog on the gate config, injects one fault at each milestone of finished runs, waits for the
# night to end, runs the validity checker and prints the faults next to the runs it flagged.
#
# Finished runs are counted from the local hub log (one run id per attempt, from the request labels), so no Pi is
# contacted during a run except by the faults meant to hit one. Between-run faults wait until the hub has been quiet
# for BETWEEN_S seconds after a run's last record (and at most 3 s more), which falls after the runner's post-checks
# and before the next run's lead; the watchdog must restart whatever a fault kills.
#
#   1 kill the hub (during a run)              5 stop chrony on a leaf (between runs; restarted after one run)
#   2 kill the runner service (between runs)   6 remove the shaper on the router (during a run)
#   3 kill a leaf's sensor (during a run)      7 one fresh ssh login to a leaf (during a run; a negative test)
#   4 reboot a leaf (during a run; its leaf network state is restored once it answers, between runs)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

NAME=${NAME:-shared3_gate}
REP=${REP:-0}
ROUTER=${ROUTER:-fjord}
LEAF_A=${LEAF_A:-fjord2}
LEAF_B=${LEAF_B:-fjord3}
LEAF_B_ADDR=${LEAF_B_ADDR:-192.168.2.4}
UNIT=${UNIT:-fjord-exp}
IFACE=${IFACE:-eth0}
QUIET_S=${QUIET_S:-4}      # the hub log must be at least this quiet before a between-run fault
BETWEEN_S=${BETWEEN_S:-8}  # ... and this long after the run's last record, to clear the runner's post-checks
INTO_S=${INTO_S:-5}        # a during-run fault waits this long after the run's first record
# Milestones: the number of finished runs (attempts) before each fault.
M1=${M1:-1} M2=${M2:-3} M3=${M3:-5} M4=${M4:-7} M5=${M5:-10} M6=${M6:-13} M7=${M7:-15}

HUBLOG=results/hub-$NAME.jsonl
FAULTS=results/gate-$NAME-r$REP-faults.tsv
NIGHT_OUT=results/night-$NAME-r$REP.out
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=5)
FRESH=(ssh -o BatchMode=yes -o ConnectTimeout=5 -o ControlMaster=no -o ControlPath=none)  # a new login every time
[ "$BETWEEN_S" -lt "$QUIET_S" ] && BETWEEN_S=$QUIET_S
mkdir -p results
GATE_T0=$(date +%s)
: > "$FAULTS"

say() { echo "$(date '+%F %T') gate: $*"; }

# "finished active run_id seconds_into_run idle_s" from the hub log, counting only records since the gate started.
hub_state() {
  uv run --quiet python - "$HUBLOG" "$GATE_T0" "$QUIET_S" <<'PY'
import json, os, sys, time
path, t0, quiet = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
runs, first = [], {}
try:
    idle = time.time() - os.path.getmtime(path)
    with open(path) as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if not isinstance(e, dict) or "label" not in e or (e.get("wall") or 0) < t0:
                continue
            rid = str(e["label"]).split("/")[0]
            if rid not in first:
                first[rid] = e["wall"]
                runs.append(rid)
except FileNotFoundError:
    idle = float("inf")
active = bool(runs) and idle < quiet
into = time.time() - first[runs[-1]] if runs else 0.0
print(len(runs) - int(active), int(active), runs[-1] if runs else "-", f"{into:.0f}", f"{min(idle, 1e9):.1f}")
PY
}

night_alive() { kill -0 "$NIGHT_PID" 2>/dev/null; }

# Waits for a run in progress (at least INTO_S s old) after at least $1 finished runs. Fails if the night ended.
wait_during() {
  local fin act rid into idle
  while night_alive; do
    read -r fin act rid into idle < <(hub_state)
    if [ "$fin" -ge "$1" ] && [ "$act" = 1 ] && [ "$into" -ge "$INTO_S" ]; then CUR=$rid; FIN=$fin; return 0; fi
    sleep 1
  done
  return 1
}

# Waits for the gap between runs after at least $1 finished runs. Fails if the night ended. With $2 = open, any
# longer quiet spell counts too (used to repair a rebooted leaf, when the runner may not be starting runs at all).
wait_between() {
  local fin act rid into idle hi=3
  [ "${2:-}" = open ] && hi=1000000000
  while night_alive; do
    read -r fin act rid into idle < <(hub_state)
    if [ "$fin" -ge "$1" ] && [ "$act" = 0 ] && [ "$rid" != "-" ] \
      && awk -v i="$idle" -v lo="$BETWEEN_S" -v hi="$hi" 'BEGIN {exit !(i >= lo && i < lo + hi)}'; then
      CUR=$rid; FIN=$fin; return 0
    fi
    sleep 1
  done
  return 1
}

# Records a fault: number, when (during|between), the run id current at that moment, description.
record() {
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$(date +%s)" "$1" "$2" "$CUR" "$FIN" "$3" >> "$FAULTS"
  say "fault $1 ($2, run $CUR, $FIN finished): $3"
}

skipped() { printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$(date +%s)" "$1" skipped - - "$2" >> "$FAULTS"; say "fault $1 not injected: the night ended first"; }

say "starting the night watchdog for $NAME, night $REP (output in $NIGHT_OUT)"
nohup caffeinate -dims uv run --group analysis python -m fjord.night "$NAME" --shared --rep "$REP" >> "$NIGHT_OUT" 2>&1 &
NIGHT_PID=$!
CUR=- FIN=0

inject() {
  if wait_during "$M1"; then
    record 1 during "kill -9 the hub"
    pkill -KILL -f "fjord.hub.*hub-$NAME.jsonl" || say "no hub process found"
  else skipped 1 "kill the hub"; return; fi

  if wait_between "$M2"; then
    record 2 between "systemctl kill -s KILL $UNIT on $ROUTER"
    "${SSH[@]}" "$ROUTER" "sudo systemctl kill -s KILL $UNIT" || say "ssh to $ROUTER failed"
  else skipped 2 "kill the runner"; return; fi

  if wait_during "$M3"; then
    record 3 during "pkill -f fjord.uplink on $LEAF_A (planned)"
    "${SSH[@]}" "$LEAF_A" "pkill -f '[f]jord.uplink'" || say "pkill on $LEAF_A found nothing"
  else skipped 3 "kill a leaf's sensor"; return; fi

  if wait_during "$M4"; then
    record 4 during "reboot $LEAF_B"
    timeout 15 "${SSH[@]}" "$LEAF_B" "sudo systemctl reboot" || true
    sleep 20
    until ping -c 1 -t 2 "$LEAF_B_ADDR" >/dev/null 2>&1; do night_alive || break; sleep 2; done
    local tries=0
    while night_alive && [ $tries -lt 10 ]; do
      wait_between 0 open || break
      if "${SSH[@]}" "$LEAF_B" "cd fjord && sudo scripts/pi_uplink.sh leaf"; then
        record 4r between "restored the leaf network state on $LEAF_B after its reboot"
        break
      fi
      tries=$((tries + 1))
    done
  else skipped 4 "reboot a leaf"; return; fi

  if wait_between "$M5"; then
    record 5 between "systemctl stop chrony on $LEAF_A"
    "${SSH[@]}" "$LEAF_A" "sudo systemctl stop chrony" || say "ssh to $LEAF_A failed"
    if wait_between $((FIN + 1)); then
      record 5r between "systemctl start chrony on $LEAF_A"
      "${SSH[@]}" "$LEAF_A" "sudo systemctl start chrony" || say "ssh to $LEAF_A failed"
    else
      say "the night ended with chrony stopped on $LEAF_A; starting it again"
      "${SSH[@]}" "$LEAF_A" "sudo systemctl start chrony" || true
      return
    fi
  else skipped 5 "stop chrony"; return; fi

  if wait_during "$M6"; then
    record 6 during "tc qdisc del dev $IFACE root on $ROUTER"
    "${SSH[@]}" "$ROUTER" "sudo /usr/sbin/tc qdisc del dev $IFACE root" || say "tc on $ROUTER failed"
  else skipped 6 "remove the shaper"; return; fi

  if wait_during "$M7"; then
    record 7 during "one fresh ssh login to $LEAF_A (negative test)"
    "${FRESH[@]}" "$LEAF_A" true || say "login to $LEAF_A failed"
  else skipped 7 "ssh login"; return; fi
}

trap 'say "interrupted; the night keeps running (pid $NIGHT_PID); faults so far in $FAULTS"; exit 130' INT TERM
inject
say "all faults handled; waiting for the night to finish"
wait "$NIGHT_PID"
say "night watchdog exited with $?"

say "running the validity checker"
uv run python -m fjord.uplink_check "$NAME" --rep "$REP" > "results/gate-$NAME-r$REP-check.txt" 2>&1
say "checker exited with $? (full output in results/gate-$NAME-r$REP-check.txt)"

uv run --quiet python - "$FAULTS" "$HUBLOG" "$GATE_T0" "results/runs/$NAME/validity-r$REP.json" "results/runs/$NAME" <<'PY'
import json, re, sys, time
from pathlib import Path
faults_path, hub, t0, verdict_path, runs_dir = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
faults = [ln.rstrip("\n").split("\t") for ln in open(faults_path) if ln.strip()]
first, starts = {}, []
if hub.exists():
    for line in hub.open():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if not isinstance(e, dict) or (e.get("wall") or 0) < t0:
            continue
        if e.get("event") == "start":
            starts.append(e["wall"])
        elif "label" in e:
            first.setdefault(str(e["label"]).split("/")[0], e["wall"])
try:
    invalid = set(json.loads(verdict_path.read_text()).get("invalid_runs", []))
except (OSError, ValueError):
    invalid = None

def stem(rid):
    return re.sub(r"__k\d+$", "", rid)

def status(rid):
    s, k = stem(rid), (re.search(r"__k(\d+)$", rid) or [None, None])[1]
    failed = k is not None and (runs_dir / f"{s}.k{k}.meta.failed.json").exists()
    flag = "?" if invalid is None else ("FLAGGED" if s in invalid else "valid")
    return f"{rid}: stem {flag}" + (", attempt failed and retried" if failed else "")

def ts(w):
    return time.strftime("%F %T", time.localtime(w))

print("\n== injected faults (compare with the checker's flags) ==")
stopped = None
for when, wall, n, phase, rid, fin, what in faults:
    print(f"{when}  fault {n:<2} {phase:<8} after {fin} runs: {what}")
    if phase == "skipped":
        continue
    if phase == "during":
        print(f"      expect flagged: {status(rid)}" if n != "7" else f"      stall should show in the health data of {status(rid)}")
    elif n == "5":
        stopped = float(wall)
    elif n == "5r" and stopped is not None:
        hit = [r for r, w in first.items() if stopped <= w <= float(wall) + 60]
        print("      expect flagged (chrony stopped, and possibly the first run after the restart):")
        for r in hit:
            print(f"        {status(r)}")
    elif n == "2":
        nxt = [r for r, w in first.items() if w >= float(wall)][:1]
        print(f"      expect nothing flagged; the runner restarts" + (f" (next run {status(nxt[0])})" if nxt else ""))
    elif n == "4r":
        print("      runs between the reboot and this restore are expected to fail their route or counter checks")
print("\nhub (re)starts since the gate began: " + (", ".join(ts(w) for w in starts) or "none"))
if invalid is None:
    print(f"no verdict at {verdict_path}")
else:
    print(f"checker flagged {len(invalid)} runs: " + (", ".join(sorted(invalid)) or "none"))
PY
