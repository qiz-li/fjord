"""Names, run matrix, real-sensor slots and source ports for the three-Pi shared-uplink experiment (shared3).

One module so that the runner, the sensors, the checks and the analysis agree on every name and number:

- a run is one queue discipline x sensor count x policy x copy in one night (repetition);
- the two leaf Pis each run one real sensor; replay sensors on the router play every other slot;
- every sensor binds a fixed source port whose low 10 bits are its slot (the fair queue maps flows by them) and whose
  high bits change with the attempt index k, so a new attempt never reuses an address pair still in TIME_WAIT.
"""

import random
import re

POLICY_NAMES = ("int2-mse", "int2-p999", "int4", "pull", "pull-load", "jpeg90", "jpeg75", "adaptive")
DISCIPLINES = ("fifo", "fair")
SPORT_BASE = 51200
SPORT_BLOCKS = 14  # 51200 + 1024 * 13 + 1023 = 65535
SLOTS = 1024
DYNAMICS_SLOTS = 8  # real slots in dynamics runs sit below the smallest step

_STEM = re.compile(r"(?P<disc>fifo|fair)__n(?P<n>\d+)__(?P<policy>[a-z0-9-]+)__r(?P<rep>\d+)__c(?P<copy>\d+)(?:__b(?P<buffer>\d+))?")
_DYN = re.compile(r"(?P<disc>fifo|fair)__dyn__(?P<policy>[a-z0-9-]+)__r(?P<rep>\d+)")
_OLD = re.compile(r"n(?P<n>\d+)__(?P<policy>[a-z0-9-]+)__r(?P<rep>\d+)")
_ATTEMPT = re.compile(r"(?P<stem>.+)__k(?P<k>\d+)")


def stem(disc: str, n: int, policy: str, rep: int, copy: int = 0, buffer: int | None = None) -> str:
    """File stem of a run. buffer is given only when it differs from the experiment's main buffer."""
    if disc not in DISCIPLINES:
        raise ValueError(f"unknown discipline {disc!r}")
    if policy not in POLICY_NAMES:
        raise ValueError(f"unknown policy {policy!r}")
    out = f"{disc}__n{n:02d}__{policy}__r{rep}__c{copy}"
    return out + (f"__b{buffer}" if buffer is not None else "")


def dyn_stem(disc: str, policy: str, rep: int) -> str:
    if disc not in DISCIPLINES or policy not in POLICY_NAMES:
        raise ValueError(f"bad dynamics run {disc!r} {policy!r}")
    return f"{disc}__dyn__{policy}__r{rep}"


def run_id(run_stem: str, k: int) -> str:
    """Run id carried in hub labels: the stem plus the attempt index, so retries stay distinct in the hub log."""
    return f"{run_stem}__k{k}"


def parse_run_id(rid: str) -> tuple[str, int | None]:
    m = _ATTEMPT.fullmatch(rid)
    return (m["stem"], int(m["k"])) if m else (rid, None)


def parse_stem(name: str) -> dict | None:
    """Fields of a stem (or of a run id with __k). Also reads the single-Pi form nNN__policy__rR of earlier runs,
    with disc None. None when the name is not a run."""
    name, k = parse_run_id(name)
    if m := _STEM.fullmatch(name):
        return dict(disc=m["disc"], n=int(m["n"]), policy=m["policy"], rep=int(m["rep"]), copy=int(m["copy"]),
                    buffer=int(m["buffer"]) if m["buffer"] else None, dynamics=False, k=k)
    if m := _DYN.fullmatch(name):
        return dict(disc=m["disc"], n=None, policy=m["policy"], rep=int(m["rep"]), copy=0, buffer=None, dynamics=True, k=k)
    if m := _OLD.fullmatch(name):
        return dict(disc=None, n=int(m["n"]), policy=m["policy"], rep=int(m["rep"]), copy=0, buffer=None, dynamics=False, k=k)
    return None


def sport(k: int, slot: int, alt: bool = False, base: int = SPORT_BASE) -> int:
    """Source port of sensor `slot` in attempt k. alt is the reconnect port, 7 blocks away from the main one."""
    if not 0 <= slot < SLOTS:
        raise ValueError(f"slot {slot} out of range")
    return base + SLOTS * ((k + (7 if alt else 0)) % SPORT_BLOCKS) + slot


def sport_base(k: int, alt: bool = False, base: int = SPORT_BASE) -> int:
    """Port of slot 0 in attempt k; sensor s binds sport_base + s."""
    return sport(k, 0, alt, base)


def schedule_seed(seed: int, rep: int, slot: int, copy: int = 0) -> list[int]:
    """Seed of a sensor's schedule. Copy 0 keeps the original [seed, rep, slot]; later copies get fresh draws."""
    return [seed, rep, slot] if copy == 0 else [seed, rep, slot, copy]


def real_slots(n: int, rep: int, devices: list[str], n1_device: dict | None = None, dynamics: bool = False) -> dict[str, int]:
    """{device: slot} of the real sensors in one run.

    With two devices they take slots {2r, 2r+1} mod N (mod 8 in dynamics runs) and swap which takes which every
    repetition, so each device plays both positions and every slot has real and replay frames across nights. N = 1
    runs one device: n1_device[str(rep)] if given, else devices[rep % len(devices)]. A single listed device (per-board
    calibration groups) takes slot 2r mod N."""
    if not devices:
        raise ValueError("no real devices")
    width = DYNAMICS_SLOTS if dynamics else n
    if not dynamics and n == 1:
        name = (n1_device or {}).get(str(rep), devices[rep % len(devices)])
        return {name: 0}
    if len(devices) == 1:
        return {devices[0]: (2 * rep) % width}
    if len(devices) != 2:
        raise ValueError("real_slots handles one or two devices")
    a, b = (2 * rep) % width, (2 * rep + 1) % width
    if rep % 2:
        a, b = b, a
    return {devices[0]: a, devices[1]: b}


def matrix(cfg: dict, rep: int) -> list[dict]:
    """Runs of night `rep`, in a seeded random order that interleaves the disciplines.

    Each group lists disciplines, policies, ns and optionally copies (default 1), buffer_pkts (default the
    experiment's), devices (default the leaves), reps (default every night) and dynamics (bool). A run is a dict with
    stem, disc, n, policy, copy, buffer, devices, dynamics. Duplicate stems are an error."""
    main_buffer = cfg["buffer_pkts"]
    leaves = [leaf["name"] for leaf in cfg["leaves"]]
    runs, seen = [], set()
    for g in cfg["groups"]:
        if "reps" in g and rep not in g["reps"]:
            continue
        buf = g.get("buffer_pkts", main_buffer)
        devices = g.get("devices", leaves)
        for disc in g["disciplines"]:
            for policy in g["policies"]:
                if g.get("dynamics"):
                    s = dyn_stem(disc, policy, rep)
                    runs.append(dict(stem=s, disc=disc, n=max(n for _, n in cfg["dynamics"]["steps"]), policy=policy,
                                     copy=0, buffer=buf, devices=devices, dynamics=True))
                    continue
                for n in g["ns"]:
                    for copy in range(g.get("copies", 1)):
                        s = stem(disc, n, policy, rep, copy, None if buf == main_buffer else buf)
                        runs.append(dict(stem=s, disc=disc, n=n, policy=policy, copy=copy, buffer=buf, devices=devices,
                                         dynamics=False))
    for r in runs:
        if r["stem"] in seen:
            raise ValueError(f"duplicate run {r['stem']}")
        seen.add(r["stem"])
    random.Random(f"{cfg.get('seed', 0)}-{rep}").shuffle(runs)
    return runs


def active_slots(steps: list[list[float]], t_s: float) -> int:
    """Number of active sensors at t_s seconds after the run start in a dynamics run (steps = [[duration_s, n], ...]).
    The last step holds after its end."""
    end = 0.0
    for dur, n in steps:
        end += dur
        if t_s < end:
            return int(n)
    return int(steps[-1][1])
