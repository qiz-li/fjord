"""Router and leaf network state for the shared-uplink runs.

The router (fjord) shapes only experiment traffic: TCP to the hub's ports enters one htb class (5 Mbit/s), then a
netem delay line (10 ms, limit 10000) and a leaf queue that is either a FIFO (pfifo limit B) or a per-sensor fair queue
(sfq limit B depth 127 divisor 1024 quantum 1514 perturb 0, with flows mapped to slots by the low 10 bits of the
source port). Pure parsers are kept apart from the commands that read the system, so the checks can be unit-tested.

The admin tools live in /usr/sbin on the Pis, which is not on an ordinary user's PATH, so they are called by path.
"""

import ipaddress
import json
import re
import subprocess

TC, NFT, SYSCTL, ETHTOOL = "/usr/sbin/tc", "/usr/sbin/nft", "/usr/sbin/sysctl", "/usr/sbin/ethtool"
SUDO = ("sudo", "-n")

ROOT, SHAPED, BULK, NETEM, LEAF = "1:", "1:10", "1:20", "20:", "30:"
DEFAULT_CLASS = "0x20"  # htb reads `default 20` as hex
BULK_RATE_BIT = 1_000_000_000
MTU_FRAME = 1514  # burst, cburst and quantum of the shaped class; the sfq quantum
NETEM_LIMIT = 10000
SFQ = dict(depth=127, divisor=1024, quantum=MTU_FRAME, perturb=0)
FLOW_MASK = 0x3FF  # the fair queue's slot: the low 10 bits of the source port
BURST_TOL = 0.02  # tc stores burst as a time at the class rate, so it reads back a few bytes off


def _num(x: float) -> str:
    return f"{x:g}"


def tree_commands(iface: str, discipline: str, buffer_pkts: int, rate_mbit: float, delay_ms: float, hub_addr: str,
                  ports: list[int]) -> list[list[str]]:
    """tc argv lists (without sudo) that replace the root qdisc on iface with the shaped tree.

    The first command deletes the old root and may fail harmlessly when there is nothing to delete."""
    if discipline not in ("fifo", "fair"):
        raise ValueError(f"unknown discipline {discipline!r}")
    dev = ["dev", iface]
    rate = f"{_num(rate_mbit)}mbit"
    out = [["tc", "qdisc", "del", *dev, "root"],
           ["tc", "qdisc", "add", *dev, "root", "handle", ROOT, "htb", "default", "20"],
           ["tc", "class", "add", *dev, "parent", ROOT, "classid", BULK, "htb", "rate", "1gbit", "quantum", "60000"],
           ["tc", "class", "add", *dev, "parent", ROOT, "classid", SHAPED, "htb", "rate", rate, "ceil", rate,
            "burst", str(MTU_FRAME), "cburst", str(MTU_FRAME), "quantum", str(MTU_FRAME)]]
    for port in ports:
        out.append(["tc", "filter", "add", *dev, "parent", ROOT, "protocol", "ip", "prio", "1", "u32",
                    "match", "ip", "dst", f"{hub_addr}/32", "match", "ip", "protocol", "6", "0xff",
                    "match", "ip", "dport", str(port), "0xffff", "flowid", SHAPED])
    out.append(["tc", "qdisc", "add", *dev, "parent", SHAPED, "handle", NETEM, "netem", "delay", f"{_num(delay_ms)}ms",
                "limit", str(NETEM_LIMIT)])
    if discipline == "fifo":
        out.append(["tc", "qdisc", "add", *dev, "parent", "20:1", "handle", LEAF, "pfifo", "limit", str(buffer_pkts)])
    else:
        out.append(["tc", "qdisc", "add", *dev, "parent", "20:1", "handle", LEAF, "sfq", "limit", str(buffer_pkts),
                    "depth", str(SFQ["depth"]), "divisor", str(SFQ["divisor"]), "quantum", str(SFQ["quantum"]),
                    "perturb", "0"])
        out.append(["tc", "filter", "add", *dev, "parent", LEAF, "protocol", "ip", "prio", "1", "handle", "1", "flow",
                    "map", "key", "proto-src", "and", hex(FLOW_MASK), "baseclass", "30:1"])
    return out


def _sudo(argv: list[str]) -> list[str]:
    tool = {"tc": TC, "nft": NFT, "sysctl": SYSCTL, "ethtool": ETHTOOL}.get(argv[0], argv[0])
    return [*SUDO, tool, *argv[1:]]


def apply_tree(cfg: dict, discipline: str, buffer_pkts: int) -> None:
    """Run tree_commands with sudo -n for cfg (iface, rate_mbit, delay_ms, router/hub address, hub_ports)."""
    cmds = tree_commands(cfg.get("iface", "eth0"), discipline, buffer_pkts, cfg["rate_mbit"], cfg["delay_ms"],
                         cfg["hub_addr"], list(cfg["hub_ports"]))
    subprocess.run(_sudo(cmds[0]), capture_output=True, text=True)  # nothing to delete is fine
    for argv in cmds[1:]:
        r = subprocess.run(_sudo(argv), capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{' '.join(argv)}: {r.stderr.strip() or r.returncode}")


# --- Reading the tree ---------------------------------------------------------------------------------------------

def _rate_bit(x) -> int | None:
    """A rate from tc JSON as bits/s. Numbers are bytes/s (iproute2 prints rates in bytes/s in JSON); strings such as
    "5Mbit" are read with their unit."""
    if x is None:
        return None
    if isinstance(x, dict):  # some versions nest {"rate": ...}
        return _rate_bit(x.get("rate"))
    if isinstance(x, (int, float)):
        return int(round(x * 8))
    m = re.fullmatch(r"\s*([\d.]+)\s*([kmgt]?)(i?)(bit|bps)?\s*", str(x), re.I)
    if not m:
        return None
    base = 1024 if m[3] else 1000
    v = float(m[1]) * base ** ("kmgt".find(m[2].lower()) + 1) if m[2] else float(m[1])
    return int(round(v * 8 if (m[4] or "").lower() == "bps" else v))


def _size(x) -> int | None:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return int(x)
    m = re.fullmatch(r"\s*([\d.]+)\s*([kmg]?)(i?)b?\s*", str(x), re.I)
    if not m:
        return None
    return int(round(float(m[1]) * (1024 if m[3] or m[2] else 1000) ** ("kmg".find(m[2].lower()) + 1 if m[2] else 0)))


def _hexdef(x) -> str | None:
    if x is None:
        return None
    if isinstance(x, int):
        return hex(x)
    s = str(x).lower()
    return hex(int(s, 16))


def _delay_ms(opts: dict) -> float | None:
    """netem's delay from JSON: {"delay": {"delay": seconds, ...}} in iproute2 5.x/6.x."""
    d = opts.get("delay")
    if isinstance(d, dict):
        d = d.get("delay")
    if d is None:
        return None
    if isinstance(d, str):
        m = re.fullmatch(r"\s*([\d.]+)\s*(us|ms|s)\s*", d)
        return float(m[1]) * {"us": 1e-3, "ms": 1.0, "s": 1e3}[m[2]] if m else None
    return round(float(d) * 1e3, 6)


def _stats(obj: dict) -> dict:
    """Counters of a qdisc or class: top-level in tc -s -j output, or under "stats" in some versions."""
    s = {**obj, **obj.get("stats", {})} if isinstance(obj.get("stats"), dict) else obj
    return dict(bytes=s.get("bytes"), packets=s.get("packets"), drops=s.get("drops"), overlimits=s.get("overlimits"),
                backlog_bytes=_size(s.get("backlog")), backlog_pkts=s.get("qlen"))


def _qdisc(q: dict) -> dict:
    opts = q.get("options") or {}
    kind = q.get("kind")
    out = dict(kind=kind, handle=q.get("handle"), parent="root" if q.get("root") else q.get("parent"))
    if kind == "htb":
        out["default"] = _hexdef(opts.get("default"))
    elif kind == "netem":
        out.update(delay_ms=_delay_ms(opts), limit=opts.get("limit"))
    elif kind == "pfifo":
        out["limit"] = opts.get("limit")
    elif kind == "sfq":
        out.update(limit=opts.get("limit"), depth=opts.get("depth"), divisor=opts.get("divisor"),
                   quantum=_size(opts.get("quantum")), perturb=opts.get("perturb", 0))
    return out


def _class(c: dict) -> dict:
    o = {**c, **(c.get("options") or {})}
    out = dict(classid=c.get("handle") or c.get("classid"), rate_bit=_rate_bit(o.get("rate")),
               ceil_bit=_rate_bit(o.get("ceil")))
    if out["classid"] == SHAPED:
        out.update(burst=_size(o.get("burst")), quantum=o.get("quantum"))
    return out


_FILTER = re.compile(r"^filter\b.*?\bflowid\s+(\S+)")
_MATCH = re.compile(r"^\s*match\s+([0-9a-f]{8})/([0-9a-f]{8})\s+at\s+(\d+)")


def parse_u32_filters(text: str) -> list[dict]:
    """u32 filters from text `tc filter show dev X`: each rule's flowid and its dst, protocol and dport matches."""
    out, cur = [], None
    for line in text.splitlines():
        if line.startswith("filter"):
            m = _FILTER.match(line)
            cur = dict(kind="u32", flowid=m[1], dst=None, proto=None, dport=None) if m and " u32 " in line else None
            if cur is not None:
                out.append(cur)
            continue
        m = _MATCH.match(line)
        if cur is None or not m:
            continue
        val, mask, at = int(m[1], 16), int(m[2], 16), int(m[3])
        if at == 16 and mask:
            bits = bin(mask).count("1")
            cur["dst"] = f"{ipaddress.IPv4Address(val & mask)}/{bits}"
        elif at == 8 and mask == 0x00FF0000:
            cur["proto"] = (val >> 16) & 0xFF
        elif at == 20 and mask == 0x0000FFFF:
            cur["dport"] = val & 0xFFFF
        elif at == 20 and mask == 0xFFFF0000:
            cur.setdefault("sport", (val >> 16) & 0xFFFF)
    return out


def parse_flow_filters(text: str) -> list[dict]:
    """flow classifiers from text `tc filter show dev X parent 30:`."""
    out = []
    for line in text.splitlines():
        m = re.search(r"\bflow\b.*?\bmap keys?\s+(\S+)\s+and\s+(0x[0-9a-f]+).*?\bbaseclass\s+(\S+)", line)
        if line.startswith("filter") and m:
            out.append(dict(kind="flow", map_key=m[1], mask=int(m[2], 16), baseclass=m[3]))
    return out


def parse_tree(qdisc_json: str, class_json: str, filter_text: str, leaf_filter_text: str) -> dict:
    """tree_state's dict from the raw outputs of tc -s -d -j qdisc/class show and text filter show (root, parent 30:)."""
    qs = json.loads(qdisc_json or "[]")
    cs = json.loads(class_json or "[]")
    qdiscs = [_qdisc(q) for q in qs]
    classes = [_class(c) for c in cs if (c.get("class") or c.get("kind")) in (None, "htb")]
    by_handle = {q.get("handle"): q for q in qs}
    cls = next((c for c in cs if (c.get("handle") or c.get("classid")) == SHAPED), None)
    netem = by_handle.get(NETEM) if (by_handle.get(NETEM) or {}).get("kind") == "netem" else None
    leaf = by_handle.get(LEAF)
    stats = dict(cls={}, netem={}, leaf={})
    if cls is not None:
        s = _stats(cls)
        stats["cls"] = {k: s[k] for k in ("bytes", "packets", "drops", "overlimits")}
    if netem is not None:
        s = _stats(netem)
        stats["netem"] = {k: s[k] for k in ("bytes", "packets", "drops", "backlog_bytes", "backlog_pkts")}
    if leaf is not None:
        s = _stats(leaf)
        stats["leaf"] = dict(kind=leaf.get("kind"), **{k: s[k] for k in ("bytes", "packets", "drops", "backlog_bytes",
                                                                             "backlog_pkts")})
    return dict(qdiscs=qdiscs, classes=classes,
                filters=parse_u32_filters(filter_text) + parse_flow_filters(leaf_filter_text), stats=stats)


def _out(argv: list[str]) -> str:
    r = subprocess.run(argv, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def tree_state(iface: str) -> dict:
    """{'qdiscs': [...], 'classes': [...], 'filters': [...], 'stats': {...}} read from tc (JSON for qdiscs and classes,
    text for filters), including bytes, packets, drops and backlog of the shaped class, the netem and the leaf.

    Reading needs no privileges, so tc runs without sudo."""
    return parse_tree(_out([TC, "-s", "-d", "-j", "qdisc", "show", "dev", iface]),
                      _out([TC, "-s", "-d", "-j", "class", "show", "dev", iface]),
                      _out([TC, "filter", "show", "dev", iface]),
                      _out([TC, "filter", "show", "dev", iface, "parent", LEAF]))


def tree_ok(state: dict, discipline: str, buffer_pkts: int, rate_mbit: float, delay_ms: float,
            ports: list[int] | None = None) -> tuple[bool, str]:
    """Whether state is exactly the tree for this discipline and buffer; the reason when not."""
    if not state or not state.get("qdiscs"):
        return False, "no qdiscs (tree missing or tc unreadable)"
    qd = {q.get("handle"): q for q in state["qdiscs"]}
    root = qd.get(ROOT)
    if not root or root.get("kind") != "htb" or root.get("parent") != "root":
        return False, f"root is not htb {ROOT}: {root or [q.get('kind') for q in state['qdiscs'] if q.get('parent') == 'root']}"
    if root.get("default") != DEFAULT_CLASS:
        return False, f"htb default is {root.get('default')}, want {DEFAULT_CLASS}"
    netem = qd.get(NETEM)
    if not netem or netem.get("kind") != "netem" or netem.get("parent") != SHAPED:
        return False, f"no netem {NETEM} under {SHAPED}: {netem}"
    if netem.get("delay_ms") is None or abs(netem["delay_ms"] - delay_ms) > 1e-3:
        return False, f"netem delay {netem.get('delay_ms')} ms, want {delay_ms}"
    if netem.get("limit") != NETEM_LIMIT:
        return False, f"netem limit {netem.get('limit')}, want {NETEM_LIMIT}"
    want_leaf = "pfifo" if discipline == "fifo" else "sfq"
    leaf = qd.get(LEAF)
    if not leaf or leaf.get("kind") != want_leaf or leaf.get("parent") != "20:1":
        return False, f"leaf {LEAF} is {leaf and leaf.get('kind')} under {leaf and leaf.get('parent')}, want {want_leaf} under 20:1"
    if leaf.get("limit") != buffer_pkts:
        return False, f"leaf limit {leaf.get('limit')}, want {buffer_pkts}"
    if want_leaf == "sfq":
        for key, want in SFQ.items():
            if leaf.get(key, 0 if key == "perturb" else None) != want:
                return False, f"sfq {key} {leaf.get(key)}, want {want}"
    extra = [q for q in state["qdiscs"] if q.get("handle") not in (ROOT, NETEM, LEAF) and q.get("parent") != BULK]
    if extra:
        return False, f"unexpected qdiscs {[(q.get('kind'), q.get('handle'), q.get('parent')) for q in extra]}"

    cl = {c.get("classid"): c for c in state.get("classes", [])}
    shaped = cl.get(SHAPED)
    want_bit = int(round(rate_mbit * 1e6))
    if not shaped:
        return False, f"no class {SHAPED}"
    if shaped.get("rate_bit") != want_bit or shaped.get("ceil_bit") != want_bit:
        return False, f"class {SHAPED} rate {shaped.get('rate_bit')} ceil {shaped.get('ceil_bit')}, want {want_bit}"
    burst = shaped.get("burst")
    if burst is None or abs(burst - MTU_FRAME) > BURST_TOL * MTU_FRAME:
        return False, f"class {SHAPED} burst {burst}, want {MTU_FRAME}"
    if shaped.get("quantum") != MTU_FRAME:
        return False, f"class {SHAPED} quantum {shaped.get('quantum')}, want {MTU_FRAME}"
    bulk = cl.get(BULK)
    if not bulk or bulk.get("rate_bit") != BULK_RATE_BIT:
        return False, f"class {BULK} missing or not at 1gbit: {bulk}"

    filters = state.get("filters", [])
    u32 = [f for f in filters if f.get("kind") == "u32"]
    if not u32:
        return False, "no u32 classifier"
    for f in u32:
        if f.get("flowid") != SHAPED or f.get("proto") != 6 or not str(f.get("dst") or "").endswith("/32") \
                or f.get("dport") is None:
            return False, f"u32 filter is not tcp to one hub port into {SHAPED}: {f}"
    if len({f["dst"] for f in u32}) != 1:
        return False, f"u32 filters name different hosts: {sorted({f['dst'] for f in u32})}"
    got = sorted(f["dport"] for f in u32)
    if ports is not None and got != sorted(ports):
        return False, f"u32 filters for ports {got}, want {sorted(ports)}"
    flows = [f for f in filters if f.get("kind") == "flow"]
    if want_leaf == "sfq":
        want = dict(kind="flow", map_key="proto-src", mask=FLOW_MASK, baseclass="30:1")
        if flows != [want]:
            return False, f"fair-queue flow map is {flows}, want [{want}]"
    elif flows:
        return False, f"unexpected flow classifier under fifo: {flows}"
    return True, "ok"


# --- Per-source counters ------------------------------------------------------------------------------------------

def sources(cfg: dict) -> list[str]:
    """Addresses whose traffic to the hub is counted: the leaves and the replay namespace."""
    return [leaf["addr"] for leaf in cfg["leaves"]] + [cfg["router"]["replay_addr"]]


def nft_commands(cfg: dict) -> list[list[str]]:
    """nft argv lists that (re)create table inet fjord with a forward-hook counter per source address for traffic to
    the hub's ports (leaves and the replay namespace)."""
    ports = "{ " + ", ".join(str(p) for p in cfg["hub_ports"]) + " }"
    out = [["nft", "add", "table", "inet", "fjord"], ["nft", "delete", "table", "inet", "fjord"],
           ["nft", "add", "table", "inet", "fjord"],
           ["nft", "add", "chain", "inet", "fjord", "count_fwd", "{ type filter hook forward priority 0 ; }"]]
    for src in sources(cfg):
        out.append(["nft", "add", "rule", "inet", "fjord", "count_fwd", "ip", "saddr", src, "ip", "daddr", cfg["hub_addr"],
                    "tcp", "dport", ports, "counter"])
    return out


def parse_counters(nft_json: str) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    try:
        items = json.loads(nft_json).get("nftables", [])
    except (ValueError, AttributeError):
        return out
    for item in items:
        rule = item.get("rule") if isinstance(item, dict) else None
        if not rule:
            continue
        src, counter = None, None
        for e in rule.get("expr", []):
            m = e.get("match")
            if m and m.get("left", {}).get("payload", {}).get("field") == "saddr" \
                    and m.get("left", {}).get("payload", {}).get("protocol") == "ip":
                src = m.get("right")
            if "counter" in e:
                counter = e["counter"]
        if isinstance(src, str) and isinstance(counter, dict):
            c = out.setdefault(src, dict(bytes=0, packets=0))
            c["bytes"] += int(counter.get("bytes", 0))
            c["packets"] += int(counter.get("packets", 0))
    return out


def router_counters() -> dict[str, dict[str, int]]:
    """{source_addr: {'bytes': b, 'packets': p}} from the nft counters."""
    return parse_counters(_out([*SUDO, NFT, "-j", "list", "table", "inet", "fjord"]))


# --- Leaf path, clock, settings -----------------------------------------------------------------------------------

def route_command(hub_addr: str) -> str:
    return f"PATH=$PATH:/usr/sbin:/sbin ip route get {hub_addr}"


def route_ok(ip_route_get_text: str, via: str) -> bool:
    """Whether `ip route get <hub>` output on a leaf goes via the router address."""
    m = re.search(r"\bvia\s+(\S+)", ip_route_get_text or "")
    return bool(m) and m[1] == via


def _hex_addr(addr: str) -> str | None:
    try:
        return f"{int(ipaddress.IPv4Address(addr)):08X}"
    except ValueError:
        return None


def chrony_ok(tracking_csv: str, sources_csv: str, server_addr: str, max_offset_s: float = 1e-3,
              max_age_s: float = 64.0) -> tuple[bool, str]:
    """A follower is in sync: reference is the server, leap status normal, |offset| < max_offset_s, last sample of the
    server younger than max_age_s. Empty output (chrony stopped) fails."""
    lines = [ln for ln in (tracking_csv or "").splitlines() if ln.count(",") >= 13]
    if not lines:
        return False, "no chrony tracking output (chrony stopped?)"
    t = lines[-1].split(",")
    refid, ref_name, offset, leap = t[0].strip().upper(), t[1].strip(), t[4], t[13].strip()
    if ref_name != server_addr and refid != _hex_addr(server_addr):
        return False, f"reference is {ref_name or refid}, not {server_addr}"
    if leap != "Normal":
        return False, f"leap status {leap}"
    try:
        off = float(offset)
    except ValueError:
        return False, f"unreadable offset {offset!r}"
    if abs(off) >= max_offset_s:
        return False, f"offset {off * 1e6:.0f} us, limit {max_offset_s * 1e6:.0f} us"
    names = {server_addr, ref_name}  # chronyc prints a host name for the source unless run with -n
    row = next((r for r in (ln.split(",") for ln in (sources_csv or "").splitlines()) if len(r) >= 7
                and r[2].strip() in names), None)
    if row is None:
        return False, f"{server_addr} is not among the sources"
    if row[1].strip() != "*":
        return False, f"{server_addr} source state {row[1]!r}, not selected"
    try:
        age = float(row[6])
    except ValueError:
        return False, f"unreadable sample age {row[6]!r}"
    if age >= max_age_s:
        return False, f"last sample {age:.0f} s old, limit {max_age_s:.0f} s"
    return True, f"ok, offset {off * 1e6:.1f} us, sample {age:.0f} s old"


SYSCTLS = ("net.ipv4.tcp_early_retrans", "net.ipv4.tcp_wmem", "net.ipv4.tcp_sack", "net.ipv4.tcp_timestamps",
           "net.ipv4.tcp_slow_start_after_idle", "net.ipv4.tcp_congestion_control", "net.ipv4.tcp_no_metrics_save",
           "net.ipv4.ip_local_reserved_ports")


def sysctl_command() -> str:
    """Shell command printing SYSCTLS as key = value lines (run locally, in a netns, or on a leaf)."""
    return f"{SYSCTL} " + " ".join(SYSCTLS)


def parse_sysctls(text: str) -> dict[str, str]:
    """{key: value} with runs of whitespace in values (tcp_wmem prints tabs) folded to one space."""
    out = {}
    for line in (text or "").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = " ".join(v.split())
    return out


def offloads_command(iface: str) -> str:
    return f"{ETHTOOL} -k {iface}"


_OFFLOADS = {"generic-receive-offload": "gro", "generic-segmentation-offload": "gso",
             "tcp-segmentation-offload": "tso"}


def parse_offloads(text: str) -> dict[str, bool]:
    """{'gro': on, 'gso': on, 'tso': on} from ethtool -k output."""
    out = {}
    for line in (text or "").splitlines():
        k, _, v = line.strip().partition(":")
        if k in _OFFLOADS:
            out[_OFFLOADS[k]] = v.strip().startswith("on")
    return out


def parse_snmp(text: str, table: str = "Icmp", field: str = "OutRedirects") -> int | None:
    """One counter from /proc/net/snmp, whose tables are a header line and a value line with the same prefix."""
    rows = [ln.split() for ln in (text or "").splitlines() if ln.startswith(table + ":")]
    if len(rows) < 2 or field not in rows[0]:
        return None
    return int(rows[1][rows[0].index(field)])


def icmp_out_redirects() -> int:
    """IcmpOutRedirects from /proc/net/snmp (the router must send none)."""
    with open("/proc/net/snmp") as f:
        v = parse_snmp(f.read())
    if v is None:
        raise RuntimeError("no Icmp OutRedirects in /proc/net/snmp")
    return v
