import json
from pathlib import Path

import pytest

from fjord import netsetup

META = json.loads((Path(__file__).parent / "fixtures" / "shared3" / "meta.json").read_text())
CFG = dict(iface="eth0", rate_mbit=5, delay_ms=10, hub_addr="192.168.2.1", hub_ports=[5555, 5557],
           router=dict(name="fjord", addr="192.168.2.2", replay_ns="replay", replay_addr="192.168.2.12"),
           leaves=[dict(name="fjord2", addr="192.168.2.3"), dict(name="fjord3", addr="192.168.2.4")])


def qdisc_json(leaf: str = "pfifo", limit: int = 170, **leaf_opts) -> str:
    """Shaped as iproute2 6.x `tc -s -d -j qdisc show dev eth0` prints it."""
    opts = dict(limit=limit) if leaf == "pfifo" else dict(limit=limit, quantum=1514, depth=127, flows=128, divisor=1024)
    opts.update(leaf_opts)
    return json.dumps([
        dict(kind="htb", handle="1:", root=True, refcnt=2, options=dict(r2q=10, default="0x20", direct_packets_stat=0,
                                                                       direct_qlen=1000, ver="3.17"),
             bytes=5_123_456, packets=4100, drops=0, overlimits=1200, requeues=0, backlog=0, qlen=0),
        dict(kind="netem", handle="20:", parent="1:10", options=dict(limit=10000, seed=9579161100188906651,
                                                                    delay=dict(delay=0.01, jitter=0, correlation=0),
                                                                    ecn=False, gap=0),
             bytes=2_500_000, packets=1800, drops=0, overlimits=0, requeues=0, backlog=4542, qlen=3),
        dict(kind=leaf, handle="30:", parent="20:1", options=opts,
             bytes=2_400_000, packets=1700, drops=568, overlimits=0, requeues=0, backlog=1514, qlen=1),
    ])


CLASS_JSON = json.dumps([
    dict(**{"class": "htb"}, handle="1:10", parent="1:", leaf="20:", prio=0, quantum=1514, rate=625000, ceil=625000,
         linklayer="ethernet", burst=1514, cburst=1514, level=0, bytes=2_600_000, packets=1810, drops=0,
         overlimits=420, requeues=0, backlog=0, qlen=0, lended=1810, borrowed=0, giants=0, tokens=-12, ctokens=-12),
    dict(**{"class": "htb"}, handle="1:20", parent="1:", prio=0, quantum=60000, rate=125000000, ceil=125000000,
         linklayer="ethernet", burst=1500, cburst=1500, level=0, bytes=10_000, packets=100, drops=0, overlimits=0,
         requeues=0, backlog=0, qlen=0),
])

FILTER_TEXT = """\
filter parent 1: protocol ip pref 1 u32 chain 0
filter parent 1: protocol ip pref 1 u32 chain 0 fh 800: ht divisor 1
filter parent 1: protocol ip pref 1 u32 chain 0 fh 800::800 order 2048 key ht 800 bkt 0 flowid 1:10 not_in_hw
  match c0a80201/ffffffff at 16
  match 00060000/00ff0000 at 8
  match 000015b3/0000ffff at 20
filter parent 1: protocol ip pref 1 u32 chain 0 fh 800::801 order 2049 key ht 800 bkt 0 flowid 1:10 not_in_hw
  match c0a80201/ffffffff at 16
  match 00060000/00ff0000 at 8
  match 000015b5/0000ffff at 20
"""

FLOW_TEXT = """\
filter parent 30: protocol ip pref 1 flow chain 0
filter parent 30: protocol ip pref 1 flow chain 0 handle 0x1 map keys proto-src and 0x000003ff baseclass 30:1
"""


def state(disc="fifo", **kw):
    leaf = "pfifo" if disc == "fifo" else "sfq"
    return netsetup.parse_tree(qdisc_json(leaf, **kw), CLASS_JSON, FILTER_TEXT, FLOW_TEXT if disc == "fair" else "")


def test_tree_commands_build_the_prototype_tree():
    cmds = [" ".join(c) for c in netsetup.tree_commands("eth0", "fair", 170, 5, 10.0, "192.168.2.1", [5555, 5557])]
    assert cmds[0] == "tc qdisc del dev eth0 root"
    assert "tc qdisc add dev eth0 root handle 1: htb default 20" in cmds
    assert "tc class add dev eth0 parent 1: classid 1:20 htb rate 1gbit quantum 60000" in cmds
    assert ("tc class add dev eth0 parent 1: classid 1:10 htb rate 5mbit ceil 5mbit burst 1514 cburst 1514 "
            "quantum 1514") in cmds
    for p in (5555, 5557):
        assert (f"tc filter add dev eth0 parent 1: protocol ip prio 1 u32 match ip dst 192.168.2.1/32 match ip protocol "
                f"6 0xff match ip dport {p} 0xffff flowid 1:10") in cmds
    assert "tc qdisc add dev eth0 parent 1:10 handle 20: netem delay 10ms limit 10000" in cmds
    assert ("tc qdisc add dev eth0 parent 20:1 handle 30: sfq limit 170 depth 127 divisor 1024 quantum 1514 "
            "perturb 0") in cmds
    assert cmds[-1] == ("tc filter add dev eth0 parent 30: protocol ip prio 1 handle 1 flow map key proto-src and 0x3ff "
                        "baseclass 30:1")
    fifo = [" ".join(c) for c in netsetup.tree_commands("eth0", "fifo", 300, 5.0, 10, "192.168.2.1", [5557])]
    assert fifo[-1] == "tc qdisc add dev eth0 parent 20:1 handle 30: pfifo limit 300"
    assert not any("flow map" in c for c in fifo)
    with pytest.raises(ValueError):
        netsetup.tree_commands("eth0", "red", 170, 5, 10, "192.168.2.1", [5555])


def test_apply_tree_runs_every_command_with_sudo_and_tolerates_a_missing_root(monkeypatch):
    calls = []

    class R:
        def __init__(self, code):
            self.returncode, self.stderr = code, "RTNETLINK answers: No such file or directory"

    def fake_run(argv, **kw):
        calls.append(argv)
        return R(2 if argv[-1] == "root" and "del" in argv else 0)

    monkeypatch.setattr(netsetup.subprocess, "run", fake_run)
    netsetup.apply_tree(CFG, "fifo", 170)
    assert all(c[:3] == ["sudo", "-n", "/usr/sbin/tc"] for c in calls)
    assert len(calls) == len(netsetup.tree_commands("eth0", "fifo", 170, 5, 10, "192.168.2.1", [5555, 5557]))

    monkeypatch.setattr(netsetup.subprocess, "run", lambda argv, **kw: R(2))
    with pytest.raises(RuntimeError):
        netsetup.apply_tree(CFG, "fifo", 170)


def test_parse_tree_matches_the_meta_schema():
    s = state("fifo")
    want = META["tree_before"]
    assert s["qdiscs"] == want["qdiscs"]
    assert s["classes"][0] == want["classes"][0]
    assert {k: s["classes"][1][k] for k in want["classes"][1]} == want["classes"][1]
    assert s["filters"] == want["filters"]
    assert set(s["stats"]) == set(want["stats"])
    for part in ("cls", "netem", "leaf"):
        assert set(s["stats"][part]) == set(want["stats"][part])
    assert s["stats"]["cls"] == dict(bytes=2_600_000, packets=1810, drops=0, overlimits=420)
    assert s["stats"]["netem"]["backlog_bytes"] == 4542 and s["stats"]["netem"]["backlog_pkts"] == 3
    assert s["stats"]["leaf"] == dict(kind="pfifo", bytes=2_400_000, packets=1700, drops=568, backlog_bytes=1514,
                                      backlog_pkts=1)


def test_parse_tree_reads_the_fair_queue_and_its_flow_map():
    s = state("fair")
    leaf = next(q for q in s["qdiscs"] if q["handle"] == "30:")
    assert leaf == dict(kind="sfq", handle="30:", parent="20:1", limit=170, depth=127, divisor=1024, quantum=1514,
                        perturb=0)
    assert s["filters"][-1] == dict(kind="flow", map_key="proto-src", mask=1023, baseclass="30:1")


def test_rates_and_sizes_in_either_form():
    assert netsetup._rate_bit(625000) == 5_000_000  # tc -j: bytes/s
    assert netsetup._rate_bit("5Mbit") == 5_000_000
    assert netsetup._rate_bit("1Gbit") == 1_000_000_000
    assert netsetup._rate_bit("625Kbps") == 5_000_000
    assert netsetup._rate_bit({"rate": 625000}) == 5_000_000
    assert netsetup._size("1514b") == 1514 and netsetup._size(1514) == 1514 and netsetup._size("2Kb") == 2048
    assert netsetup._hexdef(32) == "0x20" and netsetup._hexdef("0x20") == "0x20"
    assert netsetup._delay_ms(dict(delay=dict(delay=0.01))) == 10.0
    assert netsetup._delay_ms(dict(delay="10ms")) == 10.0
    nested = json.dumps([dict(**{"class": "htb"}, handle="1:10", parent="1:", options=dict(rate="5Mbit", ceil="5Mbit",
                                                                                          burst="1514b", quantum=1514),
                              stats=dict(bytes=7, packets=1, drops=0, overlimits=0))])
    s = netsetup.parse_tree("[]", nested, "", "")
    assert s["classes"] == [dict(classid="1:10", rate_bit=5_000_000, ceil_bit=5_000_000, burst=1514, quantum=1514)]
    assert s["stats"]["cls"]["bytes"] == 7


def test_tree_ok_accepts_the_fixture_and_the_parsed_trees():
    assert netsetup.tree_ok(META["tree_before"], "fifo", 170, 5, 10, [5555, 5557]) == (True, "ok")
    assert netsetup.tree_ok(state("fifo"), "fifo", 170, 5, 10, [5555, 5557])[0]
    assert netsetup.tree_ok(state("fair"), "fair", 170, 5, 10, [5557, 5555])[0]
    assert netsetup.tree_ok(state("fair"), "fair", 170, 5.0, 10.0)[0]


@pytest.mark.parametrize("change, words", [
    (lambda s: s.update(qdiscs=[]), "no qdiscs"),
    (lambda s: s["qdiscs"][0].update(kind="pfifo_fast"), "root"),
    (lambda s: s["qdiscs"][0].update(default="0x10"), "default"),
    (lambda s: s["qdiscs"].pop(1), "netem"),
    (lambda s: s["qdiscs"][1].update(delay_ms=20.0), "delay"),
    (lambda s: s["qdiscs"][1].update(limit=1000), "netem limit"),
    (lambda s: s["qdiscs"][2].update(limit=300), "leaf limit"),
    (lambda s: s["qdiscs"].append(dict(kind="fq_codel", handle="8001:", parent="30:1")), "unexpected qdiscs"),
    (lambda s: s["classes"][0].update(rate_bit=4_000_000), "rate"),
    (lambda s: s["classes"][0].update(burst=15140), "burst"),
    (lambda s: s["classes"][0].update(quantum=None), "quantum"),
    (lambda s: s["classes"].pop(1), "1:20"),
    (lambda s: s["filters"].pop(1), "ports"),
    (lambda s: s["filters"][0].update(flowid="1:20"), "u32"),
    (lambda s: s["filters"][0].update(dst="192.168.2.9/32"), "different hosts"),
    (lambda s: s.update(filters=[]), "no u32"),
    (lambda s: s["filters"].append(dict(kind="flow", map_key="proto-src", mask=1023, baseclass="30:1")), "flow"),
])
def test_tree_ok_names_what_is_wrong(change, words):
    s = json.loads(json.dumps(META["tree_before"]))
    change(s)
    ok, why = netsetup.tree_ok(s, "fifo", 170, 5, 10, [5555, 5557])
    assert not ok and words in why, why


def test_tree_ok_checks_the_fair_queue():
    assert "pfifo" in netsetup.tree_ok(state("fifo"), "fair", 170, 5, 10)[1]
    assert "sfq" in netsetup.tree_ok(state("fair"), "fifo", 170, 5, 10)[1]
    assert "perturb" in netsetup.tree_ok(state("fair", perturb=10), "fair", 170, 5, 10)[1]
    assert "depth" in netsetup.tree_ok(state("fair", depth=64), "fair", 170, 5, 10)[1]
    no_map = netsetup.parse_tree(qdisc_json("sfq"), CLASS_JSON, FILTER_TEXT, "")
    assert "flow map" in netsetup.tree_ok(no_map, "fair", 170, 5, 10)[1]


def test_a_default_child_of_the_unshaped_class_is_allowed():
    s = state("fifo")
    s["qdiscs"].append(dict(kind="pfifo", handle="8001:", parent="1:20", limit=1000))
    assert netsetup.tree_ok(s, "fifo", 170, 5, 10)[0]


NFT_JSON = json.dumps({"nftables": [
    {"metainfo": {"version": "1.0.6", "release_name": "Lester Gooch #5", "json_schema_version": 1}},
    {"table": {"family": "inet", "name": "fjord", "handle": 1}},
    {"chain": {"family": "inet", "table": "fjord", "name": "count_fwd", "handle": 1, "type": "filter", "hook": "forward",
               "prio": 0, "policy": "accept"}},
    *[{"rule": {"family": "inet", "table": "fjord", "chain": "count_fwd", "handle": 2 + i, "expr": [
        {"match": {"op": "==", "left": {"payload": {"protocol": "ip", "field": "saddr"}}, "right": src}},
        {"match": {"op": "==", "left": {"payload": {"protocol": "ip", "field": "daddr"}}, "right": "192.168.2.1"}},
        {"match": {"op": "==", "left": {"payload": {"protocol": "tcp", "field": "dport"}}, "right": {"set": [5555, 5557]}}},
        {"counter": {"packets": pk, "bytes": b}}]}}
      for i, (src, pk, b) in enumerate([("192.168.2.3", 300, 410000), ("192.168.2.4", 297, 405000),
                                        ("192.168.2.12", 1700, 2400000)])],
]})


def test_nft_commands_and_counters():
    cmds = [" ".join(c) for c in netsetup.nft_commands(CFG)]
    assert cmds[:3] == ["nft add table inet fjord", "nft delete table inet fjord", "nft add table inet fjord"]
    assert cmds[3] == "nft add chain inet fjord count_fwd { type filter hook forward priority 0 ; }"
    assert cmds[4:] == [f"nft add rule inet fjord count_fwd ip saddr {a} ip daddr 192.168.2.1 tcp dport {{ 5555, 5557 }} counter"
                        for a in ("192.168.2.3", "192.168.2.4", "192.168.2.12")]
    assert netsetup.parse_counters(NFT_JSON) == META["router_counters_after"]
    assert netsetup.parse_counters("") == {} and netsetup.parse_counters('{"nftables": []}') == {}


def test_route_ok():
    assert netsetup.route_ok(META["routes_before"]["fjord2"], "192.168.2.2")
    assert not netsetup.route_ok("192.168.2.1 dev eth0 src 192.168.2.3 uid 1000 \n    cache ", "192.168.2.2")
    assert not netsetup.route_ok("192.168.2.1 via 192.168.2.9 dev eth0 src 192.168.2.3", "192.168.2.2")
    assert not netsetup.route_ok("", "192.168.2.2")


TRACKING = META["chrony_before"]["fjord2"]["tracking_csv"]
SOURCES = META["chrony_before"]["fjord2"]["sources_csv"]


def test_chrony_ok_passes_a_follower_in_sync():
    ok, why = netsetup.chrony_ok(TRACKING, SOURCES, "192.168.2.2")
    assert ok, why
    # refid alone identifies the server when chronyc printed a host name
    named = TRACKING.replace(",192.168.2.2,", ",fjord,", 1)
    assert netsetup.chrony_ok(named, SOURCES.replace("192.168.2.2", "fjord"), "192.168.2.2")[0]


@pytest.mark.parametrize("tracking, sources, words", [
    ("", SOURCES, "no chrony"),
    (TRACKING.replace("C0A80202,192.168.2.2", "C0A80209,192.168.2.9"), SOURCES, "reference"),
    (TRACKING.replace("Normal", "Not synchronised"), SOURCES, "leap"),
    (TRACKING.replace("0.000000494", "-0.002"), SOURCES, "offset"),
    (TRACKING, SOURCES.replace("^,*,", "^,+,"), "state"),
    (TRACKING, "^,*,192.168.2.2,8,-2,377,100,-0.000023,-0.000024,0.000223", "old"),
    (TRACKING, "", "not among"),
])
def test_chrony_ok_fails_for_each_reason(tracking, sources, words):
    ok, why = netsetup.chrony_ok(tracking, sources, "192.168.2.2")
    assert not ok and words in why, why


SYSCTL_OUT = """\
net.ipv4.tcp_early_retrans = 3
net.ipv4.tcp_wmem = 4096\t16384\t4194304
net.ipv4.tcp_sack = 1
net.ipv4.tcp_timestamps = 1
net.ipv4.tcp_slow_start_after_idle = 0
net.ipv4.tcp_congestion_control = cubic
net.ipv4.tcp_no_metrics_save = 1
net.ipv4.ip_local_reserved_ports = 51200-65535
"""


def test_sysctls():
    cmd = netsetup.sysctl_command()
    assert cmd.startswith("/usr/sbin/sysctl ") and all(k in cmd for k in netsetup.SYSCTLS)
    assert netsetup.parse_sysctls(SYSCTL_OUT) == META["sysctls"]["fjord"]


ETHTOOL_OUT = """\
Features for eth0:
rx-checksumming: on
tx-checksumming: on
\ttx-checksum-ipv4: on
scatter-gather: on
\ttx-scatter-gather: on
tcp-segmentation-offload: off
\ttx-tcp-segmentation: off
\ttx-tcp6-segmentation: off
generic-segmentation-offload: off
generic-receive-offload: off
large-receive-offload: off [fixed]
rx-vlan-offload: on
"""


def test_offloads():
    assert netsetup.offloads_command("ve-replay") == "/usr/sbin/ethtool -k ve-replay"
    assert netsetup.parse_offloads(ETHTOOL_OUT) == META["offloads"]["fjord:eth0"]
    on = ETHTOOL_OUT.replace("generic-receive-offload: off", "generic-receive-offload: on")
    assert netsetup.parse_offloads(on)["gro"] is True


SNMP = """\
Ip: Forwarding DefaultTTL InReceives InHdrErrors InAddrErrors ForwDatagrams OutRequests
Ip: 1 64 123456 0 0 4567 98765
Icmp: InMsgs InErrors InCsumErrors InDestUnreachs InTimeExcds InParmProbs InSrcQuenchs InRedirects InEchos InEchoReps OutMsgs OutErrors OutRateLimitGlobal OutRateLimitHost OutDestUnreachs OutTimeExcds OutParmProbs OutSrcQuenchs OutRedirects OutEchos OutEchoReps
Icmp: 45 0 0 12 0 0 0 0 20 13 33 0 0 0 12 0 0 0 7 0 21
IcmpMsg: InType0 InType3 InType8 OutType0 OutType3
IcmpMsg: 13 12 20 21 12
"""


def test_icmp_out_redirects_parser():
    assert netsetup.parse_snmp(SNMP) == 7
    assert netsetup.parse_snmp(SNMP, "Ip", "ForwDatagrams") == 4567
    assert netsetup.parse_snmp("") is None
