import copy
import json
import socket
import threading
import time
from pathlib import Path

import pytest

from fjord import bottleneck, layout, netsetup

META = json.loads((Path(__file__).parent / "fixtures" / "shared3" / "meta.json").read_text())
CFG = bottleneck.load_config(None, None)
RATE = bottleneck.want_rate(5)


def test_measures():
    assert bottleneck.want_rate(5) == pytest.approx(4.782, abs=1e-3)
    assert bottleneck.jain([1, 1, 1, 1]) == pytest.approx(1.0)
    assert bottleneck.jain([1, 0, 0, 0]) == pytest.approx(0.25)
    assert bottleneck.jain([2162, 2293, 2200, 2250]) > 0.99
    assert bottleneck.jain([]) == 0.0
    mb = 2 * 1024 * 1024
    msgs = [[mb, 9.0, 8.0, 0.0], [mb, 4.0, mb * 8 / 4.78e6, 9.0], [mb, 4.0, mb * 8 / 4.80e6, 13.0]]
    assert bottleneck.message_rate(msgs) == pytest.approx(4.79, abs=1e-3)  # the slow-start message is left out
    assert bottleneck.message_rate([[100, 1, 0.0, 0]]) is None
    assert bottleneck.within(1.04, 1.0, 1.08) and not bottleneck.within(None, 1.0, 1.08)
    assert bottleneck.ratio(5, 0) is None and bottleneck.ratio(5, 4) == 1.25
    assert bottleneck.sent_bytes([dict(msgs=[[100, 0, 0, 0], [100, 0, 0, 0]])]) == 216
    assert bottleneck.rtt_summary([0.4, 0.5, None])[1:] == (0.5, 1)
    assert bottleneck.rtt_summary([None])[0] == float("inf")


def test_flows_are_dealt_across_senders_in_their_own_slots():
    plan = bottleneck.spread_flows(8, ["replay", "fjord2", "fjord3"])
    assert plan == {"replay": [0, 3, 6], "fjord2": [1, 4, 7], "fjord3": [2, 5]}
    assert sorted(s for v in bottleneck.spread_flows(16, ["a", "b", "c"]).values() for s in v) == list(range(16))
    assert bottleneck.spread_flows(1, ["a", "b"]) == {"a": [0]}


def test_each_phase_and_discipline_has_its_own_port_block():
    ks = [bottleneck.phase_k(d, p) for d in ("fifo", "fair") for p in bottleneck.PHASES]
    assert len(set(k % layout.SPORT_BLOCKS for k in ks)) == len(ks)
    ports = {layout.sport(k, s) for k in ks for s in range(24)}
    assert len(ports) == len(ks) * 24 and all(51200 <= p <= 65535 for p in ports)
    assert all(layout.sport(k, s) & 0x3FF == s for k in ks for s in range(24))  # the fair queue's slot


def test_sender_command_and_output_parsing():
    argv = bottleneck.send_argv("192.168.2.1", 5557, [51200, 51201], 1000, 1796500000.25, count=3, period_s=1.0)
    assert argv[:3] == ["-m", "fjord.bottleneck", "send"]
    assert argv[argv.index("--sports") + 1] == "51200,51201"
    assert float(argv[argv.index("--t0-wall") + 1]) == 1796500000.25
    assert bottleneck.in_namespace("replay", "fjord")[:6] == ["sudo", "-n", "ip", "netns", "exec", "replay"]
    out = '[{"sport": 51200, "msgs": [], "error": null}]'
    assert bottleneck.parse_output(f"Warning: Permanently added 'fjord2'\n{out}\n") == json.loads(out)
    assert bottleneck.parse_output("Traceback\nValueError: x") is None
    assert bottleneck.ping_ms("64 bytes from 192.168.2.3: icmp_seq=1 ttl=64 time=0.412 ms\n"
                              "64 bytes from 192.168.2.3: icmp_seq=2 ttl=64 time=1.03 ms\n") == [0.412, 1.03]
    assert bottleneck.errors({"replay": [dict(sport=1, error="boom"), dict(sport=2, error=None)]}) == ["replay:1 boom"]


def test_local_start_converts_wall_to_monotonic():
    t0 = time.time() + 5.0
    assert bottleneck.local_start(t0) - time.monotonic() == pytest.approx(5.0, abs=0.05)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_a_flow_talks_to_the_sink_and_a_used_port_fails_fast(capsys):
    srv = socket.create_server(("127.0.0.1", 0))
    port = srv.getsockname()[1]

    def accept():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=bottleneck.serve_one, args=(conn,), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    sport = free_port()
    s = bottleneck.open_flow("127.0.0.1", port, sport)
    with pytest.raises(OSError, match=f"source port {sport}"):
        bottleneck.open_flow("127.0.0.1", port, sport)
    msgs = bottleneck.run_flow(s, 5000, 2, 0.05, 0.0, time.monotonic())
    s.close()
    assert [m[0] for m in msgs] == [5000, 5000]
    assert msgs[1][3] == pytest.approx(0.05, abs=0.03)

    sport = free_port()  # the first one is in TIME_WAIT now, since the sender closed first
    args = type("A", (), dict(host="127.0.0.1", port=port, sports=f"{sport},{sport + 1}", bytes=2000, count=1,
                              period_s=0.0, duration_s=0.3, t0_wall=time.time() + 0.1))
    bottleneck.send(args)
    out = bottleneck.parse_output(capsys.readouterr().out)
    srv.close()
    assert [f["sport"] for f in out] == [sport, sport + 1]
    assert out[1]["error"] is None or "in use" in out[1]["error"]  # the next port may belong to someone else
    assert len(out[0]["msgs"]) > 1 and all(m[3] < 0.35 for m in out[0]["msgs"])


def fair_tree() -> dict:
    t = copy.deepcopy(META["tree_before"])
    t["qdiscs"][2] = dict(kind="sfq", handle="30:", parent="20:1", limit=170, depth=127, divisor=1024, quantum=1514,
                          perturb=0)
    t["filters"].append(dict(kind="flow", map_key="proto-src", mask=1023, baseclass="30:1"))
    return t


class Proc:
    def __init__(self, out):
        self.out = out

    def communicate(self, timeout=None):
        return self.out, None


class FakeLab:
    """A testbed that behaves as the tested shaper did, with knobs to break one thing at a time."""

    def __init__(self, rate=RATE, unfair=False, burst_drops=True, route_via="192.168.2.2", overhead=1.046, rtt=0.4,
                 offload_on=False, redirects=0, chrony=True, tree_ok=True):
        self.senders, self.leaves = ["replay", "fjord2", "fjord3"], ["fjord2", "fjord3"]
        self.addr = {"replay": "192.168.2.12", "fjord2": "192.168.2.3", "fjord3": "192.168.2.4"}
        self.rate, self.unfair, self.burst_drops, self.route_via = rate, unfair, burst_drops, route_via
        self.overhead, self.rtt, self.offload_on, self.redirect_step, self.chrony_good = overhead, rtt, offload_on, redirects, chrony
        self.good_tree = tree_ok
        self.disc, self.cls, self.nft, self.drops, self.redirect_count, self.ks = None, 0, {}, 0, 0, []

    def apply(self, disc, buffer_pkts):
        self.disc = disc

    def tree(self):
        t = copy.deepcopy(META["tree_before"] if self.disc == "fifo" else fair_tree())
        if not self.good_tree:
            t["qdiscs"][1]["delay_ms"] = 20.0
        t["stats"]["cls"]["bytes"] = int(self.cls)
        return t

    def leaf_stats(self):
        return dict(kind="pfifo", drops=self.drops, backlog_pkts=120)

    def counters(self):
        return {a: dict(bytes=int(b), packets=0) for a, b in self.nft.items()}

    def redirects(self):
        self.redirect_count += self.redirect_step
        return self.redirect_count

    def offloads(self):
        return {"eth0": dict(gro=self.offload_on, gso=False, tso=False), "ve-replay": dict(gro=False, gso=False, tso=False)}

    def routes(self):
        return {leaf: f"192.168.2.1 via {self.route_via} dev eth0 src {self.addr[leaf]} uid 1000" for leaf in self.leaves}

    def chrony(self):
        c = META["chrony_before"]["fjord2"]
        return {leaf: (c["tracking_csv"] if self.chrony_good else "", c["sources_csv"]) for leaf in self.leaves}

    def ping(self, leaf, n=bottleneck.PROBES):
        return [self.rtt] * n

    def ntp(self, leaf, n=bottleneck.PROBES):
        return Proc(json.dumps([self.rtt] * n).encode())

    def phase(self, plan, k, size, count=1, period_s=0.0, duration_s=0.0, during=None):
        self.ks.append(k)
        extra = during(time.time() - 10) if during else None
        out = {}
        for s, slots in plan.items():
            flows = []
            for slot in slots:
                if duration_s > 0:
                    n = 20 + (slot * 3 if self.unfair else 0)
                    msgs = [[size, 0.2, 0.1, i * 0.2] for i in range(n)]
                elif count == 1 and size < 1e5:
                    msgs = [[size, 0.3 + 0.01 * slot, 0.05, 0.0]]
                else:
                    msgs = [[size, size * 8 / self.rate / 1e6, size * 8 / (self.rate * 1e6), i * 4.0] for i in range(count)]
                flows.append(dict(sport=layout.sport(k, slot), msgs=msgs, error=None))
            out[s] = flows
            sent = bottleneck.sent_bytes(flows)
            self.cls += sent * self.overhead
            self.nft[self.addr[s]] = self.nft.get(self.addr[s], 0) + sent * 1.036
        if size == bottleneck.MSG_29K and count == 1 and sum(map(len, plan.values())) == 24 and self.burst_drops:
            self.drops += 30
        if during:
            out["_during"] = extra
        return out


def run(lab, disc="fifo"):
    report = bottleneck.Report()
    bottleneck.battery(lab, CFG, disc, 170, report)
    return dict((what, status) for status, what in report.lines), report


def test_battery_passes_a_healthy_testbed_under_both_disciplines(capsys):
    for disc in ("fifo", "fair"):
        lab = FakeLab()
        got, report = run(lab, disc)
        assert not report.failed, capsys.readouterr().out
        want = {"tree", "offloads", "rate", "counters", "nft", "fairness 8", "fairness 16", "isolation", "burst 8",
                "burst 24", "control", "path"}
        assert set(got) == want
        assert got["isolation"] == "INFO"
        assert got["fairness 16"] == ("INFO" if disc == "fifo" else "PASS")
        assert len(set(lab.ks)) == len(bottleneck.PHASES)  # one port block per phase
    assert "PASS  rate" in capsys.readouterr().out


@pytest.mark.parametrize("lab, disc, what", [
    (FakeLab(tree_ok=False), "fifo", "tree"),
    (FakeLab(offload_on=True), "fifo", "offloads"),
    (FakeLab(rate=RATE * 0.95), "fifo", "rate"),
    (FakeLab(overhead=1.2), "fair", "counters"),
    (FakeLab(unfair=True), "fair", "fairness 8"),
    (FakeLab(burst_drops=False), "fifo", "burst 24"),
    (FakeLab(rtt=3.0), "fair", "control"),
    (FakeLab(chrony=False), "fair", "control"),
    (FakeLab(route_via="192.168.2.1"), "fifo", "path"),
    (FakeLab(redirects=1), "fifo", "path"),
])
def test_battery_fails_the_broken_part(lab, disc, what, capsys):
    got, report = run(lab, disc)
    assert report.failed and got[what] == "FAIL", capsys.readouterr().out


def test_unfair_fifo_and_a_burst_without_drops_under_fair_are_only_reported():
    got, report = run(FakeLab(unfair=True, burst_drops=False), "fifo")
    assert got["fairness 8"] == "INFO" and got["burst 24"] == "FAIL"
    got, report = run(FakeLab(unfair=True, burst_drops=False), "fair")
    assert got["burst 24"] == "PASS" and got["fairness 16"] == "FAIL"


def test_config_and_sink_port(tmp_path, capsys):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(dict(rate_mbit=5, delay_ms=10, buffer_pkts=300, hub_ports=[5555])))
    cfg = bottleneck.load_config(p, "10.0.0.1")
    assert cfg["hub_addr"] == "10.0.0.1" and cfg["buffer_pkts"] == 300 and cfg["leaves"] == CFG["leaves"]
    args = type("A", (), dict(config=p, host=None, port=5557, buffer=None, discipline="fifo"))
    assert bottleneck.check(args) == 2  # the sink port would not be shaped
    assert netsetup.SYSCTLS  # the battery and the runner share one module
