#!/bin/bash
# Network state for the three-Pi shared-uplink runs. Run as root on each Pi; every mode is idempotent.
#   sudo scripts/pi_uplink.sh router   on the router: forwarding without redirects, offloads off, the replay namespace
#                                      (proxy ARP, same TCP settings), reserved source ports, per-source counters
#   sudo scripts/pi_uplink.sh leaf     on each leaf: a /32 route to the hub via the router, no redirects accepted
#   sudo scripts/pi_uplink.sh down     undo either, and remove the shaper
#   sudo scripts/pi_uplink.sh status   print all of it
# The shaper itself is installed per run by fjord.netsetup.apply_tree. Addresses come from the environment:
# HUB_ADDR, ROUTER_ADDR, REPLAY_ADDR, LEAF_ADDRS, HUB_PORTS, IFACE, REPLAY_NS.
set -euo pipefail

# The admin tools are in /usr/sbin on the Pis; resolve each to an absolute path once.
tool() { local d; for d in /usr/sbin /usr/bin /sbin /bin; do [ -x "$d/$1" ] && { echo "$d/$1"; return; }; done; echo "$1"; }
TC=$(tool tc); NFT=$(tool nft); SYSCTL=$(tool sysctl); ETHTOOL=$(tool ethtool); IP=$(tool ip)

IF=${IFACE:-eth0}
HUB=${HUB_ADDR:-192.168.2.1}
ROUTER=${ROUTER_ADDR:-192.168.2.2}
NS=${REPLAY_NS:-replay}
VETH=ve-$NS
REPLAY=${REPLAY_ADDR:-192.168.2.12}
LEAVES=${LEAF_ADDRS:-192.168.2.3 192.168.2.4}
PORTS=${HUB_PORTS:-5555, 5557}
RESERVED=51200-65535
# Copied from the machine into the namespace, which starts from kernel defaults. Keep in step with netsetup.SYSCTLS.
TCP_KEYS="tcp_early_retrans tcp_wmem tcp_sack tcp_timestamps tcp_slow_start_after_idle tcp_congestion_control tcp_no_metrics_save"
SHOWN="$(for k in $TCP_KEYS; do printf 'net.ipv4.%s ' "$k"; done)net.ipv4.ip_local_reserved_ports"

has_ns() { "$IP" netns list | awk '{print $1}' | grep -qx "$NS"; }
in_ns() { "$IP" netns exec "$NS" "$@"; }

router() {
  "$SYSCTL" -qw net.ipv4.ip_forward=1 net.ipv4.conf.all.send_redirects=0 net.ipv4.conf.default.send_redirects=0 \
    "net.ipv4.conf.$IF.send_redirects=0" "net.ipv4.conf.$IF.proxy_arp=1" \
    net.ipv4.tcp_no_metrics_save=1 "net.ipv4.ip_local_reserved_ports=$RESERVED"
  "$ETHTOOL" -K "$IF" gro off gso off tso off

  has_ns || "$IP" netns add "$NS"
  "$IP" link show "$VETH" >/dev/null 2>&1 || "$IP" link add "$VETH" type veth peer name up0 netns "$NS"
  "$SYSCTL" -qw "net.ipv4.conf.$VETH.proxy_arp=1" "net.ipv4.conf.$VETH.send_redirects=0"
  "$IP" link set "$VETH" up
  "$IP" route replace "$REPLAY/32" dev "$VETH"
  "$IP" -n "$NS" link set lo up
  "$IP" -n "$NS" addr replace "$REPLAY/24" dev up0
  "$IP" -n "$NS" link set up0 up
  "$ETHTOOL" -K "$VETH" gro off gso off tso off
  in_ns "$ETHTOOL" -K up0 gro off gso off tso off
  for key in $TCP_KEYS; do
    in_ns "$SYSCTL" -qw "net.ipv4.$key=$("$SYSCTL" -n "net.ipv4.$key")"
  done
  in_ns "$SYSCTL" -qw "net.ipv4.ip_local_reserved_ports=$RESERVED"

  # Bytes per source to the hub's ports, counted where the router forwards them (fresh counters on every call).
  {
    echo "table inet fjord"
    echo "delete table inet fjord"
    echo "table inet fjord {"
    echo "  chain count_fwd {"
    echo "    type filter hook forward priority 0; policy accept;"
    for src in $LEAVES $REPLAY; do
      echo "    ip saddr $src ip daddr $HUB tcp dport { $PORTS } counter"
    done
    echo "  }"
    echo "}"
  } | "$NFT" -f -
}

leaf() {
  "$IP" route replace "$HUB/32" via "$ROUTER" dev "$IF"
  "$SYSCTL" -qw net.ipv4.conf.all.accept_redirects=0 net.ipv4.conf.default.accept_redirects=0 \
    "net.ipv4.conf.$IF.accept_redirects=0" net.ipv4.tcp_no_metrics_save=1 "net.ipv4.ip_local_reserved_ports=$RESERVED"
  "$IP" route flush cache
}

down() {
  "$TC" qdisc del dev "$IF" root 2>/dev/null || true
  "$NFT" delete table inet fjord 2>/dev/null || true
  if has_ns; then "$IP" netns del "$NS"; fi
  "$IP" link del "$VETH" 2>/dev/null || true
  "$IP" route del "$HUB/32" via "$ROUTER" dev "$IF" 2>/dev/null || true
  "$SYSCTL" -qw net.ipv4.ip_forward=0 net.ipv4.conf.all.send_redirects=1 net.ipv4.conf.default.send_redirects=1 \
    "net.ipv4.conf.$IF.send_redirects=1" "net.ipv4.conf.$IF.proxy_arp=0" \
    net.ipv4.conf.all.accept_redirects=1 net.ipv4.conf.default.accept_redirects=1 "net.ipv4.conf.$IF.accept_redirects=1"
  "$ETHTOOL" -K "$IF" gro on gso on tso on 2>/dev/null || "$ETHTOOL" -K "$IF" gro on gso on || true
  "$IP" route flush cache
  # Reserved ports and tcp_no_metrics_save stay: scripts/pi_tune.sh makes them permanent.
}

offload_line() { local dev=$1; shift; "$@" "$ETHTOOL" -k "$dev" 2>/dev/null | grep -E '^(generic-receive|generic-segmentation|tcp-segmentation)-offload:' | tr '\n' ' '; echo; }

status() {
  set +e
  echo "== $(hostname) $IF"
  "$SYSCTL" net.ipv4.ip_forward net.ipv4.conf.all.send_redirects "net.ipv4.conf.$IF.send_redirects" \
    "net.ipv4.conf.$IF.proxy_arp" net.ipv4.conf.all.accept_redirects "net.ipv4.conf.$IF.accept_redirects"
  echo "-- route to the hub"; "$IP" route get "$HUB" || true
  echo "-- offloads $IF: $(offload_line "$IF")"
  echo "-- TCP settings"; "$SYSCTL" $SHOWN
  echo "-- IcmpOutRedirects $(awk '/^Icmp:/ {if (!h) {for (i = 1; i <= NF; i++) if ($i == "OutRedirects") c = i; h = 1} else print $c}' /proc/net/snmp)"
  if has_ns; then
    echo "-- namespace $NS"
    "$IP" -n "$NS" -br addr show
    echo "offloads $VETH: $(offload_line "$VETH")"
    echo "offloads up0 (in $NS): $(offload_line up0 in_ns)"
    "$SYSCTL" "net.ipv4.conf.$VETH.proxy_arp"
    in_ns "$SYSCTL" $SHOWN | sed "s/^/$NS: /"
  else
    echo "-- no namespace $NS"
  fi
  echo "-- nft"; "$NFT" list table inet fjord 2>/dev/null || echo "no table inet fjord"
  echo "-- tc"
  "$TC" -s qdisc show dev "$IF"
  "$TC" -s class show dev "$IF"
  "$TC" filter show dev "$IF"
  "$TC" filter show dev "$IF" parent 30: 2>/dev/null || true
}

case "${1:-status}" in
  router | leaf | down | status) "${1:-status}" ;;
  *) echo "usage: $0 router|leaf|down|status" >&2; exit 2 ;;
esac
