#!/bin/sh
# Shape this container's egress, then exec the given command.
# netem only shapes outgoing packets, so both hub and edge run this
# (the hub's egress is the small response path).
#   RATE   e.g. 10mbit (unset/empty = no shaping)
#   DELAY  one-way delay, e.g. 5ms
#   LIMIT  netem queue in packets; keep >= BDP/MTU plus headroom
set -eu
IFACE=${IFACE:-eth0}

if [ -n "${RATE:-}" ]; then
    # Disable segmentation offloads so netem sees real MTU-sized packets.
    ethtool -K "$IFACE" tso off gso off gro off 2>/dev/null || true
    tc qdisc replace dev "$IFACE" root netem delay "${DELAY:-0ms}" rate "$RATE" limit "${LIMIT:-1000}"
    echo "shape: $(tc qdisc show dev "$IFACE" | head -1)"
else
    tc qdisc del dev "$IFACE" root 2>/dev/null || true
    echo "shape: unshaped"
fi

exec "$@"
