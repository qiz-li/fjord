#!/bin/bash
# One-time setup of a fresh Raspberry Pi OS Lite (64-bit) node, run on the node. Needs internet.
#   scripts/pi_setup.sh [address]    the node's address on the cable, default 192.168.2.2 (the router)
set -euo pipefail
ADDR=${1:-192.168.2.2}

sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -yqq rsync iperf3 ethtool iproute2 nftables chrony
command -v uv >/dev/null || [ -x "$HOME/.local/bin/uv" ] || curl -LsSf https://astral.sh/uv/0.12.19/install.sh | sh

# Measurement settings: netem available, no slow start between requests, fixed CPU frequency policy,
# and no background jobs waking up mid-run.
echo sch_netem | sudo tee /etc/modules-load.d/fjord.conf >/dev/null
printf '%s\n' net.ipv4.tcp_slow_start_after_idle=0 net.ipv4.tcp_no_metrics_save=1 \
    net.ipv4.ip_local_reserved_ports=51200-65535 | sudo tee /etc/sysctl.d/90-fjord.conf >/dev/null
sudo tee /etc/systemd/system/fjord-governor.service >/dev/null <<'UNIT'
[Unit]
Description=Set CPU governor to performance for fjord measurements
After=multi-user.target
[Service]
Type=oneshot
ExecStart=/bin/sh -c "for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > $g; done"
RemainAfterExit=yes
[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --quiet fjord-governor.service
for unit in apt-daily.timer apt-daily-upgrade.timer man-db.timer e2scrub_all.timer fstrim.timer; do
    sudo systemctl disable --now "$unit" 2>/dev/null || true
done

# Fixed address on the direct cable to the hub.
sudo nmcli con mod "Wired connection 1" ipv4.method manual ipv4.addresses "$ADDR/24" \
    ipv4.gateway 192.168.2.1 ipv4.dns 1.1.1.1 ipv6.method link-local connection.autoconnect yes

echo "Done ($ADDR). Run scripts/pi_tune.sh next, then reboot."
