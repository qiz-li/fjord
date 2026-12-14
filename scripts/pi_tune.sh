#!/bin/bash
# Make a Raspberry Pi 3 B+ edge node quiet and repeatable for timing measurements. Idempotent; run on the node,
# then reboot. Every node gets the same settings; only the chrony role differs.
#   sudo scripts/pi_tune.sh server|client <server-ip>
set -euo pipefail
ROLE=${1:?server or client}
SERVER=${2:-192.168.2.2}
SUBNET=${SUBNET:-192.168.2.0/24}
CFG=/boot/firmware/config.txt

# Firmware: fixed ARM clock at the 3B+'s soft-limit speed, core and SDRAM clocks held at their maximum without
# force_turbo (no warranty bit), no Energy-Efficient Ethernet, radios and unused hardware off.
python3 - "$CFG" <<'EOF'
import sys, re
path = sys.argv[1]
lines = open(path).read().splitlines()
want = {"arm_freq": "1200", "core_freq_min": "400", "sdram_freq_min": "450", "camera_auto_detect": "0",
        "display_auto_detect": "0"}
params = ["dtparam=audio=off", "dtparam=eee=off", "dtoverlay=disable-wifi", "dtoverlay=disable-bt"]
out, section = [], None
for l in lines:
    if l.startswith("["):
        section = l
    key = l.split("=", 1)[0].strip()
    if section is None and key in want:          # defaults at the top, before any [section]
        l = f"{key}={want.pop(key)}"
    if l.strip() == "dtparam=audio=on":
        l = "dtparam=audio=off"
    if l.strip() in params:
        params.remove(l.strip())
    if section == "[all]" and key in want:
        l = f"{key}={want.pop(key)}"
    out.append(l)
if "[all]" not in out:
    out.append("[all]")
for k, v in want.items():
    out.append(f"{k}={v}")
out += params
open(path, "w").write("\n".join(out) + "\n")
EOF

# Background work that can wake up mid-run, and radios.
for unit in bluetooth.service wpa_supplicant.service avahi-daemon.service avahi-daemon.socket cron.service \
    udisks2.service dpkg-db-backup.timer logrotate.timer man-db.timer e2scrub_all.timer fstrim.timer \
    apt-daily.timer apt-daily-upgrade.timer systemd-tmpfiles-clean.timer systemd-timesyncd.service; do
    systemctl disable --now "$unit" >/dev/null 2>&1 || true
done

systemctl mask systemd-tmpfiles-clean.timer >/dev/null 2>&1 || true  # static timer: disable does not stop it

# Swap stays in RAM (zram) but never writes back to the SD card.
mkdir -p /etc/rpi/swap.conf.d
printf '[Main]\nMechanism=zram\n' > /etc/rpi/swap.conf.d/90-fjord.conf

# Journal in RAM, so logging does not write to the SD card during runs.
mkdir -p /etc/systemd/journald.conf.d
printf '[Journal]\nStorage=volatile\nRuntimeMaxUse=32M\n' > /etc/systemd/journald.conf.d/90-fjord.conf

# Measurement settings shared with scripts/pi_setup.sh.
echo sch_netem > /etc/modules-load.d/fjord.conf
# The source ports 51200-65535 are reserved for the sensors (each binds a fixed port), and no TCP metrics carry over
# from one connection to the next.
printf '%s\n' net.ipv4.tcp_slow_start_after_idle=0 net.ipv4.tcp_no_metrics_save=1 \
    net.ipv4.ip_local_reserved_ports=51200-65535 > /etc/sysctl.d/90-fjord.conf
sysctl -q -p /etc/sysctl.d/90-fjord.conf

# Names without mDNS.
# cloud-init rewrites /etc/hosts from its template at every boot, so the names go into the template too.
for f in /etc/hosts /etc/cloud/templates/hosts.debian.tmpl; do
    [ -f "$f" ] || continue
    sed -i '/# fjord-hosts/d' "$f"
    printf '192.168.2.1 hub # fjord-hosts\n192.168.2.2 fjord # fjord-hosts\n192.168.2.3 fjord2 # fjord-hosts\n192.168.2.4 fjord3 # fjord-hosts\n' >> "$f"
done

# Clock sync on the isolated LAN: one node serves its own clock, the others follow it closely. Steps are only
# allowed in the first updates after start, never during a run.
if [ "$ROLE" = server ]; then
    cat > /etc/chrony/chrony.conf <<EOF
# fjord: isolated LAN time server. Set its clock from a trusted host before a run.
local stratum 8
allow $SUBNET
makestep 1 3
driftfile /var/lib/chrony/chrony.drift
log tracking statistics
logdir /var/log/chrony
EOF
else
    cat > /etc/chrony/chrony.conf <<EOF
# fjord: follow the LAN time server.
server $SERVER iburst minpoll -2 maxpoll 0 xleave
makestep 0.1 3
driftfile /var/lib/chrony/chrony.drift
log tracking measurements statistics
logdir /var/log/chrony
EOF
fi
systemctl enable chrony >/dev/null 2>&1
systemctl restart chrony
echo "tuned as chrony $ROLE; reboot to apply firmware, swap and journal settings"
