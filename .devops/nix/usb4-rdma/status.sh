# Read-only: each cable's partner, lane speed and lanes, stale XDomains, port link
# state, and this boot's gufo-usb4-h2h / gufo-usb4-link-kick lines. Never touches a
# router. writeShellApplication runs this with `set -euo pipefail`.

for p in /sys/bus/thunderbolt/devices/[0-9]-[1-9]; do
  if [ -L "$p" ] && [ ! -e "$p" ]; then
    echo "$(basename "$p"): STALE XDomain (reboot this host)"
    continue
  fi
  [ -e "$p/rx_speed" ] || continue
  echo "$(basename "$p"): $(cat "$p/device_name" 2>/dev/null || echo '?')" \
    "rx $(cat "$p/rx_speed") x$(cat "$p/rx_lanes"), tx $(cat "$p/tx_speed") x$(cat "$p/tx_lanes")"
done
for f in /sys/bus/thunderbolt/devices/[0-9]-0/usb4_port*/link; do
  [ -e "$f" ] || continue
  echo "$(basename "$(dirname "$(dirname "$f")")")/$(basename "$(dirname "$f")"): link $(timeout 5 cat "$f" || echo '?')"
done
journalctl -b -u gufo-usb4-h2h -u gufo-usb4-link-kick --no-pager -o cat |
  grep -E '^(gufo-usb4-|bos_usb4h2h)' || true
