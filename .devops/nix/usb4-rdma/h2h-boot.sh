# Applies AMD's "USB4 H2H Enhancement" early in boot (see module.nix).
# Prepended by Nix: ko, verified (newline-separated "board_name|bios_version"), marker,
# metrics_dir (empty: no metrics). writeShellApplication runs this with
# `set -euo pipefail`.
#
# The routers read the setting only while they start: send it to the SMU, then reset
# both routers through ACPI. This runs before the thunderbolt driver is loaded (it is
# blacklisted for udev, and the unit is ordered before systemd-modules-load and the udev
# coldplug), so this host has no XDomain, no DMA ring and no thunderbolt_ibverbs yet: the
# reset cannot leave anything behind. The peer only sees its cable drop and come back,
# as during any reboot of this host.
#
# It never resets a router the driver already owns. On Linux 7.3, unbinding an NHI while
# a peer is connected leaves that XDomain registered (tb_switch_remove() calls
# tb_xdomain_remove(), which since a8937f35cf39 no longer unregisters it), and the next
# "new host found" on that cable fails with "sysfs: cannot create duplicate filename"
# until a reboot. To apply H2H again, reboot.

# Once per boot. Started again later (a deploy starts sysinit.target, which pulls this
# unit in again; or by hand), it does nothing: by then the driver owns the routers. The
# states it can refuse in (late, blocked) exit 0, so such a start never fails a deploy;
# the metrics carry them.
ran=/run/gufo-usb4-h2h/ran
if [ -e "$ran" ]; then
  echo "gufo-usb4-h2h: already ran this boot; reboot to apply H2H again"
  exit 0
fi
mkdir -p "$(dirname "$ran")"
: >"$ran"

applied=0
blocked=0
late=0
own_marker=0
declare -A saved_method=()

log() { echo "gufo-usb4-h2h: $*"; }

nhis() { # Strix Halo USB4 host routers: AMD 1022:158d and 1022:158e
  local d
  for d in /sys/bus/pci/devices/*; do
    [ "$(cat "$d/vendor")" = 0x1022 ] || continue
    case $(cat "$d/device") in 0x158d | 0x158e) basename "$d" ;; esac
  done
}

# shellcheck disable=SC2329 # called from the EXIT trap
write_metrics() {
  [ -n "$metrics_dir" ] || return 0
  local f="$metrics_dir/usb4_h2h.prom"
  mkdir -p "$metrics_dir"
  {
    echo "# HELP usb4_h2h_applied 1 if the SMU accepted USB4 H2H Enhancement and the routers were reset this boot."
    echo "# TYPE usb4_h2h_applied gauge"
    echo "usb4_h2h_applied $applied"
    echo "# HELP usb4_h2h_blocked 1 if the service refused to send the SMU message (unverified board/BIOS, or a marker left by an unfinished attempt)."
    echo "# TYPE usb4_h2h_blocked gauge"
    echo "usb4_h2h_blocked $blocked"
    echo "# HELP usb4_h2h_late 1 if the thunderbolt driver already had the routers, so H2H was not sent."
    echo "# TYPE usb4_h2h_late gauge"
    echo "usb4_h2h_late $late"
    echo "# HELP usb4_h2h_last_run_timestamp_seconds When the gufo-usb4-h2h service last finished."
    echo "# TYPE usb4_h2h_last_run_timestamp_seconds gauge"
    echo "usb4_h2h_last_run_timestamp_seconds $(date +%s)"
  } >"$f.tmp"
  mv "$f.tmp" "$f"
}

# Runs on every exit, error or timeout (SIGTERM): restore the reset methods, drop the
# marker, and load the driver, which nothing else loads before systemd-modules-load (it
# is blacklisted for udev). A hang never reaches it, which is what the marker is for.
# shellcheck disable=SC2329 # called from the EXIT trap
cleanup() {
  local rc=$? p
  trap - EXIT
  for p in "${!saved_method[@]}"; do
    echo "${saved_method[$p]}" >"/sys/bus/pci/devices/$p/reset_method" 2>/dev/null ||
      log "could not restore reset_method of $p"
  done
  if [ "$own_marker" = 1 ]; then
    rm -f "$marker"
    sync
  fi
  if ! grep -q '^thunderbolt ' /proc/modules; then
    modprobe thunderbolt || log "could not load thunderbolt"
  fi
  write_metrics || log "could not write metrics"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM

if grep -q '^thunderbolt ' /proc/modules; then
  log "thunderbolt is already loaded: H2H is sent only before it binds the routers. Not applied"
  late=1
  exit 0
fi

# Only while booting: a start on a running system (H2H enabled by a deploy, no reboot
# yet) must not reset routers the peer may be using.
case $(systemctl is-system-running 2>/dev/null || true) in
  initializing | starting) ;;
  *)
    log "the system is already up: H2H is applied at boot only. Not applied"
    late=1
    exit 0
    ;;
esac

# Only boards and BIOS versions on which the SMU message and router instances were
# verified: a BIOS update turns H2H off until it is checked again.
board=$(cat /sys/class/dmi/id/board_name)
bios=$(cat /sys/class/dmi/id/bios_version)
if ! grep -qxF "$board|$bios" <<<"$verified"; then
  log "board '$board' BIOS '$bios' is not verified: H2H not applied"
  blocked=1
  exit 0
fi
# The marker is written before the SMU message and removed by cleanup. If it is still
# there, the last attempt never finished (the machine hung, or lost power): skip, so
# one power cycle gives a clean boot.
if [ -e "$marker" ]; then
  log "$marker exists: the last attempt did not finish. H2H not applied; remove it and reboot to retry"
  blocked=1
  exit 0
fi

[ "$(nhis | wc -l)" = 2 ] || {
  log "expected 2 Strix Halo NHIs"
  exit 1
}
for p in $(nhis); do
  if [ -e "/sys/bus/pci/devices/$p/driver" ]; then
    log "$p is already bound to $(basename "$(readlink "/sys/bus/pci/devices/$p/driver")"): H2H not applied"
    late=1
    exit 0
  fi
done

mkdir -p "$(dirname "$marker")"
: >"$marker"
sync
own_marker=1

before=$(dmesg | wc -l)
insmod "$ko" enable=1
out=$(dmesg | tail -n +"$((before + 1))" | grep bos_usb4h2h || true)
rmmod bos_usb4h2h
printf '%s\n' "$out" | sed 's/^\[[^]]*\] //'
if [ "$(printf '%s\n' "$out" | grep -c 'USB config update.*response 0x1,' || true)" != 2 ]; then
  log "the SMU did not accept the message: routers not reset"
  exit 1
fi

# No driver is bound, so nothing on this host holds the routers while they restart.
for p in $(nhis); do
  d=/sys/bus/pci/devices/$p
  saved_method[$p]=$(cat "$d/reset_method")
  echo acpi >"$d/reset_method"
  echo 1 >"$d/reset"
  echo "${saved_method[$p]}" >"$d/reset_method"
  unset "saved_method[$p]"
  log "$p reset"
done
applied=1
log "H2H sent and both routers reset; the links train once thunderbolt binds them"
exit 0
