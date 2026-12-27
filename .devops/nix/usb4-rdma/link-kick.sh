# Brings back a USB4 cable that has stayed without a link (see module.nix).
# Prepended by Nix: state_dir. writeShellApplication runs this with `set -euo pipefail`.
#
# When both hosts reset their routers at nearly the same time (both rebooting), a cable
# can stay down until one side resets again (upstream tools/usb4-h2h/usb4-h2h.sh). This
# resets the router of a domain only while its USB4 port has no XDomain at all (usb4_port
# "link" reads "none"): then no XDomain, no DMA ring and no thunderbolt_ibverbs rail
# exists on it, so unbinding the NHI leaves nothing behind, and the cable it would drop
# is already down. The H2H setting survives the reset (the SMU keeps it until reboot).
# It never touches a cable that is up, slow (10 Gb/s per lane: replug it) or stale, nor
# a domain that still has any XDomain entry or usb4_rdma device: after a peer unplug the
# XDomain is unregistered by a workqueue that can wait on verbs users (no
# disassociate_ucontext in thunderbolt_ibverbs), and an unbind then blocks in
# flush_workqueue with the NHI device lock held. It runs on one host of the pair only
# (linkKick), so the two hosts never kick at the same moment. Other Thunderbolt
# controllers in the host are never touched.

min_uptime=300 # the peer may still be booting
dead_for=240   # a cable must have had no link this long
max_kicks=3    # per router and boot

drv=/sys/bus/pci/drivers/thunderbolt
devs=/sys/bus/thunderbolt/devices

log() { echo "gufo-usb4-link-kick: $*"; }

grep -q '^thunderbolt ' /proc/modules || exit 0
[ "$(cut -d. -f1 /proc/uptime)" -ge "$min_uptime" ] || exit 0
now=$(date +%s)
mkdir -p "$state_dir"

# Whether a PCI device is a Strix Halo USB4 host router: AMD 1022:158d or 1022:158e.
is_strix_halo_nhi() {
  [ "$(cat "$1/vendor")" = 0x1022 ] || return 1
  case $(cat "$1/device") in 0x158d | 0x158e) ;; *) return 1 ;; esac
}

# Whatever happens below, every Strix Halo NHI ends up bound again: the loop must unbind
# no other.
# shellcheck disable=SC2329 # called from the EXIT trap
rebind() {
  local d
  for d in /sys/bus/pci/devices/*; do
    is_strix_halo_nhi "$d" || continue
    if [ ! -e "$d/driver" ]; then
      basename "$d" >"$drv/bind" 2>/dev/null || log "could not bind $(basename "$d")"
    fi
  done
}
trap rebind EXIT

for dom in "$devs"/domain[0-9]*; do
  [ -e "$dom" ] || continue
  n=${dom##*domain}
  nhi=$(basename "$(dirname "$(readlink -f "$dom")")")
  d=/sys/bus/pci/devices/$nhi
  is_strix_halo_nhi "$d" || continue
  # By PCI address: a rebound NHI can come back under another domain number.
  down=$state_dir/$nhi-down-since

  # Leftovers of an earlier unbind with a peer connected: only a reboot clears them.
  # Any other XDomain entry (live, or still being torn down): not idle, leave it.
  stale=0
  busy=0
  for l in "$devs/$n"-[1-9]*; do
    [ -L "$l" ] || continue
    if [ -e "$l" ]; then busy=1; else stale=1; fi
  done
  if [ "$stale" = 1 ]; then
    log "domain$n ($nhi): stale XDomain on the bus; reboot this host to clear it"
    rm -f "$down"
    continue
  fi
  # usb4_rdma devices of this domain: index = domain * 5 + lane (thunderbolt_ibverbs
  # ibdev.c), two lanes per cable.
  for i in $((n * 5)) $((n * 5 + 1)); do
    [ -e "/sys/class/infiniband/usb4_rdma$i" ] && busy=1
  done
  if [ "$busy" = 1 ]; then
    rm -f "$down"
    continue
  fi

  link=none
  for f in "$devs/$n-0"/usb4_port*/link; do
    [ -e "$f" ] || continue
    v=$(timeout 5 cat "$f" 2>/dev/null || echo unknown)
    [ "$v" = none ] || link=$v
  done
  if [ "$link" != none ]; then
    rm -f "$down"
    continue
  fi
  if [ ! -e "$down" ]; then
    echo "$now" >"$down"
    continue
  fi
  since=$(cat "$down")
  [ $((now - since)) -ge "$dead_for" ] || continue

  # Still no link 2 s later, and still no XDomain: a plug being handled right now would
  # show up in either.
  sleep 2
  again=none
  for f in "$devs/$n-0"/usb4_port*/link; do
    [ -e "$f" ] || continue
    v=$(timeout 5 cat "$f" 2>/dev/null || echo unknown)
    [ "$v" = none ] || again=$v
  done
  for l in "$devs/$n"-[1-9]*; do
    [ -L "$l" ] && again=xdomain
  done
  if [ "$again" != none ]; then
    rm -f "$down"
    continue
  fi

  kicks=$(cat "$state_dir/$nhi-kicks" 2>/dev/null || echo 0)
  if [ "$kicks" -ge "$max_kicks" ]; then
    log "domain$n ($nhi): still no link after $kicks resets this boot; leaving it"
    continue
  fi
  if ! grep -qw acpi "$d/reset_method"; then
    log "domain$n ($nhi): no link, but no ACPI reset either; leaving it"
    continue
  fi
  echo $((kicks + 1)) >"$state_dir/$nhi-kicks"
  log "domain$n ($nhi): no link for $((now - since)) s; resetting its router ($((kicks + 1))/$max_kicks)"
  echo "$nhi" >"$drv/unbind"
  saved=$(cat "$d/reset_method")
  echo acpi >"$d/reset_method"
  echo 1 >"$d/reset" || log "reset of $nhi failed"
  echo "$saved" >"$d/reset_method"
  echo "$nhi" >"$drv/bind"
  rm -f "$down"
done
