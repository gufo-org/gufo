# Runs link-kick.sh on a fake sysfs tree: no USB4 hardware, no root, no wait.
# Prepended by Nix: link_kick, the built script. runCommand runs this with `set -e`.
#
# The host is a GMKtec EVO-X5 Pro: an Intel Thunderbolt 5 controller, which has no ACPI
# reset, beside the two Strix Halo NHIs.

intel=0000:67:00.0
amd1=0000:97:00.5
amd2=0000:97:00.6
root=$PWD/root
state=$root/state
pci=$root/sys/bus/pci/devices
tb=$root/sys/bus/thunderbolt/devices
drv=$root/sys/bus/pci/drivers/thunderbolt

substitute "$link_kick" kick \
  --replace-fail /run/gufo-usb4-link-kick "$state" \
  --replace-fail /sys/ "$root/sys/" \
  --replace-fail /proc/ "$root/proc/" \
  --replace-fail "sleep 2" "sleep 0"

fail() {
  echo "link-kick test: $*" >&2
  cat log >&2
  exit 1
}

# nhi ADDRESS VENDOR DEVICE RESET_METHODS DOMAIN LINK
nhi() {
  local d=$pci/$1 n=$5
  mkdir -p "$d/domain$n/$n-0/usb4_port1"
  echo "$2" >"$d/vendor"
  echo "$3" >"$d/device"
  echo "$4" >"$d/reset_method"
  : >"$d/reset"
  ln -s "$drv" "$d/driver"
  echo "$6" >"$d/domain$n/$n-0/usb4_port1/link"
  ln -s "$d/domain$n" "$tb/domain$n"
  ln -s "$d/domain$n/$n-0" "$tb/$n-0"
}

# host AMD_RESET_METHODS INTEL_DOMAIN AMD1_DOMAIN: only the second Strix Halo NHI has a link.
host() {
  rm -rf "$root/sys" "$root/proc"
  mkdir -p "$pci" "$tb" "$drv" "$root/proc"
  echo "thunderbolt 1 0 - Live 0x0" >"$root/proc/modules"
  echo "1000.00 1000.00" >"$root/proc/uptime"
  nhi "$intel" 0x8086 0x5781 "pm bus" "$2" none
  nhi "$amd1" 0x1022 0x158d "$1" "$3" none
  nhi "$amd2" 0x1022 0x158e "$1" 2 usb4
}

# Two runs: the first records the cables without a link, which are then made to look
# down since 1970.
kick() {
  bash kick >log 2>&1 || fail "$1: first run failed"
  [ ! -s "$pci/$amd1/reset" ] || fail "$1: reset a router on the first run"
  for f in "$state"/*-down-since; do echo 0 >"$f"; done
  bash kick >log 2>&1 || fail "$1: second run failed"
  [ ! -s "$pci/$intel/reset" ] || fail "$1: reset the Intel controller"
  ! grep -q "$intel" log || fail "$1: acted on the Intel controller"
  [ ! -s "$pci/$amd2/reset" ] || fail "$1: reset a router whose cable is up"
}

host "acpi pm" 0 1
kick "no link"
[ "$(cat "$pci/$amd1/reset")" = 1 ] || fail "no link: did not reset the Strix Halo router"
[ "$(cat "$drv/unbind") $(cat "$drv/bind")" = "$amd1 $amd1" ] || fail "no link: wrong NHI rebound"
[ "$(cat "$pci/$amd1/reset_method")" = "acpi pm" ] || fail "no link: reset_method not restored"

# The two domains trade numbers, as after a rebind: the count stays with the router, so it
# gets its two remaining resets and no more.
for n in 2 3; do
  host "acpi pm" 1 0
  kick "renumbered"
  grep -q "($n/3)" log || fail "renumbered: expected reset $n/3"
done
host "acpi pm" 1 0
kick "three resets"
[ ! -s "$pci/$amd1/reset" ] || fail "three resets: reset a router a fourth time"

# Without an ACPI reset the router keeps its driver.
rm -rf "$state"
host "pm" 0 1
kick "no ACPI reset"
[ ! -e "$drv/unbind" ] || fail "no ACPI reset: unbound a router it cannot reset"
