# Reloads thunderbolt_ibverbs on this host after the driver stopped its rails (see
# module.nix). Runs as root. writeShellApplication runs this with `set -euo pipefail`.

mod=thunderbolt_ibverbs
# The module of the current system: after a switch, modprobe would still load the
# booted one.
ko=/run/current-system/kernel-modules/lib/modules/$(uname -r)/extra/$mod.ko
users=$(find /proc/[0-9]*/fd -lname '/dev/infiniband/*' 2>/dev/null |
  cut -d/ -f3 | sort -u | tr '\n' ' ')
if [ -n "$users" ]; then
  echo "RDMA devices in use by pid(s): $users- stop them first" >&2
  for p in $users; do echo "  $p $(tr '\0' ' ' <"/proc/$p/cmdline" | cut -c1-120)" >&2; done
  exit 1
fi
modprobe -a ib_core thunderbolt configfs
if grep -q "^$mod " /proc/modules; then
  echo "unloading $mod (srcversion $(cat /sys/module/$mod/srcversion))"
  rmmod "$mod"
fi
opts=$(modprobe -c | awk -v m="$mod" '$1 == "options" && $2 == m { $1 = ""; $2 = ""; print }')
if [ -e "$ko" ]; then
  echo "loading $(readlink -f "$ko")"
  # shellcheck disable=SC2086 # one word per module option
  insmod "$ko" $opts
else
  modprobe "$mod"
fi
echo "loaded srcversion $(cat /sys/module/$mod/srcversion)"
for _ in $(seq 1 30); do
  # No device yet: grep fails, which set -e/pipefail must not turn into an exit.
  n=$( (grep -l ACTIVE /sys/class/infiniband/usb4_rdma*/ports/1/state 2>/dev/null || true) | wc -l)
  [ "$n" -gt 0 ] && break
  sleep 1
done
if [ "${n:-0}" -eq 0 ]; then
  echo "no ACTIVE usb4_rdma device after 30 s (run gufo-usb4-reset on the peer too)" >&2
  exit 3
fi
for i in /sys/class/infiniband/usb4_rdma*; do
  echo "$(basename "$i") $(cat "$i/node_desc") $(cat "$i/ports/1/state")"
done
