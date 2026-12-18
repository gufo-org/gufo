# Writes the USB4 link and RDMA rail state for node_exporter's textfile collector.
# Prepended by Nix: metrics_dir. writeShellApplication runs this with `set -euo pipefail`.

f="$metrics_dir/usb4_links.prom"
mkdir -p "$metrics_dir"
# Only sysfs attributes of the thunderbolt core and directory listings: never ask
# thunderbolt_ibverbs itself (debugfs peers, ib port state), whose readers hang in the
# kernel when the driver is wedged, and then block shutdown.

{
  echo "# HELP usb4_link_up 1 per USB4 port with a host-to-host partner."
  echo "# TYPE usb4_link_up gauge"
  echo "# HELP usb4_link_speed_gbps Per-lane speed of a USB4 link (20 at full speed)."
  echo "# TYPE usb4_link_speed_gbps gauge"
  echo "# HELP usb4_link_lanes Lane count of a USB4 link (2 at full speed)."
  echo "# TYPE usb4_link_lanes gauge"
  for p in /sys/bus/thunderbolt/devices/[0-9]-[1-9]; do
    [ -e "$p/rx_speed" ] || continue
    port=$(basename "$p")
    partner=$(cat "$p/device_name" 2>/dev/null || echo unknown)
    # The peer names itself: escape it, or one quote breaks the whole file.
    partner=${partner//\\/\\\\}
    partner=${partner//\"/\\\"}
    # The XDomain can go away between the reads (peer unplugging): skip it then.
    echo "usb4_link_up{port=\"$port\",partner=\"$partner\"} 1"
    for dir in rx tx; do
      speed=$(cat "$p/${dir}_speed" 2>/dev/null) || continue
      lanes=$(cat "$p/${dir}_lanes" 2>/dev/null) || continue
      echo "usb4_link_speed_gbps{port=\"$port\",partner=\"$partner\",direction=\"$dir\"} ${speed%% *}"
      echo "usb4_link_lanes{port=\"$port\",partner=\"$partner\",direction=\"$dir\"} $lanes"
    done
  done

  # A bus entry whose device is gone: an XDomain left behind by unbinding an NHI while
  # its peer was connected. That cable cannot come back until this host reboots.
  echo "# HELP usb4_xdomain_stale Dangling XDomain entries on the thunderbolt bus (0 when healthy; a reboot clears them)."
  echo "# TYPE usb4_xdomain_stale gauge"
  stale=0
  for p in /sys/bus/thunderbolt/devices/[0-9]-[1-9]; do
    if [ -L "$p" ] && [ ! -e "$p" ]; then stale=$((stale + 1)); fi
  done
  echo "usb4_xdomain_stale $stale"

  echo "# HELP usb4_rdma_driver_loaded 1 if thunderbolt_ibverbs is loaded."
  echo "# TYPE usb4_rdma_driver_loaded gauge"
  if grep -q '^thunderbolt_ibverbs ' /proc/modules; then loaded=1; else loaded=0; fi
  echo "usb4_rdma_driver_loaded $loaded"
  echo "# HELP usb4_rdma_devices Registered usb4_rdma ibverbs devices, one per rail (4 with both cables up)."
  echo "# TYPE usb4_rdma_devices gauge"
  devs=0
  for d in /sys/class/infiniband/usb4_rdma*; do [ -e "$d" ] && devs=$((devs + 1)); done
  echo "usb4_rdma_devices $devs"
} >"$f.tmp"
mv "$f.tmp" "$f"
