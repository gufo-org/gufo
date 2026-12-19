# Troubleshooting a pair

Fix a USB4 link that stops, slows down or fails to pair.

- **The pair stops with `Work Request Flushed Error`, and new pairs fail
  with `Transport endpoint is not connected` while the ports still show
  `active`.** The driver stopped the link after a failed transfer. Stop
  both ranks, then run `gufo-usb4-reset` on both machines. Without the NixOS
  module, reload the driver by hand:
  `sudo rmmod thunderbolt_ibverbs && sudo modprobe thunderbolt_ibverbs roce_netdev=tbv0`.
  If `gufo diagnose --section rdma` doesn't list the devices as `active`
  again, reboot both machines.
- **A cable is missing or slow in `gufo-usb4-status`.** `STALE XDomain`
  needs a reboot of that machine. `10.0 Gb/s x2` instead of `20.0 Gb/s x2`
  needs that cable unplugged and plugged back in. A cable with no entry comes
  back through `linkKick`; otherwise reboot either machine or replug it. Don't
  unload or unbind the thunderbolt driver by hand: on Linux 7.3 that leaves
  the cable down until a reboot.
- **The pair fails to connect after a driver reload.** The same cable can
  get a different device name on each machine. Match the devices by their
  node GUID (`/sys/class/infiniband/<device>/node_guid`) and pass each
  machine its own name in `--tp-rdma-device`.
- **Rank 1 refuses the prompt cache size.** Rank 0 has a `--cache-ram-bytes`
  larger than rank 1 can hold: lower it, or remove it from both (see
  [Memory](README.md#memory)).
