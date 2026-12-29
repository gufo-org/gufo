# Troubleshooting a pair

Fix a USB4 link that stops, slows down or fails to pair.

- **The pair stops with `the RDMA link on <device> stopped`.** A transfer
  failed (`Work Request Flushed Error`, `retry counter exceeded` or
  `Transport endpoint is not connected`). `retry counter exceeded` also
  means the other machine stopped answering: if it crashed or lost power,
  restart it and pair again. Otherwise the driver stopped the link, and new
  pairs fail the same way while the ports still show `active`. Stop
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
- **The pair fails with `no RDMA device pair shares a cable`.** No device on
  one machine has a partner on the other whose port is active. The error
  lists both machines' devices; check the cables with `gufo-usb4-status`.
  Devices of other drivers have no cable in `node_desc`: name each machine's
  device with `--tp-rdma-device`.
- **The pair fails with `give both ranks the same one`.** The ranks were
  given different `--tp-transport` values. Give both the same one, or give it
  to one rank only.
- **A reply pauses and the log says `event=gpu_queue_restarted`.** The GPU's
  driver or firmware stopped a queue with work pending, and Gufo restarted it.
  That takes about 0.3 seconds while a reply is written and about 3 seconds
  while a prompt is read. The text is not affected. Please report how often the
  line appears. `event=gpu_queue_remapped` is the same restart when the log
  can't tell whether it was needed. After `event=gpu_queue_stopped` the restarts didn't help: if
  the reply doesn't go on within the 3-minute exchange limit, stop both ranks,
  also one that doesn't end by itself, and start them again.
- **Rank 1 refuses the prompt cache size.** Rank 0 has a `--cache-ram-bytes`
  larger than rank 1 can hold: lower it, or remove it from both (see
  [Memory](README.md#memory)).
