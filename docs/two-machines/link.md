# Set up the USB4 link

Give each machine of a [pair](README.md) an RDMA device on the USB4 cables:
with Gufo's NixOS module, or by hand on other distributions.

## On NixOS

Gufo's flake has a NixOS module for the USB4 link. It builds the driver for
your kernel, creates the dummy network device whose address fills the RoCE
GIDs, and installs three tools. On other systems, [set it up by
hand](#by-hand).

```nix
{
  imports = [ gufo.nixosModules.usb4-rdma ];
  hardware.gufo-usb4-rdma = {
    enable = true;
    address = "192.168.240.1/24"; # 192.168.240.2/24 on the other machine
    tools.groups = [ "wheel" ]; # may run gufo-usb4-tune and gufo-usb4-reset
    firewall.interfaces = [ "eth0" ];
    firewall.ports = [ 29600 29601 29602 ]; # rank 0's --tp-bind port and the next two
  };
}
```

By default (`ringfix.enable = true`) the module applies fixes for the kernel's
thunderbolt driver as kernel patches. Your kernel then differs from the one in
the NixOS binary cache, so the first switch builds it locally; reboot after
it. `ringfix.enable = false` keeps the cached kernel, without the fixes for
ring stalls of about 75 ms, an XDomain use-after-free and stale XDomains after
the thunderbolt driver unloads with a peer connected. Driver parameters set in the module also apply at the next
boot. The driver comes from Gufo's `donnerkeule` flake input.

- `gufo-usb4-status` shows each cable's partner, speed and lanes, without
  touching the link.
- `gufo-usb4-reset` reloads the RDMA driver on this machine.
- `gufo-usb4-tune show` lists the driver's run-time parameters;
  `gufo-usb4-tune` sets them.

Set `linkKick = true` on one machine, not both: it resets that machine's USB4
router when a cable stays down for minutes after both rebooted together.

To speed the link up, add [H2H](h2h.md#on-nixos) to the same module.

## By hand

The driver is [gufo-org/donnerkeule](https://github.com/gufo-org/donnerkeule),
built for your kernel. It needs an IPv4 address on a network device (a dummy
one will do) and `thunderbolt_net` unloaded, because that driver takes the
same rings:

```sh
sudo modprobe -r thunderbolt_net
sudo ip link add tbv0 type dummy
sudo ip addr add 10.77.0.1/24 dev tbv0 && sudo ip link set tbv0 up  # .2 on rank 1
sudo modprobe thunderbolt_ibverbs roce_netdev=tbv0
gufo diagnose --section rdma   # usb4_rdma0, ...; GID 1 is the IPv4-mapped one
```

Then pass `--tp-gid-index 1`; the ranks pick their devices by cable, so
`--tp-rdma-device` is optional. To keep the setup
across reboots, put `blacklist thunderbolt_net` and the driver's options in
`/etc/modprobe.d/`. Exclude `usb4_rdma*` from any `rdma-persistent-naming`
udev rule: renaming the devices breaks them. Run each rank with unlimited locked memory:
`--ulimit memlock=-1` in a container, `LimitMEMLOCK=infinity` in a systemd
unit.

## Check the link

Check each machine with:

```sh
gufo diagnose --section rdma
```

The `rdma` check must pass and list the link's device as `active` with RoCE v2
GIDs. Note the device name and the GID index of the link's address; the pair
needs both.

