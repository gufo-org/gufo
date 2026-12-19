# USB4 H2H Enhancement

Turn on AMD's **USB4 H2H Enhancement**, a firmware setting that roughly
doubles a pair's USB4 link speed. Most BIOSes leave it off and don't show it.

## What it does

Each USB4 DMA path is capped at about 10 Gb/s unless H2H is on. The setting
is a message to the processor's system management unit (SMU), followed by a
reset of both USB4 routers, which read it only while they start. A reboot
clears it; nothing is written to flash, so it's applied again at every boot.

As of November 2026, with two USB4 cables at Gen 3 (`20.0 Gb/s x2`), H2H
raised one direction of the link from about 39 to 61-66 Gb/s, and both
directions together from 85 to 120-130 Gb/s. The [pair results](README.md#what-you-get)
were measured with it; pairs weren't measured without it. H2H doesn't help a
link that trained at Gen 2 (`10.0 Gb/s x2`): replug that cable first.

> **Warning:** the message goes to the SMU through the mailbox the BIOS uses.
> A wrong message can hang the machine until a watchdog or a power cycle
> resets it. Apply H2H only on a board and BIOS version it was verified on.

| Machine | Board name | BIOS version |
| --- | --- | --- |
| Framework Desktop | `FRANMFCP06` | `03.05` |
| GMKtec EVO-X2 (Sixunited AXB35-02 board) | `GMKtec` | `EVO-X2 1.12` |

Read yours from `/sys/class/dmi/id/board_name` and
`/sys/class/dmi/id/bios_version`. The Bosgame M5 shares the EVO-X2's board,
and its BIOS 1.10 turns H2H on by itself. Apply H2H on both machines of the
pair.

## On NixOS

Turn it on in the [USB4 link module](link.md#on-nixos):

```nix
hardware.gufo-usb4-rdma.h2h.enable = true;
```

The `gufo-usb4-h2h` service then applies H2H early in every boot, before the
thunderbolt driver takes the routers, so no link is open while they reset.
The module also turns on the hardware watchdog for that step.

- It runs only on the boards and BIOS versions in `h2h.verifiedBoards` (the
  Framework Desktop and GMKtec EVO-X2 above) and logs "not verified"
  elsewhere. After a BIOS update it skips H2H until you add the new version
  as `"board_name|bios_version"`.
- Before the message it writes a marker file at `h2h.markerPath`, and
  removes it once the attempt finishes. A boot that finds the marker, left by
  a hang, skips H2H, so one power cycle gives a clean boot. Delete the file
  and reboot to try again. On an ephemeral root, put the marker on storage
  that survives a reboot and is mounted in the initrd.
- If a boot still hangs, add `systemd.mask=gufo-usb4-h2h.service` to the
  kernel command line.
- To apply H2H again, reboot: the service runs once per boot and never resets
  a router the driver already owns.

## By hand

The driver repository's [`tools/usb4-h2h`](https://github.com/gufo-org/donnerkeule/tree/main/tools/usb4-h2h)
holds the kernel module that sends the message and a script that applies it.
On both machines, from the repository's root, install them with DKMS (with
Secure Boot, the module is signed with the DKMS key):

```sh
sudo cp -r tools/usb4-h2h /usr/src/usb4-h2h-1.0
sudo dkms install usb4-h2h/1.0
sudo install -m 755 tools/usb4-h2h/usb4-h2h.sh /usr/local/sbin/usb4-h2h
sudo install -m 644 tools/usb4-h2h/usb4-h2h.service /etc/systemd/system/
sudo systemctl daemon-reload
```

Send the SMU's harmless echo message first:

```sh
sudo modprobe bos_usb4h2h test_only=1 && sudo dmesg | grep bos_usb4h2h | tail -1 && sudo rmmod bos_usb4h2h
# bos_usb4h2h: SMU test message: response 0x1, arg0 0x1234 -> 0x1235 (expect 0x1235)
```

With any other answer, stop. Otherwise stop the pair, apply H2H once, and
turn the service on for every boot:

```sh
sudo usb4-h2h apply
sudo systemctl enable usb4-h2h.service
```

`apply` unloads the thunderbolt drivers, sends the message, resets both
routers and loads the drivers again; the cables drop for 10-20 s. Both routers
must answer `response 0x1`. The script accepts only the `AXB35-02` board by
default; on the Framework Desktop or the EVO-X2, set `USB4_H2H_ANY_BOARD=1`, and add
`Environment=USB4_H2H_ANY_BOARD=1` to the service with
`systemctl edit usb4-h2h.service`.

- `usb4-h2h status` shows each cable's partner, speed and lanes. Check that
  they're still at `20.0 Gb/s x2` after `apply`.
- The setting can't be read back: `journalctl -b -u usb4-h2h` is the record
  of whether this boot applied it.
- To undo it, `sudo systemctl disable usb4-h2h.service` and reboot;
  `sudo dkms remove usb4-h2h/1.0 --all` removes the module.
