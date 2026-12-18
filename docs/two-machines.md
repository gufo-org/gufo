# Two machines

Two Strix Halo machines joined by USB4 cables can serve one model together.
Each holds half of it, so a model too big for one machine runs from memory
instead of streaming from disk.

## What you get

A **pair** splits every large weight in half. Each machine computes its half of
each result, and the two combine them over the USB4 link. With DeepSeek V4.1
Flash the machines swap whole rows, so they use one machine's arithmetic and
replies are identical to one machine's. With Qwen3.8-Flash-Next they add their
partial sums, so a reply can differ slightly from one machine's.

As of December 17, 2026, with DeepSeek V4.1 Flash `UD-Q2_K_XL` (186 GiB),
greedy, one user, both machines at the same power limits:

| Workload | One machine | Pair |
| --- | ---: | ---: |
| Decode, AR | 11.4 tokens/s | 27.0 tokens/s |
| Decode, DSpark | 12.5 tokens/s | 44.4 tokens/s |
| Prefill, 2,820 tokens | 206 tokens/s | 1,745 tokens/s |
| Prefill, 28,501 tokens | 566 tokens/s | 2,130 tokens/s |

One machine streams most of this model's experts from its SSD. The pair keeps
all of them in memory. Qwen3.8-Flash-Next fits one machine; on a pair, as of the same date, one user
decodes 36 tokens/s against 31 with AR and 61 against 45 with MTP, and prompts
prefill at 1,823 against 1,514 tokens/s after 32,768 tokens of context
([benchmarks](internal/models/qwen3.8-flash-next/BENCHMARKS.md#two-hosts-over-rdma)).
The [full benchmarks](internal/models/deepseek-v4.1-flash/BENCHMARKS.md#tp2-pair)
list the settings and raw results.

## Supported models

- [DeepSeek V4.1 Flash](models/deepseek-v4.1-flash.md), AR and DSpark.
- [Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md), AR and MTP; a DFlash2 drafter is refused.

Other models refuse `--tp-world-size 2` when they load.

## Hardware

- Two Strix Halo machines with 128 GiB each.
- Two USB4 cables directly between them. Two cables give more bandwidth than
  one, and the link uses both through a single RDMA device.
- A kernel driver that exposes the USB4 link as an RDMA (RoCE v2) device, and
  its `libibverbs` provider: use [gufo-org/donnerkeule](https://github.com/gufo-org/donnerkeule),
  the fork of the `thunderbolt-ibverbs` driver that pairs are tested with. It
  keeps the link up when a machine's memory is nearly full. Gufo loads
  `libibverbs` at run time.
- An ordinary network between the machines for pairing and control messages.

The slower machine sets the pace. Machines of different makes can ship
different sustained power limits: one measured pair's firmware held one
machine near 86 W against 109 W for the other, and the pair prefilled up to 9%
slower than with both at the higher limits.

Leave the USB4 RDMA driver's tuning parameters (`dmabuf_poll_us`,
`dmabuf_status_retry_us`, `dmabuf_busy_retry_us`) at their defaults, 0, 100
and 1000: as of December 17, 2026, other values gave the pair the same decode
speed within 1%. Each rank keeps its own threads off the CPUs that take the
link's interrupts, so don't pin a rank to those CPUs.

Check each machine with:

```sh
gufo diagnose --section rdma
```

The `rdma` check must pass and list the link's device as `active` with RoCE v2
GIDs. Note the device name and the GID index of the link's address; the pair
needs both.

## Set up the link on NixOS

Gufo's flake has a NixOS module for the USB4 link. It builds the driver for
your kernel, creates the dummy network device whose address fills the RoCE
GIDs, and installs three tools. On other systems, follow the
[manual setup](internal/server.md#link).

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

`h2h.enable = true` applies AMD's **USB4 H2H Enhancement** at each boot, which
lifts a cap of about 10 Gb/s per USB4 DMA path; the pair results above were
measured with it. It runs only on the board and BIOS versions listed in
`h2h.verifiedBoards` (by default a Framework Desktop and a GMKtec EVO-X2, each
at one BIOS version) and skips H2H elsewhere.

> **Warning:** H2H writes to the SMU through the BIOS mailbox, and a wrong
> message can hang the machine until its watchdog resets it. The next boot
> then skips H2H. To retry, delete the file at `h2h.markerPath` and reboot. If
> a boot still hangs, add `systemd.mask=gufo-usb4-h2h.service` to the kernel
> command line.

The [server reference](internal/server.md#nixos-module) describes each part
of the module.

## Start a pair

Create a shared secret once, and copy it to both machines, readable by the
serving user only:

```sh
(umask 077; head -c 32 /dev/urandom > tp.token)
```

**Rank 0** serves HTTP, schedules requests and keeps the prompt cache.
**Rank 1** serves nothing; it runs every model call rank 0 makes on its own
half. Start rank 0, then rank 1, with the same model, options and files. Here
rank 0's address is `192.0.2.1` and the link is device `rdma0`, GID index 1:

```sh
DIR=~/.local/share/gufo/models/deepseek41-q2
DRAFT="$DIR/DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf"

# Rank 0
gufo serve --port 8080 llm --model deepseek41-q2 --context 32768 --sessions 1 \
  --speculative dspark --dspark-model "$DRAFT" --cache-ram-bytes 4294967296 \
  --tp-world-size 2 --tp-rank 0 --tp-bind 192.0.2.1:29600 \
  --tp-token-file tp.token --tp-rdma-device rdma0 --tp-gid-index 1

# Rank 1
gufo serve llm --model deepseek41-q2 --context 32768 --sessions 1 \
  --speculative dspark --dspark-model "$DRAFT" --cache-ram-bytes 4294967296 \
  --tp-world-size 2 --tp-rank 1 --tp-peer 192.0.2.1:29600 \
  --tp-token-file tp.token --tp-rdma-device rdma0 --tp-gid-index 1
```

Clients talk to rank 0 only. Rank 0 also listens on ports 29600 to 29602 for
rank 1. The ranks pair, load, compare their options and model files, and
refuse to start when they differ. `gufo serve llm --help` lists every `--tp-`
option.

> **Warning:** the token authenticates the pair, but model inputs cross the
> pairing address in the clear. Bind it to a network the two machines own.

## Memory

With DeepSeek V4.1 Flash, each machine loads about 93 GiB of weights, about 43 s
from a warm page cache. About 106-108 GiB of device memory is in use after
loading. The Engram table stays on disk on both. Qwen3.8-Flash-Next uses about
49 GiB of device memory per machine.

**Drafter.** With `--speculative dspark`, the ranks compare their free memory
when they load, and the drafter (about 5.4 GiB) loads on the machine with
more. The log names the choice (`tp_drafter_placement`). That machine drafts
and verifies sampled drafts, and the other one receives the drafts and the
verified tokens over the link, so a seeded request gives the same tokens as on
one machine. The pair fails to start when the drafter fits neither.

**Prompt cache.** Rank 1 keeps its half of every checkpoint rank 0 caches, so
rank 1 must fit rank 0's cache size. Rank 0 sizes its cache from its own free
memory, which can be more than rank 1 has left: set `--cache-ram-bytes` on
both (4 GiB fits DeepSeek V4.1 Flash, 2 GiB when rank 1 holds the drafter). A
disk tier needs `--cache-disk` with the same `--cache-disk-bytes` on both, or
on neither.

## Limits

- Image input is refused: don't pass `--mmproj` to a pair.
- LoRA adapters are refused.
- If either machine exits or loses the link, rank 0 fails its open requests
  and exits. Run both under a supervisor that restarts them together; a
  restarted rank pairs again.

The [server reference](internal/server.md#tp2-across-two-hosts) covers
pairing timeouts, shutdown and the disk tier in detail.

## Troubleshooting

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
- **Rank 1 refuses the prompt cache size.** Set the same, smaller
  `--cache-ram-bytes` on both (see [Memory](#memory)).
