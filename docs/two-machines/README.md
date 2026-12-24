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

![Rank 0 serves HTTP and holds half of each weight; rank 1 holds the other half; they combine results over two USB4 cables and pair over the ordinary network.](../figures/two-machines-pair.svg)

*Figure 1. Clients reach rank 0 only; the halves and the control messages meet over USB4, and the ranks pair over the network.*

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
prefill at 1,823 against 1,514 tokens/s after 32,768 tokens of context.
The benchmarks of [DeepSeek V4.1 Flash](https://gufo.blog/benchmarks/deepseek-v4-1-flash)
and [Flash-Next](https://gufo.blog/benchmarks/qwen3-8-flash-next) list the
settings and every pair result.

## Supported models

- [DeepSeek V4.1 Flash](../models/deepseek-v4.1-flash.md), AR and DSpark.
- [Qwen3.8-Flash-Next](../models/qwen3.8-flash-next.md), AR and MTP; a DFlash2 drafter is refused.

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
- An ordinary network between the machines for pairing.

The slower machine sets the pace. Machines of different makes can ship
different sustained power limits: one measured pair's firmware held one
machine near 86 W against 109 W for the other, and the pair prefilled up to 9%
slower than with both at the higher limits.

Leave the USB4 RDMA driver's tuning parameters (`dmabuf_poll_us`,
`dmabuf_status_retry_us`, `dmabuf_busy_retry_us`) at their defaults, 0, 100
and 1000: as of December 17, 2026, other values gave the pair the same decode
speed within 1%. Each rank keeps its own threads off the CPUs that take the
link's interrupts, so don't pin a rank to those CPUs.

Set the machines up in this order:

1. [Set up the USB4 link](link.md): the RDMA driver on NixOS or by hand, and
   the check that both machines see the link.
2. [USB4 H2H Enhancement](h2h.md): the firmware setting that doubles the
   link's speed, on NixOS or by hand. Optional, and the pair results above
   were measured with it.
3. [Start a pair](#start-a-pair), below.

When something goes wrong:

- [Troubleshooting](troubleshooting.md): a link that stops, slows down or
  fails to pair.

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
  --speculative dspark --dspark-model "$DRAFT" \
  --tp-world-size 2 --tp-rank 0 --tp-bind 192.0.2.1:29600 \
  --tp-token-file tp.token --tp-rdma-device rdma0 --tp-gid-index 1

# Rank 1
gufo serve llm --model deepseek41-q2 --context 32768 --sessions 1 \
  --speculative dspark --dspark-model "$DRAFT" \
  --tp-world-size 2 --tp-rank 1 --tp-peer 192.0.2.1:29600 \
  --tp-token-file tp.token --tp-rdma-device rdma0 --tp-gid-index 1
```

Clients talk to rank 0 only. Rank 0 also listens on ports 29600 to 29602 for
rank 1. The ranks pair, load, compare their options and model files, and
refuse to start when they differ. While they pair, rank 0 picks the RDMA
devices and tells rank 1, and the ranks send their control messages over that
RDMA link too. `--tp-transport tcp` on either rank keeps them on the pairing
connections; the log line `event=tp_paired` names the transport. `gufo serve
llm --help` lists every `--tp-` option.

With USB4 cables, `--tp-rdma-device` may differ between the machines or be
left out: the ranks compare each device's cable (its `node_desc`) and pick two
devices on the same cable. The `tp_communicator` log line names both
(`rdma_device`, `peer_rdma_device`, `rdma_pairing=cable`). When no two devices
share a cable, control messages stay on TCP and the pair fails at load, when
the tensor exchanges need the link.

> **Warning:** the token authenticates the pair, but frames are not encrypted:
> with `--tp-transport tcp`, model inputs cross the pairing address in the
> clear. Bind it to a network the two machines own.

## Memory

With DeepSeek V4.1 Flash, each machine loads about 93 GiB of weights, about 43 s
from a warm page cache. About 106-108 GiB of device memory is in use after
loading. The Engram table stays on disk on both. Qwen3.8-Flash-Next uses about
49 GiB of device memory per machine.

**Drafter.** With `--speculative dspark`, the ranks compare their free memory
when they load, and the drafter (about 5.4 GiB) loads on the machine with
more. The log names the choice (`tp_drafter_placement`). That machine drafts
and verifies sampled drafts, and the other one receives the drafts and the
verified tokens over the link. A seeded request that samples by temperature
alone, without settings such as top-p or top-k, gives different tokens than on
one machine, drawn from the same distribution. The pair fails to start when the
drafter fits neither.

**Prompt cache.** Rank 1 keeps its half of every checkpoint rank 0 caches, so
rank 1 must fit rank 0's cache size. When they load, rank 1 tells rank 0 how
much it can hold, and rank 0 sizes its cache from the smaller of that and its
own free memory: leave `--cache-ram-bytes` unset. If you set it, rank 1
refuses a size it can't hold. A disk tier needs `--cache-disk` with the same
`--cache-disk-bytes` on both, or on neither.

## Limits

- For image input, pass the same `--mmproj` to both machines. Each one
  encodes a request's images itself, which takes about 1 GiB more memory on
  each and leaves rank 1 less room for its half of the prompt cache.
- LoRA adapters are refused.
- If either machine exits or loses the link, rank 0 fails its open requests
  and exits. Run both under a supervisor that restarts them together; a
  restarted rank pairs again.

- Rank 0 waits up to 12 minutes for rank 1 to pair, then each waits up to
  60 minutes for the other to load. The first start hashes the model files;
  later starts reuse the digest.
- A graceful stop can take up to 10 minutes on each rank while the cache
  finishes its disk writes. Give both supervisors stop timeouts that long
  (`TimeoutStopSec`, `docker stop -t`), and restart rank 1 whenever rank 0
  restarts, because rank 1 exits with status 0 after a graceful stop.

