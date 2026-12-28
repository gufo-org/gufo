# Several servers

Run more than one `gufo serve` on a machine, for example a text model beside a
reranker. The servers find each other, so you can see what each one holds, and
a server can warn you when its model doesn't fit beside the others.

This works on Linux, between the servers of one user, with nothing to
configure. Give each server its own `--port`:

```sh
gufo serve --port 8080 llm --model qwen4-35b-a3b-q4 --served-model-name qwen
gufo serve --port 8081 rerank --model qwen3-reranker-0.6b --served-model-name rerank
```

To start and stop models on demand behind one URL instead, use
[llama-swap](server/README.md#llama-swap).

## What servers tell each other

Each server tells the others:

- its kind, served model name, process ID and Gufo version;
- whether it is loading, ready or stopping;
- the GPU memory it holds, and how much more it expects to take;
- how much its caches can give back when the machine runs short of memory.

Nothing about requests is shared: no prompts, file paths, keys or addresses.
The log of each server says when another one joins (`event=peer_joined`),
changes (`event=peer_changed`) or leaves (`event=peer_left`).

While it loads, a server expects to take what its model needs. Qwen4 35B-A3B
and Qwen3.8 Flash-Next compute that need from their files and your options; for
every other model it is the size of the weight files.

## What `gufo diagnose` shows

`gufo diagnose` lists the running servers beside the memory that is available:

```text
[PASS] servers: 2 gufo server(s) running, which report 39.4 GiB of GPU and NPU memory held and 40.2 GiB more expected; 68.1 of 125.1 GiB RAM are available
    - expectedBytes: 43125043200
    - heldBytes: 42331103232
    - llm qwen (1136614): ready, 37.9 GiB held, 40.2 GiB expected
    - rerank rerank (1): ready, 1.6 GiB held, 0.0 GiB expected
```

The number after each name is the process ID; the reranker here runs in a
[container](#services-and-containers). `expected` is what a server may still take: the rest of its model while it loads,
then the memory promised to conversations and the prompt cache.
`not responding` marks a server that has been silent for 15 seconds.

## The warning before a model that doesn't fit

Before a server loads its model, it compares the need with the memory that is
available, what the other servers still load and what their caches can give
back. When at least 1 GiB is missing, it logs a warning that starts with
`Not enough memory for this model`. The warning says how much is missing, who
uses the memory and what would make enough room, such as stopping a server.

In a container or service with a memory limit and no swap, a server also warns
when the part of the model outside GPU memory doesn't fit below that limit. That
line starts with `Not enough memory for this model below the memory limit` and
says how far to raise it.

It is only a warning: the load goes on, and may fail or leave the machine short
of memory. Conversations take more memory after the load, so two models that
fit without a warning can still run short later.

A server warns only for setups whose need has been measured: Qwen4 35B-A3B
`UD-Q4_K_XL` and `UD-Q8_K_XL`, and Qwen3.8 Flash-Next `UD-Q4_K_XL`, each with its
image projector, a `--context` from 8,192 to 131,072 and one or two sessions,
without a DFlash2 drafter or adapters. For other models, check
[the memory they need](models/README.md#memory) yourself.

## What it doesn't do

- It doesn't share or limit memory. A server's [cache](cache.md#ram) budget and
  the requests it accepts don't depend on what the others tell; lower
  `--cache-ram-bytes` and `--context` to leave room for them.
- It doesn't show servers of other users, or on other machines.
- It doesn't work on Windows.

## Services and containers

The servers meet in `~/.local/share/gufo/peers`, beside your models and
extensions (`$XDG_DATA_HOME/gufo/peers` when that variable is set). Every
server that uses the same data folder takes part:

- A [system unit](service.md#installed-binary) does when `User=` is your user.
- A container does when it mounts the folder, as the
  [`podman run` command](install/container.md) and the
  [Quadlet unit](service.md#container-with-quadlet) do. `gufo diagnose` then lists
  the same servers in the container and on the host, unless a security policy
  such as SELinux keeps the container from connecting to the host's servers. The
  process ID of a server in a container is the one inside it, often 1.

A server that can't take part runs as usual and logs
`event=peers_unavailable` once with the reason. If it can't write to the folder,
it still joins a server that is already there.

The [server reference](internal/server.md#troubleshooting-logs) describes the
log lines and the rule behind the warning.
