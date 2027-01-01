# Troubleshooting

Start with `gufo diagnose`, then read the server log. This page explains both,
the common failures, and what to include in a bug report.

## Check the setup

```sh
gufo diagnose
gufo diagnose --section gpu        # platform, gpu, npu, rdma, inventory or extensions
gufo diagnose --json               # for scripts and bug reports
```

`diagnose` checks the driver, device permissions, memory and the extensions
compiled in, without loading a model. It also lists your
[running servers](several-servers.md#what-gufo-diagnose-shows) and their memory.
Whether one of them answers requests, `/health` and `/ready` tell you.

## The GPU isn't found

- With a second AMD GPU in the machine — an eGPU dock or a discrete card — HIP
  numbers its devices in ROCr topology order, so the RDNA 3.5 APU is not
  necessarily device 0, and inference opens device 0. `gufo diagnose` prints
  `hipDeviceIndex` and warns when it is not 0; run with
  `ROCR_VISIBLE_DEVICES=<index>`.
- Your user must be in the `video` and `render` groups; log out and back in
  after adding them. Check with `id` and `ls -l /dev/kfd /dev/dri/renderD*`.
- In rootless Podman, `--group-add keep-groups` needs the `crun` runtime.
  Groups named `video` or `render` inside the container are not your host
  groups.
- "The system refuses to map `/dev/kfd`", in `gufo diagnose` or in the log
  before ROCm stops with "Memory critical", means a security policy keeps the
  container from using the GPU. On Fedora and other SELinux hosts, look for
  denials on the **host**:

  ```sh
  sudo ausearch -m avc -ts recent | grep -E '/dev/kfd|hsa_device_t'
  ```

  Podman's documented fix, `sudo setsebool -P container_use_devices true`,
  lets every container on the host use the devices passed to it; review that
  scope before enabling it.

## The NPU isn't found

- Check that the kernel's `amdxdna` driver created the node:
  `ls -l /dev/accel/accel0`. Your user needs access to it, usually through
  the `render` group.
- In a container, pass `--device /dev/accel/accel0`.
- On Windows, install AMD's NPU driver; it supplies XRT
  (`xrt_coreutil.dll` in System32). Remove any `xrt_coreutil.dll` beside
  `gufo.exe` and unset `XILINX_XRT`: either makes XRT look for the driver's
  device plugin in the wrong folder.

## The server stops with `device_lost`

A GPU reset leaves the process unable to use the GPU again. Gufo returns 503
`device_lost`, logs `event=device_lost remedy=restart`, and exits with status
75. Run it under a supervisor that restarts it; see
[health and restarts](server/operations.md#gpu-failures). If generation hangs
instead of failing, `--stall-timeout-ms 120000` turns the hang into the same
exit.

On Windows, if this happens while a model loads or on its first request, set
[Variable Graphics Memory](install/windows.md#memory-settings) to its largest
value.

## Loading fails with error 719 on Windows

`hipErrorLaunchFailure` (719, "unspecified launch failure") while a model
loads, with plenty of RAM free, means the GPU's **dedicated video memory** is
full: the part of RAM the firmware reserves for the integrated GPU. Page
tables for the model, the desktop and every open browser share it.

- Gufo starts the HIP runtime with `GPU_MAX_SUBALLOC_SIZE=0`, so its small
  buffers no longer need 64 MiB blocks there. If you set the variable
  yourself, unset it or set it to `0`.
- Close programs that draw with the GPU, or raise
  [the dedicated graphics memory](install/windows.md#memory-settings).

## Requests fail with `out of memory`

Check `/proc/meminfo`. A `CmaFree` above `CmaTotal` means the kernel keeps a
**KHO scratch area** (Ubuntu 26.04 reserves about 8.7 GiB on a 128 GiB Strix
Halo). The GPU can't use those pages, even when they hold page cache, and Gufo
only learns their size once it sees them free. Unless the host uses kexec
handover, boot with `kho=off` to give that memory back.

## Requests are slow

- **Every turn processes the whole conversation:** check `timings.cache_n` in
  the responses. If it's near zero, something early in the prompt changes
  between turns; see [what breaks reuse](cache.md#what-breaks-reuse).
- **Requests wait:** each `--sessions` slot runs one request; others queue.
  `/slots` shows what each session is doing. When sessions share memory (more
  than fit at full context), a request also waits until its tokens fit; the
  log shows `event=state_wait` and `event=state_wait_end`, and `/metrics`
  `gufo_shared_state_*`. A request stopped with `memory_pressure` (503) can be
  retried; `insufficient_memory_permanent` (507) means the prompt never fits.
- **Requests fail with `insufficient_memory` (503) while another program
  runs:** the host has less than about 2 GiB of available memory. Gufo
  finishes running requests, then gives back memory of idle sessions and the
  RAM cache (the log shows `event=host_pressure_release`); retry, or close the
  other program.
- **The log says `cannot pin host memory`:** the kernel may move buffers the
  GPU uses and pause GPU work meanwhile. Raise the locked-memory limit
  (`LimitMEMLOCK=infinity` for a systemd service, `memlock unlimited` in
  `/etc/security/limits.d/` for your user, then log in again, or
  `--ulimit memlock=-1` for a container); see
  [memory settings](install/host.md#memory-settings). When the line says the
  system refuses it, see [container](install/container.md).
- **The model file is on a hard disk:** models with an n-gram table, such as
  Qwen4-35B-A3B, read table rows from the model file for every token. When
  the file sits on a spinning disk, or on storage whose random reads take
  2 ms or more (ZFS pools, network shares), Gufo copies the table into RAM at
  load if it fits beside every session: 11 GiB for Qwen4-35B-A3B Q4, which
  takes about 75 s from a disk. The log line `event=ngram_table` shows the
  choice; `reason=no_room` means it did not fit. Moving the model to an SSD
  avoids both the copy and the slow reads.
- **The log says `event=engram_reads_slow`:** DeepSeek V4.1 waits for rows of
  its [Engram table](models/deepseek-v4.1-flash.md#files), and fewer than 5,000
  a second arrive from `file`. Meanwhile the GPU is idle; on a pair, `rank`
  names the machine, and the other one waits for it. A slow, hot or busy drive
  can cause this, and so can too little free memory. Check what else uses the
  drive and how much memory is available, and for an NVMe drive its temperature
  (`sudo nvme smart-log /dev/nvme0`, with your drive's name). If the drive is
  the limit, move the file to a faster one. A wait gets one line while it runs
  (`state=waiting`) and one when it ends (`state=done`). For a minute after the
  first line, other slow waits are only counted, in the next line's
  `unlogged_waits`. `layer=none` means rows that are no longer needed. Without
  such a line the drive can still be slow: waits under 5 seconds and rates above
  5,000 aren't logged, and a good SSD reads well over 10,000.
- **Prefill seems stuck:** start the server with `--log-progress` to log each
  prefill chunk and every 50 decoded tokens, with speeds.

## Client notes

- **Codex with Qwen models** sends developer messages in the middle of a
  conversation. Qwen's template allows one system message at the start, so
  Gufo moves them there; the request that adds one processes the conversation
  again, and later requests reuse it.
- **Claude Code with Qwen models** isn't supported: it adds a new system
  message on every turn, so every request processes the whole history again.

## Logs

The server logs to stderr. Each request gets an `X-Request-ID` response header
that matches its `request=rN` log lines. The completion line reports the
finish reason, queue and first-token time, speeds, reused tokens and, on a
cache miss, `cache_miss_reason`.

`--log-level` sets the detail:

| Level | Adds |
| --- | --- |
| `error` | Server errors only. |
| `warn` | Refused requests (4xx), cache and capacity warnings. |
| `info` (default) | Startup, loading, and when each request arrives and completes. |
| `debug` (`-v`) | Resolved options, queue decisions and more cache events. |

At `warn` and `error` the startup line is hidden too, so check `/ready` to
confirm the server started. No level logs prompts or replies, but `debug` logs
client IP addresses, including those a local proxy forwards.

## Content trace

When the problem is in the text itself, such as tool-call markup leaking into
the answer, start the server with `--trace trace.jsonl`. Every text request
that generates writes three JSON lines: the request as received, the prompt as the model saw
it with the raw output, and the response as sent. To read one request:

```sh
jq 'select(.request == "r12")' trace.jsonl
```

> **Warning:** The trace holds whole conversations, tool results included.
> Treat it like the conversations themselves and delete it when you're done;
> Gufo never rotates or truncates it.

## Reporting a bug

Open an issue at [gufo-org/gufo](https://github.com/gufo-org/gufo/issues)
with:

- `gufo --version` and `gufo diagnose --json`;
- the full command line, and the model files with their revisions;
- the server log around the failure, at `--log-level debug` if you can
  reproduce it;
- for wrong output, the trace records of the request, after removing anything
  private.
