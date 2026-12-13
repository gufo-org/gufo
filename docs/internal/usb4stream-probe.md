# Measure a two-host USB4STREAM exchange

Use this Linux probe to check a single cable at the payload sizes of a two-rank
decode. It needs neither a model nor a GPU. It runs separately from Gufo and
does not select a transport for inference.

## Build and check locally

In the [development environment](development.md), run from the repository root.

```sh
cmake --preset cpu-test
cmake --build build/cpu-test --target qwen4exp_tp_usb4stream_probe
ctest --test-dir build/cpu-test -R '^qwen4exp\.tp_usb4stream_loopback$' --no-tests=error --output-on-failure
```

CTest uses a local socket pair with small send buffers. It checks both directions,
a stalled read, EOF after a partial message, a stale message of the right size
and a peer using the same rank. It never opens a hardware endpoint.

## Run on a cable

Use a dedicated pair of [Linux USB4STREAM endpoints][kernel] on trusted hosts.
Build the same revision on each. Identify the correct local device on each host.
The device numbers need not match. Launch the two commands within 30 seconds.

```sh
# First host
build/cpu-test/tests/families/qwen/qwen4exp/qwen4exp_tp_usb4stream_probe 0 /dev/tbstream0
```

```sh
# Second host
build/cpu-test/tests/families/qwen/qwen4exp/qwen4exp_tp_usb4stream_probe 1 /dev/tbstream0
```

The [probe](../../tests/families/qwen/qwen4exp/tp_usb4stream_probe.cpp) busy-polls
a nonblocking descriptor. It advances reads and writes together so neither host
has to finish writing a whole buffer first. The first exchange has a 30-second
budget, then each exchange gets two seconds. Short reads and writes share the
same deadline. On failure discard the run and restart both sides on fresh streams.
These are userspace deadlines. They cannot interrupt a stuck kernel call.

## Interpret the results

Each host reports its own elapsed time to submit one payload and receive its
peer's payload, in microseconds. Use **bytes per direction**. For one hidden row,
2,048 columns take 4 KiB at BF16 width or 8 KiB at FP32 width. For 2,560 columns
the sizes are 5 and 10 KiB. Four-row verification multiplies these by four.
The final 64 KiB case stresses partial transfers.

Each size has 32 warmups and 1,000 measured exchanges. Compare both hosts'
nearest-rank p50, p95, p99 and maximum. The payload varies by rank, ordinal and
size. Generation and byte comparison run outside the local timer. A slower peer
can still make the other side wait. Record both outputs, kernel versions, link
speed, polling settings, CPU placement and competing load.

This measures simultaneous host I/O. Do not halve the time or use it as a
per-layer estimate. A successful write can still be queued. There is no GPU
synchronization, BF16 conversion, addition or final peer acknowledgment in the
timed interval. Compare with the [exchange bench][bench] and a matched
[end-to-end probe][model] before attributing any decode change to the cable.

[kernel]: https://www.kernel.org/doc/html/next/admin-guide/thunderbolt.html#streaming-data-directly-over-thunderbolt-cable
[bench]: ../../tests/families/qwen/qwen4exp/tp_exchange_bench.hip.cpp
[model]: ../../tests/families/qwen/qwen4exp/tp_probe.cpp
