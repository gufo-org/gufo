# Measuring

Measure a model's speed with `gufo bench`, and check that a running server
gives correct answers with `gufo eval`. `gufo diagnose` measures the machine.

`gufo bench` loads a model and reports prefill and decode speed, as llama.cpp's
`llama-bench` does:

```sh
gufo bench --model "$MODEL" --n-prompt 2048 --n-gen 128
```

`--n-prompt`, `--n-gen` and `--n-depth` (tokens already in the context) take
comma-separated lists: each prompt length and each generation length is a
separate test, run at each depth. An installed model's ID drafts with its
installed drafter; add `--speculative off` to measure one token per step.
Also:

- `--repetitions N`: measure each combination N times, 1 by default.
- `--concurrency n,n,...`: simultaneous requests, 1 to 8. Prefill speed is
  the total, decode speed is per request. Of the built-in models, only
  DeepSeek V4.1 Flash supports values above 1; the others refuse them, so
  measure their concurrent requests with the serving benchmark.
- `--validate-prefill N`: also prefill the first N prompt tokens in one batch
  and one token at a time, compare the logits, and fail when they disagree.
- `--verbose`: print timings in detail, with the latency breakdown. NemoChonk
  Nano, Inkling 2 Mini and Loom packages print the engine's log instead.

`gufo eval` sends a pinned set of questions to a running server and grades the
answers, to check that a setup gives correct results as well as fast ones.

When a request fails before an HTTP status arrives, the report sets that
question's `execution.status` to `transport_error` and `execution.error_code`
to one of: `request_timeout`, `invalid_request`, `resolve_failed`,
`connect_failed`, `proxy_unsupported`, `proxy_failed`, `tls_failed`,
`certificate_invalid`, `tls_roots_unavailable`, `transfer_failed`,
`response_incomplete`, `protocol_error`, `response_too_large` or
`internal_error`. Redirects are not followed.

`gufo eval` uses [proxies and certificates](models.md#proxies-and-certificates) as the
other commands do.

## Hardware diagnostics

`gufo diagnose` checks your setup; `--section` limits it to `inventory`,
`platform`, `gpu`, `npu`, `rdma` or `extensions`, `--json` prints JSON and
`--output FILE` writes to a file. On Linux it also lists the Gufo servers you
are running, with their model, state and GPU memory, beside the memory the
kernel reports as available. It runs a few measurements too:

- `--fingerprint`: print the machine's fingerprint, the hardware and software
  versions that matter for results, with its SHA-256 ID.
- `--benchmark bandwidth`: memory bandwidth of the CPU and GPU paths.
  `--backends` picks `cpu`, `hip` or both (the default), and `--duration-ms`
  sets the time per path, 2000 by default.
- `--benchmark allocation`: how long the GPU takes to allocate and map
  memory, for each size in `--working-set-mib` (a comma-separated list, 64 by
  default).
- `--warmup N` and `--repetitions N`: discarded and measured runs of either
  benchmark, 3 and 10 by default.
- `--validate-artifact FILE`: check a JSON report from `--json` against its
  schema and fingerprint; the command fails when it doesn't match.
