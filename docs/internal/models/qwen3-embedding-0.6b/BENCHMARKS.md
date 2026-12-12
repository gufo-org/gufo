# Qwen3-Embedding-0.6B benchmarks

Measured December 7, 2026 on Strix Halo `gfx1151`, engine
`1e19281d2880cf36ab9304b5ef3981b87cbf266e` (this branch tip, reachable via
`git log`; the served run used pre-restructure local commit
`21f781414b0406e56ef38f0c828e3b4a0c97afa1`, which is not in this branch's
history. `engine.cpp` and `runner.cpp` are byte-identical between the two;
tokenizer acceptance was tightened in this branch to require every Sequence
stage to be inert).
Qwen3-Embedding-0.6B (model.safetensors sha256
`0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd`,
1191586416 bytes, revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`) served
by `gufo serve embedding` in a loopback-only container. [Quality](QUALITY.md)
· [Implementation notes](README.md).

## Conditions

Loopback-only container alongside the production chat role
(`flash-next-q4` at 1,048,576 context), which stayed healthy throughout. Host
had 125 GiB total with 112 used and 12 available during the run, so these are
co-tenant conditions, not a quiet box. One warm request was discarded before
timing. Times are client-side wall clock over loopback. Process RSS after
warm-up was 248 MiB. Model load took 3,164 ms.

## Workload

Throughput is derived as tokens divided by client-side latency, not a
separate measurement.

| workload | tokens | latency | throughput |
| --- | ---: | ---: | ---: |
| batch 8 short sentences | 112 | 21 ms | 5,217 tok/s |
| single ~500 char | 146 | 33 ms | 4,390 tok/s |
| single ~2,600 char | 722 | 36 ms | 20,100 tok/s |
| single ~10,500 char | 2,882 | 172 ms | 16,762 tok/s |
| batch 32 | 448 | 30 ms | 14,721 tok/s |

## Caveats

Single host, single run per row, no repeat statistics, no confidence interval.
Throughput rises with input length because short rows are dominated by fixed
request and queue overhead, so the short-input numbers are a floor, not a
property of the model. The chat role was resident the whole time, which is the
realistic deployment but not an isolated benchmark.

## Not measured

No p95, no multi-run statistics, no isolated-box rerun, and no
concurrent-client sweep beyond the two batch rows above. A llama.cpp
reference-server comparison lives in [QUALITY.md](QUALITY.md). The table
reports the five measured rows and no more.
