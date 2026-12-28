# Clef-2 benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory, over HTTP with
`gufo serve decision`, the projector loaded and the default context of 16,384
tokens. Measured with `tools/bench/bench-model.py clef-2` (see
[benchmark methodology](../../benchmarks.md#model-benchmark-driver)).
[Implementation notes](README.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md)

## Requests

<!-- bench:requests-q4 -->
| Workload | Words per input | Questions per request | Median request (ms) | Decisions (decisions/s) | Input throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| text | 32 | 1 | 121.18 | 8.3 | 1,527 |
| text | 512 | 1 | 267.90 | 3.7 | 2,643 |
| text | 4,096 | 1 | 1,370.21 | 0.7 | 3,364 |
| text | 512 | 16 | 625.28 | 25.6 | 3,224 |
| image | 32 | 1 | 419.03 | 2.4 | 2,904 |
| audio | 32 | 1 | N/A | N/A | N/A |
<!-- /bench -->

<!-- bench:requests-q8 -->
| Workload | Words per input | Questions per request | Median request (ms) | Decisions (decisions/s) | Input throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| text | 32 | 1 | 151.63 | 6.6 | 1,220 |
| text | 512 | 1 | 278.14 | 3.6 | 2,545 |
| text | 4,096 | 1 | 1,186.07 | 0.8 | 3,886 |
| text | 512 | 16 | 571.50 | 28.0 | 3,528 |
| image | 32 | 1 | 402.37 | 2.5 | 3,025 |
| audio | 32 | 1 | N/A | N/A | N/A |
<!-- /bench -->

## Loading

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| Q4_K_M | 5.64 |
| Q8_0 | 9.33 |
<!-- /bench -->

## Memory

<!-- bench:memory-q4 -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| text | 24.70 |
| image | 23.38 |
| audio | N/A |
<!-- /bench -->

<!-- bench:memory-q8 -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| text | 39.70 |
| image | 38.38 |
| audio | N/A |
<!-- /bench -->
