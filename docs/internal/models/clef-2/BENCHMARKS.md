# Clef-2 benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory, over HTTP with
`gufo serve decision`, the projector loaded and the default context of 16,384
tokens. Measured with `tools/bench/bench-model.py clef-2` (see
[benchmark methodology](../../benchmarks.md#model-benchmark-driver)).
[Implementation notes](README.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md)

## Requests

<!-- bench:requests-q8 -->
| Workload | Words per input | Questions per request | Median request (ms) | Decisions (decisions/s) | Input throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| text | 32 | 1 | 151.41 | 6.6 | 1,222 |
| text | 512 | 1 | 277.67 | 3.6 | 2,550 |
| text | 4,096 | 1 | 1,162.29 | 0.9 | 3,965 |
| text | 512 | 16 | 571.79 | 28.0 | 3,526 |
| image | 32 | 1 | 401.95 | 2.5 | 3,028 |
| audio | 32 | 1 | N/A | N/A | N/A |
<!-- /bench -->

<!-- bench:requests-q4 -->
| Workload | Words per input | Questions per request | Median request (ms) | Decisions (decisions/s) | Input throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| text | 32 | 1 | 122.13 | 8.2 | 1,515 |
| text | 512 | 1 | 268.39 | 3.7 | 2,638 |
| text | 4,096 | 1 | 1,371.84 | 0.7 | 3,360 |
| text | 512 | 16 | 628.58 | 25.5 | 3,207 |
| image | 32 | 1 | 418.61 | 2.4 | 2,907 |
| audio | 32 | 1 | N/A | N/A | N/A |
<!-- /bench -->

## Loading

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| Q8_0 | 9.03 |
| Q4_K_M | 5.96 |
<!-- /bench -->

## Memory

<!-- bench:memory-q8 -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| text | 39.70 |
| image | 38.38 |
| audio | N/A |
<!-- /bench -->

<!-- bench:memory-q4 -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| text | 24.70 |
| image | 23.38 |
| audio | N/A |
<!-- /bench -->
