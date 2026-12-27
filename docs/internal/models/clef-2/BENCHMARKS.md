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
| text | 32 | 1 | 164.01 | 6.1 | 1,128 |
| text | 512 | 1 | 304.62 | 3.3 | 2,324 |
| text | 4,096 | 1 | 1,303.85 | 0.8 | 3,535 |
| text | 512 | 16 | 637.62 | 25.1 | 3,162 |
| image | 32 | 1 | 441.96 | 2.3 | 2,754 |
| audio | 32 | 1 | N/A | N/A | N/A |
<!-- /bench -->

<!-- bench:requests-q4 -->
| Workload | Words per input | Questions per request | Median request (ms) | Decisions (decisions/s) | Input throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| text | 32 | 1 | 153.71 | 6.5 | 1,204 |
| text | 512 | 1 | 355.57 | 2.8 | 1,991 |
| text | 4,096 | 1 | 1,832.39 | 0.5 | 2,515 |
| text | 512 | 16 | 874.94 | 18.3 | 2,304 |
| image | 32 | 1 | 551.43 | 1.8 | 2,207 |
| audio | 32 | 1 | N/A | N/A | N/A |
<!-- /bench -->

## Loading

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| Q8_0 | TODO |
| Q4_K_M | TODO |
<!-- /bench -->

## Memory

<!-- bench:memory-q8 -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| text | 40.21 |
| image | 38.88 |
| audio | N/A |
<!-- /bench -->

<!-- bench:memory-q4 -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| text | 25.34 |
| image | 23.88 |
| audio | N/A |
<!-- /bench -->
