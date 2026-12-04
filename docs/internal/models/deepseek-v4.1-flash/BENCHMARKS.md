# DeepSeek V4.1 Flash benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory, ROCm 10.1. Unsloth
`UD-IQ2_XXS` (revision `dfcee0ec`) with its `Q5_K` Engram as the sixth shard,
and Lucebox's Q2_K/Q4_K DSpark drafter (`ba58445f`). The 154 GiB backbone
does not fit memory: dense weights stay resident and routed experts stream
from a Samsung 990 PRO, with the `.expert-tails` sidecar on a second NVMe
drive. HTTP, greedy, thinking off. Measured December 4, 2026. Single-user
rows are the mean ± standard deviation of three runs; other tables, one warmed
run. **TODO** means unmeasured.
[Quality and measurement details](QUALITY.md#benchmark-method)

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| DS4.1 Flash UD-IQ2_XXS AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1071.83 ± 37.86 | TODO | TODO | 18.48 ± 0.79 | TODO | TODO |
| 4,096 | 1086.21 ± 12.49 | TODO | TODO | 19.24 ± 0.07 | TODO | TODO |
| 8,192 | 1100.04 ± 13.51 | TODO | TODO | 19.28 ± 0.13 | TODO | TODO |
| 12,288 | 1023.64 ± 64.45 | TODO | TODO | 19.46 ± 0.12 | TODO | TODO |
| 16,384 | 1033.82 ± 43.19 | TODO | TODO | 19.36 ± 0.13 | TODO | TODO |
| 32,768 | 975.88 ± 43.10 | TODO | TODO | 19.29 ± 0.22 | TODO | TODO |
| 65,536 | 934.37 ± 49.75 | TODO | TODO | 18.33 ± 0.45 | TODO | TODO |
| 131,072 | 898.97 ± 23.46 | TODO | TODO | 18.75 ± 0.08 | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Single user, DSpark

pp2048 / tg128 as above. Mixed text asks for a summary and a story; at
65,536 tokens it asks for a story only, which the drafter predicts less well.
Repetitive text asks the model to repeat the passage; prompt lookup proposes
most of its tokens. Greedy DSpark output equals AR at every depth.

<!-- bench:single-dspark -->
| DS4.1 Flash UD-IQ2_XXS DSpark<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1079.36 ± 30.66 | TODO | TODO | 26.04 ± 1.21 | TODO | TODO | 64.57 ± 7.07 | TODO | TODO |
| 4,096 | 1075.97 ± 6.80 | TODO | TODO | 26.64 ± 0.55 | TODO | TODO | 69.57 ± 1.33 | TODO | TODO |
| 8,192 | 1098.10 ± 11.96 | TODO | TODO | 28.33 ± 0.92 | TODO | TODO | 71.92 ± 0.38 | TODO | TODO |
| 12,288 | 1045.50 ± 37.80 | TODO | TODO | 26.71 ± 1.21 | TODO | TODO | 68.85 ± 1.51 | TODO | TODO |
| 16,384 | 1032.35 ± 34.17 | TODO | TODO | 28.02 ± 0.61 | TODO | TODO | 67.03 ± 0.96 | TODO | TODO |
| 32,768 | 992.37 ± 61.22 | TODO | TODO | 27.68 ± 2.73 | TODO | TODO | 64.10 ± 1.30 | TODO | TODO |
| 65,536 | 938.07 ± 23.55 | TODO | TODO | 21.51 ± 1.18 | TODO | TODO | 63.03 ± 2.08 | TODO | TODO |
| 131,072 | 923.89 ± 25.50 | TODO | TODO | 25.83 ± 0.34 | TODO | TODO | 61.24 ± 3.06 | TODO | TODO |
<!-- /bench -->

![Single user, DSpark](artifacts/charts/single-dspark.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.

<!-- bench:multi-ar -->
| DS4.1 Flash UD-IQ2_XXS AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 16.83 | TODO | TODO |
| 2 | 31.30 | TODO | TODO |
| 4 | 53.01 | TODO | TODO |
| 6 | 69.41 | TODO | TODO |
| 8 | 81.77 | TODO | TODO |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Multiple users, DSpark

Same prompts as single-user d0, tg128, context 4096 per user. All sessions
prefill before timed decoding; rates sum the requests' decode rates. Every
completion equals its isolated single-user AR run.

<!-- bench:multi-dspark -->
| DS4.1 Flash UD-IQ2_XXS DSpark<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24.93 | TODO | TODO | 52.96 | TODO | TODO |
| 2 | 42.80 | TODO | TODO | 77.16 | TODO | TODO |
| 4 | 65.18 | TODO | TODO | 95.85 | TODO | TODO |
| 6 | 73.95 | TODO | TODO | 104.90 | TODO | TODO |
| 8 | 85.85 | TODO | TODO | 105.75 | TODO | TODO |
<!-- /bench -->

![Multiple users, DSpark](artifacts/charts/multi-dspark.svg)

## Loading time

One session, context capacity 262,144, DSpark. Cold model files (page cache
dropped) to HTTP readiness.

<!-- bench:loading -->
| DS4.1 Flash UD-IQ2_XXS<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| UD-IQ2_XXS | 23.45 | TODO | TODO |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

One session, context capacity 262,144, AR. Peak device memory in use, as HIP
reports it. The expert cache fills the memory the sessions leave, so both rows
show the cache's size rather than a requirement; `--expert-cache-bytes`
caps it.

<!-- bench:memory -->
| DS4.1 Flash UD-IQ2_XXS AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 123.09 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 123.09 | TODO | TODO |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)
