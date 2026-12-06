# Qwen4 35B-A3B benchmarks

As of December 6, 2026.

`gufo bench -p 2048 -n 128 -r 2` at revision `616aafff` (release build) against
`llama-bench -fa 1` at llama.cpp `59b71652`, ROCm 10.1, Strix Halo 128 GB.

| Depth | Gufo pp | llama.cpp pp | Gufo tg | llama.cpp tg |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3696 | 1282 | 59.8 | 42.5 |
| 8,192 | 3574 | 1119 | 57.3 | 40.0 |
| 32,768 | 3368 | 752 | 57.0 | 35.4 |

An AR decode step reads about 3.14 GB of weights, 187.8 GB/s at 59.8 tok/s.

Speculative decoding over the same bench text (`--speculative mtp`, `-r 2`):
prefill keeps 3,534 tok/s at depth 0, 3,333 at 8,192 and 3,147 at 32,768, and
decode reaches 83.5 tok/s at depth 0 with 56 of 100 drafts accepted. Deeper
depths on this repetitive text mostly copy the context (221 and 178 tok/s), so
the neural chain is measured on a one-off prose prompt instead: 89.5 tok/s at
the same acceptance. The separate Q8_0 sidecar scores 2,029 tok/s prefill and
203 tok/s decode on the copy-heavy bench text, 62.1 tok/s on the prose prompt.
