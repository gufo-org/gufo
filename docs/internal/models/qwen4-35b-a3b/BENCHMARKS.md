# Qwen4 35B-A3B benchmarks

As of December 4, 2026.

`gufo bench -p 2048 -n 128 -r 2` (release build) against `llama-bench -fa 1`
at llama.cpp `59b71652`, ROCm 10.1, Strix Halo 128 GB.

| Depth | Gufo pp | llama.cpp pp | Gufo tg | llama.cpp tg |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3306 | 1282 | 58.4 | 42.5 |
| 8,192 | 3166 | 1119 | 56.4 | 40.0 |
| 32,768 | 3010 | 752 | 56.2 | 35.4 |

MTP decodes 74–77 tok/s at depth 0 on the same bench text (47 of 93 drafts
accepted). An AR decode step reads about 3.0 GB of weights (about 170 GB/s at
58 tok/s).

MTP over the same bench text (`-p 2048 -n 128 -r 3`): the model file's own
Q5_K MTP block (re-encoded as Q8_0 at upload) 82.1 tok/s with 56 of 100
drafts accepted; the separate Q8_0 sidecar 75.9 tok/s, 47 of 93.

The llama.cpp-converted `Q8_0` checkpoint (55.3 GiB) runs the same kernels: 2,603 tok/s prefill at
2,048 tokens (2,161 at 512, 2,518 at 1,024), 2,495 with `--speculative mtp`, and
46.8 tok/s autoregressive decode at depth 0 (21.4 ms per token against a 16.5 ms
DRAM floor).
