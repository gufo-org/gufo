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

## Text LoRA overhead (December 5, 2026)

UD-Q4_K_XL on gfx1151, engine API, each adapter at scale 1e-20 against no
selection on fresh sessions: a 2,048-token prefill followed by 32 greedy
tokens in AR and with the built-in MTP head. Seven alternating pairs, the
first dropped; IDs and MTP acceptance (26/26) matched in every pair. Median
paired changes (adapted targets run without decode graphs):

| Adapter | Sites | Prefill | AR decode | MTP decode |
| --- | --- | ---: | ---: | ---: |
| UnderTides, rank 3 | 80 dense | +2.8% | +2.5% | +0.6% |
| nchapman, rank 1 | 44 dense, 22 routed | +5.8% | +2.5% | +0.8% |
| SC117 P3, rank 2 | 52 dense, 26 routed | +7.4% | +2.8% | +1.4% |
| rockerBOO trial-217, rank 50 | 80 dense | +18.0% | +13.2% | +4.3% |

Routed stacks cost mostly in prefill, where each one updates eight rows per
token. At scale 1, measured for SC117 and trial-217 only, the numbers stayed
within 0.2 points, except SC117's MTP decode (+5.1%, 26/28 drafts accepted
against stock's 26/26).
