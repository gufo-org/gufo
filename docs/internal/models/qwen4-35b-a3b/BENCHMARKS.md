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

## UD-Q8_K_XL

As of December 5, 2026: `gufo bench -p 2048 -n 128 -d 0,8192,32768 -r 2`
(release build) against `llama-bench -fa 1` at llama.cpp `59b71652` on the
same file. MTP uses the model file's own head (`--mtp-model` set to the
first shard).

| Depth | Gufo pp | llama.cpp pp | Gufo tg | llama.cpp tg | Gufo MTP tg (drafts kept) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2705 | 1135 | 31.9 | 27.4 | 46.0 (58/96) |
| 8,192 | 2707 | 1013 | 31.4 | 26.4 | 110.4 (116/119) |
| 32,768 | 2597 | 705 | 31.3 | 24.3 | 99.6 (113/131) |

`main` at `1f7792ba` on the same file: pp 1110 / 1116 / 1095, tg 27.9 /
27.6 / 27.5; it cannot load the BF16 MTP block. With MTP the prompt runs
the draft block too (pp 2410 / 2392 / 2294). An AR step reads about 4.3 GB
of weights; the BF16 projections are 2.4 GB of it.

Qwen4 Q4 and Flash-Next Q4 (`-p 2048 -n 128 -r 2`, two alternating runs,
main against this change): identical output hashes; Q4 pp 3470/3481 →
3467/3434, tg 58.7/59.0 → 58.3/58.4 (three further tg256 pairs: 58.9/59.1,
58.5/58.4, 58.4/59.0); Q4 MTP pp 3268/3265 → 3256/3254 and d8192 3078/3073 →
3068/3066, tg 82.3/81.7 → 82.1/81.9; Flash-Next pp 1859/1881 → 1903/1905,
tg 31.9/31.8 → 31.8/31.9.
