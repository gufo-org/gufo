# Qwen4 35B-A3B benchmarks

As of December 7, 2026 (Gufo columns; llama.cpp as of December 4).

`gufo bench -p 2048 -n 128 -r 2` (release build, PR #1712 on `9dd5a068`) against
`llama-bench -fa 1` at llama.cpp `59b71652`, ROCm 10.1, Strix Halo 128 GB.

| Depth | Gufo pp | llama.cpp pp | Gufo tg | llama.cpp tg |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3638 | 1282 | 60.3 | 42.5 |
| 8,192 | 3510 | 1119 | 57.8 | 40.0 |
| 32,768 | 3302 | 752 | 57.5 | 35.4 |

An AR decode step reads about 3.14 GB of weights, 189 GB/s at 60.3 tok/s.

MTP over the same bench text (`-p 2048 -n 128 -r 3`): the model file's own
Q5_K MTP block (re-encoded as Q8_0 at upload) 82.1 tok/s with 56 of 100
drafts accepted; the separate Q8_0 sidecar 75.9 tok/s, 47 of 93.

On December 7, 2026, PR #1712 against main `9dd5a068` (two alternating
pairs): tg128 59.16 → 60.34 (depth 0), 56.63 → 57.76 (8,192), 56.40 → 57.48
(32,768); pp2048 3615 → 3638, flat at depth. Flash-Next Q4: identical greedy
output (AR and MTP), tg 31.99 → 32.04, pp2048 1954 → 1954, MTP 69.9 → 70.1.

On December 6, 2026 (release build of this round against main 616aafff9 on
the same host): AR tg128 59.05 → 60.01 (depth 0), 56.53 → 57.39 (8,192),
56.25 → 57.15 (32,768); pp2048 3617 → 3633. The built-in MTP block on the
bench text: 82.9 → 86.7 tok/s (56 of 100 → 60 of 103 drafts accepted; the
Q6_K experts change the text). Served greedy MTP over the 11 prompts of
`docs/internal/models/qwen3.8-27b/artifacts/speculative-corpus.json`
(256 tokens, one session): geometric mean 93.7 → 94.5 tok/s.

## UD-Q8_K_XL

As of December 6, 2026: `gufo bench -p 2048 -n 128 -d 0,8192,32768 -r 2`
(release build) against `llama-bench -fa 1` at llama.cpp `59b71652` on the
same file. MTP uses the model file's own head (`--mtp-model` set to the
first shard).

| Depth | Gufo pp | llama.cpp pp | Gufo tg | llama.cpp tg | Gufo MTP tg |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2806 | 1135 | 34.7 | 27.4 | 42.7 |
| 8,192 | 2816 | 1013 | 34.0 | 26.4 | 120.1 |
| 32,768 | 2689 | 705 | 33.9 | 24.3 | 125.9 |

`main` at `b06368af` on the same file: pp 1543 / 1554 / 1514, tg 29.6 /
29.1 / 29.1; it cannot load the BF16 MTP block. With MTP the prompt runs
the draft block too (pp 2508 / 2494 / 2385). An AR step reads about 4.3 GB
of weights; the BF16 projections are 2.4 GB of it.

Qwen4 Q4 and Flash-Next Q4 (`-p 2048 -n 128 -r 2`, two alternating runs,
main `b06368af` against this change): identical greedy output hashes for Q4
AR, Q4 MTP and Flash-Next; Q4 pp 3582/3584 → 3577/3569, tg 58.0/59.2 →
59.2/59.2; Flash-Next pp 1529 (stalled arm)/1909 → 1917/1908, tg 31.9/31.9
→ 31.9/31.9.

## DFlash2 against MTP: users and depth

As of December 7, 2026: release build of the DFlash2 branch, UD-Q4_K_XL,
RadixArk's checkpoint loaded with `--dflash-model` (quantized at startup),
MTP from the built-in head; `--sessions 8 --context 73728`, HTTP, greedy
(temperature 0, presence penalty 0), thinking off. Servers alternated MTP,
DFlash2, DFlash2, MTP; the two rounds of a mode agree within 1.5 %. Every
output is the same text in both modes, every round and every user count.

21 prompts (two each of code, JSON, repetitive output, math and SQL, and
the 27B speculative corpus), 384 tokens, sent by 1-8 clients; aggregate
tokens/s over wall time:

| Users | MTP | DFlash2 | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 98.7 | 129.1 | +31 % |
| 2 | 130.7 | 163.3 | +25 % |
| 4 | 158.5 | 191.9 | +21 % |
| 8 | 184.9 | 219.9 | +19 % |

Context depth (the repository's documentation as the prompt, a question
after it, 256 tokens; decode tokens/s):

| Prompt tokens | Question | MTP | DFlash2 | Gain |
| ---: | --- | ---: | ---: | ---: |
| 7,957 | Python script | 100.1 | 144.3 | +44 % |
| 7,952 | Summary | 97.8 | 134.2 | +37 % |
| 30,133 | Python script | 97.9 | 140.8 | +44 % |
| 30,128 | Summary | 96.0 | 105.5 | +10 % |
| 56,033 | Python script | 101.5 | 144.3 | +42 % |
| 56,028 | Summary | 93.0 | 102.7 | +10 % |

Four users at 30K tokens (four questions, one document): 141.2 against 155.8
tokens/s aggregate (+10 %).

UD-Q8_K_XL, same runs (branch merged with the UD-Q8_K_XL support):

| Users | MTP | DFlash2 | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 59.0 | 77.0 | +31 % |
| 2 | 79.7 | 91.8 | +15 % |
| 4 | 89.5 | 101.8 | +14 % |
| 8 | 99.4 | 114.1 | +15 % |

| Prompt tokens | Question | MTP | DFlash2 | Gain |
| ---: | --- | ---: | ---: | ---: |
| 7,957 | Python script | 60.9 | 90.8 | +49 % |
| 7,952 | Summary | 58.4 | 68.5 | +17 % |
| 30,133 | Python script | 59.6 | 88.0 | +48 % |
| 30,128 | Summary | 60.4 | 70.4 | +17 % |
| 56,033 | Python script | 62.8 | 89.7 | +43 % |
| 56,028 | Summary | 58.0 | 61.1 | +5 % |

Four users at 30K tokens: 84.3 against 88.9 tokens/s aggregate (+5 %).
