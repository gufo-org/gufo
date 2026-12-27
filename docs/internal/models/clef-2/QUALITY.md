# Clef-2 quality

[Implementation notes](README.md) · [Benchmarks](BENCHMARKS.md) ·
[Experiments](EXPERIMENTS.md)

The reference is Cloudflare's own code on the CPU in F32
(`src/models/clef_2/reference/run_official.py`). The official release runs in
BF16, so BF16 stands beside every comparison.

## Public records against the official code

110 records with 232 questions from public sources: BANKING77, CLINC150+OOS, HoVer, BoolQ, AG News, IMDB, MMLU and GovReport, up to 2,904 tokens. Differences are per option, so the questions with 77 and 151 options pull the mean down. The margin is the reference's distance between its first and second answer.

| Against official F32 | Mean difference | 95th percentile | Signed change of the top answer | Changed answers, margin below 0.2 | Changed answers, margin 0.2 or more |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official BF16 | 0.0023 | 0.0128 | −0.0023 ± 0.0043 | 3 of 26 | 1 of 206 |
| Gufo Q8_0 | 0.0020 | 0.0112 | +0.0005 ± 0.0031 | 3 of 26 | 0 of 206 |
| Gufo Q4_K_M | 0.0028 | 0.0170 | −0.0036 ± 0.0045 | 4 of 26 | 0 of 206 |
| Gufo Q8_0, F32 residual (test build) | 0.0021 | 0.0107 | −0.0019 ± 0.0039 | 5 of 26 | 1 of 206 |
| Gufo Q8_0, F16 for int8 activations (test build) | 0.0022 | 0.0113 | −0.0005 ± 0.0035 | 6 of 26 | 0 of 206 |

- The largest differences on one option are 0.261 (official BF16), 0.141 (Gufo Q8_0) and 0.163 (Gufo Q4_K_M). They occur on clear questions too, at margins of 0.4 to 0.5, so a single probability can be off by more than 0.1 without changing the answer.
- No run shows a bias in the probability of the top answer that this set can resolve.
- An F32 residual is not measurably nearer to F32: the largest difference per question changes by +0.0007 (95 % interval -0.0024 to +0.0040, resampled by record). It would cost 1.0 %, 2.7 % and 3.0 % time at 579, 1,942 and 7,525 tokens. F16 instead of the remaining int8 activations: +0.0015 (-0.0004 to +0.0036) for 4.9 %, 9.2 % and 9.5 %. Neither is used.
- Q4_K_M is a little further from F32 than Q8_0: +0.0057 (+0.0021 to +0.0092).

## Labelled tasks

| Accuracy, 500 random test requests each (95 % interval) | BANKING77 | CLINC150+OOS | HoVer |
| --- | ---: | ---: | ---: |
| Gufo Q8_0 | 97.2 % (95.4-98.3) | 99.2 % (98.0-99.7) | 90.6 % (87.7-92.9) |
| Gufo Q4_K_M | 97.8 % (96.1-98.8) | 99.4 % (98.3-99.8) | 91.0 % (88.2-93.2) |
| Gufo Q8_0, F32 residual (test build) | 97.6 % (95.9-98.6) | 99.2 % (98.0-99.7) | 90.4 % (87.5-92.7) |
| Gufo Q8_0, F16 for int8 activations (test build) | 97.2 % (95.4-98.3) | 99.2 % (98.0-99.7) | 90.6 % (87.7-92.9) |
| Cloudflare, all test requests | 96.0 macro-F1 | 99.0 macro-F1 | 91.5 % |

The prompts follow the public recipe of the Decision Index 0.4: the same instructions, the same option texts, and for HoVer the complete introduction of every annotated document. The subsets are random (500 of 3,080, 5,500 and 4,000). Cloudflare's first two values are macro-F1 on the full sets; macro-F1 on our subsets is 96.9 and 98.9 for Q8_0, 98.0 and 99.4 for Q4_K_M.

## Published examples against the official code in F32

Largest and mean absolute difference over every option. December 27, 2026.

| Requests | Run | Same answer | Largest | Mean |
| --- | --- | ---: | ---: | ---: |
| Published examples and images, 30 questions | Official BF16 | 30 of 30 | 0.128 | 0.0106 |
| Published examples, 23 questions | Gufo Q8_0 | 23 of 23 | 0.201 | 0.0176 |
| Published examples, 23 questions | Gufo Q4_K_M | 22 of 23 | 0.206 | 0.0209 |
| Images, 7 questions | Gufo Q8_0 | 7 of 7 | 0.030 | 0.0040 |
| Images, 7 questions | Gufo Q4_K_M | 7 of 7 | 0.024 | 0.0041 |

Tokens and spans equal the official ones in every request.

## Two examined differences

The reference itself is undecided on both questions.

| Run | `q_score_missing`: level 0 / 1 | 2,908 tokens, `q1`: technical / billing |
| --- | ---: | ---: |
| Official F32 | 0.585 / 0.415 | 0.581 / 0.391 |
| Official BF16 | 0.645 / 0.355 | 0.339 / 0.640 |
| Official F32 on the Q8_0 values | 0.546 / 0.454 | 0.559 / 0.392 |
| Gufo Q8_0 | 0.786 / 0.214 | 0.261 / 0.689 |
| Gufo Q8_0 with an F32 residual | 0.745 / 0.255 | 0.435 / 0.526 |
| Gufo Q4_K_M | 0.640 / 0.360 | 0.549 / 0.327 |

- On hidden states made by a formula, the head equals the official head to
  6.4e-6 in the logits. The official head on Gufo's hidden states gives Gufo's
  probabilities.
- The residual after every layer was compared with the official code on the
  same Q8_0 values in F32, 868 tokens, median relative error per row:

| After layer | Gufo Q8_0 | Gufo Q8_0, F32 residual | Official BF16 |
| ---: | ---: | ---: | ---: |
| 0 | 0.27 % | 0.21 % | 0.61 % |
| 5 | 1.25 % | 1.13 % | 3.58 % |
| 11 | 4.41 % | 4.15 % | 6.78 % |
| 23 | 23.8 % | 22.6 % | 26.5 % |
| 39 | 23.5 % | 23.6 % | 26.4 % |

No layer adds a step. The engine's wide prefill multiplies the hyper-connection
down projections with int8 activations and keeps a BF16 residual, as it does
for Qwen4-35B-A3B chat. On these two questions Gufo Q8_0 is further from F32
than official BF16 is; the public records above show that this is not typical.
