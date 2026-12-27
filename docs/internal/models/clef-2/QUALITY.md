# Clef-2 quality

First numbers; the accuracy is being widened to more records and to labelled
tasks. [Implementation notes](README.md) · [Benchmarks](BENCHMARKS.md) ·
[Experiments](EXPERIMENTS.md)

The reference is Cloudflare's own code on the CPU in F32
(`src/models/clef_2/reference/run_official.py`). The official release runs in
BF16, so BF16 stands beside every comparison.

## Probabilities against the official code in F32

Largest and mean absolute difference over every option. December 27, 2026.

| Requests | Run | Same answer | Largest | Mean |
| --- | --- | ---: | ---: | ---: |
| Published examples and images, 30 questions | Official BF16 | 30 of 30 | 0.128 | 0.0106 |
| Published examples, 23 questions | Gufo Q8_0 | 23 of 23 | 0.201 | 0.0176 |
| Published examples, 23 questions | Gufo Q4_K_M | 22 of 23 | 0.206 | 0.0209 |
| Images, 7 questions | Gufo Q8_0 | 7 of 7 | 0.030 | 0.0040 |
| Images, 7 questions | Gufo Q4_K_M | 7 of 7 | 0.024 | 0.0041 |

Tokens and spans equal the official ones in every request.

## The two largest differences

Both are on questions where the reference itself is undecided.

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

No layer adds a step. The engine's wide prefill multiplies with int8
activations and keeps a BF16 residual, as it does for Qwen4-35B-A3B chat. Two
records cannot show whether that leaves a bias in the answers: on both, Gufo
Q8_0 is further from F32 than official BF16 is.
