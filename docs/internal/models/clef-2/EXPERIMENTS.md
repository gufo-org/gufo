# Clef-2 experiments

[Implementation notes](README.md) · [Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md)

| Observation | State |
| --- | --- |
| Q4_K_M answers slower than Q8_0, while Qwen4-35B-A3B's Q4 prefills faster than its Q8. This file keeps the `down` experts in Q4_K, which the F16 routed down route in `executor_layers.cpp` does not take; the file of Qwen4 has them in Q5_K and Q6_K, which it does | Open; the kernel has a Q4_K instance |
| F32 instead of BF16 residual in the wide prefill | Rejected: not measurably nearer to official F32 on 232 questions, 1 to 3 % slower ([Quality](QUALITY.md)) |
| F16 instead of int8 activations for the hyper-connection down projections and the remaining integer routes | Rejected: not measurably nearer, 5 to 10 % slower |
| Matrix products of the head: 256 rows and 128 outputs per block with 16 rows of 8 outputs per thread, and a kernel that streams the weights for up to 48 rows, instead of 32 by 32 tiles, December 27 | **Retained**, same bits. Q8_0 at 579, 1,942, 7,525 and 14,698 tokens: 267 → 246, 586 → 532, 2,079 → 1,906 and 4,168 → 3,837 ms; 32 questions 1,099 → 1,010 ms. Q4_K_M: 311 → 289, 820 → 767, 2,970 → 2,789 and 5,884 → 5,562 ms. Faster in every alternating pair, no more memory |
| Head: keys and values made in slices that stay in the last-level cache, and all queries of an attention head side by side | Rejected: no gain (7,525 tokens 1,832 → 1,842 ms, 32 questions 958 → 970 ms) |
