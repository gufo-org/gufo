# Clef-2 experiments

[Implementation notes](README.md) · [Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md)

| Observation | State |
| --- | --- |
| Q4_K_M answers slower than Q8_0, while Qwen4-35B-A3B's Q4 prefills faster than its Q8. This file keeps the `down` experts in Q4_K, which the F16 routed down route in `executor_layers.cpp` does not take; the file of Qwen4 has them in Q5_K and Q6_K, which it does | Open; the kernel has a Q4_K instance |
| F32 instead of BF16 residual in the wide prefill | Rejected: not measurably nearer to official F32 on 232 questions, 1 to 3 % slower ([Quality](QUALITY.md)) |
| F16 instead of int8 activations for the hyper-connection down projections and the remaining integer routes | Rejected: not measurably nearer, 5 to 10 % slower |
