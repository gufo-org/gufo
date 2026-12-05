# Qwen4 35B-A3B experiments

As of December 4, 2026.

| Change | Outcome |
| --- | --- |
| WMMA causal attention for 16 heads (packed sparse rows: 4 queries × 8 heads) | pp2048 +10%, +18% at d8192 |
| Fused attention, SSM+conv, HC down and HC mix prefill GEMMs at Qwen4 widths | pp +7% |
| Q5_K in the 128-row routed down kernel (layers 0–15 left MMQ) | pp +15%; KL to F32 0.0348 → 0.0289 |
| One-launch decode HC mixer at rank 256 | tg +3.6–4.6% |
| F16 SSM output-projection route, four row tiles per token tile | pp +0.6–0.9% |
| Wave64 W8A8 kernel for the 2048×4096 output projections | Rejected: within noise |
| Native Q6_K output head | tg +3%; 1.78 vs 2.31 ms per 1–4 rows (8 rows: 2.52 vs 2.37) |
| Q6_K head GEMV loop unrolled eight blocks | Rejected: MTP 75 → 71 tok/s |
| All 32 HC-up row tiles of a token tile in launch order (from a fork) | Retained: pp2048 3306 → 3335–3423 across runs |
| MTP draft vocabulary of 65,536 rows instead of 98,304 (from a fork) | Rejected: 74.3 against 75.4 tok/s, same acceptance |
| MTP cost table replaced with measured Qwen4 rows | Rejected: 1.9–2.5× cheaper than the shipped Flash-Next rows, but no C1 decision changes (the gate ends the chain first) and the one C>1 width it flips costs 1.7% per user at C4 |
| `Q8_0` file against the `UD-Q4_K_XL` default, same tokenizer | Rejected: indistinguishable over 58,707 positions (pooled −0.09%, Q8 better in 50% of them) |
| `UD-IQ4_XS` expert and token-embedding support (7 files, 61 lines) | Rejected: AR decode +15%, pp2048 −30% because no paired IQ4_XS WMMA kernel exists; resident 29.8 vs 33.8 GiB; MTP unmeasured because prompt lookup dominated both arms |
| Branch verification of prompt-lookup copies beside the MTP chain | Rejected: attention takes one position, so a branch needs per-row rope and parent visibility; measured ceiling about 5% on agent text, under 1% on prose |

UD-Q8_K_XL, December 5, 2026 (pp at 2,048 tokens unless noted, tg128 AR):

| Change | Outcome |
| --- | --- |
| BF16 projections on the library BF16 GEMM (main) | pp2048 1094; hipBLASLt picks MT32x32x64, 60% of prefill |
| BF16 projections on the own BF16 WMMA kernel (`DenseBf16Gemm`) | pp 1916; rejected for the F16 route |
| BF16 narrowed to F16 at upload, Q8_0 F16 routes with F16 rows | pp 1916 → 2032, then 2705 with the changes below |
| F16 rows prefetched across the matrix work | Spills one-block-stage tiles (60–112 B/lane); loaded at commit for those (attention 12.0 → 8.4 ms at 4,096 tokens), prefetched for two-block stages (2048×4096: 6.7 → 2.7 ms) |
| Fused SSM projection: F16 rows through LDS instead of registers | 13.3 → 9.6 ms at 4,096 tokens |
| Fused attention projection: two K blocks per stage for F16 rows | 8.4 → 7.0 ms at 4,096 tokens |
| Q8_0 routed gate/up on two 128-token down-kernel launches + F16 SwiGLU instead of MMQ | pp2048 2032 → 2591 |
| Multi-row BF16 decode GEMV (2–4 rows per wave) | Rejected: 106–145 GB/s against 171 for one row per wave |
| Decode F16 GEMV with 16 steps in flight (rows of 2048+) | tg 29.5 → 31.9; same bytes |
| Shared-expert gate and up GEMVs in one launch | tg 31.9 → 32.1; same bytes |
| Built-in BF16 MTP block (routed experts re-encoded as Q8_0) | MTP tg 46.0; 58 of 96 drafts kept |
| Q8 MTP cost audit (`--cost-audit 1`) | C1 widths 1–8: 34.1, 41.1, 47.5, 54.4, 61.6, 69.5, 71.3, 87.6 ms; same ratios as the shared table, so Q8 keeps it |
