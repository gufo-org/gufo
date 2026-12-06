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
| `RmsNormCachedKernel<8>` and `<32>` for the 2,048- and 8,192-wide norms | Rejected: every load, gamma included, is issued before the sum instead of the plain loop's two passes (3.75 ms of `RmsNormKernel` in a 2,048-token prefill). Three alternating pairs, unprofiled: pp1024 3339-3347 vs 3340-3343, pp2048 3681-3696 vs 3682-3695, pp4096 3625-3640 vs 3613-3631; depth-0 decode 59.78-59.96 vs 59.96-60.06. No row moves outside the spread, and 4,096 tokens trends 0.4% down, so the two dispatches are not worth keeping. |
| Unrolling the attention projection's epilogue token loop (`#pragma unroll 1`, rotary frequency hoisted) | Rejected: the 15,524-instruction instantiation compiles to 2,594 with the loop wrapped, but the wrapped loop cannot overlap its stores with the next tile's transpose: three alternating pairs give pp4096 3625-3640 vs 3590-3605 (−1.1%), pp2048 3679-3694 vs 3666-3676 (−0.3%), pp1024 3338-3341 vs 3322-3328 (−0.4%). Hoisting only the rotary frequency, keeping the unrolled loop, still costs 0.4% at 4,096 tokens, so a 15,524-instruction kernel is faster here than its 2,594-instruction rewrite. |
| Eight iterations of loads in flight for short Q8_0 rows (`mul_mat_vec_q8_ahead<8>` for the 64 x 2048 recurrent gates) | Rejected: the width is a multiple of 2,048, so the existing dispatch took five steps. Four alternating pairs: depth-0 decode 59.93-59.99 vs 59.94-59.98, depth 8,192 57.36-57.40 vs 57.33-57.37. The projection costs 0.08 ms per token, so no step count is visible. |
| One K block per LDS stage for the wide SSM input projection (`kSsmConv`, `BK = 1`) | Not tried: `DenseF16GEMMKernel`'s fused convolution asserts `BM == 256 && BK == 2`, because it convolves the QKV rows inside the epilogue. Only the attention projection, which has no convolution, uses one block per stage. |
| Removing the `mul_mat_q<Q8_0, 32>` register spills (256 VGPRs, 24-58 spilled, 112-236 B scratch per lane) | Not tried: those instantiations live in the shared `mmq` template that the 9-48-token matrix route and every non-Qwen4 model still use; `Q8_0` routed experts no longer reach them after taking the paired F16 tile. Reshaping `mmq_y` needs its own qualification. |
| Stacking the draft block's query, key and value rows (`Stack()` accepting single-expert `Q5_K`, re-encoded as one `Q8_0` tensor with the same bytes each part took alone) instead of leaving `attn_qkv` empty | **Retained**: the ud-Q4_K_XL draft block stores those rows as `Q5_K`, so `attn_qkv` stayed empty and `MtpBody`'s cache-only catch-up fell back to projecting query, gate, attention output and FFN rows whose results are discarded. Catch-up kernel time 27.91 -> 19.04 ms (dispatch count 261 -> 226; the attention, `UnpackQGate`, second `RopeKernel` and three `RoutedF16GEMMKernel` launches are gone, and `mul_mat_q8_decode_batch` drops from six to four). Unprofiled `gufo bench -p 2048 -n 128 -d 0 -r 2 --speculative mtp`, three alternating pairs: pp2048 3480/3482/3480 -> 3534/3531/3534 tok/s (+1.5%); decode and draft acceptance unchanged (72 cycles, 100 drafted, 56 accepted), greedy `output_sha256` identical at depth 0 for both checkpoints. The Q8_0 sidecar already stacked, and stays at 1830 tok/s. |
