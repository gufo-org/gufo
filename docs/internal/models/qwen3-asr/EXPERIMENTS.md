# Qwen3-ASR experiments

| Experiment | Decision / evidence |
| --- | --- |
| Fused LDS-staged decode GEMV | Retained; fixed reductions, official IDs unchanged, near measured DRAM ceiling. |
| QKV/gate-up dispatch grouping | Retained; shares inputs/weights without changing each row's dot product. |
| Audio output stays on GPU | Retained; host receives only finite-status scalar; exact transcript. |
| Overlapped audio/text loading | Retained; independent model-owned resources. |
| Model-specific hipBLASLt selection | Rank 6 retained for strongest prefill-boundary agreement, even though ranks 7/8 were slightly faster. Requalify after library changes. |
| Mapped decoder weights | Rejected: lower loading latency but 58% slower resident requests. |
| Official 104-token audio window | Rejected: encoder quality failure and nonfinite long fixture; parity gap remains open. |
| Fused SwiGLU / non-temporal weight loads | Rejected: slower complete request. |
| Handwritten BF16 prefill WMMA | Rejected: slower than hipBLASLt on these shapes. |
| Matrix-core attention port | Not implemented: small fraction of measured request; quantify benefit first. |
| Strict two-pass argmax | Retained; exact ties only, nonfinite rows fail, 49/49 official IDs. Removes the biased 0.25-logit window and a reduction pass. |
| Explicit eager text-attention boundaries | Retained; independent BF16 formulas and matched upstream backend checks. Oracle metadata now records the actual nested implementations. |
| Production route cleanup | Retained; removes six environment switches, unused library attention and scratch; BLAS execution errors now fail the request. |
| Finish normalization within one wave | Retained; fewer barriers with the same sum tree and unchanged logits/tokens. No separate request-throughput gain claimed. |
| Native BF16 convolutions | Retained; LDS im2col and lossless weight packing replace MIOpen. Preserve the teacher's rotated K accumulation and BF16 rounding; exact raw outputs, unchanged encoder errors, 8.2% faster encoder. |
| Continuous batched decode and live transcription | Retained; zero-spill `B=1..8` batched decode GEMV and attention, KV slots grown on demand and freed on idle, self-batched pieces of one recording (1.65x-2.5x on 100-200 s), 1.68x-2.98x concurrent HTTP at C=2..8, and native live transcription. Transcripts equal main's. |
| Packed multi-slot prefill | Rejected; one prefill over several prompts changes the GEMM shapes, so a piece's text depended on its batch peers (a long recording's third piece flipped one token). It was 5.6% and 10% faster at C=4 and C=8. |
| Opt-in GPU text-decoder quantization (`--quant q8_0` / `q4_q8` / `q4_1`) | Retained as opt-in (`--quant bf16` remains default and untouched); on-device split-scale `Q8_0` and `Q4_1` quantization with 2-row/wave 8-wave/block LDS-staged decode GEMV, fused quantized SwiGLU, `B=1..8` bit-exact parity, and BF16 `weight_regions` freed (-1.50 to -2.20 GiB GTT). |
| Fused split-scale W4A16/W8A16 BF16-WMMA prefill and paired SwiGLU | Retained for quantized modes; replaces per-layer BF16 scratch dequantization + `hipBLASLt` + `TextSwiGLUKernel` with zero-spill swizzled `v_wmma_f32_16x16x16_bf16` kernels (`BN=32` / `BN=64`) and lazy scratch fallback. Cuts `q4_1` text prefill matmul+SwiGLU from 74.5 ms to 29.8 ms (2.50x), 10 s single-request latency to 268.0 ms (2.24x vs BF16), `--live` `Finish` to 109.2 ms, and `C=8` bursts from 1,491 ms (`bf16`) to 1,154–1,171 ms with unchanged transcripts. |

Next: cold-weight GEMM plan selection, launch overhead and long-form quality.
Exact BF16 remains the default; `--quant` modes are opt-in and trade small
4-bit rounding drift (`q4_q8`/`q4_1`) for lower latency and memory.
