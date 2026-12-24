# Qwen-Image-2.1 experiments

| Approach | Status |
| --- | --- |
| Native 64-channel output projection | Retained; removes a BLAS-dependent rounding difference without narrowing precision. FP64 checks and 40-step generation/edit comparisons improve; generation is byte-identical across ROCm 7.2.3/10.1. [Migration evidence](ROCM.md). |
| Cache timestep-zero text/reference K/V | Retained; matched-input blocks and full edit trajectories pass. |
| Fused QK, online softmax and FP32 value product | Replaced by the packed attention below; 128 queries per block, bounded LDS, no quadratic allocation or probability narrowing. |
| Packed attention: one wave per 16 queries, both products with WMMA | Retained for the transformer and both prompt encoders. Projections write the kernel's query, key and value blocks directly, so that no pass transposes heads or stages operands in LDS. QK reads BF16 and accumulates FP32; scores, softmax and sums stay FP32; PV rounds each probability to FP16 (11 significant bits, of which the BF16 output keeps 8) and accumulates FP32. Not byte-identical to its predecessor; see [quality](QUALITY.md#packed-attention). |
| Clear the values of hidden keys before PV | Retained; the matrix instructions sum eight products at a time and round by the zero ones, too. Without it, the end of a reference image changed in the last bit with the text behind it, and an edit with the prompt served before. |
| Separate causal prefix from fully visible image queries | Retained; avoids mask work on image rows. |
| Two-way QK unrolling, selective ILP scheduling and unrolled value halves of fused attention | Removed with that kernel. |
| Condition rows in their own pass ahead of the first step | Retained for every request, not only for large ones; their K/V go straight into the packed caches, and the output layer reads target rows only. |
| Keep the last request's conditioning | Retained. A request that starts with the same encoder tokens and reference images continues after them: vision features, encoder K/V and transformer K/V of the shared rows stay in place, in whole blocks of 16 rows. Byte-identical images. Counts against the 8 GiB scratch bound and leaves when memory is short, after a failure and on an adapter switch. |
| Keep the text encoder for edits with several references | Retained while the GPU, and host RAM on Linux or the commit limit on Windows, have 8 GiB beyond the request's estimate; it left before every such edit and was loaded again. Without the commit limit in that check, ten references brought the free commit from 22.3 down to 0.1 GiB. |
| Projection passes of 2,048 rows | Retained; the activations of a pass stay in the 32 MiB system cache while its workgroups walk the weights. Exact output. |
| Packed BF16 projections with direct WMMA loads | Retained; FP32 accumulation, exact byte permutation, no duplicate persistent weights. |
| Fuse gate/up projections, SiLU and the following projection's input packing | Retained; preserves each BF16 boundary; operator and independent model checks pass. |
| Branchless BF16 conversion and native exponential for BF16 SiLU | Retained; conversion boundary tests and all 65,536 BF16 activation inputs match. |
| Precompute timestep modulation; fuse normalization/modulation and RMSNorm/RoPE | Retained; original reduction order and BF16 boundaries. |
| One wave per short normalization row; fuse VAE normalization/SiLU | Retained; exact model tensors. |
| Native 3×3 convolution with packed weights and implicit im2col | Retained; original channel/tap order, BF16 product before bias. |
| Convolutions read zero-bordered image blocks of 8 channels in place | Retained; replaces the staged input windows. One pass packs, normalizes and activates; the convolution adds bias and residual, and samples up or down by addressing. Exact output. |
| Vectorized projection input copies | Retained; exact aligned/ragged layouts. |
| Bound unused GPU scratch to 8 GiB; reclaim it on allocation failure | Retained; live state remains intact across request-size changes. |
| Wait for the GPU on a host callback | Retained; `hipStreamSynchronize` spins a CPU core on Windows, whose power the GPU shares. `hipEventBlockingSync` spins as well. |
| Pack one batch of weights while later ones stream in | Retained; first request, same files and bytes. |
| Resize references by rows on all cores, in 32-bit sums | Retained; exact pixels. |
| Encode PNG once with low compression and adaptive filters | Retained; exact RGBA pixels; trades larger responses for lower CPU latency. |
| Matrix PV with exact probability decomposition | Rejected; slower than FP32 value accumulation in the earlier fused kernel. |
| Attention bank swizzles, register softmax state and narrower barriers | Rejected; no useful standalone improvement. |
| Projection workgroup swizzles, larger tiles, LDS staging, raw-buffer loads, stride padding and alternate weight layouts | Rejected; no worthwhile gain over direct packed operands. |
| Larger convolution chunks or hipBLASLt workspace | Rejected; no useful end-to-end gain. |
| Strassen products, step caching, INT8 projections | Not used; they change results beyond rounding. |
| 2× upsampling as one convolution with summed FP16 weights | Rejected; lossy, for 65 ms per 1024×1024 image. |
| SiLU lookup table, refined reciprocal and alternate exact BF16 conversion | Rejected; no speed gain in the complete feed-forward kernel. |
| Fuse projection output with residual modulation, or query/key projections with RMSNorm/RoPE | Rejected; exact output, at most 0.3% faster over HTTP. |

The official prompt encoder uses pre-final-RMSNorm text features, omits its
vocabulary head and uses the VAE's first-frame path. These are model contracts,
not quality/speed tradeoffs. No steps, conditioning images or trained weights
were removed. Concurrent GPU batching remains future work.

Use `tools/prof/prof.py` with `--stages qwen-image`. The maintained
`tools/models/qwen_image_21/qwen_image_gemm_bench.hip` rotates weights beyond
cache capacity and checks sampled FP64 dot products. Keep transient profiles,
failed microbenchmarks and tensor dumps outside Git; qualification is in
[QUALITY.md](QUALITY.md).
