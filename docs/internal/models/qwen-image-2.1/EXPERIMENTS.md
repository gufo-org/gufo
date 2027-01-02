# Qwen-Image-2.1 experiments

| Approach | Status |
| --- | --- |
| Native 64-channel output projection | Retained; removes a BLAS-dependent rounding difference without narrowing precision. FP64 checks and 40-step generation/edit comparisons improve; generation is byte-identical across ROCm 7.2.3/10.1. [Migration evidence](ROCM.md). |
| Cache timestep-zero text/reference K/V | Retained; matched-input blocks and full edit trajectories pass. |
| Fused QK, online softmax and FP32 value product | Replaced by the packed attention below; 128 queries per block, bounded LDS, no quadratic allocation or probability narrowing. |
| Packed attention: one wave per 16 queries, both products with WMMA | Retained for the transformer and both prompt encoders. Projections write the kernel's query, key and value blocks directly, so that no pass transposes heads or stages operands in LDS. QK reads BF16 and accumulates FP32; scores, softmax and sums stay FP32; PV rounds each probability to FP16 (11 significant bits, of which the BF16 output keeps 8) and accumulates FP32. The waves of a group stay in step, so that they share the key and value blocks they read. Not byte-identical to its predecessor; see [quality](QUALITY.md#packed-attention). |
| Clear the values of hidden keys before PV | Retained; the matrix instructions sum eight products at a time and round by the zero ones, too. Without it, the end of a reference image changed in the last bit with the text behind it, and an edit with the prompt served before. |
| Separate causal prefix from fully visible image queries | Retained; avoids mask work on image rows. |
| Two-way QK unrolling, selective ILP scheduling and unrolled value halves of fused attention | Removed with that kernel. |
| Condition rows in their own pass ahead of the first step | Retained for every request, not only for large ones; their K/V go straight into the packed caches, and the output layer reads target rows only. While the weights still arrive, the first step fills the caches block by block instead, as a pass of its own would wait for all of them. |
| Keep the last request's conditioning | Retained. A request that starts with the same encoder tokens and reference images continues after them: vision features, encoder K/V and transformer K/V of the shared rows stay in place, in whole blocks of 16 rows. Byte-identical images. Counts against the 8 GiB scratch bound and leaves when memory is short and after a failure; an adapter switch drops only the transformer K/V. |
| Keep the text encoder for edits with several references | Retained while the GPU, and host RAM on Linux or the commit limit on Windows, have 8 GiB beyond the request's estimate; it left before every such edit and was loaded again. Without the commit limit in that check, ten references brought the free commit from 22.3 down to 0.1 GiB. |
| Projection passes of 2,048 rows | Retained; the activations of a pass stay in the 32 MiB system cache while its workgroups walk the weights. Exact output. |
| Packed BF16 projections with direct WMMA loads | Retained; FP32 accumulation, exact byte permutation, no duplicate persistent weights. The waves of a group synchronize every 8 steps and load the weights ahead of their use, so that fewer cache lines are read twice: 1-12% less time per projection. |
| Fuse gate/up projections, SiLU and the following projection's input packing | Retained; preserves each BF16 boundary; operator and independent model checks pass. |
| Branchless BF16 conversion and native exponential for BF16 SiLU | Retained; conversion boundary tests and all 65,536 BF16 activation inputs match. |
| Precompute timestep modulation; fuse normalization/modulation and RMSNorm/RoPE | Retained; original reduction order and BF16 boundaries. |
| Fuse the gated residual with the normalization and modulation behind it | Retained; one read of the activations instead of two. Exact output. |
| One wave per short normalization row; fuse VAE normalization/SiLU | Retained; exact model tensors. |
| Native 3×3 convolution with packed weights and implicit im2col | Retained; original channel/tap order, BF16 product before bias. |
| Convolutions read zero-bordered image blocks of 8 channels in place | Retained; replaces the staged input windows. One pass packs, normalizes and activates; the convolution adds bias and residual, and samples up or down by addressing. A wave computes 32 pixels of two image rows, which share two of their three input rows, and the packing pass indexes its registers instead of being unrolled past the 32 KiB instruction cache. Exact output. |
| Vectorized projection input copies | Retained; exact aligned/ragged layouts. |
| Bound unused GPU scratch to 8 GiB; reclaim it on allocation failure | Retained; live state remains intact across request-size changes. |
| Wait for the GPU on a host callback | Retained; `hipStreamSynchronize` spins a CPU core on Windows, whose power the GPU shares. `hipEventBlockingSync` spins as well. |
| Run the model while later weights stream in | Retained; the files of a request arrive in the order of use, four batches of 128 MiB ahead of the GPU, and each block waits only for its own weights. Same files, bytes and images. |
| Leave the token embedding in its file | Retained; a prompt needs a few of its rows. 1.2 GiB less to read at the first request and to hold afterwards. |
| Load the tables and kernels of both BLAS libraries with the model | Retained; 0.4 s less for the first request, for 0.2 s of loading. hipBLASLt reads its tables on a second thread, which launches nothing. |
| Keep the GPU awake for ten minutes after a request on Windows | Retained; a four-byte copy every 150 ms. Otherwise the driver puts a Radeon 8060S into a deep sleep 0.2-1 s after its last work, and a request that arrives then waits up to 0.5 s for its first kernel: 512×512 Turbo after a pause of 0.4 / 0.6 / 0.8 / 1 / 3 s takes 3.10-3.12 s instead of 3.43 / 3.24 / 3.53 / 3.31 / 3.15 s. |
| Rebuild weights for other adapters while the model runs | Retained; the weights of a switch stream like those of the first request, instead of all before the prompt. Merging takes 2M values at a time, whose FP32 copy stays in the cache: 0.75 instead of 1.4 s for rank 32 over all blocks. Exact weights. |
| Resize references by rows on all cores, in 32-bit sums | Retained; exact pixels. |
| Encode PNG once with low compression and adaptive filters | Retained; exact RGBA pixels; trades larger responses for lower CPU latency. All cores filter and deflate bands of 256 KiB, whose streams are joined: 7-8 instead of 31-42 ms for 1024×1024, 0.1% larger. |
| Matrix PV with exact probability decomposition | Rejected; slower than FP32 value accumulation in the earlier fused kernel. |
| Attention bank swizzles, register softmax state and narrower barriers | Rejected; no useful standalone improvement. |
| Projection workgroup swizzles, larger tiles, LDS staging, raw-buffer loads, stride padding and alternate weight layouts | Rejected; no worthwhile gain over direct packed operands. Tiles of 5×4 registers, larger groups, CU mode and pacing neighboring groups are slower, too. |
| Softmax and value products of attention in separate waves, joined through LDS | Rejected; byte-identical, 4-7% slower. |
| Vision-encoder products in kernels of our own | Not used; 40 ms of an 18 s edit with a new reference. hipBLASLt adds the products in an order that depends on the shape, so that images would change. |
| Larger convolution chunks or hipBLASLt workspace | Rejected; no useful end-to-end gain. |
| Strassen products, always-on step caching, INT8 projections | Not used by default; they change results beyond rounding. INT8 matrix instructions are 6% faster than BF16 at sustained power, and one Strassen-Winograd level gains nothing after its additions. |
| Opt-in First-Block Cache (`--cache-threshold`, `--cache-max-skips`) | Retained as opt-in (default `0`, disabled). Runs block 0 on intermediate steps and skips blocks 1–31 when the relative L1 change in block 0's residual stays below threshold, reusing the cached residual of blocks 1–31 with separate per-branch state for CFG. Default `0` executes no extra GPU work and stays byte-identical; `--cache-threshold=0.05` gives ~1.4× speedup (PSNR 25.8–51.7 dB, SSIM 0.981–0.997) and `0.08` gives ~2.0–2.2× speedup on 40-step base with zero extra GPU memory. See [benchmarks](BENCHMARKS.md#first-block-cache) and [quality](QUALITY.md#first-block-cache). |
| Winograd convolutions in the VAE decoder | Not used; lossy, for at most 0.2 s of a 13.3 s image. |
| Projections on the NPU next to the GPU | Not used; its block floating point loses about 1% per product, and native BF16 there would add at most 3%. |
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
