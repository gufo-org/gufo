# MiniMax H3 experiments

| Experiment | Decision / qualification |
| --- | --- |
| ROCm 10.1 BLAS plan fallback and explicit RoPE FMA operands | Retained; the fallback must pass the existing byte-repeat check. Preserves 7.2.3 block outputs and restores exact cross-compiler full-resolution block output. [Bounded migration checks and limits](ROCM.md). |
| Device-resident block chaining | Retained; independent complete-forward oracle. |
| Fused QKV RMSNorm/RoPE | Retained; original FP32 reduction/FMA order, byte-exact full-resolution block, unchanged teacher gates. |
| Streamed prompt/AdaLN weights | Retained; bounded staging and zero-swap checks. Every weight, including those of the vision tower and the VAEs, now goes through the shared parallel uploader, which keeps reading while earlier tensors are packed or used. |
| Keep weights and conditioning between jobs | Retained; the server keeps the transformer, the AdaLN projections of one schedule, the video decoder and the last prompt's conditioning. Each part is used only with the inputs it was computed from, so a job is byte-identical to the first one of a fresh server. Weights leave, the decoder first, when a phase would not fit with 4 GiB to spare, and everything leaves after a failure. |
| Load the video decoder while denoising | Retained; only if it fits next to the transformer, otherwise it loads afterwards. |
| Load keyframe encoder weights once | Retained; the vision tower and the VisualVAE encoder read their weights again for every keyframe before. |
| F32 convolution GEMMs | Retained; VisualVAE/AudioVAE teacher metrics. |
| Native BF16 attention | Retained; 32-key WMMA tiles at every row count, register-held probabilities and branchless BF16 rounding. Independent FP64 and real-weight teacher checks; removes Triton/AOTriton and CK dependencies. |
| Separate 128-key kernel below 4,097 rows | Replaced by the 32-key kernel; it reproduced the CK softmax. |
| Stream attention operands through registers | Retained; replaces the K/V tiles shared in LDS. The projections write queries, keys and values as WMMA fragments, and each of eight waves loads them eight products ahead. |
| Pack long-attention values once; share K/V LDS | Replaced by the row above. |
| Softmax base that moves only near overflow | Retained; a tile no longer searches its maximum. The base changes when the weights would add up to 2^64, and the same BF16 weights that multiply the values are summed by dot products. −20% at 1,872 rows, −7% at 9,892 and 37,716. Attention error against FP64 grows by at most 1.7% of itself: [comparison](QUALITY.md#native-projections-and-attention). |
| Attention scores that need no arithmetic | Retained; the projection multiplies keys by log2(e)/√128 before their only rounding, the scores accumulate on top of the softmax base, and values are stored so that a wave exchanges its weights without selects. The waves of a group start each tile together. −3% at 528 and 1,872 rows, −4% at 9,892, −5% at 37,716. Error against FP64 over 17 dumped layers: 0.00172 before and after. |
| FP16 softmax weights and values | Rejected; more accurate, but FP16 products draw more power than BF16 ones and lower the clock: 1%. |
| Attention that skips tiles without weight | Rejected; at most 14% of the tiles at 1,872 rows and 7% at 9,892. |
| Attention groups of 4 or 10 waves, or loading only the rows a product reads | Rejected; more waves per SIMD thrash the caches, and masked loads gain nothing even without branches: the products already run at the power limit, and loads that always hit the first cache gain 1%. |
| Softmax weights truncated to BF16, or summed before rounding | Rejected; truncation doubles the attention error and unrounded sums raise it too. |
| Skip the correction of an unchanged softmax base, exact output | Rejected; 2% instead of 7%. |
| Native full-resolution attention-output and FFN-down projections | Retained; WMMA tiles with operand prefetch and paired-lane vector stores. Same FP32 accumulation/BF16 outputs; packed weights replace originals. |
| Fuse FFN gate/up, SwiGLU and packed output | Retained; both projections still round to BF16 before the activation. Exact full-size controls and complete 50-block outputs; eliminates the gate/up tensor and saves 516 MiB. Paired lanes combine output into vector stores. |
| Fuse QKV projection/norm/RoPE and attention output packing | Retained; avoids full QKV/V intermediates and attention repacking. Same BF16 projection boundary, norm reduction and paired RoPE expressions; block/complete-forward replay is byte-exact. |
| Fuse attention/MLP AdaLN with RMSNorm and input packing | Retained; same normalization/modulation arithmetic, byte-exact controls. A group normalizes sixteen rows and modulates them while they are cached: 4.5 ms instead of 6.6 at 37,739 rows. Four groups per WGP; more of them push the rows out of the cache. Diagnostic readback preserves row-major layout. |
| Reuse dead activations and remove denoiser copies | Retained; one in-place trunk buffer, final normalization writes widened BF16 directly to F32 projection scratch. Deletes six staging tensors and redundant row maps. |
| Remove unused BLAS handles | Retained; transformer blocks need none. The text refiner and the scalar reference attention keep theirs. |
| Native projections at every row count | Retained; replaces rocBLAS below 4,097 rows. Unfused projections, other tile orders and smaller tiles had lost to rocBLAS; fused ones whose waves refill each operand register right after its last use win. The FP32 accumulation order differs from the short rocBLAS kernels, so 1,872-row outputs change in the last bit: [teacher comparison](QUALITY.md#native-projections-and-attention). The projections of longer blocks stay byte-exact. |
| 16-wave attention | Rejected; lost to eight. |
| Projection passes of a few thousand rows | Retained; the activations of a pass stay in the 32 MiB system cache while its workgroups walk the weights. Exact output. Passes of 8 to 32 MiB are equally fast. |
| One dispatch per projection, rows padded to 64 | Retained; replaces separate whole and tail tiles, whose tails left most of the GPU idle. Sequences below 2,560 rows run groups of one wave of rows, longer ones two. Same outputs: −17% per block at 528 rows, −2% at 1,872. |
| Projection waves in step | Retained; a barrier every eight blocks keeps the waves that share operands together, so each fragment is read from memory once. Exact output: down −10/−14%, output −4/−5%, up −6/−4%, QKV −2% at 9,892/37,716 rows. Intervals of 1 to 16 blocks are within 3%. The VisualVAE projections keep their waves free: a barrier costs them 10 to 30% per block. |
| Projection operands stored contiguously per group, or another order of the waves in a group | Rejected; no change, so neither the TLB nor the wave placement is the limit. |
| Tail waves with fewer row tiles, or tiles shared evenly between waves | Rejected; exact, but not faster than multiplying up to 63 rows of padding. |
| Projection weights loaded two blocks ahead | Rejected; −5% for the down projection at 37,716 rows only, 0.4% of a block, and QKV spills. |
| Per-tile V transpose / normalized-pair shuffles / extra softmax shortcuts | Rejected: transpose and shortcuts did not improve speed; pair shuffles changed BF16 rounding. |
| Wider attention tiles / 6 or 12 waves / query LDS / K/V prefetch | Rejected; register and scheduling controls did not beat eight waves. Twelve waves spilled; wider softmax tiles also change rounding. Direct buffer-to-LDS did not lower on the pinned gfx1151 compiler. |
| Projections that add the gated residual | Retained for the attention output and the down projection; the branch no longer goes through memory. −2.4 ms each at 37,739 rows, two dispatches fewer, and no buffer for the branch: 387 MiB less scratch at 37,716 rows. Exact output. An earlier version, before the current projections, was slower. |
| Alternate up wave layout | Rejected; exact but slower. |
| Alternate fused FFN tile groups and paired weight layout | Rejected; no additional useful gain over the retained tile/vector stores. |
| Extra BF16 probability refinement on short attention | Rejected; improved one-block teacher error but worsened complete-forward error. |
| VisualVAE wave-local LayerNorm / selected-frame pruning | Retained; same decoder context and selected-frame teacher. |
| Native FP32 VisualVAE projections and attention | Retained; rows packed by 16 and weights by 128 columns, so that one operand of every multiply-add sits in scalar registers. Normalized queries and keys bound the scores, so the softmax needs no running maximum. Replaces rocBLAS and its transposes; decoded frames differ by at most one level of 255, PSNR at least 90.6 dB. |
| Sleep instead of spin while the GPU works | Rejected; block time changed by less than 0.5%, also with all CPU cores loaded. |
| Matrix operands in separate register banks | Retained; a WMMA instruction whose operands start in the same bank (register number modulo four) issues up to 16% slower, and the compiler put two or all three in one. Fixed registers for every product: attention −2%, projections −2 to −3%. Exact output. |
| Pairs of attention waves that split the channels of the values | Retained; every fragment of the values takes part in two products, a quarter fewer loads. The pair exchanges its weights through LDS once per tile, with a barrier that leaves the first-level cache alone: `__syncthreads` would invalidate it, which cost a first version its whole gain. Exact output. |
| Higher wave priority before a barrier | Retained; late waves no longer queue behind the 33-clock products of other groups. Without it the paired attention is 2.5% slower; projections −1 to −2%. Exact output. |
| Own weights before the partner's | Retained; a wave runs the eight products that need only its own weights before it waits for its partner. Attention −0.5%. Exact output. |
| Softmax base in registers of its own | Retained; the first score product adds to eight copies of the base, so the scores need no moves. Attention −1.3%. Exact output. |
| The five retained rows above together, with the fused residual and AdaLN | Block −7% at 37,716 rows, −8% at 7,136 and −5% at 1,872. A pass of all 50 blocks at 37,716 rows takes 74.3 s instead of 79.4, the mean of two runs in both orders, with the same velocity bytes. |
| Splitting the channels of the keys too | Rejected; as fast, but the partial scores need a second barrier and their sums round in another order. |
| The same with one barrier for both exchanges, or partners that poll for each other's weights | Rejected; 4% and 5 to 6% slower. |
| The same with 64-key tiles, or 4, 6, 10, 12 or 16 waves | Rejected; 2 to 25% slower. |
| Other shapes of the projection groups, static group priorities, a barrier every 4 or 16 blocks | Rejected; within 1% or slower. |
| Strassen–Winograd projections with FP16 sums | Rejected before any kernel; one level would save an estimated 3% of a block and is more accurate than BF16 products on most rows, but a row paired with an outlier activation reached a relative error of 0.15. |
| Gate and AdaLN in windows of 1,024 rows | Rejected; exact, 0.1% of a block. |
| Skipping attention tiles with negligible weights | Rejected; tiles that together hold less than 2^-20 of the weight are 0.1 to 3.5% of all, also with the tokens grouped in space-time blocks. Only the last block has more, 25 to 30%. |
| Prefetching projection weights by one register | Rejected; exact, 2 to 5% slower. |
| Small passes on a second queue | Rejected; 0.4% of a block, and it would prevent the reuse of dead activations. |
| Part of the products on the CPU | Rejected; two to six cores of AVX-512 BF16 add at most 0.7%, eight or more slow the block by 18%, since both share one power budget. |
| Operand order and signs that need less power | Rejected; at most 2% less power for real activations. |
| Direct mapped reused DiT weights | Rejected: slower resident execution. |
| Alternate softmax reductions | Rejected: quality failures. |
| Fast/aggressive thinning and velocity reuse | Explicit approximate presets; complete delivery-quality comparison remains TODO. |
| Native attention for the vision tower and the text encoder | Retained; both run the transformer's attention kernel, the text one with a causal mask and shared keys. Their keys are rounded once, before the scale, because a second rounding moved them away from the FP32 teacher. The tower takes 10.0 s instead of 80.4 for a 3584×2048 image, the layers of the encoder 3.0 s instead of 26.3 for 1,456 tokens of text and 2.0 instead of 5.4 for 919. |
| Native attention for the text refiner | Retained for prompts with references or above 4,096 tokens: 0.9 s instead of 25.8 for 8,257 tokens, at the same distance from FP32. The kernel that scores a row in shared memory ends at 16,384 rows. Other prompts keep it and their output. |
| Native FP32 convolutions for the VisualVAE encoder | Retained; the multiply-adds of the decoder's projections, Winograd F(4×4, 3×3) for every residual convolution, and normalization, SiLU, residual and statistics fused into them. A 17-frame 256×256 tile takes 356 ms, PyTorch 950; a keyframe tile keeps its distance to the teacher. |
| Convolution products as split FP16 matrices | Rejected before any kernel; an FP32 product needs three matrix instructions, at best 18 TFLOPS against 24 for multiply-adds. |
| Two chunks of a convolution in flight | Retained; the products of one chunk run beside the transforms of its neighbors, in launches without a barrier between them. −1% with the retained scratch; 9% slower with 24 MiB, where each launch was too small. |
| Scratch larger than the last-level cache | Retained; 96 MiB is 10% faster than 24 MiB, since each launch has more waves; 192 MiB is 1% slower again. |
| Padding between transformed matrices | Retained; without 64 spare elements all 36 matrices compete for the same cache sets: 9% slower. |
| Transforms that issue all loads first | Retained; the input transform waited for one row of pixels after the other. −30 to −40% of its time. |
| Four operand slots per multiply-add wave | Retained; three terms load while one multiplies. In a loop on its own, 7 to 60% more throughput the fewer waves run; the VisualVAE decoder gains 3.5% with the same digits. The convolution first spilled 109 scalar registers and got slower; it now reads its arguments again after the loop. |
| Convolution waves in step | Rejected; a barrier every 16 terms gained 3% with two operand slots but makes four of them spill. |

Run the smallest [independent oracle](QUALITY.md) covering a change.
A recognizable frame/playable MP4 is insufficient. Full schedule and perceptual
studies require separate qualification; no full video is needed for docs cleanup.
