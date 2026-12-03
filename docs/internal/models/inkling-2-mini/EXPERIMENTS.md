# Inkling 2 Mini experiments

Rejected or neutral changes, measured November 22–29, 2026 on Strix Halo
against the build they modified. Every variant is exact unless noted. Kept
changes are in Git history; current speeds are in [benchmarks](BENCHMARKS.md).

## Prefill

| Variant | Result |
| --- | --- |
| 128-token tiles in the 4-wave dense GEMM, or from 64-token ubatches | slower (occupancy; pp64/pp128 −7%); 128-token tiles kept from 256 tokens |
| MoE gate/up: double-buffered or prefetched weight tiles, register rings, 8 waves per SIMD, 256-token items, padding tiles computed | 2 to 30% slower or unchanged: the WMMA + LDS loop is the bound (5.4 ms of 6.0 with loads removed) |
| VGPR caps, straight-line WMMA bodies, 16×128 tiles per wave | equal or slower except where kept (down and K = 2304 dense) |
| Five attention projections, or q and gate, in one launch | pp2048 equal or −0.8% with 128-token tiles; with the 256-token tiles (Dec 3) +0.3 to 0.6%, kept |
| Controller gate kernels with other tiles, float4 LDS or register prefetch | slower: `k_gate_p64` already moves its bytes at the DRAM ceiling |
| Attention-residual mix from one row read, or later query tiles first | slower (fewer active waves) |
| Prefill attention with register-prefetched K/V tiles | spills; pp32768 −5% |
| 32-query attention blocks | pp32768 −11% |
| 128-query blocks on window visits too | equal within noise |
| Accumulator rescale skipped in window and near attention steps too, as in the far tiles | equal within noise |
| Message mixes as their own side-stream launch | pp512 −1.5%; folded into the message mix from 1,024-token ubatches |
| Router and controller gates with smaller token tiles, or blocks reordered so jobs sharing x run together (Nov 25) | equal or up to 2.5× slower: the gates are LDS-bandwidth bound, not DRAM or occupancy bound |
| Gate GEMMs with wave-uniform scalar weights, one token per lane (Nov 25) | 2 to 10× slower |
| Controller apply + norm below 512-token ubatches (Nov 25) | pp64 −1%: too few blocks; the separate kernels are kept there |
| MoE items of ≤64 tokens in a lean kernel beside the full items (Nov 25) | gate/up −2.4% only: small items are bound by their expert weight reads and barely overlap |
| MoE gate/up with activations staged in LDS, a two-deep weight prefetch, or 4 waves of 32 tokens × 128 rows (Nov 25) | full items up to +2.6%, overall 2 to 19% slower |
| MoE gate/up with each wave dequantising its own weight tile in registers, no LDS or barriers (Nov 26) | 15 to 23 TFLOPS against 29: the wave then loads four times the activation tiles per WMMA, and the weight rows no longer arrive ahead of their use |
| MoE gate/up waves of 64 tokens × 64 rows, or 64 tokens × 32 rows (Nov 26) | 64 × 64 fills all 256 VGPRs (full items 32.8 TFLOPS against 35.6); 64 × 32 doubles the activation loads (29.2) |
| MoE gate/up with 32-k LDS slabs (10 KiB per block), another LDS row stride, activations loaded per 16 k, or the `iterative-ilp`, `max-ilp` and `iterative-minreg` schedulers (Nov 26) | 3 to 9% slower or equal; a 64-element row stride (no padding) is 2.4 times slower |
| Expert items of at most 16 tokens in a kernel of their own, with or without LDS (Nov 26) | equal to 27% slower: an item's cost is its 18 LDS loads of the expert's weights, whatever its tokens |
| Use 128-query `attn_prefill_db<8, 32>` on global visits from `pos0 == 0` when `n >= 1024` (Nov 27) | Rejected: neutral within noise (2048: 2318 vs 2319 tok/s, 16K: 2254 vs 2259 tok/s) |

| Short ubatches: 32-token dense GEMM tiles up to 32 tokens, gate tiles with 64 or 128 k per barrier, or 64-thread MoE blocks for 32-token items (Nov 27) | within 1%: the dense and MoE kernels follow their weight reads, the gate tiles their LDS loads per product |
| MoE items of 64 tokens below 512-token ubatches, or 128-token items from 64, 128 or 256 tokens (Nov 27) | 64-token items 12 to 30% slower (64 to 448 tokens); 128-token items 7 to 12% slower below 512 tokens |
| Padding tiles of `k_gemm4` skipped by checks inside its product loop (Nov 27) | 16 tokens 82 → 88 ms, 64 tokens 126 → 138 ms: the checks break the straight-line body; a separate body for waves that hold only padding is kept (1 to 2% faster) |
| Short ubatches at 32K: attention blocks of one or two query tiles, or one head per block (Nov 27) | 16 tokens 111 → 138 ms (one tile or one head), 118 ms (two tiles); 256 tokens 243 → 368 ms: fewer threads move each K/V tile |
| Attention K/V rows touched 2 to 16 tiles ahead on short ubatches at 32K (Nov 27) | 16 tokens −2%, 256 tokens 243 → 270 ms |
| Interior attention steps (all 16 keys inside every row's band) as a second straight-line body without masks (Dec 2) | pp2048 to pp32768 −2 to −3%: the duplicated step body costs more than the masks |
| MoE tail with 32, 64 or 128 tokens per block, or 4 channels per thread with 16-byte loads (Dec 2) | equal: the 3-token halo comes from L2 and the tail already reads at ~210 GB/s |
| Lazy running maximum in prefill attention (rescale only when a score exceeds it by 5.5; not exact) (Dec 2) | equal on the attention replay at 4K to 60K: the far tiles already skip idle rescales |
| 256-token MoE gate/up with non-temporal weight loads, or outputs through LDS as 16-byte row stores (Dec 2) | 10% and 9% slower on the replay at 4,096 tokens |
| 256-token MoE gate/up with expert remainders of ≤128 tokens in the 128-token kernel (Dec 2) | equal within noise |
| 256-token tiles from 256-token ubatches (Dec 2) | pp256 −3%; kept from 512 tokens |
| WMMA controller and router gates (F16 hi + lo activations) without fusing the apply (Dec 2) | equal: the gates read their F32 rows at 110 to 140 GB/s either way |
| Fused controller with coalesced row loads staged through LDS for the gate (Dec 2) | 1 to 3% slower than per-lane fragment loads |
| Router from h's F16 copy (k_skinny16; Dec 2) | router 0.41 → 0.13 ms, pp +0.7%, but mean KL against the CPU reference 1.573e-3 → 1.625e-3 and 11 fewer top-1 tokens of 9,300 |
| Window attention: skip the accumulator rescale on steps where no row's maximum grows (exact; Dec 2) | equal; without the relative bias at all the kernel is only 10% faster |
| F16 copies of the finished attention-residual blocks for the mixes (not exact; Dec 3) | first build 4.5 to 6% slower: the mixes chose F16 or F32 per element, so both loads were issued (mix 0.89 → 1.81 ms). With the choice per state it is kept: +1.1 to 2% |
| Fused controller holding its 72 outputs per lane in registers instead of a second sweep (Dec 3) | spills; pp −4% |
| Fused controller with 32 or 64 tokens per block (exact; Dec 3) | 32 tokens 2.35 ms against 2.28 for three jobs at 4,096 tokens once spill-free: the weight re-reads from L2 are not its bound |
| Attention: the QK chains of a tile's two 16-key steps interleaved (exact; Dec 3) | deep global replay +2 to 5% in one build and equal in another, window −3%: code layout noise |
| 256-token MoE gate/up with double-buffered 32-k LDS steps (one barrier each, 1- or 2-step prefetch), or activations from L2 into the fragments beside double-buffered weights (three blocks per WGP; Dec 3) | 5 to 10% slower. On the replay the WMMAs alone take 7.9 ms, the staging alone 4.5 ms, both 9.3 ms |
| 256-token MoE gate/up with 32-k single-buffered LDS steps (30 KiB, four blocks per WGP; Dec 3) | 10.4 / 10.6 ms against 9.3 at 4 / 6 waves per EU; 8 waves per EU spills |
| MoE gate/up outputs written to a 4 KiB region (ablation; Dec 3) | 9.36 against 9.32 ms: the epilogue stores cost nothing |
| Prefill attention output staged per wave through LDS (16 dims at a time) and stored as row segments (Dec 3) | window visit 4.2 → 4.0 ms but depth 0 2.8 → 3.2 ms; the half-wave exchange (8 consecutive dims per lane, no LDS) is kept: window 4.2 → 3.1 ms |
| Attention gate rows touched at kernel start so the epilogue finds them in cache, or the touches spread over the tile loads (Dec 3) | at start: window −9% with the scalar epilogue, −1 to 3% and depth 0 +2% with the vector one; spread: slower |
| Sigmoid attention gate written as F16 by its projection (not exact; Dec 3) | window visit 3.54 against 3.70 ms (both with the start touch, scalar epilogue); not built: the gate has four producer paths |
| Global attention: V staging on the threads without K rows, half the K or V fragment loads, half the WMMAs, or no exps (ablations; Dec 3) | within ±3%, fewer WMMAs slower: global visits are bound by neither LDS bandwidth nor issue. Far-tile QK interleave again: ±2% |
| Router on BF16 WMMA, each activation as three BF16 parts (exact products, F32 accumulation in another order; Dec 3) | 0.38 → 0.27 ms at 4,096 tokens, error against F64 6.4e-6 (F32 kernel 6.3e-6), but routing flips: KL +4.4e-5 ± 3.8e-5, top-1 −10 tokens |
| Query head prologue (`k_qr_prep`'s arithmetic, bit-identical) in the merged projection launch's epilogue, 64 tokens at a time through LDS (Dec 3) | `k_g256m` 3.96 → 4.41 ms against the 0.37 ms prologue it replaces (at the 256-VGPR cap the epilogue spills); pp −0.6% |
| High wave priority around the staging of the 128-token GEMMs, the attention tile stores, or the activation and weight loads instead of the LDS stores (Dec 3; kept for the 256-token GEMMs' LDS stores) | 128-token tiles and attention within noise; loads at high priority 1% slower |
| 256-token gate/up double-buffered at 32-k steps with the staging at high priority (Dec 3) | 11.2 / 10.5 ms against 9.0 (NVFP4 / Q8) |
| 128-token MoE tiles up to 2,048 or 4,096 tokens (Dec 3) | pp1024 −4.5%, pp2048 equal at the 2,048 threshold, −6% at 4,096: the 256-token tiles win even on ~64-token items |
| 256-token gate/up with the weights loaded two steps ahead (two raw register sets, loop unrolled by 2; Dec 3) | 4,096-token replay 8.86 → 9.10 ms, 1,024 3.14 → 3.23: at 256 VGPRs |
| Items of ≤64 tokens in a 64-token-tile copy of the gate/up (28 KiB LDS, 169 VGPRs, four blocks per WGP), the rest in the 256-token kernel (Dec 3) | 1,024-token replay NVFP4 3.14 → 3.04 ms but Q8 3.50 → 3.81, 2,048 −2% / +7%: about even |
| Window attention in 32- or 128-query blocks with the vector epilogue (both exact; Dec 3) | 3.17 → 3.82 ms and 3.27 → 3.58 ms at depth 4K |

## Decode and verification

| Variant | Result |
| --- | --- |
| Quantising each activation once (`k_quant`) instead of per GEMV block | tg −3%: about 240 more launches per token |
| A block's first weight rows loaded before it quantises its input, in the expert gate/up and down GEMVs (Nov 26) | tg −1.6% (22.03 against 21.68 ms per token): the decode GEMVs already read their weights at 197 to 238 GB/s, so the prologue is not their bound |
| Two row iterations per wave, or 16 waves per block, in the expert GEMVs | equal or −2% |
| Decode attention-residual mix over 9 blocks of 256 channels with barriers between them for the row sums (not exact; Dec 3) | 4.3 → 5.7 µs (3.8 → 4.3 without the norm): the barriers cost more than one block's latency |
| Expert weights held in registers, or MoE inputs read from L2 | 2% slower per token |
| Predictive expert prefetch (60% top-1 reuse between tokens) | 0.5% slower: the reads compete with latency-bound kernels |
| Mix variants (prologue in LDS, all loads first) | slower |
| MoE gate/up and down in one launch | slower from 4 rows |
| Grouped expert kernels: more pairs per wave or block, other wave counts, LDS staging, DPP lane moves, VGPR caps | 5 to 140% slower; kept for 6+ rows of one session and 8 sessions |
| Dense int8 WMMA from 8 rows for one-input projections or the output projection | within noise |
| Verification attention with the split reduction in its last block | +0.3 ms per step |
| Controller gates of 2 to 8 tokens per block | verification +0.1 to +0.3 ms |
| Eliminate `% cap` integer modulo on global visits and add far-tile fast path in `attn_decode_body`, `attn_decode_rows`, and `attn_prefill_db` (Nov 27) | Rejected: neutral within noise (±0.2% across 2K–32K prefill and decode); integer modulo is hidden behind DRAM/WMMA latency |
| Stream K loads inside the WMMA loop and issue V loads after WMMA in `attn_decode_body` and `attn_decode_rows` to reduce VGPR pressure (Nov 27) | Rejected: neutral within noise (38.87 vs 38.91 tok/s at 32K); decode attention is DRAM-bandwidth bound, not occupancy bound |
| Skip `attn_output` + router MALL prefetch during global attention when `bucket_ctx >= 8192` (Nov 27) | **Accepted**: decode at 32K 38.91 → 39.36 tok/s (+1.2%, −0.30 ms/tok), 16K 43.16 → 43.33 tok/s; avoids competing with KV reads and evicting prefetched weights from MALL |
| Non-temporal (`__builtin_nontemporal_load`) K/V loads on global visits in `attn_decode_body` and `attn_decode_rows` (Nov 27) | Rejected: decode −0.6% to −1.0% across 64–32K (39.36 → 38.96 tok/s at 32K); both half-waves read the same K rows and rely on L1/L2 caching |
| Halve global decode attention split chunk (`bucket_ctx / 64`, 64 splits at 32K) (Nov 27) | Rejected: decode at 32K 39.36 → 39.26 tok/s (−0.25%); extra split writeback and `decode_reduce` work outweigh finer load balance |
| Shrink `k_mix` from 512 to 256 threads (8 waves, `R=9` in `conv_resid_block`) (Nov 27) | Rejected: decode at 64/2K regressed −0.76 ms/tok (50.95 → 49.05 tok/s at 64); fewer threads serialized `conv_resid_block` and the weighted sum |
| Size `k_mix` to 576 threads (18 waves = 2304/4 exact: `R=4` in `conv_resid_block`, `R=1` in mix, branchless) (Nov 27) | **Accepted**: decode improved across all depths (64: 50.95 → 51.04, 2K: 48.17 → 48.24, 16K: 43.33 → 43.53, 32K: 39.36 → 39.49 tok/s; −0.08 to −0.11 ms/tok) |
| Read k-interleaved `HW4` (`[16][2304][4]` BF16) controller `gain`/`forget` weights in `k_ctl_apply_rms` and prefetch `HW4` (Nov 27) | **Accepted**: coalesced loads across waves with exact arithmetic; decode 2K 48.24 → 48.35, 16K 43.53 → 43.55, 32K 39.49 → 39.55 tok/s (total +1.65% / −0.41 ms/tok at 32K vs baseline) |

## DSpark

| Variant | Result |
| --- | --- |
| The full 200,058-row LM head for proposals | −9% (same acceptance as the 65,536-row head) |
| A 32,768-row proposal head | acceptance 70% → 49% |
| 4-bit drafter weights | propose −5%, unpacking eats the saved bandwidth |
| Fixed confidence gates instead of the width policy | 76.0 vs 75.0 tok/s on a replay; the gap to the oracle (89.6) is the drafter's accuracy |
| Copy drafts for greedy requests | ±2%, kept for sampled requests only |
| Coupled proposals from a window of the cumulative sum | sampled −7% |
| Back-off tolerance 0 for a lone request | greedy −4% |
| Verification MoE grouped by expert at 4 rows | slower: L2 already dedups shared experts |
| No drafter injection at eight sessions (not exact for later proposals) | +0.6%, within noise |
| Acceptance calibration with its own table for a block's first proposal, and bins up to 0.99999 (Nov 27) | same speed as the bins by distance from 1 alone (greedy +0.8% both), although it predicts acceptance better (log-loss 0.421 against 0.435; ten bins 0.485) |
| A second candidate for the same position as a verification row (Nov 27) | not built: it shares more experts than an unrelated row but still costs about 3.5 ms, and pays only when the drafter's second choice is right more than 20% of the time |
| Dropping verification rows early from a readout of the anchor row's residual (Nov 27) | not built: the readout agrees with the final token 11% of the time after the third loop pass and 33% mid-postlude |
| Drafter attention with up to 64 or 128 splits instead of 32 (Nov 29) | global layer at 16K +13% and +36% (the kept kernel; the per-query-head kernel before it 812 → 1,003 µs) |
| Drafter attention per query head with keys across lanes, with or without every tile's loads issued first (Nov 29) | equal at 16K (725–849 µs against 718): each KV head was still read three times |
| Drafter attention blocks of one KV head and its three query heads reading through L0 instead of LDS (Nov 29) | 887–1,095 µs against 812 at 16K: lower occupancy, no fewer DRAM reads |
| Drafter Q8_0 rows repacked at load into 16-row tiles of aligned 32-byte quants with the scales apart (Nov 29) | equal: gate/up 204 against 206 GB/s, qkv 163 against 194 |
| Target decode attention issuing the next tile's K after the score WMMA and its V after the value sums (same arithmetic, no extra registers) (Nov 29) | AR 512 / 16K / 32K 20.20 / 23.09 / 25.51 → 20.79 / 24.14 / 26.60 ms per token: slower everywhere |
| Drafter attention value sums with F16 WMMA too (probabilities x transposed values in LDS, Nov 29) | 16K 375 against 354–364 µs, 32K 677 against 661–670: the kernel already moves about 200 GB/s at 32K |
| Drafter Markov step as one launch (joint rows and state per block, state double-buffered), LR kernel writing its block maxima, last rescore block finishing the argmax (Nov 29) | propose equal (2.36–2.38 against 2.33–2.35 ms): back-to-back launches cost nothing measurable here; a serial `volatile` read of the 128 block results in the last block cost +0.15 ms |
| Drafter Q8_0 GEMVs with four blocks of loads in flight per wave (Nov 29) | propose −0.03 ms, kept: standalone they already stream at 193–213 GB/s |
| A proposal head of the first token ids, as the Qwen draft vocabulary (Nov 27) | not built: ids are not in frequency order here (the first 65,536 cover 25% of prose tokens, the 65,536 largest `markov_w1` rows 98.8%, the 32,768 largest 90.6%) |

## DFlash2

Measured November 29–30, 2026: incoai's DFlash2 drafter, HTTP, eight chat
prompts of 400 tokens, single user unless noted.

| Variant | Result |
| --- | --- |
| Q8_0 drafter (every matrix Q8_0, 538 MB) instead of Q4_K_M | same drafts (44.2% against 43.4% of proposals kept with all seven verified), layers 2.5 ms against 1.9 per proposal: slower |
| Q2_K FFN, or Q2_K for every layer matrix | 2.97 / 2.76 tokens per cycle against 3.17; −1.7% / −6.5% |
| `fc`, selector and convolution projections kept Q8_0 beside Q4_K_M | +0.5% greedy, within noise sampled; not the published recipe |
| K-quant GEMVs on F32 activations (Qwen's small-batch quant GEMM, or the generic `kk::Gemm`) | about 100 GB/s, layers 2.4 to 3.5 ms; also fewer kept drafts with every draft verified (39.4% against 43.6% for the int8 path) although the products agree to 1e-2: not explained |
| Q4_K GEMV with 4 or 16 waves per tile, or 2 to 3 superblock halves in flight per wave | slower than 8 waves, one in flight |
| Head as the Q8_0 rows themselves, or a draft-only Q4_K copy | 2.6 ms / 1.2 ms per proposal against 0.9 + 0.2 for the Q2_K shortlist; the Q4_K copy is 0.5% slower greedy, equal sampled |
| Head rows: the 65,536 or 98,304 largest DSpark `markov_w1` rows (Q8_0 head) | +0.6% only; a prefix of the token ids −35% (ids are not frequency ordered, the control tokens are at the end) |
| Coupled draws over the whole vocabulary (head weights between the candidates, the target's linear draw order), stopping or falling back to the 16 candidates on a draw between them | kept drafts 0.77 → 0.82, but fewer drafted per cycle: −2 to −4% sampled |
| `--draft-tokens` 3 to 7 | 90.1 to 90.4 tok/s: the width policy already stops early (a verified row costs about 5 ms) |
| DSpark's calibration prior for DFlash2 | the greedy policy stopped verifying the 0.4–0.5 bin after three early rejections (3.00 tokens per cycle against 3.26 with the measured prior) |
| Rejection sampling (min(1, p/q), residual) instead of the coupled draw | no gain possible: the coupled draw's acceptance already equals the maximal coupling (first draft 0.772 against E[Σ min(p, q)] 0.778, Nov 30) |
| 1-bit head sketch (sign or two levels, per 32 / 128 / row) for the shortlist | the true top 16 within its top 64 to 512 only 0.67–0.86 (2-bit: 0.994–1.0); 2-bit with larger groups saves ~20 MB |
| Two 16-row weight tiles per wave in the Q4_K GEMV (each activation load feeds both) | slower at every width (64 rows: qkv 113 → 183 µs): wide batches are bound by the WMMA epilogue, not by activation traffic |
| Pruning verify rows after the first core pass (logit-lens or drafter prior) | not built: the lens agrees with the final token 6–11% before the coda, and a perfect predictor bounds it at ~6.8% |
| Next GEMV's weights read into the MALL by extra blocks of the attention and residual-norm kernels (cached reads ~950 GB/s against 240 from DRAM) | those GEMVs 30–45% faster (wo 28 → 15 µs) but the attention 24 → 40 µs and the norms 9 → 20 µs: +53 µs per proposal |
| 12 or 16 waves per 16-row tile for the few-block GEMVs (o, down, conv, injected K/V) | no change: their loss is the launch ramp and tail (a plain 5.3 MB read takes 25.5 µs, the GEMV 37) |
| Q4_K waves taking 128-value halves of a superblock (as Q6_K now does) | slower (gate+up 95 → 104 µs at 8 rows) |
| Q2_K group scales applied after one WMMA per group instead of in the int8 operand | 820 → 842 µs |
| Four 16-row tiles per Q2_K head block, or one | 4: 174 VGPRs, 784 µs; 1: 833 µs; 2 (kept): 715 µs |
| Low-rank (SVD) head for the shortlist | rank 1,024: true top 16 within its top 64 only 0.65 |
| Width by the long-run rate (argmax E[W] − λ·cost(W), λ = running tokens/ms) instead of each cycle's E[W]/cost(W) | offline on 2,403 full-width cycles +0.9 to +1.2% greedy, −0.2 to +0.7% sampled; over HTTP −0.3% greedy, +0.7 / 0% seeded sampled, 0% at 8K: fewer rows verified, same rate |
| Acceptance estimate also by the request's recent acceptance (running average, 5 bins) | offline −0.2 to −0.8%: the drafter's probability already carries it. A perfect predictor would give +18% |
| Target decode attention with smaller splits (window layers 128 → 64 or 32 keys per split, global layers half the chunk) | AR decode at 512 / 8K / 32K within ±0.3% (32-key splits 1.5% slower): the attention already overlaps the decode weight prefetch |
| Tree verification: a sibling row with the drafter's runner-up candidate beside a chain draft (EAGLE-2 / SpecInfer style) | not built. Measured at 1,775 first rejections (every draft verified): the target's token is the runner-up 34% of the time greedy (45% at the first draft, under 20% at drafts 6–7) and 26% sampled. A sibling row reads its own experts (a second row already costs 5.1 ms, ~70% new experts), and on 2,403 full-width cycles a sibling pays only if it costs under half a chain row and the runner-up hits at least 40–60% of the time: −0.5 to −1.6% at full row cost, +1.2% / +2.6% even if it always hit. MoE verification cost follows the union of routed experts (MoE-Spec, arXiv 2602.16052), so trees suit dense targets (Nov 30) |
| The convolution's first side in the coefficient GEMV's epilogue (side-0 rows permuted at load so a 16-row tile holds both taps of 8 groups; bit-identical) | proposal 2.35 ms either way: the epilogue blocks take what the separate kernel took |
| Verification cost model with a context term (a fixed cost per step from the global visits, the per-row steps of the short-context table) instead of the table scaled by the one-row cost | offline at 16K costs (2,403 full-width cycles): true, scaled and short-context tables within 0.3% of each other (Nov 30) |
| Window visits of a verification step in one block per key block for all rows, as the global visits (splits of absolute 128- or 160-key blocks, exact against decode) | 8K: 6 and 8 rows −0.24 / −0.5 ms, 2 to 4 rows +0 to +0.35 ms, plain decode +0.08 to +0.2 ms (9 splits or uneven 160-key splits): window visits are bound by latency and parallelism, not by their 4 MB reads (Nov 30) |
| Decode attention K tiles read two whole rows per load instruction and staged through LDS (bit-identical) | isolated 30K-key read 690 → 530 µs, but decode at 2K +0.09 to +0.24 ms and 30K −0.1 to +0.03 ms, 4-row verification +0.13 ms: the LDS tile halves the blocks per CU. A cache layout with each kv head's 16-key tile contiguous reads the same keys in 590 µs in isolation, no faster than the real kernel's ~600 µs per global visit; the sequential ceiling is 506 (Nov 30) |
| Batched verification capped at 16 rows | at 8 users every step hit the cap with 93% of the drafts kept; 32 rows with the cost prior extended (8 users: 24–30 rows) +7 to +12% |
| Prefill injection through the decode steps' int8 GEMVs in 64-row chunks (kept until Nov 30) | 16.2 ms per 2,165-row ubatch (~12 TOPS: each 16-row weight block reads the whole activation tile again), prefill 1.3–2.4% behind AR |
| The same GEMV arithmetic as a GEMM (128 weight rows per block, eight per-wave partial sums kept so every output is bit-identical to the GEMV) | 11.6 ms: bound by the per-32-value scale epilogue (about five float operations per output per WMMA pair; gfx1151 has no packed F32 ops, and the compiler already dual-issues) |
| Prefill injection through F16 WMMA dense GEMMs (`k_gemm4` / `k_g128` with Q4_K / Q6_K weights dequantised per 64-value chunk; kept) | 7.5 ms per 2,049 rows, about 31 TFLOPS (the target's Q8_0 dense GEMM measures 28.5 on the same shapes); rows agree with a CPU product to 3e-4 against 5e-3 for the int8 path, and kept drafts at 8K rose 71.6% → 73.0% |
| 2,048- or 4,096-row injection chunks instead of 1,024 | 4,096 rows: K/V 15 ms against 2 × 4.3 (operands and outputs leave the 32 MB MALL); 2,048 rows 6 to 14% slower than 1,024 isolated |
| Grouped item order for the K-quant dense GEMMs (eight items take each row group in turn, sharing cached weight rows) | 7.57 against 7.59 ms per 2,049 rows: no gain |
| Skipping the rows no window reads (injection only within 2,048 rows before a checkpoint or the pass end; kept) | the same drafts (in-pass checkpoint test bit-exact); saves little in serving: the cache plans in-pass checkpoints mid-step (2,048, 6,144, 18,432, ...), and each 4,096-token step's end window is injected because the model runner does not see later steps' checkpoints |
| Several sessions' verification rows on a global visit through `attn_decode_segs` (each session's rows read its K/V once, as `attn_decode_rows` does for one session; kept) only from 8,192 tokens of context | short prompts, 8 users (where the gate leaves the per-row kernel): 144 / 145 / 163 against 159–164 for the other builds. The two low runs drafted a third less from their first requests on (about 1.1 drafts per cycle); one of six runs of the ungated build did the same, so it is the batched width policy settling low, not the kernel. No gain from the gate: every context takes the kernel |
| Narrower widths on ~10K-token questions about a pasted `engine.cpp` (calibrated survival scaled by 0.95 to 0.8, replayed on 316 logged cycles) | within ±1% of the policy's widths: DFlash2's probabilities stay calibrated there (kept/estimated 0.90–0.96 against 0.94–1.07 on chat); its drafts are just no better than DSpark's there (2.74 against 2.93 tokens kept per cycle on the same question; DSpark's global layer reads the code), and each DFlash2 cycle costs more |
| A drafter window of 8,192 tokens instead of the checkpoint's 2,048 (rings and checkpoints sized to match) on the same questions | the same drafts kept (162 / 216 / 182 against 162 / 216 / 183 tokens): the drafter makes no use of the farther context, so the gap is the drafter's, not its window's. 8K-context chat 84.9 → 79.3 tok/s (longer attention) |
| Copy-first from a source beyond DFlash2's window after 4 matching generated tokens (6 kept) | raw-copy 8K 201 → 254 like 6 tokens, but 64K 157 → 156 (6 tokens: 192): shorter matches pick wrong sources and the copy back-off then stops copying |
| Prompt lookup with 3 to 8 matching tokens (instead of 12) on the same questions | at the drafter's 41–78 first rejections per request the copy would be right 1–10 times, while proposing more wrong tokens than right ones at 3 tokens; without tree verification a copy replacing a draft also loses where the drafter was right: not built |

## Host

| Variant | Result |
| --- | --- |
| Sampler exps split evenly over threads | no faster: the slowest wake-up is paid per draw; chunks taken as threads wake are kept |
| Every sampled row on its own thread | slower below four rows |

## Numerics

| Variant | Result |
| --- | --- |
| Router and controller decode copies in F16 (the extension's choice) | KL 1.416e-3 vs 1.451e-3 with exact BF16, within noise; BF16 kept |
| Compiler contraction in the fused MoE tail, or unrolled `ss += v * v` | not byte-identical; written with explicit FMAs |

## K/V storage

Measured on AMD Ryzen AI MAX+ 392 w/ Radeon 8060S (`gfx1151`), 64 GB
unified LPDDR5X at 8533 MT/s (56 GB GTT), the 64 GB variant: the rows
above this section were recorded on the 128 GB one. The decode gain is
bytes moved, so it follows wherever decode is bandwidth-bound; the
negative rows below are specific to this machine's occupancy-limited
staging schedule.

| Variant | Result |
| --- | --- |
| Q8_0 persistent K/V rows (32 values per fp16 scale, 1,088 B a row instead of 2,048) | kept: decode +6.9% at 32K, +25.9% at 131K, +32.9% at 200K; prefill 3-6% slower (the tile load's dequantize); state 47% less (7.22 to 3.87 GiB at 200,704 tokens); [benchmarks](BENCHMARKS.md#q8_0-kv-cache-december-2026) |
| Q8_0 rows as interleaved 34-byte blocks (the ggml block layout) | not built: every scale and payload sits at 2 B alignment inside a row, so the decode's 8- and 4-value loads and the prefill staging would lose their vector loads; the row's scale array followed by its quants keeps head quants 128 B aligned for the same 1,088 B |
| Q8_0 for the DFlash2 drafter's own context rows | not built: they are fp16 (a 2,048-row ring per layer, its own fixed cost a session); the target's rows are nearly all of the state's bytes |
| Integer (iu8 WMMA) QK^T against a quantized query | measured, deferred: the dots themselves are **1.91-1.98x** faster (`tools/bench/inkling_qk_i8.hip`, the model\'s 16-key x 16-query x 128-dim head tile: fp16 3.8-4.0 ms vs int8 1.9-2.0 ms per launch), reaching 45 of the GPU\'s 53.87 int8 TOPS (84%) against 22.6 of its 51.91 fp16 TOPS (43%: the fp16 side pays the dequantize). It pays only where the score dot is the bottleneck, and here it is not: decode is DRAM-bound (halving the K/V bytes moved a 200K token from 50.9 to 38.3 ms, exactly the byte saving), and halving those bytes did not speed prefill either (1,524 vs 1,434 tok/s at 200K), so the attention is latency/occupancy-bound. Revisit after the Qwen 27B staging-tile change and with `tools/prof/isa_mix.py` on the prefill score loop; a model kernel also needs its own oracle because the iu8 operand layout is arranged per lane, not one row per lane |
| F16 staging of the prefill K/V tile (keeping an fp16 copy beside the quantized cache) | not built: it would add the full-precision bytes back to every prefill attention tile; the current staging already reads half the bytes and only pays the dequantize (`pp` 3-6% slower) |
| Dequantize the prefill tile into LDS in the load instead of prefetching it in registers | not built: `attn_prefill_db<4, 32, false, true>` uses 36 B of scratch (the fp16 twin 0), because the dequantize runs beside the tile's accumulators; folding it into the LDS store would trade the prefetch for registers (both instantiations' allowances are recorded in `tools/ci/kernel-resources.json`). The long-context path (`<8, 32, false, true>`) spills 12 B against the fp16 twin's 20 B, and the shipped Q8_0 prefill is 3-6% slower than fp16, so this is a note, not a regression |

## Not exact, not taken

Each would need its own quality qualification.

| Idea | Expected effect |
| --- | --- |
| Relative-position bias by WMMA (Toeplitz band, as the Loom package does) | removes most attention VALU work |
| F16 MoE slot rows instead of F32 | about 45 ms less per pp2048 |
| Rejection sampling of sampled proposals | more accepted drafts at T > 0; output distributed as AR's, not equal to it |
| Expert layers 20–23 as NVFP4, expert pruning, sparse attention from 32K (mikealanni/gufo) | faster decode/prefill at KL ~1e-3 |
