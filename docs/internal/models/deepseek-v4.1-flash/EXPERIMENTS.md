# DeepSeek V4.1 Flash experiments

The engine was developed as the `deepseek41flash` extension, through 142
numbered experiments up to its release 0.7.0. The
[full log](https://github.com/franzmoca/ds41-gufo-extension/blob/v0.7.0/docs/models/deepseek-v4.1-flash/EXPERIMENTS.md)
keeps each one's method, numbers and rejected variants; this page keeps the
decisions that shape the current engine. `E<n>` numbers refer to that log.

## Engine

| Area | Retained | Evidence |
| --- | --- | --- |
| Oracle | Plain-torch port of the official `model.py` and `engram.py` over the GGUF weights, with the official FP8 window and FP4 compressed and indexer KV quantization | Engine 3K perplexity 6.306 against the oracle's 6.309 on `IQ1_M` (M1) |
| Prefill | Layer-major batches on the FP16 matrix cores; decoder layers replay only the last 140 positions (DeepInfer's default) | pp2048 703 → 1,177 tok/s, continuation NLL within 0.008 (M5) |
| Prefill | FP16 sums in weight-row order, so batched logits don't depend on the batch size, from 16 rows on | Bit-identical 2,048- and 4,096-token batches (E114) |
| Prefill | A pass that stops short of a checkpoint or of the prompt's end leaves at least 16 rows before it and never divides the replayed rows ([where a pass ends](ROCM.md#prefill)). Shorter passes round otherwise, and other requests, a cached prefix or read times decided whether a prompt had one | January 2, 2027, one host. Greedy and seeded replies with log probabilities beside other requests against those alone: prompts of 4,114 and 2,054 tokens differed in some orders, 36 of 36 comparisons now equal. Follow-up turns from a cached prefix against the same prompt cold: 3 of 6 differed, now none. Prefill of 700 to 12,000 tokens, decoding for one and eight users: as before |
| Prefill | Resident experts run while the misses read; Engram rows of the next batch read ahead | pp2048 at 8K 1,109 → 1,160 tok/s; Engram waits 1,213 → 500 ms (E82-E85) |
| Prefill | 4,096-row passes for prompts of 8,192 uncached tokens or more, with memory borrowed from the expert cache | E134; a fixed 4,096 default was slower on short prompts (E115) |
| Decode | Split attention over 10 partials, one per four CUs | Halves the partials' writeback (E138) |
| Decode | Fused HC expand, collapse and norm; fused BF16 router and route; read-ahead 1-row `Q8_0` GEMV | Bit-identical (E141, E142) |
| Decode | Grouped expert GEMVs with uniform offsets; shared expert during the route copy; HC mixes on a side stream | E56, E57, E136 |

## In tree

| Area | Change | Evidence |
| --- | --- | --- |
| Prefill | Gufo's runner evaluates a prompt one step at a time, so E85's read-ahead now spans steps: each step reads the next step's Engram rows, from its own prompt or, at a cache frontier, from the host's prefill lookahead | Second batches wait under 1 ms instead of 50-60 ms; 16,404-token prompt 14.48 → 14.18 s (−2.1%), 11,146 tokens −0.5%; identical replies |
| Engram | `Q5_K` table | Matches the oracle like `MXFP8` ([quality](QUALITY.md#teacher-forced-scores)); decode never waits on either table |
| Decode | E142's read-ahead extended to multi-row `Q8_0` GEMV (DSpark verification, joint decode); DSpark drafter stages use E141's fused HC expand and collapse-norm | Bit-identical. Against the branch before them (two sessions, ABBA): code decode +1.9%, 26K-token decode +1.0%, chat flat. Against the extension (prefill, decode, repetition, 53-request agent replay): identical replies and replay draft counts, timings equal within noise; gain inconclusive |
| Prefill | A batch served by the Engram read-ahead skips hashing its tokens; the read-ahead hashes from the history's last two entries instead of a copy of it, serves a batch shorter than it covered, and pool workers claim four rows at a time | Bit-identical; host-side only, no measurable change on 1.5K-26K prompts |
| Prefill | Routed FP16 matrix-core products take their operands as words (inline `v_wmma_f32_16x16x16_f16`): through the builtin's `half16`, each fragment word was copied by a `v_bfi_b32` (256 per kernel body without real-true16) | Same outputs (every format's errors unchanged); 2048 tokens: IQ1_S 19.72 → 18.61 ms gate+up, IQ2_XXS 20.34 → 19.70, IQ2_S 21.73 → 21.19, downs 1-5% faster |
| Prefill | Routed and dense FP16 kernels store activation rows unpadded in LDS, each row's 16-byte chunks permuted by its row (`chunk ^ (row & 7)`): with rows padded by 16 bytes, the two half-waves reading a tile's 16 rows at columns c and c + 8 hit the same banks (the LDS serves lanes 0-7 and 16-23 together), and the conflicts took half the routed kernel's LDS cycles. `IQ3_XXS` and `IQ3_S`, which read one column per lane, keep the padded rows (4% slower permuted) | Same bytes in every format. 8,192 tokens, gate+up: `IQ2_XXS` 60.6 → 59.2 ms, `IQ2_S` / `IQ2_XS` / `IQ1_S` -2.2 to -2.4%, `IQ1_M` -4.0%, `MXFP4` -0.4%; dense 4096 × 5120 with FP16 inputs: `Q8_0` -1.9%, `Q6_K` -2.0%, `Q5_K` -0.9%, FP32 inputs unchanged. TP pair, warm requests, alternated: 1,727 / 2,087 / 2,106 → 1,761 / 2,111 / 2,137 tok/s; one host unchanged within its streaming noise |
| Prefill | Dense FP16 products read each half-wave's whole activation fragment from LDS (two 16-byte reads) instead of half of it and four `permlanex16`s per product, which shared the SIMD with the products; `Q8_0` loads its 256-value blocks in halves, as `Q6_K` does, to keep the registers for it | Bit-identical (`mmq_typed`; same `ds41_f16_bench` hashes; greedy hash `b5eec71e` after pp8192). Standalone at 2,048 tokens: `Q8_0` 37-40 → 41-44 TOPS on every model shape (`attn_q_b` 4.46 → 4.05 ms), `Q6_K` 39-42 → 41-44; full-block `Q8_0` with the second read 31.5 TOPS. `UD-Q2_K_XL` pp2048 1,343/1,350 → 1,420/1,400 tok/s, pp8192 1,500/1,492 → 1,545/1,528 |
| Scheduling | Passes beside other sessions (the scheduling profile's `pass_tokens`, which also bounds a lone prompt while a free session could admit an arrival) stay at 2,048 rows (`DS41_SHARED_PREFILL_BATCH`); a prompt that nobody can join keeps the 4,096-row passes, and TP2 its own width | With `pass_tokens` at the 4,096-row default, `prefill-scheduling`'s short arrival waited 3,687 ms for its first token instead of 2,038, and `batch_c4`'s concurrent short replies 5-35% longer. Restored: 1,989 ms; `batch_c4` within noise. Same replies in every functional suite (`long-context`, `cache`, `cache-depth`, `cache-edits`, `prefill-scheduling`, `state-edges`, `conversation`, `batch`), median prefill time 0.99-1.00 of the previous branch head in either run order |
| Prefill | Default passes of 4,096 rows (were 2,048) on a streamed engine and 8,192 with every expert resident. A pass costs about 0.25 s whatever its rows (real text, `UD-IQ2_XXS`: 2,048 rows 1.38 s, 4,096 rows 2.51 s), as it decodes the weights of nearly every expert. Costs 1.2 GiB more batch scratch streamed, 3.9 GiB resident, where the load check picks the widest of 8,192, 4,096 and 2,048 rows that fits the memory left beside the weights and the 2 GiB for sessions (`ds41_resident_prefill_batch`). Batch-invariant sums (E114): same output | Routed experts per row and layer, `ds41_f16_bench` IQ2_XXS/IQ3_XXS: 14.7 us at 2,048 rows, 11.4 at 4,096. Resident `UD-IQ2_XXS`, HTTP, prompt cache on, 5,427 / 8,247 / 12,901 tokens at 4,096 → 8,192 rows: 3.71 / 5.61 / 8.33 → 3.50 / 5.24 / 7.89 s |
| Prefill | Resident passes keep the prompt cache's checkpoints they cover (in-pass checkpoints, until now only streamed ones) instead of ending at every 2,048-token grid point, and offer the checkpoint 256 tokens before the prompt's end | An 8,247-token prompt ran as 2,048 × 3 + 2,100 rows and a 12,901-token one as five passes. Same replies |
| Prefill | A prompt's first pass. It waits for its own Engram rows, and later passes' rows are read during the pass before them, so it takes 2,048 rows, unless more rows save the prompt a whole pass: then eight of those tokens' rows are read on the pool and timed, and the pass takes them when the wait they predict is shorter than what one more pass costs (Wide gate, cost model). A narrow first pass hides at most its own 1.3 s of compute, as the drive that reads the rows also reads the experts, so a pass that costs more is always saved. TP2 ranks take the full width, as both must choose alike | Resident `UD-IQ2_XXS`, cold Engram pages (dropped with `posix_fadvise`) at equal drive latency, narrow / wide first pass: 5,427 tokens 8.08 / 8.56 s, 8,247 tokens 8.07 / 8.87 s; warm pages: wide 0.25 s faster. With the two rows above, warm, 2,971 / 5,427 / 8,247 / 12,901 tokens: 2.29 / 4.02 / 5.91 / 8.67 → 2.07 / 3.32 / 5.34 / 7.88 s |
| Prefill | Matrix-core attention: a tile's rows are packed two values a word by one permute (as halves, real-true16 took 4 moves), window rows' addresses are scalar arithmetic, an E4M3 scale byte read as the FP16 bits `b << 7` replaces its table (the scale times 2^-8, exact for every code and scale, with the code table times 2^8), a tile in which no head's softmax maximum moved skips the rescaling by 1, and maxima reduce in one DPP instruction a step | Bit-identical (`attention_test --bench` hashes, 77-4,096 rows). 64 heads, top-512: 4,096 rows 14.13 → 13.07 ms, 2,048 rows 5.73 → 5.38, 140 rows 0.53 → 0.48. Ablations of the result: without both table lookups −1.6 ms, without the score products −4.4, output products −2.3, softmax −0.5 |
| Prefill | A layer's state goes through memory once. The attention's close no longer stores the expanded mHC state; the FFN's close repeats that expand in registers (one written order for both kernels) and updates `h` in place. Both closes also store their normed row as FP16 for the projections, and FP32 only where something reads it. `h2`, no longer written, holds the attention output and those rows. Layers before an Engram layer or the replay boundary keep the stored form (TP2 did too until December 28) | Bit-identical (`hc_state_pass` deferred cases, bench hashes). Both closes and their FP16 copies per layer: 4,096 rows 11.73 → 9.22 ms, 2,048 rows 6.02 → 4.75, 140 rows 0.39 → 0.34 |
| Prefill | `attn_q_b` (44.6 MB, over the 32 MiB cache) keeps its row chunks cached at any pass width: the rule asked for all of a pass's activations to fit 8 MiB, which failed from 3,277 rows on and fell back to a DRAM sweep per token tile | Bit-identical. `Q8_0` / `Q6_K` alone, 4,096 rows: 9.95 → 8.13 / 9.17 → 8.27 ms, 8,192 rows 19.9 → 16.3 / 18.3 → 16.6. After 15 s at the 120 W limit 10.30 → 9.13 ms; in the model −5% (546 → 518 ms over two 5,424-token prompts, 2,048 + 3,376 rows). Sweeps of the other dense shapes at 2,048-8,192 rows found nothing over 3% |
| Prefill | The decoder replay's 140 rows run each dense matrix as one 144-token tile (nine products per decoded fragment) instead of a 128-token tile and a second sweep of the weights for 12 rows | Bit-identical at 129-144 tokens (`mmq_typed`). Per layer in `Q8_0` 2.55 → 1.71 ms, 17 ms a prompt; `o_b` after 15 s of load 0.60 → 0.39 ms |
| Prefill | Matrix-core attention at six waves per SIMD (`amdgpu_waves_per_eu(6)`: 235 VGPRs instead of 253), so two blocks share a compute unit and hide each other's barrier phases. The hint first changed every output by about 1 ulp: fast math had left the softmax denominator's update order to the compiler, whose choice moved with the register budget. The kernel now writes the order the compiler had chosen, `fmaf(den, factor, last exchange) + partial` | Kernel at 32 heads, window 128, top-512, 20K history: 8,192 rows 18.0 → 14.5 ms, `QRope` with rotation 17.6 → 15.1, 2,048 rows 4.99 → 3.71; bit-identical on the plain, rope and `QRope` paths, 9-8,192 rows, 32 and 64 heads. `deepseek41flash.attention` prints the same errors. One host, 29,257-token prompt, alternated: 951 / 862 → 884 / 866 tok/s (that host streams experts; inconclusive). TP2 pair, second request per size, over the router-only build: 2,820 / 7,942 / 28,501 tokens 1,725 / 2,053 / 2,092 → 1,738 / 2,085 / 2,103 tok/s |
| Prefill | Matrix-core indexer scores at ten waves per SIMD (`amdgpu_waves_per_eu(10)`: 144 VGPRs instead of 224, no scratch), two 16-wave blocks per WGP | 8,192 tokens over a 20K history 22.4 → 15.2 ms, over 120K 122.5 → 75.8, 2,048 tokens 4.94 → 3.36; masked form 22.1 → 15.2; bit-identical scores. Six waves: no change, seven 23.1, eight 16.4, twelve 18.2 ms. The same hint left the dense `Q8_0` kernels (37.5 TFLOPS) and the routed FP16 kernels (limited by shared memory) unchanged. TP2 pair over the attention build: 1,738 / 2,085 / 2,103 → 1,740 / 2,105 / 2,126 tok/s at 2,820 / 7,942 / 28,501 tokens. The router, attention and indexer changes together, against the build before them, warm requests alternated: 1,730-1,731 → 1,745-1,750 / 2,075-2,086 → 2,099-2,115 / 2,099 → 2,129-2,135 tok/s, AR decode unchanged (median 27.02 → 26.97 / 26.88) |
| Prefill | `MXFP4` routed experts: FP16 high-byte decode, sub-block words picked by mask (a conditional pick spilled the shared sub-blocks to scratch) | 2048 tokens: gate+up 40.71 → 25.80 ms, down 19.75 → 12.69 ms; check errors unchanged |
| Decode | `MXFP4` expert GEMV: single-token FMAs take FP16 weights (`v_fma_mix_f32`, three permutes per four codes instead of a byte conversion and three sign operations per weight); fused pairs and grouped decodes keep float weights, which measured faster there | Bit-identical to the float decode. 6 experts: up 177.3 → 176.0 us, down 168.4 → 166.1; grouped up n=2 712 → 704, n=16 5100 → 5076; pair unchanged (memory-bound at 212-239 GB/s of a measured 248) |
| Decode | One token's `MXFP4` expert matvecs read each 128-byte line once per workgroup, into LDS, and keep the activations there in the order the lanes take them; every wave of a workgroup otherwise fetched the lines it shares with its neighbours | Bit-identical (`mmq_typed`, layer hashes). 7-9% less time for the gate and up pair and for the down projection. The same change to the packed `Q8_0` matvecs gained nothing: q_a and KV 37.9 → 39.6 us, `o_a` 66.4 → 68.0, `o_b` 81.8 → 82.5 |
| Decode | `Q8_0` matrices whose values all came from FP8 weights are packed at load to 28 bytes per 32 values instead of 34 (`DS41_V41_Q8_LEVELS`). The loader decodes every value again and keeps `Q8_0` where one differs. Rows whose length is a multiple of 512 bytes are 32 bytes apart, since their first lines fell on the same memory channels | Every large `Q8_0` matrix of `UD-Q4_K_XL` packs without loss, so one token reads 18% fewer bytes of them; `q8_levels` checks the kernels bit for bit against `Q8_0` |
| Memory | Resident `MXFP4` experts are packed at load: the codes of a row, then its blocks' exponents in three bits above the row's lowest, 2,624 bytes instead of 2,720 for 5,120 values and 1,184 instead of 1,224 for 2,304. Prefill keeps a tile's exponents in LDS | Every row of `UD-Q4_K_XL`'s 46,080 expert matrices fits (two bits would not hold 10,615 of 149 million). 268.9 → 259.7 GiB, so the unequal pair holds all experts and streams none. Bit-identical (`mmq_typed`). Gate and up of 1-6 tokens take 2.5-4.6% less time, down 2.2-3.5%; prefill's gate and up with down at 512 / 2,048 / 8,192 tokens 36.6 → 32.1, 40.2 → 35.8, 88.9 → 90.0 ms. With the exponents in registers the 128-slot tile took 32% longer |
| Decode | A kernel on a low-priority stream reads the next weights into the last level cache, at most 24 MiB ahead and three of every five 32 KiB chunks, while the main stream waits or runs small kernels. It paces itself by a count of the weight bytes that matvecs have started, so its list must name every counted matvec in launch order; it stops when that count stands still | Reads fill the gaps that earlier prefetches could not, because those ran at fixed places and pushed out what the matvecs needed. The list covers the experts' routes, the Engram projections, the index layers, the head's sketch and the next token's first layer |
| Decode | On the layers that build or query the index, the compressor's and indexer's small kernels run beside `q_b`: they wait for each other on the device (`ds41_v41_ticket`) and `q_b` is launched behind them without the stream's barrier | Pair, extra time over a plain layer: KV and index layers ~150 → ~75 us, index layers ~90 → ~35 us |
| Streaming | Expert reads are 1 MiB tasks cut at 4 KiB file offsets over 16 workers, not 32 MiB tasks over 8: a missed expert's piece was one worker's single-stream read (3 MB through dm-crypt: 4.2 ms whole, 2.0 ms as three parallel reads). Pinned bounce buffers 256 → 16 MiB | Same bytes (store tests pass). UD-IQ2_XXS, 32 GiB cache, two alternated pairs: tg128 7.40/7.29 → 8.71/8.78 tok/s, pp2048 225/226 → 233/242, host wait 97/99 → 82/81 ms per token; 96 GiB cache: seed read 33.5 → 28.0 s, tg256 16.71 → 17.44 |
| Summed routed LoRA updates | Prefill adds a token's six expert updates to the shared output in one write | 252 → 90 ms per 8.5K-token prefill, rank 1; prefill cost −3.8% → −1.7% |
| Decode | After a launch that streams at least 14 MiB, an empty kernel launched with `hipExtAnyOrderLaunch`: the next ordered kernel starts ~4 us sooner after a long one (6.5 us gap, 10.6 us after ms-long kernels, against 1.8 us normally). Smaller launches skip it, where the packet costs 0.2-1.8 us | Bit-identical (greedy output hash). `UD-Q2_K_XL` tg128 19.26/19.22/19.34 → 19.45/19.55/19.58 tok/s |
| Prefill | A prompt batch predicts its next layer only after a layer read 1/64 of its route rows: with a cache holding nearly every expert, each layer's router pass (~1.6 ms at 2,048 rows) and its reads of unrouted experts cost more than the misses it hid | `UD-Q2_K_XL`, two alternated pairs: pp2048 1,253/1,296 → 1,356/1,355, pp8192 1,424/1,419 → 1,470/1,465 tok/s, 2.5 → 0.01 GiB prefetched; 92 GiB cache (92.6% hits either way): pp2048 354-360 → 360, pp8192 928-933 → 969-971 |
| Decode | A streamed decode batch routes on its own stream beside the shared expert's gate/up (both read only the FFN input); the last layer's dropped rows and traces keep the null stream. A high-priority stream was slower (router 84-121 us) | Bit-identical, AR and DSpark. tg256 19.57-19.65 → 19.72-19.73 tok/s (three pairs); DSpark tg128 47.9 → 49.3. The router stream waits on the HC mix's start event instead of recording its own beside it: the shared expert starts 7.08 → 4.44 us after the collapse norm (median) |
| Decode | `IQ2_XXS` expert gate/up blocks take one row tile instead of two (432 blocks over six experts instead of 216) | Bit-identical; tg256 19.69/19.72 → 19.79/19.79 |
| Sampling | Plain sampled AR steps (temperature only, no logprobs, penalties or grammar) draw on the device with `ds41_v41_sample_row`, the verification draw, from the same uniforms; the logits stay on the device instead of a 517 KB download and a host softmax per token | Same seeded tokens (T=1, seed 7, tg256 sha `8c3bb876`). `UD-Q2_K_XL` tg256 at T=1: 19.64/19.78 → 20.08/20.16 tok/s |
| Streaming | While decode-sized prepare calls arrive, the expert store reads one 4 KiB page directly every 10 ms (until 250 ms after the last): an idle drive leaves its active power state after ~30 ms, and a 50 ms decode step left every missed expert paying the wake-up (Flash-Next's n-gram table does the same) | Same outputs. `UD-Q2_K_XL` tg256, four alternated pairs: read wait 1.43/0.97/1.34/1.25 → 1.00/1.01/1.00/0.98 ms per token, 19.53/19.88/19.71/19.73 → 19.85/19.84/19.88/19.82 tok/s |
| Decode | The fused MoE sum and collapse-norm loads its six routed rows before adding them, in the same order (a runtime row loop waited on each load) | Bit-identical; 12.7 → 8.4 us per call, tg +0.2% |
| Decode | One token's `o_a` and `o_b`, and its shared expert's gate/up and down projection, each take one launch when both matrices have one type: 48 workgroups stay resident and claim row tiles from atomic counters, the second matrix's once every tile of the first is stored. Between two launches the memory idled while the first one's last workgroups finished and the second one's started. A chain takes no bridge kernel: behind it an empty kernel, or one that waits for the chain's last tile, changed nothing (339.2 against 339.4 us with three small kernels behind) | Bit-identical (new `mmq_typed` cases, greedy output hashes, AR and DSpark). `UD-Q2_K_XL` per layer: `Q8_0` `o_a`+`o_b` 348.7 → 339.4 us, `Q6_K` 271.5 → 262.4; shared expert unchanged in kernel time, one boundary fewer. Profiled token 50.93 → 50.26 ms |
| Decode | The GEMV body adds its slice partials in a written order (`fp reassociate(off)`): fast math reordered the sum when the body was inlined into the chained kernel, which changed outputs by an ulp | All 276 kernel variants hash as before |
| Engram | Pool workers claim one row of a decode step's 24 instead of four: a row the page cache lacks is one drive read, and four in a row on one worker outlasted the layer they hide behind | Layer 1 wait per token 390-540 → 35-75 us (85% → 15-30% of tokens waited); submitting costs 26 us more |
| Decode | A step asks the OS for its tokens' embedding rows (`WILLNEED`) before dequantizing them: a row that left the page cache then arrives as one read instead of a fault per page with the GPU idle | Token start 240-480 → 58-250 us, depending on the page cache's state |
| Decode | The split attention rotates q's rope dimensions in its registers (rope_tail's fused multiply-adds, behind an empty asm so the score sums keep their order), and its combine stores the token's KV row in the window ring once the split has read it: two launches fewer per layer | Bit-identical (`attention_test` fused rotation and ring store; greedy hash `126bbc77`). `UD-Q2_K_XL` attention stretch after q_b 24 → 17 us; profiled token 49.20 → 48.93 ms; tg256 20.33/20.34 → 20.39/20.42 tok/s |
| Decode | A greedy session's next single-token evaluation finds its argmax on the device (64 blocks, then the last block merges them) before the evaluation's one sync, and the selection reads that token instead of downloading the 0.5 MB logits row and scanning it on the host | Token identical to the host scan (`attention_test` ties, NaN/inf, none finite; greedy hash `126bbc77`). `UD-Q2_K_XL` head end to next token's first kernel 200 → 80 us; tg256 19.90/19.91 → 20.34/20.32 tok/s |
| Decode | Up to 16 tokens' HC expand + collapse-norm (after the attention and after the routed sum) run in five 1024-thread workgroups per token instead of one: each expands a fifth of the columns, and the token's last workgroup rebuilds every thread's sum of squares in its column order before the block sum | Bit-identical (`hc_state_pass` at 1-17 tokens, greedy hash `126bbc77`). `UD-Q2_K_XL` per call 6.35 → 5.70 us (attention) and 6.54 → 5.25 us (routed sum); profiled token 49.42 → 49.29 ms; tg256 19.82/20.22 → 20.24/20.26 tok/s, within noise |
| Decode | The token is selected without computing the whole output head. A two-bit sketch of the head (186 MB) bounds every row's score; only the rows that can still be the largest compute their logit, with the head's own row code. Up to eight verification rows share one pass over the sketch. The probability of losing the true maximum is at most 2^-50 per row and input | Same greedy text. `Q6_K` head with a clear winner, us at 1 / 2 / 4 / 6 / 8 rows: 841 / 847 / 853 / 892 / 966, against 2,250-2,560 for the whole head at any of them |
| Sampling | A plain sampled request (temperature only) draws by key: the token is the argmax of `logit + T * g(key, token)`, with `g` seeded Gumbel noise, which has the softmax's distribution. The screen and the greedy path serve it unchanged, and the drafter proposes with the same noise. Grammar masks, top-k, top-p, min-p and penalties keep the earlier draw | A seed gives the same text with and without DSpark, but not the text earlier versions gave for it |
| Decode | Kernels that depend on one earlier kernel start without the queue's barrier and wait on a counter in device memory that the earlier kernel posts (`ds41_launch.hpp`): `o_a`/`o_b` to the HC expand, and the expand to the router, HC mix and shared expert. A kernel may only wait for launches ahead of it in its own queue. The HC mix no longer needs a side stream. Counting only `o_a`/`o_b` to the expand moved the 6.6 us gap behind the expand instead of removing it | Bit-identical (`mmq_typed` overlapped chains, 300 rounds; `hc_state_pass`; greedy text). `UD-IQ2_XXS` token 44.9 → 44.7 ms for the last step |
| Decode at depth | The indexer's scores of 1-4 tokens on the matrix cores, a tile layout proposed in [discussion 2643](https://github.com/gufo-org/gufo/discussions/2643). The FP4 codes are multiplied as 8-bit integers, so a dot product is exact; adding the four 32-dimension blocks is exact while the block exponents of query and key span at most 10 powers of two, and a tile that exceeds this uses the ordered sums of the kernel for short histories. Below 4,096 rows that kernel stays | Same bits (`candidate_mask`, against a host oracle with narrow and wide exponents). On a pair every search of 1-4 tokens up to 98,000 positions was scored by both kernels: 208 million scores, none differs, 8 of 125 million keys took the ordered sums. One token over 131,072 rows 0.491 → 0.068 ms, four 1.930 → 0.190. Pair, `UD-Q2_K_XL`, alternated, same text: 26,197 tokens plain 30.8-32.1 → 32.0-32.7 tok/s, DSpark 49.3-50.4 → 51.0-51.3; 96,728 tokens plain 30.7-30.8 → 31.6-31.8, DSpark 46.6-47.2 → 50.7-51.4 |
| Decode at depth | The indexer's top-512 pick for 1-4 tokens reads each score once, from 65,536 keys on or when the candidate blocks are known, also from [discussion 2643](https://github.com/gufo-org/gufo/discussions/2643). A workgroup holds 32,768 keys in registers and finds the 512th by three histogram passes; one more per token picks from those lists, or directly from the candidate blocks | Same picks in the same order (`candidate_mask`: ties, rows of -INFINITY, a last chunk shorter than 512, too few candidates). On a pair every pick up to 236,000 positions was made by both kernels: 6 million indices, the same ones on each rank, none differs. Pair, `UD-Q2_K_XL`, two alternated starts per build, same text: 234,776 tokens DSpark 46.7-47.2 → 48.6-49.4 tok/s, plain 30.1-30.2 → 31.1-31.5; 96,514 tokens within the noise; prefill unchanged |
| Streaming | While a resident model generates, a thread reads one page past the OS cache every 10 ms, until 250 ms after the last token (`drive_keeper.h`), as the expert store does for a streamed one. The drive falls asleep otherwise, and a cold Engram row takes 4.7 ms instead of 0.5 | At a 50 ms period, stalled tokens per 200 sampled ones 6-8 → 0-3, mean token 45.20-45.24 → 45.04-45.17 ms. 10 and 50 ms perform the same here (44.8-44.9 ms sampled at 0.3-0.5 ms per read); 10 ms covers drives that sleep after 30 ms. It cannot help while the drive itself is slow: at 1.5-2.3 ms per read, in the first requests after some model loads, sampled tokens averaged up to 46.7 ms |

With the sketch, keyed draws, unordered launches, draft widths and drive reads
together (December 24, 2026, two alternated pairs, same greedy text), tok/s:

| Setup | Greedy | Default sampling |
| --- | --- | --- |
| `UD-IQ2_XXS`, AR | 21.30 / 21.30 → 22.37 / 22.37 | 21.14 / 21.16 → 22.33 / 21.31 (slow drive) |
| `UD-IQ2_XXS`, DSpark | 36.79 / 37.28 → 38.74 / 38.88 | 35.56 / 35.83 → 37.27 / 36.78 |
| `UD-Q2_K_XL`, 160 GB expert cache, AR | 16.73 → 17.23; slow drive 14.25 → 15.06 | 17.80 / 17.98 → 18.53 / 18.51 |
| `UD-Q2_K_XL`, 160 GB expert cache, DSpark | 23.77 / 23.78 → 24.12 / 24.65 | 26.82 / 20.77 (slow drive) → 26.84 / 27.38 |

With the HC split, device argmax, fused attention and early embedding reads on
`UD-Q2_K_XL` (192 GiB host, December 2026): six chat requests
of 256 tokens over HTTP 19.07 → 19.65 tok/s on an alternated pair with a
rested drive; a second pair, run while the drive throttled random reads, is
inconclusive (16.67 → 18.47). `gufo bench` tg256 20.10 ± 0.21 → 20.24 ± 0.18,
within its spread. DSpark 29.26/29.58 → 29.90/29.70 tok/s, within noise.
Replies are identical throughout.

## Speculation

| Area | Retained | Evidence |
| --- | --- | --- |
| DSpark | Drafts verified with decode numerics: output never changes | Greedy +21% on a document, +61-67% on code (M5) |
| DSpark | Greedy width from the learned plain-step and draft cost, reset per request | Streamed chat +4-7% (E87, E99) |
| DSpark | Greedy and keyed cycles estimate each draft's acceptance from the confidence head and the draft's lead over the runner-up | Logistic fit over 1,792 full-width cycles of eight kinds of text; separate greedy and sampled fits agree |
| DSpark | The draft head is one bit a weight with a mean magnitude per 256 weights, and takes its inputs as 4-bit integers (`ds41_draft_head.hip.cpp`). Its scores and a 4-bit Markov table choose 256 candidates, which the exact head and Markov rows decide | Reads 88 MB instead of 186. The two hosts of the unequal pair, us at 1 / 5 / 10 / 20 rows: 831 / 978 / 1,107 / 1,417 → 386 / 417 / 568 / 830, and 809 / 904 / 1,008 / 1,293 → 380 / 414 / 536 / 794. 16,774 draft rows against the tokens that came: 73.19% accepted before, 73.44% now, 73.43% with the whole exact head |
| Prompt lookup | Up to 15 copied tokens verified in one 16-row batch | Repeated-source rename 58.5 → 67.6 tok/s (E15) |
| Prompt lookup | With DSpark, a fresh copy whose source lies in the current answer needs 24 matching tokens instead of 12; copies from the prompt and resumed copies keep their limits | Matches of 12 to 23 tokens from the answer kept 43 of 181 copied tokens in JSON and code (recounted from the traces; first given as 38 of 201), those from the prompt 252 of 252 in returned files. TP2 pair, DSpark, two alternated starts per build, tok/s: JSON 69.4 → 71.8 (each of four texts +1.2 to +5.4%), seeded JSON 71.3 → 74.6, short code 61.7 → 63.0 (each of four +1.2 to +2.8%); code at 23K and 95K +0.8%, within noise; prose and repetitive text at every depth within noise. Greedy text, seeded samples and logprobs as main, with and without DSpark. Short matches from the prompt in prose and code at depth still kept only 34 of 210. The rule first applied without a drafter too, where a copy displaces nothing: there it cost seeded JSON 9% (36.0 → 32.7, three alternated starts per build, every start slower) and greedy JSON 2% (33.1 → 32.4, all in one of four texts). Limited to DSpark, plain JSON is back at 33.1 and seeded JSON at 36.0, and DSpark's speed is unchanged |
| Prompt lookup | A match at least as long as its distance from the source is a loop: 12 tokens are enough in the current answer too, and the copy continues round the loop, up to as many tokens as matched, instead of ending at the last known token. Applies to greedy and seeded (keyed) requests, with and without a drafter | One host streaming `UD-IQ2_XXS`, 128-token replies that loop over two tokens, median decode of three alternated starts per build with DSpark: 4.46 → 2.18 s after 1,900 prompt tokens, 4.14 → 1.67 s after 12,000; without DSpark (two starts) 46-58% less time. Six repetitive but sound texts (tables, CSS, CSV, ASCII board, checklist) within noise with DSpark, 0-4% less time without. Same text throughout. Before, the 24-token limit had made the first case 9% slower than a limit of 12, but 4-6% faster in three other loops |
| Concurrency | One joint verification and one drafter pass for concurrent sessions | Mixed text C8 44.7 → 57.8 tok/s (E27, E42) |
| Sampling | Device draws for verification, top-p totals and grammar-masked selections | E12, E88, E131 |
| DSpark | The 2-32-token router (a verification's rows) loads each lane's 20 row words before its first product, keeping the product order, and routes each token in its own `route_kernel` block: the fused kernel's last block routed the tokens one after another | Router alone, 40 distinct 384 × 5120 matrices, µs per layer at 2 / 4 / 8 / 32 tokens: 62.3 / 89.2 / 144.5 / 208.9 → 36.3 / 36.6 / 43.6 / 154.1, bit-identical logits, ids and weights (1 token stays on its own kernel, 24.4 µs). One host, DSpark, 12 prompts alternated: 15.12 / 15.17 → 15.17 / 15.15 tok/s, identical hashes; that host waits on streamed experts. TP2 pair with the prefill changes, two servers each, alternated: greedy median 44.42 / 43.13 → 44.43 / 43.71 tok/s, sampled median 46.15 / 46.29 → 46.46 / 47.33; the router runs on a side stream, so verification barely waits for it |

## Streaming

| Area | Retained | Evidence |
| --- | --- | --- |
| Store | The expert cache, reads and prefetch moved into Gufo as its experimental expert store; the extension keeps the DeepSeek layout and policy | E124-E130 |
| Eviction | Use counts decaying over 2,048 tokens, victim by age / 2^class | E105 |
| Stages | 64-row demand stage, 96-row prefetch stage in alternating halves | E104, E119, E130 |
| Prefetch | Next-layer prediction for prompt batches (decode and verification predicted after a read stall until it was removed, then coordinated with demand reads, see Decode prefetch) | E31, E68 |
| Split launches | Resident experts' gate+up and down during the read stall, bit-identical | E135 |
| Sizing | The expert cache takes what the sessions and the prompt cache leave, above Gufo's host floor | E126, E128, E129 |
| Second drive | Optional `.expert-tails` file splits each miss across two NVMe drives | One cold miss 1.32-1.47 → 0.87 ms (E61) |
| Prefill | A streamed prompt needing more than one 2048-row pass runs 16,384-row wide passes (was 4,096 rows from 8,192 tokens): every pass re-read the uncached experts its rows route to. The pass keeps the cache checkpoints it covers (In-pass checkpoints) | Bit-identical 3K logits (one 3000-row pass against 2048 + 952). `UD-Q4_K_XL`, fresh server, real prompts: 4.5K system prompt 140 → 210 tok/s, 3.8K document 149 → 190, 7.4K code 172 → 302; expert reads 17-20 → 8-14 MiB/token |
| Wide rows | A wide map backs only the rows the prompt needs, and a cache release keeps the better ranked of equally scored seeded experts (slot order dropped layers 38-39 whole) | Bit-identical 3K logits (one partially mapped 3000-row pass against 2048 + 952). `UD-Q4_K_XL` real prompts: 210 → 227, 190 → 204, 302 → 340 tok/s; release 9.1 → 1.9-3.2 GiB |
| Readers | 32 expert read workers (was 16), as each waits on its upload | `UD-Q4_K_XL` real prompts 227 → 237, 204 → 212, 340 → 357 tok/s; tg512 8.41-8.51 → 8.48 (matched controls) |
| In-pass checkpoints | A streamed pass keeps the cache checkpoints it covers without ending there (`PrefillThrough`): at an even position 140 or more rows before the prompt's end the state holds no decoder-layer rows and no open compressor group, so it is the encoder layers' window rings at that position, copied aside as the pass runs, and a prefix of the row arrays. The 2048 grid stays inside the pass, optional checkpoints nearer the end move back to such a position, and each prompt offers one 256 tokens before its end for an edited last message | Streamed `UD-IQ2_XXS`, 3.1K/7.5K/15.7K prompts, alternating pairs: cold 7.5/9.0/13.8 and 7.3/8.9/13.6 s → 7.3/8.8/13.6 and 7.3/8.8/13.6 s with the grid alone, 7.6/8.8/13.6 s with the end checkpoint; an edited last message 7.3-7.5/8.2/12.9 s (nothing reused) → 5.8/5.3/5.5 s from the grid → 4.3/3.0/3.7 s from the end checkpoint. `UD-Q4_K_XL` edits 15.2/17.4/23.0 → 8.7/6.5/7.4 s, cold 18.2/22.2 → 17.9/22.3 s. `cache-edits` passes on both streamed builds (it reused nothing before), as do `cache`, `cache-depth`, `long-context`, `system-injection`, `state-edges` and `conversation` |
| Decode prefetch removed | Decode and verification batches (at most 16 rows) no longer prefetch the next layer's predicted experts after a miss; prompt batches still do | `UD-Q4_K_XL` real 4.6K-prompt code chat, identical text: DSpark 14.65 → 17.95 tok/s, plain decode 10.48 → 11.13; tg512 8.48 → 9.21. The prefetch used 21% of its reads and delayed demand reads; real prompts 228/208/353 → 229/203/352 tok/s |
| Decode prefetch | Decode and verification batches predict again, only in a layer that missed and without holding back demand reads: the router runs on the state with the next layer's pre-mix and norm, at most two experts are read with 24 reads in flight, and the next prepare adopts what it routes and abandons the rest | Streamed 1214 `UD-IQ2_XXS`, DSpark, greedy, five 300-token replies, identical text: 56 GiB cache 21.56 → 22.61 tok/s (read wait 18.4 → 15.0 ms/token), default 103 GiB cache 29.96 → 29.95. Predicting on every layer cost 4.5% before any read; 12 reads in flight 1.7% slower than 24, 32 reads or one or four experts no better |
| Decode prefetch reads in flight | The decode prediction's reads in flight follow the drives' rate measured while filling the cache, as many 512 KiB reads as they finish in 1.5 ms, instead of a fixed 24: each prefetched read queued ahead of a demand read delays it, and on one drive 24 left demand reads 20% slower per byte | 1214, twelve 256-token chat prompts, identical text, main → rule: `UD-Q4_K_XL` one drive (14 reads) 11.06 → 11.72 tok/s (+6.0%; 24 reads were −1.9%), agent replay 14.10 → 14.75 (+4.6%; 24 reads were −0.8%), with tails on a second drive (23 reads) 15.41 → 16.43 (+6.6%); `UD-IQ2_XXS` 80 GiB cache (23) 28.58 → 29.22 (+2.2%), default 103 GiB cache 32.45 → 32.50 (+0.2%) |
| Burst reads | A demand read phase of at most 128 MiB (seven experts) is cut into 512 KiB tasks instead of 1 MiB: the last commands of a burst leave the drive's queue emptying, and with 1 MiB tasks that tail was a quarter of one expert's read. 512 KiB is one drive command here (the kernel splits a 1 MiB read in two), so the drive sees as many commands as before. Larger phases, the seed and prefetch keep 1 MiB | `UD-Q4_K_XL`, routing trace of a 5.2K-prompt code chat, identical text: read stall for one missed expert 7.05 → 6.55 ms (median; the drive alone needs 5.0-5.3), two 12.3 → 11.7, three 17.7 → 17.0, four 22.8 → 22.3; decode reads 2.66 → 2.81 GiB/s. Fresh servers, four requests each: read wait per decode row 35.9, 36.9 → 34.1, 34.5 ms; prompts unchanged (225/251/175 against 229/251/173 tok/s) |
| Last-layer rows | A prompt evaluation drops the last layer's routes of the rows before its logit rows, which nothing reads after that layer | Identical 1500-token greedy reply; real prompts 229/203/352 → 237/206/361 tok/s |
| Engram rows | A 256 MiB set-associative cache of raw Engram rows (about 1.45M Q5_K rows, some eight long prompts' distinct rows) in host memory, allocated at load before the expert cache sizes itself; each row otherwise costs a 4 KiB page read | Identical 1500-token greedy reply; decode 11.05 tok/s either way; drive reads for Engram rows 16%, 22% and 41% fewer on three consecutive real prompts (1 GiB); DSpark 17.42 tok/s at 256 MiB, 17.49 at 1 GiB, 17.44 without, identical text |
| Wide gate (superseded by the cost model below) | A wide pass runs only when the narrow passes so far measured at least 12 MiB of expert reads per row over 256 rows, and their read wait saved over the rest of the prompt is more than twice the cost of mapping the wide rows (and re-reading what the map evicts), at the measured map and seed read rates. Otherwise the prompt stays on 2048-row passes and logs `event=wide_prefill_skip` | `UD-IQ2_XXS` reads 2.0-2.6 MiB/row and `UD-Q4_K_XL` 17-20; the CI's 128 GiB Strix Halo maps GTT at 0.6-0.8 GB/s, where a wide map of a 12K-token cold `UD-IQ2_XXS` prompt made it slower than main. With 62 GiB pinned and a 94 GiB cache (the CI's budget): 10.09-10.23 s against main's 10.12-10.32 s |
| Victim rescan | When a rebuilt victim list holds only the batch's protected hits (after the seed every keep value ties, and the lowest slots are layer 0's seeded experts), it is rebuilt once without them instead of staging the misses in emergency rows | `UD-Q4_K_XL` (one drive, default cache, 38% of the expert bytes), a cold 15,255-token first prompt: main failed 3 of 4 fresh servers (HTTP 500 `unable to stage a missed expert`, once a `hipMallocAsync` abort), this change 4 of 4 at 95.3-96.1 s (main's run 96.0 s); `UD-IQ2_XXS` default and 45 GiB caches unchanged (14.5 and 36.0-36.4 s), identical replies |
| Wide gate, first pass | With fewer than 256 measured rows the gate refuses for one 2,048-row pass only and asks again: a step takes up to 16,384 rows, so a cold prompt of that length was one step, refused at its start, and never asked again | Cold 15,255-token first prompt, identical replies: `UD-Q4_K_XL` (38% of the expert bytes cached) prefill 95.3-96.1 → 40.0-40.2 s, the same prompt then three short ones 162 → 105 s; `UD-IQ2_XXS` 45 GiB (31%) 36.0 → 18.7 s, 67 → 49 s; `UD-IQ2_XXS` default (70%) refuses again, 14.5 s either way. The long prompt's own reply decodes 12% slower on `UD-Q4_K_XL` (the wide rows hold expert cache), the next requests 9-10% faster |
| Wide gate, cold coverage (superseded) | Before 256 rows are measured, a cache holding at most half the expert bytes estimates the default passes' reads as 0.25 × miss share × all expert bytes / 2,048 per row and decides on that; the 12 MiB/row floor and the cost margin still apply | The estimate is below what default passes read over a cold 15,255-token prompt: 21.0 against 31.6 MiB/row on `UD-Q4_K_XL`, 12.6 against 18.0 on `UD-IQ2_XXS` at 45 GiB (5.5 against 5.8 for the first pass at the default cache, where it does not apply). Prefill against the first-pass gate, identical replies: `UD-Q4_K_XL` 40.0-40.2 → 30.2-30.3 s, `UD-IQ2_XXS` 45 GiB 18.7 → 15.4 s, default unchanged |
| Wide gate, cost model | Wide passes run when the default passes they replace cost more than twice what the wide rows cost. A default pass costs its read wait, the mean of the passes of 1,024 rows or more measured so far and before the first a quarter of the bytes the cache misses at the seed's read rate, plus 0.2 s of compute. A cache of 90% of the expert bytes or more keeps default passes. This replaces the bound of 12 MiB read per row, which refused savings of 8-25 s for under 0.1 s of mapping once the first measured passes were long ones | Predicted against measured savings with 92 GiB of `UD-IQ2_XXS` cached, 5,427 / 8,247 / 12,901 tokens: 3.9 / 7.3 / 10.6 and 3.9 / 7.7 / 9.9 s. A fresh server whose first prompt has 12,901 tokens, then 5,427 and 8,247: main 37.8, 16.3, 21.2 s → 12.5, 9.1, 10.1 s, identical replies. After a short first prompt, where the old bound accepted by its cold reads per row: 8.7 / 10.2 / 11.3 → 8.6 / 10.1 / 11.1 s; level with 70 GiB of the host held (7.5 GiB free). `UD-Q4_K_XL`, 60% cached, first prompt of 8,247 tokens: 36.2 → 26.8 s, 99 → 70 GiB read. `UD-Q2_K_XL`, 95% cached, 58,110 tokens without the 90% rule: 123.3 → 124.0 s and the next replies 16.4 → 14.9 and 17.1 → 16.3 tok/s |
| Small GPU heap | On a GPU heap smaller than host memory (a low GTT limit) the expert cache is managed memory outside the heap and cannot make room for batch scratch. Default passes take 4,096 rows there only if the scratch fits beside the state of every session, the store's prefetch stage and a 960 MiB reserve, else 2,048; wide passes run only if they leave the reserve | `UD-Q4_K_XL`, 262,144 context, DSpark, a 20 GiB heap emulated by an allocation shim that matches a real host's load figures (19,003 MiB with 2,048 rows, 20,107 with 4,096) and holds back the 789 MiB that HIP does not report there. 4 sessions: 4,096 rows aborted on the first prompt, now 2,048 rows and it serves. 1 session keeps 4,096: first prompt of 3,719 tokens 39.3 s on main → 24.9 s, 114 → 79 GiB read |
| Narrow admission | The cache's admission threshold counts at most 2,048 of a pass's rows (`narrow_rows`), so a wide pass admits like a narrow one | A wide pass's threshold of `tokens/32` left the follow-up turn's experts unadmitted and raised its misses |
| Phase wakeups | A demand read phase wakes only as many of the 32 workers as it has tasks, and ends once they finished and no prefetch task is in flight; the workers left asleep wake after it for the resumed prefetch | 32 workers that all woke for each phase queued on the pool's lock ahead of the launching thread: the follow-up turn after a 12K `UD-IQ2_XXS` prompt 663-668 → 711-767 ms against 16 workers. Now 639-761 against main's 662-758 (median 685-704 against 714-721). Leaving the woken workers asleep after the phase cost a cold 1500-token prompt 12% (less prefetched) |
| DSpark bound | A drafted cycle's measured time bounds the learned plain-step cost from above: verifying drafts evaluates more rows than a plain step | A stale plain-step cost from the long prompt's slow steps kept drafts that verified nothing looking profitable: decode after a 12K `UD-IQ2_XXS` prompt 24.5-24.8 → 25.3-25.6 tok/s against main, identical greedy text |

**Prefill is power-limited on the 192 GiB host.** The package draws about 150 W
for the first seconds of a prompt and then holds 120 W, where the GPU runs
prefill at 2.6 GHz (decode, bound by memory, at 2.95). From then on a kernel is
worth its energy: removing instructions, bytes or whole passes speeds a
prompt up, while hiding latency mostly lowers the clock. Two kernel changes
that measured −20% and −10% in short loops moved whole prompts by 0.1-0.3%.
Time prefill kernels after 10 s of load, and trust the end-to-end A/B.

The `UD-Q4_K_XL` host's drive (one DRAM-less AirDisk 2TB, 40 MiB host memory
buffer, PCIe 4.0 x4, dm-crypt) throttles itself. Random direct reads run at
3.3-3.5 GiB/s, then drop to about 1.2 GiB/s for 65-75 s (and to about
0.7 GiB/s when pushed on), whatever the command size: 512 KiB commands then
take 20-27 ms instead of 5-6, with the queue full and the CPU idle. It is the
drive, not Gufo or the file system: plain 32-thread `pread` loops reproduce it
with no server running. What brings it on is the number of commands served
and how warm the machine is, not the bytes:

- 128 KiB reads at 24K commands/s: after 1.2M commands (50 s) just after a
  server run, after about 1.7M (70 s) from a rested drive; fast again for only
  about 20 s between episodes.
- 4 KiB reads at 63K commands/s: after 0.64M commands (16 s, 2.4 GiB read).
- 1 MiB reads (7K commands/s of 512 KiB at 3.5 GiB/s): none in 100 s, and no
  seed of 162 GiB slowed on a rested drive.
- A rested drive took 0.6M 4 KiB reads in 5 s or in 60 s, and 0.93M 128 KiB
  reads in 75 s, without slowing.

The drive reports 53-59 °C throughout, fast or slow, against a 90 °C limit; a
byte-rate cap in two steps that lasts about a minute and comes sooner on a
busy machine reads like the controller's thermal throttling, which needs root
(`nvme smart-log`, thermal management counts) to confirm. A long prompt is
about 125K expert commands and 180K Engram page reads in 20 s. Three
five-request runs on fresh servers back to back went two clean and the third
through one episode (a 5.2K-token prompt at 116 instead of 229 tok/s, and the
reply after it). Compare prompt runs only when the log's read wait per token
matches the control (about 3.0 ms for the 4.5K-token prompt).

## TP=2 pair

Measured December 15-16, 2026 on two Strix Halo hosts (128 GiB each) joined by
USB4 RDMA, `UD-Q2_K_XL`, greedy, 12 prompts × 400 tokens unless noted;
prefill at 2,817 / 7,934 / 28,499 tokens (3K / 8K / 32K). "One host" streams
its experts, since 185.8 GiB does not fit. Every retained row kept greedy
output identical to one host ([QUALITY.md](QUALITY.md#tp2-exactness)); the
setup is in [ROCM.md](ROCM.md#tp2-pair).

From the evening of December 28 the GPUs of both hosts reported 100% busy at
full clock without any process, one until the middle of December 29 and the
other until a restart that evening. The cause is unknown. Rows measured in that
time compare builds that ran under the same conditions; their absolute speeds
may differ from later ones.

| Area | Retained | Evidence |
| --- | --- | --- |
| Split | Exact row split: each rank computes its rows of every split tensor and the ranks join their column blocks, so both hold one host's output bit for bit | No precision gate needed; hashes equal on every run |
| Experts | Each rank whose half fits keeps its rows of every routed expert resident, read once at load; one that does not fit streams its rows | Decode per prompt: one host 9.2-12.2, streamed TP 10-13, resident TP 17.7-19.2 tok/s (alternated, 6 prompts) |
| Experts | A rank whose half does not fit streams its own rows: one contiguous range per expert and tensor, spaced by the whole expert. Each rank decides alone; the exchanges are the same either way, and the shared-row gather leaves before the rank waits for missing experts | December 26, `UD-Q4_K_XL`, a 192 GiB host (half resident) and a 128 GiB host (11,922 of 15,360 half experts cached), against the 192 GiB host alone ([numbers](BENCHMARKS.md#unequal-pair)) |
| Experts | Routed gate and up rows move to the rank with more memory, and shared rows back to keep decode even (`ds41_tp_split_rows`) | December 26, same pair, AR: 78% → 99.7% of the smaller host's experts cached, no expert reads left; decode 18.9-20.5 → 22.5-23.7 tok/s with the next row, a 51-token prompt's prefill 12 → 117 tok/s. Hashes equal one host's, both role assignments |
| Experts | Rows of both down projections move too, for what a 10 GiB gate and up block would not fit | December 26, same pair, DSpark (drafter on the larger host): 14,011 → 14,550 of 15,360 experts cached; prefill 3,331 tokens 665 → 1,194, 12,152 tokens 1,395 → 1,654, 38,896 tokens 1,842 → 1,958 tok/s; decode 24.7-37.0 → 27.1-38.5 tok/s. Same hashes. The FP16 matrix kernel gives the same bits for a slice that ends in a 128-row block |
| Loading | Each rank reads its own rows only, instead of every row of the experts it shares. Batches of 64 MiB go through staging memory and are packed there while others are read. The rank that would need longer has its peer read batches for it (`ds41_tp_share_load`), and the drafter loads beside the experts | December 27, unequal pair, `UD-Q4_K_XL`, whose SSDs read 6.6 GB/s and 1.4-3.3 GB/s (it slows down when hot): ready after 146-149 → 38 s, with a drafter 245 → 38 s, 90 of the larger host's 164 GiB from its peer. The two SSDs alone need 32 s for these bytes. Two kernels were the difference between 52 and 35 s: packing 62 MiB took 12 ms and its checksum 25 ms while each thread read a row of its own; with neighbouring threads on neighbouring bytes 0.65 and 0.29 ms |
| Engram | Each rank reads some of a token's 24 Engram columns, in proportion to its drive's random read rate, and the pair gathers them (`ds41_tp_engram_columns`) | The pair's drives read 146,000-169,000 and 12,000-50,000 random rows/s, so the slow one limited new prompts to about 800 tok/s. Table dropped from the page cache, both rows against the equal split: 3,331 tokens 445 → 1,479, 12,152 tokens 624 → 1,804, 38,896 tokens 559 → 1,982 tok/s |
| Experts | One lock around each expert copy's submission (`hipMemcpyAsync` and its event) in the read pool. ROCr publishes copies in the order they were reserved, so parallel submitters spin until their turn; a pair keeps its threads off the link's interrupt CPUs, which left 31 of 32 read workers spinning on fewer CPUs than workers | Filling a 102 GiB cache on one host: 32 CPUs 17.3-17.7 → 16.8-17.0 s (with blocking events), 12 CPUs over 100 s → 18.3-19.0 s. Blocking events alone did not help, nor add to the lock |
| Split | The smaller host of an unequal pair takes the whole shared expert's gate and up, since the other holds more routed rows. Each part between two exchanges must take both ranks the same time; equal totals over a layer are not enough | December 27, unequal pair: 0 + 2,304 shared rows beside 1,536 + 768 routed. Moving `o_b`'s rows as well made both parts it touches longer |
| Decode | A pair works through its exchanges: the hyper-connection mix and the read-ahead run while rows cross the link, and the launches that need only those rows wait for them on the device instead of for the exchange's launch to retire | December 27, unequal pair, greedy, one user: with every decode change of this table and of the one above, 23.3 → 33.5-35.3 tok/s. Same text and log probabilities |
| Decode | Each rank selects its best token, or its best draw, from its half of the output head and the ranks exchange only those keys, instead of gathering 517 KB of logits | A plain draw uses the noise of one host, so a pair's sampled text is one host's, with and without DSpark |
| Link | The device is touched every 25 us while a rank waits for the other, on the exchanges and on the control link: the USB4 controller sleeps after ~60 us without traffic, and the next send then takes 15-22 us longer | Rank 1 polls the control link for up to 2 ms before it sleeps on it, since the next step usually arrives ~100 us after the last |
| Link | Each connection sends one 64 KiB message each way before the ranks load. The USB4 driver allocates 2 MiB of contiguous memory per cable and direction at the first message that needs it, and a message up to 4 KiB uses one cable only | Without it, a streaming rank 0 broke the pair at its first 3,331-token prompt (`page allocation failure: order:9` in `tbv_dmabuf_tx_work`, then `Work Request Flushed Error`); with it, the same prompts up to 38,896 tokens ran on both role assignments |
| Decode | Small matvecs are read ahead whole, and so are the experts that the layer's own input suggests before the router has run, for one row and for a verification's | December 27, unequal pair, plain: +2.8% together (+2.0% and +0.9%) |
| DSpark | A verification's small kernels run beside its matvecs, as a plain step's do: the compressor's and indexer's rows in one launch each beside `q_b`, the exchange's columns over several workgroups | December 27, unequal pair, 400 greedy tokens: code 42.6-46.1 → 49.0-51.5, story 33.3-37.0 → 37.2-39.6 tok/s, same text |
| DSpark | The drafter's pass: the one-bit head, one kernel per Markov selection instead of two, the new features projected and stored in five launches instead of thirteen, and a read-ahead of its own that starts at the end of the verification | December 27: 4.60 → 4.10 ms |
| DSpark | One session's block has three rows, four or five while its last blocks were accepted that far. A block's attention is not causal, so the first drafts lose a little without the rows behind them | December 27, 28 texts: draft 1 / 2 accepted 73.9 / 70.6% with five rows, 73.6 / 70.1% with three. Drafter median 4.10 → 3.70 ms; story 36.8-39.9 → 37.9-41.2 tok/s, code unchanged (49.0-52.7) |
| DSpark | One host keeps five rows in every block, starts from its own verification times and reads ahead for one and two rows only. The read-ahead, the short blocks and the time estimates tuned on a pair made its verifications of two to five drafts 3-6 ms longer and cut its drafts short | December 27, `UD-IQ2_XXS` on the 192 GiB host, main / the pair's settings / its own, same text: code 37.3 / 35.4-36.6 / 38.7, 3.3K prompts 27.9 and 34.5 / 27.5 and 32.7 / 28.1 and 35.3, seeded 25.2 / 25.0-25.2 / 26.0 tok/s; a 16-token reply 38.5 / 35.6 / 34.9, as its first blocks go too wide. Two drafts verify in 69.1 ms with one and two rows' read-ahead, 72.4 with every row's; on the pair every row's gives 52.6-52.9 instead of 49.7-51.1 tok/s |
| Prefill | A prompt's first pass keeps the pair's full 8,192 rows. A cap of 2,048 rows, meant for one host waiting for Engram rows, split a 2,821-token prompt into 2,048 + 773 rows and a 7,943-token one into 2,048 + 5,895, and a pass costs about the same whatever its rows | With the cap (another pair, warm repeats): 1.64 → 1.78 s and 3.79 → 3.91 s, so 120-140 ms at either length. The cap is gone for a pair, not yet timed on one. The dense FP16 kernels of the same change are not slower at a rank's halved shapes: 5-8% less time per layer at 2,821, 7,943 and 8,192 rows on one GPU, `Q8_0` and `Q6_K`, same hashes |
| Link | The communicator's device blocks in its host waits instead of spinning (`hipDeviceScheduleBlockingSync`): HIP's spinning host waits held off the per-CPU work that completes USB4 transfers | Pipelined ≤ 64 KiB exchanges, p99 1-8 ms → 80-350 µs; p50 unchanged at 17-40 µs |
| Link | Every message up to 32 KiB travels at 32 KiB: the USB4 driver keeps its receive credit only for a send of the previous send's length, and a length change costs a release, a handshake round trip and a 1-2 ms sleep when the peer is busy | Decode 18-19 → 23.5-24.1 tok/s |
| Prefill | Passes of 8,192 rows under TP (one host keeps its own widths) | 4,096-row passes 1,313 / 1,552 / 1,712 → 1,323 / 1,555 / 1,788 tok/s; costs ~3 GiB of host memory per rank |
| Prefill | Each gather site splits its rows in two halves: half A's gather leaves while half B computes, and each half's FFN close starts when its sums arrive | Before: 1,084 / 1,377 / 1,512; attention + MoE halves 1,310 / 1,507 / 1,662; + the sd gather and HC pass in halves 1,313 / 1,552 / 1,712 tok/s. Rule found on the way: a started gather's own rows must stay intact until it finishes (the first attempt overwrote them and changed the output) |
| Prefill | Routed FP16 tiles of 128 slots when the experts average 64 or more slots each (also on one host) | Kernel, `IQ2_XS`, 64 → 128 slots: 2,816 rows 39.2 → 40.3 ms, 4,096 55.3 → 51.6, 6,144 79.0 → 69.5, 8,192 101.7 → 93.6; pair 1,323 / 1,555 / 1,788 → 1,358 / 1,548 / 1,831 tok/s; one host unchanged within 1.9% |
| DSpark | The drafter runs on the rank with more memory left and shares each block over the link; both ranks verify the same rows | 12 prompts 26.0-39.4, median 32.1 tok/s against plain TP ~24 |
| Link | Within one model call, every message up to 1 MiB travels at the longest padded length the call has sent so far: a verification's 2+ rows push the shared and routed mid exchange past 32 KiB, and its length alternating with the 32 KiB exchanges twice per layer lost the driver's receive credit 80 times per forward | Verification by draft width (1-5) 55.2 / 74.0 / 79.6 / 86.5 / 94.1 → 51.9 / 59.4 / 65.7 / 72.6 / 79.2 ms. Alternated base / fix / base / fix: DSpark median 32.1 / 39.4 / 32.3 / 39.4 tok/s, per prompt +3.8 to +27.3%; plain decode and prefill within 3.3% (plain decode never exceeds 32 KiB) |
| Prefill | The pair's RAM cache plans grid checkpoints only at pass ends and halves of 8,192-row passes (`grid_on_pass_ends`, as for Loom): the pair could not capture inside a pass (it can since December 29, below), so a grid checkpoint every ~2,048 tokens cut each 8,192-row pass in four and repeated its routed expert reads | December 17, three requests per size, alternated: 1,296-1,402 / 1,603-1,621 / 1,864-1,868 → 1,496-1,549 / 1,857-1,859 / 1,863-1,871 tok/s; with the cache off the old build already reached 1,553-1,600 / 1,872-1,925 |
| Prefill | The routed mid gather in parts of the expert-sorted rows: `ds41_v41_routed_f16_range` runs the tiles holding a range of the plan's rows and stores the gate/up rows in plan order, so each part's gather leaves while the next part's gate/up runs, and the down projection runs per part as its rows arrive. Same tiles and products as one launch, so results are unchanged. The ranged, sorted kernel is its own template build: a first version that shared one build with the full-range launch prefilled the 12,024-token prompt 4-5% slower on one host (642-646 against 668-680 tok/s); with separate builds one host gave 663-688 against 666-669, alternated | 1,540 / 1,858 / 1,867 → 1,584-1,594 / 1,915-1,924 / 1,921-1,927 tok/s; rank 1's exchange waits at ~30K tokens 3.8 → 2.85 s |
| Prefill | A pair leaves the mHC state out of memory between the attention's close and the FFN's, as one host does. Each half of the gathered sums closes its own rows from the state both closes start from, and the projections take the FP16 rows that the state passes store | December 28, bit-identical (`hc_state_pass`, summed cases; same greedy text, logprobs and seeded samples as main, plain and DSpark). Pair, `UD-Q2_K_XL`, three alternated starts per build after a warm-up, medians and range in tok/s: 2,554 tokens 1,762 (1,619-1,766) → 1,792 (1,723-1,798), 7,676 tokens 2,134 (1,778-2,140) → 2,167 (2,133-2,180), 25,253 tokens 2,115 (1,986-2,136) → 2,170 (2,142-2,175), 99,574 tokens 2,053 (2,052-2,054) → 2,082 (2,079-2,100): +1.4 to +2.6% |
| Prefill | A pair divides a pass's token rows for the attention inputs that both ranks computed in full: `q_a`, KV and their norms, the compressor's inputs, and the indexer's queries, scores and top-512 picks. Each rank computes its half and receives the other's while `q_b` runs. The split comes from the pass length alone. The rejected query-row split moved the attention itself, which the ranks already share by heads; this one removes repeated work | December 28, bit-identical (each of these kernels treats its rows independently; `distributed_tp_queue_gather_test`; same greedy text). Pair, `UD-Q2_K_XL`, two alternated starts per build after a warm-up, medians in tok/s: 2,554 tokens 1,777 → 1,810, 7,676 tokens 2,155 → 2,197, 25,253 tokens 2,152 → 2,222, 99,574 tokens 2,083 → 2,199: +1.9 to +5.5% |
| Prefill | Each rank of a pair keeps the mHC state of its own half of the token rows through the encoder layers, in passes of 1,024 rows or more: state passes, router and Engram projection run on those rows only. Attention output and routed sums cross once, straight to the rank that keeps the row; the FFN's normed FP16 rows and the routes are exchanged whole. The compressed keys and the 140 rows that the decoder layers replay are shared at the replay boundary | December 28, bit-identical (`distributed_tp_queue_gather_test`; same greedy text, logprobs and seeded samples as main, plain and DSpark). Same runs as the row above, medians and range in tok/s: 2,554 tokens 1,810 → 2,013 (2,007-2,037), 7,676 tokens 2,197 → 2,513 (2,504-2,518), 25,253 tokens 2,222 → 2,507 (2,486-2,508), 99,574 tokens 2,199 → 2,455 (2,410-2,500): +11 to +14%, and +13 to +18% for both changes. Plain decode unchanged |
| Prefill | In a divided pass, the shared expert's gate and up take a rank's own rows while the peer's FP16 input rows cross the link, and the peer's rows while the routes do. Before, both exchanges were waited for first. A rank that streams its experts keeps the old order: its host waits for the routes | December 28, same greedy text and logprobs. Pair, `UD-Q2_K_XL`, two series of two alternated starts per build, medians and range in tok/s: 7,379 to 7,676 tokens 2,495 (2,487-2,505) → 2,515 (2,514-2,522) and 2,515 (2,501-2,527) → 2,540 (2,507-2,554), about 25,700 tokens 2,500 (2,492-2,505) → 2,516 (2,498-2,531) and 2,514 (2,483-2,528) → 2,537 (2,526-2,553). A gain of 0.5-1%: higher in every alternated pair, but most ranges touch |
| Prefill | The join of the two ranks' column blocks after a wide exchange copies 16-byte vectors where blocks and rows are whole ones, instead of 2 bytes at a time with a 64-bit division for each | December 28, same bytes (`distributed_tp_gather_test`). Over the row above, two alternated starts per build, medians and range in tok/s: 7,379 tokens 2,540 (2,507-2,554) → 2,573 (2,561-2,583), 25,711 tokens 2,537 (2,526-2,553) → 2,573 (2,570-2,581), so 1.3-1.4%. Independent of the ranks' relative speed |
| Prefill | A pair's `o_a`, `o_b` and routed gate/up projections write this rank's columns straight into the joined rows (an output stride in the two FP16 kernels); staging reads them there and the join stores only the peer's columns. The shared SwiGLU rows and the feed-forward sums still use the scratch rows | December 28, same bits (`mmq_typed_test`, `distributed_tp_gather_test`). Over the row above, two alternated starts per build, medians and range in tok/s: 7,379 tokens 2,533 (2,500-2,578) → 2,585 (2,551-2,597), 25,711 tokens 2,547 (2,531-2,566) → 2,577 (2,568-2,590). By the starts' medians 1.7% and 1.3%, every pair positive. Independent of the ranks' relative speed |
| Prefill | A pair's shared SwiGLU rows cross the link as FP16, half the bytes, written in place in the joined rows; their only reader, the shared down projection, rounded them to FP16 before | December 29, same bits (`mmq_typed_test`: 4.7 million values against the FP32 rows rounded afterwards). For slower links: with every exchange held to 1.75 GB/s, two alternated starts per build, 7,379 tokens 1,454 (1,428-1,457) → 1,516 (1,515-1,516), 25,711 tokens 1,492 (1,489-1,494) → 1,537 (1,533-1,539) tok/s. Not resolvable on the unrestricted link: 2,585 → 2,592 and 2,588 → 2,600, ranges overlap. The FP32 product needs a barrier before the conversion: fused with it, 16 of 345,600 values differed by one bit |
| Prefill | A pair captures its checkpoints inside a pass, as one host does, instead of ending the pass there. The prefill instruction carries the positions, both ranks keep the window rows, and each copy rank 0 asks for names the kept checkpoint (pair protocol 34). Positions stay at pass ends and halves; 42 MB per rank, allocated at the first use | December 29, two alternated starts per build, medians and range. 7,379 tokens 2,572 (2,484-2,624) → 2,599 (2,578-2,619), 25,711 tokens 2,584 (2,558-2,611) → 2,650 (2,620-2,660) tok/s. The 25,711-token prompt again with one edit, restored from a checkpoint kept inside a pass: 2,315-2,540 → 2,463-2,638 tok/s over five edit positions, 2.8-6.1% faster each. DSpark starts: 7,379 tokens 2,571 → 2,521 and 25,711 tokens 2,588 → 2,601, ranges overlap, so first prompts gain at most a little; edited ones 2.5-5.8% again, every pair of starts positive. Same text, logprobs and restored tokens. A prompt given up during its first or second pass now leaves that pass's end to restore, 8,192 or 4,096 tokens more than before, because the pass no longer stops halfway |
| Prefill | Attention's FP16 output rows and `o_a`'s FP16 output rows lie 64 values (128 bytes) further apart. Packed, they start at multiples of 16 to 64 KiB, and the matrix kernel that reads 128 of them side by side is slower. One host and pairs; the FP16 rows use half of their buffers, so no memory is added. With an adapter `o_a`'s rows stay packed | December 29, same bits (`mmq_typed_test`, `attention_test`, `distributed_tp_queue_gather_test`). Kernels alone, 4,096 rows: `o_a` `Q8_0` 4.56 → 3.56 ms, as FP8 levels 4.35 → 3.88, one host's eight groups at 2,048 rows 4.38 → 3.73; `o_b` 5.02 → 4.67. Gaps of 32 to 512 values give the same. Pair, plain, four alternated starts per build of six prompts each, medians and range: 7,379 tokens 2,598 (2,566-2,617) → 2,624 (2,596-2,645), 25,711 tokens 2,650 (2,632-2,659) → 2,676 (2,663-2,687) tok/s: 1.0% each, every pair of starts positive. Attention's rows alone gave 0.1% and 0.6%, ranges overlapping. DSpark 2,567 → 2,632, 2,630 → 2,660 and at 98,305 tokens 2,528 → 2,545. One host 420 → 425 and 775 → 784, ranges overlap. Same text and logprobs in all of them. No gain from a gap between the rows that the routed gate/up, `attn_q_b` or the shared down projection read; the shared gate/up would gain 5.5% (about 0.15% of prefill), but its input rows cross the link packed |
| Decode | On the layers that build or query the index, the compressor's and indexer's BF16 matvecs run beside `q_b` too. Those chains took the ordinary launches before, one after another, whenever one of their weights was BF16, as all of them are in `UD-Q2_K_XL` | December 29, same bits (`attention_test`: a chain of two BF16 products against ordinary launches), same text, logprobs and seeded samples as main. Pair, two alternated starts per build, medians and range in tok/s: plain, six short prompts 32.5 (31.5-35.4) → 32.9 (32.0-35.7), each prompt +1.2 to +2.1%; at 23,492 tokens 31.4 (31.1-31.7) → 31.5 (31.4-31.6), not resolvable. DSpark, short prompts 53.9 → 54.9 by the median and +0.7% by the geometric mean, single prompts +0.1 to +2.8%; at 23,492 tokens 46.9 → 46.9. One DSpark start with about 46,000 forced evictions of the GPU queues gave the same 49 replies; it cannot show that no queue stops, because the next eviction, 5 to 30 ms later, frees a stopped queue |
| Prefill and decode | The five changes of December 28 for a pair together: index scores, top-512 pick, mHC state in registers, divided attention inputs, divided mHC state | Same greedy text and seeded samples as main. Pair, `UD-Q2_K_XL`, 262,144-token context, two alternated starts per build and mode, medians and range in tok/s. Prefill, plain starts: 2,554 tokens 1,658 (1,656-1,676) → 1,878 (1,876-1,903), 7,676 tokens 1,973 (1,967-1,986) → 2,289 (2,261-2,295), 25,253 tokens 1,982 (1,975-1,990) → 2,310 (2,302-2,315), 99,574 tokens 1,939 (1,929-1,950) → 2,319 (2,318-2,320), 233,380 tokens 1,795 (1,790-1,799) → 2,229 (2,226-2,232). Plain decode: 99,574 tokens 29.6 (29.5-29.7) → 31.2 (31.1-31.3), 233,380 tokens 27.6 (27.4-27.9) → 30.6 (30.2-31.0). DSpark: 99,574 tokens 50.8 (50.5-51.1) → 54.0 (53.6-54.3), 233,380 tokens 44.5 (44.1-44.9) → 50.1 (49.3-50.9). Decode up to 25,253 tokens is within the noise |
| Prefill and decode | The changes of December 28 and 29 for a pair together, up to the checkpoints inside a pass: the five above, the shared expert beside its exchange, the 16-byte join, projection columns written in place, FP16 shared expert rows, checkpoints inside a pass. The gap between attention's rows, the BF16 matvecs beside `q_b` and the 24-token rule for copies came later | Same greedy text and seeded samples as main. Pair, `UD-Q2_K_XL`, 262,144-token context, two alternated starts per build and mode, medians and range in tok/s. Prefill, plain starts: 2,554 tokens 1,744 (1,743-1,749) → 2,096 (2,041-2,107), 7,676 tokens 2,111 (2,107-2,124) → 2,568 (2,548-2,578), 25,253 tokens 2,097 (2,093-2,100) → 2,590 (2,577-2,601), 99,574 tokens 2,018 (2,018-2,018) → 2,509 (2,507-2,512), 233,380 tokens 1,858 (1,856-1,859) → 2,375 (2,371-2,380). Plain decode: 25,253 tokens 31.3 (30.5-31.4) → 31.8 (31.5-32.1), 99,574 tokens 29.7 (29.4-30.0) → 31.3 (31.2-31.5), 233,380 tokens 27.8 (27.8-27.8) → 30.4 (29.8-31.0). DSpark: 25,253 tokens 48.3 (47.1-48.5) → 49.1 (48.8-49.5), 99,574 tokens 51.7 (51.3-52.0) → 56.2 (55.9-56.4), 233,380 tokens 45.4 (45.0-45.8) → 53.2 (52.6-53.9). Decode at shorter lengths is within the noise. One plain reply of the branch at 7,676 tokens ran at 26.1 instead of 31-32: the GPU queues of one host were evicted for 1.2 s during it |
| Prefill and decode | All prefill and decode changes of December 28 and 29 for a pair together, including the gap between attention's rows and the BF16 matvecs beside `q_b` | Same greedy text as main. Pair, `UD-Q2_K_XL`, 262,144-token context, plain, two alternated starts per build, both GPUs idle at rest, medians and range in tok/s. Prefill: 2,554 tokens 1,727 (1,713-1,739) → 2,058 (2,031-2,075), 7,676 tokens 2,074 (2,064-2,085) → 2,506 (2,492-2,527), 25,253 tokens 2,065 (2,057-2,068) → 2,522 (2,510-2,538), 99,574 tokens 1,993 → 2,421 (2,416-2,425), 233,380 tokens 1,824 → 2,316 (2,309-2,324). Decode: 25,253 tokens 31.1 (30.8-32.0) → 32.1 (31.4-32.7), 99,574 tokens 28.8 → 31.3 (31.2-31.4), 233,380 tokens 27.8 → 30.9 (30.6-31.3); at shorter lengths within 1%. Main's two longest prompts are one request each: an hourly backup on one host voided the other start's. Repeated on December 30 with the fixes for short passes and divided index scores, 7,379 tokens, four alternated starts of ten requests per build: prefill 2,086 (2,052-2,118) → 2,561 (2,517-2,609), plain decode 31.6 (30.4-32.0) → 32.1 (31.3-32.4) |
| Decode | The same changes by kind of text, with the 24-token rule for copies | Same greedy text as main. Pair, `UD-Q2_K_XL`, December 30, 139,264-token context, one start per build and mode, four texts of 450 tokens per cell, tok/s without and with DSpark. Prose: short 32.1 → 32.4 and 39.0 → 39.4, 26K context 30.8 → 31.8 and 38.4 → 40.1, 78K 29.7 → 31.7 and 35.3 → 37.6. Code: short 32.3 → 32.6 and 63.1 → 63.9, 23K 31.3 → 32.2 and 52.4 → 55.4, 79K 30.7 → 32.3 and 48.6 → 53.1. Repetitive: short 66.2 → 66.6 and 102.3 → 101.3, 24K 100.4 → 106.3 and 110.0 → 116.2, 79K 91.9 → 104.2 and 97.9 → 111.7. Short chat 32.1 → 32.5 and 42.9 → 42.6, short JSON 32.6 → 32.8 and 69.7 → 71.2. Differences of about 2% are within the noise |
| Decode | The shared expert's gate and up split 1,152 + 1,152 rows (was 1,280 + 1,024): rank 0's larger share made it ~12 us late at every gate/up exchange (shared GEMV 66.8 against 54.4 us). The dense FP16 kernel runs the ranks' 1,152 prefill rows with a 128-row last block, whose other waves store nothing | Hashes unchanged (12 AR and DSpark replies, long greedy replies equal one host's). Alternated, 12 prompts: AR 26.82 / 26.70 / 26.86 → 27.03 / 26.95 / 27.04 tok/s (medians, +0.6%); DSpark 44.54 → 44.65 (+1.1% per prompt); warm prefill unchanged |
| Link | A small exchange is read as it lands. The driver reports a message about 20 us after its data is in memory, so every 16 bytes carry three floats and a mark of the exchange's number, and the kernel that joins the rows takes each vector as soon as it holds the mark. The report only releases what never comes. The marks are a third more bytes on the link | December 31, unequal pair, `UD-Q4_K_XL`, the same process with the early reads off and on, code and chat: DSpark +4.3% greedy (± 1.0), +2.8% at default sampling (± 0.6); plain, greedy, +2.5% (± 0.1). A build that checked every vector again after the report found none torn. Same text. With the reads off the exchanges still carry the marks, so this overstates the gain over main; the last row of this group has the total |
| Decode | A pair divides the rows of `q_a` and KV and of the hyper-connection mixes, which both ranks computed whole, for up to eight rows: one more exchange a layer, and the mix rows travel behind `o_a`'s and the experts' rows. In passes of two rows and more, the rank with the whole shared gate and up also runs the whole shared down projection ahead of the exchange and sends the other its half of the output, because that rank then waits for the other's routed rows | Same bits (`deepseek41flash.hc_state_pass`) and text. With the router screen and the row below, December 31, unequal pair, `UD-Q4_K_XL`: DSpark 51.4 → 52.5 tok/s greedy, 51.5 → 52.3 at default sampling |
| Decode | The BF16 router reads a four-bit sketch of itself first and then only the rows of the experts that can still be routed, for up to eight rows. Wave sums take register moves (`v_permlanex16`, DPP) instead of `ds_bpermute`, but for the grouped expert kernels, where the compiler then took 70 to 160 registers more and spilled in some | Same routes and weights (`RouterSketchCase`). Measured with the row above |
| Decode | The grouped gate and up of a verification launch the workgroups of six experts, which take the tiles of the pass's experts in turn. A launch had a workgroup for every routed slot and tile, a third of them without an expert of their own; each still reserved 41.6 KB of LDS, of which a WGP has room for three | December 31, unequal pair, `UD-Q4_K_XL`, median pass time by width weighted as in one set of replies: +1.0% with DSpark. Same text |
| Link | A small exchange's 4 KiB frames go to the link's lanes in turn. The driver gives each lane one contiguous share of a message, and all messages of a pass have the length of its longest, so a short one lay in the first lane's share and took up to as long as the longest. The kernel also loads this rank's first rows while it asks host memory whether the window is free | As above: +1.2% (0.4% at one row, 1.6% at six), repeated within 0.1%. Same text. The layout is a new protocol version: two builds that differ in it do not pair |
| Decode | The decoder's, sessions' and drafter's pinned host buffers are pinned anonymous pages (`HostAllocations`), which memory compaction cannot move: moving registered pages takes the process's GPU queues off the hardware meanwhile. The rows of a long prompt, allocated for each one, stay `hipHostMalloc` memory: the pinned pages cost 3 ms a prompt | As for NemoChonk's buffers before |
| Link and decode | The changes of December 31 for a pair together: the six rows above, from the exchange that is read as it lands | Same text as main in all 12 prompts, with DSpark and plain, greedy and at default sampling. Unequal pair, `UD-Q4_K_XL`, 524,288-token context, code, chat, story, JSON and reasoning. Median gain of a prompt (range), one start per build: DSpark +4.9% greedy (2.4 to 8.9), +5.0% at default sampling (4.7 to 5.8); plain +4.6% greedy (4.0 to 10.1), +4.7% at default sampling (4.3 to 14.2). All prompts' tokens over their time: DSpark 51.4 → 53.9 and 51.3 → 53.9 tok/s, in the other of two starts 51.6 → 53.9 and 51.4 → 53.8; plain 36.4 → 38.3 and 36.3 → 38.4. Prompts, median of 24 fresh ones in two starts each: 2,306 tokens 1,129 → 1,135 ms; 13,755 tokens -0.2% (12 each) |
| Decode | The routed down projection of a verification has a kernel of its own, as its gate and up do: a workgroup keeps 16 rows of an expert in LDS while the expert's tokens take turns, and six experts' workgroups take the tiles of all. Each token's rows used to read its activations from memory again for every four rows, about 1 us a routed slot beside the weights | January 2, standalone, same bits, 2-6 tokens: 136-400 → 134-400 us on the 128 GiB host and 132-387 → 130-386 on the other, up to 4% less. Unequal pair, `UD-Q4_K_XL`, DSpark, five replies of 300 tokens, two alternated starts each: 51.0 and 50.8 → 51.9 and 52.1 tok/s (+2.1%), every reply faster, same text. One host, `UD-IQ2_XXS`, DSpark, one start each: 41.1 → 41.9 greedy and 39.7 → 40.2 at default sampling, same text in 12 of 12. In workgroups of 8 rows it is 1-2% faster standalone and 0.6% slower on the pair (six switches in a running server); with 32 rows 12% slower standalone. Fetching the next token's activations during the one before: no gain. One row does not use it |
| Decode | The screened router is one launch: bounds, threshold, the rows that remain, routes and the experts' plan. They were two launches for one token, of 21 KB of code, and four for more, of 35 to 43 KB; the one has 11.6 KB. Each launch began with a wait and with code that was in no cache: running the same code twice in a row took the routes of one token from 12 to 4 us. A token's rows are now left out for that token alone, not only when no token of its launch needs them. Two details cost as much as the launches: loads that only some threads make went through scratch memory one after another, and arguments used behind the wait were read from memory again, since the wait empties the scalar cache | January 2, same routes, weights, ranks and plans (`RouterSketchCase`, 269 to 512 experts). Unequal pair, `UD-Q4_K_XL`, 300-token replies, one start per build, median of five: plain 39.0 → 39.5 tok/s (+1.2%), DSpark 54.6 → 55.0 (+0.7%). A build of the same kernel with 14.6 KB of code: +0.7% in each of two pairs of starts, both modes. Same text on the pair, on one host (`UD-IQ2_XXS`, 12 of 12 with DSpark) and on one that streams its experts (8 of 8), both at the same speed as before |
| Decode | The exchange that joins a pair's FFN output also adds each rank's routed rows to its shared ones, for up to six rows: one launch less a layer. The routed down projection of one token works on 32 rows a workgroup, a wave per eighth of each block: a wave then has the same activations in every lane, which come by scalar loads and no longer queue behind the weights, and each wave reads a stretch of lines of its own | January 2, same bits (`distributed_tp_queue_gather_test`, `mmq_typed_test`). Unequal pair, `UD-Q4_K_XL`, five replies of 300 tokens, two alternated starts each, medians: plain 39.40 and 39.47 → 39.67 and 39.63 tok/s (+0.5%), DSpark 55.09 and 55.11 → 55.02 and 55.09. Same text |
| Decode | The same form for the routed down projection of several tokens, in place of workgroups of 16 rows with the activations in LDS; and the guess of a layer's experts runs while the layer's input crosses the link, where it ran beside the attention and held up `o_a` | January 2, same bits (`mmq_typed_test`, now also against the kernel for any shape), as above: DSpark 55.22 and 55.24 → 55.69 and 55.79 tok/s (+0.9%), plain 39.58 and 39.66 → 39.75 and 39.74 (+0.3%). Same text. By the time of a verification, switched in a running server: the kernel +1.0%, the guess's place +0.4 to +0.6%. Two guesses more than tokens stay: one more 0.0%, three more -0.2%. The guess beside `o_a`'s exchange: -0.5%; none: -4% |
| Decode | The read-ahead's wait loop takes what ends it from one lane (`readfirstlane`) and looks for it as rarely as at its queue. Values of each lane had made the compiler keep the whole loop's state per lane: 211 instructions, 23 vector registers and spills instead of 126 and 5 | January 1, unequal pair, `UD-Q4_K_XL`, greedy, same text: plain 37.0 → 38.0 tok/s (38.2 without the check for work queued behind the launch), DSpark 53.1 → 53.8 (54.3). 500 plain requests of 48 tokens while another process made and destroyed GPU queues: median 37.4, slowest 31.8 tok/s, none stalled |
| Concurrency | A pair verifies up to eight sessions in one pass, as one host does, instead of one after another. Launches stay in order as in a pass with adapters, without the per-session tickets of a single user's step | January 2, 2027, unequal pair, `UD-Q4_K_XL`, 8 users, all tokens over wall time: plain 39.3 → 113.3 tok/s, DSpark 52.7 → 127.9 on mixed and 110.7 → 161.6 on repetitive text; one user unchanged ([table](BENCHMARKS.md#several-users-on-an-unequal-pair)). A pass of 2 / 4 / 8 / 16 rows takes 36 / 60 / 102 / 158 ms. Text and log probabilities as alone, greedy and sampled |
| Link | Each rank moves its process, at communicator setup, off the CPUs that take its verbs devices' interrupts (`effective_affinity_list` of the PCI function's `msi_irqs`) and their SMT siblings: a Gufo thread on such a CPU delayed the driver's completion work by a scheduler slice, a 1-3 ms stall | AR median 24.12 → 26.27, DSpark 39.24 → 41.43 tok/s (12 prompts each, identical hashes), prefill unchanged in 4 alternated servers; sends over 1 ms 1.4 → 0.5 per token, `tx_wr` p99 2.05 → 0.48 ms. The worker thread alone: 24.41, no gain. An outside `taskset` to the same CPUs: 25.13 |
| Link | Control and cache-notice frames over the RDMA queue pair by default (`--tp-transport rdma`) | December 18: +0.5% plain, +0.6% DSpark. December 19, alternated tcp/rdma/tcp/rdma, 4 warm greedy requests per start: plain 26.53 / 25.26 / 24.94 / 25.88, DSpark 41.12 / 42.06 / 42.57 / 41.54 tok/s, within the 5% spread between starts. One TCP start ran at 20.66-21.35 tok/s throughout, the control link's stall; no RDMA start did. Hashes equal on all |
| Link | Rank 0 decides the control transport while the ranks pair, from both ranks' `--tp-transport`, `--tp-rdma-device` and devices: RDMA whenever the devices select a pair, named or by cable | December 20, no device named, alternated main/candidate, 5 greedy requests per start: main pairs on tcp, 26.27 / 26.65 / 26.15 / 26.92 / 26.45 and 26.82 / 26.86 / 26.44 / 27.11 / 26.82 tok/s; the candidate on rdma by cable, 26.75 / 27.15 / 26.52 / 26.78 / 26.74 and 26.92 / 26.94 / 26.12 / 26.80 / 26.77. Named on both, on rank 0 only, on rank 1 only, and `--tp-transport rdma` without names: rdma, 26.5-27.3 tok/s after the warm-up request. `--tp-transport tcp` on rank 0, or on rank 1 with devices named: tcp, 26.5-27.1. rdma on one rank and tcp on the other: both ranks fail at pairing. Hashes equal main on all |
| Vision | Image input on a pair: rank 0 sends the expanded prompt (tokens, padded pixels, identities) with the request and each rank encodes the images with its own `--mmproj`; the TP identity carries the sidecar's digest | December 19: four greedy image requests (one 128×128 colour, a 1536×1024 gradient, a 640×480 checkerboard, two images in one prompt; 160 tokens, reasoning on) hash-equal to one host; 1.8-8.1 s per request on the pair against 8.1-20.5 s on one host streaming its experts; text hashes equal `main` |

| Cache | Rank 1 sends its cache ceiling once its sessions exist, and rank 0's automatic RAM cache stays within it, so the pair starts without `--cache-ram-bytes` | December 19: rank 0's automatic size 10.85 GB → rank 1's 4.98 GB (plain), 8.05-8.06 → 5.46-5.71 GB (DSpark, drafter on rank 0); greedy hashes equal `main` with `--cache-ram-bytes 4294967296` |

Rejected or not taken:

- **Exchange-free floors** (exchanges skipped, output wrong, timing only):
  decode 30.2-30.9 tok/s, prefill 1,606 / 1,708 / 1,758 tok/s. With every
  wait and copy removed, a 3K prompt still takes ~1,650 tok/s of compute.
  With the December 17 build (unsplit passes, pipelined mid gathers), prefill
  without gathers of 256 rows or more: 1,642-1,726 / 2,110-2,123 /
  1,923-1,930 tok/s against 1,585-1,609 / 1,905-1,960 / 1,920-1,924 with
  them. The ~28.5K prompt is compute-bound on rank 0, whose host runs the
  same kernels ~8% slower than rank 1's under sustained load: its firmware
  holds the package near 86 W (rank 1's: 109 W median) under 36 s of
  `gfx1151_peak`, so FP16 WMMA falls from 55.1 to 52.8-53.5 TFLOPS after
  ~10 s and FP32 VALU runs 22.5-24.7 TFLOPS against 25.8-26.9, at 72 °C
  against 87 °C. Burst rates and DRAM reads (241 GB/s) match (profiled:
  rank 0 14.7 s of kernels and 2.6 s of waits, rank 1 13.8 s and 3.9 s).
- **More overlap in prefill, all exact, none faster than the noise**
  (alternated, ~7.9K / ~28.5K tokens): three or four row parts per gather
  site instead of two (4 parts 1,903-1,919 against 1,913-1,981; 3 parts
  1,920-1,998); the next layer's `q_a`/KV/norm/`q_b` for the first half's
  rows while the second half's sd is in flight (1,896-1,943 / 1,929-1,936
  against 1,903-1,956 / 1,916-1,930); the attention split by query rows
  inside the output halves, so the second half's attention runs while the
  first half's oa is in flight (1,909-1,925 / 1,883-1,908). The
  attention-output section is link-bound (151 MB per 8,192 rows against
  ~8 ms of `o_a` and `o_b`), and rank 0 is the critical path.
- **The closing state pass reads a pair's crossed sums straight from the
  exchange window**, instead of joining both ranks' columns in memory first
  (December 28, bit-identical): 7,379 tokens 2,544 (2,527-2,549) → 2,556
  (2,503-2,572), 25,711 tokens 2,566 (2,551-2,571) → 2,570 (2,552-2,574)
  tok/s, two alternated starts per build. The window is uncached, and its
  reads take as long in the state pass as in the join.
- **Driver parameters** (`dmabuf_poll_us/status_retry_us/busy_retry_us`, both
  hosts): 0/100/1000 (default), 25/20/100, 10/10/50 and 100/20/100 gave plain
  decode within 2% before the CPU placement fix (24.3-24.8 tok/s) and within
  1% after it (26.1-26.5). `tbv_perf` showed no retry-sleep tail. The
  defaults stay.
- **The per-token logits gather in 32 KiB chunks.** It is the only decode
  exchange over 32 KiB, so each token released the driver's receive credit
  twice (`credit_release` 1,600 → 0 per 800 tokens, control round trips
  1.3 → 0.08 s), but plain decode did not move and DSpark lost 1-4% per
  prompt: a verification's m logits rows became 8m exchanges.
- **An uneven row split** to offset the slower rank 0 host: splits must stay
  at kernel row granularity (256 rows for the vocabulary, 128 for the experts,
  whole heads), coarser than the ~8% difference, and tied to one pair's
  power settings. Unequal memory is another matter (above).
- **Both hosts of the unequal pair resident**: with 2.5 GiB less kept free, one
  down block moved and neither rank streamed with AR. Speed was the same, and the
  smaller host fell below the 4 GiB reserve, so the server gave the prompt cache
  back and repeated prompts were computed again. A rank that is this tight
  streams, with 99.7% of its experts cached.
- **Engram rows read past the OS cache, without the 256 MiB row cache**: one
  AR run each on the unequal pair, the 12,152- and 38,896-token prompts
  prefilled about 7% slower (1,804 → 1,675, 1,982 → 1,831 tok/s). Reading a
  pass's repeated rows once won back about 2%.
- **K-split of `o_b` and the down projections** (each rank sums its K half,
  one reduce instead of the oa and mid gathers): skipping those two gathers
  measured 25.6-26.2 against 23.7-24.5 tok/s, so ~25.5 at best. It changes
  the FP32 sum order and gives up identity with one host: not taken.
- **20 KiB small-message padding** (decode's largest one-row message is
  18,944 bytes): plain decode 23.7-24.6 against 23.9-24.9 tok/s at 32 KiB,
  alternated, so not faster.
- **A second RDMA device** with each large gather's later half on it:
  prefill 1,157 / 1,362 / 1,514 against 1,084 / 1,377 / 1,512 tok/s, decode
  24.2. The driver already stripes its rails over both cables.
- **Weight prefetch at fixed places**, during an exchange or beside given small
  kernels: no gain, or a loss from the events that started it. The paced
  read-ahead above replaced it.
- **Drafting policy on a pair** (December 31, `UD-Q4_K_XL`, 32 recorded replies,
  every block drafted with 3, 4 and 5 rows and at five temperatures, replayed
  offline; the replay gives the measured speed within 1%). Knowing every
  acceptance in advance would gain 16%, but nothing measurable comes near it:
  always five drafts -0.7 to +0.5%, a drafter temperature of 0.85 times the
  request's +0.7% at best, acceptance fitted to the top score, the position, the
  neighbours and the last blocks +0.4% at most, drafts continued from a match in
  the text -1.2 to -0.2%. A second block behind the first gains 1.3% at most, if
  it were as good as the first. None was built.
- **More even ranks in decode** (December 31, unequal pair, pass times as
  above). 262,080 exchanges were timed on each GPU. A layer of a one-row
  pass takes 657 us: about 89 us are the latency of its five exchanges (6-8 us
  of each in the driver's send call), and one rank waits 9 us for the other at
  each. At six rows the 192 GiB rank needs 782 us for its rows of the experts'
  gate and up and the other 616, because the shared expert, which evens them out
  at one row, is then read once for six. The smaller host has no memory for more
  rows. Tried against that:
  - The least used experts whole on the larger rank and the others split more
    evenly: -0.8% at best (55 of 384 whole, 1,408 + 896 rows of the others). A
    longer middle message and a second launch cost 2.3% before the split gains
    anything.
  - 128 more rows of the down projections on the larger rank: 0.0 to +0.5% in
    two starts, within their spread. 256 more of `o_b`: -0.8% in one start. Four
    more of the hyper-connection mixes on top of the first: -0.2 to -0.4%.
- **Shorter or fewer waits in a small exchange** (December 31, as above). The
  middle exchange in two messages of half the length: -2.1%; the second
  probably waits for a new receive credit. Messages 25% and 50% longer: -1.0% and
  -1.8%, before their frames went to all lanes. The exchanges behind step
  counters instead of the stream's barrier: -0.1%. All of a thread's vectors in
  one wait for memory: -0.2%, and -2.2% while lanes without a vector loaded one
  anyway: reads of the uncached window are that expensive. The read-ahead held
  back while a rank stages its rows: 0.0%.
- **Small exchanges without marks** (December 31, as above): four floats a vector
  instead of three and a mark, in a window that was empty before, so that a
  vector is there once it is not zero. While an exchange waits for the peer, it
  empties the windows of the two before it. -0.2% in two starts: the message is
  a quarter shorter, but three times a pass another kind of exchange leaves
  windows that three exchanges then have to wait out. "Empty" has to be zero:
  the driver fills a receive that it reserved for another length with zeros,
  which overwrote a NaN in the same place and were taken for data. A build that
  checked every vector against the finished message found none wrong in 360,070
  exchanges.
- **No draft where the last block already looked weak** (December 31, replay of
  32 recorded replies): 23% of the drafter's passes end in a pass without
  drafts, 2.1% of the time if they were known in advance. What the last block
  says of the next token is there for one pass in five and saves 0.07% at best;
  leaving out drafts after such passes costs 0.4% or more.
- **The routed down projection's launch without empty workgroups**, with the
  kernel it had until January 2: -1.1% with six experts' workgroups, -1.3% with
  somewhat fewer than the distinct experts of most passes, both against the
  retained gate and up launch.
- **Sending before posting the next receives**: 0.0% (± 0.3) greedy and +0.5%
  (± 0.2) at default sampling, for a weaker guarantee that the peer's message
  finds a receive. **Touching both USB4 controllers, or more often**: no gain.
- **Exchanges launched without the stream's barrier**, behind the matvec that
  fills their rows: 12 us less per layer, but one request in eleven then ran at
  25-27 tok/s throughout, with ~690 us lost at an exchange of every layer. That
  is how long the read-ahead waits before it gives up. The hyper-connection
  mix also had to move beside the attention, which cost 9 us of the gain.
- **A stream of its own for `q_b`** beside the index kernels: 25-28 tok/s. Its
  hardware queue can share a pipe with the read-ahead's, and then waits ~660 us
  until that kernel ends. Work that must overlap stays on the null stream.
- **Predicted experts.** Reading the experts that the layer is likely to route
  to before the router has run: with a perfect guess 4 us less per layer, with
  72% of them right nothing, with 41% slower.
- **Fewer exchanges in a layer** (January 1, unequal pair, `UD-Q4_K_XL`).
  Dividing `o_b` and the down projections by columns instead of rows would
  remove two of a layer's five exchanges, double the size of the two behind
  them, and sum in another order than one host does. Two builds with the same
  wrong values on purpose, and so the same text, bound the gain: 27.43 → 27.12 ms
  a token in plain decode with both exchanges left out, 1.1%. The read-ahead
  already fills an exchange's time with reads. Not built.
- **32 rows of a packed matrix side by side** (January 1, as above, same bits
  and text): 256 values of each row in turn for `q_b`, `o_a` and `o_b`, so that
  a wave of 32 rows reads one stretch. Standalone with weights from DRAM, two to
  eight rows took 1-4% less (`o_a` up to 13% less on the 192 GiB host) and one
  row of `o_b` 5% more. On the pair, by one start per build against one or two:
  DSpark +0.7% greedy and +0.8% at default sampling, plain -0.6% and -0.5%; with
  one row in the kernel for several, DSpark -0.2% and 0.0%, plain -0.9% and
  -0.7%; only `q_b` stored so, DSpark -0.2% and -0.1%, plain -0.9% and -0.5%.
- **Packed `Q8_0` in 27 bytes a block instead of 28** (December 31, as above,
  two alternated starts, same text): 44 codes a value are enough, so two values
  take 13 bits with their signs. Plain decode +1.0% (38.1 → 38.5 tok/s), DSpark
  -1.0% greedy and -0.6% at default sampling. The shorter block takes 177 vector
  instructions and three loads instead of 165 and two. For scale, 28 bytes
  against the file's 34 are +8.8% in plain decode (35.0 → 38.1).
- **Dual-issued FMAs in the matvecs of several rows** (December 31,
  microbenchmark): two sums that share a weight read five registers, and in the
  best layout of register banks take 0.91 (four rows) and 0.85 (six) of the
  clocks of single FMAs, 1.2 times as many in a bad one. The compiler pairs a
  quarter of them by itself. Not tried in a kernel: see the next entry.
- **What a cheaper `Q8_0` decoder could gain on a pair** (January 1, as above,
  same text): 40 instructions without a use, added to the 165 that decode a
  block in the matvecs of two and more rows, cost DSpark 0.3% greedy and nothing
  at default sampling (-0.3% and +0.1%, one start per build). Leaving out as many
  would not show either.
- **How far decode is from the memory's limit** (January 1, as above; DRAM
  traffic from the driver's `gpu_metrics`, mean of 12 s inside one reply):
  - The best plain reads reach 254 GB/s on the 192 GiB host and 245 on the
    other. Plain decode reads 215 and 206 GB/s, DSpark 205 and 176.
  - A token of plain decode reads 5.6 and 5.5 GB, with the read-ahead and
    without it: nothing is read twice. At the full rate that takes 22 ms of
    the 26.5.
  - A matvec reads at the full rate once it runs, and loses 7-10 us per launch
    to its start, its end and the gap to the next one (smaller host: `q_b`,
    `o_b` and the shared down projection at 0.5 to 4 times their rows). Weights
    already in the cache save 3.5-3.9 us per MB when they are three of every
    five chunks, at the matrix's start or its end, and less in one piece. A
    layer of the smaller host has eight such launches, about 60 us of its 625.
  - The routed gate and up read 242 and 228 GB/s, standalone with 2-6 tokens.
  - With DSpark the smaller host also waits for the draft and, from three rows
    on, for the other host's gate and up.
- **The read-ahead's settings again, switched while a server runs** (January 1,
  as above, each setting between two replies with the retained one, same text;
  such a comparison repeats within 0.3%). Without the read-ahead: plain -8.9%,
  DSpark -7.9%. Four or all of five chunks: plain -1.0% and -1.5%, DSpark -1.4%
  (four). Leads of 20 and 28 MiB: plain -0.3% and 0.0%, DSpark -0.6% and -0.3%.
  8 and 20 workgroups: plain -0.5% and -0.4%. Two to four of the workgroups
  reading on beside a matvec: -0.1 to +0.4%, all twelve: -3.5%. Matvecs up to 16
  MB read whole: plain -1.1%, DSpark -1.4%. Reading on through the first 2 MB of
  a matvec: plain +0.3% (seven pairs, 0.0 to +0.8), DSpark +0.1%. The shared
  down projection read by the launch behind the routed gate and up: plain +0.4%
  (three pairs), DSpark -0.5% (one pair). Launches of the read-ahead that may
  overlap: -33%. None kept.
- **Memory latency on the two hosts** (January 1 and 2, one wave that reads a
  word at a time): 0.28 us on the 192 GiB host and 0.56 us on the other under
  Linux 7.3.9, while their CPUs see 161 and 151 ns. After a restart of the
  second with Linux 7.4.0, without `amdgpu.gttsize`, it also has 0.28 us. The
  same build then decodes a 400-token story at 38.8-39.0 tok/s plain (37.6-37.8
  before) and 46.3-46.5 with DSpark (44.2-45.0 before). Which of the kernel, the
  option and the restart did it is not separated. It is not the IOMMU alone: it
  is still active (`iommu=pt`, identity domains).
  The read-ahead's best settings are the same at the lower latency: the first 2
  MB of a matvec -0.4 and -0.1% plain, leads of 20 and 28 MiB -0.7 and -0.2%,
  two workgroups beside a matvec +0.6 and +0.3% plain but -1.1 to -2.4% with
  DSpark (three pairs).
- **Other splits at the lower memory latency** (January 2, as above, plain):
  4, 8 and 16 of the hyper-connection mixes' 24 rows on the 192 GiB host instead
  of 12: -0.3, +0.1 and +0.2%, 2 rows -1.8%; 128 rows of `q_a` more or less:
  -0.2%; 2,304 of `o_b`'s rows there instead of 2,560: -0.8% (two starts).
- **Unfragmented memory for what is allocated last** (January 2): memory from
  small free blocks has twice the latency (0.56 us) and the same read rate. 8 GiB
  held while the experts load and freed for the scratch, caches and sketches
  after them: 39.0-39.1 tok/s plain with it and without.
- **More of `o_b` on the smaller host in passes of several tokens** (January 2,
  as above). 128 to 640 rows more, switched in a running server: -0.6 to +0.6%
  by tok/s, +0.2 to +0.4% by the time of a verification. Built without the
  switch, for 256 rows: 43.63-43.89 ms a verification against 43.59-43.70, and
  the same tok/s. Each stretch between two exchanges waits for its own slower
  rank, and in this one the smaller host is only about 6 us ahead.
- **The scalar activations and stretched reads in the routed gate and up of one
  token**: 0.2% slower than in the down projection alone. That kernel already
  reads at 242 and 228 GB/s.
- **A better choice of how many drafts to verify** (January 2, unequal pair,
  `UD-Q4_K_XL`, 32 replies of 250 tokens: code, JSON, chat, stories and
  reasoning, greedy and at default sampling, every draft verified; then policies
  replayed on the record). The acceptance estimate still fits: drafts given 0.65,
  0.75, 0.85 and 0.93 were accepted 0.62, 0.75, 0.85 and 0.94 of the time (5,210
  drafts). Fitted anew, six-fold: 0.0%; corrected during a reply: -0.3 to +0.1%.
  Knowing every outcome ahead would give 14%. Drafts that the policy then drops
  whole take 1.1% of the time, and the round before hardly predicts them.
- **Blocks of six and seven drafts** (January 2, as above). The drafter was
  trained for five but goes on well: with code and JSON, drafts 1 to 7 are
  accepted 90, 90, 89, 85, 86, 78 and 70% of the time once reached, and the first
  five lose nothing. Replayed with the times of the longer draft (5.0 ms instead
  of 4.2) and verification, where the last rounds went well: code +0.5%, JSON
  -0.5 to +1.2%, the rest 0.0%. Not built.
- **Copies of the most used experts' gate and up rows on the smaller host**, to
  even out passes of three rows and more: not built. It has 4.8 GiB left with the
  pair loaded and keeps 4 free; a useful set takes about 4.
- **The routed down projection unordered behind the shared one**: 665 → 670
  and 644 → 649 us per layer on the two hosts.
- **Keeping the link's interrupt CPUs out of deep idle.** They wake about 5,900
  times a second in a decode and spend 96% of the time between in C2 (18 us to
  leave, by its ACPI entry). With threads that sleep 25 us at a time on them,
  C2 was never entered, and two requests ran at 35.62 and 35.56 tok/s against
  35.56 and 35.38 without. Threads that kept those CPUs busy instead
  (`SCHED_IDLE`, `mwaitx`) cost a third of the speed, 35 → 22 tok/s.
- **Other read-ahead settings** (plain decode or verification, December 27): a
  lead of 32 MiB, four of five chunks, longer runs of chunks, more workgroups,
  a lead counted in bytes actually read, or reads only while no matvec runs:
  equal or slower. A reader beside every matvec: 29-33 tok/s. Reading on past
  the experts: nothing. A reader that measures its patience with the wall clock
  slows every kernel five to seven times; one that counts its own iterations
  gives up too early beside a loaded memory.
- **Whole-line reads in the several-row expert kernels**, as in the one-row
  ones: slower, with and without non-temporal loads.
- **Guessed experts of several rows** read one row's after the other's, or on
  the larger host only: at most 1%.
- **The whole attention half as one chain of waiting launches**: no gain.
- **Rows of `o_b` moved to the larger host**: at most 0.5%.
- **Entropy coding of the weights**: FP8 levels need 6.1 bits against the 6.4
  that a fixed code reaches, `MXFP4` codes 3.89 of their 4.
- **Lane-parallel Sinkhorn in the small HC mix**: 12.2 → 8.1 µs at `-O3`,
  but the release build's `-ffast-math` serial loop is already 7.2 µs, and the
  lane version was slower and not bit-identical.
- **CPU pinning and spin waits while the pair streamed experts**: separate
  CPUs for the main and worker threads gave 20-22 against 10-12 tok/s, but a
  whole-process pin dropped to 4.8 in another build. `HIP_BLOCK_SYNC`,
  `ROC_ACTIVE_WAIT_TIMEOUT`, `SCHED_IDLE`, sleeping spins and blocking-sync
  events did not fix the waits the device flag fixes. Moot with resident
  experts.
- **Engram reads split across the ranks** (December 20, 2026, the same
  Strix Halo pair, `583dbd9b`, `--cache-ram-bytes` 4 GiB). In prompt passes of
  64 tokens or more, each row id belongs to one rank, chosen by a hash. That
  rank reads the row and sends its raw 176 bytes to the peer. The layer-1
  rows are exchanged at the start of the pass and the layer-14 rows once the
  stream drains at layer 14. The output is exact: greedy, long-prompt and 15
  seeded sampled hashes equal main and one host. Each rank reads half the
  bytes, and so needs half the page cache for the table. With rank 1's
  Engram pages dropped: 8K 816-852 → 407-419 MiB, 32K 3,161 → 1,562 MiB.
  With both ranks' pages dropped: 815-867 → 404-427 and 3,161 → 1,561-1,564
  MiB per rank. Cold prefill speed did not change (8K 1,889 against
  1,870-1,893 tok/s, 32K 1,982-2,017 against 1,980-1,989), although the
  reads finish sooner (0.8 against 1.4 s at 8K). Warm prefill was 0-3%
  slower (32K 2,057-2,100 against 2,085-2,118 tok/s), alternated
  main/candidate. Most of that cost is the drain before the layer-14
  exchange: per pass, 2-11 ms of exchange plus 3-5 ms to dequantize with the
  GPU idle. Decode is not split and did not change (26.2-26.6 tok/s).
  Exchanging both layers at the start of the pass instead was ~5% slower
  cold: the layer-14 reads no longer overlapped layers 1-13. Not taken.
- **DSpark draft ahead of the next cycle**: a cycle's only rank-0-only work
  is the drafter pass, 4.9-5.8 ms of ~76 ms; the host time between cycles is
  ~0, so there is nothing to hide it behind. Sharing the block device to
  device instead of through the host: both ranks need the tokens on the host
  (embedding rows, Engram hashes and reads) before verifying.
- **Prefill rows divided by the ranks' speed**: with rank 0 taking a forced
  42, 46, 50, 54 or 58% of the divided rows (scratch build, `UD-Q2_K_XL`, two
  alternated starts per share and direction, same text and logprobs at every
  share), equal shares were fastest. Medians in tok/s, first series 50 / 54 /
  58%: 7,379 tokens 2,607 / 2,574 / 2,531, 25,711 tokens 2,666 / 2,643 /
  2,579, 98,305 tokens 2,570 / 2,567 / 2,511. Second series 50 / 46 / 42%:
  2,628 / 2,572 / 2,558, 2,670 / 2,639 / 2,580 and 2,570 / 2,535 / 2,473. The
  two hosts have the same GPU; in a profile at 25K one took 1-16% longer for
  the large kernels. Shares that follow a measured speed were therefore not
  built. A pair with different GPUs was not tested and could differ.
- **Smaller Engram costs in prefill**: FP16 instead of FP32 messages would save
  about 3 ms at each of two exchanges a pass, 0.2% (0.4% on a link of
  1.75 GB/s), by the profile. A gap between the projection's input rows makes
  it 7% faster (39.3 → 36.5 ms at 4,096 tokens, standalone, same bits), 0.2%
  of prefill, but needs a larger buffer. Neither can be resolved on the pair;
  neither was built.
- **Shared gate and up in one launch with SwiGLU inside**: a workgroup takes 128
  rows of each matrix, so a rank's 1,152 + 1,152 rows are nine workgroups a
  token tile instead of ten, and the separate SwiGLU pass goes. Same bits in a
  standalone test. `Q8_0`, FP16 rows in and out, old → new: 1,152 rows each at
  4,096 tokens 2.94 → 2.72 ms, at 8,192 tokens 5.95 → 5.30; one host's 2,304
  rows 5.62 → 5.34 and 11.08 → 10.60. That is 0.3-0.4% of a pair's prefill by
  its profile, less than a series on the pair resolves, for a second dense
  kernel. Not run in the engine.
- **A pair's kernels send their own rows**: the last workgroup of one token's
  `o_a` and `o_b` and of the slot sums copies the rows into the send window and
  releases the send, so that it no longer waits for the exchange's launch
  (December 29, `UD-Q2_K_XL`, same text). In a profile the joined rows are there
  9-11 us sooner after a matvec's end and 5-7 us after a slot sum's, while those
  kernels take 1-6 us longer. Two alternated starts per build, medians and range
  in tok/s: plain 32.4 (31.9-35.7) → 32.4 (31.4-35.9), at 23,492 tokens 31.7 →
  31.7; DSpark by the starts' medians +0.4%, and +0.5% at 23,492 tokens, ranges
  overlap. The read-ahead, which works during an exchange, is not the reason:
  with it off in both builds, three alternated starts each gave 30.9 → 31.0
  (six prompts, geometric mean +0.1%). The reason is open; do not expect a
  step to follow the time that a profile shows for one exchange.
  Workgroups that store straight into the window, which is uncached, and read
  the link's flag each made `o_a` about seven times slower (plain 32.4 → 15.0).
- **A verification's grouped IQ gate and up behind the plan's ticket**, as the
  MXFP4 ones wait, instead of an ordinary launch (December 29, pair, DSpark,
  three alternated starts per build): -0.5% over eleven requests, nine of them
  slower (-1.4 to +0.9%), same text. The change is also part of a patch by
  spragnode ([discussion 2643](https://github.com/gufo-org/gufo/discussions/2643)).
- **Even message sizes on a pair, and the split kernel for the shared gate and
  up from three tokens on**, two patches by spragnode ([discussion
  2643](https://github.com/gufo-org/gufo/discussions/2643)), each alone on this
  branch (December 29, pair, DSpark, three alternated starts per build, same
  text): six short prompts +0.3% and -0.3%. One 23,492-token prompt and four
  seeded samples came out 1-5% and 1-4% slower, but the base's starts were the
  cooler ones there, so that loss is not established. No gain either way.
- **Copies from the prompt only from three tokens on** when a drafter is there
  (December 29, pair, DSpark): +0.5% over twelve requests, single ones -2.4 to
  +3.4%, within the noise. It would also change which seeded text a request
  with top-p, top-k or penalties gets.
- **Always five draft rows on a pair** instead of three to five by what the last
  cycles accepted (December 29, pair, DSpark, 49 texts of eight kinds of text and
  depth, two starts, same text): median -0.7%, 17 of 49 texts faster. An earlier
  twelve requests had shown +1.1%.
- **Copies from the prompt on 12 to 23 matching tokens only when the drafter's own
  drafts start as the copy does** (December 29, the same 49 texts, same text):
  -0.3%, and -3.0% where the reply returns a file of 24K tokens with an edit. The
  drafter is wrong just after an edited line, where the copy is right. It did stop
  the copies in JSON and code that keep 2 or 3 of 15 tokens.
- **Activations of the IQ gate and up experts through LDS**, as the `MXFP4` pair
  kernel keeps them, so that they no longer queue behind the weight loads
  (December 29, standalone, one token, six experts of a rank's 1,152 rows, same
  bits). Read from DRAM, old → new: `IQ2_XXS` 98 → 101 us, `IQ2_XS` 102 → 110,
  `IQ2_S` 124 → 125, `IQ3_XXS` 127 → 132. With the weights in the cache the old
  kernels take 61-68 us, so arithmetic does not bound them. At one host's
  2,304 rows only `IQ2_XXS` gained, 186 → 179 us. Not run in the engine.
- **DSpark drafter on both ranks**: one rank idles while the other drafts, on
  December 29 (`UD-Q2_K_XL`, 722 profiled cycles) 4.4 ms of a 47.5 ms cycle.
  Three ways to use it, none built then:
  - Split the drafter's matrices. Its routed experts take 1.3 ms, the one-bit
    head 0.4 and the dense matrices about 1.4; the rest has to run whole.
    Halving experts and head saves 0.9 ms less about seven exchanges of 40 us,
    so 0.6 ms (1.2%) at best, and the dense matrices add at most 0.4 ms. A
    full split except the head was built and measured on December 18, when the
    drafter took 5.0 ms: 1.5-2% expected, +0.2 / +0.4 / +0.9% measured over
    three alternated pairs, same text. There is less to halve today.
  - A whole drafter on each rank, both drafting the same tokens: saves only
    the transfer of the draft, part of the 0.1 ms between drafter and
    verification, for a second copy of its weights.
  - Compute the anchor's row ahead on the idle rank: every layer needs the
    other rank's half, whose GPU is drafting, and verification time is mostly
    weight reads that the anchor shares with the drafts.
- **Guessed tokens in plain decode** (December 30): without a drafter and without
  a copy, one to three tokens that followed the latest earlier occurrence of the
  context's last tokens are verified beside the next one, when their expected
  gain exceeds their rows' cost. Exact on a pair: same text, logprobs and seeded
  samples in 37 requests per mode, up to 100K tokens. On 28 texts that had no
  part in setting the rates, six alternated starts per build: all +0.8%, JSON
  +3.5%, code +0.5%, prose +0.5%, chat 0.0%, repetitive text +0.5%, the slowest
  text -1.8%. Taken only if JSON and code were both faster with the starts
  apart; code was not. The texts on which the rates were counted gained far
  more, which says nothing about others. A second form guesses only after a
  reply's own plain steps have shown that guesses would have hit. It is
  implemented and unit-tested, and its plain replies matched on a pair, but its
  speed was not measured: not judged.
- **`o_b` before the exchange ends** (December 30): a rank could compute the part
  of `o_b` that needs only its own columns while the peer's cross the link. A
  scratch build with wrong values on purpose bounds the gain: 31.00 → 30.77 ms
  per plain step, three alternated starts each, 0.23 ms at most. The kernels'
  slices run over all columns, so an exact form needs another division of the
  attention heads. The bound for `o_b` and both down projections together was
  1.05 ms, but a down projection's border lies inside a block of columns, and
  one rank could not start early. Not built.
- **`Q8_0` matrices in lossless 30-byte blocks** (December 29, standalone, one
  token, weights from DRAM, synthetic blocks with 0.6% exceptions, same bits):
  12% fewer bytes, but the kernels read them at 136-214 GB/s against 203-227
  today. The best forms take 3.2% less for `q_b` and 2.4% less for `o_b`; `q_a`
  with KV and the shared expert are 5-14% slower. Together 0.15 ms of a step, for
  a second format. `Q8_0` as it is, read in whole cache lines: `q_b` -1%, `o_b`
  +2%, `q_a` with KV +7%, shared down +5%.
- **Whole-line reads for one token's routed IQ gate and up** (December 29,
  standalone, same bits): `IQ2_S` 129 → 115 us, `IQ3_XXS` 130 → 129, `IQ2_XXS`
  100 → 112, `IQ2_XS` 103 → 113. `IQ2_S` alone would save 0.14 ms of a step, less
  than a series on the pair resolves.
- **Other forms of the screened router** (January 2, unequal pair, `UD-Q4_K_XL`,
  switched in a running server, same text). A kernel that runs its code once on
  nothing while it waits, so that the code is in the cache: plain -1.1 to -1.5%,
  DSpark -2%. Reading the code as data while it waits: -0.4 to +0.1% without it,
  within the noise. One launch for router, routes and plan behind the separate
  bounds: no gain. Kernels of 36 to 60 KB that held several of these variants
  slowed even the path that used none of them by over 4%.
- **Rows in registers in the grouped down kernel** (January 2,
  standalone, same bits): five forms, the best 2-5% slower than rows in LDS. The
  first spilled 230 to 325 registers, because the compiler decoded all nine
  blocks ahead of the loop over the tokens.
- **Another division of the experts' rows for DSpark** (January 2, traced): the
  128 GiB rank waits for the other's routed gate and up, beyond the 18 us of an
  exchange, 13 us a layer with one row and 25, 95, 155, 180 and 190 us with two
  to six. Even work there would give DSpark up to 4%. That rank's memory fixes
  the share, since 128 rows more of all experts take 10.3 GB; the down rows are
  even already, and trading gate and up rows for down rows moves the wait to
  another exchange. Not built.
- **Built or planned, not judged** (December 30): the read-ahead only for some
  numbers of rows, since DSpark without it gained about 2% on short code and
  JSON and lost 2-3% on long prose in two starts each; the BF16 index weights on
  the read-ahead's list; the read-ahead beside routed `IQ2` gate and up; loads
  of IQ and `Q6_K` weights that leave the last level cache alone; the hyper-connection mix divided between the ranks.
  Each but the first was estimated at 0.1-0.3 ms of a 31 ms step. The index
  weights gave +0.6% in earlier series, which does not settle it; the others were
  not measured on a pair.

### Slowdowns after long prompts and after decode requests

Measured December 19, 2026 on the same pair (Gufo `97717a48`, release build,
`--cache-ram-bytes` 4 GiB unless noted), greedy, per request. Two slowdowns
reported on December 16 (decode 19-20 tok/s after a 28K prompt against ~24;
prefill 2.5-5% slower after 12 decode requests than on a fresh pair) have
three causes, none of them an engine defect. No code change.

| Effect | Cause | Evidence |
| --- | --- | --- |
| Decode at depth | Context length: the indexer scores and the sparse attention read more rows per token. Both ranks score the full indexer (it is replicated); attention is split by heads. One host pays the same work | Streamed requests, 5 alternated pairs, up to 400 tokens: a 26,087-token prompt restored from the cache decodes at p50 37.9-38.6 ms/token against 36.8-37.4 for its short neighbours (p10 37.3-37.5 / 36.0-36.2), +1.0-1.4 ms (~3%). A decode right after the cold prefill runs as fast as one after a cache restore (23.84 / 23.80 tok/s). Kernels per token on one GPU, positions 445 → 26,087: indexer score, candidate mask and top-512 on the 8 index layers 0.165 → 0.761 ms; sparse attention on all 40 layers 0.777 → 0.929 ms at 32 heads (one rank), 0.945 → 1.240 ms at 64 (one host). The December 16 19-20 tok/s no longer reproduces: 23.0-25.8 tok/s at 26K |
| Decode stalls | Tokens of 60-140 ms, as often in short requests as at depth | Tokens over 60 ms per 400: short 1-16, 26K 1-27 per request; they move a request's rate between 23 and 26 tok/s, so single-request rates do not show the depth cost |
| Prefill after decode, cache off | Heat: the 3-minute (174 s) decode set warms both hosts, and the first prefills after it run at lower clocks on rank 0 | 7,943 / 28,502 tokens, warm: fresh 2,091 / 2,132; after 200 s idle 2,093 / 2,154; after the decode set 2,021-2,026 / 2,067-2,092 (-3%), rank 0 GPU clock p50 2,460 against 2,771 MHz, peak 102 against 97 °C; after another 150 s idle 2,097-2,098 / 2,147-2,155 |
| Prefill with the prompt cache on | Rank 1's Engram row reads from its SSD (causal with the cache off; with it on, inferred from the reads below). The 125.89 GiB Engram table is read one 176-byte row (one 4 KiB page) at a time on both ranks; rank 0's host keeps this prompt set's pages in its page cache, while rank 1's host has 7.2-8.0 GiB available with the cache on (9.9-10.2 GiB off), so its pages get evicted and reread | Per request, rank 1 read 0.2-3.8 GiB from disk and rank 0 none (2 servers sampled). The second 7,943-token request was slow on 9 of 12 cache-on servers (1,854-1,931 tok/s against 1,981-2,098 on the other three and 2,078-2,124 with the cache off), with identical cache ledgers on all of them. Dropping only rank 1's page cache of the Engram file (`posix_fadvise` `DONTNEED`), cache off, prompts of 7,650 and 29,258 tokens: 2,077-2,109 → 1,919-1,927 tok/s (-8%, 663-725 MiB read) and 2,129-2,171 → 2,077-2,093 (-3%, 2.7-3.1 GiB) |

The prompt cache's own work is small: rank 1 ran 748 stash copies for six
prefills in 33 ms in all (8.5 ms at most), rank 0's snapshot took 2-10 ms per
request, and the grid stops that split a 28.5K prompt into six chunks (two with
the cache off) leave it within 2% once the Engram pages are warm (2,083-2,138
against 2,124-2,166 tok/s).

Exact options not taken:

- **Indexer split by positions**: each rank scores half of the compressed rows
  and the pair merges per-rank top-512 lists. It saves at most ~0.3 ms per
  token at 26K and adds 8 exchanges per token (~0.25 ms): below noise.

## Rejected

- Decode attempts, all bit-identical but not faster on `UD-Q2_K_XL`: the
  single-token router loading all 20 row chunks before its FMAs (26.1 →
  29.3 us); the fused HC expand, collapse and norm over 8 workgroups with a
  last-block norm (8 → 14 us); expert GEMVs with 1 or 4 blocks loaded ahead
  instead of 2 (only `IQ2_S` gate/up gained, 219 → 212 us); `IQ2_XXS`
  activations held in registers; `IQ2_XXS/XS/S` weights assembled by
  permutes from {0, 1, 2} codebook selectors and 0x00/0x80 sign bytes (≈4 →
  ≈2.75 VALU operations per weight; cache-resident time −9%/+5%/+5%, streamed
  176/203/225 against 175/189/219 us, so the kernels are not VALU-bound);
  the routed gate/up launched unordered behind the shared expert's down
  (inside the noise, and unsafe when the store uploads its tables first);
  decode Engram rows copied by a kernel from pinned memory instead of a DMA
  upload (8.6 → 6.2 us before the projection); the attention combine run by
  each head group's last split block instead of its own launch (tg256
  19.93/20.00 → 19.96/19.96, DSpark 49.9 → 49.5: one block combining 16
  heads costs what the launch saved); top-k histograms adding a wave's lanes of
  one bin in a single LDS atomic (top-k is 56 ms of a 25.3 s pp2048 at d32K
  and did not move); 128-value activation stages for 64-slot routed tiles
  (two barriers per weight block instead of four: IQ2_XXS gate/up −2%, IQ2_S
  +10%, MXFP4 +6% per call, no net change).
- The prefill routed FP16 GEMMs reach 27-29 TOPS for every gate/up format
  under the same random routing (`ds41_f16_bench`): with ~32 slots per
  expert at 2,048 tokens a 64-slot tile is half empty, so dequantization,
  not the format, sets the rate.

- Expert cache use half-life 4,096 tokens or use cap 8 (instead of 2,048
  and 4): three 512-token DSpark replies ran at 7.46/11.44/11.25 and
  7.45/11.39/11.44 tok/s against 7.45/11.42/11.34, with identical text and
  96.7-96.8% route hits either way. Max class 8 (not 7): 7.42/11.39/11.62,
  one run, within noise.
- A checkpoint at a user turn within 64 tokens of a streamed prompt's end,
  offered as a shared prefix, with that step's decoder replay starting 140
  rows before it: cache-edits `last_user` and `rewind` edits took 991 and
  537 ms instead of 8,863 and 6,940, but cold 3.6-3.8K-token prompts were
  slower in all six alternating pairs (+0.1 to +4.3 s; 18,270/17,417/16,293
  and 19,028/16,509/16,791 → 19,939/21,671/16,424 and 20,179/17,083/17,255
  ms). The rows after the checkpoint leave the wide pass and miss the experts
  it loaded, and greedy text changes. In-pass checkpoints (above) hold no
  decoder rows and cost a cold prompt nothing. One within 140 rows of the
  end would hold them: the decoder windows start at the replay start
  (`window_floor`), so a capture at B needs its own replay segment from
  B-140 beside the prompt's from end-140, with a window floor per segment;
  one batch can run both and share the reads.
  Batched evaluation already gives each decoder its own floor and window
  ring (`each` in `v41_decode.cpp`), so the segment can be a second decoder.
- Multi-token BF16 matmuls for verification: faster by 0.2-0.35 ms per cycle,
  but they change rounding (E66).
- Every admitted miss read straight into its slot: replies took 1.2% longer
  and the agent replay 1.8% (E120).
- `Q8_0` matrix cores at verification widths: the split GEMV is already at
  1.00-1.10 × one token's time (E133).
- Side-stream MALL weight prefetch from Inkling 2 and Flash-Next: AR decode
  5-6% slower, as the routed experts already saturate DRAM (E140).
- A router-free sweep of the next layer's uncached experts: it read 3.6× the
  demand volume.
- MXFP4 expert GEMV rows staged through LDS by 16-byte region copies: bit
  exact, but 158/202 GB/s (up/down) against 223, as only two waves can keep
  the lane order. Whole 128-byte lines are faster (above).
- Streamed-cache eviction that keeps a miss in its own size class (32 or 128
  candidates, with or without a larger-class fallback when none can go):
  decode +28% on a 64 GiB cache, but prefill 35-47% slower after the first
  long prompt, as the classes never trade slots and route hits stay at 76%.
  128 candidates under the current rule: prefill 1-3% slower on a 32 GiB cache.
- Next-layer prediction on every decode step for `UD-Q4_K_XL`, whose 277 GiB
  of experts leave 60% cached: tg512 8.5 → 6.5 tok/s, as wrong predictions
  raised reads from 42 to 64 MiB/token without raising route hits.
- Larger expert stages for wide prefill (256-row prefetch with 128-row demand,
  or 160-row prefetch): real prompts 210 → 192 and 203 tok/s.
- 48 expert read workers (prompts 232, 206, 348 tok/s against 32's 237,
  212, 357) and 2 MiB read tasks (tg512 8.19-8.29 against 8.41-8.51).
- 128 Engram read workers for wide prefill: layer 14's wait went from 0.8 s
  to 0, but the extra small reads slowed expert reads (prompts 222, 214, 335
  tok/s against 237, 212, 357). The pass reads 75-105K distinct 4 KiB pages
  per Engram layer, so removing duplicate rows would not save drive time.
- 64 Engram read workers: prompts 228, 216, 354 tok/s against 32's 237,
  206, 361; no net gain.
- One grid checkpoint per streamed prompt (the deepest 2048 multiple), so an
  edit of the last message reuses most of it: the extra pass split read
  36-52% more bytes per token and slowed real prompts to 184, 145 and 267
  tok/s (from 231, 204, 353). In-pass checkpoints keep that reuse without
  the split.
- Admitting the last 128 prompt rows' experts (instead of 16): identical
  decode hit rate and speed (11.08 against 11.05 tok/s).
- 128 KiB read tasks for small phases (eight times the commands): one missed
  expert 5.8 ms against 512 KiB's 6.55 and decode reads 3.02 against
  2.81 GiB/s, but decode then issues 10-19K commands/s instead of 3-4K and
  the drive throttled (see Streaming) late in the second of two consecutive
  runs, serving replies' reads at 0.7 GiB/s. 256 KiB (5.7 ms raw, against
  6.2 and 5.15 for 512 and 128 KiB) doubles the commands. For phases of
  sixteen experts up, no task size beat 1 MiB.
- One wait per worker buffer for a small phase's uploads instead of one per
  128 KiB task: one missed expert 5.89 against 5.83 ms; the uploads (0.09 ms
  each, in parallel) are not what the stall waits for.
- Reading a decode batch's admitted misses straight into their cache slots,
  as large batches do, instead of the demand stage: one missed expert 5.64
  and 5.81 ms against 5.83 and 5.77 in two alternating pairs.
- No next-layer prediction for a long prompt's decoder replay (its last 137
  rows): the same bytes read (62.8 against 62.5-63.1 GiB) and the same speed
  (229.8 against 229.3 and 231.1 tok/s) on a 5.2K-token prompt.
- Other eviction orders, replayed offline on a recorded routing trace of a
  5.2K-prompt code chat (current rule 104 MiB read per decode row, Belady's
  optimum 57): a TinyLFU admission filter, decayed LFU and hyperbolic
  ordering all read as much or more.
- Altas's expert cache (gaetan-puleo/altas `unhit_decay`), replayed with
  `evict_sim.py 'altas:...'` on a `UD-Q4_K_XL` trace of 36 mixed chat
  requests over three sessions (92.85% route hits, 49.9 MiB read per token;
  the replay reproduces 96.3% of the recorded hits). Against the store's rule
  (`classlru`: 2.14% decode misses, 625 GiB decode and 781 GiB prefill
  reads, 588 s modelled stall): `freq * exp(-age / tau)` with never-hit seeds
  evicted first and the previous prepare's experts protected misses 1.99% at
  tau 128 tokens but reads 848 GiB in prefill (598 s), 2.40% at 256 and
  3.83% at 2048; its two-hit ghost admission for batches raised decode
  misses to 2.35%, and a 512-expert prompt admission budget to 2.10%.
  Belady's optimum misses 1.05%. Of the 80.5K missed experts only 5.3K had
  never been seeded or routed, so a calibrated seed ranking (altas's
  largest gain) has little to recover here.
- A 4-bit screen for the greedy head, after altas's exact 6-bit head (the
  two-bit sketch above replaced it: a dithered code gives a far tighter bound
  than Cauchy-Schwarz): a Q4_K copy of
  the Q6_K output head (372 MB) bounds each row's logit by Cauchy-Schwarz
  (`|q6 . x - q4 . x| <= |q6 - q4| |x|` plus summation error), and only the
  4-row workgroups that may reach the largest lower bound run the head's row
  code, the rest -inf: bit-identical (same greedy hash, tested on ties and
  nonfinite inputs), but the bound kept 0.1-20% of the workgroups on real
  text and about a third in `gufo bench`, so screen and rescore took 1514 +
  748 us against the head's 2239 (tg256 20.29/20.23 against 20.18/19.81,
  within noise). Against a 6.56-bit head a 4-bit screen leaves too little;
  altas screens a BF16 head. Offline, on 384 real normed rows of four
  greedy prompts, tighter bounds help little: per 32-value group
  (`sum_g |dw_g| |x_g|`) the searched Q4_K copy keeps a median of 738 rows
  (p90 11,184), and the head's own top 4 of 6 bits, which a split-plane
  layout could screen without a copy, 630 (p90 10,069, max 76,522); 3 bits
  keep nearly every row. Screening 4.56 bits per weight costs 1.56 ms, so
  even a free rescore saves at most 0.6 ms of a 49 ms greedy token.
- Prefill HC state passes over four tokens per 640-thread block (each
  token's sums in the same order, `fn` reread once per four tokens instead of
  every one or two): bit-identical, but pp2048's state passes took 118 ms
  against 110, so the 2 MiB `fn` reads from the cache did not bound them.
  BF16 matrix-core operands read whole from LDS instead of half and four
  `permlanex16`s (as the dense FP16 kernel now does): 52 → 72 ms per pp2048,
  as the padded 40-value rows make the second read conflict.
- Dense FP16 waves of 32 weight rows (two B fragments per activation
  fragment, halving LDS reads per product): bit-identical, but 128-token
  tiles spill (256 VGPRs) and 64-token tiles ran 33-41 TOPS against 41-44.
  Routed FP16 halves holding their own projection (gate in half 0, up in
  half 1; each half computes its own output rows), dropping the half-select
  of the shared sub-block words: 0.3-1.9% faster, and `MXFP4` changed bits.
  64 Engram read workers instead of 32: drive read latency 0.55 → 1.15 ms
  at the same throughput, fresh 2.5-3K-token prompts unchanged.
- Widening the last dense tiles of any batch to 144 tokens to absorb its
  remainder: 5-12% faster per matrix in short loops, but after 15 s of load
  4.5-8.7% slower at 3,376 rows (−1.5% at 2,968). Kept for the replay only.
- Activation halves swapped by permutes instead of a second shared-memory read
  in the routed kernels, after 15 s of load at 4,096 rows: gate/up 3-5% slower
  for `IQ1_S`, `IQ2_XXS`, `IQ2_S` and `MXFP4`, which read both halves, and 2-4%
  faster for `IQ3_XXS`, which swaps them. Each format keeps its form.
- 8,192-row default passes for streamed `UD-Q2_K_XL`: they would save 0.25 s
  per 8K tokens and take 2.7 GiB from a cache whose misses already cost 2 ms a
  decoded token. Not taken.
- Queueing a streamed prompt layer's shared expert before the host plans its
  routed experts, as decode does: the gap it would fill is 0.25 ms a layer,
  0.3% of an 8K prompt. Not taken.
- 32-slot routed tiles for passes whose experts get few slots (140-2,048 rows,
  five gate/up formats): within 1% of 64 slots up to 1,024 rows and 8-15%
  slower at 2,048. Such passes are bound by DRAM (170-205 GB/s), not by the
  registers and shared memory a tile holds.
- Attention variants, bit-identical and slower: compressed rows' addresses in
  scalar registers, their indices read by lane from shared memory (+15%) or
  by scalar loads (+8%: a scalar load shares the shared-memory wait counter,
  so every barrier waited for its cache miss); eight waves per SIMD instead
  of six (15.0 against 13.1 ms, with FP16 window rows to fit 192 registers).
  Loading each score fragment during the product before it: −0.4%, noise.
- A pass's Engram reads in file order, so neighbouring reads would share the
  DRAM-less drive's address-map pages: 100K reads at 71K/s against 57K/s
  while the drive is fast, but 20K/s against 28K/s once it throttles.
- Direct (`O_DIRECT`) Engram reads instead of buffered ones: 60-65K reads/s
  against 52-61K while the drive is fast and 10-30K for both once it throttles
  (19 alternated runs of 60K reads). Two series of three runs each had shown
  twice the rate before the order was balanced.
- More row tiles per expert workgroup (`kTiles` 2-4 for every format's
  gate/up and down, amortizing the IQ grid's staging and the tail): within
  noise of 1 for IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/MXFP4 single tokens.
- IQ2_XXS grid points as floats and its 128 sign patterns as 8 masks in LDS
  (12 KB), so a weight is one xor and one FMA instead of a byte conversion,
  a shift and an and-or: bit-identical, but four random 16-byte LDS reads
  per 8 weights cut the gate/up pass from 212 to 72 GB/s.
- The model drive's random-read ceiling under `fio` (io_uring, direct):
  1.30 GB/s at 1 MiB queue depth 8, 1.03 at depth 32, 1.99 at 512 KiB with
  two jobs, 1.87 at 4 MiB with two (encrypted root, AES-XTS).
- Prefetching decode misses from the router alone: the next layer's
  predicted top 6, one layer ahead, named 23% of the experts that then
  missed, and 20% of what it named was needed.
- Prompt batches under 1,024 rows predicting the next layer only after a
  miss in the pass (as before decode prediction was removed), to recover
  short cold prompts' prefill: streamed `UD-IQ2_XXS` 1214 on a 94 GiB cache,
  12 short chat prompts after one another, prefill per prompt unchanged (for
  example 1,348 and 1,758 ms against 1,331-1,333 and 1,757-1,758) and the
  same 17.3 MiB read per token. Those prompts' prefill is 3-7% (40-90 ms)
  slower than main because the cache holds less: decode no longer prefetches
  (69 against 152 GiB prefetched over the run, 92.5% against 94.2% route
  hits), while each of those requests decodes 1.2-2.7 s faster.
- Routed LoRA updates summed per token in decode: 5.8 → 16.6 us per launch, as
  one longer block replaces six concurrent ones. Prefill keeps the sum.
- Routed experts' gate/up and down projection chained in one launch like the
  dense pairs: bit-identical and 4-20 us faster standalone for six experts
  (`IQ3_XXS` into `IQ3_S` 382 → 366 us), but in the model the two launches
  already ran faster than standalone (`IQ3_XXS` pair 352 us against the
  chain's 357) and the profiled token stayed at 50.26 ms. The chain holds
  both formats' registers (199-222 VGPRs against 144), and `IQ2_S`/`IQ2_XS`
  gate/up lost even standalone.
- The HC expand + collapse-norm after the attention as the `o_a`/`o_b`
  chain's third stage (bit-identical: its 256-thread workgroups expand
  256-column chunks once every `o_b` tile is stored, and the last one rebuilds
  the 1024-thread kernel's sums of squares, reciprocal and products in their
  emitted order): the chain took 351 against 341 us and the gap after it
  stayed at 9 us, with the mix joined before it (+4 us): 360 against 360 us
  for chain, gap and kernel.
- The gap after the `o_a`/`o_b` chain (8.3 us, 2.4 after the shared expert's,
  whose 208 VGPRs leave 8 of its 48 workgroups waiting): 60 KB of LDS per
  workgroup gave 4.7 us but a 344 us chain (339); 48 extra workgroups that
  sleep until every `o_b` tile is claimed gave 4.7 us and 342 us (Q8_0) and
  left Q6_K's gap at 9.4 us. Either way the chain's end moves, not the token.
- `IQ2_S` gate/up loading 4 blocks ahead in the model: 220 → 199 GB/s.
- The q/kv norm in one token's `q_a`/`kv` pair launch (bit-identical: the
  last two workgroups to store their rows norm kv and q as the norm kernel's
  blocks do): the pair took 49.7 us and the profiled token 48.97 against
  48.93 ms, because the norming workgroups wait for every row.
- Cheaper `IQ2_S` gate/up decoding. Dropping parts of the work outright, which
  gives wrong values, bounds what any rewrite could gain: no small-field loads
  229 → 224 us per pair and 0-2% grouped, no sign application 229 → 224 us and
  0-8% grouped, word-aligned loads 0-4% slower grouped. Sharing the small
  fields across a row's lanes with DPP8 (three loads instead of five) was
  227-232 us per pair and 2-5% slower grouped.
- Resident expert workgroups that claim tiles from a counter: only `IQ1_S`
  gained (3%). The resident router on a side stream: inside the noise.
- Gaps a profiler shows but the engine does not have: about 3 ms every ten
  tokens, and 50-90 us every few launches of a DSpark cycle. Without the
  profiler the host has queued a whole cycle after 3 ms of its 45-90 ms.
- The HC mix inline instead of on its side stream: 49.30 against 48.93 ms per
  profiled token.
- Host time at a decode token's start: 3.6 us from the argmax's return to the
  next evaluation, 24 us to the engram hashes and 47 us to `init_hc`; the rest
  of the 80 us gap is the device copy and launch.
- Reading the next projection's first 2-24 MB on a side stream while the small
  kernels before it run (after q_b for `o_a`, after `o_b` for the shared
  expert, after the experts for the next q_a/kv), started by an event behind
  the previous projection: the projections then read 15-17 us faster from the
  last level cache, but the small kernels beside the prefetch slow by more
  (`attention_split` 8 → 11 us at 40 workgroups, 32 us at 640), and each
  event adds about 3 us to the main stream's gap. Token 49.29 → 49.38 ms at
  40 workgroups, 50.45 at 640.
- One launch for one token's q_a/kv pair, both norms and q_b, chained as
  `o_a`/`o_b` are (bit-identical, Q8_0 and Q6_K): 250 against 238 us for the
  three launches at the chain's 48 workgroups. q_b's 1280-wide rows make
  4,096 short tiles, and a resident workgroup claiming them one at a time
  reads slower than a 4,096-block grid. The best of 48-640 workgroups and
  1-8 tiles per claim (96, 8) took 234.6 against 237.3 us standalone on Q8_0
  and nothing on Q6_K; in the model 243 + 2 against 247 us (Q8_0) and 197 + 2
  against 197 us (Q6_K). A launch boundary here costs about 2 us, so chaining
  short GEMVs gains no more than that.
- The kernel after a chained launch starts 6.6 us after it ends, against
  1.9-2.0 us after a grid GEMV, and a bridge behind the chain does not help:
  with fewer workgroups than the device holds, the anyorder bridge runs as the
  chain starts instead of at its tail. Launching more workgroups than fit (96
  at 192 VGPRs) brings the gap to 1.9 us, but slows `o_a`/`o_b` themselves
  (Q8_0 339.6 → 346.6 us, Q6_K 262 → 282) more than it saves. The shared
  expert's chain (208 VGPRs, 40 resident of 48) already has the short gap.
- Other decode attempts on `UD-Q2_K_XL`, none faster: holding the routed down
  projection behind the next layer (DSpark 29.75 → 29.42 tok/s); a host
  cache of dequantized embedding rows (the page cache already serves repeats;
  first touches are the cost); a resident embedding table (its 703 MB come
  out of the expert cache); `O_DIRECT` Engram reads.
- DSpark verification, profiled on `UD-Q2_K_XL` (16 rows 178-195 ms, 6 rows
  112 ms, one token 50 ms): the routed experts are 54% of a 16-row pass and
  read each distinct expert once, the dense matrices 25%, the drafter 6.4 ms
  a cycle. A fifth of the GPU's time is idle, most of it waiting on missed
  experts' reads (4-10 ms each). Attempts, none faster:
  - The store's wait for a batch's routes spinning on an event instead of
    `hipStreamSynchronize`: tg256 60.2/55.2 against 61.1/61.3 tok/s. The
    30 us between the routes' copy and the expert plan are the store's
    resolve (10 us) and the launches (14 us), not the wake-up.
  - One grid of mix blocks for all of a batch's tokens, reading each mix row
    once: bit-identical, but slower alone (16 tokens 35.2 → 40.6 us). The
    per-token blocks already find the 2 MB of mix rows in cache; the mix's
    145-318 us in a pass is its side stream waiting for wave slots, off the
    critical path.
  - The null stream waiting until the router stream reached a batch's router,
    so the shared expert queues behind it: the router still took 155-213 us
    beside the shared expert (44-100 us alone). It stays the critical path of
    a verification layer, about 50 us of idle GPU per layer.
  - One launch for a batch's router: the matvec in 128-thread blocks, whose
    last blocks to finish route one token each. Bit-identical, and in the
    profile the routes land before the shared expert ends (router 157 + 35 →
    105 us, idle in a two-row pass 5.8 → 2.7 ms), but without the profiler
    tg256 61.5/61.4 → 61.2 tok/s and chat 28.19 → 28.23: the gap was the
    profiler's.
  - Block verification (Sun et al. 2024) for sampled blocks: exact, also
    with the confidence cut, as a block's length depends on its drafts alone.
    The drafter proposes its top token as a point mass from 0.7, where the
    rule equals the per-token one, so it applied to 17 of 463 cycles of a
    temperature 1 chat and kept as many drafts in expectation (6.3 against
    6.3). Sampling every position's q instead trades the point mass's
    acceptance p(top) for 1 - TV(p, q), lower wherever the target is surer
    than the drafter.
- DSpark policy, traced on six chat prompts (`UD-Q2_K_XL`, 256 tokens each):
  greedy 28.2 tok/s over 649 cycles, temperature 1 31.1 over 463 drafted
  ones. A cycle is the 2.4 ms head, the 5.2 ms drafter and a verification of
  49 ms (plain), 68, 80, 93, 103, 110 ms for one to five drafts, the rows'
  routed experts at the memory's bandwidth. The learned confidence is
  calibrated within 0.05 in every decile (0.55 predicted and observed, 0.97
  against 0.99), and the sampled cut at 0.6 sits where another row stops
  paying: a row is worth verifying while its chance of being reached and
  accepted exceeds its 10-13 ms times the request's rate (0.3-0.4 here), and
  the first row past the cut is accepted 19-51% of the time after a first
  draft accepted 72%. Draft trees, several drafts per position and pipelined
  drafting (surveyed: SpecTr, traversal verification, DDTree, PEARL) all
  spend rows below that bar or a drafter pass that is 7% of a cycle.
- DSpark drafter, by what 16,774 recorded draft rows would have proposed
  (December 27, 2026): a draft vocabulary of the 24,000 to 65,000 most frequent
  tokens loses 4-13% of the accepted drafts; a one-bit head over the 3,840,
  3,072, 2,560 or 2,048 strongest columns accepts 73.3, 72.8, 72.1 or 70.7%
  against 73.4% with all 5,120; candidates chosen without the Markov bias lose
  more; 3-bit inputs lose 0.05 points. 8-bit inputs make the one-bit head slower
  than the two-bit one at 20 rows, since it then waits for its arithmetic.
  Keeping the drafts left over from a rejected block, dropping a verification's
  rows once an earlier one is known to fail, and refitting the acceptance
  estimate gain at most 1%.
- Direction adapters (E97) are not part of the core engine.
- Routed gate/up prefill kernel variants, all bit-identical and slower at
  8,192 tokens (`IQ2_XXS` 60.5 ms): a branch-free body for tiles with all
  slots live (61.6); unrolling two of the four stages (65.7; `IQ2_S` 77.0
  against 65.1); half-wave activation swaps for `IQ2_XXS` (61.4); 160-slot
  tiles (68.0, down +30%: the ten tiles' accumulators spill at 256 VGPRs and
  49.8 KB of LDS leaves four waves per SIMD). With exactly 128 slots per
  expert the same work takes 54.6 ms: random routing loses ~9% to second
  tiles that decode every weight again for one or two 16-slot products.
- Starting a decode prediction's router after the resident experts are
  launched instead of beside them (December 24, 2026): the router pass ran
  alone, 0.29-0.32 → 0.07-0.08 ms, but the next layer's attention mix waits
  behind it, and more predicted bytes landed unused. Twelve 256-token chat
  prompts, identical text, alternated: `UD-Q4_K_XL` one drive 11.81 → 11.70
  tok/s, 1214 `UD-IQ2_XXS` default cache 32.73 → 32.22. Beside the resident
  experts the router's time is hidden by them, not on the critical path.
