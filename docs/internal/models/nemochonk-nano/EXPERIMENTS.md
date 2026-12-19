# NemoChonk-Nano-95B-A7B experiments

As of December 19, 2026. Engine prefill rates are `nemochonk_nano_spec_check`
on gfx1151; every retained change keeps the chunk-invariance dump identical.

| Change | Outcome |
| --- | --- |
| Decode GEMVs reading the weights once for up to 8 rows; attention with 4 keys (QK) and 16 values (PV) in flight | **Retained.** Batched decode B=8 75.7 → 99.8 tok/s aggregate; one-session decode 32.6 → 34.5 tok/s. Same per-output arithmetic. |
| Batched MTP steps (HTTP, 2048-token prompts, aggregate tok/s, drafting vs one token per session) | **Retained for at most two sessions.** C2 67.5 vs 62.2; C3 72.9 vs 82.7; C8 102.1 vs 130.7 (one 16-row pass) and 76.2 in two 4-session passes. |
| Prompt passes of 32,768 rows instead of 16,384 | **Retained.** 30K engine 2,295 → 2,340 tok/s; HTTP 27.8K 2,185 → 2,267. More tokens per expert in the MoE GEMMs. |
| F16 HC reads, gated GDP norm, MoE latents and FFN hidden rows when only matrix-core GEMMs read them | **Retained.** The GEMMs round their inputs to F16 anyway, so values are unchanged; 8K 2,244 → 2,276 tok/s. |
| 192-token GEMM tiles for long-K projections on F16 input | **Retained.** Dense down −6.5%, shared down −1%. Loses 2–11% on gdp_proj, up projections and gdp_out, which keep 128. |
| Indexer scores at the pass's key range instead of the full context | **Retained.** 256 MiB of scores held 64 rows at a 1M context; now about 2,200 rows at 30K. 8K +0.9%. |
| TopK radix passes over an LDS list after two row reads | **Retained.** 408 → 255 ms per 30K prompt. |
| GDP conv fused into the projection epilogue | **Retained.** Its norm scale is computed once per row group. |
| Four scale copies so the dense GEMM's block-scale FMAs dual-issue | **Retained.** 128 → 45 dual + 39 single FMACs per 32 WMMAs. |
| GDP recurrence with all four state dots in one row sum and hoisted key dots | Rejected: recurrence −3%, but the key-dots kernel costs more. The recurrence is bound by input-load latency, not its arithmetic chain. |
| Lower register pressure in the fused GDP projection epilogue (six variants) | Rejected: the K loop is identical; the conv only costs VOPD pairing (38 vs 51 dual FMACs), which moves 37–57 with unrelated epilogue changes. Splitting the conv out would bring back the costs the fusion removed. |
| Weight panels sized in F16 bytes for F16-input GEMM tiles | Rejected: neutral except dense down (−4% at panel 4, about 0.1% of a pass). |
| MXFP4 decode without the −0 to +0 fix | Rejected: not byte-identical. About 6,000 of 84M F16 h values move by one ulp: gfx1151 WMMA sums are not blind to the sign of a zero term. |
| MXFP4 decode with one fewer VALU op per 4 weights (+0 kept) | Rejected: exact but within noise (up −0.5%, down ±1%); the MoE loops wait on LDS and WMMA, not VALU issue. |
| MoE tail classes on a second stream beside the 96-token tiles | Rejected: co-resident but no throughput gain; the 96-token kernel saturates SIMD issue. Up +1–4%, down +11–18%. |
| Two MoE 96-token blocks per WGP (192-VGPR budget) | Rejected: exact, but spills; MoE per layer +7% at 2K, +11.5% at 16K. At one block per WGP the loop runs at about 51% of WMMA and 53% of LDS peak. |
| MoE tiles of 128 tokens (8 fragments) | Rejected: spills; 8K −0.4%, 16K +0.8%. |
| HC write that stores the next FFN read's stream combination | Rejected: about 0.6%, and it changes rounding; HC kernels already run at 185–200 GB/s. |
| Balanced MoE token split | Rejected: 0 to +2.7% slower. |
| Loom-style dense numerics (F16 weights, no per-block FMA) | Rejected: slower; WMMA throughput drops on full-mantissa operands. |
| Int8 activations | Rejected: gfx1151 int8 WMMA (56.9 TOPS) is no faster than F16 (54.9). |
| F16 hi + lo router | Rejected: KL 9.44e-4 → 9.69e-4 for +0.5%. |
| Decode MoE reading each expert once for all rows that chose it (verify rows, batched sessions) | Rejected: exact, but 3-row verify Down 233 → 239 µs and Up 211 → 251 µs. Consecutive tokens almost never share one of their 10 of 512 experts. |
| Decode argmax in 64 blocks per row, the last one combining; MoE down with two rows per wave | **Retained.** Argmax 109 → about 10 µs; MTP 50.2 → 52.3 tok/s, 8 batched sessions 87.4 → 99.5. Up with 2 or 4 rows per lane group is slower (87–89 vs 83.5 µs). |
| MTP draft head from a 4-bit copy (symmetric int4 per 32 values) of the first 131,072 output rows, built at load | **Retained.** 226 instead of 428 MB a draft. MTP 52.3 → 54.1 tok/s at 2K, 51.0 → 53.3 at 8K, the same drafts accepted (72.6%, 70.4%). Verification still uses the Q8 head. |
| MXFP4 experts stored chunk-major (each 128-value chunk of all an expert's rows contiguous, planes padded 256 B); decode MoE with a wave per 32 rows of one chunk | **Retained.** Prefill MoE down at 2,048 tokens 8.2 → 6.4 ms a layer, up −2 to −4% (bench); pp2048 2,049 → 2,169 tok/s. Decode up 83 µs, down 87 → 84 µs (3 rows: 211 → 189, 233 → 192); MTP 54.1 → 55.4 tok/s. Prefill output unchanged; decode MoE sums in a new fixed order. |
| Decode MoE on chunk-major experts with 4 lanes per row, or one chunk per wave | Rejected: up 90–92, down 105–110 µs. 1 KiB runs per chunk read slower than a wave's 2 KiB. |
| Request logit rows (the last row, in-pass checkpoint rows) through the head GEMV instead of the prompt-pass GEMM | **Retained.** 11.0 → 3.6 ms per prompt; pp2048 2,169 → 2,185 tok/s. Checkpoints and pass ends share the kernel (cache test passes). |
| Decode: MoE combine fused into the latent RMS norm; verify rollback in one copy launch (was 64) | **Retained.** Same arithmetic; AR 32.5 → 32.6, MTP 55.4 → 55.6 tok/s. |
| HIP graph replay of decode launches (600-kernel microbenchmark) | Not pursued: 2.01 instead of 2.27 µs a kernel, about 0.15 ms a token, against moving every position argument into device memory. The cost is the per-dispatch gap, not host launches; a grid barrier costs 0.8 µs. |
| Decode router: selection folded into the router GEMV's last block (one launch, same arithmetic) | Rejected: 49.4 µs against 23.6 + 13.7 µs apart. Selection is a serial latency chain; behind the GEMV's slowest block it gets longer. Router GEMV in 2-wave blocks (256 instead of 64) or unrolled ×4: unchanged, 23.6 µs. |
| Decode MoE up/down with a compile-time-unrolled chunk loop | Rejected: up 83 → 99 µs, down 84 → 101 µs (fewer loads in flight); the runtime-stride loop stays. |
| Prefill MoE up in one mixed launch (all tile classes, as down) | Rejected: exact, pp2048 2,185 → 2,161 tok/s. |
| Prefill MoE token fragments read once per half-wave from LDS (lanes 16–31 read the pair's second fragment; permlanex16 + selects rebuild both) | Rejected: exact, half the LDS reads, but pp2048 2,185 → 2,064 tok/s. The inner loop has 14 instructions a WMMA (2 `ds_load_b128`, 2 `v_perm`, 1.2 waits); 12 more VALU a WMMA costs more than the LDS saves. |
| Prefill HC write/read kernels | Not changed: 1.23 ms (write + store + reads) and 0.63 ms (pending write + reads) at 2,048 rows move 180–195 GB/s, at the bandwidth ceiling. |
| Decode `GemvQ8`: exact `kTokens` for rows 1/2/4 (and 3 when one row/wave), one row per wave for `n` in [3072, 4736] (`rows <= 4`) | **Retained.** Fixes the `rows=2` slowdown (`gdp_proj` 324.2 → 263.8 µs, `head` 3,724 → 3,562 µs); `gdp_out` −10 to −16%, `up_shexp` −5 to −15%, `latent_up` −3 to −19% (`gemv_bench`). Engine `verify 2` 30.91 → 30.58 ms; `gufo bench` pp2048 2,274 → 2,372, pp8192 2,305 → 2,363 tok/s. Bit-identical outputs. |
| Prefill MoE folded `block2`: accumulate WMMAs directly into `acc` (drop `t[kG]`, `zero` when `Fold`, 96 F32 adds/chunk) | **Retained.** `gufo bench` pp2048 2,372 → 2,430 (+2.5%), pp8192 2,363 → 2,413 (+2.1%) tok/s; `spec_check` pp2048 2,239 → 2,249 tok/s. Mean KL vs previous 9.8e-5 (99.80% top-1), chunk-invariant, `spec == AR`. |
| Prefill MoE `TN=2` with 16-K slices (`up=2x8`, `dn=2x8`, `up=2x16`) | Rejected: regressed to 2,264 / 2,066 / 2,264 vs 2,430 tok/s (VGPR pressure + serial 16-K loop). |
| Prefill Q8 `GemmQ8RegWKernel`: fold F16 block scale directly into F16 B weights, accumulate directly into `acc`, drop `RegW192` and `Occ1` (`k >= 6144`) | **Retained.** Eliminates `sc[4]`, `t[kG]`, `zero`, and per-block F32 scale FMAs. `prefill_bench` dense shapes +8 to +32% (`gdp_proj` 29.06 → 38.62 TF/s, `dense_up` 30.06 → 38.94 TF/s); `gufo bench` pp2048 2,430 → 2,491 (+9.5% vs base), pp8192 2,413 → 2,504 (+8.6% vs base); `spec_check` pp2048 2,249 → 2,326 tok/s, MTP3 screened 58.5 → 62.1 tok/s. Oracle KL vs base 7.22e-5 (top-1 99.61%), chunk-invariant, all dense checks pass. |
| Prefill router `GemmBf16SplitKernel`: double-buffered `sa`, `v16s` vector loads, `LdsBarrier`, 2-part BF16 split | **Retained.** `gufo bench` pp2048 2,489 → 2,534 (+1.8%), pp8192 2,503 → 2,512 tok/s; `spec_check` pp2048 2,326 → 2,346 tok/s. Oracle vs base meanKL 1.75e-4, top-1 99.80% (`3-part` double-buffered hit 2,496 tok/s / meanKL 8.92e-5 due to 54 KiB LDS occupancy drop). Chunk-invariant, `spec == AR`. |
| `HcWriteReadKernel` / `HcReadRegs`: `float4` loads/stores (`v4h` for F16 outputs), hoist `mix`/`w` into registers | **Retained.** `gufo bench` pp2048 2,534 → 2,539, pp8192 2,512 → 2,536, tg128 35.52/35.18 → 35.75/35.47 tok/s; `spec_check` pp2048 2,346 → 2,364, verify 2/3/4 −0.16 ms each, MTP3 screened 60.3 → 62.5 tok/s; `batch_check` AR batched 102.9 → 103.6 tok/s. Oracle vs base meanKL 2.65e-4, top-1 99.80%. |
| `GdpRecurKernel` `float4` state load/store | Rejected: `gufo bench` pp2048 2,539 → 2,524, pp8192 2,536 → 2,509 tok/s (extra VGPR unpacking pressure). |
| Prefill MoE `Fold`: replace 2-block `block2` with 1-block `block_fold` (`a[2][2]`, `b0..b1` per block) | **Retained.** Bit-identical WMMA order (`spec_check` AR logits unchanged `7da54e725b2162d2`, `spec == AR`, chunk-invariant). `gufo bench` pp2048 2,539 → 2,575 (+1.4%, +13.2% vs base), pp8192 2,536 → 2,542 (+10.3% vs base); `spec_check` pp2048 2,364 → 2,378 tok/s. |
