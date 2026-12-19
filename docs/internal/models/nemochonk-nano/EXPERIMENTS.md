# NemoChonk-Nano-95B-A7B experiments

As of December 19, 2026. Engine prefill rates are `nemochonk_nano_spec_check`
on gfx1151; every retained change keeps the chunk-invariance dump identical.

| Change | Outcome |
| --- | --- |
| Prompt passes of 32,768 rows instead of 16,384 | **Retained.** 30K engine 2,295 → 2,340 tok/s; HTTP 27.8K 2,185 → 2,267. More tokens per expert in the MoE GEMMs. |
| F16 HC reads, gated GDP norm, MoE latents and FFN hidden rows when only matrix-core GEMMs read them | **Retained.** The GEMMs round their inputs to F16 anyway, so values are unchanged; 8K 2,244 → 2,276 tok/s. |
| 192-token GEMM tiles for long-K projections on F16 input | **Retained.** Dense down −6.5%, shared down −1%. Loses 2–11% on gdp_proj, up projections and gdp_out, which keep 128. |
| Indexer scores at the pass's key range instead of the full context | **Retained.** 256 MiB of scores held 64 rows at a 1M context; now about 2,200 rows at 30K. 8K +0.9%. |
| TopK radix passes over an LDS list after two row reads | **Retained.** 408 → 255 ms per 30K prompt. |
| GDP conv fused into the projection epilogue | **Retained.** Its norm scale is computed once per row group. |
| Four scale copies so the dense GEMM's block-scale FMAs dual-issue | **Retained.** 128 → 45 dual + 39 single FMACs per 32 WMMAs. |
| GDP recurrence with all four state dots in one row sum and hoisted key dots | Rejected: recurrence −3%, but the key-dots kernel costs more. The recurrence is bound by input-load latency, not its arithmetic chain. |
| MoE tiles of 128 tokens (8 fragments) | Rejected: spills; 8K −0.4%, 16K +0.8%. |
| HC write that stores the next FFN read's stream combination | Rejected: about 0.6%, and it changes rounding; HC kernels already run at 185–200 GB/s. |
| Balanced MoE token split | Rejected: 0 to +2.7% slower. |
| Loom-style dense numerics (F16 weights, no per-block FMA) | Rejected: slower; WMMA throughput drops on full-mantissa operands. |
| Int8 activations | Rejected: gfx1151 int8 WMMA (56.9 TOPS) is no faster than F16 (54.9). |
| F16 hi + lo router | Rejected: KL 9.44e-4 → 9.69e-4 for +0.5%. |
