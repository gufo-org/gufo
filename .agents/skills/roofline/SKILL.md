---
name: roofline
description: Hardware roofline and per-bucket budget analysis for Gufo models on RDNA 3.5 GPUs (gfx1151 Strix Halo / Gorgon Halo, gfx1150 Strix Point). Computes DRAM bandwidth and power-aware WMMA compute ceilings directly from GGUF/safetensors weights, converts throughput gaps into per-bucket millisecond budgets from profiles, and sets realistic optimization targets and stop reasons without comparing against external engines. Use before any open-ended optimization task, when sizing remaining headroom, or when deciding whether a kernel is at its hardware wall.
metadata:
  origin: gufo
---

# Roofline to bucket budgets

Give the optimization loop (`.agents/skills/optimize-kernel/SKILL.md`) a hardware-grounded finish line in milliseconds per step so prioritization and stopping are measurements rather than guesses.

## Guiding principles

1. **Measure the machine, not the spec sheet.** Calibrate DRAM streaming bandwidth and sustained WMMA throughput on the target host with `tools/bench/gfx1151_peak.hip` (both burst and sustained under the host's actual power envelope). On RDNA 3.5 APUs, sustained prefill is power-limited: a 55–58 TFLOPS boost peak settles to ~39–53 TFLOPS depending on platform TDP/STAPM (85 W / 95 W / 120 W / 141 W).
2. **Focus on data flow.** A bucket's floor counts only what *must* cross DRAM in a maximally fused design (weights once per step, active MoE experts as the step's routing union, KV/recurrent state, activations that cannot stay on chip). An intermediate written to DRAM only because of a kernel split is overhead to remove by fusion, not part of the floor.
3. **Targets tighten as you learn.** Start from model-header ceilings before profiling; once a real `tools/prof/prof.py` profile lands, replace the heuristic prior with per-bucket floors (`budget = floor / 0.9`). Never lower a floor without a written, measured hardware wall.

## 1. Establish target and time budget

Check the user's request for an explicit **performance target** and **time budget**:

| Request | Finish line | Time budget |
| --- | --- | --- |
| Open-ended ("optimize X", "make it fast") | Per-bucket targets (`0.9 × bucket_roof`) | As stated, or stop when every over-budget bucket reaches a stop reason |
| Explicit target ("hit 70 tok/s", "+15% pp128k") | User target, checked against the row roof (if above roof, report the bucket floors immediately) | No fixed cap unless stated; stop reasons end a lever |
| Explicit time ("30 min", "overnight") | Per-bucket targets | Hard cap — reserve time at the end for final quality gates and `EXPERIMENTS.md` updates |

## 2. Calibrate the host once

Before trusting default presets, check the host's actual peaks and power envelope (especially when comparing prefill against compute ceilings):

```sh
nix develop -c tools/bench/build.sh gfx1151_peak
/tmp/gfx1151_peak | tee /tmp/peak.txt
```

For `gfx1150`, build with `--arch=gfx1150`. Also record `/sys/firmware/acpi/platform_profile` and steady GPU clock/power under sustained prefill.

Default presets built into `scripts/roofline.py`:

| `--device` | GPU / Topology | Measured DRAM Read | Sustained FP16 WMMA (`--power`) |
| --- | --- | --- | --- |
| `strix-halo` (default) | `gfx1151`, 40 CU / 20 WGP, 1536 VGPR/SIMD, 32 MiB MALL | 240 GB/s | `85w`: 43.8, `120w`: 48.4 (default), `141w`: 53.0, `boost`: 55.1 TFLOPS |
| `gorgon-halo` | `gfx1151`, 40 CU / 20 WGP, 1536 VGPR/SIMD, 32 MiB MALL | 247 GB/s | `95w`: 39.3, `120w`: 48.4 (default), `141w`: 54.0, `boost`: 57.6 TFLOPS |
| `strix-point` | `gfx1150`, 16 CU / 8 WGP, 1024 VGPR/SIMD, 16 MiB MALL | 96 GB/s | `45w`: 18.0 (default), `boost`: 23.8 TFLOPS |

Note: On RDNA 3.5 (`gfx1151`/`gfx1150`), **INT8 WMMA runs at essentially the same rate as FP16 WMMA** (~55–59 TOPS burst), and **WMMA does not co-issue with VALU**. Treat the FP16 WMMA ceiling as the matrix-core ceiling for both FP16/BF16 and quantized GEMMs.

## 3. Compute initial ceilings from the model artifact

Run the pure-stdlib calculator (works inside or outside `nix develop`; supports single GGUFs, split GGUFs, and safetensors directories):

```sh
python3 .agents/skills/roofline/scripts/roofline.py /path/to/model.gguf \
  --device strix-halo --power 120w \
  --ctx 4096,32768,131072 \
  --concurrency 4,8 \
  --current '{"decode_4k": 58.2, "prefill_2048": 2575}' \
  --out /tmp/roofline.json
```

Useful flags:
- `--from-peak /tmp/peak.txt` (or `--bw` / `--flops`): plug in local `gfx1151_peak` measurements.
- `--draft-depth D --acceptance A`: compute drafted decode and multi-user ceilings (`streams × (1 + A × D) × BW / pass_bytes(...)`; drafter overhead is excluded, so this is a strict upper bound).
- `--chunk N`: override the prefill chunk size (defaults to 4096 for MoE, 2048 for dense).
- `--goal METRIC=TOK_S`: pin a user-requested target.

### Sanity-check the naive ceiling first

- If Gufo's current speed exceeds **95% of the naive ceiling** (`RECOUNT` warning), the model accounting undercounted or skipped something. Check:
  1. Gathered tables (`token_embd`, PLE, Engram/n-gram) counted in full instead of accessed rows per token.
  2. Sliding-window layers, sparse-indexer `top_k`, MLA compressed single-head KV, or hybrid recurrent layers (`head_count_kv == 0` / `ssm_*`) counted as full dense attention.
  3. Built-in draft/MTP blocks (`blk.L` / `nextn.*`) accidentally counted inside the trunk pass.
  4. MoE multi-user streams sharing experts (check `shared-exp≤...` hard bound).
  5. Silent output corruption (a speed well above physical DRAM bandwidth on AR decode is a bug — verify output text/hashes immediately).

## 4. Convert profile + data flow into per-bucket roofs

A whole-model ceiling tells you *how much* headroom exists; **per-bucket floors** tell you *where* to spend effort.

1. Profile the current baseline with `tools/prof/prof.py` (`--passes` / `--pass` to isolate the timed steady pass, excluding model loading and warmup).
2. Group kernel families into architectural **buckets** per step (`prefill`: 1 prompt token; `decode`: 1 AR token or 1 verify step; `multi`: 1 pass of C streams):
   - Dense projections, Routed experts, Shared experts, Attention, Sparse indexer/TopK, Recurrence (GDN/SSM/conv), Hyperconnections/mixers, LM head, Drafting/sampling.
3. For each bucket, compute its **floor**:
   - `t_bw = 1000 × min_dram_bytes / bw` (only bytes that *must* cross DRAM in the most fused design).
   - `t_fl = 1000 × flops / rate` (at the sustained power-mode rate of the instruction it must use).
   - `irreducible_ms`: costs that bytes and FLOPs genuinely omit (measured via ablation or ISA analysis, e.g., dequant VALU serialized with WMMA, softmax/exp, WMMA tile padding, serial recurrence steps, grid-wide syncs). Never put launch gaps, stalls, or unoptimized kernel overhead into `irreducible_ms`.
   - `floor_ms = max(t_bw, t_fl) + irreducible_ms`, and `budget_ms = floor_ms / 0.9`.
4. Pass measured buckets to `roofline.py --buckets buckets.json`:

```json
{
  "prefill_2048": {
    "tokens_per_step": 1,
    "dense_gemm": {"flops": 1.2e10, "measured_ms": 0.31},
    "routed_moe": {"flops": 1.8e10, "bytes": 9.5e5, "measured_ms": 0.48},
    "attention": {"flops": 2.4e9, "measured_ms": 0.09},
    "recurrence": {"bytes": 3.1e5, "irreducible_ms": 0.035, "measured_ms": 0.052}
  },
  "decode_4k": {
    "tokens_per_step": 2.4,
    "routed_moe": {"bytes": 2.6e9, "measured_ms": 13.4},
    "dense_and_head": {"bytes": 1.4e9, "measured_ms": 6.8},
    "attention": {"bytes": 1.8e8, "measured_ms": 1.5}
  }
}
```

5. **Rank buckets by `over_budget_ms = measured_ms - budget_ms`**, not by percentage. Work big fishes first.
6. **Amdahl / feasibility check before coding:** Compute `gap_ms = 1000/current - 1000/target` and `max_saving_ms = bucket_measured_ms - bucket_floor_ms`. If `max_saving_ms` is under 1% of the row (or far below `gap_ms`), do not burn cycles tuning that bucket — move to the largest over-budget bucket or design a structural/cross-bucket change.
7. **Whole-row overlap ceiling:** Once every individual bucket is within its budget (`floor_ms / measured_ms >= 0.9`), the next lever is cross-bucket overlap (e.g., streaming next-stage weights or async copies beside compute-bound math), bounded by `whole_row_ceiling = 1000 × tokens_per_step / (max(sum(t_bw), sum(t_fl)) + sum(serial_irreducible))`.

### Non-LLM categories (vision/DiT, ASR, TTS, music, embedding, reranker)

When no LLM GGUF header applies, build `buckets.json` directly from the model's `tools/prof/prof.py` stage breakdown, tensor shapes, and `gfx1151_peak` rates (e.g., DiT dense projections vs attention vs VAE convs; TTS talker decode GEMVs vs code predictor vs waveform convs). The exact same `floor_ms`, `budget_ms = floor_ms / 0.9`, and `over_budget_ms` ranking apply.

## 5. Revising targets and stopping rules

Revise `buckets.json` and re-run `roofline.py` after each kept profile, whenever a fusion removes a DRAM round trip, whenever a kernel beats its prior floor rate (recount the floor!), or whenever speculative acceptance changes.

- **Raising a target** is automatic whenever a bucket floor drops or acceptance improves.
- **Lowering a target** (raising a floor by adding an irreducible cost) requires a written **wall** in `EXPERIMENTS.md`: the exact cost, its measured/derived size (e.g., from `isa_mix.py` + ablation), and why fusion/restructuring cannot remove it.

### Stop reasons (when a lever or bucket is done)

| Stop reason | Required evidence |
| --- | --- |
| **At the roof** | `floor_ms / measured_ms >= 0.90`. For a compute bucket bounded by issue/power/serialization, confirm via ablation (watch the zero-operand power trap) and 2+ restructurings moving < 3%, then record the wall. |
| **Ceiling < 1%** | Bucket's maximum removable time (including DRAM round trips a fused design would remove, not just launch gaps) is < 1% of the row. |
| **Diminishing returns** | After exhausting relevant catalog tricks AND trying 2+ structurally different first-principles designs, the last 2–3 attempts tie within noise (or move < 3% in isolation with no end-to-end gain). |
| **Correctness wall** | Root-caused: preserving Gufo's precision/invariance contract makes the design mathematically infeasible. (An undiagnosed bug is NOT a stop reason.) |
| **Cross-row regression** | Measured regression beyond threshold on another mode, depth, concurrency, sibling model, or UMA memory budget. |
| **Time budget spent** | Stated budget reached; finalize gates on best kept build and report remaining gaps. |

**Not stop reasons:** first design lost; catalog tricks exhausted while a bucket is still over budget (pivot to first-principles discovery!); high GPU busy % (launch gaps are small, DRAM traffic can still be huge); implementation effort.

## 6. Report format

Present one concise roofline table before starting optimization and refresh it at the end of the run:

```markdown
| Metric | Ceiling | Bucket Roof | Target | Current | % Roof | Gap (ms) | Top Over-Budget Bucket | Status / Stop Reason |
```

Include the host platform (`Strix Halo` / `Gorgon Halo` / `Strix Point`), power mode / sustained clock, and any newly proven hardware walls so future runs start from sharper numbers.
