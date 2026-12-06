# Qwen4-35B-A3B prefill and decode improvement plan

Ten work packages that raise Qwen4-35B-A3B prefill and decode speed on Strix
Halo, each with the measured gap that justifies it, a delegate-ready design and
a promotion gate.

Measured on December 6, 2026 with `gufo 0.40.0` at commit `616aafff`
(`.#release`, ROCm 10.1.0, AMD clang 24.0.0) on `gfx1151` (40 CUs, 2.90 GHz,
125 GiB unified LPDDR5X). Both checkpoints are covered: the shipped
`UD-Q4_K_XL` GGUF and the uncensored `Q8_0` one. Hardware ceilings come from
`tools/bench/gfx1151_peak.hip`: 238.18 GB/s DRAM read, 208.91 GB/s DRAM copy,
57.18 TOP/s WMMA INT8, 55.01 TFLOP/s WMMA FP16, 27.58 TFLOP/s VALU FP32.

The work packages themselves, with file paths, kernel symbols, root causes,
step-by-step designs, invariants and exact commands, are in
[the internal work packages](internal/vke-qwen4-35b-a3b/PLAN.md). The evidence
behind every number is in
[baselines and roofline](internal/vke-qwen4-35b-a3b/baselines-and-roofline.md)
and [kernel profiles and ISA](internal/vke-qwen4-35b-a3b/kernel-profiles-and-isa.md).

## Where the time goes

| Workload | Baseline | Gap that the plan attacks |
| --- | ---: | --- |
| `UD-Q4_K_XL` AR `pp2048`, depth 0 | 3,695.8 tok/s (554.1 ms) | 95.6 ms hyper-connection combines, 38.9 ms Gated DeltaNet prefill on 32 of 40 CUs, 37.4 ms of `Q6_K` expert rows re-encoded as `Q8_0` |
| `UD-Q4_K_XL` AR `pp2048`, depth 32,768 | 3,367.9 tok/s (608.1 ms) | 52.5 ms extra for sparse selection (20.1 ms) and sparse attention, which runs one workgroup per CU |
| `UD-Q4_K_XL` MTP `pp2048`, depth 0 | 3,474.5 tok/s (589.4 ms) | 26.6 ms draft-block catch-up, 8.8 ms of it work whose result is discarded |
| `UD-Q4_K_XL` AR `tg128`, depth 0 | 59.77 tok/s (16.73 ms) | Decode floor is 13.19 ms; the 2.30 ms fused mixer reaches only 152 GB/s |
| `UD-Q4_K_XL` MTP, 256-token real prompt | 89.50 tok/s | 21.1 ms three-row verification, where `Q5_K` experts reload weights per token |
| `UD-Q4_K_XL` server, four sessions, MTP | 130.78 output tok/s | Batched experts split 16 `Q5_K` layers into eight-row chunks |
| `Q8_0` AR `pp2048`, depth 0 | 1,901.5 tok/s (1,077.0 ms) | 443 ms of `BF16` hyper-connections at 9.7% of peak, 386 ms of `mmq` expert fallback |
| `Q8_0` MTP `pp2048`, depth 0 | 1,830.3 tok/s (1,119.0 ms) | The same two, plus a 26.2 ms catch-up dominated by eight-row BF16 tiles |
| `Q8_0` AR `tg128`, depth 0 | 46.88 tok/s (21.33 ms) | Decode floor is 16.47 ms; unfused BF16 mixers add 4.24 ms and 347 launches |
| `Q8_0` MTP, 256-token real prompt | 62.12 tok/s | 34.3 ms four-row verification without expert weight reuse |

## The ten work packages

| Order | Package | What it changes | Target |
| ---: | --- | --- | ---: |
| 1 | WP-4 | Stack the draft block's `Q5_K` query/key/value rows and skip the discarded catch-up work | +18–21 ms prefill |
| 2 | WP-1 | Add `Q8_0` to the paired routed expert kernel and its dispatch guard | +20–22% `Q8_0` prefill |
| 3 | WP-2 | Native BF16 fused hyper-connections, prefill and decode | +68–79% `Q8_0` prefill, +9–12% decode |
| 4 | WP-3 | Drop the second, scattered normalized-residual write and run the down projection in FP16 | +4.1–6.1% `Q4` prefill |
| 5 | WP-5 | Decode `Q6_K` expert rows natively instead of re-encoding them as `Q8_0` | 1.45 GiB less memory, +0.9–2.1% |
| 6 | WP-7 | Fix the fused Qwen4 mixer's register use and the decode prefetch budget | +3.5–5.2% `Q4` decode |
| 7 | WP-8 | Reuse expert weights across verification rows and across sessions | +12–18% `Q8_0` MTP, +15–25% at four sessions |
| 8 | WP-6 | Split or parallelize the Gated DeltaNet prefill recurrence | +4.5–5.2% prefill |
| 9 | WP-9 | Coalesce long-context selection and lift sparse attention to two workgroups per CU | +4.5–5.5% at depth 32,768 |
| 10 | WP-10 | Geometry and compiler fixes: cached norms, attention epilogue, tile sizes, `mmq` spills | +1–2% prefill, no spills |

WP-2 splits into a prefill route (WP-2a) and a decode mixer (WP-2b). WP-6 splits
into a bit-identical occupancy fix (WP-6a) and a chunkwise rewrite of the
recurrence (WP-6b), which is attempted last because it is research. WP-10 is
five independent small fixes.

## What not to retry

[Movement that is already at the measured ceiling, or already rejected, is
listed at the end of the work packages](internal/vke-qwen4-35b-a3b/PLAN.md#explicit-anti-patterns-and-already-exhausted-directions).

## Reproducing a package

Each package lists its own focus tests, benchmark commands and promotion gate.
The shared loop is:

```sh
cmake --preset release && cmake --build --preset release --parallel 8
./build/release/gufo bench -m "$Q4_MODEL" -p 2048 -n 128 -d 0,32768 -r 3
python3 tools/prof/prof.py run -o /tmp/prof_out --stages qwen-flash -- \
  ./build/release/gufo bench -m "$Q4_MODEL" -p 2048 -n 0 -r 2
```

Trace decode passes with `-n 2`: `rocprofv3` on ROCm 10.1 stalls inside
`hipGraphLaunch`, which decode replay uses from three generated tokens on.
