# Qwen4 35B-A3B quality

## Vision, December 26, 2026

The [shared encoder](../qwen3.8-27b/QUALITY.md#vision) is within 0.4% of the
official FP32 operators on 26 images from 256x256 to 4096x4096, against 2.6 to
8.4% before. Its page has the answer scores of UD-Q4_K_XL and UD-Q8_K_XL.

## Screened output head and draft lengths, December 22, 2026

The checks of [Flash-Next](../qwen3.8-flash-next/QUALITY.md#screened-output-head-and-draft-lengths-december-22-2026)
hold for UD-Q4_K_XL (no drafter, MTP, DFlash2) and UD-Q8_K_XL (no drafter,
MTP) against `main` `e355a35d8`: without a drafter all 29 texts and log
probabilities match, with one every greedy, schema and tool-call text does.
Seeded and greedy requests on UD-Q4_K_XL give the same text alone and beside
three others with MTP and DFlash2.

## Int8 WMMA output head, December 13, 2026

On gfx1151 with UD-Q4_K_XL, the WMMA Q6_K head against the dp4a head on the same build (logit dumps of a
1,532-token prompt: the last 64 prefill rows and 137 matched-token decode steps of one row): 21 % of the
logit floats differ, by at most 8.6e-6 in prefill and 1.1e-5 in decode (largest logit 33.8). Against the
llama.cpp base, KL and NLL do not move at five digits: 16K window mean KL 0.013753 and same top 95.32 % with
either head, 2K windows 0.014387 and 96.12 %, NLL over 23,200 positions 0.994198 with either (paired KL
+0.00000 ± 0.00000, top-1 +0.00 pp). Every width gives an input its one-input logits bit for bit, so AR
equals verification; greedy and seeded identity against the dp4a head is not expected.

## Text LoRA above rank 64, December 12, 2026

On the rank-512 build (UD-Q4_K_XL, gfx1151), `qwen4_35b_a3b_text_lora_test` passed with OS-Software Heretic and the Japanese fix after removing its output projection. The site oracle compares against the original file with separate bounds for arithmetic, F32 factors rounded to F16 and tile rounding. The Japanese fix’s 14 rank-2 expert stacks reached 0.175 / 0.964 / 0.0610 of tolerance for F32 / F16 / weighted results. Generated routed updates reached 0.0152 / 0.940 / 0.0662. SC117 P3 stayed at 0.123 / 0.995 / 0.064. The test’s dense oracle requires a complete F32 site set and nonzero `adapter.lora.alpha`. A separate probe covered every dense pair of both OS-Software adapters with both inputs and regimes, 20 rows per pair. All 40 and 35 dense pairs respectively take the tile in prefill at scale 1. The worst matrix ratios were 0.0531 and 0.0317.

## Indexed text LoRA prefill, December 12, 2026

On Qwen4-35B-A3B UD-Q4_K_XL (gfx1151), `qwen4_35b_a3b_text_lora_test` passed with a rank-5 routed stack at the first trunk layer of both generated fixtures. The 40 routed layers reached 0.224 / 0.987 / 0.066 of tolerance on FP32 / F16 / weighted results. The F16 matrix route adds the dense tile's `TileSlack` to the FP64 bound for eligible stacks. SC117 P3 (rank 2) stayed at 0.123 / 0.995 / 0.064. The 1,023-, 1,024- and 1,025-token prefills gave identical results across splits and the checkpoint was exact.

A scratch `Session` probe compared full-vocabulary logits after fresh prefills of prefixes of 256 to 511 tokens of the same history as the dense tile below. The synthetic adapter has rank-16 F16 factors on the 26 expert down stacks SC117 P3 targets, alpha 16, and no dense terms. The probe ran on the dense tile build and an earlier indexed tile build. All six indexed tile kernels matched the timed indexed build byte for byte.

| Against dense tile at scale 1 | KL mean | KL median | KL p99 | KL max | Top-1 agree | Same top-20 set | Max \|Δ logit\| |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Indexed tile, scale 1 | 3.45e-3 | 4.02e-4 | 4.96e-2 | 0.0634 | 253/256 | 62/256 | 3.19 |
| dense tile, scale 1.000001 | 2.74e-3 | 3.56e-4 | 2.42e-2 | 0.0537 | 254/256 | 66/256 | 2.97 |
| Stock | 6.56e-3 | 8.58e-4 | 6.87e-2 | 0.147 | 252/256 | 32/256 | 4.31 |

The tile changed one more top token than the scale control and about doubled p99 KL. Both mean KL and p99 were below the difference from stock. This comparison covers one synthetic adapter on one history.

## Tiled text LoRA prefill, December 12, 2026

The tile ran on gfx1151 with the revised F16 storage cutoff. On UD-Q4_K_XL with DFlash2, `qwen4_35b_a3b_text_lora_test` passed with trial-217. All 160 tensors are F16 and all 80 dense pairs take the tile in prefill at scale 1. In matrix work the site oracle compares against the original GGUF values, allowing for factor storage, float32 arithmetic and tile rounding. Trial-217 reached 0.0126 and 0.0145 of the F32 and F16 input tolerances. The generated fixtures, now including rank 16, reached 0.0392 and 0.0678. Prefill of 1,023, 1,024 and 1,025 rows was split-invariant and the in-pass checkpoint exact.

A scratch probe used the `Session` API to prefill each prefix of 256 to 511 tokens of the history below in a fresh session with one `Sync`. All 256 full-vocabulary rows therefore came from matrix work. The baseline uses split decode with the original prefill kernel, at the same storage precision. Each build reproduced its logits exactly.

| Against split decode at scale 1 | KL mean | KL median | KL p99 | KL max | Top-1 agree | Same top-20 set | Max \|Δ logit\| |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tiled prefill, scale 1 | 0.00108 | 0.000184 | 0.00941 | 0.0211 | 255/256 | 104/256 | 1.95 |
| split decode, scale 1.000001 | 0.000877 | 0.000103 | 0.00799 | 0.022 | 255/256 | 101/256 | 1.88 |
| Stock (no adapter) | 0.0243 | 0.00419 | 0.286 | 0.322 | 247/256 | 10/256 | 5.39 |

On this history, the tile’s mean KL was about 23% above the scale control and the p99 was about 18% higher. Its maximum was slightly lower. Both agreed with the reference’s top token at 255 of 256 positions. Removing the adapter changed mean KL by about 23 times as much as the tile. This is one history on one adapter.

## Split text LoRA decode, December 12, 2026

The split kernels ran on gfx1151 before the revised F16 storage cutoff. With UD-Q4_K_XL and DFlash2, `qwen4_35b_a3b_text_lora_test` passed with both trial-217 and SC117 P3. Trial-217 passed the rank-50 dense oracle and constrained-greedy and seeded two-lane DFlash2 checks. Generated adapters covered 12-row verification, rollback, cancellation and nonfinite lanes. The 80 trial-217 sites used up to 0.0813 and 0.0699 of the FP32 and F16 input tolerances. SC117's routed F16 check remained at 0.9953 of tolerance.

## GGUF text LoRA with F16 factors, December 12, 2026

The [factor storage rule](../../../cli/text.md) stores all 160 rockerBOO trial-217 tensors (rank 50, F32) as F16. In 19 tensors, 25 values round to zero. Resident factors take 34,816,000 bytes, down from 69,632,000 bytes with FP32 storage. The dense oracle compares against the original GGUF values and reaches 0.0191 / 0.0191 of tolerance. Removing its factor storage allowance raises the ratios to 16.48 / 16.49. SC117 P3 (F16) is stored bit for bit, and its routed oracle reads 0.1233 / 0.9953 / 0.0640 as before.

Matched tokens, UD-Q4_K_XL with trial-217 at scale 1 against the FP32-factor parent. One fixed history: `docs/models/qwen3.8-flash-next.md` at `d3765fac` (SHA-256 `86a3becd…5cae6`), the first 512 tokens of its tokenization, of which the first 256 are prefilled with `Session::Sync` and the next 255 fed one at a time with `Session::Evaluate` (the 512th is only predicted); the full-vocabulary logits after each prefix of 256 to 511 tokens (256 rows) are compared in float64 between an AR session of each build. The probe that does this is a few lines on `Model::RegisterLora`, `Session::InstallLora`, `Sync`, `Evaluate` and `Logits` and is not in the tree; `gpu_probe` cannot load an adapter. Each build reproduced its own logits bit for bit. The control is the FP32-factor build at scale 1.000001. One history on one adapter; it bounds nothing beyond it.

| Against FP32 factors at scale 1 | KL mean | KL median | KL p99 | KL max | Top-1 agree | Same top-20 set | Max \|Δ logit\| |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F16 storage, scale 1 | 0.0022 | 0.000197 | 0.0233 | 0.0648 | 252/256 | 82/256 | 2.6 |
| FP32 factors, scale 1.000001 | 0.00253 | 0.000243 | 0.0285 | 0.0653 | 252/256 | 78/256 | 2.98 |
| Stock (no adapter) | 0.0254 | 0.00353 | 0.245 | 0.294 | 242/256 | 8/256 | 5.4 |

On this history, storage changed four top tokens, as did the scale control. The mean, median, p99 and maximum KL were all lower than the control’s.

**Qwen4 OS-Software Heretic, rank 200.** The same 256 matched positions on UD-Q4_K_XL, with only the reader limit and original kernel’s shared rank capacity raised to 512 in both scratch builds. The old rule kept 65 of 80 tensors in FP32, including at least one factor of every pair. The new rule stores all 80 in F16. This isolates storage from the later split decode and tiled prefill changes.

| Against the old rule at scale 1 | KL mean | KL median | KL p99 | KL max | Top-1 agree | Same top-20 set | Max \|Δ logit\| |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Relative cutoff, scale 1 | 0.000998 | 0.000166 | 0.0094 | 0.025 | 253/256 | 117/256 | 2.4 |
| Old rule, scale 1.000001 | 0.00108 | 0.000164 | 0.00921 | 0.0505 | 252/256 | 125/256 | 2.06 |
| Stock (no adapter) | 0.0118 | 0.00242 | 0.101 | 0.238 | 248/256 | 17/256 | 4.45 |

Mean KL was slightly below the scale control. The p99 was slightly higher, and the maximum about half the control’s. Stock differed from the old rule by about 12 times as much in mean KL. These results cover one history.

## GGUF text LoRA, December 10, 2026

On gfx1151 at upstream base `e771d31e`, which includes #1863 (`ab947200`), every prefill piece, however short, keeps the BF16 residual and, with Q8_0 experts, the paired expert route. The routed oracle's three-row prefill took the WMMA route on all 40 generated and all 26 SC117 routed layers of both files. On UD-Q8_K_XL that moved it from the tiled Q8_0 route (`AddIndexed`, F32 rows) to the paired Q8_0 route (`AddIndexedFp16`, F16 rows, one rounding per term); the worst F16 error over all routes was unchanged. Omitting the indexed update after the fused gate/up and down launch still failed layer 0 on both files.

| Quant | Generated worst error / tolerance (F32, F16, weighted) | SC117 worst error / tolerance (F32, F16, weighted) | MTP accepted/drafted | DFlash2 accepted/drafted (stock, generated adapter) |
| --- | --- | --- | --- | --- |
| UD-Q4_K_XL | 0.2274, 0.9884, 0.0681 | 0.1233, 0.9953, 0.0640 | 14/19 | 18/27, 20/21 |
| UD-Q8_K_XL | 0.2291, 0.9869, 0.0662 | 0.1225, 0.9949, 0.0748 | 14/22 | 19/29, 17/22 |

Upstream's `qwen4_35b_a3b_split_prefill_test` passed on both files: all 10 splits of the 11-token prompt and all 27 of the 28-token prompt left bit-identical final logits. The interleaving check now syncs lone sessions in one pass and the lanes in two pieces of at most eight rows, so stock and both adapters are also split-invariant there. An adapted greedy DFlash2 session whose calibration expects every draft to fail fell back to AR after all 64 proposals and left the stock long-run rate unchanged (#1836).

## GGUF text LoRA, December 9, 2026

On gfx1151 at upstream base `df5cd935`, the FP64 routed oracle exercised one ready decode row on all 40 adapted trunk layers with generated factors and all 26 routed layers with the SC117 P3 adapter, on both UD-Q4_K_XL and UD-Q8_K_XL. Omitting the indexed update after the fused gate/up and down launch failed layer 0 on both files. The Q4 file used native Q5_K/Q6_K down weights. The Q8 file used the paired Q8_0 gate/up kernel in wide prefill (in every prefill since #1863) and the chunked expert path in packed decode.

| Quant | Generated worst error / tolerance (F32, F16, weighted) | SC117 worst error / tolerance (F32, F16, weighted) | MTP accepted/drafted | DFlash2 accepted/drafted (stock, generated adapter) |
| --- | --- | --- | --- | --- |
| UD-Q4_K_XL | 0.2274, 0.9884, 0.0681 | 0.1233, 0.9953, 0.0640 | 14/20 | 18/28, 18/23 |
| UD-Q8_K_XL | 0.2291, 0.9869, 0.0662 | 0.1225, 0.9949, 0.0748 | 13/20 | 18/28, 18/21 |

With the gufo-org Qwen4 DFlash2 Q4_K_M GGUF at revision `66d7eb47`, two SC117 lanes reproduced 40 constrained greedy AR tokens and 40 seeded sampled tokens from a lone speculative lane. Stock replay agreed with a fresh session after each batch. At that base, the 11- and 28-token stock split probes changed final logits on both quants whenever either piece had eight rows or fewer; #1863 removed that sensitivity.

## GGUF text LoRA, December 7, 2026

Build `qwen4_35b_a3b_text_lora_test`. CTest runs it as
`qwen4_35b_a3b.text_lora` when `QWEN4_35B_A3B_MODEL` and
`QWEN4_35B_A3B_MTP_MODEL` (the first shard, for the built-in head) are set
(optionally `QWEN4_35B_A3B_TEXT_LORA`). Manually, pass
`MODEL MODEL DFLASH2 FIXTURE_DIR [ADAPTER]`, with the gufo-org Qwen4-35B-A3B-DFlash2 GGUF as DFLASH2, or `-` to skip that pass. The two generated adapters cover the 80 dense sites (ranks
1, 3 and 7) and the 40 routed expert stacks (ranks 1 and 2). On gfx1151 with
UD-Q4_K_XL and the built-in MTP head:

- The FP64 site oracle's worst error over the 80 dense sites was 0.162 (F32
  input) and 0.197 (F16 input) of tolerance, and 0.076 and 0.072 for the
  rockerBOO trial-217 F32 adapter (rank 50). The GDN control in grouped
  value-head order exceeded tolerance by 54,408 times.
- Every layer's routed down projection, through the decode route (3 rows), the
  WMMA route on 16-row tiles (40 decode rows), the prefill WMMA route on
  128-row tiles (40 rows) and the packed route (13 rows; the vector path on
  every layer, for Q4_K and Q5_K experts alike), with the real router's
  experts and unequal weights: routing and the down input were unchanged, each
  unweighted (token, slot) row moved by its expert's FP64 update (worst 0.218
  of tolerance for F32 rows, 0.989 for F16 rows, where each term rounds once),
  and the epilogue weighted the moved rows (worst 0.072). The same check on
  the SC117 P3 (26 routed layers) and nchapman (22) F16 adapters stayed within
  0.995. Disabling the narrow update or the packed-vector update, or passing
  the router weights to the WMMA update, fails it.
- Adapted greedy AR and MTP (14/20 drafts accepted) emitted the same 24
  tokens; the 2+7+4 packed verification (3,228,160 logits) and a 12-row wide
  verification matched scalar decoding byte for byte. Prompt splits at
  1,023/1,024/1,025 tokens, the in-pass checkpoint, snapshot identity, the
  peer inside a prompt yield, the stock graph warm-up and the forced
  failures behaved as on Flash-Next.
- Stock and two single-adapter selections interleaved on one executor
  matched lone sessions; a packed pass ran only the lanes matching its first
  selection and left the others unchanged. An explicitly zero-scaled
  selection kept stock's tokens and prompt logits.
- MTP batches of three lanes (the healthy batch committed 2, 2 and 2
  tokens) with the middle lane nonfinite: the others matched the healthy
  batch and then 16 tokens step by step. A cancelled MTP lane leaves before
  the draft heads run, so its neighbours' drafts may differ that cycle; all
  17 tokens of their text and their final logits matched.
- Against the float32 reference with the adapter merged into F32 copies of
  every adapted projection (each routed expert with its own factors), at
  scale 4: SC117 P3 changed 3 of 17 argmax tokens, with cosine 0.973 and
  relative error 0.236 for the prefill row (worst position cosine 0.743);
  without the routed stacks in the merge the prefill row fell to cosine
  0.577. rockerBOO trial-217: cosine 0.973, relative error 0.234 for the
  prefill row (worst position 0.923); without the mixer or shared-down
  family, worst cosine 0.056 or 0.774. At scale 1 both adapters stay near the
  device-versus-reference noise at early positions.

With no adapter selected, with or without the SC117 file registered, AR and
MTP requests matched main `9594b1cc` in IDs, logit bytes, the ordered kernel
dispatches (16,721 and 5,564 in a warmed 341-token prompt with 24 tokens), the
HIP synchronizations and waits and the executing thread's HIP calls. The
load-time decode overlap calibration is timed, so a process loaded under other
host load can choose the other layout and dispatch differently.

UD-Q8_K_XL, whose 80 dense sites are BF16 projections uploaded as F16, passed
the same test twice, once with the SC117 P3 file and once with trial-217 as the
optional adapter. The generated adapters drive the test: their routed oracle
took the Q8_0 experts' tiled decode-batch route and the packed chunked fallback
(worst 0.229 of tolerance for F32 rows, 0.990 for F16 rows), and adapted MTP
accepted 13 of 20 drafts. The optional adapter adds its own FP64 site checks:
SC117's 26 routed layers stayed within tolerance (worst 0.123 for F32 rows,
0.995 for F16 rows), and trial-217's 80 dense sites reached 0.076 (F32 input)
and 0.072 (F16 input). In separate runs, trial-217 at scale zero kept all 17
logit rows of stock, and against the float32 reference at scale 4 the prefill
row had cosine 0.932 and relative error 0.362 for trial-217 and 0.939 and 0.388
for SC117; without the mixer, shared-down or routed family the cosine fell to
0.454, 0.863 or 0.324. Before #1863, stock prompt logits on this file
depended on how prefill was split when a piece had eight rows or fewer, so the
interleaving check then gave lone sessions the lanes' split.

As of December 6, 2026.

Logits of a 1029-token prose and code prompt and a 7493-token document.
A 190-token tool prompt with thinking off is the outlier: against the F32
reference, mean KL is 0.246 for Gufo and 0.342 for llama.cpp, and at its last
position Gufo prefers `I` (−0.62) over `<tool_call>` (−0.96) where the
reference gives `<tool_call>` −0.25. Open.

| Comparison | Rows | Mean KL | Top-1 agreement |
| --- | ---: | ---: | ---: |
| Gufo vs F32 CPU reference (`qwen38_flash_next_reference_probe`) | 256 | 0.0251 | 94.9% |
| llama.cpp vs F32 CPU reference | 256 | 0.0410 | 93.8% |
| Gufo vs llama.cpp `59b71652` | 1029 | 0.0190 | 97.2% |
| Gufo vs llama.cpp, 7493 tokens (sparse indexer active) | 480 | 0.022 | 88.5% |

Against llama.cpp, KL rises only from about 0.01 to 0.03 with depth. MTP greedy
output is byte-identical to AR.

Keeping the Q6_K routed down experts as stored (instead of re-rounding them to
Q8_0 at load) is neutral on next-token NLL: `qwen4_35b_a3b_gpu_probe --nll`
over 22,284 positions of mixed prose and C++ (2,048-token passes), base
616aafff9 1.827213 against 1.827457; paired difference +0.00024, 95% interval
[−0.0017, +0.0022] with 64-token blocks, lower at 50.2% of positions.

Against llama.cpp 1.1.1 on the CPU (`llama-perplexity --kl-divergence-base`,
ten 2,048-token windows of the same text, 10,230 scored rows), scored with
`qwen4_35b_a3b_gpu_probe --kld-base`:

| Compared with llama.cpp CPU | Mean KL | Median KL | 99th pct KL | Same top |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp ROCm, same revision | 0.0164 | 0.0060 | 0.137 | 94.35% |
| Gufo 616aafff9 (Q6_K re-rounded to Q8_0) | 0.0162 | 0.0055 | 0.138 | 94.84% |
| Gufo with Q6_K experts as stored | 0.0164 | 0.0055 | 0.135 | 94.77% |

Two correct implementations of this model differ by about 0.016 KL:
llama.cpp's own GPU and CPU paths do. Keeping Q6_K as stored moves mean KL by
+0.00025 (95% interval [+0.00003, +0.00048], 64-token blocks), about 1.5% of
that gap, while median and 99th-percentile KL fall slightly and NLL is
unchanged (−0.00002 ± 0.0014).

The fused mixer's geometry guards change no arithmetic: greedy `output_sha256`
is identical at depth 0 and 8,192 for both checkpoints before and after, and
`qwen4exp.hc_mix_ops`, `decode_graph` and `wide_verification` pass unchanged.

Stacking the draft block's query, key and value rows leaves every weight byte
unchanged (the same host re-encoding each tensor took alone), so logits do not
move: greedy `output_sha256` is identical at depth 0 for both checkpoints, and
the draft acceptance counts match (72 cycles, 100 drafted, 56 accepted on the
ud-Q4_K_XL text).

## UD-Q8_K_XL

As of December 5, 2026: logits of a 1,699-token prose and code prompt against
llama.cpp `59b71652` on the same file (both in 512-token passes): mean KL
0.0147, top-1 agreement 94.9% (1612/1699). Gufo's 2048-token passes give
the same bytes. Before the F16 projection routes (hipBLASLt BF16 prefill)
it was 0.0162. MTP greedy output is byte-identical to AR at depths 0, 8,192
and 32,768.

On the `tools` suite's independent-schemas prompt without "No explanation."
(190 tokens, thinking off), the F32 reference on this file starts with `The`,
not `<tool_call>`, and Gufo follows it into prose. The case now uses the
suite's own prompt, which every local profile calls.

`cache-depth`'s branch prompt (`Reply with only RED.` after a rewritten
reply, 18,850 tokens) is close on this file too: cold, Gufo gives `RED`
−0.59 and `The` −1.12, llama.cpp −0.27 and −1.96. Over twelve such prompts
(9k-19k tokens) both Gufo and `main` differ from llama.cpp by about 0.7-0.9
nats on the top two tokens, and llama.cpp itself picks `The` once. Warm
after three turns, Gufo moved to `The` −0.59 and `RED` −1.06. Prefill is
chunk-invariant (pass sizes 2048, 700, 512 and 333 give identical logits),
but matched-token decode differs from prefill by mean KL 0.10 on Q8 and
0.12 on Q4, so a history whose replies were decoded drifts from its cold
replay on every qwen4exp quant. With `No explanation.` added, the case keeps
`RED` by 3.2 nats warm and cold.

## UD-IQ2_XXS, December 17, 2026

Unsloth's UD-IQ2_XXS (IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS routed experts, Q4_K trunk
projections re-encoded as Q8_0) on gfx1150, against llama.cpp
1.1.1-dev (build 1, commit 88405c1) on the CPU (`llama-perplexity --kl-divergence-base`, ten
2,048-token windows, 10,230 scored rows), scored with
`qwen4_35b_a3b_gpu_probe --kld-base`:

| Compared with llama.cpp CPU | Mean KL | Median KL | 99th pct KL | Same top |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp Vulkan, same revision | 0.0185 | 0.0122 | 0.111 | 93.09% |
| Gufo `102081b` | 0.0202 | 0.0135 | 0.111 | 92.50% |

NLL 2.4583 against the base's 2.4614. Gufo's gap to the CPU reference is the
size of the Q4 file's (0.016) and 0.0017 above llama.cpp's GPU path. Stacking
the Q4_K linear-attention projections leaves every row bit-identical. This
measures the implementation, not the quantization: Unsloth's file loses more
against BF16 than Q4 does.

## Stored K-quant decode rows, December 18, 2026

UD-IQ2_XXS on gfx1150 against the same llama.cpp CPU base as
[above](#ud-iq2_xxs-december-17-2026) (10,230 rows).
`qwen4_35b_a3b_gpu_probe --kld-base … --kld-decode` prefills each window's
first half and feeds the scored tokens one at a time through the decode path,
which now reads the trunk's Q4_K, Q5_K and Q6_K projections as stored:

| Path | Trunk projections | Mean KL | Same top | NLL |
| --- | --- | ---: | ---: | ---: |
| Prefill | Q8_0 re-encoding | 0.0202 | 92.50% | 2.4583 |
| Decode | Q8_0 re-encoding | 0.0197 | 92.66% | 2.4584 |
| Decode | stored rows | 0.0194 | 92.92% | 2.4591 |

The Q8_0 decode row is the same build with `StoredRows()` returning false.
The prefill row reproduces December 17's, and prefill gives one result with
and without stored rows (0.0205 from both builds with Unsloth's own second
shard in place of the Q8_0 n-gram copy the base was made with).

Greedy text is the same with and without MTP drafts for five prompts of 256
tokens, a three-turn conversation and four Swift IQ2_XXS prompts, and two
sessions decoding at once give the text of sequential requests, with and
without drafts. `qwen4exp.wide_verification` holds a four-row verification
and a two-session batch over a stored Q6_K trunk to the bits of one-row
decodes, and checks that zeroing the stored rows changes a decode row and
leaves a prefill row alone. `qwen4exp.dflash2_ops` holds Q5_K and the
Q8_1-row input (40 rows, three activation tiles) within 2% of the double
product (measured: 0.3 to 0.6%) and every split of a pass to the same bits.

## IQ experts on the F16 matrix cores, December 18, 2026

UD-IQ2_XXS on gfx1150 against the same llama.cpp CPU base as
[above](#ud-iq2_xxs-december-17-2026) (10,230 rows,
`qwen4_35b_a3b_gpu_probe --kld-base`). Prefill now takes the IQ routed
experts on the F16 matrix cores (`RoutedIqGatedGemm`, `RoutedIqGemm`) with
F16 token rows, where the int8 route quantized them to Q8_1:

| Prefill experts | Mean KL | Same top | NLL |
| --- | ---: | ---: | ---: |
| int8 route, `57214ea` | 0.0202 | 92.50% | 2.4583 |
| F16 matrix cores | 0.0204 | 92.70% | 2.4582 |

`qwen4exp.routed_iq_ops` holds both kernels within 0.2% of the largest
double-precision product for every format, at the files' block scales (IQ4_XS
with either sign), row counts that are not whole tiles and buckets of several
tiles (measured: 0.03 to 0.07%), and a pass split at any token to the bits of
the whole pass. `qwen4exp.wide_verification` runs one-layer models with
IQ2_XXS over IQ2_XS experts, IQ3_XXS over IQ4_XS, IQ3_XXS over Q6_K and Q4_K
over IQ2_S, whose routed experts carry 18 to 20% of the logit range. The last
eight rows of a 220-token prompt are within 1% of that range of the same
tokens decoded one at a time (measured: 0.53 to 0.55%; a 10% error in the
down projection gives 1.7%), and a prompt resumed at token 137 gives the bits
of the one-pass rows.

On the file itself the rows do not depend on the pass width either: for a
51,476-token prompt of this repository's C++ (UD-IQ2_XXS, `dc3c2c8`), the 64
logit rows before token 14,208 and the 64 before token 28,416 are bit-equal
between 14,208-row passes, the widest a served prompt takes, and 1,776-row
passes (`qwen4_35b_a3b_gpu_probe --batch <rows> --logit-rows 64 --dump`).

Recall over a long prompt is the same before and after. A 153,593-token
prompt holds 40 lines of the form "the access code for vault NAME is NNNNNN"
at even spacing in filler text. Four turns ask for ten codes each, the later
three on the live context (served, MTP drafts, thinking off, greedy, December
19, power-saver profile, one run per cell). Codes returned exactly, of 40:

| File | `57214ea` | `dc3c2c8` |
| --- | ---: | ---: |
| UD-IQ2_XXS | 40 | 40 |
| Swift IQ2_XXS | 40 | 40 |
| Swift Q2_K_XL | 40 | 40 |

Swift Q2_K_XL on `dc3c2c8` is at a 158,720-token context, the other cells at
163,840. At 163,840 it answered the first turn (10 of 10) and the server
refused the second with `insufficient_memory` at 2,025 MiB of free host
memory. Asked last for a one-sentence summary, every run described the filler
text.

Not measured: KL against the int8 route on windows longer than 2,048 tokens.
On one 152,735-token filler prompt (greedy, up to 128 tokens out) the two
routes' answers differ in wording for all three 2-bit files. For two of them
the F16 route's answer was the poorer one: UD-IQ2_XXS repeated the first
filler line where the int8 route summarized, and Swift IQ2_XXS described the
request. Swift Q2_K_XL summarized on both. On a 51,535-token code review each
of the six answers named a bug. This is one prompt per file.
