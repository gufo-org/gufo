# Qwen4 35B-A3B quality

## Int8 WMMA output head, December 13, 2026

On gfx1151 with UD-Q4_K_XL, the WMMA Q6_K head against the dp4a head on the same build (logit dumps of a
1,532-token prompt: the last 64 prefill rows and 137 matched-token decode steps of one row): 21 % of the
logit floats differ, by at most 8.6e-6 in prefill and 1.1e-5 in decode (largest logit 33.8). Against the
llama.cpp base, KL and NLL do not move at five digits: 16K window mean KL 0.013753 and same top 95.32 % with
either head, 2K windows 0.014387 and 96.12 %, NLL over 23,200 positions 0.994198 with either (paired KL
+0.00000 ± 0.00000, top-1 +0.00 pp). Every width gives an input its one-input logits bit for bit, so AR
equals verification; greedy and seeded identity against the dp4a head is not expected.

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
