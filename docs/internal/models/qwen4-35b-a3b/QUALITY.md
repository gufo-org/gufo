# Qwen4 35B-A3B quality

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
