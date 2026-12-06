# Qwen4 35B-A3B quality

As of December 4, 2026.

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

The `Q8_0` checkpoint's routed experts take the F16 WMMA tier. On the batched
prefill against the same binary's one-token-at-a-time route,
`gufo bench --validate-prefill 1024` reports rank 1, rmse 0.38, cosine 1.00 and
max error 2.14 with the hyper-connection pairs on `DenseBf16Gemm` (0.40, 1.00 and
2.23 before that change); the shipped `UD-Q4_K_XL` route reports 1.08, 0.972 and 4.45 on
the same check. `routed_wmma_ops` finds the paired gate/up route bit-identical
to the separate gate and up launches from 1 to 129 rows. Greedy text after a
1,024-token prefill can differ token for token from the `mmq` fallback it
replaces: that is a route change with the same weights, and both routes stay
inside the check's thresholds.
