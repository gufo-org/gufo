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



On the `Q8_0` checkpoint, whose hyper-connection pairs now take `DenseBf16Gemm`
and its 32-row down tiles, `gufo bench --validate-prefill 1024` reports rank 1,
rmse 0.33, cosine 0.997 and max error 1.65 against the same binary's
one-token-at-a-time route (0.32, 1.00 and 2.04 before the change). Greedy text
after a long prefill can differ token for token from the library route: the
weights are the same, the K reduction order is not.
