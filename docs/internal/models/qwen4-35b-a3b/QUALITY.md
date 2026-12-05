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

## UD-Q8_K_XL

As of December 5, 2026: logits of a 1,699-token prose and code prompt against
llama.cpp `59b71652` on the same file (both in 512-token passes): mean KL
0.0147, top-1 agreement 94.9% (1612/1699). Gufo's 2048-token passes give
the same bytes. Before the F16 projection routes (hipBLASLt BF16 prefill)
it was 0.0162. MTP greedy output is byte-identical to AR at depths 0, 8,192
and 32,768.
