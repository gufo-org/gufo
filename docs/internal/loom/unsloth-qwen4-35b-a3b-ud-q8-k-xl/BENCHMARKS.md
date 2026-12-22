# Qwen4 35B-A3B UD-Q8_K_XL (Loom) benchmarks

Gufo's core loom extension serving [`loom-fun/unsloth-Qwen4-35B-A3B-UD-Q8_K_XL-loom`](https://huggingface.co/loom-fun/unsloth-Qwen4-35B-A3B-UD-Q8_K_XL-loom) at revision `153b5e3`, compared with llama.cpp on the package's GGUF.
Not measured: every revision of this package pins a UD-Q8_K_XL first shard (`unsloth/Qwen4-35B-A3B-GGUF@85a5118`) that differs from the copy on the measuring host (`400b911`), and no loom-fun package serves that copy. Every cell reads **TODO**.

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
| Depth (tokens) | Gufo Prefill (tok/s) | llama.cpp Prefill (tok/s) | Gain | Gufo Decode (tok/s) | llama.cpp Decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | TODO | TODO | TODO | TODO | TODO | TODO |
| 4,096 | TODO | TODO | TODO | TODO | TODO | TODO |
| 8,192 | TODO | TODO | TODO | TODO | TODO | TODO |
| 12,288 | TODO | TODO | TODO | TODO | TODO | TODO |
| 16,384 | TODO | TODO | TODO | TODO | TODO | TODO |
| 32,768 | TODO | TODO | TODO | TODO | TODO | TODO |
| 65,536 | TODO | TODO | TODO | TODO | TODO | TODO |
| 131,072 | TODO | TODO | TODO | TODO | TODO | TODO |
| 262,144 | TODO | TODO | TODO | TODO | TODO | TODO |
| 524,288 | TODO | TODO | TODO | TODO | TODO | TODO |
| 1,000,000 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

## Multiple users, autoregressive

Summed decode of concurrent users, pp2048 / tg128.

<!-- bench:multi-ar -->
| Concurrent requests | Gufo Aggregate decode (tok/s) | llama.cpp Aggregate decode (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | TODO | TODO | TODO |
| 2 | TODO | TODO | TODO |
| 4 | TODO | TODO | TODO |
| 6 | TODO | TODO | TODO |
| 8 | TODO | TODO | TODO |
<!-- /bench -->

## Loading time

Cold start until the server answers.

<!-- bench:loading -->
| Variant | Gufo Ready (s) | llama.cpp Ready (s) | Gain |
| --- | ---: | ---: | ---: |
| `loom-fun/unsloth-Qwen4-35B-A3B-UD-Q8_K_XL-loom` | TODO | TODO | TODO |
<!-- /bench -->

## Memory occupation

Peak device memory of the server process.

<!-- bench:memory -->
| Workload | Gufo Peak device memory (GiB) | llama.cpp Peak device memory (GiB) | Gain |
| --- | ---: | ---: | ---: |
| 16K prefix, pp4096 + tg128 | TODO | TODO | TODO |
| pp2048 + tg128 | TODO | TODO | TODO |
<!-- /bench -->
