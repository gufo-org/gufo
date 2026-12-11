# Qwen3-Embedding-0.6B quality

Gufo's vectors match the sentence-transformers float32 reference at 0.99998 or
better on all four probes. [Benchmarks](BENCHMARKS.md) ·
[Implementation notes](README.md).

## Reference

Sentence-transformers 6.3.0 with torch 2.15.0, float32 on CPU, checkpoint
revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. Queries use
`prompt_name: query` (`Instruct: Given a web search query, retrieve relevant
passages that answer the query\nQuery:`), documents use no prompt, embeddings
are L2-normalised, similarity is cosine. The reference reproduces the model
card pair scores exactly: 0.7646, 0.1414, 0.1355, 0.6000.

| vector | input | reference tokens | served tokens | cosine |
| --- | --- | ---: | ---: | ---: |
| query-0 | What is the capital of China? | 26 | 27 | 0.999990 |
| query-1 | Explain gravity | 22 | 23 | 0.999988 |
| doc-0 | The capital of China is Beijing. | 7 | 8 | 0.999989 |
| doc-1 | Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun. | 30 | 31 | 0.999980 |

Served token counts include the appended pooling token `<|endoftext|>`
(151643). The reference holds 26, 22, 7 and 30 tokens without it; the engine
encodes without specials and appends that token, so 27, 23, 8 and 31 match the
reference including the pooled position.

## Tolerance

The golden gate requires per-vector cosine at or above 0.9999, the same bound
the `embeddinggemma-2` fixture uses. The measured worst of the four is
0.999980, so all four pass with margin. The fixture stores each reference
value with five significant digits, which moves a cosine by less than 1e-6.

The reference was produced on CPU in float32; the check runs on `gfx1151` via
the HIP engine. Reference versions: torch `2.15.0+cu132`, transformers
`5.26.0`, sentence-transformers `6.3.0`, python `3.13.18`,
platform `Linux-6.18.66-x86_64-with-glibc2.44`. Model
`Qwen/Qwen3-Embedding-0.6B`, revision `97b0c614`, dtype float32, device cpu.

## Q8-quantized weights

The quantized checkpoint is the official GGUF artifact
(`Qwen/Qwen3-Embedding-0.6B-GGUF`, file `Qwen3-Embedding-0.6B-Q8_0.gguf`,
639,150,592 bytes), installed as `qwen3-embedding-0.6b-q8_0` with the shared
tokenizer and config files from the pinned BF16 repository. It does not claim
BF16 parity and is not held to the 0.9999 gate above. There is no bespoke
packed container and no converter: Q8_0 loads only from the official GGUF
file, BF16 only from the official `model.safetensors`. Ported from the
sibling extension validation on real AMD hardware; this machine has no
accelerator, so on-device Q8 serving, memory and throughput were not
measured here and are not claimed.

CPU quantization effect, dequantizing from the GGUF file bytes (block_q8_0
d*q with the fp16 scale, F32 norms as stored) and running the same four
fixture sequences (ids plus pooling EOS, last-token L2-normalized) against
the committed float32 goldens:

| scope | query-0 | query-1 | doc-0 | doc-1 | worst |
| --- | ---: | ---: | ---: | ---: | ---: |
| official Q8_0.gguf (linears plus embedding Q8_0, norms F32) | 0.99966427 | 0.99960537 | 0.99962654 | 0.99956323 | 0.99956323 |

The derived gate for the quantized path is per-vector cosine at or above
0.9995: below the measured worst 0.99956323 with margin. The BF16 gate stays
exactly 0.9999; a Q8 run must never be reported against it. The official f16
GGUF artifact on the same CPU rig measures 1.00000000 on all four cases (raw
worst 0.9999999999). It ships as `qwen3-embedding-0.6b-f16` (one file,
1,197,629,632 bytes) through the same unanimous-precision check, full
precision like BF16 with single-file convenience; no device throughput is
claimed for either GGUF file here.

## Reference-server comparison

Same four instructed inputs through a llama.cpp Q8_0 GGUF deployment of the
identical checkpoint on the same host, cosine against the same float32
reference (single run, four inputs, co-resident with chat): query-0 0.999401,
query-1 0.991228, doc-0 0.999624, doc-1 0.999561 (gufo BF16 0.999990,
0.999988, 0.999989, 0.999980 for comparison). Query-1 sits about an order of
magnitude further from the reference, which a single quantized run cannot
settle into a claim about either engine overall.

## Goldens

Probes and reference vectors live in
`tests/fixtures/qwen3_embedding/embedding_golden.json`. The file records the
model, revision, implementation, library versions, prompts, full texts, token
ids and reference vectors. `tools/models/qwen3_embedding/reference_embeddings.py`
regenerates it from the pinned checkpoint with sentence-transformers in
float32 on CPU.

`src/models/qwen3_embedding/tests/embedding_golden_test.cpp` checks, with the
model directory in `GUFO_QWEN3_EMBEDDING_MODEL` (skips without one), that the
tokenizer encodes each full text to the reference ids exactly, appends the
pooling EOS, and that the engine vectors meet the 0.9999 cosine bound in input
order.

## Not covered

No MTEB or other retrieval benchmark, no 4B or 8B checkpoints, no device
besides `gfx1151`, no long-context set beyond the four probes, no
batching-versus-alone or order-independence check, no separate normalisation
error number beyond the cosine itself, and no engine pair-score table beyond
the reference's own reproduction of the card scores above.
