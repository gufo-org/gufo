# Qwen3-Embedding 0.6B

Qwen3-Embedding-0.6B turns text into 1,024-dimensional vectors for search, clustering and classification. Gufo serves it through `POST /v1/embeddings`.

## Files

```sh
gufo model install qwen3-embedding-0.6b
gufo model install qwen3-embedding-0.6b-q8_0
gufo model install qwen3-embedding-0.6b-f16
```

Three install sets serve the same 0.6B backbone; pick one per directory.
Costs below are download size and file count from `models.lock.json`, not
device memory or throughput, which were not measured here.

- `qwen3-embedding-0.6b`: the official BF16 safetensors checkpoint
  (`Qwen/Qwen3-Embedding-0.6B`). The default and behaves exactly as before.
  Ten files, 1,207,470,234 bytes total; `model.safetensors` alone is
  1,191,586,416 bytes.
- `qwen3-embedding-0.6b-q8_0`: the official Q8_0 GGUF artifact
  (`Qwen/Qwen3-Embedding-0.6B-GGUF`, file `Qwen3-Embedding-0.6B-Q8_0.gguf`).
  The opt-in quantized path. One file, 639,150,592 bytes, the smallest
download. Its install set holds only the GGUF file; the tokenizer comes
from the GGUF metadata, proven identical to the published `tokenizer.json`
on the committed fixtures.
- `qwen3-embedding-0.6b-f16`: the official F16 GGUF artifact (same
  `Qwen/Qwen3-Embedding-0.6B-GGUF` revision, file
  `Qwen3-Embedding-0.6B-f16.gguf`). The full-precision single-file path.
  One file, 1,197,629,632 bytes. Same weights precision as the BF16
checkpoint with single-file convenience; the tokenizer likewise comes from
the GGUF metadata.

```sh
gufo serve embedding --model qwen3-embedding-0.6b-q8_0 \
  --served-model-name qwen3-embedding-0.6b
gufo serve embedding --model qwen3-embedding-0.6b-f16 \
  --served-model-name qwen3-embedding-0.6b
```

`--served-model-name` keeps the public model ID at `qwen3-embedding-0.6b`:
precision is not part of the serving contract, so downstream clients need
no change. The engine serves `model.safetensors` as BF16 and the single GGUF
as the precision its own bytes carry (`q8_0` or `f16`); both together fail
naming both files, and the load log prints the loader's own decision for
format, plus path and device bytes. The engine detects each linear tensor's
GGML type, keeps Q8_0 weights packed
on the device at row pitch `(cols/32)*34`, and decodes the fp16 block scale
in-kernel. Norms arrive as F32 and convert to BF16 at load. A mixed or
unknown precision set is a hard error, never a silent conversion. Q8 vectors
are close to, but not at, BF16 parity: see the quality report for the
measured 0.9995 gate. F16 carries full-precision weights in one file and is
not a quantized tradeoff.

## Run

```sh
gufo serve embedding --model qwen3-embedding-0.6b
curl -sS http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-embedding-0.6b","input":["Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: What causes the northern lights?"]}'
```

`input` is a string or an array of up to 2,048 inputs. Vectors are normalized, so cosine similarity and dot product give the same ranking. `encoding_format` is `float` (the default) or `base64`.

Each input can hold up to 8,192 tokens. A longer one returns 400 `context_length_exceeded`, unless the request sets `"truncate": true` to keep its first tokens. Send text, not token IDs: Gufo refuses token arrays, because they come from another model's tokenizer.

## Task prefixes

The model was trained with an instruction on the query. Gufo adds none by default, so put it in the input:

| Use | Query | Document |
| --- | --- | --- |
| Retrieval | `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: {text}` | `{text}` |

The checkpoint also stores this template as `query` in `config_sentence_transformers.json` with cosine similarity. A request can select it with `"prompt_name": "query"`, or the server can apply it with `--default-prompt-name query`. The document prompt is empty. Changing the prefix changes every vector, so rebuild the index.

## Clients

OpenAI embeddings clients work once they send strings and the right model ID. A request for another model ID returns 404 `model_not_found`; `--served-model-name` adds names the server answers to.

## Limits

- Strix Halo (`gfx1151`) only: the kernels use its matrix instructions.
- The 4B and 8B embedding checkpoints are not supported. They come in several files and use wider backbones.

## Performance

Measured December 7, 2026 on Strix Halo against the sentence-transformers
float32 reference: four measured vectors (two queries, two documents) agree
at 0.99998 or better, and five single-run served throughput rows range
4,390 to 20,100 tok/s on a host with other workloads resident (co-tenant,
no isolated-box rerun). See the [benchmarks](../internal/models/qwen3-embedding-0.6b/BENCHMARKS.md) and the [quality report](../internal/models/qwen3-embedding-0.6b/QUALITY.md).
