# Qwen3-Embedding-0.6B implementation notes

Developer detail behind the [public model page](../../../models/qwen3-embedding-0.6b.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md)

Supported target: `Qwen/Qwen3-Embedding-0.6B` revision `97b0c614`, the
single-file BF16 `model.safetensors` with its tokenizer and
sentence-transformers files (`models.lock.json`). The probe claims a directory
whose `config.json` names `Qwen3ForCausalLM`, that holds `model.safetensors`,
and whose `1_Pooling/config.json`, `config_sentence_transformers.json`,
`modules.json` pooling entry, README marker, or embedding architecture marks
it as the embedding model; the directory name alone never marks it. A plain Qwen3
language model and the matching reranker template are not claimed. Resolve
then refuses any shape other than 28 layers, hidden 1,024, 16 query and 8 KV
heads of 128, intermediate 3,072 and tied embeddings.

## Origin

Model definition mirrors `src/models/qwen3_reranker`: same manifest shape,
same host layout (`config`, `probe`, `extension`, `provider`, `runner`), same
28-layer Qwen3 backbone. The pooling contract follows the official
checkpoint: last-token pooling with L2 normalisation.

## Serving

`provider.cpp` registers the embedding provider; on a build without HIP,
`extension.cpp` registers probe and resolve only, so `gufo diagnose` and the
probe work without a GPU.

The runner takes the whole request in one call. It joins each input's text
parts verbatim (the service already prefixes the `query` prompt), encodes
without specials, appends the post-processor EOS `<|endoftext|>` (151643)
for last-token pooling, enforces the 8,192-token window including that token,
reads the last-token hidden state and returns the L2-normalized vector. The
HIP forward reuses the reranker backbone kernels with bare tensor names
(`embed_tokens.weight`, `layers.*`, `norm.weight`) matching the embedding
checkpoint.

## Numerical contract

Last-token hidden state with L2 normalisation against the
sentence-transformers float32 reference: per-vector cosine at or above
0.9999, token ids exact including the appended pooling EOS. See
[QUALITY.md](QUALITY.md) for the four measured vectors and the golden gate,
and [BENCHMARKS.md](BENCHMARKS.md) for the served timings.

## Tests

| Target | What it checks |
| --- | --- |
| `qwen3_embedding_probe_test` | Probe and resolve on synthetic model directories (CPU, CTest `qwen3_embedding.probe`) |
| `qwen3_embedding_embedding_golden_test [--model DIR]` | GPU: tokenizer ids exact and engine vectors at or above 0.9999 cosine on the four golden probes; CTest `qwen3_embedding.embedding_golden` (label `qwen3-embedding-gpu`) runs with the model directory in `GUFO_QWEN3_EMBEDDING_MODEL`, and skips without one |
| `qwen_tokenizer_test` | Shared Qwen tokenizer, including Sequence-wrapped ByteLevel decoder and post-processor (CPU, CTest `qwen_tokenizer_test`) |
| `embedding_selection_test` | Both embedding probes claim only their own directory and selection picks the right provider (CPU, CTest `embedding.selection`) |
