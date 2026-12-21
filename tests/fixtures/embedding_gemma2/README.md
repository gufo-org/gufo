# EmbeddingGemma 2 fixtures

Every golden here comes from an independent oracle that imports no Gufo code.
The model goldens use `google/embeddinggemma-2` at revision
`914f7f89142e33e77833254d9c9b90c3cef7303b`; each file records the revisions
and library versions it was written with. Regenerate a golden only for an
intended change, and qualify the new values as
[QUALITY.md](../../../docs/internal/models/embeddinggemma-2/QUALITY.md)
describes. `models/embeddinggemma-2` below is the model directory, for example
`$GUFO_MODELS_DIR/embeddinggemma-2`.

| File | Read by | Written by |
|------|---------|------------|
| `tokenizer_golden.json` | `embedding_gemma2_tokenizer_test` | `tools/models/embedding_gemma2/tokenizer_golden.py` |
| `embedding_golden.json` | `embedding_gemma2_embedding_golden_hip_test`, functional embedding suites | `tools/models/embedding_gemma2/reference_embeddings.py` |
| `image_golden.json` | `embedding_gemma2_image_processor_test`, `embedding_gemma2_image_golden_hip_test`, functional image and video suites | `tools/models/embedding_gemma2/reference_images.py` |
| `image_boundaries.json` | functional image suite | `tools/models/embedding_gemma2/reference_image_boundaries.py` |
| `audio_features_golden.json` | `embedding_gemma2_audio_processor_test` | `reference_audio.py --output` |
| `audio_decoder_golden.json` | `embedding_gemma2_audio_decoder_test` | `reference_audio.py --decoder-output` |
| `audio_embedding_golden.json` | `embedding_gemma2_audio_golden_hip_test`, functional audio suites | `reference_audio.py --embeddings-output` |
| `video_golden.json`, `video/` | `embedding_gemma2_video_processor_test`, functional video suites | `tools/models/embedding_gemma2/reference_video.py` |
| `llama_cpp_native_embeddings.json` | `embedding_gemma2_embeddings_api_test` | captured by hand, see below |

The three audio goldens come from one run of the pinned official Gemma 4
feature extractor and model (qualified October 26, 2026, with Torch 2.12.0):

```sh
PYTHONPATH=/path/to/transformers-50e35cc0ca18ec19b80653690de553e6decf74f5/src \
  python3 tools/models/embedding_gemma2/reference_audio.py \
  --model models/embeddinggemma-2 \
  --transformers-revision 50e35cc0ca18ec19b80653690de553e6decf74f5 \
  --output tests/fixtures/embedding_gemma2/audio_features_golden.json \
  --decoder-output tests/fixtures/embedding_gemma2/audio_decoder_golden.json \
  --embeddings-output tests/fixtures/embedding_gemma2/audio_embedding_golden.json
```

`reference_video.py` writes `video_golden.json` with the command in
[QUALITY.md](../../../docs/internal/models/embeddinggemma-2/QUALITY.md). It
encodes the clips under `video/` only when they are missing and reuses them
otherwise, so a codec upgrade cannot replace an already qualified clip;
`--media-only` writes just the clips.

`llama_cpp_native_embeddings.json` has no writer. Its `description` field says
how it was made (#813): the `llama_cpp` cases are `llama-server --embeddings`
responses on the CPU at llama.cpp commit
`9125a2ebe8e5a38f0f4232170c134a29ed730b66` with
`ggml-org/embeddinggemma-300M-GGUF` `embeddinggemma-300M-Q8_0.gguf`, each
reduced to its skeleton (array lengths, member names and vector widths). The
`frigate` request bodies are copied from Frigate v0.18.2,
`frigate/genai/plugins/llama_cpp.py` `LlamaCppClient.embed`. To add a case,
send the request to that server, reduce the response the same way and append
it.
