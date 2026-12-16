# Models

These are the official models: the ones Gufo releases build in and the
maintainers test on AMD Strix Halo. Each page lists the files to download, how
to run the model and what speed to expect.

<!-- BEGIN GENERATED MODEL TABLE -->
| Model | Weights / supported inputs | Guide |
| --- | --- | --- |
| DeepSeek V4.1 Flash | Flash 1214 UD-IQ2_XXS or UD-Q2_K_XL GGUF, streamed experts; text and images | [Usage](deepseek-v4.1-flash.md) |
| EmbeddingGemma 2 | BF16 safetensors; text/image to embeddings | [Usage](embeddinggemma-2.md) |
| Inkling 2 Mini | Unsloth UD-Q4_K_XL GGUF; text/images | [Usage](inkling-2-mini.md) |
| Loom packages | loom-fun packages: GGUF models on AMD Loom kernels | [Usage](loom.md) |
| MiniMax H3 FL2VA | Pinned safetensors; text to audiovisual output | [Presets and usage](minimax-h3.md) |
| Qwen-Image-2.1 | BF16 safetensors; generation and image editing | [Usage](qwen-image-2.1.md) |
| Qwen3-ASR 1.7B | BF16 safetensors; audio to text | [Usage](qwen3-asr.md) |
| Qwen3-Reranker 0.6B | BF16 safetensors; query and text documents to relevance scores | [Usage](qwen3-reranker-0.6b.md) |
| Qwen3-TTS 12Hz 1.7B | BF16 safetensors; text/reference audio to speech | [Voice modes](qwen3-tts.md) |
| Qwen3.8 27B | Q4/Q8 GGUF; text/images | [Usage and modes](qwen3.8-27b.md) |
| Qwen3.8 Flash-Next | Sharded Q4 GGUF; text/images | [Usage and modes](qwen3.8-flash-next.md) |
| Qwen4 35B-A3B | Sharded Q4/Q8 GGUF; text/images | [Usage](qwen4-35b-a3b.md) |
| YuE2 3B | BF16 safetensors and an FP32 Oobleck decoder; style and lyrics to a 48 kHz stereo song with an ABC score | [Usage](yue2.md) |
<!-- END GENERATED MODEL TABLE -->

Install a model's weights with `gufo model install <id>`, as each page shows;
see [model files](../install.md#model-files).
Every speed on these pages was measured on Strix Halo with 128 GB of memory,
on the date given next to it.

Community extensions add other models and variants; see
[extensions](../extensions.md).
