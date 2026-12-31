# Models

These are the official models: the ones Gufo releases build in and the
maintainers test. Each page lists the files to download, how to run the model
and what speed to expect.

## Choose a model

Pick a model by three things: the machine, the model's class and how much
memory it leaves for others.

![Gufo runs on five AMD machines with 32 to 192 GiB of memory; its models fall into classes, each class has slots of at most two models, and the class decides what one machine can run at once.](../figures/model-classes.svg)

*Figure 1. The machine sets the memory; the class sets what fits in it.*

**Machines.** Gufo runs on AMD Ryzen AI machines with 32 to 192 GiB of
memory: Strix Halo (up to 128 GiB) and Gorgon Halo (up to 192 GiB, both
`gfx1151`), Strix Point and Gorgon Point (`gfx1150`). Krackan Point
(`gfx1152`) is work in progress. Kernels are tuned on Strix Halo; Qwen3-Reranker 0.6B and
Loom packages need a `gfx1151` machine. [Install](../install/README.md) lists
what each machine needs.

**Modality.** What a model takes in and gives back: text (which includes
images as input), speech and audio, images, video and 3D, or retrieval.

**Class.** A model's size and architecture, which decide its speed and how
much memory it leaves. A **dense** model reads every weight for every token; a
**mixture of experts** (MoE) reads only a few billion parameters per token, so
it decodes faster than a dense model of the same size.

Each class has **slots** of at most two models: one slot for a text class, one
per task for companion and studio models. A slot with one model has room for a
second that does the job differently.

| Class | Slot | Models | Beside it on a 128 GiB machine |
| --- | --- | --- | --- |
| Frontier | Text | DeepSeek V4.1 Flash | Nothing: it fills the machine |
| Large MoE | Text | Qwen3.8 Flash-Next, NemoChonk Nano 95B-A7B | Companions |
| Medium dense | Text | Qwen3.8 27B | A second medium or small model, and companions |
| Medium MoE | Text | Inkling 2 Mini, Qwen4 35B-A3B (full) | A second medium or small model, and companions |
| Small | Text | Work in progress, dense or MoE; see [extensions](../extensions.md) | Several more instances |
| Companion | Embedding | EmbeddingGemma 2 | Any class but Frontier |
| Companion | Reranking | Qwen3-Reranker 0.6B | Any class but Frontier |
| Companion | Speech to text | Qwen3-ASR 1.7B | Any class but Frontier |
| Companion | Text to speech | Qwen3-TTS 1.7B | Any class but Frontier |
| Companion | Decision | Clef-2; see also [extensions](../extensions.md) | Medium models |
| Studio | Image | Qwen-Image-2.1 and its Turbo variant | Usually runs on its own |
| Studio | Video | MiniMax H3 | Usually runs on its own |
| Studio | Music | YuE2 3B | Usually runs on its own |
| Studio | 3D | Work in progress | Usually runs on its own |

A **companion** adds search, voice or decisions to a text model. Most take a few
GiB; Clef-2 takes 23 GiB or more, so check the [memory](#memory) of both. A **decision** model answers typed questions about text and media
with calibrated values. A **studio** model generates images, video, music or 3D objects in
long jobs.

**Ways to run.** The class says which of these one machine can do:

- **Solo:** one model fills the machine, such as a frontier model.
- **With companions:** a text model plus speech recognition and synthesis for
  a voice assistant, or embedding and reranking for search.
- **Pair:** two medium models, such as a coding model and a fast helper.
- **Fleet:** several instances of a small model (work in progress).
- **Cluster:** one model across [two machines](../two-machines/README.md), for
  DeepSeek V4.1 Flash and Qwen3.8 Flash-Next.

Each model runs in its own `gufo serve` process; [the server](../server/README.md)
explains how to put several behind one URL.

## Memory

As of December 2026, peak memory measured on Strix Halo, with the weights
each model page recommends. A machine needs this much free memory per model.

| Model | Class | Peak memory | Measured with |
| --- | --- | ---: | --- |
| DeepSeek V4.1 Flash | Frontier | 118 GiB | `UD-IQ2_XXS`, experts streamed, 256K context |
| Qwen3.8 Flash-Next | Large MoE | 88-94 GiB | Q4, 128K context |
| NemoChonk Nano 95B-A7B | Large MoE | 58-68 GiB | Q4, 128K context |
| Qwen3.8 27B | Medium dense | 32-35 GiB | Q4, 256K context; Q8 53-63 GiB |
| Qwen4 35B-A3B | Medium MoE | 36-40 GiB | Q4, 128K context; Q8 51-56 GiB |
| Inkling 2 Mini | Medium MoE | 28-30 GiB | Q4, 128K context |
| EmbeddingGemma 2 | Companion | 0.9 GiB | One text request |
| Qwen3-Reranker 0.6B | Companion | 3.0 GiB | 40 documents |
| Qwen3-ASR 1.7B | Companion | 7.1 GiB | 1,024-token context, one clip, on Windows |
| Qwen3-TTS 1.7B | Companion | 7.9 GiB | 4,096-token context, one request with a cloned voice, on Windows |
| Clef-2 | Companion | 23-25 GiB | Q4, 16K context, one text or image request; Q8 38-40 GiB |
| Qwen-Image-2.1-Turbo | Studio | 32 GiB | One 1024x1024 image |
| MiniMax H3 | Studio | 45-51 GiB | One video job, `fast` to `exact-1344x768` |
| YuE2 3B | Studio | about 10 GiB | Estimate: 7.3 GiB of files plus decoding copies |

Ranges span the benchmark workloads, from a short prompt to a 16K-token prefix.
On Gorgon Halo, DeepSeek V4.1 Flash `UD-Q2_K_XL` peaks at 156 GiB. The
[benchmarks](../benchmarks.md) give each model's speed.

## All models

<!-- BEGIN GENERATED MODEL TABLE -->
| Model | Class | Weights / supported inputs | Guide |
| --- | --- | --- | --- |
| DeepSeek V4.1 Flash | Frontier | Flash 1214 UD-IQ2_XXS or UD-Q2_K_XL GGUF, streamed experts; text and images | [Usage](deepseek-v4.1-flash.md) |
| NemoChonk Nano 95B-A7B | Large MoE | Sharded UD-Q4_K_XL GGUF + MTP Q8_0 sidecar + BF16 mmproj; text/images | [Usage](nemochonk-nano.md) |
| Qwen3.8 Flash-Next | Large MoE | Sharded Q4 GGUF; text/images | [Usage and modes](qwen3.8-flash-next.md) |
| Qwen3.8 27B | Medium dense | Q4/Q8 GGUF; text/images | [Usage and modes](qwen3.8-27b.md) |
| Inkling 2 Mini | Medium MoE | Unsloth UD-Q4_K_XL GGUF; text/images | [Usage](inkling-2-mini.md) |
| Qwen4 35B-A3B | Medium MoE | Sharded Q4/Q8 GGUF; text/images | [Usage](qwen4-35b-a3b.md) |
| Clef-2 | Companion | Q4_K_M or Q8_0 GGUF; state, images and typed questions to calibrated answers | [Usage](clef-2.md) |
| EmbeddingGemma 2 | Companion | BF16 safetensors; text, images, audio and video to embeddings | [Usage](embeddinggemma-2.md) |
| Qwen3-ASR 1.7B | Companion | BF16 safetensors; audio to text | [Usage](qwen3-asr.md) |
| Qwen3-Reranker 0.6B | Companion | BF16 safetensors; query and text documents to relevance scores | [Usage](qwen3-reranker-0.6b.md) |
| Qwen3-TTS 12Hz 1.7B | Companion | BF16 safetensors; text/reference audio to speech | [Voice modes](qwen3-tts.md) |
| MiniMax H3 | Studio | Pinned safetensors; text, keyframes or references to audiovisual output | [Presets and usage](minimax-h3.md) |
| Qwen-Image-2.1 | Studio | BF16 safetensors; generation and image editing | [Usage](qwen-image-2.1.md) |
| YuE2 3B | Studio | BF16 safetensors and an FP32 Oobleck decoder; style and lyrics to a 48 kHz stereo song with an ABC score | [Usage](yue2.md) |
| Loom packages | Other | loom-fun packages: GGUF models on AMD Loom kernels | [Usage](loom.md) |
<!-- END GENERATED MODEL TABLE -->

`gufo serve` downloads a model's weights the first time you serve its ID; see
[model files](#model-files).
Every speed on these pages was measured on Strix Halo with 128 GiB of memory,
unless the page names another machine, on the date given next to it.

Community extensions add other models and variants; see
[extensions](../extensions.md).

## Model files

Give `gufo serve` a model's ID and it downloads what is missing, then starts:

```sh
gufo serve llm --model qwen4-35b-a3b-q4
gufo serve llm --model loom-fun/<name>     # an extension resolves the repository
```

It downloads the model, its default draft model and its image projector, at the
Hugging Face revision its extension pins, and checks each file's size and
SHA-256. It first prints the model, size, license and directory, and starts
nothing when an option is wrong or the disk is too full. Once installed, a model
starts without a network and never updates by itself. `--no-download` makes a
missing model an error instead. [MiniMax H3](minimax-h3.md) always is one: once
you accept its license, `gufo model install minimax-h3` downloads it. An ID of an extension you have not installed is
never downloaded: [install the extension](../extensions.md) first.

`gufo model` does the same ahead of time, for a [service](../service.md) or for
the other commands, which don't download:

```sh
gufo model list                   # every model and the extension that offers it
gufo model install qwen3-asr      # download it
gufo transcribe --model qwen3-asr --audio speech.wav
gufo model update                 # move to the files extensions pin now
gufo model install https://huggingface.co/OWNER/NAME/blob/main/style.gguf  # a LoRA adapter
gufo model remove qwen3-asr
gufo model clean                  # list what no installed model needs
```

`gufo model list --registry` adds the models of [registry](../extensions.md)
extensions you have not installed, read with Git from each reviewed commit
without building it. A model without a size pins no download; pass its weights'
path to `--model`. `--json` reports `extensionStatus` and `downloadable`.

Commands given an installed model's ID also load its installed draft model and
image projector where they have an option for them, and print each one: the
draft model turns on [speculative decoding](../speculative.md#run-it), the
projector accepts images. An option you give wins, and `--speculative off`
leaves out the draft model. To leave out the projector, give `--model` the path
of the weights instead of the ID; Qwen models still load the projector they find
beside the weights.
`gufo model install ID --component ROLE` adds an optional component. A path to
`--model` still works for weights you download yourself, and adds no option.
LoRA adapters [install by their link](../lora.md#install-an-adapter-from-hugging-face).

Downloads run over 16 parallel connections (`--connections`), resume after an
interruption and reuse files already in the Hugging Face cache. Models live in
`$GUFO_MODELS_DIR`, else `$XDG_DATA_HOME/gufo/models`; models that share a file
store it once.

A Hugging Face token is optional. Set `HF_TOKEN`, or run `hf auth login`, for
gated models and higher rate limits; Gufo sends it only to Hugging Face, never
to the download servers it redirects to. `HF_ENDPOINT` selects a mirror; see
[proxies and certificates](../cli/models.md#proxies-and-certificates).
