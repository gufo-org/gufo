# NemoChonk Nano 95B-A7B

NemoChonk Nano 95B-A7B Preview is a mixture-of-experts model that reads text
and images and writes text. Gufo runs Unsloth's Q4 GGUF and speeds up
generation with the model's own multi-token prediction (MTP) layer.

## Run

```sh
gufo serve llm --model nemochonk-nano-95b-a7b-q4
```

The first start [downloads](README.md#model-files) the model (about 54 GB), its
MTP layer and its vision projector (3.4 GB), and every start loads all three.

To download the files yourself:

| File | Hugging Face repository | Needed for |
| --- | --- | --- |
| `UD-Q4_K_XL/*` (two files) | [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/main/UD-Q4_K_XL) | The model |
| `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | MTP |
| `mmproj-BF16.gguf` | [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | Images |

Pass the first of the two model files to `--model`; Gufo finds the other. Give
the MTP layer with `--mtp-model` and the projector with `--mmproj`.

## Decoding

With **MTP**, the model's extra layer guesses the next tokens and the model
checks every guess. Answers are exactly the ones it gives without MTP, only
faster: at temperature 0, and with the default sampling (temperature with or
without min-p) for the same seed, tool calls and JSON output included. With
top-k, top-p, penalties or logprobs (or tool calls and JSON output with min-p
set to 0), sampled answers follow the same distribution, but the same seed
gives different text with and without MTP. Requests that decode at once draft
too, and one step checks their guesses together. Pass `--speculative off` to
generate one token at a time.

## LoRA

To keep the base model as the default, start the server with `--lora style.gguf`
and `--lora-init-without-apply`. To use the first registered adapter, include
`"lora": [{"id": 0, "scale": 1}]` in a Chat Completions request.
Omit `lora` from the next request to return to the base model. You do not need
to restart the server.

The adapter changes the text model, not the image projector or MTP draft layer.
Requests with different selections use separate decode passes and caches. See
[LoRA and steering](../lora.md) for supported tensors and scales.

## Systems with 64 GB of memory

The 28 MoE layers' routed experts are 48 GB of the model. When the whole
model does not fit the free memory, Gufo keeps the other weights resident
(about 6 GB) and reads routed experts from the SSD into a cache that fills
the free memory. Put the files on a fast NVMe drive.

| Option | Experts |
| --- | --- |
| none | In memory if the model fits, else streamed; the log says why |
| `--stream-experts` | Streamed on any system |
| `--stream-experts=false` | In memory; if the model does not fit, loading fails |

`--expert-cache-bytes N` streams with a cache of at most N bytes, to leave memory
for other work. It cannot be combined with `--stream-experts=false`.

Free memory is the GPU's own when the BIOS reserves enough of it for the model, else
the system's. Under a memory limit (a container, or systemd's `MemoryMax`) Gufo
streams when the model exceeds the limit, because some kernels count GPU memory
towards it. If yours does not, `--stream-experts=false` loads the whole model. If
yours does, the kernel may stop Gufo: raise the limit instead.

On Windows, set
[Variable Graphics Memory](../install/windows.md#memory-settings) to its largest
value: the GPU can use only part of the system's memory, so a small reservation
leaves a small cache.

While experts stream, the first requests run slower until the cache holds the
experts they use.

A 64 GB system holds nearly every expert if the context is smaller than the default
1M tokens, whose 11 GiB are kept free of the cache:

```sh
gufo serve llm --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --stream-experts --context 131072
```

Measured speeds and the design are in
[the internal notes](../internal/models/nemochonk-nano/README.md#streamed-experts).

## Images

With the vision projector, user messages and tool results can hold PNG, JPEG or WebP
images (`image_url` parts). Each image is read at its own size, scaled down
to fit 1,540 × 1,540 pixels, and costs one token per 28 × 28 pixels plus one
per row: a 1,540 × 1,000 image takes 2,016 tokens. `detail` is ignored.
Transparent PNG pixels are read over white. Images in system or assistant
messages are refused.

As of December 2026, encoding an image takes about 0.14 s for 640 × 480 pixels
and 1.8 s for the largest size, once per image: a conversation that repeats an
image reuses its cached prompt.

## Thinking

The model decides on its own whether to think before it answers. Requests
choose how much with `reasoning_effort`: `low`, `high` (the default) or `max`.
Gufo maps `minimal` to `low`, `medium` to `high` and `xhigh` to `max`;
turning thinking off asks for `low`.
