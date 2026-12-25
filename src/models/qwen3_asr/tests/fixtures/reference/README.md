# Qwen3-ASR reference values

What the official Qwen3-ASR code computes for the
[English speech fixture](../../../../../../tests/functional/fixtures/audio/README.md).
The Qwen3-ASR tests compare Gufo with these files. Do not replace them to make
a change pass.

| File | Test | Content |
| --- | --- | --- |
| `input_features.npy` | `qwen3_asr_audio_test`, `qwen3_asr_audio_encoder_hip_test` | Log-mel features, float32 |
| `audio_encoder_input_bf16.npy`, `audio_layer0_bf16.npy` | `qwen3_asr_audio_encoder_hip_test` | After the convolutions and after the first layer |
| `audio_final_bf16.npy` | `qwen3_asr_audio_encoder_hip_test`, `qwen3_asr_text_decoder_hip_test` | Audio embeddings |
| `text_layer0_prefill_bf16.npy`, `prefill_logits_bf16.npy` | `qwen3_asr_text_decoder_hip_test` | After the first text layer, and the first logits |
| `prompt_ids.npy`, `generated_ids.npy` | `qwen3_asr_prompt_test`, `qwen3_asr_text_decoder_hip_test` | Prompt and greedy tokens |

The model computes in bfloat16. Files that end in `_bf16` hold the bits of its
values as `uint16`, so nothing is lost.

## Origin

- Code: [QwenLM/Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) at
  `7c6daf77a2421100f5fb066495372c00129d39ff`, Apache-2.0.
- Model: `Qwen/Qwen3-ASR-1.7B` at `7278e1e70fe206f11671096ffdd38061171dd6e5`,
  Apache-2.0.
- Packages: torch 2.14.1, numpy 2.5.3, transformers 4.57.6, tokenizers 0.22.1,
  huggingface_hub 0.36.0. It ran on the CPU. `nagisa`, which only the unused
  forced aligner needs, was an empty module.
- Recording: a real person's voice. The repository maintainer supplied it and
  authorized its publication and that of these values.

The official code reads the same samples from the recording as Gufo, and its
transcript is the reviewed text beside the recording.

## Make them again

With `$OFFICIAL` the checkout above, `$DEPS` a folder with the packages, `$MODEL`
the model folder and `$TMP` a scratch folder:

```sh
python3 src/models/qwen3_asr/reference/run_official.py --device cpu \
  --reference-root $OFFICIAL --dependency-root $DEPS --model $MODEL \
  --audio tests/functional/fixtures/audio/clear-english-voice.wav --out $TMP \
  --fixtures src/models/qwen3_asr/tests/fixtures/reference
```

The prompt and the generated tokens come out the same on every machine. The
other files depend on how the CPU rounds and can differ slightly on another
kind of CPU, so their checksums need not repeat there.

## SHA-256

```text
d9ccd45a981ef5f587b87c1a80afa835d6c3c096af80e9aedf237cbbb27a89e9  audio_encoder_input_bf16.npy
bd1279dd46b7bc98d155b0346d8351006837fa38ddbb44a5b44b0356af924972  audio_final_bf16.npy
a61e90d60112b9df93882016e0fb7ad7a7dc060941325c145a097e92681a5ca0  audio_layer0_bf16.npy
a6b7df084498b171f1588fed50a7b4f3b750d786da480a0655b4974d8321876f  generated_ids.npy
b9ec258028763dc5fdd80ab6cf4423529b97d154e095820db09c20fd3062d98f  input_features.npy
51d30ea9289579daf2b11bd8e365b748b09d243b2c24ee4ccc53b939e32526ef  prefill_logits_bf16.npy
40228c9b7806cd3c200e22350e8722c3108d87ae752102ffde2ee8e8a07cfde3  prompt_ids.npy
4a1f220913eb421c7a17db03f2fbfb463b9bc9f1b1068dda0df9075873f3ebd5  text_layer0_prefill_bf16.npy
```
