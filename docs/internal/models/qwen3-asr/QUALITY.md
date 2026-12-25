# Qwen3-ASR quality

**The [10-second English fixture](../../../../tests/functional/fixtures/audio/README.md)
reproduces all 29/29 official greedy token IDs and the transcript.** Qualified
December 25, 2026, with the original
1.7B BF16 checkpoint, official text eager / audio SDPA attention.

| Check | Result |
| --- | --- |
| Log-mel frontend versus official | Cosine 1.0; relative L2 1.12e-6 |
| Complete audio encoder versus official | Cosine 0.999853; relative L2 0.01714 |
| Prefill logits versus official | Cosine 0.998988; relative L2 0.04534 |
| Native convolution versus PyTorch | 32,317,440/32,317,440 BF16 values match exactly |
| Long-audio splitting | 40-second input in a 512-token context matches separate inference of the same chunks |
| Streaming and concurrent requests | Uploaded-file SSE matches buffered text; cancellation/reuse and concurrent requests retain the 29-token fixture |

These measure implementation agreement. The long-input fixture checks chunking
and state isolation, not recognition accuracy on a long-form corpus. Native
convolution uses independent FP64 controls; [evidence](artifacts/native-convolution.json).

**Limits:** multilingual and long-form corpus WER remain unmeasured. The official
FlashAttention windowed path is not qualified; eager/SDPA and FlashAttention
can differ. Realtime processes complete committed utterances, not a revisable
rolling transcript. Timestamps and the 0.6B model are unsupported.

## Reproduce

Official [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR/tree/7c6daf77a2421100f5fb066495372c00129d39ff)
and [checkpoint](https://huggingface.co/Qwen/Qwen3-ASR-1.7B/tree/7278e1e70fe206f11671096ffdd38061171dd6e5).
Tests and the independent runner live in
[`src/models/qwen3_asr`](../../../../src/models/qwen3_asr).
Select the changed frontend, encoder, decoder or transcription test:

```sh
nix develop -c cmake --build --preset gpu-test --target qwen3_asr_transcription_hip_test
nix develop -c ctest --preset gpu-full -R '^qwen3_asr_transcription_hip_test$' \
  --no-tests=error --output-on-failure
```

Generate official tensors with `reference/run_official.py --text-attention eager
--audio-attention sdpa`; compare finite tensors, full logits, every generated ID
and the transcript. The tests read the
[committed values](../../../../src/models/qwen3_asr/tests/fixtures/reference/README.md);
keep other raw captures outside Git.
