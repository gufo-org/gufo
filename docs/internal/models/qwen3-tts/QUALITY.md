# Qwen3-TTS quality

**All three 1.7B variants reproduce seeded WAVs; streamed and buffered PCM
match exactly on the retained checks.** Upstream comparisons use the original
BF16 checkpoints and pinned [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS/tree/022e286b98fbec7e1e916cb940cdf532cd9f488e).
Latest state/loader qualification: September 21, 2026. The Base and VoiceDesign
comparisons are from December 25, 2026, Base with the
[English fixture](../../../../src/models/qwen3_tts/tests/fixtures/reference/README.md).

| Check | Result |
| --- | --- |
| Talker prompt versus official, all variants | Cosine 1.0 |
| CustomVoice prefill / cached logits versus official | Cosine 0.999938 / 0.999975 |
| Decoder waveform versus official, fixed codes | Mean absolute error 1.33e-7; maximum 1.28e-6 (limits 1e-5 / 1e-4) |
| Base speaker embedding versus official | Cosine 0.999999 |
| VoiceDesign / Base logits versus official, official codes given at every step | Lowest cosine 0.99960 / 0.99959 over five frames and all 16 groups |
| VoiceDesign / Base choices at those steps | 71/80 / 72/80 equal; the official model in float32 has 71/80 / 73/80 |
| VoiceDesign / Base free greedy codes versus official | 5/5 semantic tokens each; 13/80 / 31/80 codec codes |
| Base speech encoder before the quantizer versus official | Relative L2 0.0058 semantic, 0.0050 acoustic; official float32 0.042 and 0.084 |
| Base speech reconstruction versus official | Cosine 0.969314; mean absolute error 0.01945, 18.6% of the mean level (limit 25%) |
| State and streaming | Seeded replay, cancellation/reuse, reference replacement and decoder history across the 300-frame reset pass |

## Intelligibility

One English paragraph, default sampling, seed 42, natural EOS; recognized by
Qwen3-ASR 1.7B. WER measures word errors, not voice similarity or prosody.

| Variant | Word-error rate | Exact full-WAV replay |
| --- | ---: | --- |
| CustomVoice | 2.70% (1/37 words) | Yes |
| VoiceDesign | 0% (0/37) | Yes |
| Base voice cloning | 0% (0/37) | Yes |

CustomVoice seeds 43/44 each score 0%; pooled across the three seeds, **0.90%
(1/111)**. Both native and official ASR hear seed 42's `and` as `in`.
This small control does not establish corpus-wide quality or improvement.
The paragraph is:

> When the first light reaches the harbor, speak gently, with quiet confidence
> and a warm, resonant tone. The boats are still resting beside the old wooden
> pier, and the town is slowly waking to another bright morning.

## Known limitations

- **Upstream codec choices differ:** CustomVoice agrees on 5/5 main codes but
  only 36/80 total codes across five greedy frames. With identical official
  inputs/history, predictor agreement is 41/45; small BF16 rounding differences
  affect close choices. Native reproducibility does not prove upstream parity.
- Gufo and PyTorch use different RNGs. Equal seeds across runtimes need not
  produce the same speech. Greedy generation can fail to reach EOS; bound tests.
- **Free greedy codes part early:** the first different code is in frame 0. The
  official model prefers its choice there by 0.125, one BF16 step; Gufo has a
  tie. This holds for VoiceDesign and Base. Later codes follow from that choice.
- Base's aggregate speech-code agreement is 76.15%; official BF16/F32
  self-agreement is 32.45%. The official quantizer gives Gufo's codes from Gufo's
  values, so the difference is rounding in the encoder. Waveform and embedding
  gates still apply.
- **The waveform error limit is relative to the audio's level** because the
  recording is about three times as loud as the earlier one. Rounding alone
  moves the error between 16% and 20% (24 random cases, four above the earlier
  absolute limit of 0.02); official F32 has 36%. The limit of 25% is 0.026 for
  this recording, so it is looser than 0.02 here. See the
  [measurements](../../../../src/models/qwen3_tts/tests/fixtures/reference/README.md).
- Multilingual, voice-similarity and long-form quality, including references
  beyond the 250-frame encoder window, remain unqualified. Incremental text
  segmentation is not guaranteed to preserve the full-text waveform.

## Reproduce

Use the [variant contracts and reference checks](../../../../src/models/qwen3_tts/tests)
and [intelligibility tool](../../../../src/models/qwen3_tts/tests/quality/README.md).
Base requires a reference WAV and its complete matching transcript.

```sh
nix develop -c cmake --build --preset gpu-test --target qwen3_tts_synthesis_hip_test
nix develop -c ./build/gpu-test/qwen3_tts_synthesis_hip_test "$TTS_MODEL"
nix develop -c tools/audio/run_ref_tts.sh greedy
```

Use fixed-code waveform comparisons to isolate decoder error and natural-EOS
sampled speech for intelligibility. Run affected checks; do not relax thresholds.
