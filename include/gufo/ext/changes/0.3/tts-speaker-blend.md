# TTS speaker embedding blend references

Additive (`src/ext/tts.hpp`):
- `TtsSpeakerBlendReference` pairs an additional `TtsAudioBuffer` reference
  with a positive blend weight.
- `SynthesisRequest::reference_audio_weight` (default `1.0F`) and
  `SynthesisRequest::blend_references` (default empty) carry weighted preset
  references when a request blends multiple named voices (`"a:0.65+b:0.35"`).

Runners that ignore `blend_references` continue to synthesize with the primary
`reference_audio`; rebuild against the new header.
