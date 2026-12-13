# Timed speaker-attributed transcription results

`gufo/ext/asr.hpp` (`src/ext/asr.hpp`) lets a transcription provider return
timed, speaker-attributed results and declare its own limits:
- `TranscriptionSegment` and `TranscriptionWord`: `start` and `end` seconds
  from the beginning of the supplied audio, `text` and an optional anonymous
  `speaker` label. Rows may overlap; Gufo keeps the provider's order.
- `TranscriptionTimestampSource` (`kNative`, `kForcedAlignment`,
  `kChunkBounds`) names where the times came from.
- `TranscriptionResult` appends `segments`, `words`,
  `segment_timestamp_source` and `word_timestamp_source` (required when the
  matching vector is non-empty), `incomplete`, `alignment_status`,
  `unaligned_words`, `timestamp_failure_reason`, `inference_provenance`,
  `generated_token_count` and `report_raw_model_text`.
- `TranscriptionInferenceProvenance` and `TranscriptionDeviceProof` carry the
  provider's evidence of the backend and device that ran the audio encoder and
  the text decoder. A default proof is unverified and may have fallen back to
  the CPU.
- `AsrRunner` gains virtual `DefaultNewTokens()` (default 256),
  `MaximumNewTokens()` (default 512), `MaximumAudioSeconds()` (default 1800)
  and `BackendName()` (default `native-hip`). A provider whose default token
  budget is zero or above its maximum, or whose duration is zero, fails
  service initialization.

`POST /v1/audio/transcriptions` takes the provider's `DefaultNewTokens()` when
a request sends no `max_tokens`, bounds `max_tokens` and the decoded duration
by the provider's limits and reports `BackendName()` in `X-Gufo-ASR-Backend`.
Realtime transcription turns and `gufo transcribe` without `--max-tokens` also
take `DefaultNewTokens()`.
`verbose_json`, the streamed `transcript.text.done` event and
`gufo transcribe --format json` carry the typed fields and the exact
`generated_tokens` count; each segment row has an integer `id`, its position in
`segments`. A non-empty `decoded` appears as `raw_model_text`
only when the provider sets `report_raw_model_text`. Gufo invents no times or
speakers. It clamps a bound at most one second outside the audio; any other
invalid bound, an empty speaker or a missing timestamp source drops every time
but keeps the text, and sets `incomplete` and `timestamp_failure_reason`.

Additive: existing providers leave the new members empty and keep their limits,
backend label and output after rebuilding. Binary compatibility is not promised.
