# Provider-declared ASR input sample rate

`gufo/ext/asr.hpp` (`src/ext/asr.hpp`): `AsrRunner` gains virtual
`InputSampleRate()`, default 16000 Hz. A provider may declare any rate from
8000 to 192000 Hz; another value fails service initialization.

`POST /v1/audio/transcriptions` and the realtime WebSocket's committed buffers
(transcription sessions and a conversation's input transcription) resample the
decoded audio once, straight to that rate, and pass it in
`TranscriptionRequest`:
- at 16000 Hz, as `pcm16k`, exactly as before;
- at any other rate, as a mono IEEE float32 WAV in `wav`, with `pcm16k` empty.
  The samples are stored bit for bit; there is no 16 kHz step in between.
  Gufo's strict WAV reader clamps them to [-1, 1], as it does any float WAV.

`gufo transcribe` is unchanged: it still passes the audio file in `wav`, at the
file's own rate. Live streams (`CreateLiveTranscription`) still declare their
own rate.

Additive: existing providers keep 16 kHz `pcm16k` after rebuilding. Binary
compatibility is not promised.
