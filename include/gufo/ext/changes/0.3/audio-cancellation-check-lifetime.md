# Lifetime of audio cancellation checks

`CancellationCheck` in `gufo/ext/asr.hpp` and `gufo/ext/tts.hpp` now documents
how long a check is valid: until the call it was passed to returns, or for a
live transcription until the stream is destroyed. `VoiceConversation::Callbacks`
are valid until `Respond` returns.

A runner that keeps a copy and polls it later gets true from the services of
`gufo serve`. Other hosts do not promise an answer.

No declaration changes, and runners that stop polling when the call returns
need no change.
