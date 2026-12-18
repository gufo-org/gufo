# Provider-rejected transcription requests

A failed `Transcribe` can set `TranscriptionResult::invalid_request` when a
request field such as the prompt or language is invalid for the provider.
`POST /v1/audio/transcriptions` then returns HTTP 400 with code
`invalid_transcription_request`. An open stream reports the same code in
its error event. Cancellation and `invalid_audio` take precedence.

The new trailing member defaults to false. Existing providers keep their
error handling and must be rebuilt against the new header.
