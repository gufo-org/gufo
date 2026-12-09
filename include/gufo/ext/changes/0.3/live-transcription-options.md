# Live transcription options

`gufo/ext/asr.hpp` (`src/ext/asr.hpp`) adds `ext::LiveTranscriptionOptions`
with the stream's sample `rate`, an optional `language`, a `context`, an
optional per-piece `max_new_tokens` budget (zero keeps the runner default),
and an optional `is_cancelled` predicate. `AsrRunner` gains a virtual
`CreateLiveTranscription(const LiveTranscriptionOptions&, std::string*)`.
Gufo opens live streams through it, passing the realtime session language and
socket cancellation, and the `gufo transcribe --live` language, prompt,
`--max-tokens`, and interrupt cancellation.

The default implementation calls `CreateLiveTranscription(options.rate,
error)` and ignores the extra fields, so existing runners keep their
behavior after rebuilding. A runner that honors the options overrides the new
overload; a class that overrides only one of the two overloads hides the other
from lookup through its own type, so callers go through `AsrRunner`.
