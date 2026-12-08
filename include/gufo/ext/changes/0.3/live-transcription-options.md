# Live transcription language and context

`gufo/ext/asr.hpp` (`src/ext/asr.hpp`) adds `ext::LiveTranscriptionOptions`
with the stream's sample `rate`, an optional `language` and a `context`, with
the same meaning as in `TranscriptionRequest`. `AsrRunner` gains a virtual
`CreateLiveTranscription(const LiveTranscriptionOptions&, std::string*)`.
Gufo opens live streams through it, passing the realtime session language and
the `gufo transcribe --live` language and prompt.

The default implementation calls `CreateLiveTranscription(options.rate,
error)` and ignores the language and context, so existing runners keep their
behavior after rebuilding. A runner that honors the options overrides the new
overload; a class that overrides only one of the two overloads hides the other
from lookup through its own type, so callers go through `AsrRunner`.
