# Speech API

The routes of `gufo serve asr` and `gufo serve tts`: transcription, live audio
and voice conversations, and speech synthesis.

## Transcription

`POST /v1/audio/transcriptions` takes OpenAI's multipart fields: `file`,
`model`, `language`, `prompt`, `response_format`, `temperature`, `max_tokens`
and `stream`. Unknown fields are ignored; log probabilities aren't supported.

```sh
curl -s http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@meeting.m4a -F model=qwen3-asr-1.7b -F response_format=verbose_json
```

- `file` can be WAV, FLAC, MP3, Ogg, WebM, M4A/MP4 or raw AAC, up to eight
  channels, 192 kHz and the model's length limit (30 minutes for
  [Qwen3-ASR](../models/qwen3-asr.md)). A file Gufo can't decode returns 400
  `invalid_audio_input`.
- Long recordings are split and joined; `max_tokens` applies to each piece,
  256 by default and at most 512.
- `stream: true` with `json` sends `transcript.text.delta` events, then
  `transcript.text.done` with the full result. Deltas can still change until
  the done event.

| `response_format` | Returns |
| --- | --- |
| `json` | `{"text": ...}` |
| `text` | Plain text |
| `verbose_json` | The text plus `segments` and `words` with start and end seconds |
| `diarized_json` | Segments labelled with a `speaker`, for models that tell speakers apart |

With `verbose_json`, `timestamp_granularities[]=word` or `=segment` selects
one kind of timing; repeat the field for both. `segment_timestamp_source` and
`word_timestamp_source` say where the times came from (`native`,
`forced_alignment` or `chunk_bounds`). A model without timing returns
`segments: []`. When decoding or alignment didn't finish, `incomplete` is
true and `timestamp_failure_reason` says why; Gufo never invents times.

With `diarized_json`, each `transcript.text.segment` has an `id`, a `speaker`,
`text`, `start` and `end`. Overlapping speech stays in separate segments.
`speaker_count` counts the labels returned, and `diarization_status` is
`complete`, `partial` or `unavailable`.

The request body may be up to 128 MiB, which holds an hour of 16 kHz WAV or
128 kbit/s MP3. Raise it with the server option before the modality:

```sh
gufo serve --max-request-bytes 268435456 asr --model qwen3-asr
```

## Live audio and conversations

`GET /v1/realtime` upgrades to OpenAI's Realtime WebSocket protocol.

- `?intent=transcription` transcribes 24 kHz PCM16 audio that the client
  appends and commits; [live audio](../models/qwen3-asr.md#live-audio) shows
  the messages. `turn_detection: {"type": "server_vad"}` lets the server find
  the turns.
- Without `intent`, models that hear and speak hold a conversation: audio and
  text in, streamed text and 24 kHz speech out, function tools,
  `response.cancel` and interruption when the user speaks. The model's
  extension documents its events.
- `GET /voice` serves a browser client for such a conversation.

Messages are limited to 4 MiB, and queued input to 8 MiB or 128 messages.

### Continuous duplex

Connect to `/v1/realtime` without `intent`. A `duplex` object in the
session on `session.created` and `session.updated` means the model listens
while it speaks and decides when to answer. Its `unit_samples` is the
number of mono 24 kHz samples per model step, or `null` for an unspecified
size. For example, 1920 samples take 80 ms. Smaller packets can add up to
one unit. Send at most one unit per append. A provider can refuse more,
which ends the reply in progress as failed.

Keep sending signed 16-bit little-endian PCM, including silence, even
during playback. Each append holds base64 audio. These three silent
samples show the wire format.

```json
{"type":"input_audio_buffer.append","audio":"AAAAAAAA"}
```

Leave `audio.input.turn_detection` and `audio.input.transcription` at
`null`. Read replies concurrently. A turn can span many input units
between `response.created` and `response.done`. Play chunks from
`response.output_audio.delta` in the same PCM format and read
`response.output_audio_transcript.delta` for text.

Use `conversation.item.create` with a `function_call_output` item to
return a result while audio streams. Echo the original `call_id`.
A partial input unit allows tool results and `session.update`. Providers
can still reject changes. Manual commits, `response.create` and audio
message items are unavailable. The browser page at `/voice` uses
turn-based controls.

When interrupting, discard queued playback locally and send
`response.cancel`. Without a response ID it can interrupt work between
units. A targeted ID must match the current response, or the error code is
`response_cancel_not_active`. If the model yields, `response.done` carries
status `cancelled` with `status_details.reason` set to `turn_detected`.
Drop all queued playback, including audio from earlier responses. The
response can be empty. Any cancelled response can carry function calls, also
after `response.cancel`. Still run them and return their results.
`input_audio_buffer.clear` drops buffered input and cannot retract audio
already processed.

### Pictures, system messages and consumed items

An `item_features` object in the session says what the model takes and reports
beyond text and audio. Sessions of models with none of the three omit it.

```json
{"images": true, "system_messages": true, "consumed": true}
```

With `images`, a user message can mix `input_text` and `input_image` parts.
`image_url` must be a base64 data URL with a PNG, JPEG or WebP file; Gufo
doesn't fetch other URLs here. The 4 MiB message limit leaves about 3 MB for
the files. `detail` is `low`, `high` or `auto`, the default; `original` means
`high`. The model decides what each costs.

```json
{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_image","image_url":"data:image/jpeg;base64,...","detail":"low"}]}}
```

`conversation.item.created` repeats the item without `image_url`. If the model
has no room for an item, you get an `error` event and can send it again.

With `system_messages`, a `system` item is a message at that point of the
conversation, such as "the job finished". Otherwise it joins the session's
instructions.

With `consumed`, Gufo sends one event for each message or continuous tool
result once the model has read all of it, also when the model stays silent.
Audio and turn-based tool results have no such event.

```json
{"type":"conversation.item.consumed","item_id":"item_1"}
```

It follows the item's `conversation.item.created` and precedes the
`response.created` of a reply that the same step starts. Accepted items wait
through `response.cancel` and `input_audio_buffer.clear`.

## Speech synthesis

`POST /v1/audio/speech` takes `model`, `input`, `voice`, `response_format`,
`language`, `instructions`, `seed`, `max_new_tokens`, `stream_format` and the
sampling fields of the model. Models that clone voices also take
`reference_audio`, `reference_text` and `voice_clone_mode`; which ones a
variant requires is on the [Qwen3-TTS](../models/qwen3-tts.md) page.

```sh
curl -s http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model": "qwen3-tts", "voice": "narrator", "input": "Hello from Gufo."}' \
  --output speech.wav
```

| Output | How |
| --- | --- |
| WAV | `response_format: "wav"`, the default, sent when the audio is complete |
| Raw PCM, streamed | `response_format: "pcm"`: 16-bit mono at the model's rate (24 kHz for Qwen3-TTS) |
| Server-sent events | `stream_format: "sse"`: OpenAI `speech.audio.delta` events with base64 PCM |
| WebSocket | `GET /v1/audio/speech/stream`: text sent in pieces, audio back as it's made |

`input` is at most 16,384 bytes, and `max_new_tokens` at most 8,192 (3,000 by
default). Only `speed: 1.0` is supported. A stream that fails omits its last
chunk, sends an `error` event over SSE, or ends a WebSocket without
`audio.done`, so a client can tell the audio is cut.

`GET /v1/audio/voices` lists the voices. A cloning model can also offer named
voices registered at startup, so requests don't upload a clip each time:

```sh
gufo serve tts --model "$BASE_MODEL" \
  --voice narrator=/models/voices/narrator.wav \
  --voice-text narrator=/models/voices/narrator.txt --voice-lang narrator=english
```

`--voice-text` takes the transcript or a file holding it; without one, Gufo
reads a `.txt` file beside the WAV, else clones from the voice alone.
`--voice-lang` sets the language a request gets when it names none. A
transcript that doesn't match its audio is worse than none: synthesis can run
to `max_new_tokens` and return minutes of noise.

## Decisions

`gufo serve decision` answers `POST /v1/systemone` with one JSON decision per
request. The request and answer shapes belong to the model; malformed JSON and
requests the model refuses return 400. A model can report an input longer than
its context with code `context_length_exceeded`. Requests run one at a time,
unless the model can answer several short ones together; one whose client
disconnects while it waits is skipped. Some models also stop a running request
when its client disconnects.
