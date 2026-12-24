# Testing

Which checks cover which change, and how to run them. Run the smallest check
that covers the change; correctness and model-owned quality limits must pass
before performance results count. CMake and CTest work with system
dependencies or inside `nix develop`.

## Commands

```sh
# Formatting on the editing host, using CI's pinned formatter
nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py
# Add --fix to apply formatting.

# Documentation changes
nix build .#checks.x86_64-linux.docs

# Hosted CPU/repository checks
nix flake check

# Focused test (replace the target and expression)
nix develop -c cmake --preset gpu-test
nix develop -c cmake --build --preset gpu-test --target minimax_h3_sampling_test
nix develop -c ctest --preset gpu-full -R '^minimax_h3_sampling_test$' --output-on-failure

# Host memory/undefined-behavior diagnostics
nix develop -c cmake --preset cpu-sanitizer
nix develop -c cmake --build --preset cpu-sanitizer
nix develop -c ctest --preset cpu-sanitizer --output-on-failure
```

`sanitizer.yml` runs the CPU suite in the `cpu-sanitizer` configuration on `main`
every night, or by hand: `nix build .#check-tests-sanitizer`. It leaves out the
same tests as the hosted CPU suite [below](#hosted-versus-local-checks). There an undefined-behavior
finding fails its test; with the preset it only prints. To repeat one test as
the job runs it:

```sh
nix develop -c env ASAN_OPTIONS=detect_stack_use_after_return=1 \
  UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  ctest --preset cpu-sanitizer -R '^<test>(\.|$)' --output-on-failure
```

Preset definitions, build options and repository mechanics are in
[development](development.md). Formatting and the Python
documentation/dependency checks run on the editing host without building Gufo;
their entrypoints are in `tools/ci/`.

Selection by preset: `gpu-fast` excludes `slow` and `external-model` tests,
`qwen-gpu-kernel-oracle` selects a model/device suite, and
`gpu-full` covers the complete hardware tree. External-model tests require
their documented local artifacts. A skip due to an absent model or device is
not a quality pass.

External-model tests find weights with `gufo::testing::ModelPath`
(`tests/support/model_path.hpp`): set `GUFO_MODELS_DIR` to a store that
`gufo model` installed, and each test reads `<store id>/<entry>` from its
model's `extension.json`. A test's own variable, such as
`QWEN3_TTS_BASE_MODEL`, names a path outside the store and wins; a variable
that names nothing fails the test rather than skipping it. Generated
reference artifacts (`QWEN3_ASR_ARTIFACTS`, `QWEN3_TTS_ARTIFACTS`) are not in
the store and still need their variables.

```sh
GUFO_MODELS_DIR=/var/lib/gufo/models \
  ctest --preset gpu-full -L external-model --output-on-failure
```

## Rust components

Each Rust component is a crate in the Cargo workspace of the root
`Cargo.toml`, with a small C ABI. The `gufo-rust` crate in `src/platform/ffi/rust_bundle`
links them into the one static library C++ links, so the standard library is
linked once. The workspace uses the toolchain pinned in `rust-toolchain.toml`.
`nix build .#checks.x86_64-linux.rust` checks rustfmt, clippy and all workspace
unit tests offline. The workspace `rust-version` is the oldest toolchain Gufo
promises to build with; `nix build .#checks.x86_64-linux.rust-msrv` type-checks
the workspace with it. `nix flake check` includes both; the CMake build does
not lint Rust. The Windows CPU checks run the same `cargo test`.
Outside Nix, run:

```sh
cargo fmt --all --check
cargo clippy --workspace --locked --offline --all-targets -- -D warnings
cargo test --workspace --locked --offline
```

CMake Debug builds use Cargo's development profile. RelWithDebInfo uses an
optimized profile with full debug information; with `BUILD_TESTING=ON` that
profile also enables debug assertions and overflow checks, matching the C++
test assertions, while shipped builds leave them off. Other configurations use
the release profile. CMake invokes Cargo on every build, leaving incremental
rebuild decisions to Cargo, and links the native system libraries that the
configured `rustc` reports for its standard library. The C++
sanitizer preset does not instrument the Rust library; it uses the development
profile when configured as Debug. Rust code that reads freed C++ memory directly
is therefore not reported; an access through `memcpy` and similar functions is,
and so is a heap error found when memory is freed.

A port is first proved against a **frozen oracle**, a copy of the C++ it
replaced, as `src/platform/ffi/rust_bundle/AGENTS.md` describes. Once the port
has shipped in a release, retire the oracle: delete the frozen copy and its
comparison loops, and keep what checks the port without it. Generated inputs
stay, checked against the format's rules in the crate's tests; counts of what
the oracle saw on them (files accepted, rejections per reason) become fixed
expected values. Each documented difference becomes an expected-result case.
C++ caller tests stay thin: the interface, its errors and a few expected
values. Numeric code whose exact bits matter records the oracle's outputs in
a fixture before the oracle goes. Name in the pull request what covers each
deleted assertion.

`png_test` checks expected RGB and RGBA bytes across color types, sample
depths, transparency, Adam7 interlacing, filters and EXIF orientations, and
encoder round trips. Its RGBA gamma, sBIT and chunk-precedence values were
recorded from libpng 1.6.59's simplified API (`png_image_begin_read_from_memory`
and `png_image_finish_read` with `PNG_FORMAT_RGBA`, from
`nix shell nixpkgs#libpng`); re-record them the same way after changing the
RGBA conversion.
It fixes the PNG port's intentional framing behavior: missing Adler trailers
and unknown non-letter chunks are accepted; bad IEND CRCs, nonempty IEND and
stray IDAT after text are rejected. APNG metadata is ignored while decoding
the default image. The test writes its own fixtures with stored deflate
blocks; no frozen decoder remains.

`jpeg_decode_test` decodes the JPEG fixtures in `tests/fixtures/jpeg`, which
libjpeg-turbo wrote once: gray, YCbCr from 4:4:4 to 4:1:0, RGB, CMYK and YCCK,
baseline, progressive, optimized, restart intervals and qualities 1 and 100,
at sizes that end inside an MCU. Each must decode to its recorded size and
pixel digest, and stay within 6 of libjpeg-turbo's pixels at three recorded
points; the border of an image with subsampled chroma may differ by 40. From
the fixtures the test derives metadata segments and EXIF orientations, which
must give the plain fixture's pixels, reoriented, and framing errors,
truncations and bit flips, each with its recorded outcome. Arithmetic coding, lossless JPEG, DNL markers,
scans that end early and an AC run past coefficient 63 are listed differences
from libjpeg-turbo, each with the outcome the Rust decoder must return.
`jpeg_decode_test --corpus DIR... [--repeat N]` decodes and times real photos.

`wav_decode_test` checks PCM16 values, the strict caller's status mapping,
truncation and limits, and propagation of C++ callback exceptions. Rust WAV
unit tests cover wider sample formats, float clamping, chunk layouts and limits.
Both C++ tests run in the CPU suite.

`audio_decode_test` tests `core::DecodeAudio`, `DownmixMono` and `Resample`
on generated audio: the float value of each WAV encoding (8- to 32-bit PCM,
32- and 64-bit float, A-law, mu-law) on both paths, every 16-bit, A-law and
mu-law value and `WAVE_FORMAT_EXTENSIBLE` on `kAll`, the strict path's float
clamping, the channel mean, also while decoding (`downmix_mono`), sines through the resampler from 8 to 192 kHz to 16 and 48 kHz
(passband error below 1e-4, stopband rms below 1e-5, soxr's output length),
small Ogg Opus, live WebM Opus and MP3 fixtures, and the status of each
rejection. It runs in
the CPU suite. The resampler and audio decoder crates also have Rust unit tests
covered by the workspace command above.
The decoder's tests compare its direct WAV sample conversion with symphonia's
PCM decoder bit for bit.
`embedding_gemma2_audio_decoder_test` compares EmbeddingGemma 2's decoder with
waveforms from the official librosa backend: 16 kHz probes within 2e-6;
resampled probes within 0.02 at the first sample, where soxr starts a
two-stage stream differently, and within 1e-3 and -55 dB of error energy
after it.

`base64_test` checks RFC 4648 vectors through the codec and audio callers,
round trips, canonical padding, decoded-size limits, data URLs and invalid
reference audio. Rust unit tests cover error ordering and the codec itself.

`http_request_test` checks expected head fields and framing through the C ABI,
both at once and one byte at a time. It fixes each intentional difference of
the port: strict request-line whitespace, token methods, valid UTF-8 targets,
no control bytes in targets or values, a 100-field limit, bare LF line ends
and one leading empty line. Rust tests also check query parameters, header
lists and caller errors. `http_server_test` checks parsing over a socket.

The Rust unit tests of `src/protocol/http/src/multipart.rs` check the RFC rules
of forms, their limits and messages, and that the forms captured from curl,
Python requests, Node.js and Go in `tests/fixtures/multipart` give their exact
fields.

`transcription_request_test` sends generated forms to
`/v1/audio/transcriptions` with generated results of the model, and compares
the replies, stream events and log details with pinned ones.

`websocket_frame_test` checks expected queued messages and reply frames through
the C ABI: fragments, pings, close codes, UTF-8, length encodings, truncation
and queue limits. Rust tests cover protocol rejections and buffer reuse;
`audio_websocket_test` covers sockets. All three parser caller tests run in
the CPU suite. The frozen C++ decoders and multipart parsers were retired after
their ports shipped in v0.34.0 or earlier. The audio decoder has no frozen C++ oracle; its independent
symphonia PCM and numerical resampler checks remain.

`audio_websocket_test` also compares ASR and TTS WebSocket sessions with
`tests/serving/audio/audio_websocket_golden.jsonl`, generated on `main` before the Rust
ports: every frame in and out, the close code and what the scripted fakes were
asked. It does not hold log lines. Regenerate it with
`GUFO_AUDIO_WEBSOCKET_GOLDEN_WRITE=1` only from code whose behavior is meant to
change, and list each difference in the PR. `speech_segmenter_test` splits
seeded random texts over a speech socket and compares each segment with a frozen
copy of the C++ segmenter. `websocket_queue_test` pins how many messages a
client may be ahead of a session, and that a refused client still reads all it
was sent. `late_cancellation_test` keeps the cancellation check of a call and
polls it after the call is over.

`gguf_header_test` checks the Rust GGUF header parser through its C++ caller,
`GgufReader::OpenMemory`, with expected results: every metadata value type as
the C++ variant holds it, strings that point into the parsed bytes, arrays of
every item type around the parser's block size, versions, alignments, sized
and unsized tensors, and the exact message of every rejection. Headers fill
each charge of the descriptor budget to its last byte and one byte past it;
the overrun names the limit, where 0.35.0 reported a malformed or over-long
entry. Truncations and byte changes must fail with a known message or open
tensors inside the buffer. GGUF files given as arguments must open and are
timed. It runs in the CPU suite; the crate's Rust tests cover the check order,
the budget and the C ABI.

`safetensors_header_test` checks the Rust safetensors header reader through its
C++ caller, `safetensors::Parse`, with expected results: tensors and metadata in
header order, the two-step read without a mapping, tensors without elements,
the names and sizes of all 22 types, and the reason, member and message of
rejections. Safetensors files given as arguments must open and are timed. It
runs in the CPU suite. The crate's Rust tests cover each rule, the check order and
the C ABI. Its conformance test reads 20,517 generated files (a grid of
headers, every truncation of four files and their deterministic mutations). It
checks each accepted header against the format's rules with the core JSON
parser, and that the reader returns its entries and metadata in header order;
it checks that the fault each rejection names is in the file. The counts of
accepted files and of each reason are those the frozen copies of the six
0.35.0 C++ parsers saw before they were retired.

`json_parse_test` checks expected values, number tokens and member order, or
the message of each of the parser's 21 rejections, through `json::parse`:
whitespace and trailing input, NUL bytes, duplicate keys compared decoded,
number spellings, ranges and rounding (subnormals, results that round to zero
or overflow, halfway cases decided after 768 digits), escapes, surrogates and
ill-formed UTF-8, the depth limit of 128, a 1 MiB string with bad bytes
inserted and objects of 5,000 keys. Every allocation of the C++ builder is
failed once, for a value and for a rejection: its exception must reach the
caller. It runs in the CPU suite; the crate's Rust tests cover the integer fast
path, the string scan, the switch to a key set, long mantissas that offset
large exponents, failed allocations and the C ABI.

`sampling_parity_test` runs the Rust token sampler
(`src/runtime/sampling/logit_sampler`) through the public sampling API on a
seeded grid of logit rows, deterministic mutations, configurations and seeds,
plus whole 151,936-token rows, temperature edges, grammar allocation failures
and two threads sampling at once. Each API's outcomes (every token,
probability bit pattern, RNG state, exception type and message) fold in order
into a count and an FNV-1a digest: 20 digests over 48,276 outcomes. `exp`
and `log` differ between glibc and the MSVC CRT, so CMake picks
`tests/runtime/sampling/glibc/` or `msvc/sampling_parity_expected.inc`.
glibc also picks an FMA or a baseline `exp` and `log` from the CPU, which
round some results differently, so the glibc file holds a table for each and
the outcomes must match one of them entirely. The digests were recorded while
every outcome still matched the frozen copy of the C++ sampler the crate
replaced, before that copy was retired. An intended numeric change records
them again with `--record`, and the baseline glibc table with
`GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA`; `--dump FILE` writes every
outcome, so diffing the dumps of two builds finds the first change. It runs
in the CPU suite.

`json_schema_test` checks expected results of the Rust JSON Schema compiler
through its C++ callers: `JsonSchemaRegex` with ICU's sets, the string and
number lexemes, `IntersectMultipleOf` and `Format`. Patterns must accept, keep
alive or reject listed texts: ECMAScript classes and escapes, Unicode
properties, properties of strings such as `\p{RGI_Emoji_Flag_Sequence}`,
ill-formed UTF-8 read as U+FFFD, assertions, length bounds with their
`MaximumSuffix`, and `CanFinish` and `CanAdvance` far beyond the states.
Rejections and the size, nesting, repetition and state limits must give their
exception and message. String schemas check lengths in codepoints, escapes,
patterns, formats and canonical mask states; number schemas check bounds,
exclusivity, `multipleOf`, the plain-decimal spelling and `AcceptValue`. It
runs in the CPU suite; the crate's Rust tests cover the decimal arithmetic, the
keywords, a few languages and rejections, and the C ABI.

`chat_request_test` checks the Rust chat request decoder
(`src/protocol/chat_request`) through its C++ caller,
`src/serving/text/chat_request.cpp`, and the three fragment shims
`openai_chat_test` calls. A fake environment serves fixed model names, fails
chosen image URLs, rejects chosen schemas and logs every call. Chat
Completions, Responses and Messages bodies with every field the decoder reads,
and one rejection per kind (parse errors, models, messages, images, tools,
tool choices, reasoning, limits, sampling, stop and format fields, and the
compatibility check), must give the expected request or rejection (status,
code and message) and log, under three server settings. A rejected fragment
leaves its request unchanged, where the 0.35.0 C++ decoders, retired after
the port shipped in v0.37.0, filled part of it. It runs in the CPU suite; the
crate's Rust tests cover the check order, the body view the C++ helpers get,
the C ABI and, under a failing allocator, `NO_MEMORY` instead of an abort for
copies of large values.

`sampling_request_golden_test` pins how the text endpoints read sampling
options, logprobs and stop sequences. It posts bodies to a server with a fake
backend on Chat Completions, Completions, Responses, Messages and
`/completion`: numbers at the edges, null, wrong types, unsupported, unknown and
duplicate members, every pair of wrong members for the error order, and the
server's defaults by thinking mode. The status, error and resulting options must
match `sampling_requests.golden`, recorded from the C++ readers before
`src/protocol/chat_request` took over the checks; a changed line is a changed
behavior. `--record` prints a new golden. It runs in the CPU suite.

The Rust `gufo extension` and `gufo model` commands
(`src/ext/extension_manager`) were proven against frozen copies of the C++
they replaced when they shipped; the crate's Rust tests now cover the check
order, the store and index variants, the flows that build, cleanup on
failure, the call order and the entry points, and `http_client_golden_test`
covers their downloads. The module flows stay with
`extension_module_cli_test`.

`http_replies_test` sends every HTTP path with every method to each kind of
server, with recording runners, and compares the whole replies, the log lines
and the trace with `tests/serving/api/http_replies.golden`. It also covers
requests the transport refuses and connection reuse. Run it with `--record` to
print a new recording after an intended change, and list the changed replies in
the pull request.

The four request tests below replaced comparisons with frozen copies of the
C++ handlers the Rust decoders replaced. Each pins, in
`tests/serving/api/<test>_expected.inc`, the outcome of each fixed edge body
and the count of each class of outcome over its seeded bodies: accepted, or
the status, error code and message. A digest of the seeded bodies' outcomes
in full, as detailed as an edge body's, pins what an accepted body passes on.
`tests/serving/api/pinned_outcomes.hpp` holds the shared checks. The outcomes
were recorded when they matched the frozen copies, before those were retired.
Run a test with `--record` and `tests/serving/api/record_outcomes.py` to
record them again after an intended change, and list the changed outcomes in
the pull request. When only the digest differs, run the test with `--dump` on
both trees and compare the output to find the body.

`embedding_request_test` checks the Rust embeddings request decoder
(`src/protocol/embedding_request`) through the `/v1/embeddings` route
(`src/serving/api/router`), with a recording runner, with and
without checkpoint prompts. An accepted edge body pins its log line (model,
inputs, tokens, dimensions, encoding and shape), the first embedding value,
and the inputs and options the runner received. Bodies come from a seeded
grid over routes, models, input shapes and options, fixed edge bodies at each
limit and check order, tree mutations and byte edits. It runs in the CPU suite;
the crate's Rust tests cover audio sniffing, media markers, number edges, the
C ABI and, under a failing allocator, the parse rejection and `NO_MEMORY`
instead of an abort.

`embed_scenario_test` pins what the embedding and rerank services
(`src/serving/embed`) do through the C++ API their callers use: statuses, error
texts and metrics of each request path, the HTTP answers built on them, and the
log, error lines and exit status of each launch, with fake runners and
providers. `tests/serving/embed/embed_scenarios.golden` was recorded from the
C++ services the crate replaced. The embedding launch has one section per
backend, and a build checks the one it has. After an intended change, run the
test with `--record` in both a CPU and a GPU build, keep both sections, and
list the changed lines in the pull request. The crate's Rust tests cover the
result checks, prompt files, launch order, overlapping requests, a panicking
request and the C ABI.

`decision_scenario_test` does the same for the decision service
(`src/serving/decision`): `gufo decide`'s calls, each launch, `/v1/systemone`
over a real connection, requests that overlap and clients that leave. Its golden
is `tests/serving/decision/decision_scenarios.golden`, with one transcript for
every backend. Both tests record and compare through
`tests/support/serve_scenario.hpp`.

`vision_scenario_test` pins what the image service
(`src/serving/vision/image_service`) and the image and video launches do
through the C++ API their callers use: request bounds, capabilities, adapters,
seeds, pixels, log lines, the order of overlapping and cancelled requests, the
answers of both image APIs from a running server, and the log, error lines and
exit status of each launch, with fake runners and providers.
`tests/serving/vision/vision_scenarios.golden` was recorded from the C++ code
the crates replaced. The video launch has one section per backend, and a build
checks the one it has; record it as for `embed_scenario_test`. The crates' Rust
tests cover edge values, compositing, launch order, overlapping and cancelled
requests, and the log's number formats.

`media_scenario_test` pins what the media job service
(`src/serving/media/media_service`) and its launches do through the C++ API
their callers use: job states, chosen IDs, cancellation, expiry and shutdown
with a job running; the files, metadata and errors of music, frame and 3D jobs;
the FFmpeg arguments and failures; an FFmpeg that hangs, for a job that waits, is
deleted or is running at shutdown, and for a cancelled encode or audio change;
the counts and job answers of a running server; and the log, error lines and
exit status of each launch. Runners are fakes, and the test runs itself in place
of `ffmpeg` and `ffprobe`.
`tests/serving/media/media_scenarios.golden` was recorded from the C++ code the
crate replaced; after an intended change, record it with `--record` and list the
changed lines in the pull request. `media_video_test` runs the real programs.

`text_generation_scheduler_scenario_test` records what the text scheduler
(`src/serving/text/text_generation_scheduler`) does in scripted situations: the
order of prefill passes and decode steps, refusals, results, times and metrics,
with a fake runner and a clock the test moves.
`tests/serving/text/text_generation_scheduler_scenarios.golden` holds today's
behavior, not a contract. After an intended change, run the test with
`--record` and list the changed lines in the pull request. It does not run on
Windows, where the clock cannot be replaced.

`audio_scenario_test` pins what the transcription and speech services
(`src/serving/audio`) and their launches do through the C++ API their callers
use: names, voices, limits, error texts and metrics, the order of overlapping,
waiting and cancelled requests, the answers of `/v1/audio/*` from a running
server with slow and leaving clients, a stop with streams open, and the log,
error lines and exit status of each launch, with fake runners and providers.
`tests/serving/audio/audio_scenarios.golden` was recorded from the C++ services
the crate replaced. After an intended change, run the test with `--record` and
list the changed lines in the pull request. The crate's Rust tests cover the
queue's order and bound, a panicking request, voice options, launch order and
the C ABI. The WebSocket sessions have their own golden, described above.

`text_scenario_test` pins the launch of `gufo serve llm`
(`src/serving/text/launch`): which options it refuses, in what order and words,
and the log, error lines and exit status of each launch. A HIP build also loads
fake models and runs TP=2 ranks as processes of their own, which covers
drafters, request defaults, the port while a model loads and how each rank ends;
a CPU build checks only the refusals.
`tests/serving/text/text_scenarios.golden` was recorded from the C++ code the
crate replaced; after an intended change, record it with `--record` in a HIP
build and list the changed lines in the pull request.

`tp_pair_scenario_test` pins how the two ranks of a TP=2 pair behave towards
each other over loopback: pairing with strangers, wrong tokens and versions,
the control handshake and messages, a peer lost at each step, the peer watch,
the response broker, the bulk connection, killed and stopped processes, the
transport decision and `PairTpRanks`. It records the error each rank reports.
`tests/serving/text/tp_pair_scenarios.golden` was recorded from the C++ that
`src/serving/text/tp_pair` replaces. After an intended change, run the test
with `--record` and list the changed lines in the pull request. To check that
two builds work together, run one with `--peer 0 PORT` and the other with
`--peer 1 PORT`; they exchange every message type. The crate's Rust tests cover
the order of waiting senders, their release when the connection ends, that no
receive reads past its frame, and concurrent requests over one response
broker. `tp_link_bench` (built with
`-DGUFO_BUILD_TOOLS=ON`) times control round trips and bulk transfers.

`speech_request_test` checks the Rust speech request decoder
(`src/protocol/speech_request`) through `POST /v1/audio/speech`, with a
recording runner. The settings cover
CustomVoice, VoiceDesign, Base with presets, a hybrid conditioning, no voices
and a preset the model cannot take. An accepted edge body pins its log line,
the bytes written and streamed, and the whole synthesis request the runner
received; each outcome is pinned per setting. Bodies come from a seeded grid
over every member, with valid bodies built for each setting's conditioning,
fixed edge bodies at each limit and check order, tree mutations and byte
edits. It runs in the CPU suite; the crate's Rust tests cover number and size
edges, the voice fallback, callback order, the C ABI and, under a failing
allocator, the parse rejection instead of an abort.

`image_request_test` checks the Rust image request decoder
(`src/protocol/image_request`) through the routes in
`src/serving/api/router/src/{images,sdapi}.rs`, for `/v1/images/generations`,
`/v1/images/edits`, `/sdapi/v1/txt2img` and `/sdapi/v1/img2img`, with a
recording runner. The settings cover every capability with shared adapter
file names and a default adapter, no capabilities and no adapters, and edits
with image to image but no guidance. An accepted edge case pins the response
and every image request the runner received, with floats by bit pattern and
images by size and pixel hash. An accepted request runs again, so a drawn
seed is pinned by its position. Requests come from seeded valid members per
setting and seeded mutations (dropped, null, retyped, repeated and bound
members, size strings, adapter lists and truncation), plus fixed edge cases:
inline and uploaded images, canvases, non-UTF-8 form fields, and the form's
image, field and size limits. It runs in the CPU suite; the crate's Rust tests
cover size and number edges, adapter sums, the combined 32-megapixel upload
limit, the C ABI and, under a failing allocator, rejections instead of an
abort.

`video_request_test` checks the Rust video request decoder
(`src/protocol/video_request`) through `DecodeVideoRequest` in
`src/serving/api/video_api.cpp`, against one real `VideoJobService` with the
MiniMax H3 provider and two aliases. The service is never ready, so no job or
storage is touched. An accepted edge case pins the job request it built,
every field and both keyframes' bytes. Bodies come from seeded valid members,
as JSON and as multipart forms, and seeded mutations (dropped, null and
retyped members, number edges, unknown `gufo` members, preset mismatches,
output formats and truncation), plus fixed edge cases: non-object bodies,
conditioning, keyframe sources, media types, non-UTF-8 form fields, the
form's field limits, malformed forms and an upload one byte over 20 MiB.
`--timing N` also times two large bodies rejected at their last keyframe. It
exists only when `minimax_h3` is selected, as in the default discovery build;
it runs in the CPU suite. The crate's Rust tests cover media-type trimming,
number edges, check order, callbacks, the C ABI and, under a failing
allocator, rejections instead of an abort.

`video_jobs_scenario_test` runs scenarios on the Rust video job service
(`src/serving/vision/video_jobs`) with a fixed clock, IDs and runner
outcomes: admission, lifecycle, runner outcomes, cancellation, expiry,
recovery, storage faults and the clock. Every result, error, job snapshot
and stored file goes into a transcript, which must equal the one in
`tests/serving/vision/video_jobs_expected.inc`. The transcripts were
recorded when they matched those of the frozen C++ service the Rust one
replaced, before it was retired. A completed job the C++ service stored,
kept in `video_jobs_cpp_store.inc`, must still be recovered as that service
recovered it. Run the test with `--record` and
`tests/serving/vision/record_transcripts.py` to record the transcripts again
after an intended change. It exists only when `minimax_h3` is selected and
runs in the CPU suite on Linux; the crate's Rust tests cover the service with a
host fake.

`cache_disk_manifest_test` checks the Rust disk manifest codec and CRC-64
(`src/runtime/cache/cache_manifest`), through `src/runtime/cache/disk.hpp`, with expected
results. Manifests with row, window and private-state components encode to the
0.35.0 bytes under format version 2 or 3, pinned by length, header and
checksum trailer, and decode to the same fields with capacities that match the
metadata plan the store charges. Each limit is reached and exceeded: 2 Mi
tokens, 64 KiB of input, 256 components and 65,536 payload references.
Incoherent manifests and damaged, re-signed or relabelled bytes throw
`std::invalid_argument`; the plan rejects only broken structure, not a wrong
checksum, magic or version. Checksums match recorded CRC-64/ECMA-182 values
around both checksum paths and chain through their seed. It runs in
the CPU suite; the crate's Rust tests cover validation, every truncation and bit
flip, both checksum paths against a bitwise definition, the callbacks and the
C ABI. `cache_disk_test` checks the store around it.

The hosted Rust check uses Cargo's default test profile, with overflow checks
and debug assertions enabled. The Windows job builds the Rust library and C++
callers but does not run `cargo test`. A workspace registration check runs in
the Rust gate; it verifies every component manifest, linkage through the static
library, direct `extern crate` declarations and CMake header directories.

Hosted checks restore `/tmp/gufo-rust-cache` for sccache, separately from Cargo's
offline vendored sources and C++ ccache. Each Nix derivation runs its own server
against a private snapshot, then publishes complete immutable objects with atomic
renames. Shared entries are readable and writable by different Nix build users;
concurrent servers never write to the same local sccache directory. Keys include the pinned toolchain and
Nix inputs, prefer the same lockfile, and fall back to compatible older lockfiles.
Every run saves a fresh Actions cache key. Test executables still run on every
rebuilt check; an unchanged successful derivation reuses Nix's result cache.
[Validation and timings](rust-ci-validation/README.md) record the cold, warm
and deliberately broken-test checks.


## Hosted versus local checks

GitHub runs `nix flake check`: formatting, documentation, dependency inventory,
server-command checks and one CPU build/test derivation. The CPU suite runs every
registered CTest except the `h3-qualification` label, `serving_bench_test` and
`benchmarks_test` (`checks.benchmarks` runs that one) with up to four CTest
slots, and validates a separate lock-mode CLI build. It does not build ROCm, download weights, run H3 qualification or run
whole-tree clang-tidy. Missing-model skips remain visible and are not quality
passes. The workflow cancels superseded runs and has a 25-minute limit.

```sh
# The same CPU suite through CMake (Windows: windows-cpu-test, windows-cpu-ci,
# with PYTHONUTF8=1 and the modules in tools/windows/test-requirements.txt)
cmake --preset cpu-test
cmake --build --preset cpu-test --parallel 4
ctest --preset cpu-ci

# Individual CPU check, or explicit qualification tools
nix build .#checks.x86_64-linux.tests
nix build .#static-analysis
nix build .#h3-manifest
nix build .#h3-quality
nix build .#h3-ml-quality
```

Static analysis and the three H3 qualification packages above are explicit-only: `nix flake check`
excludes them and the six CTest suites labelled `h3-qualification`. Their tests
remain available through those packages or an explicit local CTest selection.

The default Nix CPU suite also excludes `serving_bench_test`. Run its mocked
benchmark-client/reporting regressions explicitly when changing those tools:

```sh
nix develop .#checks.x86_64-linux.tests -c python3 tests/tools/serving_bench_test.py
```

The default `.clang-tidy` runs the static analyzer and selected correctness
checks. Run it explicitly against an affected source file:

```sh
nix develop -c clang-tidy -p build/cpu-test src/runtime/sampling/sampling.cpp
```

The compilation database must already be configured (the `cpu-test` preset
exports it).

Full CPU builds need Python NumPy for the offline tool tests. GPU model oracles
need the documented local weights; use focused targets and CTest labels before
running the complete tree. H3 development normally needs an analytic primitive,
one transformer block or one denoiser forward. Full video generation and LPIPS
are release/quality qualification, not routine PR work. `nix flake check` is the canonical hosted CI command.

For Qwen image-prefix changes, build `qwen_vision_serving_test` with `gpu-test`
and run it with `MODEL DRAFT_OR_DASH IMAGE_DIRECTORY --append-only`.
The directory needs `red.png` and `blue.png`. This compares complete target
logits when images are attached early or after a cached prefix, including
snapshot restoration and sampled Flash-Next MTP replay.
Qwen27B also checks exact restoration after cancellation between layers.
Use the [HTTP continuation check](server.md#hip-execution)
for cancellation, thinking controls and disk restart.

## NPU device checks

The dev shell carries the IRON toolchain (`.#iron`: mlir-aie and Peano) and
sets `GUFO_IRON_PYTHON`. CMake then compiles the in-tree NPU designs
(`src/platform/npu/kernels`, `src/families/qwen/npu/kernels`,
`cmake/GufoNpuDesigns.cmake`) and adds
`npu_device_test`, which runs `npu::Q8Gemm` against a double reference. It
exits as skipped without an NPU. `gufo diagnose --section npu` reports the
accel node, driver, firmware and whether XRT opens the device.

```sh
nix develop -c cmake --preset cpu-test
nix develop -c cmake --build --preset cpu-test --target npu_device_test
nix develop -c ctest --preset cpu-test -R '^npu_device_test$' --output-on-failure
```

## Source layout check

`tools/ci/check-source-layout.py` (CTest `check_source_layout_test`) checks
three rules under `src/`, with exceptions recorded in
`tools/ci/source-layout.json`:

- No directory directly holds both Rust and C++ sources; a crate's C++ facade
  lives in a child directory.
- A new C++ source must not reuse the file name of a C++ source in another
  directory. Existing shared names are listed with their paths; Rust modules
  and `src/models/` are exempt.
- A source over 3,000 lines must not grow, and a new one must not cross the
  limit. Existing large files are capped at their length; `src/models/` is
  exempt.

`checks.yml` runs the script before anything else, so a pull request that
breaks a rule fails in seconds rather than after the CPU build.

A moved file fails at its new path until its entry in the baseline names it.
After files shrink, merge or disappear, run
`python3 tools/ci/check-source-layout.py --tighten` to lower caps and drop
stale entries; it never raises a cap.

```sh
python3 tools/ci/check-source-layout.py
```

## Devlab rule check

`tools/ci/check-devlab-rules.py` (unit tests: CTest `check_devlab_rules_test`) fails when a
tracked file matches no rule in `tests/functional/devlab.json`, when a file that
selects an LLM matches none in `impact.json`, or when a pattern matches no file.
A file without a rule makes every pull request that touches it run every model.
See [path rules](../../tests/functional/README.md#path-rules) for choosing one.

```sh
python3 tools/ci/check-devlab-rules.py
```

## Boundary and link-graph gates

Two repository gates describe which layer may reach which; both are
`cpu;repository` CTest tests and run in the hosted selection.

`tools/ci/layers.json` maps each layer (`cli`, `serving`, `core`, `cache`,
`sched`, `ext`, `public-api`, `models`, `families`, `platform`) to its directories and lists the include
rules between them. Each rule has a name and a `fix` text printed on failure.
When a directory moves, update its layer's paths in the map; the rules and the
checker stay as they are. The gate also fails when the map is out of date: a
listed path that no longer exists, a path listed twice, or a top-level
directory under `src/` that is in no layer and not in `"unlayered"`.

```sh
# Every include rule in tools/ci/layers.json (CTest extension_layer_rules_gate)
python3 tools/ci/check-extension-isolation.py --fail-on-layer-rules
# The same scan with the full inventory printed
python3 tools/ci/check-extension-isolation.py --fail-on-layer-rules --details
# No link edge from below gufo_ext_runtime to gufo_serving or gufo_http
python3 tools/ci/check-target-graph.py --report build/<dir>/gufo-link-graph.json
```

`gufo-link-graph.json` is written by the configure step
(`cmake/TargetGraph.cmake`) and holds the transitive link closure of every
model and support library declared in a `library.json`, plus `gufo_core`,
`gufo_cache`, `gufo_cache_hip` and `gufo_ext_runtime`. Only explicitly allow-listed HIP libraries may be listed under `absent`,
and only when the report records `hip: false`. Libraries of extensions that
`GUFO_EXTENSIONS` excludes are listed under `unselected`; missing protected
names fail.
Unsupported interface expressions fail configuration. The checker itself has unit coverage in `tests/tools/`.

`ext_runtime_neutral_contracts_test` builds inside the isolated extension
fixture project and links only `gufo_ext_runtime`: the neutral continuation
bases, host memory budgets, reasoning tags and device-probe default have to
work with no serving or HTTP target even defined. The capture and backing-plan
contract is cache-owned and is covered by `cache_adapter_test`.

For Windows extension-header and runtime changes, the **Check Windows extension
contracts** job runs this fixture independently of the package build. It uses
the hosted ClangCL toolset and no vcpkg dependencies;
it does not require the HIP SDK or media dependencies. Rerun that individual job
while iterating. The full package job still validates the production toolchain.
On a Windows development host, the same focused check is:

```powershell
cmake -S tests/extensions/fixture -B build/windows-extensions -A x64 -T ClangCL
cmake --build build/windows-extensions --config RelWithDebInfo --parallel 4 --target extension_runtime_test extension_role_test ext_runtime_neutral_contracts_test
ctest --test-dir build/windows-extensions -C RelWithDebInfo --output-on-failure --no-tests=error --timeout 60 -R '^(extension_runtime_test|extension_role_test|ext_runtime_neutral_contracts_test)(\.|$)'
```

Qualify performance with a `BUILD_TESTING=OFF` artifact: test-preset binaries
keep assertions on inside the serving sources, unlike production.

## Text API functional tests

Use [tests/functional/](../../tests/functional/README.md) for live API regression
checks. Its single runner starts a private server and covers SDK transports,
sampling defaults/overrides, tools, thinking, images, concurrent isolation,
cancellation and RAM/disk replay. Select focused suites and the affected
AR/speculative model modes; full model runs stay outside hosted CI.

## Match validation to the change

| Change | Relevant checks |
| --- | --- |
| Documentation | `check-docs.py`: links, anchors, JSON examples, public-page and figure rules ([docs/AGENTS.md](../AGENTS.md)) |
| Loader/container/tokenizer | independent fixtures, malformed/truncated input, exact token IDs |
| Kernel or quantizer | analytic oracle, affected layer/model boundaries, declared quality limits |
| Attention or state layout | long-context boundaries, snapshot/restore, fresh-versus-reused state |
| Sampling/speculation | distributions, proposal/rejection/residual draws, seeded replay, EOS commit |
| Scheduler/server | direct-versus-HTTP behavior, independent batched requests, multi-turn reuse, cancellation, failure and shutdown |
| Performance | affected quality gates followed by one comparable release measurement |

Broaden testing when a change crosses shared ownership boundaries or a failure
reveals an unresolved risk. Full model sweeps, media generation, and repeated
timing runs are not the default development loop.

Model-owned procedures and outstanding qualification gaps live with the model:

- [DeepSeek V4.1 Flash](models/deepseek-v4.1-flash/QUALITY.md)
- [Qwen3.8 27B](models/qwen3.8-27b/QUALITY.md)
- [Qwen3.8 Flash-Next](models/qwen3.8-flash-next/QUALITY.md)
- [MiniMax H3](models/minimax-h3/QUALITY.md)
- [Qwen3-TTS](models/qwen3-tts/QUALITY.md)
- [Qwen3-ASR](models/qwen3-asr/QUALITY.md)
- [EmbeddingGemma 2](models/embeddinggemma-2/QUALITY.md)
- [Qwen-Image-2.1](models/qwen-image-2.1/QUALITY.md)

## Independent references and artifacts

Prefer hand-checkable analytic fixtures or the source checkpoint in a pinned
official runtime. A promoted Gufo build is a regression reference; agreement
with it alone does not establish upstream correctness. Record checkpoint
storage type separately from compute and accumulation precision.

Unchanged-arithmetic refactors retain exact boundaries. Reassociated kernels
need declared numerical limits and model-level checks. Quantization is
evaluated against a full-quality teacher with distribution, perplexity, and
capability gates. Do not loosen tolerances or silently replace goldens to
admit a change.

Golden artifacts record immutable model and oracle revisions, file hashes,
tokenizer/template identity, prompt/token-stream hashes, dtypes, parameters,
and schema version. New large tensor/logit dumps stay outside Git; the
MiniMax H3 encoder and vision dumps in `src/models/minimax_h3/tests/fixtures`
predate this rule and stay. Keep small independent fixtures and concise results needed to reproduce qualification;
see [benchmark artifact retention](benchmarks.md).

## Matched-token and layer comparisons

Tokenize once and feed the same predetermined history to teacher and
candidate. Compare full next-token distributions at each position before
appending the next evaluation token. Free-running text diverges after one
different choice and cannot isolate numerical or quantization error.

Relevant metrics include non-finite counts, normalized-logit error, KL,
teacher-token NLL/perplexity, top-1 agreement, and top-k overlap. See
[benchmark quality methodology](benchmarks.md#quality-method-matched-token-per-position).
For a discrepancy, capture the earliest changed embedding, normalization,
attention/recurrent state, routed expert, layer output, or LM-head boundary.
Preserve the failing input and add a focused reproducer before fixing it.

Pin sampling controls, seeds, cache history, and batching when testing replay.
Run longer multi-turn cases when session reuse or EOS handling changes.
Do not average away numerical mismatches or classify device failures as passes.

## Performance evidence

Compare identical model artifacts, prompt/output counts, context depths,
batching, sampling, and cache state. Measure request latency and aggregate
throughput separately. Run baseline and candidate close together; add
repetitions only when noise or a suspected regression requires them.
Record hardware/software identities and the exact timed scope. Use
[profiling tools](performance.md) to explain a gain before retaining it.

## Benchmark freshness gate

The `PR title` workflow runs
[`tools/ci/check-benchmarks-fresh.py`](../../tools/ci/check-benchmarks-fresh.py)
on every pull request. Only the release pull request (release-please's
`release-please--*` branch) must pass it: there it runs with `--release` over
everything since the previous `v*` tag, whatever the title. On other pull
requests it runs with `--advisory`: it writes the same summary for pull
requests titled `perf`, and for `feat` pull requests that change a kernel file
from
[`tools/ci/benchmark-kernel-paths.json`](../../tools/ci/benchmark-kernel-paths.json),
but never fails. A missing re-measurement then blocks the release instead of
the change.
Changes to `docs/`, `.github/`, `tools/ci/`, tests, Markdown and a model's
`functional/`, `reference/` and `tools/` directories under `src/models/<model>/`
are never measured; `gufo.benchmarks.CODE_PATHSPEC` defines that list once.
A changed file also has to differ in content:
[`tools/ci/code_content.py`](../../tools/ci/code_content.py) leaves out files whose
only changes are comments, spacing, test registration in CMake, or the test and
documentation fields of a manifest. Files it can't compare count as changed, and
the summary lists the ones it left out.

- **Direct models**: a changed file matches the model's `model.sources` in
  `docs/internal/models/<model>/benchmarks.json`. They must be fresh. A changed
  file under `src/models/<dir>/` that no model claims fails until a
  `benchmarks.json` covers it.
- **Advisory models**: models whose own sources lie in a changed component are
  listed; models that only include one (the include graph of
  `tools/ci/review-risk.py`) are counted.
- **Fresh run**: a `gufo` run new to the model's `benchmarks.json` (a new id,
  or an existing id with a new version or patch-id) whose `patch_id` is the
  pull request's code patch-id, or whose clean `version` is a commit of the
  pull request with no later commit changing measured code. A merge of main
  counts only where a file differs from every parent, so merging main keeps
  the run fresh; a run measured at a merge counts.
- **Fresh model**: its fresh runs, together, hold a result at every measured
  point of its highlights (the headline curves and cells the category profile
  derives, which the website shows) at depths up to 131,072
  (`GATE_MAX_DEPTH`). Deeper canonical depths, up to the model's
  `max_context`, are measured in campaigns and releases, not per pull request.
  A model with none measured needs a result
  of a fresh run in one of
  its profile's required suites (`R` or `R-<variant>`). A fresh run of an
  unrelated suite, such as `loading` alone, does not make the model fresh; the
  summary lists the points still missing. A fresh run on any platform (Strix
  Halo, Gorgon Halo, ...) counts, and the summary names the run's platform.

The **code patch-id** hashes the diff from the merge base to the measured code
with pinned diff options, so user Git config does not change it. model-bench
records it for the working copy it measured, uncommitted and untracked
unignored files included, so a dirty measurement still matches the commit that
later holds the same content; the `version` rule rejects dirty runs. Committing
only the results keeps the run fresh. A rebase keeps the id unless main changed
lines within 3 lines of the pull request's hunks; then re-measure. A rebase
also rewrites the measured commit, so the `version` rule no longer applies
after it; merging main instead keeps a `version` run fresh.

```sh
# The id model-bench records (working copy) and the one the gate computes (HEAD)
python3 tools/ci/check-benchmarks-fresh.py --print-patch-id --base origin/main
python3 tools/ci/check-benchmarks-fresh.py --print-patch-id --base origin/main --head HEAD
# The gate itself
python3 tools/ci/check-benchmarks-fresh.py --base origin/main --head HEAD \
  --title "perf(qwen38_flash_next): faster decode" --labels '[]'
```

Models with a workload spec (`artifacts/bench.json`) re-measure with
`model-bench.py --model <model> run --target gufo`; the others, LLMs without
one included, record results from their own tool with
`model-bench.py --model <model> record --input <file>`. When a change cannot
move a direct model's numbers, add the label `benchmarks-not-affected` and give
the reason in the pull request body. The label does not skip an unreadable
`benchmarks.json` or one without `model.sources`.
