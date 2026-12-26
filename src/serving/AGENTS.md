# Serving

`src/serving/` is the application layer between the HTTP and CLI front ends and
the engine: request handling, per-capability services and the text generation
pipeline. The `gufo serve` command line (its options, help and subcommands) is
Rust in `src/cli/dispatch/src/serve/`; `src/serving/program/model/cpp/serve_request.cpp` turns
what it parsed into the `ServeConfig` that `launch/` runs.

## Contexts

| Directory | Holds |
| --- | --- |
| `api/` | `router/` has the HTTP routes (Rust): OpenAI-compatible chat and Responses, embeddings, rerank, image, video, audio, sdapi, WebSockets. `ApiHost` is their C++ side, the served models behind the callbacks of `router/include/gufo/api.h`. `router/src/serve.rs` runs a loaded model's server: listener, signals, a lost device and the exit status; `server_process` gives it the signals, clock and log of the process |
| `text/` | Text generation scheduler: queues, limits, request states, output and the worker thread are the `gufo-text-scheduler` crate (`text/scheduler/`), whose C++ side in `cpp/` runs one unit of model work per call. The `gufo-text-backend` crate (`text/backend/`) takes a request of a route or a text command through the scheduler to its result, its errors, usage and log line; `TextModel` (`text/model/cpp/`) is the loaded model behind its `gufo/text_model.h`: facts, prompts, lanes and the TP=2 pair. Model runner, component text cache, sampling, logprob, stop-sequence and response-format plumbing, speculative draft settings, the chat request decoder over the `chat_request` C ABI, and the `generation_parse` crate with its facade in `text/generation_parse/cpp/`. The `gufo-model-record` crate (`text/model_record/`) is the record of the served model: names, path, version, context size and request defaults, which `TextModel` replaces as a whole with each change and the Rust routes read. The `gufo-text-launch` crate (`text/launch/`) checks the options of `gufo serve llm` and orders its launch; its C++ side in `cpp/` loads the model, answers on the port meanwhile and runs a TP=2 rank. The `gufo-tp-pair` crate (`text/tp_pair/`) is the pairing, transport choice, TCP link, control channel, response broker and bulk connection of a TP=2 pair, behind `tp_link`, `tp_control`, `tp_bulk` and `tp_serve` |
| `audio/` | ASR and TTS services, voice activity, voice and audio WebSockets, audio buffers |
| `vision/` | The `gufo-image-service` crate (`vision/image_service/`): the image service both image APIs share and its launch. Its C++ side in `cpp/` selects and owns the model runner and keeps the images. The `gufo-video-jobs` crate (`vision/video_jobs/`): the MiniMax H3 job queue and storage and the video launch, with its C++ side in `cpp/` |
| `embed/` | The `gufo-embed` crate: the embedding and rerank services, their metrics and their launch. The serve command owns the service it starts. `embed/cpp/` opens the model runners |
| `media/` | The `gufo-media-service` crate (`media/media_service/`): the experimental media service (`audio_generation`, `frame_postprocess`, `object_generation`) with its capability-neutral job store, FFmpeg calls, the steps around a runner, and its launch. The serve command owns the service it starts. `media/media_service/cpp/` opens and calls the model runner and runs the processes; its routes are `api/router/src/media.rs` |
| `decision/` | The `gufo-decision` crate: the decision service, which gives requests their turns over the one loaded model, and its launch. The serve and decide commands own their service. `decision/cpp/` opens the model runner |
| `launch/` | `gufo serve` after parsing: `LoadedServer` dispatches a `ServeConfig` to its modality's launcher, which loads the model, and hands the command its routes (`ServeLaunchContext::Served`); `PrepareServeProcess` and `serve_process` hold the process handlers and the model load log. Each modality's launcher and configuration live with its context (`text/launch/cpp/text_serve_launch`, `audio/speech_serve_launch`, `vision/image_service/cpp/image_serve_launch`, `vision/video_jobs/cpp/video_model`, `media/media_service/cpp/media_serve_launch`) and are compiled into `gufo_serve_launch`. `launch/model_serve_launch` runs the launches whose service the Rust command owns (embedding, rerank, decision, media, image, video): it opens the model, and drops the service before the model unloads. A launcher written in Rust reaches the launch context through the `gufo-serve-host` crate (`launch/serve_host/`) |
| `peers/` | The `gufo-peers` crate: the bus on which the servers of one user tell each other their model, state and memory, for the log and `gufo diagnose` only. `bus.rs` has the host and its takeover, `message.rs` the protocol, `fit.rs` the warning before a load that does not fit; the dispatcher names the server, `serve_host` announces it when its load starts, `api/router/src/serve.rs` reports ready and stopping. Linux only |
| `program/model/` | The one bridge from the commands (`src/cli/dispatch`, Rust) to C++: the callback tables of `gufo/program_model.h` and `gufo/cli.h` (the host, and the text commands), whose Rust mirror is the `gufo-program-model` crate. In `cpp/`, `program_host.cpp` fills the tables and one file per command opens models or measures the machine. Parsing, checks and messages stay in Rust |
| `metrics/` | The `gufo-metrics` crate and its C++ facade (`metrics/cpp/`) |

Name a new file after its context and concept (`image_service.cpp`, not
`service.cpp`); `tools/ci/check-source-layout.py` rejects a C++ file name
already used elsewhere under `src/`.

## Boundaries

`tools/ci/layers.json` defines the `serving` layer; CTest
`extension_layer_rules_gate` enforces it:

- Serving reaches models only through `ext::Registry` and the neutral
  extension interfaces, never by including `src/models/` or `src/families/`
  model code.
- Nothing below serving (`src/runtime/`, `src/protocol/`, `src/formats/`, `src/platform/`, `src/ext/`,
  models, families, the public extension API) includes `src/serving/`.
- Wire formats stop at the Rust request and response crates (`src/protocol/*_request`,
  `src/protocol/chat_response`, `src/protocol/http_server`); handlers here receive
  parsed C++ values.
- `api/router` is the HTTP router (Rust) and holds every route; a path without
  one answers 404. What a route needs from C++ is a callback that
  `api/api_host.cpp` fills in; see `src/platform/ffi/rust_bundle/AGENTS.md`.
- The embedding, rerank, decision, image, video and media routes use their Rust
  services directly. `api/model_service_host` gives the router those services
  and holds no request rules. The text routes use `gufo-text-backend`. Tests
  call a route without a server through `tests/serving/api/route_answer.hpp`.
- `gufo/text_backend_testing.h` and `gufo/text_scheduler_testing.h` are for
  C++ tests only: their functions exist only with the `test-interface` feature
  of `gufo-rust`, which CMake enables with `BUILD_TESTING`. `gufo_test_text`
  (`tests/support/text/`) wraps them in the classes that the tests use.

## Build and test

`gufo_serving` (text pipeline), `gufo_http` (handlers and services) and
`gufo_serve_launch` (`launch/` plus each context's `*_serve_launch.cpp`) are the
CMake targets; `CMakeLists.txt` lists their sources.

```sh
cmake --preset cpu-test
cmake --build --preset cpu-test --target gufo http_server_test text_generation_scheduler_test component_text_cache_test
ctest --preset cpu-test -R '^(http_server_test|text_generation_scheduler_test|component_text_cache_test|extension_layer_rules_gate)([.].+)?$' --output-on-failure
```

Tests for serving code are under `tests/serving/<context>/`, matching the
source directory.
