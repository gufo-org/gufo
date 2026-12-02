# CLI (`src/cli`)

This directory contains the unified `gufo` CLI.

## Philosophy

1. **One Binary**: All user-facing capabilities (`serve`, `prompt`, `chat`, `bench`, `video`, `diagnose`, `probe`) live under the single `gufo` executable.
2. **Subcommands Over Flag Soup**: Model-specific or modality-specific options belong under explicit subcommands (e.g. `gufo serve ... llm ...`, `gufo serve ... video ...`), keeping global options clean and self-documenting.
3. **Declarative Parsing**: Flags and arguments are declared and bound to typed struct fields: with the Rust port of `ArgParser` (`dispatch/src/parser.rs`) for the command lines the dispatcher reads for C++ runners, with `clap` in Rust commands (`gufo eval`), and with `ArgParser` (`src/cli/arg_parser.hpp`) only in `gufo diagnose`. Never parse raw `argv` manually.
4. **CLI Layer vs Engine Core**: Code in `src/cli/` handles argument parsing, terminal output, and daemon lifecycle. Heavy computational work and kernel dispatches belong in `src/models/` and `src/runtime/`.

## Directory Organization

Each top-level command has its own dedicated subdirectory:

```
src/cli/
├── main.cpp              # The C++ command table and extension host for the dispatcher
├── cli_host.cpp          # Registry, provider option and float callbacks, and the typed request conversions (also used by the text command tests)
├── dispatch/             # Rust root dispatcher & global flags (-h, -v, help, `--model`); runs `gufo eval`, `gufo extension` and `gufo model`; reads every command line but `diagnose`'s (`dispatch/src/serve/`, one module per modality; `sampling.rs` and `draft.rs` are shared by `serve llm`, `prompt`, `chat` and `bench`)
├── arg_parser.hpp        # Declarative type-safe argument parser of `gufo diagnose`
├── bench/                # `gufo bench` after parsing (typed `BenchCommandLine`)
├── decide/               # `gufo decide` after parsing (typed `DecideRequest`)
├── diagnose/             # `gufo diagnose` & `gufo probe` (hardware inventory & toolchain probe; probe takes no options)
├── prompt/               # `gufo prompt` & `gufo chat` after parsing (typed `TextCommandLine`)
├── serve/                # `gufo serve` request to `ServeConfig` (serve_request.cpp); src/serving/launch runs the server
├── speak/                # `gufo speak` after parsing (`ext::SpeakOptions`)
├── transcribe/           # `gufo transcribe` after parsing (typed `TranscribeRequest`)
└── video/                # `gufo video` after parsing: preset, validation and generation (`VideoArguments`)
```

## Adding a Command or Flag

- **Adding a Flag**:
  - Add a field to the command's options struct.
  - Register it in the command's Rust module (`dispatch/src/<command>.rs`) with `Parser::add`, carry it in the command's request (`dispatch/include/gufo/cli.h` and its Rust mirror; an unset value keeps the C++ default) and apply it in the C++ conversion (`cli_host.cpp`, or `serve/serve_request.cpp` for `serve`).
  - **Group Organization**: Place the flag in a logical group (e.g. `Model`, `Sampling`, `Hardware`, `Speculative`, `Diagnostics`). If no existing group fits, create a new meaningful group.
  - **Descriptions**: Keep descriptions concise yet explanatory (include defaults and expected value formats).
  - **Partial Implementation Notation**: If a flag is not yet supported for all models/backends, annotate the description with `(TODO: <model>)` (e.g., `(TODO: deepseek)` or `(TODO: qwen)`).
- **Adding a Command**:
  1. Create `src/cli/<command>/<command>.hpp` and `<command>.cpp` in `namespace gufo::cli`.
  2. Implement `Run<Command>` over the command's typed request.
  3. Add a callback to `GufoCliHost` (`dispatch/include/gufo/cli.h` and its Rust mirror), fill it in `src/cli/main.cpp`, and route the command in `dispatch/src/dispatch.rs`. Prefer reading the command line in Rust (`dispatch/src/<command>.rs` over `parser.rs`) and passing a typed request struct to a C++ runner, as every command but `diagnose` does. A command written fully in Rust is a crate that the dispatcher calls directly (`gufo eval` is `src/tooling/eval`).
  4. Add the source files to `CMakeLists.txt` under `add_executable(gufo ...)` and write unit tests in `tests/cli/<command>/`.
