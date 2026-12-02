# CLI (`src/cli`)

This directory contains the unified `gufo` CLI.

## Philosophy

1. **One Binary**: All user-facing capabilities (`serve`, `prompt`, `chat`, `bench`, `video`, `diagnose`, `probe`) live under the single `gufo` executable.
2. **Subcommands Over Flag Soup**: Model-specific or modality-specific options belong under explicit subcommands (e.g. `gufo serve ... llm ...`, `gufo serve ... video ...`), keeping global options clean and self-documenting.
3. **Declarative Parsing**: Flags and arguments are declared and bound to typed struct fields: with `ArgParser` (`src/cli/arg_parser.hpp`) in C++ commands and with `clap` in Rust commands. Never parse raw `argv` manually.
4. **CLI Layer vs Engine Core**: Code in `src/cli/` handles argument parsing, terminal output, and daemon lifecycle. Heavy computational work and kernel dispatches belong in `src/models/` and `src/runtime/`.

## Directory Organization

Each top-level command has its own dedicated subdirectory:

```
src/cli/
├── main.cpp              # The C++ command table and extension host for the dispatcher
├── dispatch/             # Rust root dispatcher & global flags (-h, -v, help, `--model`); runs `gufo eval`, `gufo extension` and `gufo model`
├── arg_parser.hpp        # Declarative type-safe argument parser for the C++ commands
├── bench/                # `gufo bench` (model throughput benchmarks)
├── diagnose/             # `gufo diagnose` & `gufo probe` (hardware inventory & toolchain probe)
├── prompt/               # `gufo prompt` & `gufo chat` (text generation CLI & REPL)
├── serve/                # `gufo serve` options and help; src/serving/launch runs the server
└── video/                # `gufo video` (MiniMax H3 text-to-video generator CLI)
```

## Adding a Command or Flag

- **Adding a Flag**:
  - Add a field to the command's options struct.
  - Bind it in the command's `ArgParser` definition using `parser.AddOption(...)` or `parser.AddFlag(...)`.
  - **Group Organization**: Place the flag in a logical group (e.g. `Model`, `Sampling`, `Hardware`, `Speculative`, `Diagnostics`). If no existing group fits, create a new meaningful group.
  - **Descriptions**: Keep descriptions concise yet explanatory (include defaults and expected value formats).
  - **Partial Implementation Notation**: If a flag is not yet supported for all models/backends, annotate the description with `(TODO: <model>)` (e.g., `(TODO: deepseek)` or `(TODO: qwen)`).
- **Adding a Command**:
  1. Create `src/cli/<command>/<command>.hpp` and `<command>.cpp` in `namespace gufo::cli`.
  2. Implement `Run<Command>(std::span<const char* const> args)`.
  3. Add a callback to `GufoCliHost` (`dispatch/include/gufo/cli.h` and its Rust mirror), fill it in `src/cli/main.cpp`, and route the command in `dispatch/src/dispatch.rs`. A command written in Rust is a crate that the dispatcher calls directly (`gufo eval` is `src/tooling/eval`).
  4. Add the source files to `CMakeLists.txt` under `add_executable(gufo ...)` and write unit tests in `tests/cli/<command>/`.
