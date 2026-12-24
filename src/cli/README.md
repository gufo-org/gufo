# CLI (`src/cli`)

This directory contains the unified `gufo` CLI.

## Philosophy

1. **One Binary**: All user-facing capabilities (`serve`, `prompt`, `chat`, `bench`, `video`, `diagnose`, `probe`) live under the single `gufo` executable.
2. **Subcommands Over Flag Soup**: Model-specific or modality-specific options belong under explicit subcommands (e.g. `gufo serve ... llm ...`, `gufo serve ... video ...`), keeping global options clean and self-documenting.
3. **Declarative Parsing**: Every command line is parsed with `clap`: commands register their flags with `Parser::add` (`dispatch/src/parser.rs`, a thin layer over a clap `Command` that also takes the options providers declare at run time), `gufo eval`, `gufo extension` and `gufo model` build their clap commands directly. Help and usage errors are clap's; a usage error exits 2. Values are bound to typed request fields.
4. **CLI Layer vs Engine Core**: Code in `src/cli/` handles argument parsing, terminal output, and daemon lifecycle. Heavy computational work and kernel dispatches belong in `src/models/` and `src/runtime/`.

## Directory Organization

Each top-level command has its own dedicated subdirectory:

```
src/cli/
├── program_host.cpp      # Extension host and callback table for the Rust `main` and dispatcher
├── cli_host.cpp          # Registry, provider option and float callbacks, and typed request conversions
├── dispatch/             # Rust dispatcher, parsers and Rust command implementations; C translation shims live in dispatch/cpp
│   ├── src/banner.rs     # startup banner rendering and locale handling
│   ├── src/decide.rs     # decide input, validation and request execution
│   ├── src/diagnose.rs   # diagnose validation, output and exit codes
│   ├── src/extensions.rs # the extensions `gufo --version` and `gufo diagnose` list
│   ├── src/machine.rs    # diagnose checks and report
│   ├── src/probe.rs      # probe report and GUFO_REQUIRE_* policy
│   ├── src/speak.rs      # speak validation and provider selection
│   ├── src/text_run.rs   # prompt and chat: checks, choice of driver or runner, conversation
│   └── src/bench_run.rs  # bench on the shared runner: prompts, runs and table
├── diagnose/             # C++ measurements and benchmarks behind `gufo diagnose`
├── serve/                # serve request to `ServeConfig` translation shim; src/serving/launch runs the server
├── text/                 # model side of `gufo prompt`, `gufo chat` and `gufo bench`
├── transcribe/           # model side of `gufo transcribe`
└── video/                # remaining C++ `gufo video` implementation
```

## Adding a Command or Flag

- **Adding a Flag**:
  - Add a field to the command's options struct.
  - Register it in the command's Rust module (`dispatch/src/<command>.rs`) with `Parser::add`, carry it in the command's request (`dispatch/include/gufo/cli.h` and its Rust mirror; an unset value keeps the engine default) and apply it in the engine shim or `cli_host.cpp` conversion.
  - **Group Organization**: Place the flag in a logical group (e.g. `Model`, `Sampling`, `Hardware`, `Speculative`, `Diagnostics`). If no existing group fits, create a new meaningful group.
  - **Descriptions**: Keep descriptions concise yet explanatory (include defaults and expected value formats).
  - **Partial Implementation Notation**: If a flag is not yet supported for all models/backends, annotate the description with `(TODO: <model>)` (e.g., `(TODO: deepseek)` or `(TODO: qwen)`).
- **Adding a Command**:
  1. Add a Rust module under `dispatch/src/`; keep engine-specific work behind an opaque C ABI in `dispatch/cpp/`.
  2. Implement parsing, validation, output and exit policy in Rust, calling only the engine operations through the C ABI.
  3. Add the C ABI declarations to `GufoCliHost`, fill them in `src/cli/program_host.cpp` or a shim, and route the command in `dispatch/src/dispatch.rs`.
  4. Register any shim in `CMakeLists.txt` and write unit/parity tests in `tests/cli/<command>/`.
