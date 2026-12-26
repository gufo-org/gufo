# CLI (`src/cli`)

This directory contains the unified `gufo` CLI.

## Philosophy

1. **One Binary**: All user-facing capabilities (`serve`, `prompt`, `chat`, `bench`, `video`, `diagnose`, `probe`) live under the single `gufo` executable.
2. **Subcommands Over Flag Soup**: Model-specific or modality-specific options belong under explicit subcommands (e.g. `gufo serve ... llm ...`, `gufo serve ... video ...`), keeping global options clean and self-documenting.
3. **Declarative Parsing**: Every command line is parsed with `clap`: commands register their flags with `Parser::add` (`src/options/parser.rs`, a thin layer over a clap `Command` that also takes the options providers declare at run time), `gufo eval`, `gufo extension` and `gufo model` build their clap commands directly. Help and usage errors are clap's; a usage error exits 2. Values are bound to typed request fields.
4. **CLI Layer vs Engine Core**: Code in `src/cli/` handles argument parsing, terminal output, and daemon lifecycle. Heavy computational work and kernel dispatches belong in `src/models/` and `src/runtime/`.

## Directory Organization

The dispatcher and every command are Rust, in one crate. What they need from C++ (extensions, models, ROCm) is behind one bridge, `src/serving/program/model/`, over the callback tables of `gufo/program_model.h` and, for `prompt`, `chat` and `bench`, `gufo/cli.h`:

```
src/cli/
├── Cargo.toml            # the `gufo-cli` crate
├── main/                 # the `gufo-main` crate: only the program's `main`, which
│                         # C++ test programs with their own `main` must not pull in
└── src/
    ├── lib.rs            # the modules and the crate's public functions
    ├── program.rs        # start of the program: arguments, host
    ├── dispatch.rs       # `--model` resolution and the choice of command
    ├── help.rs, banner.rs  # top-level help, startup banner and locale handling
    ├── args.rs, capability.rs, clock.rs  # small helpers
    ├── text/             # prompt and chat: command line, checks, conversation, engine
    ├── bench/            # bench: command line, runs and table
    ├── serve/            # serve: one file per service
    ├── transcribe/       # transcribe: command line, run, host model
    ├── video/            # video: command line, host model, report files
    ├── diagnose/         # diagnose and probe: machine, extensions, benchmarks
    ├── speak.rs, decide.rs
    ├── options/          # the parser and the option groups commands share
    └── host/             # the C interface to the host program
```

## Adding a Command or Flag

- **Adding a Flag**:
  - Add a field to the command's options struct.
  - Register it in the command's Rust module (`src/<command>/` or `src/<command>.rs`) with `Parser::add`, carry it in the command's request (`gufo/program_model.h`, or `gufo/cli.h` for text, and its Rust mirror; an unset value keeps the engine default) and apply it in the conversion of `src/serving/program/model/cpp/`.
  - **Group Organization**: Place the flag in a logical group (e.g. `Model`, `Sampling`, `Hardware`, `Speculative`, `Diagnostics`). If no existing group fits, create a new meaningful group.
  - **Descriptions**: Keep descriptions concise yet explanatory (include defaults and expected value formats).
  - **Partial Implementation Notation**: If a flag is not yet supported for all models/backends, annotate the description with `(TODO: <model>)` (e.g., `(TODO: deepseek)` or `(TODO: qwen)`).
- **Adding a Command**:
  1. Add a Rust module under `src/`; keep engine-specific work behind the C ABI of `src/serving/program/model/cpp/`.
  2. Implement parsing, validation, output and exit policy in Rust, calling only the engine operations through the C ABI.
  3. Add the C ABI declarations to `GufoProgramModel`, fill them in `src/serving/program/model/cpp/`, and route the command in `src/dispatch.rs`.
  4. Register a new C++ file in `CMakeLists.txt` and write tests in the crate and in `tests/cli/src/<command>/`.
