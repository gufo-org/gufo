# Rust components

These rules apply to every Rust component under `src/` (outside `src/models/`
and `src/families/`). Read them before adding or changing a crate.

## Scope

- Use Rust for components with bytes in and values out (parsers, decoders,
  encoders, compilers of user input), for state behind an opaque handle, and
  for the network edge: transport and protocol decoding and encoding. `tokio`,
  `hyper` and `axum` are accepted for the HTTP server. `axum` only routes:
  connections, body reading, limits and timeouts stay in `gufo-http-server`,
  and no `axum` rejection text reaches a client.
- Exception to "the engine stays C++" below: a CPU-only hot path that
  shares no GPU or cache state may move to Rust, with its per-request state
  (including grammar callbacks into C++) staying C++, when
  an A/B shows no end-to-end loss beyond both 5% and 10 ms per request and
  phase on each affected model. Alternate the old and new builds on a
  microbenchmark covering every moved entry point and on those models, and
  report each run in the PR description. A model without available weights
  leaves its A/B inconclusive, not passed: list it. A microbenchmark-only
  regression is acceptable when the end-to-end runs stay within that
  threshold; name its cause and open a follow-up issue.
- Serving services and the launch of their `gufo serve` subcommand may move to
  Rust, one modality at a time, as `src/serving/embed` and
  `src/serving/decision` did: request flow, result checks, metrics, startup
  order and messages. The model runner and a request's inputs and results stay
  C++ and are reached through callbacks. A launch uses `gufo-serve-host`
  (`src/serving/launch/serve_host`) for provider options, server preparation,
  opening the model runner, errors and the load log; extend that crate rather
  than adding a second route to `ServeLaunchContext`. Record the behavior of
  the replaced service and launch on `main` before porting, and compare
  against it.
- Every HTTP route is in Rust, behind one router (`src/serving/api/router`).
  Before moving more of what a route calls to Rust, record its replies on
  `main` first (`http_replies_test`) and keep status codes, headers and their order, bodies,
  event framing, logs, traces and metrics. A handler never blocks an async
  worker: C++ that waits, computes or uses the GPU runs on a blocking thread or
  reports through a callback.
- The engine stays C++: HIP and kernels, model runtimes, the scheduler, the
  extension API types, and the cache's checkpoints, disk store and streaming.
  The cache's bookkeeping and eviction rules are in Rust
  (`src/runtime/cache/prompt_cache`). When an extension API type such as
  `ChatRequest` is the output, Rust builds the C++ value through callbacks and
  the C++ interface stays as it is.
- Refactor tangled engine code that shares GPU or cache state in C++, such as
  `component_text_cache.cpp`, `text_generation_scheduler.cpp`, the rest of `src/runtime/cache/`,
  the model drivers and `json_constraint.cpp`. A C ABI in the middle adds a
  seam without untangling anything.
- Candidates are GitHub issues; comment on one to be assigned. Propose a
  component without an issue in
  [Discussion #864](https://github.com/gufo-org/gufo/discussions/864) before
  starting it. For a large port, agree on the module split in its issue before
  writing code.

## Layout

- Build crates from small modules that are easy to read, review and update.
  Do not port a tangled C++ file one to one into a single large Rust file.
- Keep one crate per component in its layer: `src/protocol/<name>` for wire
  formats, `src/formats/<name>` for byte formats, otherwise beside the code that
  uses it (`src/platform/ffi`, `src/runtime/constraint/json_schema`). Register it in the root
  workspace and link it through `gufo-rust`, directly or through another
  component. Direct dependencies of `gufo-rust` need an `extern crate` in its
  `src/lib.rs`. Add C header directories to its `CMakeLists.txt`.
  `python3 tools/ci/check-rust-workspace.py` checks these registrations; Nix
  derives the Rust check's source directories from the workspace.
- Put the C header in `include/gufo/<name>.h` within the component. Use only C
  types; mirror every `#[repr(C)]` layout and status value.
  `python3 tools/ci/check-rust-abi.py` checks the mirrors and exports. Alias
  `{data, len}` byte ranges to `gufo_ffi::Text`, as
  `pub use gufo_ffi::Text as GufoNameBytes;`.
- Keep OS facilities in `src/platform/os/`, as the root guidance requires.
  Prefer portable Rust std APIs. When std lacks a facility, concentrate OS
  code in one module per facility, with no scattered `cfg` checks; keep
  Windows building.

## C boundary

- Use `#![deny(unsafe_code)]` and
  `#![deny(clippy::undocumented_unsafe_blocks)]` at crate roots. Allow unsafe
  only on exported functions, narrow helpers and ABI tests, with safety
  contracts and comments. Use `#![forbid(unsafe_code)]` without a C boundary.
- Use `gufo_ffi::guard` for every exported function, including destructors.
  It requires unwinding; panic-abort builds fail. Return the internal failure
  value on a panic. Discard partial results and keep handles safe to free.
  Use `gufo_ffi::guard_or` when `None` can only mean that internal failure
  value; the call then takes required inputs with `?`.
- Declare destructors of boxed handles with `gufo_ffi::export_free!`, which
  guards through `free_box`; allocate them with `gufo_ffi::try_box`. Macros
  exported from `gufo_ffi` may emit `#[allow(unsafe_code)]` only around a
  single call to a documented `unsafe fn`: clippy does not check SAFETY
  comments in another crate's macro expansion.
- Use `gufo_ffi::input` and `output` for pointer-length slices. Null is accepted
  only at length zero; callers still guarantee alignment, extent, lifetime
  and aliasing rules for nonempty buffers.
- Return borrowed bytes through a callback valid for the call, write into a
  caller-owned buffer, or return an opaque handle with an explicit `_free`.
  C++ never frees Rust allocations with its own allocator.
- Make C++ callbacks `noexcept`. Use `core::ffi::CallbackFailure` from
  `src/platform/ffi/cpp/rust_callback.hpp`, and call `Rethrow()` after the Rust call.
  `core::ffi::Call<State>(context, fallback, body)` runs a callback body on
  the state behind `context` under its `failure` guard.
- Distinguish rejected client input (400-class) from internal failures
  (500-class: memory exhaustion, caller errors or parser bugs).

## Input and dependencies

- Check caller limits or named constants before allocating. Use `try_reserve`
  for input-sized allocations, and `gufo_ffi::try_box` for handles. Test-only
  helpers, such as the `OneBigBlock` allocator for allocation failure tests,
  live behind gufo-ffi's `testing` feature; enable it only from
  `[dev-dependencies]`. Stream parsers must behave the same one byte
  at a time and avoid rescanning bytes already searched.
- Pin external dependencies exactly (`=x.y.z`), disable default features and
  enable only needed features. Add license text to `licenses/rust.txt`, a row
  to `THIRD_PARTY_NOTICES.md` and the name to `tools/ci/check-dependencies.py`.
- Prefer std-only code when a dependency saves little or changes accepted
  input. Avoid unsafe-heavy dependencies on untrusted input.
- Use released crate versions. Pin a Git revision or an unreleased upstream
  pull request only when there is no alternative.
- For a large dependency tree, such as `tokio`, `hyper` or `axum`, also measure the
  cold Nix build time it adds.

## Ports and verification

- Prove a C++ port against a frozen copy of the replaced C++, with generated
  grids and deterministic mutations. When the C++ is hard to isolate, such
  as a server endpoint, a golden output generated on unmodified `main` also
  works. Explain every difference; fail on unknown ones. Behavior changes
  require `!` in the PR title and a list in its description.
- Once the port ships, replace the frozen copy and comparison loops with
  expected-result tests covering edge cases and documented differences.
  Keep C ABI and caller tests where integration matters.
- Measure affected timing against main with the same toolchain and workload.
- Rust is pinned by `rust-toolchain.toml`. Use no std or language features
  newer than that pin. Run:

```sh
cargo fmt --all --check
cargo clippy --workspace --locked --offline --all-targets -- -D warnings
cargo test --workspace --locked --offline
python3 tools/ci/check-rust-abi.py
nix build .#checks.x86_64-linux.rust
```

The Nix command vendors dependencies and runs the three Cargo checks, the
workspace check and the ABI check. Unit tests use the default test profile,
with debug assertions and overflow checks.
The Windows build checks C++ callers but does not run Rust unit tests.
