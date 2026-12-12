# Rust ports and crates

This covers Rust crates and C++-to-Rust ports through the FFI bundle. Read
`src/platform/ffi/rust_bundle/AGENTS.md` first. A port must keep the C++
behavior, including its error statuses, unless the title says `!` and the
description lists each difference.

## Check in the diff

- **Allocation on client data.** `clone()`, `format!`, `to_vec`, `push` and
  `HashSet::insert` on input-sized data must be fallible (`try_reserve`), so
  memory exhaustion returns `NO_MEMORY` instead of aborting the server.
  #1380 had about ten such sites.
- **Move, don't clone.** Values move out of the tree instead of cloning tens of
  MB (#1379).
- **Status mapping.**
  - A broken parser contract (bad UTF-8, an unmatched end) maps to
    `Internal`, never `NoMemory` (#1379).
  - A new status either maps back to the old HTTP code or takes `!` (#1380).
- **C ABI.** Enums that cross it need named header constants mirrored in Rust,
  C++ `static_assert`s and exhaustive switches. `check-rust-abi.py` must pass
  (#1380).
- **Panics.** A panic inside a handle leaves it refusing further input: set the
  done flag before the call and clear it only on success (#1381). Guard every
  FFI entry point and callback against panics and C++ exceptions.
- **Old defaults.** List what the C++ got for free:
  - Rust threads get a 2 MiB stack, against glibc's 8 MiB.
  - A C++ exception crossing a `noexcept` bridge aborts the process.
  - Destructors ran in a particular order (#1598).
- **Equivalence.** Ported edge cases keep the old semantics. Narrow any
  "explained difference" filter in the differential test to its stated cause.
  Decide explicitly whether an inherited blowup is fixed or documented (#1381,
  #1387).
- **Dependencies.** Pin exactly. When a mature crate exists, justify
  hand-written code with numbers. #1118 kept its own resampler after rubato
  measured 16 dB or more worse and added 8 crates.
- **Surface.** Do not add a parallel public API next to the C++ one (#1118).
  Delete the replaced C++ and its duplicated tests in the same PR, or open a
  follow-up issue.
- **Sandbox.** Tests do not spawn tools that the Nix `check-rust` sandbox lacks,
  such as `git` (#1741).
- **Hot path.** Inference hot paths stay in C++ unless the port adds no
  latency.

## Evidence

- Run the Rust gates:

  ```sh
  cargo fmt --all --check
  cargo clippy --workspace --locked --offline --all-targets -- -D warnings
  cargo test --workspace --locked --offline
  python3 tools/ci/check-rust-abi.py
  python3 tools/ci/check-rust-workspace.py
  ```

  Then build `nix build .#checks.x86_64-linux.rust` (#1598, #1741).
- **Differential run** against a frozen C++ copy or a golden from main, with
  the case count and 0 unexplained differences. #1380 ran 63k cases plus about
  2M duplicate-key mutations. #1387 ran 557k comparisons.
- **Allocation-failure test** with the `OneBigBlock` allocator (`no_memory.rs`)
  for large client fields (#1380).
- **Speed A/B** on matched builds with the shipped Rust profile (not
  `checked`), every run listed.
  - Include long inputs, not only short ones. #1381 withdrew a p99 claim made
    on short inputs.
  - A port that is slower than the C++ is optimized until it matches. #1398
    went from +7% to +0.85%.
- **CI time.** Report what the PR adds to `nix flake check`. Split a slow
  corpus test into one CTest per fixture (#1381: 5.7 s to 1.7 s).

## Common rejections

- A hidden status change without `!` (#1380).
- Allocations that abort on input-sized data (#1379, #1380).
- Cost claims measured only on short inputs (#1381).
- Parallel public APIs (#1118).
- Ports that add code without removing the C++ they replace.
