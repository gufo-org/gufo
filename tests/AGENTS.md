# Tests

A source path predicts its test path. `tools/ci/check-source-layout.py`
enforces the mirror.

- A component's tests live in `tests/<layer>/<component>/`, matching
  `src/<layer>/<component>/`: `src/formats/gguf/` is tested in
  `tests/formats/gguf/`, `src/serving/api/` in `tests/serving/api/`.
- Tests of files directly in a layer (`src/cli/program_host.cpp`) live directly
  in `tests/<layer>/`.
- Put a test with the component it exercises, not with the code that drives it.
  An HTTP route test belongs to `serving/api`, even when the server runs it.
- A reference implementation, fake or fixture used by one component's tests
  stays beside them. One shared by several components goes in `support/`;
  data files go in `fixtures/`.
- A model's tests live with the model, in `src/models/<model>/tests/`, so an
  extension stays self-contained; its data files go in
  `src/models/<model>/tests/fixtures/`. Fixtures that functional suites also
  read stay in `tests/fixtures/`.
- Directories that do not mirror `src/`:
  - `families/`: per-family tests.
  - `extensions/`: the extension SDK, discovery and CMake contracts.
  - `functional/`: HTTP API functional and regression suites; see
    [functional/AGENTS.md](functional/AGENTS.md).
  - `tools/`: tests of `tools/` scripts.
  - `support/` and `fixtures/`: shared helpers and data.
- Register a test in CMake with its new path. CTest names and labels do not
  change when a test moves.

## Writing C++ tests

These rules keep suites small, independent and checked against contracts.
`docs/internal/development.md` explains how to register a suite.

- **Use doctest for new suites.** Include `tests/support/doctest.hpp`, write
  each behavior as its own `TEST_CASE`, and register the suite with
  `gufo_add_test(... DISCOVER)`. CTest then runs every case in its own process
  as `<suite>.<case>`. Move an older suite with its own `main()` to doctest
  when you change it.
- **Make every case independent.** A case must pass alone and with the rest of
  its suite, in any order: check with `<suite> --order-by=rand`. Do not rely on
  state an earlier case left behind: caches, registrations, files, globals.
  Compare process-wide counters with their value at the start of the case. A
  case that needs process-wide state no other case may touch first, such as a
  cache without a reset, says so in a comment; CTest still runs it alone,
  and a random-order run excludes it with `--test-case-exclude`.
  Process-wide setup goes in a `gufo::test::Setup`. A check that must hold
  after every case goes in `gufo::test::AfterEachCase`. Flags go through
  `gufo::test::Arguments()`; doctest reads the whole command line, so suite
  flags must not reuse its options (`-v`, `-h`, `-s`, `-e`, `--no-run`, ...).
- **Split by topic before a source gets large.** C++ test sources fall under
  the same 3,000-line ratchet as `src/`, model tests in
  `src/models/<model>/tests/` included (`tools/ci/check-source-layout.py`).
  When a suite grows, add a source named after the topic
  (`<suite>_<topic>_test.cpp`) to the same target. Helpers used by several of
  its sources go in `<suite>_test_support.hpp`. Helpers used by several suites
  go in `tests/support/`. Do not copy a helper from one suite into another.
- **Shared mutable state needs one definition.** A non-const variable in a
  support header must be `inline` with external linkage, outside an anonymous
  namespace, so every source sees the same object. Define a replacement
  `operator new` or `operator delete` in exactly one source.
- **Keep model-specific cases with the model.** A case that needs one model's
  library, dialect or template belongs to that model's tests, not to a core
  suite. Core suites build without any extension.
- **Assert on contracts, not on incidental output.**
  - Check what a caller can observe: results, HTTP statuses and bodies,
    metrics, cache events, files.
  - Match log text only when the log line is the behavior under test, or is a
    documented operator contract with no other observable form.
  - Do not assert the order of calls a fake receives unless that order is the
    contract.
- **Do not use sleeps for synchronization.** Wait on a condition, semaphore or
  probe with a bounded timeout. Use `kTestTimeout` where the suite defines it.
  Proving that something does not happen needs a window: base it on the
  interval being tested, keep it short, and say what it proves in a comment.
- **No side effects inside `assert`.** Do the work first, then assert on its
  result: `const auto sent = Send(...); assert(sent == size);`.
- **Keep goldens small and regenerable.** A golden records what clients see,
  such as frames, statuses or tokens. Its writer is in the tree, behind a
  documented `..._WRITE=1` variable or flag. Regenerate it only for an
  intended behavior change, and list the differences in the PR.
- **Keep every assertion when you move or split cases.** Compare the CTest
  name sets and assertion counts before and after. The only names that may
  change are a converted suite's single entry, which becomes one
  `<suite>.<case>` entry per case.

## Writing Rust tests

Test Rust code in its crate, and test a C++ facade in C++. A C++ test of a
Rust component covers what only C++ can break: the values that cross the
boundary, sizes and layouts, exceptions, callbacks and ownership. It does not
repeat the rules the crate's tests check.

- **Use `gufo-testing`** ([support/rust](support/rust/src/lib.rs)) under
  `[dev-dependencies]` for temporary directories, a loopback HTTP or HTTPS
  server, an HTTP client and goldens. It has no fakes of a crate's own types;
  they stay with that crate. No shipped code may depend on it, which
  `tools/ci/check-rust-workspace.py` checks.
- **Run it under CTest when it replaces a C++ or Python test:** add
  `gufo_add_cargo_test` ([GufoTests.cmake](../cmake/GufoTests.cmake)) with the
  test's old name and labels. Other Rust tests run with `cargo test` alone.
- **Update a golden** with `GUFO_GOLDEN_WRITE=1`. The run writes the file and
  fails; a second run without the variable compares.
- **When a test moves to Rust, show that it still finds bugs.** Plant the same
  small bugs in the product code under the old and the new test, and list in
  the pull request what each of them caught.
