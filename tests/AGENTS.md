# Tests

A source path predicts its test path. `tools/ci/check-source-layout.py`
enforces the mirror.

- A component's tests live in `tests/<layer>/<component>/`, matching
  `src/<layer>/<component>/`: `src/formats/gguf/` is tested in
  `tests/formats/gguf/`, `src/serving/api/` in `tests/serving/api/`.
- Tests of files directly in a layer (`src/cli/main.cpp`) live directly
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
