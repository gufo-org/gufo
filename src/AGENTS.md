# Source layout

Where code goes and the rules CI enforces. Each top-level directory also has
its own `AGENTS.md`.

## Rules

- **Layers.** Dependencies point down: `cli` → `serving` → `runtime` →
  `platform`; `protocol` and `formats` are leaves any layer may use.
  `tools/ci/layers.json` lists the layers and rules.
- **No upward includes.** A layer never includes a layer above it:
  - `platform` includes only `platform`.
  - `protocol` and `formats` include only each other and `platform`.
  - `runtime` never includes `cli`, `serving`, a model or a family.
  - Only `cli` and `serving` include `src/cli/` or `src/serving/`.
- **Models stay behind the extension API.** Production model code includes
  `<gufo/ext/...>`, never `runtime`, `protocol`, `formats` or `platform`
  headers (`runtime/mem/` is a temporary exception). `cli` and `serving` reach
  models only through `ext::Registry`.
- **No cycles.** Family libraries declare their `depends` and form an acyclic
  graph; they never include `src/models/`.
- **Every directory has a layer.** A new top-level directory under `src/` must
  be added to `layers.json` (or its `unlayered` list).
- **One language per directory.** No directory directly holds both Rust and
  C++ sources.
- **Facades live in their crate.** A Rust crate's C++ facade is in the crate's
  `cpp/` child and includes only its own layer and below. Code that turns a
  crate's results into a higher layer's types is not a facade: it lives in
  that layer and calls the crate's C ABI.
- **One path per concept.** After a move, fix every include; no forwarding
  headers or re-exports at the old path. Only `include/gufo/ext/` forwards.
- **Unique file names.** A new C++ file name must not exist elsewhere under
  `src/`.
- **Tests mirror the tree.** A component's tests live in
  `tests/<layer>/<component>/`, matching `src/<layer>/<component>/`; a model's
  in `src/models/<model>/tests/`. See [tests/AGENTS.md](../tests/AGENTS.md).
- **Reviewed checks.** Every component directory has an entry in
  `tools/ci/review-checks.json`, naming what a reviewer must verify when it
  changes; `tools/ci/review-risk.py` writes them into the PR review guide.
- **File size.** A source outside `src/models/` stays under 3000 lines; a
  file already over it has a cap and must not grow.
- **Rust components.** Each crate is a workspace member linked through
  `gufo-rust`, with a C header that matches its Rust mirrors; see
  [platform/ffi/rust_bundle/AGENTS.md](platform/ffi/rust_bundle/AGENTS.md).
- **Extension surface.** Moving or changing a header in
  `include/gufo/ext/SURFACE` needs the `ext-api` label and a change record.
- **Windows code** lives only in `platform/os/`.

## Where code goes

- Reads or writes a file or byte format (JSON, GGUF, images, audio):
  `formats/<format>/`.
- Parses or writes a wire protocol (HTTP, WebSocket, request bodies):
  `protocol/<crate>/`.
- Engine work that needs no HTTP or model code (sampling, cache, scheduling,
  HIP resources): `runtime/<area>/`.
- Talks to the OS or a device: `platform/<leaf>/`.
- Handles a request or runs a service: `serving/<context>/`.
- Parses a command line: `cli/<command>/`.
- Belongs to one model: `src/models/<model>/`; shared by a family:
  `src/families/<family>/`.
- Not in the serving path (evaluation, comparison helpers): `tooling/`.

## Guidelines

- Choose the layer from what the code must include. If a rule fails, move
  the code to the layer whose types it needs; do not add an exception.
- Name a file after its component and concept (`embedding_service.cpp`, not
  `service.cpp`).
- Keep code that changes together in one directory: a facade beside its
  crate, model kernels beside the model.
- Keep it flat: one directory per component under a layer.

```sh
python3 tools/ci/check-source-layout.py
python3 tools/ci/check-extension-isolation.py --fail-on-layer-rules
python3 tools/ci/check-rust-workspace.py
```
