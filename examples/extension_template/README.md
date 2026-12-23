# Gufo Extension Template

This repository template provides the blueprint for authoring an out-of-tree model extension for Gufo.
Start with the [extension author guide](../../docs/writing-extensions.md), including the
LFM3 example and ongoing maintenance workflow.

## Overview

Gufo uses build-time source extensions. An out-of-tree extension provides:
1. **Metadata Manifest (`extension.json`)**: Declares model identity, version, capabilities, supported platforms, dependency constraints, artifact keys, options, and entry symbols.
2. **Build Manifest (`extension.cmake`)**: Configures CMake targets via `gufo_extension_target(...)` and links against the public extension runtime (`gufo_ext_runtime`).
3. **Source Implementation (`src/...`)**: Implements extension registration and capability providers using only public headers under `<gufo/ext/...>`.

## Directory Structure

```text
extension_template/
├── README.md             # This document
├── LICENSE               # Preserve the source license
├── flake.nix             # Pinned Gufo package with this external source
├── flake.lock            # Pinned transitive inputs
├── extension.json        # Extension metadata manifest
├── extension.cmake       # Gufo build manifest
├── .github/workflows/
│   └── check.yml         # Checks docs/benchmarks.json the way the registry does
├── docs/
│   ├── BENCHMARKS.md     # Benchmark tables, rendered from benchmarks.json
│   ├── QUALITY.md        # Correctness evidence and known gaps
│   └── artifacts/
│       └── bench.json    # What model-bench measures
└── src/
    └── template_model.cpp # Extension registration entrypoint
```

The template registers metadata only. Implement an actual capability runner and
independent model tests before claiming inference support or conformance.
Community and niche models stay out-of-tree until promotion; see
[distribution/support policy](../../docs/internal/extension-distribution.md) and
[capability conformance](../../docs/internal/extension-conformance.md).

## Include Boundary Policy

Out-of-tree extensions are strictly checked at CMake configure time:
- Extensions may only include their own directories and Gufo's public headers under `<gufo/ext/...>`.
- Repository-root and private `src/` include directories are rejected. The runtime publishes only the forwarded headers listed in `include/gufo/ext/SURFACE` through a separate build include tree.
- Validation covers target, source, dependency and inherited language/configuration settings. `BUILD_INTERFACE`, `LINK_ONLY` and simple configuration/language/platform conditions are inspected recursively; other generator expressions are rejected when they cannot be validated.
- Build manifests are trusted CMake code. These checks enforce the source API contract; they are not a security sandbox for untrusted manifests.
- External extensions cannot link private internal libraries (`gufo_core`, `gufo_serving`, etc.); they link against `gufo_ext_runtime`.

## Building with Gufo

### Using CMake

Pass the path to one or more external extension directories via `GUFO_EXTENSION_DIRS`:

```sh
cmake -B build -DGUFO_EXTENSION_DIRS=/path/to/extension_template
cmake --build build --target gufo
```

### Vendored projects

Add a third-party CMake project your extension carries, such as ggml, with
`gufo_extension_vendor` instead of `add_subdirectory`, then link its targets by
their own names:

```cmake
set(GGML_HIP ON)  # the project's options, as plain variables, before the call
gufo_extension_vendor(NAME ggml SOURCE_DIR third_party/ggml)
gufo_extension_target(NAME my_model SOURCES src/engine.cpp LINK_LIBRARIES gufo_ext_runtime ggml)
```

CMake target names are global and extensions built into one Gufo share one
symbol namespace, so two extensions that vendor `ggml` share one copy. That
works only when the copies are identical: the same files, and the same
variables set before the call. Otherwise configure fails and names what
differs; install one of the extensions on its own as a module instead.

### Using Nix

Copy this template into an independent repository and run `nix build`. Its
`flake.nix` and `flake.lock` pin Gufo and the toolchain inputs; update that pin
intentionally after conformance checks. In another package expression:

```nix
gufo.override {
  extensions = [
    /path/to/extension_template
    # or a remote flake / fetchFromGitHub derivation:
    # (pkgs.fetchFromGitHub { owner = "..."; repo = "..."; rev = "..."; hash = "..."; })
  ];
}
```

The serving helper reads the overridden package's manifests automatically; see
[Nix serving from extension metadata](../../docs/internal/nix-serving.md)
for provider validation, draft paths, voices and lock selection.

## Publish to the registry

`gufo extension install` lists the releases of the
[extension registry](https://github.com/gufo-org/gufo-extension). Its CI
rejects a release unless:

- `extension.json` at the release commit has the `version`, `api_version` and
  `platforms` the entry lists, and the tree matches the entry's `digest`;
- the entry's `base_model`, `quantization`, `drafting` and `image_input`
  describe what the release serves, and `drafting` lists every `speculative`
  method a provider declares;
- the release lists a `benchmarks.json` that gufo's validator accepts, measured
  by Gufo serving this extension on a `gfx1151` host.

Measure from a gufo checkout. `docs/artifacts/bench.json` describes the
tables; change its points, model id and labels to match your model. A decision
model starts from gufo's
[`tools/gufo/model_bench/decision/bench.json`](../../tools/gufo/model_bench/decision/bench.json)
instead:

```sh
python3 tools/bench/model-bench.py --model template-model \
  --bench-dir /path/to/extension/docs --weights /path/to/weights \
  --gufo result/bin/gufo \
  --extension template_model=0.1.0@<40-character commit> run --target gufo \
  --drop-caches "python3 tools/bench/bench-model.py evict /path/to/weights/*"
python3 tools/bench/model-bench.py --model template-model \
  --bench-dir /path/to/extension/docs render
```

The first run creates `docs/benchmarks.json`; fill in its `model` fields (name,
class, summary, format) and leave out `model.sources`. The measured commit may
differ from the release only in Markdown files, the benchmarks files, the
`artifacts/bench.json` and `samples/` beside them, and the `version` of
`extension.json`, so you can commit the results after measuring. Before
tagging, run the check `check.yml` runs on every push:

```sh
python3 /path/to/gufo-extension/tools/registry.py benchmarks \
  docs/benchmarks.json template_model 0.1.0
```

Then follow the registry README to compute the digest, add the entry and open
the pull request.

## Windows Packaging (ZIP Recipe)

Third-party Windows extension distributions package:
1. `extension.json` and `extension.cmake` at the root of the archive.
2. Source files and headers under `src/` and `include/`.
3. `THIRD_PARTY_NOTICES.md` or `LICENSE`.
4. Precompiled dependencies (if using vcpkg or prebuilt binaries).

This is a source ZIP. For an executable ZIP, follow the dependency, installation,
runtime closure and fresh-extraction checks in the distribution guide above.
To package the source ZIP from PowerShell:
```powershell
Compress-Archive -Path extension.json, extension.cmake, src, docs, README.md, LICENSE, flake.nix, flake.lock -DestinationPath template_extension-windows.zip
```
