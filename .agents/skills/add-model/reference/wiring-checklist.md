# Model & Extension Wiring Checklist

Quick file-by-file map for wiring a new in-tree model (`src/models/<model>/`) or external extension (`examples/extension_template/`).

## 1. Directory layout (`src/models/<model>/`)

```text
src/models/<model>/
├── extension.json          # Manifest: api_version, providers, pinned HF models, options, targets, tests
├── extension.cmake         # CMake targets via gufo_extension_target / gufo_extension_hip_sources
├── <model>_register.cpp    # Unconditional CPU-safe registration + strict GPU-free probe
├── <model>_config.{hpp,cpp}
├── <model>_weights.{hpp,cpp}
├── <model>_engine.{hpp,cpp}
├── <model>_runner.cpp      # Capability runner, sampling defaults, continuation/cache adapter
├── hip/                    # HIP kernels (prefill, decode, attention, vision)
├── npu/                    # Optional XDNA2 NPU path (if --npu supported)
└── tests/                  # CPU probe/text tests (check_pr: true) + GPU oracle/spec/batch/cache tests
```

For an **external extension**, start from `examples/extension_template/` (`extension.json`, `extension.cmake`, `flake.nix`, `docs/BENCHMARKS.md`, `docs/benchmarks.json`), build against the Gufo extension SDK (`gufo extension install`), and link only public targets (`gufo_ext_runtime`, `gufo_ext_core`, `gufo_ext_cache`, `gufo_ext_hip`, and optionally `gufo::qwen_family`).

Always check `origin/main` for the latest `schemas/extension.schema.json`, `schemas/benchmarks.schema.json`, `schemas/benchmark-metrics.json`, and `docs/internal/models/*/benchmarks.json` examples (plus `gufo-org/gufo-extension`'s `schema/extension.schema.json` for registry entries) so newly added optional fields are not missed.

## 2. `extension.json` essentials (stick to `schemas/extension.schema.json`)

- `schema`: `1`, unique `name` (snake_case), `version`, `api_version` (e.g. `">= 0.3.90"`).
- `entry` + unconditional `registration_target` (requires `[]`, builds on CPU-only configs!).
- `platforms`: `["linux", "windows"]` (or subset if platform-gated).
- `providers[]`: unique `id`, `capability` (`text_generation`, `embeddings`, `speech_recognition`, `speech_synthesis`, `image_generation`, `video_generation`, `decision`, `rerank`, `audio_generation`, `frame_postprocess`, `object_generation`), `keys` (e.g. `["gguf:<arch>"]`), `model_ids`, `speculative` (if any), GPU `target`, `entry`, and `serving` (`draft_options`, `voices`, `hardware_queues`, `hip`).
- **`models[]` (required for `gufo model install` / `gufo serve --model <id>`):** declare every served model/variant with `id`, `provider`, `license`, `description`, and `components[]` (`role`, `option`, `install`: `"required"` / `"default"` / `"optional"`, pinned `source: {"hf": "<org>/<repo>", "revision": "<40-hex-sha>"}`, `include`/`exclude` globs, and `entry` for shard 1 of split GGUFs), then run `python3 tools/models/lock.py <extension-dir>` to pin file sizes and SHA-256 digests in `models.lock.json`.
- Optional extension metadata (fill whenever applicable): `packages` (`pkg_config`, `nix`, `windows`), `runtime_libraries`, `install_data`, `licenses`, `kernel_resources`, `production_paths`, `vendored_paths`, `docs` (`title`, `inputs`, `guide`), `tests[]` (`check_pr: true` for fast CPU tests), `test_labels`.
- `targets`: declare EVERY target defined in `extension.cmake` with `requires` (`[]`, `["hip"]`, `["testing"]`, `["hip", "testing"]`) and `role: "test"` on test executables.

## 3. `benchmarks.json` essentials (stick to `schemas/benchmarks.schema.json`)

Ship a complete `gufo-benchmarks/2` file (plus rendered `BENCHMARKS.md`) for **every** in-tree model and external extension (one file per served model and category; omit `model.sources` on external extensions and pass `--extension NAME=VERSION@REVISION` to `model-bench.py`):

- Check `origin/main`'s `docs/internal/models/*/benchmarks.json` and `schemas/benchmarks.schema.json` + `schemas/benchmark-metrics.json` for the latest required and optional fields.
- Populate `model` thoroughly: required `id`, `name`, `category`, `summary`, plus all applicable optional fields — `short`, `class` (key from `benchmark-metrics.json` `classes`), `format`, `max_context`, `drafter`, `default_variant`, `variants`, `platform`, `max_nodes`, `notes`, and any newer schema metadata such as `lab`.
- Measure every suite required by `profiles.<category>.suites` (including `loading`, `memory`, and drafter suites when `model.drafter` is set), keep raw evidence strictly out of Git, and validate with `tools/ci/check-benchmarks.py` (and `tools/registry.py benchmarks` when submitting to `gufo-org/gufo-extension`).

## 4. `extension.cmake` helpers

- `gufo_extension_target(NAME ... SOURCES ... LINK_LIBRARIES ...)` — applies project warnings, sanitizers, and strips `-UNDEBUG` from production libs.
- `gufo_extension_hip_sources(target SOURCES ... OPTIONS ... DEFINITIONS ...)` — attaches `.hip` sources with per-file flags (keep compile flags deterministic for `ccache`).
- `gufo_extension_export(TARGET ... NAME ...)` — only for family/library extensions exporting `gufo::<NAME>`.
- `gufo_extension_vendor(NAME ... SOURCE_DIR ...)` — only when carrying a vendored third-party CMake project.
- Define EVERY target listed in `extension.json`, even when disabled (`requires` not met).

## 5. Files touched for an in-tree model

| File | Purpose |
| --- | --- |
| `src/models/<model>/**` | Model implementation, HIP/NPU kernels, tests, manifest, CMake |
| `extensions.lock` | Add `"<model>"` if included in the shipped lock-mode release |
| `docs/models/<model>.md` | User-facing installation, serving flags, modes, and limits |
| `docs/internal/models/<model>/README.md` | Architecture map, components, and invariants |
| `docs/internal/models/<model>/QUALITY.md` | Oracle commands, KL/L2/WER metrics, and provenance |
| `docs/internal/models/<model>/EXPERIMENTS.md` | Kept and rejected optimization experiments |
| `docs/internal/models/<model>/BENCHMARKS.md` + `benchmarks.json` + `artifacts/bench.json` | Canonical benchmark definition and rendered tables (no raw evidence JSONs!) |
| `tools/ci/review-checks.json` | Reviewer verification checklist entry for `src/models/<model>/` |
| `tests/functional/` fragments | Devlab/functional suite registration (keep heavy weight-backed GPU tests out of fast PR jobs) |
| **Auto-generated** via `python3 tools/ci/generate-infrastructure.py --write` | `cmake/Checks.cmake`, `tools/ci/check-format.py`, `tools/ci/check-docs.py`, `docs/models/README.md`, `tests/functional/devlab.json`, `tests/functional/impact.json` |
| **If core `SURFACE` changed:** `include/gufo/ext/changes/<major>.<minor>/<name>.md` + `python3 tools/ci/check-extension-api.py --write` | Permanent additive/breaking API record + `ext-api` PR label |

## 6. Capability conformance matrix

Ensure real execution evidence covers the suites required for the model's capability (from `docs/internal/extension-conformance.md`):

| Capability | Weight-free contracts | Real execution & quality checks |
| --- | --- | --- |
| **Text generation (LLM/VLM)** | `probe_test`, `text_test`, `text_model_runner_test`, scheduler & HTTP envelope tests | `tests/functional/run.py` (`discovery`, `responses`, `stops`, `conversation`, `batch`, plus `tools`/`forced-choice` if tools, `long-context`/`cache` if continuation); independent teacher-forced logit oracle; greedy spec == AR; `batch_check` (C1..C8); cancellation & device-loss recovery; vision oracle if multimodal |
| **Embeddings** | Embedding API & contract tests | `tests/functional/model_services.py embedding --embedding-suite full` + independent reference for every advertised modality |
| **Reranking** | Rerank API, template & tokenizer fixtures | `/v1/rerank` both wire forms, independent score/rank reference, packed == alone, over-long input, device cancellation |
| **ASR** | Audio & WebSocket contract tests | `tests/functional/model_services.py asr` (WER against reference, formats, SSE, concurrency, cancellation, live `/v1/realtime` if advertised) |
| **TTS** | Voice & stream contract tests | `tests/functional/model_services.py tts` (pinned independent ASR check, audio validity, replay, streaming == buffered, concurrency, cancellation) |
| **Image / Video / Music** | Job/API & replay contract tests | Generation/editing/cancellation, independent quality metrics (L2/cosine/PSNR/audio), memory peak (`peak_resident_bytes`), standard speed benchmark |
| **Decisions** | Decision registry/runner & framing fixtures | `gufo decide` & `/v1/systemone`, multimodal inputs, invalid-input recovery, independent score references |
