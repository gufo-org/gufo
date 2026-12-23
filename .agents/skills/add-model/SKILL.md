---
name: add-model
description: Add a new native model or model variant to Gufo (in-tree under src/models/<model>/ or as an external extension) across LLMs, VLMs, embeddings, rerankers, ASR, TTS, image, video, or music — covering extension isolation, strict GPU-free probes, independent numerical oracles, serving/invariance contracts, roofline + optimization handoff, infrastructure generation, and conformance gates.
metadata:
  origin: gufo
---

# Add a model or model variant to Gufo

Read [src/AGENTS.md](../../../src/AGENTS.md), [docs/internal/extension-build.md](../../../docs/internal/extension-build.md), and [docs/internal/extension-conformance.md](../../../docs/internal/extension-conformance.md) before scaffolding code. For exact file-by-file wiring, load [reference/wiring-checklist.md](reference/wiring-checklist.md).

## Guiding principles

1. **Dedicated folder per model; never degrade siblings.** Put every distinct model in its own directory (`src/models/<model>/` for in-tree core models, or a standalone extension repo based on `examples/extension_template/`). Never fold a separate model into another model's engine folder or regress an existing model's speed, memory, or numerics. Extract a shared family library (`src/families/<family>/`) only once two real models prove shared structure.
2. **Strict extension boundary.** Production model code includes `<gufo/ext/...>` only — never `src/runtime/`, `src/protocol/`, `src/formats/`, or `src/platform/` internals. `cli` and `serving` reach models solely through `ext::Registry`.
3. **One default, no extra knobs.** Avoid adding CLI flags for model quirks; prefer automatic detection and safe defaults.
4. **Independent oracles and real execution proofs.** Stubs, metadata-only builds, or two Gufo paths agreeing do not prove correctness. Every model needs independent numerical references, upstream-exact prompt/tool framing, and non-vacuous tests.

## 1. Scope decision and artifact inspection

1. **In-tree vs external extension:** Core (`extensions.lock`) ships a curated set of top models per class; other models live in external extension repositories built via `examples/extension_template/` and distributed through the extension registry.
2. **Inspect the real checkpoint first (never guess from another model):**
   - Inspect all GGUF/safetensors metadata, tensor names, shapes, and quantization types (including split shards and built-in `nextn`/MTP or vision `mmproj` sidecars).
   - Check the upstream architecture code and Jinja/chat/tool/reasoning specification (`eos` tokens, thinking-on/off behavior, tool-call syntax, forced/named/parallel calls, `json_schema` member-order constraints).
   - **Always wire pinned weight sources so `gufo model` works out of the box:** Populate `extension.json`'s `models[]` array for every served model/variant with exact Hugging Face repository + 40-hex commit revision (`source.hf` + `source.revision`), `include`/`exclude` globs, `entry` (shard 1 for split GGUFs), `license`, and `description` — for both in-tree models AND external extensions — then run `python3 tools/models/lock.py <extension-dir>` to generate `models.lock.json` (`gufo model` installs only locked files). Verify `gufo model list`, `gufo model install <id>`, and `gufo serve ... --model <id>` work directly. Reuse local weights under `GUFO_MODELS_DIR` rather than re-downloading.
3. **Check whether core API changes are needed:**
   - If the model requires a new GGML format, grammar flag, or core header change touching `include/gufo/ext/SURFACE`, add it cleanly in core, add one immutable Markdown record under `include/gufo/ext/changes/<major>.<minor>/`, run `python3 tools/ci/check-extension-api.py --write`, and add the `ext-api` PR label.
4. **Run early roofline & memory sizing:**
   - Run [the roofline skill](../roofline/SKILL.md) (`scripts/roofline.py`) on the weights to establish hardware ceilings, active bytes/token, and expected memory footprint (weights + KV + scratch at native context and `--sessions 8`) before designing kernels.

## 2. Scaffold manifest, registration, and strict probe

See [reference/wiring-checklist.md](reference/wiring-checklist.md) for exact schemas and helper macros.

1. Create `extension.json`, `extension.cmake` (using `gufo_extension_target` and `gufo_extension_hip_sources`), and registration entry (`<model>_register` + provider `<model>_provider_register`).
2. **Stick closely to the latest schemas (including optional metadata fields):**
   - Inspect the latest `schemas/extension.schema.json`, `schemas/benchmarks.schema.json`, and `schemas/benchmark-metrics.json` on `origin/main` (and `gufo-org/gufo-extension`'s `schema/extension.schema.json` when publishing an external extension).
   - Populate not only required fields, but also all applicable optional metadata fields — e.g. `license`, `description`, `serving` (`draft_options`, `voices`, `hardware_queues`, `hip`), `licenses`, `packages`, `runtime_libraries`, `install_data`, and `docs` in `extension.json`; `short`, `class`, `format`, `max_context`, `drafter`, `default_variant`, `variants`, `platform`, `max_nodes`, and any current schema metadata such as `lab` in `benchmarks.json`; and `base_model`, `variant_of`, `quantization`, `drafting`, `image_input`, `benchmarks`, and `notes` in external registry entries.
3. **Collision gate hygiene:** Ensure provider IDs, model IDs, artifact keys, option names, C++ file names (unique across all of `src/`), and entry symbols do not collide with existing extensions.
4. **Write a strict GPU-free probe:**
   - The probe must accept *only* artifacts the loader can actually run (validating architecture, required tensors, quant formats, and shapes), reject unsupported inputs cleanly, and **never touch the GPU**.
   - CPU-only builds must register provider metadata cleanly (`available=false` with reason when HIP is disabled) so `gufo diagnose --section extensions` works everywhere.
   - Verify `gufo model install <id>` / `gufo model list` resolves every declared model component cleanly.
5. Keep C++ files outside `src/models/` under 3,000 lines, keep Rust and C++ in separate directories, and keep Windows OS code strictly inside `src/platform/os/`.

## 3. Bring-up scaffold and independent numerical oracles (cheapest first)

Follow the cheapest-rung-first bring-up ladder:

1. **CPU contracts first (no GPU, fast CI):**
   - Implement weight/config binding, tokenizer/chat/tool/reasoning renderer, and probe.
   - Add weight-free tests (`<model>_probe_test`, `<model>_text_test`) marked `check_pr: true` in `extension.json`.
   - Verify chat/tool/reasoning rendering byte-for-byte against the upstream reference (plain chat, multi-turn, system + tools, forced/named/parallel tool calls, `json_schema`/`json_object`, thinking on/off).
2. **Minimal correct forward pass + independent numerical oracle:**
   - Build a clean, readable forward pass first (per-op kernels are fine as a bring-up scaffold) using core modules (`ScratchArena`, weight allocator, component cache).
   - Write an **independent** CPU/Python oracle (e.g., FP32/FP64 operator checks + teacher-forced multi-thousand-token logit comparison against the upstream/HF reference; run PyTorch references with `--device cpu` if ROCm PyTorch is unstable on the host).
   - For multimodal models (vision/audio), write an independent encoder oracle comparing hidden-state rows (`cosine` / `relative L2` / `PSNR` / `WER`) before integrating into the text trunk.
3. **Prove tests can fail (no vacuous passes):**
   - Add GPU verification targets (`<model>_oracle`, `<model>_spec_check`, `<model>_batch_check`, `<model>_cache_test`, plus `<model>_vision_check` when multimodal).
   - Verify every test asserts the tested path actually executed (e.g., `PeakDecodeBatchSize() > 1`, cache restore hit, sparse indexer active past 2K, GPU ctest does not silently exit 0 with `Skipped`, and `assert()` is active).

## 4. Serving, continuation, speculation, and UMA contracts

Before declaring bring-up complete:

- **Invariance:** Prove byte-identical outputs across `single == batched` (up to C8), `chunk_A == chunk_B`, `in-pass checkpoint == fresh prefill`, `warm cached == cold`, and `greedy speculative == autoregressive` (plus seeded sampled replay).
- **Speculative decoding (when supported):** Wire `SpeculativeVerifier` and built-in MTP / DFlash2 / DSpark drafter cleanly; verify both greedy and multi-seed sampled acceptance on ordinary prose/code, not only repetitive prompts.
- **Serving resilience:** Verify streaming SSE, prompt cancellation reaching device execution, per-slot OOM isolation (one failing slot must not abort peer slots in a batch), and device-loss recovery.
- **UMA memory discipline:** Measure `gpu_device_used_mib` / GTT and RSS at **load, peak burst, and post-idle** under default flags (`--context`, `--sessions 8`). Grow transient prefill scratch and extra KV slots on demand and release on idle; charge real held capacity in admission/cache ledgers.
- **Functional conformance:** Run the applicable `tests/functional/` suites for the model's capability (see [reference/wiring-checklist.md](reference/wiring-checklist.md#6-capability-conformance-matrix)).

## 5. Optimize and benchmark before publishing

1. **Roofline & optimize:** Use [the roofline skill](../roofline/SKILL.md) + [the kernel optimization skill](../optimize-kernel/SKILL.md) (and [the NPU optimization skill](../optimize-npu/SKILL.md) if supporting `--npu`) to bring prefill, decode (short through native context), and multi-user C4/C8 near hardware ceilings.
2. **Zero sibling regression:** If any shared family or core kernel was touched, verify `tools/ci/check-kernel-resources.py --compare` and matched A/B timings on affected sibling models.
3. **Always provide a complete `benchmarks.json` (+ rendered `BENCHMARKS.md`):**
   - Required for **both** in-tree models (`docs/internal/models/<model>/benchmarks.json`) AND external extensions (e.g., `docs/benchmarks.json`, one file per served model and category, referenced from the extension registry release's `benchmarks` field).
   - Check `origin/main` for the latest `schemas/benchmarks.schema.json`, `schemas/benchmark-metrics.json`, and existing `docs/internal/models/*/benchmarks.json` files as the authoritative reference for all required and optional metadata fields (`class`, `short`, `format`, `max_context`, `drafter`, `default_variant`, `variants`, `platform`, `max_nodes`, `lab`, etc.).
   - Follow [the model benchmark skill](../benchmark-model/SKILL.md) to author `bench.json`, measure every required suite for the model's category (`model-bench.py --model <model>` in-tree, or `--bench-dir <dir> --extension NAME=VERSION@REVISION` for an external extension), and render `BENCHMARKS.md`.
   - Aim for a complete benchmark file with every required suite measured (no missing required suites, no stale/partial TODO files, and never commit raw evidence JSONs); record honest ordinary-workload numbers alongside repetitive speculative workloads. Validate with `python3 tools/ci/check-benchmarks.py` (and `tools/registry.py benchmarks` for external extensions).

## 6. Infrastructure, docs, and repository checks

1. **Author required documentation:**
   - User guide: `docs/models/<model>.md`
   - Internal docs: `docs/internal/models/<model>/{README,BENCHMARKS,QUALITY,EXPERIMENTS}.md`
2. **Wire repo infrastructure (for in-tree models):**
   - Add the model to `extensions.lock` (when shipped in core).
   - Add a `tools/ci/review-checks.json` entry naming what reviewers must verify when `src/models/<model>/` changes.
   - Add functional/Devlab fragments (`tests/functional/`) and keep heavy weight-backed GPU tests in slow/release groups so routine PR CI stays fast.
   - Run `python3 tools/ci/generate-infrastructure.py --write` to update `cmake/Checks.cmake`, `tools/ci/check-format.py`, `tools/ci/check-docs.py`, `docs/models/README.md`, `tests/functional/devlab.json`, and `tests/functional/impact.json`.
3. **Run all repository gates before opening the PR:**

```sh
python3 tools/ci/generate-infrastructure.py --check
python3 tools/ci/check-source-layout.py
python3 tools/ci/check-devlab-rules.py  # every tracked file, so track new ones first
python3 tools/ci/check-extension-isolation.py --fail-on-layer-rules
python3 tools/ci/check-extension-api.py
python3 tools/ci/check-dependencies.py
python3 tools/ci/check-docs.py
python3 tools/ci/check-benchmarks.py --model <model>
nix develop -c python3 tests/extensions/metadata_test.py --schema
nix develop -c python3 tests/extensions/discovery_test.py
nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py
```

4. **PR hygiene:** Keep the model addition in one cohesive PR with clean commits, full quality & benchmark summary, memory impact (load / peak / post-idle), and a single-line Conventional Commit title (`feat(<model>): ...`).

## 7. End-of-port skill review

Before closing out a model port, check whether anything generalizable emerged: a new infrastructure hook, manifest constraint, conformance pitfall, or reusable bring-up pattern. If yes, propose a concise update to `.agents/skills/add-model/SKILL.md` or `reference/wiring-checklist.md` (general lessons only, no personal host setup). If nothing new emerged, say so in one line.
