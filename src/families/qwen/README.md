# Qwen family libraries

Code several Qwen extensions share, split into small acyclic libraries so no
family library becomes a second core (RFC step 5). `src/runtime` contains no Qwen
code either: a family library may use `gufo_core`, never the other way round,
and family code never includes a model header.

| Library | Target | Kind | Contents | Used by |
| --- | --- | --- | --- | --- |
| `control_tokens` | `gufo_qwen_control_tokens` | interface | Shared control-token spellings in `gufo::tokenization`. | Qwen 27B, Flash-Next, Qwen3-TTS, Qwen-Image-2.1, MiniMax H3 |
| `draft_vocab` | `gufo_qwen_draft_vocab` | interface | Speculative draft-head vocabulary: the 98,304-row prefix plus per-request table and the rules for when a draft may use it. | Qwen 27B (DFlash2), Flash-Next (MTP) |
| `hip_common` | `gufo_qwen_hip_common` | interface | Execution policy, attention policy, recurrent-state layout, GEMM routing, quantization helpers, the RoPE layout shared by attention and vision, and the continuation-hook interface. Below `kernels` and `vision`. | kernels, vision, Qwen 27B, Flash-Next |
| `config` | `gufo_qwen_config` | static (CPU) | `ExtractQwenConfig`: Qwen GGUF configuration extraction and structural validation. Reaches no HIP. | Qwen 27B, text (chat-template shape check), `prompt` |
| `text` | `gufo_qwen_text` | static (CPU) | Tokenizer and bounded deterministic ChatML template. | Qwen 27B, Flash-Next, Qwen-Image-2.1 |
| `kernels` | `gufo_qwen_kernels` | static (HIP) | Shared Qwen HIP operators: `ops.hpp`, `ops/` launcher interfaces and the kernel translation units. | Qwen 27B, Flash-Next, Qwen3-TTS |
| `eager` | `gufo_qwen_eager` | static (HIP) | Qwen3 BF16 operators that keep PyTorch's eager rounding boundaries: norms, RoPE, decode GEMV, split-K decode attention and the fused WMMA attention. | Qwen3-TTS, Qwen-Image-2.1, YuE2 |
| `qwen4exp_mmq` | `gufo_qwen_qwen4exp_mmq` | static (HIP) | Vendored llama.cpp quantized GEMM/GEMV tier of the `qwen4exp` architecture: Q8_0 dense, Q4_K/Q5_K/Q5_1/Q8_0 routed experts and the Q6_K dense head, behind the C adapter `qwen4exp_mmq.h`. Uses no other family library; linked directly, not through `gufo::qwen_family`. See [`VENDOR.md`](qwen4exp_mmq/VENDOR.md). | Flash-Next, Qwen4-35B-A3B |
| `qwen4exp_model` | `gufo_qwen_qwen4exp_model` | static (CPU) | Host model layer of the `qwen4exp` architecture: `Config` and its kernel `Geometry` (`kKnownGeometries`), YaRN RoPE scaling, GGUF weight binding, the PLE n-gram table, and `ModelTraits`, the interface each model derives from to override the shared defaults (geometry, names, state ABI and continuation tags, chat dialect, MTP cost table, DFlash2 costs and priors, sampling defaults, MTP file lookup, draft prefix, accepted configs and weights). `gufo_qwen_qwen4exp_reference` (EXCLUDE_FROM_ALL) adds the float32 CPU reference. | Flash-Next, Qwen4-35B-A3B |
| `qwen4exp_kernels` | `gufo_qwen_qwen4exp_kernels` | interface (HIP) | Header-only `qwen4exp` HIP kernels templated on `Geometry`, and `Qwen4expOps`, the per-launch table a model builds from `DefaultOps<G>()` and may override per entry. Holds the fused decode hyper-connection mixer today. | Flash-Next, Qwen4-35B-A3B |
| `qwen4exp_engine` | `gufo_qwen_qwen4exp_engine` | static (HIP) | The shared `qwen4exp` engine: ROCm executor, device model and kernels, sessions and speculative decoding (MTP, DFlash2, n-gram copies), the serving runner with its continuation adapter, and the bench/prompt/chat drivers. A model binds it with its `ModelTraits` and `Qwen4expOps` (`ModelOptions::traits`/`ops`, `CreateQwen4expTextRunner`). `gufo_qwen_qwen4exp_engine_host` holds the HIP-free continuation layout and identity. Built only when a model links it. | Flash-Next, Qwen4-35B-A3B |
| `vision` | `gufo_qwen_vision` | static | Vision encoder, device image input, image prompt expansion and image cache. | Qwen 27B, Flash-Next |
| `npu` | `gufo_qwen_npu` | static | Qwen3 dense-stack NPU runtimes over `src/platform/npu`: `Qwen3Decoder` (decode passes of several rows and sequences) and `Qwen3Prefill`, with their IRON designs in `npu/kernels/` (`qwen3dec`, `qwen3pre`), CPU drafts beside the passes (`Qwen3CpuDraft`) and CPU products for models' own parts. Uses no other family library. | Qwen3-ASR, Qwen3-TTS |
| `bench` | `gufo_kernel_bench_support` | static | Kernel benchmark statistics and JSON report for `gufo-kernel-bench` (`kernel_bench_main.cpp`, built with the tools). Built only for tests and tools. | `gufo-kernel-bench`, `kernel_bench_test` |

Dependency order (each library may use the ones above it):

```text
control_tokens   hip_common
      \            |      \
       text -- config      kernels
        |                    |
      vision <--------------+
        |
   (Qwen 27B model, src/models/qwen)
```

`npu` stands apart: it uses only `gufo_core`'s NPU runtime. `qwen4exp_mmq` also
stands apart: it is vendored code with no family dependency.
`qwen4exp_model` uses `text`, `vision` (the CPU reference's image
prompt) and `draft_vocab`; `qwen4exp_kernels` uses `qwen4exp_model`;
`qwen4exp_engine` uses all three `qwen4exp_*` libraries and the shared
`kernels`, `hip_common`, `text`, `vision`, `draft_vocab` and `control_tokens`.
Its tests are in [`tests/families/qwen/qwen4exp/`](../../../tests/families/qwen/qwen4exp/). `bench` sits on
`hip_common` and `kernels` and is not part of `gufo::qwen_family`.

## Public extension library

`gufo::qwen_family` (`gufo_qwen_family`) links these libraries for extensions,
in-tree or outside the tree. Its experimental headers are the forwards under
[`include/gufo/ext/families/qwen/`](../../../include/gufo/ext/families/qwen/),
which mirror the paths here and keep the namespaces; their transitive closure
joins the extension `SURFACE`. Add a forward when an extension needs another
family header, then run `python3 tools/ci/check-extension-api.py --write`.
Family forwards never reach `families/qwen/models/` or `src/models/`, and a
model under `models/<m>/` never reaches another model; the same script enforces
both.

## Manifests

`<library>/library.json` is the manifest:

| Field | Meaning |
| --- | --- |
| `name` | Library name; must equal the directory name. |
| `target` | The CMake target the directory defines. |
| `kind` | `interface` (header-only, defines no object code) or `static`. |
| `purpose` | One-sentence responsibility, shown by `diagnose`-style reports and review. |
| `depends` | Sibling libraries this library includes files from. Direct edges only. |

The graph is enforced, not documented prose:

```sh
python3 tools/ci/check-extension-isolation.py --fail-on-family-graph
```

CTest `extension_family_graph_gate` fails when a header under `src/families/`
is not inside a declared library, when `depends` and the real include edges
differ in either direction, when the declared graph has a cycle, or when family
code reaches `src/models/**`. The `core-excludes-models` rule in
`tools/ci/layers.json` (`--fail-on-layer-rules`) keeps `src/runtime` free of model
and family headers.

## Why these boundaries

Card 01's header inventory found the old `src/models/qwen/` graph reaching
across layers in four places: `hip/ops/token.hpp` and `hip/ops/attention.hpp`
included `vision/rope.hpp`; `vision/encoder.hip` included `hip/ops/gemm.hpp`;
`hip/kernels/prefill_quant_gemm.hpp` reached the execution policy through
`hip/detail/attention_policy.hpp`; and `vision/device_input.hpp` reached
`continuation_hooks.hpp`. Directory-level layers would therefore have cycled.

The unassigned headers got explicit homes: `gemm_route.hpp`, `hip/quant_ops.hpp`
and `hip/detail/recurrent_state.hpp` → `hip_common`;
`hip/execution_policy.hpp`, `hip/detail/attention_policy.hpp` → `hip_common`;
`continuation_hooks.hpp` → `hip_common`; `vision/rope.hpp` → `hip_common` as
`rope.hpp`, because both attention ops and the vision encoder need that layout.
`hip_common` is header-only, so it is the small common layer the RFC allowed
for this purpose rather than a second core, and it compiles no code of its own:
every consumer compiles these headers with its own per-source options.
