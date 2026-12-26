# Runtime

`src/runtime/` is the engine core below serving: model configuration,
sampling and constraints, speculative decoding, LoRA, quantization, the
component cache, memory accounting, HIP resources, diagnostics and logging.

| Directory | Holds |
| --- | --- |
| `model/` | `ModelConfig`, session modes, reasoning and prompt-length types |
| `sampling/`, `constraint/` | Token sampling (`sampling/logit_sampler/` crate for the numeric core); JSON constraints and schemas (`constraint/json_schema/` crate) |
| `speculative/`, `lora/`, `quant/` | Draft verification, adapters, GGML quantization and GEMM |
| `cache/` | Component cache (`gufo_cache`) and the `cache_manifest` crate |
| `mem/` | Memory accounting and lending (`gufo_mem`) |
| `sched/` | A runner's scheduling profile and `cancellable_gate.hpp`; the policy is in `src/serving/text/scheduler/` |
| `hip/` | HIP allocations, session state, scratch arenas, copy engines, expert streaming |
| `diagnostics/` | `gufo diagnose`: the `machine_inventory` crate reads the machine, its compatibility and fingerprint, and keeps recorded machines under `tests/machines/`; the `diagnostic_artifacts` crate has the benchmark reports, the CPU bandwidth paths and the artifact validator, tested against recorded reports; C++ asks HIP, measures it and has the loop that reads memory |
| `logging/` | Logging and traces |
| `distributed/` | TP=2 tensor transport: RDMA communicator, exchange protocol, GID choice (`gufo_distributed_host`, `gufo_distributed_hip`) |

## Boundaries

`tools/ci/layers.json` (CTest `extension_layer_rules_gate`) enforces:

- The runtime never includes `src/cli/`, `src/serving/`, a model or a family.
- Production model code reaches the runtime through `<gufo/ext/...>`, not
  these headers. `mem/` is unlayered for now: models still include it.
- `cache/` and `mem/` build without serving, model or HIP code
  (`*_boundary_test`).

```sh
ctest --preset cpu-test -R '^(cache_boundary_test|mem_boundary_test|json_constraint_test|gguf_reader_test)([.].+)?$' --output-on-failure
python3 tools/ci/check-extension-isolation.py --fail-on-layer-rules
```
