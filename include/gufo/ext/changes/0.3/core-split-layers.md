# Private core headers move into layer directories

`src/core/` was split by layer, and `src/cache/`, `src/mem/` and `src/sched/`
moved under `src/runtime/`, so the private `SURFACE` paths changed:

- Wire-format crates are under `src/protocol/` and byte-format readers
  (`json`, `safetensors`, `utf8`, `image`, `gguf`, ...) under `src/formats/`.
  The GGUF reader is `src/formats/gguf/cpp/gguf_reader.hpp`.
- Engine code is under `src/runtime/`: `cache/`, `mem/`, `sched/`, `hip/`,
  `logging/`, `quant/`, `lora/`, `speculative/`, `sampling/`, `constraint/`
  (JSON constraints and schemas) and `model/` (`model_config.hpp`,
  `session_mode.hpp`, `reasoning.hpp` and `prompt_too_long.hpp`).
- OS and device plumbing is under `src/platform/`: `os/` (was
  `src/core/platform/`), `npu/`, `crypto/` and `ffi/`.

`QuantizedBlockElements`, `QuantizedRowBytes` and `EncodedSizeBytes` moved
from `gufo::quant` (`src/runtime/quant/ggml_dequant.hpp`) to `gufo::core`
beside `GgmlType` in `gguf_reader.hpp`; qualify calls as `core::`.

Other declarations and the public `<gufo/ext/...>` headers are unchanged. An
extension that includes only `<gufo/ext/...>` rebuilds without source changes.
