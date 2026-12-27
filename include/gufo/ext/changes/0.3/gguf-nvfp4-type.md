# GGUF NVFP4 tensor type

`gufo/ext/gguf_reader.hpp` now exposes `GgmlType::kNVFP4` (GGML type 40).
Each 36-byte block stores 64 E2M1 values and four UE4M3 scales.
`ToString` returns `NVFP4`. The reader can size these tensors and requires
whole blocks in each row. Previously, strict readers rejected this type.

Model-specific scaling tensors remain the responsibility of the model.
