# I4R128 weight type

Additive: `GgmlType::kI4R128` (64) in `src/formats/gguf/cpp/gguf_reader.hpp`
names a rotated 4-bit weight type, and `ToString`, `QuantizedBlockElements`,
`QuantizedRowBytes` and `EncodedSizeBytes` cover it.
`src/runtime/quant/ggml_dequant.hpp` adds `block_i4r128`, `DequantizeI4R128`
and `DotProductI4R128`, which return the stored rotated values, not the weight
(`docs/internal/models/qwen3.8-flash-next/I4R128.md`). A `switch` over
`GgmlType` without a `default` sees one more value.

Migration: none.
