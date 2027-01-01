# GGUF row decoders and free device memory

Two headers that extensions use to load a model join the promised API:

- `gufo/ext/ggml_dequant.hpp`:
  - `quant::Fp16ToFloat`.
  - Row decoders for GGML block formats: `quant::DequantizeQ2_K`,
    `DequantizeQ3_K`, `DequantizeQ4_0`, `DequantizeQ4_1`, `DequantizeQ4_K`,
    `DequantizeQ5_0`, `DequantizeQ5_1`, `DequantizeQ5_K`, `DequantizeQ6_K`,
    `DequantizeQ8_0`, `DequantizeQ8_K`, `DequantizeIQ1_S`, `DequantizeIQ1_M`,
    `DequantizeIQ2_XXS`, `DequantizeIQ2_XS`, `DequantizeIQ2_S`,
    `DequantizeIQ3_XXS`, `DequantizeIQ3_S`, `DequantizeIQ4_NL` and
    `DequantizeIQ4_XS`. `k` is a whole number of the format's blocks.
  - `quant::DequantizeRow`, which dispatches on `core::GgmlType` over those
    formats plus F32, F16 and BF16. It returns false and writes nothing for
    Q8_1, MXFP4 and I32, and for a `k` that is not a whole number of blocks.
- `gufo/ext/device_memory.hpp` (HIP builds only): `mem::MemGetInfo`,
  `hipMemGetInfo` less the state promised to sessions but not mapped yet. It is
  now a function of the host instead of an inline one; calls are unchanged.

`gufo/ext/experimental/ggml_dequant.hpp` still declares everything it did. What
only it declares keeps no promise: the `quant::block_*` layouts,
`quant::DotProduct*`, `quant::kValuesIq4Nl` and `quant::Iq3sGrid`.
`gufo/ext/experimental/state_memory.hpp` still declares `mem::MemGetInfo`; the
rest of it keeps no promise either.

This is additive. Migration: none required. An extension that includes the new
paths needs this revision as the floor of its `api_version`.
