# Model loading headers

Three headers that extensions already use to load a model join the promised
API:

- `gufo/ext/ggml_dequant.hpp`: the GGML block layouts, `quant::Dequantize*`,
  `quant::DequantizeRow` and `quant::DotProduct*`.
- `gufo/ext/weight_upload.hpp` (HIP): `hip::WeightUpload`, the bounded
  disk-to-device weight pipeline.
- `gufo/ext/device_memory.hpp` (HIP): `mem::MemGetInfo`, `hipMemGetInfo` less
  the state promised to sessions but not mapped yet. It is now a function of
  the host instead of an inline one; calls are unchanged.

`gufo/ext/experimental/ggml_dequant.hpp`, `experimental/weight_upload.hpp` and
`experimental/state_memory.hpp` still declare the same names and stay for the
0.3 series, so existing extensions build unchanged. The rest of
`experimental/state_memory.hpp` keeps no promise.

Migration: none required. An extension that includes the new paths needs this
revision as the floor of its `api_version`.
