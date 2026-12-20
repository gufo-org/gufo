# GGUF MXFP4 tensor type

`gufo/ext/gguf_reader.hpp` (`src/formats/gguf/cpp/gguf_reader.hpp`):
- `GgmlType::kMXFP4` (GGML type 39): blocks of 32 E2M1 values sharing one
  E8M0 scale, 17 bytes a block. `ToString` returns `"MXFP4"` and the block
  size is 32, so readers report the tensor's byte size and accept its data.

Readers previously rejected GGUF files containing MXFP4 tensors as having an
unknown type.
