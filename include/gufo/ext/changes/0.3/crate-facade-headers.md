# Rust crate facades move into each crate's cpp directory

The private C++ facades over Rust crates moved next to their crate, so their
`SURFACE` paths changed:

- `src/core/json.hpp` is now `src/core/json/cpp/json.hpp`.
- `src/core/safetensors.hpp` is now `src/core/safetensors/cpp/safetensors.hpp`.
- `src/core/gguf_reader.hpp` and `src/core/gguf_identity.hpp` are now under
  `src/core/gguf/cpp/`.
- `src/core/audio.hpp` is now `src/core/audio_decode/cpp/audio.hpp`.

Declarations and the public `<gufo/ext/...>` headers are unchanged. An
extension that includes only `<gufo/ext/...>` rebuilds without source changes.
