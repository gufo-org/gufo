# Formats

`src/formats/` turns bytes into values: JSON, Base64, UTF-8, safetensors and
GGUF headers, tokenizer JSON, PNG and JPEG images, WAV and other audio, and
resampling. `media_url/` reads the image, audio and video URLs of a request.
Each directory is one format; a Rust crate keeps its C++ facade in
its `cpp/` child (`json/cpp/json.hpp`).

`gguf/cpp/` also holds the GGML type facts the reader needs: `GgmlType`,
block sizes and encoded byte counts. Dequantization stays in
`src/runtime/quant/`.

## Boundaries

`formats` and `protocol` are leaves: they include only each other and
`src/platform/` (rule `protocol-and-formats-are-leaves` in
`tools/ci/layers.json`, CTest `extension_layer_rules_gate`). Rust crates follow
[src/platform/ffi/rust_bundle/AGENTS.md](../platform/ffi/rust_bundle/AGENTS.md).

```sh
cargo test -p gufo-json -p gufo-media-url -p gufo-png
ctest --preset cpu-test -R '^(json_test|json_parse_test|png_test|base64_test|media_url_test|safetensors_header_test)(\.|$)' --output-on-failure
```
