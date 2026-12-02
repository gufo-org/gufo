# Platform

`src/platform/` is the lowest layer: operating system, hardware and
language-boundary plumbing that every other layer may use. It includes only
itself, the standard library and third-party headers; the
`platform-is-lowest` rule in `tools/ci/layers.json` (CTest
`extension_layer_rules_gate`) enforces this.

| Directory | Holds |
| --- | --- |
| `os/` | One leaf per OS facility (files, pages, sockets, processes, environment, modules); follow the Windows rules in the root `AGENTS.md` |
| `npu/` | The generic XDNA NPU runtime: XRT loading, probes, `q8_gemm`, `bfp_gemm` and their kernels |
| `crypto/`, `sha1/` | SHA-256 (crate and C++ facade) and SHA-1 |
| `ffi/` | The `gufo-ffi` crate (guards, byte ranges, allocation helpers for every Rust component) and, in `ffi/cpp/`, `rust_callback.hpp`: `CallbackFailure` and `Call<State>` for C++ callbacks that Rust invokes |
| `ffi/rust_bundle/` | The `gufo-rust` crate that links every Rust component into one static library |

Rust components follow [src/platform/ffi/rust_bundle/AGENTS.md](ffi/rust_bundle/AGENTS.md). A
directory holds either Rust or C++ sources, never both: C++ for a crate goes in
its `cpp/` child.

```sh
python3 tools/ci/check-rust-workspace.py
python3 tools/ci/check-rust-abi.py
cargo test -p gufo-ffi
python3 tools/ci/check-extension-isolation.py --fail-on-layer-rules
```
