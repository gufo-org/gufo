# Platform

`src/platform/` is the lowest layer: operating system, hardware and
language-boundary plumbing that every other layer may use. It includes only
itself, the standard library and third-party headers; the
`platform-is-lowest` rule in `tools/ci/layers.json` (CTest
`extension_layer_rules_gate`) enforces this.

| Directory | Holds |
| --- | --- |
| `ffi/` | The `gufo-ffi` crate (guards, byte ranges, allocation helpers for every Rust component) and, in `ffi/cpp/`, `rust_callback.hpp`: `CallbackFailure` and `Call<State>` for C++ callbacks that Rust invokes |

The OS leaves in `src/core/platform/` (files, pages, sockets) will move to
`src/platform/os/` later; until then, follow the Windows rules in the root
`AGENTS.md` for them.

Rust components follow [src/core/rust/AGENTS.md](../core/rust/AGENTS.md). A
directory holds either Rust or C++ sources, never both: C++ for a crate goes in
its `cpp/` child.

```sh
python3 tools/ci/check-rust-workspace.py
python3 tools/ci/check-rust-abi.py
cargo test -p gufo-ffi
python3 tools/ci/check-extension-isolation.py --fail-on-layer-rules
```
