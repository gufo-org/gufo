#pragma once

#include <cstddef>
#include <cstdint>

#include "gufo/cli.h"

// What the Rust `main` (src/platform/ffi/rust_bundle/src/program.rs) asks of
// C++. It declares these functions itself; tools/ci/check-rust-abi.py compares
// both.

extern "C" {
// Receives the bytes of one argument, as the dispatcher reads them.
using GufoCliArgumentFn = void (*)(void* context, const std::uint8_t* data,
                                   std::size_t len);
// Reports `argument`, one of `argv`, as UTF-8 on Windows and unchanged
// elsewhere.
void GufoCliArgument(const char* argument, void* context,
                     GufoCliArgumentFn add) noexcept;

// Runs the command line with the host and returns the exit code.
using GufoCliRunFn = std::int32_t (*)(void* context, const GufoCliHost* host);
// Creates the extension host, calls `run` once with the callback table and
// returns its result. The extension host lives as long as the call.
std::int32_t GufoCliWithHost(void* context, GufoCliRunFn run) noexcept;
}
