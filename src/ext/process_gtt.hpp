#pragma once

#include <cstdint>

namespace gufo::ext {

/// GTT held by this process's amdgpu DRM clients, KFD allocations included.
/// Zero where the kernel does not report it.
[[nodiscard]] std::uint64_t ReadProcessGttBytes();

}  // namespace gufo::ext
