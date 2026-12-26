#pragma once

#include <cstdint>

namespace gufo::ext {

/// GTT held by this process's amdgpu DRM clients, KFD allocations included.
/// Zero where the kernel does not report it.
[[nodiscard]] std::uint64_t ReadProcessGttBytes();

/// What this process's amdxdna (NPU) clients hold: buffers in shared memory,
/// which are no GPU memory. A process that only uses the GPU has 64 MiB too, as
/// ROCm opens the NPU. Zero where the kernel does not report it.
[[nodiscard]] std::uint64_t ReadProcessNpuBytes();

}  // namespace gufo::ext
