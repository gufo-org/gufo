#ifndef GUFO_CORE_PLATFORM_GPU_RUNTIME_DEFAULTS_HPP_
#define GUFO_CORE_PLATFORM_GPU_RUNTIME_DEFAULTS_HPP_

namespace gufo::platform {

/// Environment variable that sets, in KiB, the size below which the HIP
/// runtime packs device buffers into shared 64 MiB chunks. The runtime's own
/// default is 4096.
inline constexpr const char* kGpuSubAllocationEnvironment =
    "GPU_MAX_SUBALLOC_SIZE";

/// Sets the HIP runtime defaults this OS needs, for variables the operator
/// left unset. Must run before the process makes its first HIP call: the
/// runtime reads its environment once.
///
/// Windows turns the chunks above off (GPU_MAX_SUBALLOC_SIZE=0). The runtime
/// places them only in the adapter's dedicated video memory and has no
/// fallback to shared memory, so on an integrated GPU with a small firmware
/// carve-out a chunk that does not fit fails the dispatch that needs it with
/// hipErrorLaunchFailure (719), however much memory is free. Linux sets
/// nothing.
void ApplyGpuRuntimeDefaults() noexcept;

}  // namespace gufo::platform

#endif  // GUFO_CORE_PLATFORM_GPU_RUNTIME_DEFAULTS_HPP_
