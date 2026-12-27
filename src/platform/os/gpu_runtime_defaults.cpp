#include "src/platform/os/gpu_runtime_defaults.hpp"

#if defined(_WIN32)
#include <cstdlib>

#include "src/platform/os/env.hpp"
#endif

namespace gufo::platform {

void ApplyGpuRuntimeDefaults() noexcept {
#if defined(_WIN32)
  // Never clobbers an existing value: an operator's setting always wins.
  if (const char* value = std::getenv(kGpuSubAllocationEnvironment);
      !value || !*value) {
    (void)SetEnv(kGpuSubAllocationEnvironment, "0");
  }
#endif
}

}  // namespace gufo::platform
