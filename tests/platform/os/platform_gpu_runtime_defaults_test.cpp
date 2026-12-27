#include <cstdio>
#include <cstdlib>
#include <string_view>

#include "src/platform/os/env.hpp"
#include "src/platform/os/gpu_runtime_defaults.hpp"

namespace {

// Checks stay active under NDEBUG: several conditions carry the call under
// test.
void Require(bool ok, const char* condition, int line) {
  if (!ok) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, condition);
    std::exit(1);
  }
}
#define CHECK(condition) Require((condition), #condition, __LINE__)

using gufo::platform::ApplyGpuRuntimeDefaults;
using gufo::platform::kGpuSubAllocationEnvironment;
using gufo::platform::SetEnv;
using gufo::platform::UnsetEnv;

// The variable's value, or an empty view when it is unset.
std::string_view Current() {
  const char* value = std::getenv(kGpuSubAllocationEnvironment);
  return value != nullptr ? std::string_view(value) : std::string_view();
}

}  // namespace

int main() {
  // An unset variable gets the OS default: off on Windows, untouched on
  // Linux.
  CHECK(UnsetEnv(kGpuSubAllocationEnvironment));
  ApplyGpuRuntimeDefaults();
#if defined(_WIN32)
  CHECK(Current() == "0");
#else
  CHECK(std::getenv(kGpuSubAllocationEnvironment) == nullptr);
#endif

  // Applying twice changes nothing.
  ApplyGpuRuntimeDefaults();
#if defined(_WIN32)
  CHECK(Current() == "0");
#else
  CHECK(std::getenv(kGpuSubAllocationEnvironment) == nullptr);
#endif

  // An operator's value is never overridden, on either OS.
  CHECK(SetEnv(kGpuSubAllocationEnvironment, "4096"));
  ApplyGpuRuntimeDefaults();
  CHECK(Current() == "4096");

  CHECK(UnsetEnv(kGpuSubAllocationEnvironment));
  std::puts("platform_gpu_runtime_defaults_test: ok");
  return 0;
}
