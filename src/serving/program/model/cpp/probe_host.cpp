#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string_view>

#include "gufo/cli.h"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif

namespace {

[[maybe_unused]] GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

}  // namespace

// Only queries HIP. Report formatting and the GUFO_REQUIRE_* policy stay in
// the Rust `probe` command.
void ProbeHip(void* context, GufoCliHipProbe* probe,
              GufoCliHipDeviceFn device) noexcept {
  if (probe == nullptr)
    return;
  *probe = {};
#if defined(ENGINE_ENABLE_HIP)
  probe->supported = true;
  probe->major = HIP_VERSION_MAJOR;
  probe->minor = HIP_VERSION_MINOR;
  probe->patch = HIP_VERSION_PATCH;
  int count = 0;
  const hipError_t error = hipGetDeviceCount(&count);
  if (error != hipSuccess) {
    probe->device_count = -1;
    const char* name = hipGetErrorName(error);
    if (name != nullptr) {
      std::snprintf(probe->error_storage, sizeof(probe->error_storage), "%s",
                    name);
      probe->error_name = Bytes(probe->error_storage);
    }
    return;
  }
  probe->device_count = count;
  if (device == nullptr)
    return;
  for (int i = 0; i < count; ++i) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, i) != hipSuccess)
      continue;
    const GufoCliHipDevice described{
        .name = Bytes(prop.name),
        .architecture = Bytes(prop.gcnArchName),
        .major = prop.major,
        .minor = prop.minor,
        .total_global_mem = prop.totalGlobalMem,
        .index = i,
    };
    device(context, &described);
  }
#else
  (void)context;
  (void)device;
  probe->supported = false;
  probe->device_count = 0;
#endif
}
