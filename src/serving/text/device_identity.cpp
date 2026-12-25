#include "src/serving/text/device_identity.hpp"

#include <string>

#include "src/runtime/cache/device_arch.hpp"
#include "src/runtime/logging/logging.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif

namespace gufo::server {
namespace {

// The driver's architecture string, such as "gfx1151:xnack-", or empty when
// there is no device.
std::string CurrentDeviceArch() {
#if defined(ENGINE_ENABLE_HIP)
  int device = 0;
  hipDeviceProp_t properties{};
  if (hipGetDevice(&device) == hipSuccess &&
      hipGetDeviceProperties(&properties, device) == hipSuccess)
    return properties.gcnArchName;
  (void)hipGetLastError();
#endif
  return {};
}

}  // namespace

cache::Identity OnThisDevice(const cache::Adapter& adapter) {
  const auto own = adapter.DeviceArch();
  const std::string arch = own ? *own : CurrentDeviceArch();
  Logger::Info("cache",
               "schema=component-cache-v1 event=device_identity device_arch=" +
                   std::string(cache::DeviceArchLabel(arch)));
  return cache::WithDeviceArch(adapter.CompatibilityIdentity(), arch);
}

}  // namespace gufo::server
