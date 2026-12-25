#ifndef GUFO_SERVING_TEXT_DEVICE_IDENTITY_HPP_
#define GUFO_SERVING_TEXT_DEVICE_IDENTITY_HPP_

#include "src/runtime/cache/adapter.hpp"
#include "src/runtime/cache/identity.hpp"

namespace gufo::server {

// The adapter's compatibility identity as the text cache keys it on the
// device this process serves on: cache::WithDeviceArch() over the driver's
// architecture string, read from the device rather than the build, since one
// binary can carry code objects for several targets. An adapter that names its
// architecture (Adapter::DeviceArch) is taken at its word, without a HIP call.
// Logs the architecture once as event=device_identity.
[[nodiscard]] cache::Identity OnThisDevice(const cache::Adapter& adapter);

}  // namespace gufo::server

#endif
