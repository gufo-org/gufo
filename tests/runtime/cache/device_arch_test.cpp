#include "src/runtime/cache/device_arch.hpp"

#include <cassert>
#include <string>

using gufo::cache::Identity;
using gufo::cache::WithDeviceArch;

namespace {
std::string Text(const Identity& identity) {
  return {identity.begin(), identity.end()};
}
}  // namespace

int main() {
  const std::string adapter = "schema=test\nmodel_kind=example\n";
  const Identity base(adapter.begin(), adapter.end());

  // gfx1151, the only target of earlier builds, keeps the adapter identity so
  // their checkpoints still restore.
  assert(WithDeviceArch(base, "gfx1151") == base);
  // Other architectures are appended as the final line, after the adapter
  // bytes.
  assert(Text(WithDeviceArch(base, "gfx1150")) ==
         adapter + "device_arch=gfx1150\n");
  // Feature suffixes from gcnArchName do not change the identity.
  assert(WithDeviceArch(base, "gfx1151:sramecc-:xnack-") == base);
  assert(WithDeviceArch(base, "gfx1150:xnack-") ==
         WithDeviceArch(base, "gfx1150"));
  // Strix Point and Strix Halo never share an identity.
  assert(WithDeviceArch(base, "gfx1150") != WithDeviceArch(base, "gfx1151"));
  // The RDNA 3 APU is its own architecture: it carries its own line and never
  // shares an identity with a Strix part.
  assert(Text(WithDeviceArch(base, "gfx1103")) ==
         adapter + "device_arch=gfx1103\n");
  assert(WithDeviceArch(base, "gfx1103:xnack-") ==
         WithDeviceArch(base, "gfx1103"));
  assert(WithDeviceArch(base, "gfx1103") != WithDeviceArch(base, "gfx1151"));
  assert(WithDeviceArch(base, "gfx1103") != WithDeviceArch(base, "gfx1150"));
  // No device (CPU build or failed query) is recorded, not omitted.
  assert(Text(WithDeviceArch(base, "")) == adapter + "device_arch=unknown\n");
  assert(WithDeviceArch(base, ":xnack-") == WithDeviceArch(base, ""));
  assert(WithDeviceArch(base, "") != WithDeviceArch(base, "gfx1151"));
  // An empty adapter identity still gets the line.
  assert(Text(WithDeviceArch({}, "gfx1150")) == "device_arch=gfx1150\n");
  // The label the cache logs is the same string the identity carries.
  assert(gufo::cache::DeviceArchLabel("gfx1150:xnack-") == "gfx1150");
  assert(gufo::cache::DeviceArchLabel("gfx1151:xnack-") == "gfx1151");
  assert(gufo::cache::DeviceArchLabel("gfx1103:xnack-") == "gfx1103");
  assert(gufo::cache::DeviceArchLabel("") == "unknown");
  return 0;
}
