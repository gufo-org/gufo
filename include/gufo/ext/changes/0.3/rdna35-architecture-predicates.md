# RDNA 3.5 architecture predicates

Publish the RDNA 3.5 device-architecture contract as an experimental forwarding
header (`include/gufo/ext/experimental/arch.hpp`) over `src/runtime/hip/arch.hpp`:
- `IsRdna35`, `IsStrixPoint`, `IsStrixHalo`, `Rdna35MarketingName`,
  `Rdna35MemoryType`, `IsRdna35PciId`, `Rdna35PciArch`,
  `DeviceArchIdentityLine`, `DeviceDescription`, `kGfx1150`, `kGfx1151`, and
  `CurrentDeviceArch` in HIP builds.

Model implementations need the architecture string to guard kernels, name
target errors and key disk-cache identities, so the header joins the existing
`experimental/` forwarding layer rather than reaching into `src/runtime/**`.
Additive; source compatible. The `SURFACE` closure gains
`include/gufo/ext/experimental/arch.hpp` and `src/runtime/hip/arch.hpp`.
