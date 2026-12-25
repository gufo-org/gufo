#ifndef GUFO_CORE_HIP_ADDRESS_SPACE_HPP_
#define GUFO_CORE_HIP_ADDRESS_SPACE_HPP_

#include <cstddef>
#include <cstdint>

namespace gufo::mem {

/// Device address ranges that pages are mapped into by hand (hipMemMap):
/// state regions, the page park, pass scratch, the expert stream store and
/// the RAM cache's lendable range.
///
/// The driver may hand a range given back to the next reservation in the
/// process, and the device goes on reaching the pages last unmapped there
/// until a remap barrier (RemapBarrier). So every such range is reserved
/// and given back here, under one process-wide stamp that only rises: memory
/// mapped in a new range needs a Settle() before the device uses it unless
/// the stamp it was reserved with is clean (RemapBarrier::Clean).

/// Reserves `bytes` (whole 2 MiB pages) at a 2 MiB boundary; null when the
/// driver refuses or the process has no such range left
/// (platform::GpuAddressReserveLimit()). `*freed_at`: the stamp of the ranges
/// given back so far, which this one may overlap (0 when none had pages
/// mapped).
[[nodiscard]] void* ReserveAddresses(std::size_t bytes,
                                     std::uint64_t* freed_at) noexcept;

/// Gives back a range with nothing mapped in it any more. `unmapped_at`:
/// RemapBarrier::Stamp() taken after its last unmap returned, or 0 when no
/// page was mapped in it (what an earlier owner left is in the stamp
/// already) or a Settle() ran since.
void FreeAddresses(void* base, std::size_t bytes,
                   std::uint64_t unmapped_at) noexcept;

}  // namespace gufo::mem

#endif  // GUFO_CORE_HIP_ADDRESS_SPACE_HPP_
