#include "src/runtime/hip/address_space.hpp"

#include <hip/hip_runtime.h>

#include <atomic>

#include "src/runtime/mem/ledger.hpp"

namespace gufo::mem {
namespace {

// The highest stamp a range was given back with. Only ever raised: ranges
// given back on two threads may store out of order, and a lower stamp would
// read clean while the higher one's pages are still reachable.
std::atomic<std::uint64_t> freed_at{0};

}  // namespace

void* ReserveAddresses(std::size_t bytes, std::uint64_t* freed) noexcept {
  void* base = nullptr;
  if (hipMemAddressReserve(&base, bytes, kPageBytes, nullptr, 0) !=
      hipSuccess) {
    (void)hipGetLastError();
    return nullptr;
  }
  // After the reservation: a range it may reuse was given back before it,
  // with its stamp raised first.
  *freed = freed_at.load(std::memory_order_acquire);
  return base;
}

void FreeAddresses(void* base, std::size_t bytes,
                   std::uint64_t unmapped_at) noexcept {
  std::uint64_t seen = freed_at.load(std::memory_order_relaxed);
  while (seen < unmapped_at && !freed_at.compare_exchange_weak(
                                   seen, unmapped_at, std::memory_order_release,
                                   std::memory_order_relaxed)) {
  }
  (void)hipMemAddressFree(base, bytes);
  (void)hipGetLastError();
}

}  // namespace gufo::mem
