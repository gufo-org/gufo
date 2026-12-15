#include "src/runtime/hip/heap_placement.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>

#include "src/runtime/hip/expert_stream/page_budget.hpp"

namespace {

void Expect(bool condition, const char* message) {
  if (condition)
    return;
  std::cerr << message << '\n';
  std::abort();
}

}  // namespace

int main() {
  using gufo::hip::ChooseWeightPlacement;
  using gufo::hip::HeapFitsAboveReserve;
  using gufo::hip::kDispatchReserve;
  using gufo::hip::Placement;
  constexpr std::uint64_t kGiB = 1ull << 30;

  Expect(kDispatchReserve == 4 * kGiB, "dispatch reserve is 4 GiB");

  Expect(HeapFitsAboveReserve(kDispatchReserve + 100, 100),
         "exactly the reserve remains acceptable");
  Expect(!HeapFitsAboveReserve(kDispatchReserve + 100, 101),
         "one byte under the reserve is rejected");
  Expect(!HeapFitsAboveReserve(kDispatchReserve - 1, 0),
         "free memory already under the reserve is rejected");
  Expect(!HeapFitsAboveReserve(10, 11), "a request above free is rejected");

  // Measured heaps on a 128 GiB Strix Halo: the stock ttm.pages_limit of
  // half RAM, and ttm.pages_limit=32505856 (124 GiB).
  constexpr std::uint64_t kStockHeap = 67147403264ull;
  constexpr std::uint64_t kPagesLimitHeap = 133143986176ull;
  constexpr std::uint64_t kModel = 104 * kGiB;
  constexpr std::uint64_t kSmallModel = 30 * kGiB;

  Expect(ChooseWeightPlacement(kStockHeap, kModel) == Placement::kManaged,
         "a model larger than the stock heap is managed");
  Expect(ChooseWeightPlacement(kPagesLimitHeap, kModel) == Placement::kMalloc,
         "a model that fits the enlarged heap uses hipMalloc");
  Expect(ChooseWeightPlacement(kStockHeap, kSmallModel) == Placement::kMalloc,
         "a model that fits the stock heap uses hipMalloc");
  Expect(ChooseWeightPlacement(kModel + kDispatchReserve, kModel) ==
             Placement::kMalloc,
         "a model leaving exactly the reserve uses hipMalloc");
  Expect(ChooseWeightPlacement(kModel + kDispatchReserve - 1, kModel) ==
             Placement::kManaged,
         "a model eating into the reserve is managed");
  Expect(ChooseWeightPlacement(0, 0) == Placement::kManaged,
         "an empty heap is managed");

  // A 96 GiB BIOS carve-out. Flash-Next Q4 + MTP uploads about 80 GiB of
  // tensors; its shard files total about 106 GiB because the n-gram table
  // stays on disk. Sizing from the files would wrongly go managed.
  constexpr std::uint64_t kCarveOut = 96 * kGiB;
  constexpr std::uint64_t kUploaded = 85464330752ull;
  constexpr std::uint64_t kShardFiles = 114121223040ull;
  Expect(ChooseWeightPlacement(kCarveOut, kUploaded) == Placement::kMalloc,
         "the uploaded tensors fit a 96 GiB carve-out above the reserve");
  Expect(ChooseWeightPlacement(kCarveOut, kShardFiles) == Placement::kManaged,
         "the shard-file total would not fit that carve-out");

  using gufo::expert_stream::CarveOutAvailable;
  using gufo::expert_stream::PageBudgetForHeap;
  constexpr auto host = 31 * kGiB;
  constexpr auto gtt = 95 * kGiB;
  const auto pages = PageBudgetForHeap(host, kCarveOut, kCarveOut, gtt);
  Expect(pages.dedicated && pages.range_bytes == kCarveOut,
         "a VRAM-backed class can grow beyond host RAM");
  Expect(CarveOutAvailable(80 * kGiB) == 76 * kGiB &&
             CarveOutAvailable(kDispatchReserve - 1) == 0,
         "VRAM growth preserves dispatch space without underflow");
  const auto shared =
      PageBudgetForHeap(125 * kGiB, 124 * kGiB, kGiB / 2, 124 * kGiB);
  Expect(!shared.dedicated && shared.range_bytes == 125 * kGiB,
         "GTT pages still use the host budget and address range");
  Expect(
      !PageBudgetForHeap(host, gtt, kCarveOut, gtt).dedicated &&
          !PageBudgetForHeap(host, kCarveOut, kCarveOut, 0).dedicated &&
          !PageBudgetForHeap(host, kCarveOut, kCarveOut, kCarveOut).dedicated,
      "mismatched, missing or ambiguous heap figures keep the host limit");

  std::cout << "Heap placement checks passed.\n";
}
