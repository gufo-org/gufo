#include "src/runtime/hip/admission_memory.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>

namespace {

void Expect(bool condition, const char* message) {
  if (condition)
    return;
  std::cerr << message << '\n';
  std::abort();
}

}  // namespace

int main() {
  using gufo::hip::AdmissionFreeBytes;
  using gufo::hip::DxgiNodeFromMask;
  using gufo::platform::GpuLocalBudget;
  constexpr std::uint64_t kGiB = 1ull << 30;
  constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
  // The admission margin: 5.5 GiB of host RAM.
  constexpr std::uint64_t kMargin = gufo::hip::kAdmissionHostMarginBytes;
  static_assert(kMargin == 5 * kGiB + kGiB / 2);
  // 23 GiB of budget left, as measured when a 262144-token Flash-Next
  // session was refused on a Strix Halo.
  constexpr GpuLocalBudget kRoomy{.budget_bytes = 104 * kGiB,
                                  .usage_bytes = 81 * kGiB};

  // No budget reading (Linux, a discrete GPU, a failed query): HIP stands.
  Expect(AdmissionFreeBytes(8 * kGiB, std::nullopt, 40 * kGiB, kMargin) ==
             8 * kGiB,
         "without a budget HIP's free bytes stand");

  // No RAM reading: the budget alone is not trusted.
  Expect(
      AdmissionFreeBytes(8 * kGiB, kRoomy, std::nullopt, kMargin) == 8 * kGiB,
      "without a RAM reading HIP's free bytes stand");

  // A budget at or under its usage leaves nothing, and must not wrap around.
  constexpr GpuLocalBudget kOver{.budget_bytes = 80 * kGiB,
                                 .usage_bytes = 90 * kGiB};
  constexpr GpuLocalBudget kSpent{.budget_bytes = 90 * kGiB,
                                  .usage_bytes = 90 * kGiB};
  Expect(AdmissionFreeBytes(8 * kGiB, kOver, 40 * kGiB, kMargin) == 8 * kGiB,
         "a budget under its usage adds nothing");
  Expect(AdmissionFreeBytes(8 * kGiB, kSpent, 40 * kGiB, kMargin) == 8 * kGiB,
         "a budget equal to its usage adds nothing");

  // RAM at or under the margin leaves nothing, and must not wrap around.
  Expect(AdmissionFreeBytes(8 * kGiB, kRoomy, kMargin - 1, kMargin) == 8 * kGiB,
         "RAM one byte under the margin adds nothing");
  Expect(AdmissionFreeBytes(8 * kGiB, kRoomy, kMargin, kMargin) == 8 * kGiB,
         "RAM equal to the margin adds nothing");
  Expect(AdmissionFreeBytes(8 * kGiB, kRoomy, 0, kMargin) == 8 * kGiB,
         "no RAM at all adds nothing");

  // A model whose weights fit the HIP heap: HIP's larger figure is kept,
  // 72 GiB against 69 - 5.5 GiB of RAM.
  Expect(AdmissionFreeBytes(72 * kGiB,
                            GpuLocalBudget{.budget_bytes = 107 * kGiB,
                                           .usage_bytes = 17 * kGiB},
                            69 * kGiB, kMargin) == 72 * kGiB,
         "HIP's larger figure is kept");

  // Weights that left HIP almost nothing: the host RAM above the margin
  // bounds the 23 GiB of budget left.
  Expect(AdmissionFreeBytes(7 * kGiB, kRoomy, 14 * kGiB, kMargin) ==
             14 * kGiB - kMargin,
         "the RAM above the margin bounds the budget left");
  // The budget left binds when it is the smaller of the two.
  Expect(AdmissionFreeBytes(1 * kGiB,
                            GpuLocalBudget{.budget_bytes = 100 * kGiB,
                                           .usage_bytes = 95 * kGiB},
                            40 * kGiB, kMargin) == 5 * kGiB,
         "the budget left binds when it is the smaller bound");

  // The RAM bound reaches HIP's figure when available RAM is the margin plus
  // that figure.
  Expect(AdmissionFreeBytes(8 * kGiB, kRoomy, kMargin + 8 * kGiB - 1,
                            kMargin) == 8 * kGiB,
         "RAM one byte under the threshold keeps HIP's figure");
  Expect(AdmissionFreeBytes(8 * kGiB, kRoomy, kMargin + 8 * kGiB, kMargin) ==
             8 * kGiB,
         "RAM at the threshold gives HIP's figure");
  Expect(AdmissionFreeBytes(8 * kGiB, kRoomy, kMargin + 8 * kGiB + 1,
                            kMargin) == 8 * kGiB + 1,
         "RAM one byte over the threshold raises the result by one byte");

  // DXGI node: one set bit names it.
  Expect(DxgiNodeFromMask(1, "gfx1100") == 0u, "bit 0 is node 0");
  Expect(DxgiNodeFromMask(4, "gfx1100") == 2u, "bit 2 is node 2");
  Expect(DxgiNodeFromMask(1u << 31, "") == 31u, "bit 31 is node 31");
  Expect(DxgiNodeFromMask(2, "gfx1151") == 1u, "the mask wins over the arch");
  // Several set bits name no single node.
  Expect(!DxgiNodeFromMask(3, "gfx1151").has_value(),
         "several bits name no node, even on gfx1151");
  Expect(!DxgiNodeFromMask((1u << 31) | 1u, "gfx1100").has_value(),
         "the highest and lowest bits together name no node");
  // A zero mask is node 0 on the RDNA 3.5 APUs only.
  Expect(DxgiNodeFromMask(0, "gfx1151") == 0u,
         "a zero mask is node 0 on gfx1151");
  Expect(DxgiNodeFromMask(0, "gfx1151:sramecc+:xnack-") == 0u,
         "feature suffixes do not change the arch");
  Expect(DxgiNodeFromMask(0, "gfx1150") == 0u,
         "a zero mask is node 0 on gfx1150");
  Expect(DxgiNodeFromMask(0, "gfx1150:sramecc+:xnack-") == 0u,
         "gfx1150 feature suffixes do not change the arch");
  Expect(!DxgiNodeFromMask(0, "gfx1100").has_value(),
         "a zero mask on another arch names no node");
  Expect(!DxgiNodeFromMask(0, "gfx115").has_value(),
         "a zero mask on a shorter arch name names no node");
  Expect(!DxgiNodeFromMask(0, "gfx11510").has_value(),
         "a zero mask on a longer arch name names no node");
  Expect(!DxgiNodeFromMask(0, "gfx11500:xnack-").has_value(),
         "a longer gfx1150 name does not match");
  Expect(!DxgiNodeFromMask(0, "gfx11510:xnack-").has_value(),
         "feature suffixes do not make a longer arch name match");
  Expect(!DxgiNodeFromMask(0, "").has_value(),
         "a zero mask with no arch name names no node");

  // Whatever the readings, the result is never below HIP's figure and never
  // above the larger of that figure and either bound.
  const std::uint64_t hip_values[] = {0, 1, 8 * kGiB, 72 * kGiB, kMax};
  const std::optional<GpuLocalBudget> locals[] = {
      std::nullopt,
      GpuLocalBudget{},
      kRoomy,
      kOver,
      GpuLocalBudget{.budget_bytes = kMax, .usage_bytes = 0},
      GpuLocalBudget{.budget_bytes = kMax, .usage_bytes = kMax},
  };
  const std::optional<std::uint64_t> hosts[] = {
      std::nullopt, std::uint64_t{0}, kMargin, 14 * kGiB, 70 * kGiB, kMax,
  };
  const std::uint64_t margins[] = {0, kMargin, kMax};
  for (const std::uint64_t hip : hip_values) {
    for (const auto& local : locals) {
      for (const auto& host : hosts) {
        for (const std::uint64_t margin : margins) {
          const std::uint64_t result =
              AdmissionFreeBytes(hip, local, host, margin);
          Expect(result >= hip, "the result is never below HIP's free bytes");
          if (!local.has_value() || !host.has_value()) {
            Expect(result == hip, "a missing reading leaves HIP's figure");
            continue;
          }
          const std::uint64_t budget_left =
              local->budget_bytes > local->usage_bytes
                  ? local->budget_bytes - local->usage_bytes
                  : 0;
          const std::uint64_t host_left = *host > margin ? *host - margin : 0;
          Expect(result <= std::max(hip, budget_left),
                 "the result never exceeds the budget left");
          Expect(result <= std::max(hip, host_left),
                 "the result never exceeds the RAM above the margin");
        }
      }
    }
  }

  // The expert cache's placement. A Strix Halo under Windows with 96 GiB of
  // Variable Graphics Memory: 95.8 GiB dedicated, about 17 GiB of host RAM
  // free; with the default 2 GiB, host RAM is the larger.
  using gufo::hip::DedicatedFreeBytes;
  using gufo::hip::PrefersDedicatedMemory;
  Expect(PrefersDedicatedMemory(95 * kGiB, 17 * kGiB),
         "a carve-out above the host's free RAM holds the cache");
  Expect(!PrefersDedicatedMemory(2 * kGiB, 100 * kGiB),
         "a small carve-out leaves the cache in host RAM");
  Expect(!PrefersDedicatedMemory(17 * kGiB, 17 * kGiB),
         "equal sizes leave the cache in host RAM");
  Expect(!PrefersDedicatedMemory(0, 0), "an unknown carve-out never holds it");

  // As measured there: HIP's 107.9 GiB heap is the 95.8 GiB carve-out plus
  // 12.0 GiB of host RAM, which allocations take only once the carve-out is
  // full.
  constexpr std::uint64_t kTotal = 115822067712;
  constexpr std::uint64_t kDedicated = 102895403008;
  constexpr std::uint64_t kShared = kTotal - kDedicated;
  Expect(DedicatedFreeBytes(kTotal, kTotal, kDedicated) == kDedicated,
         "an empty heap leaves the whole carve-out");
  Expect(DedicatedFreeBytes(29745573888, kTotal, kDedicated) ==
             29745573888 - kShared,
         "the shared part is not dedicated memory");
  Expect(DedicatedFreeBytes(kShared, kTotal, kDedicated) == 0,
         "a full carve-out leaves nothing");
  Expect(DedicatedFreeBytes(kShared - 1, kTotal, kDedicated) == 0,
         "an overdrawn carve-out must not wrap around");
  Expect(DedicatedFreeBytes(8 * kGiB, 16 * kGiB, 0) == 8 * kGiB,
         "without a dedicated size HIP's free bytes stand");
  Expect(DedicatedFreeBytes(8 * kGiB, 16 * kGiB, 24 * kGiB) == 8 * kGiB,
         "a dedicated size covering the heap leaves HIP's free bytes");
  Expect(DedicatedFreeBytes(kMax, kMax, kMax - 1) == kMax - 1,
         "large figures do not overflow");

  // An expert cache in managed memory. A 64 GB Strix Halo with 8 GiB of
  // Variable Graphics Memory shows Windows 55.6 GiB of RAM, half of which the
  // GPU may use. 34.8 GiB were free, and a cache granted 32.8 GiB lost the
  // device (#2609).
  using gufo::hip::SharedFreeBytes;
  constexpr std::uint64_t kHalf = 59751862272 / 2;
  constexpr std::uint64_t kHostFree = 37344915456;
  constexpr GpuLocalBudget kSmall{.budget_bytes = 8 * kGiB + kHalf,
                                  .usage_bytes = 7 * kGiB,
                                  .dedicated_bytes = 8 * kGiB,
                                  .shared_bytes = kHalf};
  Expect(SharedFreeBytes(kSmall, 0, kHostFree, kMargin) == kHalf,
         "the shared limit bounds the cache below the free RAM");
  // What the cache and the prompt cache's pinned backing hold counts.
  Expect(
      SharedFreeBytes(kSmall, 4 * kGiB, kHostFree, kMargin) == kHalf - 4 * kGiB,
      "held bytes count against the shared limit");
  Expect(SharedFreeBytes(kSmall, kHalf, kHostFree, kMargin) == 0,
         "a spent shared limit leaves nothing");
  Expect(SharedFreeBytes(kSmall, kMax, kHostFree, kMargin) == 0,
         "an overdrawn shared limit must not wrap around");
  // Weights and state larger than the dedicated memory took shared memory.
  constexpr GpuLocalBudget kSpilled{.budget_bytes = 8 * kGiB + kHalf,
                                    .usage_bytes = 20 * kGiB,
                                    .dedicated_bytes = 8 * kGiB,
                                    .shared_bytes = kHalf};
  Expect(SharedFreeBytes(kSpilled, 0, kHostFree, kMargin) == kHalf - 12 * kGiB,
         "the budget left counts what spilled into shared memory");
  Expect(SharedFreeBytes({.budget_bytes = 8 * kGiB,
                          .usage_bytes = 9 * kGiB,
                          .shared_bytes = kHalf},
                         0, kHostFree, kMargin) == 0,
         "an overdrawn budget must not wrap around");
  // The RAM above the margin binds when it is the smallest.
  Expect(SharedFreeBytes(kSmall, 0, kMargin + 3 * kGiB, kMargin) == 3 * kGiB,
         "the RAM above the margin bounds the cache");
  Expect(SharedFreeBytes(kSmall, 0, kMargin - 1, kMargin) == 0,
         "RAM under the margin leaves nothing");
  // Without the shared size the budget and the RAM still bound it.
  constexpr GpuLocalBudget kUnknown{.budget_bytes = 30 * kGiB,
                                    .usage_bytes = 7 * kGiB};
  Expect(SharedFreeBytes(kUnknown, 4 * kGiB, 70 * kGiB, kMargin) == 23 * kGiB,
         "an unknown shared size leaves the budget as the bound");

  // GUFO_HOST_MARGIN_MIB: a plain number from 1024 up, else the default.
  using gufo::hip::ParseHostMarginMib;
  Expect(ParseHostMarginMib(nullptr) == kMargin, "no value keeps the default");
  Expect(ParseHostMarginMib("2560") == 2560ull << 20, "2560 MiB is taken");
  Expect(ParseHostMarginMib("1024") == kGiB, "1024 MiB is the least");
  Expect(ParseHostMarginMib("8192") == 8 * kGiB, "a larger margin is taken");
  for (const char* const bad :
       {"", "1023", "0", "-1", "2560MB", " 2560", "2.5", "99999999999"})
    Expect(ParseHostMarginMib(bad) == kMargin, "a bad value keeps the default");

  std::cout << "Admission memory checks passed.\n";
}
