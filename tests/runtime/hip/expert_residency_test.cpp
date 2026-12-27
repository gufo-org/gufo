#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>

#include "src/runtime/hip/expert_stream/residency.hpp"

namespace {

using gufo::expert_stream::ChooseGpuHeapRoom;
using gufo::expert_stream::ChooseResidency;
using gufo::expert_stream::DescribeResidency;
using gufo::expert_stream::GpuHeapSample;
using gufo::expert_stream::Residency;
using gufo::expert_stream::ResidencyDecision;
using gufo::ext::HostMemorySample;

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
constexpr std::uint64_t kReserve = 4 * kGiB;
constexpr std::uint64_t kModel = 57 * kGiB;  // NemoChonk Nano, all files

void Expect(bool condition, const char* message) {
  if (condition)
    return;
  std::cerr << message << '\n';
  std::abort();
}

ResidencyDecision Decide(std::optional<bool> stream, const GpuHeapSample& gpu,
                         const HostMemorySample& host,
                         std::uint64_t weights = kModel,
                         std::uint64_t reserve = kReserve,
                         std::uint64_t host_reserve = 0) {
  return ChooseResidency(stream, weights, reserve,
                         gufo::ext::PinnableBytes(host),
                         ChooseGpuHeapRoom(gpu, host), host_reserve);
}

bool Mentions(const ResidencyDecision& decision, const char* text) {
  return DescribeResidency(decision).find(text) != std::string::npos;
}

void TestSharedMemory() {
  // 128 GiB, the smallest BIOS reservation, a raised GTT limit.
  const GpuHeapSample gpu{
      .heap_free = 118 * kGiB, .vram_total = kGiB / 2, .gtt_total = 120 * kGiB};
  const HostMemorySample roomy{.available = 118 * kGiB, .total = 124 * kGiB};
  Expect(!ChooseGpuHeapRoom(gpu, roomy), "the host figure decides");
  Expect(Decide({}, gpu, roomy).residency == Residency::kResident, "fits");
  Expect(Decide(false, gpu, roomy).residency == Residency::kResident,
         "fits with false");
  const auto asked = Decide(true, gpu, roomy);
  Expect(asked.residency == Residency::kStreamed && asked.needed_bytes == 0,
         "true streams a model that fits");

  // The bound is exact, and free GPU memory does not move it.
  const HostMemorySample exact{.available = kModel + kReserve,
                               .total = 124 * kGiB};
  const HostMemorySample short_by_one{.available = kModel + kReserve - 1,
                                      .total = 124 * kGiB};
  Expect(Decide({}, gpu, exact).residency == Residency::kResident, "exact fit");
  const auto streamed = Decide({}, gpu, short_by_one);
  Expect(streamed.residency == Residency::kStreamed &&
             !streamed.limit_unproven &&
             streamed.needed_bytes == kModel + kReserve &&
             streamed.available_bytes == kModel + kReserve - 1,
         "too little memory streams");
  Expect(Mentions(streamed, "--stream-experts=false"), "names the option");
  const auto refused = Decide(false, gpu, short_by_one);
  Expect(refused.residency == Residency::kRefused, "false never streams");
  Expect(Mentions(refused, "the model needs 62464 MiB and 62463 MiB"),
         "the error has both figures");
  Expect(Decide({}, gpu, {}).residency == Residency::kResident,
         "an unknown host figure does not stream");
}

void TestBiosReservation() {
  // 96 of 128 GiB reserved: the host sees 31 GiB and GTT is half of that.
  const GpuHeapSample gpu{.heap_free = 95 * kGiB,
                          .vram_total = 96 * kGiB,
                          .vram_used = kGiB,
                          .gtt_total = 31 * kGiB / 2};
  const HostMemorySample host{.available = 28 * kGiB, .total = 31 * kGiB};
  const auto fits = Decide({}, gpu, host);
  Expect(fits.residency == Residency::kResident &&
             fits.available_bytes == 95 * kGiB,
         "a model that fits the reserved memory stays resident");
  Expect(Decide(false, gpu, host).residency == Residency::kResident,
         "and with false");

  // A cgroup limit does not count VRAM.
  HostMemorySample limited = host;
  limited.cgroup_available = 8 * kGiB;
  for (const auto charged :
       {std::optional<bool>{}, std::optional{true}, std::optional{false}}) {
    limited.gtt_charged = charged;
    Expect(Decide({}, gpu, limited).residency == Residency::kResident,
           "VRAM is outside the limit");
  }

  const auto big = Decide({}, gpu, host, 104 * kGiB, 2 * kGiB);
  Expect(
      big.residency == Residency::kStreamed && big.available_bytes == 95 * kGiB,
      "too large for the reserved memory");
  Expect(Decide(false, gpu, host, 104 * kGiB).residency == Residency::kRefused,
         "and refused with false");
  // Within the 4 GiB WeightAllocator keeps, weights would be host memory.
  Expect(Decide({}, gpu, host, 92 * kGiB, 2 * kGiB).residency ==
             Residency::kStreamed,
         "the dispatch reserve stays free");
  // Other processes' VRAM is not free, whatever HIP reports.
  GpuHeapSample busy = gpu;
  busy.vram_used = 60 * kGiB;
  Expect(Decide({}, busy, host).residency == Residency::kStreamed,
         "used VRAM counts");
  // A reservation below the GTT limit is not where weights go.
  GpuHeapSample small = gpu;
  small.vram_total = 15 * kGiB;
  Expect(!ChooseGpuHeapRoom(small, host), "the driver prefers GTT");
}

// What serving still needs of host memory after the load counts where the
// weights take host memory, and only there.
void TestHostReserve() {
  constexpr std::uint64_t kHostReserve = 6 * kGiB;
  const GpuHeapSample shared{
      .heap_free = 62 * kGiB, .vram_total = kGiB / 2, .gtt_total = 62 * kGiB};
  // 64 GiB: room for the model and its 4 GiB, not for serving.
  HostMemorySample host{.available = kModel + 5 * kGiB, .total = 63 * kGiB};
  Expect(Decide({}, shared, host).residency == Residency::kResident,
         "no host reserve asked for");
  const auto streamed =
      Decide({}, shared, host, kModel, kReserve, kHostReserve);
  Expect(streamed.residency == Residency::kStreamed &&
             streamed.needed_bytes == kModel + kHostReserve,
         "the host reserve streams");
  host.available = kModel + kHostReserve;
  Expect(Decide({}, shared, host, kModel, kReserve, kHostReserve).residency ==
             Residency::kResident,
         "exact fit");
  Expect(Decide({}, shared, host, kModel, kReserve, kGiB).needed_bytes ==
             kModel + kReserve,
         "a smaller one changes nothing");

  // Weights in memory the BIOS reserved leave the host's alone.
  const GpuHeapSample reserved{.heap_free = kModel + kReserve,
                               .vram_total = 64 * kGiB,
                               .gtt_total = 31 * kGiB};
  const HostMemorySample rest{.available = 28 * kGiB, .total = 63 * kGiB};
  Expect(Decide({}, reserved, rest, kModel, kReserve, kHostReserve).residency ==
             Residency::kResident,
         "VRAM needs no host reserve");

  // An uncharged cgroup limit: GTT, so host memory.
  HostMemorySample limited{.available = kModel + 5 * kGiB,
                           .cgroup_available = 31 * kGiB,
                           .total = 63 * kGiB,
                           .gtt_total = 62 * kGiB,
                           .gtt_charged = false,
                           .vram_total = kGiB / 2};
  Expect(Decide({}, shared, limited).residency == Residency::kResident,
         "fits outside the limit");
  Expect(
      Decide({}, shared, limited, kModel, kReserve, kHostReserve).residency ==
          Residency::kStreamed,
      "but not with the host reserve");
}

void TestCgroupLimit() {
  // The issue's case: a 32 GiB limit, plenty of free GPU memory.
  const GpuHeapSample gpu{
      .heap_free = 179 * kGiB, .vram_total = kGiB / 2, .gtt_total = 180 * kGiB};
  HostMemorySample host{.available = 178 * kGiB,
                        .cgroup_available = 31 * kGiB,
                        .total = 187 * kGiB,
                        .gtt_total = 180 * kGiB,
                        .vram_total = kGiB / 2};
  const auto unknown = Decide({}, gpu, host);
  Expect(unknown.residency == Residency::kStreamed && unknown.limit_unproven &&
             unknown.available_bytes == 31 * kGiB,
         "unmeasured charging streams");
  Expect(Mentions(unknown, "memory limit") &&
             Mentions(unknown, "--stream-experts=false"),
         "and says why");
  Expect(Decide(false, gpu, host).residency == Residency::kResident,
         "false loads under a limit that may not count");
  // LXCFS shows the limit as the host's memory.
  HostMemorySample container = host;
  container.available = 31 * kGiB;
  container.total = 32 * kGiB;
  container.meminfo_is_cgroup_view = true;
  Expect(Decide(false, gpu, container).residency == Residency::kResident,
         "also in a container");

  host.gtt_charged = false;
  Expect(Decide({}, gpu, host).residency == Residency::kResident,
         "an uncharged limit does not count");
  host.gtt_charged = true;
  const auto charged = Decide({}, gpu, host);
  Expect(charged.residency == Residency::kStreamed && !charged.limit_unproven,
         "a charged limit counts");
  Expect(Decide(false, gpu, host).residency == Residency::kRefused,
         "also with false");

  // Host memory and the GPU heap still count.
  host.gtt_charged.reset();
  HostMemorySample full = host;
  full.available = 40 * kGiB;
  const auto too_full = Decide(false, gpu, full);
  Expect(too_full.residency == Residency::kRefused &&
             too_full.available_bytes == 40 * kGiB,
         "the host is too full, and the error says so, not the limit");
  const auto both = Decide({}, gpu, full);
  Expect(both.residency == Residency::kStreamed && !both.limit_unproven,
         "the limit is not the reason then");
  // GTT other processes use is not free, whatever HIP reports.
  GpuHeapSample busy = gpu;
  busy.gtt_used = 140 * kGiB;
  const auto used = Decide(false, busy, host);
  Expect(used.residency == Residency::kRefused &&
             used.available_bytes == 40 * kGiB,
         "used GTT counts");
  // The pools are the current card's, not those the host sample read.
  HostMemorySample other_card = container;
  other_card.gtt_charged.reset();
  other_card.gtt_total = 8 * kGiB;
  other_card.vram_total = 16 * kGiB;
  Expect(Decide(false, gpu, other_card).residency == Residency::kResident,
         "another card's pools do not count");
  GpuHeapSample small = gpu;
  small.heap_free = kModel + kReserve - 1;
  Expect(Decide(false, small, host).residency == Residency::kRefused,
         "past the heap, weights are host memory the limit counts");
}

}  // namespace

int main() {
  TestSharedMemory();
  TestBiosReservation();
  TestHostReserve();
  TestCgroupLimit();
}
