// The TP2 drafter placement: the rank with more headroom hosts the DSpark
// drafter, rank 0 on a tie, and no rank when the larger headroom cannot hold
// it. Both ranks compute it from the same exchanged pair, in either order of
// arrival, so they agree.

#include "runtime/tp_plan.h"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

constexpr std::uint64_t kGiB = 1ULL << 30;
int failures = 0;

void Check(bool pass, const char* label) {
  if (!pass) {
    std::fprintf(stderr, "tp_plan check failed: %s\n", label);
    ++failures;
  }
}

}  // namespace

int main() {
  const std::uint64_t drafter = 3 * kGiB;
  {
    const auto p = ds41_tp_place_drafter(12 * kGiB, 20 * kGiB, drafter);
    Check(p.fits && p.rank == 1, "more headroom on rank 1 takes the drafter");
  }
  {
    const auto p = ds41_tp_place_drafter(20 * kGiB, 12 * kGiB, drafter);
    Check(p.fits && p.rank == 0, "more headroom on rank 0 takes the drafter");
  }
  {
    const auto p = ds41_tp_place_drafter(9 * kGiB, 9 * kGiB, drafter);
    Check(p.fits && p.rank == 0, "a tie goes to rank 0");
  }
  {
    // The larger headroom is short of the drafter by one byte: none.
    const auto p = ds41_tp_place_drafter(drafter - 1, kGiB, drafter);
    Check(!p.fits, "no rank holds the drafter");
    Check(ds41_tp_drafter_event(p, drafter - 1, kGiB, drafter)
                  .find("drafter_rank=none") != std::string::npos,
          "the event names no rank");
  }
  {
    // Exactly enough fits.
    const auto p = ds41_tp_place_drafter(kGiB, drafter, drafter);
    Check(p.fits && p.rank == 1, "exactly the drafter's bytes fit");
  }
  {
    // Both ranks log the same event from the same pair.
    const auto p = ds41_tp_place_drafter(5 * kGiB, 7 * kGiB, drafter);
    const std::string event =
        ds41_tp_drafter_event(p, 5 * kGiB, 7 * kGiB, drafter);
    Check(event == "event=tp_drafter_placement drafter_rank=1 headroom_rank0=" +
                       std::to_string(5 * kGiB) +
                       " headroom_rank1=" + std::to_string(7 * kGiB) +
                       " drafter_bytes=" + std::to_string(drafter),
          "the event carries the choice and its inputs");
  }
  if (failures == 0) {
    std::printf("tp_plan_test: ok\n");
  }
  return failures == 0 ? 0 : 1;
}
