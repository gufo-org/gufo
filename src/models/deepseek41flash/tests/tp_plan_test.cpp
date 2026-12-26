// The TP2 drafter placement: the rank with more headroom hosts the DSpark
// drafter, rank 0 on a tie, streaming experts to make room if it may, and no
// rank when neither can hold it. Both ranks compute it from the same exchanged
// pair, in either order of arrival, so they agree.

#include "runtime/tp_plan.h"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

constexpr std::int64_t kGiB = 1LL << 30;
int failures = 0;

// A rank told to keep its experts resident, and one that may stream them.
ds41_tp_rank_room Keeps(std::int64_t headroom) {
  return {headroom, 0};
}
ds41_tp_rank_room Streams(std::int64_t headroom, std::int64_t streamed) {
  return {headroom, streamed};
}

void Check(bool pass, const char* label) {
  if (!pass) {
    std::fprintf(stderr, "tp_plan check failed: %s\n", label);
    ++failures;
  }
}

}  // namespace

int main() {
  const std::int64_t drafter = 3 * kGiB;
  {
    const auto p =
        ds41_tp_place_drafter(Keeps(12 * kGiB), Keeps(20 * kGiB), drafter);
    Check(p.fits && p.rank == 1, "more headroom on rank 1 takes the drafter");
  }
  {
    const auto p =
        ds41_tp_place_drafter(Keeps(20 * kGiB), Keeps(12 * kGiB), drafter);
    Check(p.fits && p.rank == 0, "more headroom on rank 0 takes the drafter");
  }
  {
    const auto p =
        ds41_tp_place_drafter(Keeps(9 * kGiB), Keeps(9 * kGiB), drafter);
    Check(p.fits && p.rank == 0, "a tie goes to rank 0");
  }
  {
    // The larger headroom is short of the drafter by one byte: none.
    const auto p =
        ds41_tp_place_drafter(Keeps(drafter - 1), Keeps(kGiB), drafter);
    Check(!p.fits, "no rank holds the drafter");
    Check(ds41_tp_drafter_event(p, Keeps(drafter - 1), Keeps(kGiB), drafter)
                  .find("drafter_rank=none") != std::string::npos,
          "the event names no rank");
  }
  {
    // Exactly enough fits.
    const auto p = ds41_tp_place_drafter(Keeps(kGiB), Keeps(drafter), drafter);
    Check(p.fits && p.rank == 1, "exactly the drafter's bytes fit");
  }
  {
    // Both ranks log the same event from the same pair.
    const auto p =
        ds41_tp_place_drafter(Keeps(5 * kGiB), Keeps(7 * kGiB), drafter);
    const std::string event =
        ds41_tp_drafter_event(p, Keeps(5 * kGiB), Keeps(7 * kGiB), drafter);
    Check(event == "event=tp_drafter_placement drafter_rank=1 headroom_rank0=" +
                       std::to_string(5 * kGiB) +
                       " headroom_rank1=" + std::to_string(7 * kGiB) +
                       " drafter_bytes=" + std::to_string(drafter),
          "the event carries the choice and its inputs");
  }
  {
    // An uneven pair: rank 0 lacks 20 GiB for its share and streams, rank 1
    // holds its share with room to spare.
    const auto p =
        ds41_tp_place_drafter(Streams(-20 * kGiB, 110 * kGiB),
                              Streams(35 * kGiB, 165 * kGiB), drafter);
    Check(p.fits && p.rank == 1, "the rank that need not stream drafts");
  }
  {
    // Both stream: the drafter goes where fewer experts are left out.
    const auto p =
        ds41_tp_place_drafter(Streams(-20 * kGiB, 110 * kGiB),
                              Streams(-25 * kGiB, 105 * kGiB), drafter);
    Check(p.fits && p.rank == 0, "the rank that lacks less drafts");
  }
  {
    // Rank 0 has more headroom but must keep its experts and lacks room;
    // rank 1 streams a little more instead.
    const auto p = ds41_tp_place_drafter(Keeps(2 * kGiB),
                                         Streams(-kGiB, 100 * kGiB), drafter);
    Check(p.fits && p.rank == 1, "the other rank streams to make room");
  }
  {
    // A rank short of its share that may not stream holds nothing more.
    const auto p =
        ds41_tp_place_drafter(Keeps(-kGiB), Keeps(-2 * kGiB), drafter);
    Check(!p.fits, "no rank may stream");
    Check(ds41_tp_drafter_event(p, Keeps(-kGiB), Keeps(-2 * kGiB), drafter)
                  .find(" headroom_rank0=-" + std::to_string(kGiB)) !=
              std::string::npos,
          "the event shows what a rank lacks");
  }
  if (failures == 0) {
    std::printf("tp_plan_test: ok\n");
  }
  return failures == 0 ? 0 : 1;
}
