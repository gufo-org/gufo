// The TP2 drafter placement: the rank with more headroom hosts the DSpark
// drafter, rank 0 on a tie, streaming experts to make room if it may, and no
// rank when neither can hold it. Both ranks compute it from the same exchanged
// pair, in either order of arrival, so they agree. The same holds for the split
// of the experts' rows, which follows the ranks' memory.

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
  {
    // 80 MiB of routed experts a gate and up row, so 10 GiB a block of 128; a
    // token reads three times as much of it as of a shared row. The down rows
    // are free here: the cases below look at the gate and up rows alone.
    const ds41_tp_row_bytes bytes{
        .routed_memory = 80ULL << 20, .routed_token = 3, .shared_token = 1};
    const auto rows = [&](std::int64_t rank0, std::int64_t rank1) {
      return ds41_tp_split_rows(rank0 * kGiB, rank1 * kGiB, bytes);
    };
    const auto is = [](const ds41_tp_rows& r, std::uint64_t routed,
                       std::uint64_t shared) {
      return r.routed == routed && r.shared == shared;
    };
    Check(is(rows(5, 60), 1152, 1152),
          "ranks that hold their halves keep them");
    Check(is(rows(-5, 60), 1024, 1536), "one block covers 5 GiB");
    Check(is(rows(60, -5), 1280, 768), "and the other way round");
    Check(is(rows(-15, 60), 896, 1920), "two blocks cover 15 GiB");
    Check(is(rows(-29, 34), 768, 2304),
          "three blocks at most, for all shared rows");
    Check(is(rows(-90, 90), 768, 2304), "a third of the rows stays");
    Check(is(rows(-29, 28), 896, 1920), "the larger rank keeps its own share");
    Check(is(rows(-30, 5), 1024, 1536),
          "it may lack less than the smaller one");
    Check(is(rows(-10, -5), 1152, 1152), "no move that only swaps the ranks");
    Check(is(rows(-20, -20), 1152, 1152), "equal ranks keep halves");
    const ds41_tp_rows wide = rows(-29, 34);
    Check(wide.widest_routed() == 1536 && wide.widest_shared() == 2304,
          "exchange blocks take the wider rank's rows");
  }
  {
    // The same with down projections of 2 GiB a block.
    const ds41_tp_row_bytes bytes{.routed_memory = 80ULL << 20,
                                  .down_memory = 16ULL << 20,
                                  .routed_token = 300,
                                  .down_token = 60,
                                  .shared_token = 100};
    const auto is = [&](std::int64_t rank0, std::int64_t rank1,
                        const ds41_tp_rows& want) {
      const ds41_tp_rows r =
          ds41_tp_split_rows(rank0 * kGiB, rank1 * kGiB, bytes);
      return r.routed == want.routed && r.shared == want.shared &&
             r.down == want.down;
    };
    Check(is(5, 60, {1152, 1152, 2560}), "nothing lacks, nothing moves");
    Check(is(-31, 33, {768, 2304, 2432}), "a down block covers the last GiB");
    Check(is(33, -31, {1536, 0, 2688}), "and the other way round");
    Check(is(-31, 31, {768, 2304, 2560}),
          "down rows never make the larger rank stream");
    Check(is(-24, 25, {896, 2048, 2304}),
          "down rows cover what a gate and up block would not fit");
    Check(is(-90, 90, {768, 2304, 2176}), "three down blocks at most");
    Check(is(-1, 5, {1152, 1280, 2432}), "a small gap moves down rows only");
  }
  {
    Check(ds41_tp_engram_columns(100, 100, 24) == 12, "equal drives read half");
    Check(ds41_tp_engram_columns(175000, 19500, 24) == 22,
          "a slow rank 1 reads its share");
    Check(ds41_tp_engram_columns(1, 1000000, 24) == 1 &&
              ds41_tp_engram_columns(1000000, 1, 24) == 23,
          "each rank reads some");
    Check(ds41_tp_engram_columns(0, 500, 24) == 12, "an unmeasured drive");
    Check(ds41_tp_engram_decode_columns(98157, 22946, 24) == 24 &&
              ds41_tp_engram_decode_columns(22946, 98157, 24) == 0,
          "a much faster drive reads a small pass alone");
    Check(ds41_tp_engram_decode_columns(120, 90, 24) ==
                  ds41_tp_engram_columns(120, 90, 24) &&
              ds41_tp_engram_decode_columns(0, 500, 24) == 12,
          "similar drives share a small pass");
  }
  {
    /* Steps that may score behind a ticket: a prompt pass's one group and each
     * group of a verification must be of few rows. */
    bool prompt = true, verification = true;
    for (std::uint32_t n = 1; n <= 9; ++n) {
      prompt = prompt && ds41_scores_beside(n, false, 8) == (n <= 4);
      verification = verification && ds41_scores_beside(n, true, 8) == (n <= 8);
      for (std::uint32_t t0 = 0; t0 < n;) {
        const auto group = ds41_next_score_group(t0, n, n, 4);
        verification = verification && group.few && group.rows >= 1 &&
                       group.rows <= kScoreFewRows;
        t0 += group.rows;
      }
      prompt = prompt && ds41_next_score_group(0, n, n, 480).few == (n <= 4) &&
               ds41_next_score_group(0, n, n, 480).rows == n;
    }
    Check(prompt, "a prompt step of 5 to 8 rows scores as an ordinary launch");
    Check(verification, "a verification scores in groups of few rows");
  }
  {
    /* A rank's rows take the score kernels of the undivided pass, at every
     * length and at the group sizes of several contexts. */
    std::size_t other = 0, uncovered = 0, long_groups = 0;
    for (const std::uint32_t limit : {48u, 112u, 240u, 480u, 992u, 1984u})
      for (std::uint32_t n = 1; n <= 8192; ++n) {
        const std::uint32_t last = (n - 1) / limit * limit;
        const bool short_last = n - last <= kScoreFewRows;
        const std::uint32_t split = n >= 512 ? ds41_tp_pass_split(n) : n;
        std::uint32_t next = 0;
        for (const std::uint32_t end : {split, n})
          for (std::uint32_t t0 = next; t0 < end; next = t0) {
            const auto group = ds41_next_score_group(t0, end, n, limit);
            if (group.rows == 0)
              break;
            long_groups += group.rows > limit;
            /* No group holds rows of both kinds. */
            other += group.few != (short_last && t0 >= last) ||
                     group.few != (short_last && t0 + group.rows > last);
            t0 += group.rows;
          }
        uncovered += next != n;
      }
    Check(other == 0, "a divided pass scores each row as the undivided one");
    Check(uncovered == 0 && long_groups == 0, "the groups cover the pass");
  }
  if (failures == 0) {
    std::printf("tp_plan_test: ok\n");
  }
  return failures == 0 ? 0 : 1;
}
