#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_PLAN_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_PLAN_H_

#include <algorithm>
#include <cstdint>
#include <string>

/* Rank 0's rows of a prefill pass of n rows whose per-row work the ranks
 * divide: about half, a multiple of the batched kernels' 128 rows. */
inline uint32_t ds41_tp_pass_split(uint32_t n) {
  return (n / 2 + 127) / 128 * 128;
}

/* The index scores of up to this many rows take the FP32 kernels of decode
 * steps. The matrix cores score more rows from FP16 queries, so nearly every
 * score differs, by about 2e-4 of the largest. */
inline constexpr uint32_t kScoreFewRows = 4;

/* The next group of index scores from row t0 to at most `end`, of a pass of n
 * rows that is scored in groups of up to `limit` rows. */
struct ds41_score_group {
  uint32_t rows = 0;
  bool few = false;  // takes the kernels for kScoreFewRows rows
};
/* A row takes the kernel that it has in the undivided pass, whose groups start
 * at row 0, also when t0 and `end` bound one rank's share: only the pass's own
 * last group can be short. */
inline ds41_score_group ds41_next_score_group(uint32_t t0, uint32_t end,
                                              uint32_t n, uint32_t limit) {
  const uint32_t tail = n % limit;
  const uint32_t body =
      limit > kScoreFewRows && tail <= kScoreFewRows ? n - tail : n;
  const uint32_t stop = t0 < body ? std::min(end, body) : end;
  return {std::min(limit, stop - t0), limit <= kScoreFewRows || t0 >= body};
}

/* Whether a step of n rows can score behind the launches it runs beside q_b:
 * only the kernels for a few rows can. A verification scores in groups of
 * those, a prompt pass all its rows in one. */
inline bool ds41_scores_beside(uint32_t n, bool verification,
                               uint32_t decode_rows) {
  return n <= (verification ? decode_rows : kScoreFewRows);
}

/* The rows of each split weight that TP2 rank 0 computes; rank 1 computes
 * the rest. Every split is a contiguous row range of its tensor, so each
 * rank's output columns are those the whole tensor would give, and the
 * pair gathers them (never sums partials). A split keeps a kernel's choice
 * of path: halves stay multiples of 256 rows where the batched FP16 matrix
 * cores need it, hence the uneven vocabulary. Every other weight is whole on
 * both ranks. */
struct ds41_tp_split {
  /* Attention heads per rank (q_b rows of 512 per head, and their sinks). */
  static constexpr uint32_t kHeads = 32;
  /* attn_output_a: the LoRA groups of rank 0's heads, 4 of 8 x 1024 rows. */
  static constexpr uint64_t kOutputARows = 4096;
  /* attn_output_b, and both down projections when the ranks take half:
   * model-dim output rows. */
  static constexpr uint64_t kDimRows = 2560;
  /* The intermediate rows (2304) of the routed and of the shared expert's
   * gate and up when both ranks take half (ds41_tp_rows may move some). */
  static constexpr uint64_t kFfRows = 2304;
  static constexpr uint64_t kHalfFfRows = kFfRows / 2;
  /* The weights that both ranks hold whole, but of which a decode pass reads
   * only some rows on each: rank 0 takes these of attn_q_a, and rank 1 the
   * other 256 and attn_kv's 512; and these of the 24 rows of each state
   * mix. */
  static constexpr uint32_t kInputRows = 768;
  static constexpr uint32_t kMixRows = 12;
  /* The output head: 129280 = 64768 + 64512 vocabulary rows, 256-aligned. */
  static constexpr uint64_t kVocabRows = 64768;
};

/* Rank `rank`'s first row and row count of a split with `rank0` rows of
 * `rows`. */
inline uint64_t ds41_tp_first(uint64_t rank0, uint32_t rank) {
  return rank == 0 ? 0 : rank0;
}
inline uint64_t ds41_tp_count(uint64_t rank0, uint64_t rows, uint32_t rank) {
  return rank == 0 ? rank0 : rows - rank0;
}

/* The expert rows rank 0 computes. The routed experts are nearly all of the
 * model, so a pair with unequal memory moves their rows to the larger rank
 * instead of reading them from the smaller one's SSD, and shared expert rows,
 * up to all of them, the other way, which keeps both ranks' decode work even.
 */
struct ds41_tp_rows {
  /* Gate and up, of the routed experts and of the shared one. */
  uint64_t routed = ds41_tp_split::kHalfFfRows;
  uint64_t shared = ds41_tp_split::kHalfFfRows;
  /* Both down projections: a rank adds up its columns of their outputs. */
  uint64_t down = ds41_tp_split::kDimRows;

  /* The wider rank's rows: an exchange's blocks have its size. */
  uint64_t widest_routed() const {
    return std::max(routed, ds41_tp_split::kFfRows - routed);
  }
  uint64_t widest_shared() const {
    return std::max(shared, ds41_tp_split::kFfRows - shared);
  }
};

/* Rank 0's columns of a token's `columns` Engram rows, for the random reads per
 * second each rank's drive did while loading. Both hold the whole table, so
 * each reads some columns and the pair gathers them: a slow drive then delays
 * a new prompt by its share of the reads only. Each rank reads at least one. */
inline uint32_t ds41_tp_engram_columns(uint64_t reads0, uint64_t reads1,
                                       uint32_t columns) {
  if (reads0 == 0 || reads1 == 0)
    return columns / 2;
  const double share = (double)reads0 / ((double)reads0 + (double)reads1);
  return std::clamp<uint32_t>((uint32_t)(share * columns + 0.5), 1,
                              columns - 1);
}

/* The same in a pass of a few tokens, which has less than a layer's time to
 * read its rows and waits for the slowest: a drive that reads less than two
 * thirds of the other's rate reads none of them. */
inline uint32_t ds41_tp_engram_decode_columns(uint64_t reads0, uint64_t reads1,
                                              uint32_t columns) {
  if (reads0 != 0 && reads1 != 0) {
    if (reads0 / 3 > reads1 / 2)
      return columns;
    if (reads1 / 3 > reads0 / 2)
      return 0;
  }
  return ds41_tp_engram_columns(reads0, reads1, columns);
}

/* What one row costs, over all layers. */
struct ds41_tp_row_bytes {
  /* Memory: a gate and up row of every routed expert, and a row of every down
   * projection. */
  uint64_t routed_memory = 0;
  uint64_t down_memory = 0;
  /* Read for one token: the same rows of its experts, and a gate and up row of
   * the shared expert. */
  uint64_t routed_token = 0;
  uint64_t down_token = 0;
  uint64_t shared_token = 0;
};

/* The free memory a rank offers the drafter, exchanged as these bytes. */
struct ds41_tp_rank_room {
  /* Beside its whole share of the target, its sessions and its scratch:
   * negative by what that share lacks, on a rank that must stream experts. */
  int64_t headroom = 0;
  /* Beside the same without the routed experts, which the drafter may push
   * out to the SSD: 0 on a rank told to keep them resident. */
  int64_t streamed = 0;
};

/* Where a TP2 pair runs the DSpark drafter. Both ranks hold half of every
 * target weight; the drafter is whole on one rank. The ranks exchange their
 * room, so both make the same choice from the same numbers. */
struct ds41_tp_drafter_placement {
  /* The rank that holds and runs the drafter; meaningless unless `fits`. */
  uint32_t rank = 0;
  /* The chosen rank holds the drafter, streaming experts to make room if it
   * may. When neither can, the pair does not start. */
  bool fits = false;
};

/* The rank with more headroom takes the drafter, rank 0 on a tie: the pair
 * waits for the rank that reads more experts, so the drafter goes where the
 * fewest are left out. The other rank takes it when that one cannot hold
 * `drafter_bytes`. */
inline ds41_tp_drafter_placement ds41_tp_place_drafter(
    const ds41_tp_rank_room& room0, const ds41_tp_rank_room& room1,
    uint64_t drafter_bytes) {
  const auto holds = [&](const ds41_tp_rank_room& room) {
    const int64_t most =
        room.headroom > room.streamed ? room.headroom : room.streamed;
    return most >= 0 && (uint64_t)most >= drafter_bytes;
  };
  ds41_tp_drafter_placement placement;
  placement.rank = room1.headroom > room0.headroom ? 1 : 0;
  placement.fits = holds(placement.rank == 0 ? room0 : room1);
  if (!placement.fits && holds(placement.rank == 0 ? room1 : room0)) {
    placement.rank = 1 - placement.rank;
    placement.fits = true;
  }
  return placement;
}

/* The row split for ranks with this headroom beside their equal shares (and
 * the drafter, on its rank). While a rank lacks memory for its experts, rows
 * move to the other in the kernels' blocks of 128, as long as that one keeps
 * room or at least lacks less. No rank goes below a third of the gate and up
 * rows: past that the shared expert cannot even out the decode work. Rows of
 * the down projections, whose blocks are a quarter of that size, then cover
 * what is left, but never make a rank stream that need not. Both ranks compute
 * it from the same numbers. */
inline ds41_tp_rows ds41_tp_split_rows(int64_t headroom0, int64_t headroom1,
                                       const ds41_tp_row_bytes& bytes) {
  constexpr uint64_t kBlock = 128;
  constexpr uint64_t kHalf = ds41_tp_split::kHalfFfRows;
  constexpr uint64_t kMostMoved = kHalf - ds41_tp_split::kFfRows / 3;
  /* The outputs of half a prompt pass (4,096 rows, FP32) fit one exchange. */
  constexpr uint64_t kMostDownMoved = 384;
  const bool to_rank0 = headroom1 < headroom0;
  int64_t giver = to_rank0 ? headroom1 : headroom0;
  int64_t taker = to_rank0 ? headroom0 : headroom1;
  const int64_t block = (int64_t)(kBlock * bytes.routed_memory);
  uint64_t moved = 0;
  while (giver < 0 && moved < kMostMoved &&
         taker - block >= std::min<int64_t>(0, giver + block)) {
    giver += block;
    taker -= block;
    moved += kBlock;
  }
  const int64_t down_block = (int64_t)(kBlock * bytes.down_memory);
  uint64_t down_moved = 0;
  while (giver < 0 && down_moved < kMostDownMoved &&
         taker - down_block >= (taker < 0 ? giver + down_block : 0)) {
    giver += down_block;
    taker -= down_block;
    down_moved += kBlock;
  }
  const uint64_t token =
      moved * bytes.routed_token + down_moved * bytes.down_token;
  if (token == 0 || bytes.shared_token == 0)
    return {};
  const uint64_t back = std::min<uint64_t>(
      kHalf, (token / bytes.shared_token + kBlock / 2) / kBlock * kBlock);
  constexpr uint64_t kDown = ds41_tp_split::kDimRows;
  return to_rank0
             ? ds41_tp_rows{kHalf + moved, kHalf - back, kDown + down_moved}
             : ds41_tp_rows{kHalf - moved, kHalf + back, kDown - down_moved};
}

/* The placement as a log event's fields, for both ranks to log the same. */
inline std::string ds41_tp_drafter_event(const ds41_tp_drafter_placement& p,
                                         const ds41_tp_rank_room& room0,
                                         const ds41_tp_rank_room& room1,
                                         uint64_t drafter_bytes) {
  return "event=tp_drafter_placement drafter_rank=" +
         (p.fits ? std::to_string(p.rank) : std::string("none")) +
         " headroom_rank0=" + std::to_string(room0.headroom) +
         " headroom_rank1=" + std::to_string(room1.headroom) +
         " drafter_bytes=" + std::to_string(drafter_bytes);
}

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_PLAN_H_
