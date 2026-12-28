// Host bookkeeping for grouped experts, decode and verification. No HIP.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace gufo::models::nemochonk {

// Expert adapters use the grouped decode kernels even for a wide prompt.
// Keep all slots of a token together, in the original token order.
inline constexpr int kExpertChunkRows = 16;

template<class Run>
void ForEachExpertChunk(int rows, Run&& run) {
  for (int first = 0; first < rows; first += kExpertChunkRows)
    run(first, std::min(rows - first, kExpertChunkRows));
}

// A lane keeps its original offset in the device log even if another lane
// fails or is accepted first.
template<class State>
struct BatchLane {
  State* s;
  int row0;
  int rows;
  std::size_t pos0;
};

// Both acceptance and a late sampling failure consume exactly one lane. Do
// not commit a failed lane's history, recurrent state or draft rows.
template<class State>
std::optional<BatchLane<State>> TakeVerification(
    std::vector<BatchLane<State>>& pending, State& state) {
  const auto it = std::ranges::find(pending, &state, &BatchLane<State>::s);
  if (it == pending.end())
    return std::nullopt;
  const auto lane = *it;
  pending.erase(it);
  return lane;
}

// LanesPass validates contiguous, nonempty row ranges and the output size
// before any writes. Stock has no flags: clear a reused outcome buffer too.
template<class State>
bool CollectLaneFailures(std::span<const BatchLane<State>> lanes,
                         std::span<const std::uint32_t> flags,
                         std::span<bool> failures) {
  if (flags.empty()) {
    std::ranges::fill(failures, false);
    return false;
  }
  bool any = false;
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    const auto rows = flags.subspan(lanes[i].row0, lanes[i].rows);
    const bool failed =
        std::ranges::any_of(rows, [](auto f) { return f != 0; });
    if (!failures.empty())
      failures[i] = failed;
    any |= failed;
  }
  return any;
}

}  // namespace gufo::models::nemochonk
