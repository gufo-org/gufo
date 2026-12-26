#include "src/runtime/hip/expert_stream/store_setup.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <utility>

namespace gufo::expert_stream {

bool FindPiece(const Shard* shards, uint32_t n_shards, uint64_t abs_offset,
               uint64_t bytes, uint32_t experts, Piece* piece,
               uint64_t stride) {
  if (!piece || !experts || !bytes || bytes % experts)
    return false;
  Piece found;
  found.bytes = bytes / experts;
  found.stride = stride ? stride : found.bytes;
  if (found.stride < found.bytes)
    return false;
  // From the first expert's bytes to the end of the last one's.
  const uint64_t span = (experts - 1) * found.stride + found.bytes;
  for (uint32_t s = 0; s < n_shards; ++s) {
    const uint64_t start = shards[s].offset;
    if (abs_offset >= start && abs_offset - start <= shards[s].size &&
        span <= shards[s].size - (abs_offset - start)) {
      found.file = shards[s].file;
      found.offset = abs_offset - start;
      break;
    }
  }
  if (found.file == platform::kInvalidFile)
    return false;
  *piece = found;
  return true;
}

std::vector<Ranked> RankingFromOrder(const uint16_t* order, size_t n,
                                     uint32_t stride) {
  std::vector<Ranked> ranked;
  ranked.reserve(n);
  for (size_t i = 0; i < n; ++i)
    ranked.push_back(
        {order[i] / stride, order[i] % stride, static_cast<uint64_t>(n - i)});
  return ranked;
}

bool ReadHistogramRanking(const char* path, const std::string& magic,
                          uint32_t layers, uint32_t experts,
                          std::vector<Ranked>* out) {
  std::ifstream in(path);
  std::string first;
  if (!std::getline(in, first) || first != magic)
    return false;
  std::vector<bool> seen(static_cast<size_t>(layers) * experts);
  std::vector<Ranked> ranked;
  std::string line;
  while (std::getline(in, line)) {
    uint32_t layer = 0, expert = 0;
    uint64_t count = 0;
    std::string extra;
    std::istringstream row(line);
    if (!(row >> layer >> expert >> count) || (row >> extra))
      return false;
    if (layer >= layers || expert >= experts || !count ||
        seen[static_cast<size_t>(layer) * experts + expert])
      return false;
    seen[static_cast<size_t>(layer) * experts + expert] = true;
    ranked.push_back({layer, expert, count});
  }
  if (!in.eof())
    return false;
  std::sort(ranked.begin(), ranked.end(), [](const Ranked& a, const Ranked& b) {
    if (a.count != b.count)
      return a.count > b.count;
    return a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert;
  });
  *out = std::move(ranked);
  return true;
}

bool FitAvailable(Store* store, uint64_t available, uint64_t headroom) {
  if (!store)
    return false;
  const uint64_t cached = store->GetStats().cache_bytes;
  return store->Fit(cached + (available > headroom ? available - headroom : 0));
}

}  // namespace gufo::expert_stream
