#ifndef GUFO_MODELS_QWEN3_TTS_PREFIX_CACHE_HPP_
#define GUFO_MODELS_QWEN3_TTS_PREFIX_CACHE_HPP_

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <span>
#include <utility>
#include <vector>

/// Host-side helpers the HIP and NPU talkers share for reusing prompt state.
/// Reuse is exact only when the reused state is a pure function of the key,
/// so every key compares the inputs bit for bit.
namespace gufo::models::qwen3_tts {

/// The number of leading rows of `hidden_size` floats on which `left` and
/// `right` are bit-identical. Causal KV at row i depends only on rows
/// [0, i], so this many rows of a cached prefix can be reused.
[[nodiscard]] inline std::size_t CommonPrefixRows(std::span<const float> left,
                                                  std::size_t left_rows,
                                                  std::span<const float> right,
                                                  std::size_t right_rows,
                                                  std::size_t hidden_size) {
  std::size_t limit = std::min(left_rows, right_rows);
  if (hidden_size == 0) {
    return 0;
  }
  limit =
      std::min({limit, left.size() / hidden_size, right.size() / hidden_size});
  const std::size_t row_bytes = hidden_size * sizeof(float);
  std::size_t matched = 0;
  while (matched < limit &&
         std::memcmp(left.data() + (matched * hidden_size),
                     right.data() + (matched * hidden_size), row_bytes) == 0) {
    ++matched;
  }
  return matched;
}

/// The longest prefix of a `tokens`-row prompt that may be reused while still
/// leaving `minimum_suffix` rows to prefill, given `matched` reusable rows.
[[nodiscard]] constexpr std::size_t ReusablePrefixRows(
    std::size_t matched, std::size_t tokens,
    std::size_t minimum_suffix) noexcept {
  const std::size_t limit =
      tokens > minimum_suffix ? tokens - minimum_suffix : 0;
  return std::min(matched, limit);
}

/// Finds the first entry of a most-recently-used list for which `match`
/// holds, moves it to the front and returns it; null when none matches.
template<class Entry, class Match>
[[nodiscard]] Entry* MruFind(std::vector<Entry>& list, Match&& match) {
  const auto found = std::ranges::find_if(list, match);
  if (found == list.end()) {
    return nullptr;
  }
  std::rotate(list.begin(), found, std::next(found));
  return &list.front();
}

/// Inserts `entry` at the front of a most-recently-used list, then evicts
/// from the back while the list holds more than `maximum_entries` entries or
/// more than `maximum_bytes` by `bytes(entry)`. The new entry always stays,
/// so a single large entry behaves like the one-slot cache it replaces.
/// Returns the new front.
template<class Entry, class Bytes>
Entry& MruInsert(std::vector<Entry>& list, Entry entry,
                 std::size_t maximum_entries, std::size_t maximum_bytes,
                 Bytes&& bytes) {
  list.insert(list.begin(), std::move(entry));
  std::size_t total = 0;
  for (const Entry& kept : list) {
    total += bytes(kept);
  }
  while (list.size() > 1 &&
         (list.size() > maximum_entries || total > maximum_bytes)) {
    total -= bytes(list.back());
    list.pop_back();
  }
  return list.front();
}

/// Packs positions [0, tokens) of a `[heads, capacity, head_dim]` FP32 cache
/// into a `[heads, tokens, head_dim]` BF16 bit snapshot by dropping the low
/// 16 bits. Lossless when every value is BF16-representable, which holds for
/// the talker caches: K leaves RoPE rounded to BF16 and V is rounded first.
inline void PackKvPrefixBf16(const float* cache, std::uint16_t* snapshot,
                             std::size_t heads, std::size_t capacity,
                             std::size_t tokens, std::size_t head_dim) {
  for (std::size_t head = 0; head < heads; ++head) {
    const float* source = cache + (head * capacity * head_dim);
    std::uint16_t* destination = snapshot + (head * tokens * head_dim);
    for (std::size_t i = 0; i < tokens * head_dim; ++i) {
      destination[i] = static_cast<std::uint16_t>(
          std::bit_cast<std::uint32_t>(source[i]) >> 16U);
    }
  }
}

/// Restores positions [0, copy_tokens) of a `[heads, snapshot_tokens,
/// head_dim]` BF16 snapshot into a `[heads, capacity, head_dim]` FP32 cache.
inline void UnpackKvPrefixBf16(const std::uint16_t* snapshot, float* cache,
                               std::size_t heads, std::size_t capacity,
                               std::size_t snapshot_tokens,
                               std::size_t copy_tokens, std::size_t head_dim) {
  for (std::size_t head = 0; head < heads; ++head) {
    const std::uint16_t* source =
        snapshot + (head * snapshot_tokens * head_dim);
    float* destination = cache + (head * capacity * head_dim);
    for (std::size_t i = 0; i < copy_tokens * head_dim; ++i) {
      destination[i] =
          std::bit_cast<float>(static_cast<std::uint32_t>(source[i]) << 16U);
    }
  }
}

}  // namespace gufo::models::qwen3_tts

#endif  // GUFO_MODELS_QWEN3_TTS_PREFIX_CACHE_HPP_
