// CPU contracts of the Qwen3-TTS prompt-state caches: bitwise prefix keys,
// the reusable-prefix cap, most-recently-used order with count and byte
// bounds, and the lossless BF16 KV snapshot layout.
#include "src/models/qwen3_tts/prefix_cache.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace tts = gufo::models::qwen3_tts;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL qwen3_tts_prefix_cache_test: " << message << '\n';
    std::exit(1);
  }
}

float Bf16(float value) {
  // Round to nearest even, as the talker kernels do.
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t rounded = bits + 0x7FFFU + ((bits >> 16U) & 1U);
  return std::bit_cast<float>(rounded & 0xFFFF0000U);
}

void CheckCommonPrefixRows() {
  constexpr std::size_t hidden = 4;
  std::vector<float> left(5 * hidden);
  for (std::size_t i = 0; i < left.size(); ++i) {
    left[i] = static_cast<float>(i) * 0.25F;
  }
  std::vector<float> right = left;
  Check(tts::CommonPrefixRows(left, 5, right, 5, hidden) == 5, "equal rows");
  Check(tts::CommonPrefixRows(left, 3, right, 5, hidden) == 3,
        "bounded by the shorter row count");
  right[(2 * hidden) + 3] = std::nextafter(right[(2 * hidden) + 3], 10.0F);
  Check(tts::CommonPrefixRows(left, 5, right, 5, hidden) == 2,
        "one ulp in the last column ends the prefix");
  right = left;
  right[hidden] = -0.0F;
  left[hidden] = 0.0F;
  Check(tts::CommonPrefixRows(left, 5, right, 5, hidden) == 1,
        "signed zeros differ bitwise, so they miss rather than alias");
  Check(tts::CommonPrefixRows(left, 5, right, 5, 0) == 0, "zero width");
  Check(tts::CommonPrefixRows(left, 9, left, 9, hidden) == 5,
        "row count past the span is clamped to the data");
}

void CheckReusablePrefixRows() {
  Check(tts::ReusablePrefixRows(10, 10, 1) == 9, "keep one row to prefill");
  Check(tts::ReusablePrefixRows(3, 10, 1) == 3, "matched rows bound it");
  Check(tts::ReusablePrefixRows(10, 10, 4) == 6, "NPU suffix of four rows");
  Check(tts::ReusablePrefixRows(10, 3, 4) == 0, "short prompt reuses none");
  Check(tts::ReusablePrefixRows(10, 4, 4) == 0, "exactly the suffix");
}

struct Entry {
  int key{0};
  std::size_t bytes{0};
};

void CheckMru() {
  std::vector<Entry> list;
  const auto bytes = [](const Entry& entry) { return entry.bytes; };
  for (int key = 0; key < 4; ++key) {
    tts::MruInsert(list, Entry{key, 10}, 3, 1000, bytes);
  }
  Check(list.size() == 3 && list[0].key == 3 && list[1].key == 2 &&
            list[2].key == 1,
        "count bound evicts the least recently used");
  Entry* hit = tts::MruFind(list, [](const Entry& e) { return e.key == 1; });
  Check(hit == &list.front() && list[0].key == 1 && list[1].key == 3 &&
            list[2].key == 2,
        "a hit moves to the front and keeps the others in order");
  Check(
      tts::MruFind(list, [](const Entry& e) { return e.key == 9; }) == nullptr,
      "a miss changes nothing");
  Check(list[0].key == 1 && list[1].key == 3, "order after a miss");

  tts::MruInsert(list, Entry{7, 985}, 3, 1000, bytes);
  Check(list.size() == 2 && list[0].key == 7 && list[1].key == 1,
        "byte bound evicts from the back");
  tts::MruInsert(list, Entry{8, 5000}, 3, 1000, bytes);
  Check(list.size() == 1 && list[0].key == 8,
        "an entry over the byte bound stays alone");
}

void CheckKvSnapshot() {
  constexpr std::size_t heads = 3;
  constexpr std::size_t capacity = 9;
  constexpr std::size_t tokens = 5;
  constexpr std::size_t copy_tokens = 4;
  constexpr std::size_t head_dim = 6;
  std::vector<float> cache(heads * capacity * head_dim);
  for (std::size_t i = 0; i < cache.size(); ++i) {
    const float scale = std::ldexp(1.0F, static_cast<int>(i % 40) - 20);
    cache[i] = Bf16(std::sin(static_cast<float>(i) * 0.7F) * scale);
  }
  cache[5] = -0.0F;
  cache[7] = std::numeric_limits<float>::infinity();
  std::vector<std::uint16_t> snapshot(heads * tokens * head_dim);
  tts::PackKvPrefixBf16(cache.data(), snapshot.data(), heads, capacity, tokens,
                        head_dim);
  std::vector<float> restored(cache.size(), 99.0F);
  tts::UnpackKvPrefixBf16(snapshot.data(), restored.data(), heads, capacity,
                          tokens, copy_tokens, head_dim);
  for (std::size_t head = 0; head < heads; ++head) {
    for (std::size_t position = 0; position < capacity; ++position) {
      for (std::size_t d = 0; d < head_dim; ++d) {
        const std::size_t index =
            (((head * capacity) + position) * head_dim) + d;
        if (position < copy_tokens) {
          Check(std::bit_cast<std::uint32_t>(restored[index]) ==
                    std::bit_cast<std::uint32_t>(cache[index]),
                "BF16 snapshot restores BF16 values bit for bit");
        } else {
          Check(restored[index] == 99.0F,
                "restore writes only the copied positions");
        }
      }
    }
  }
}

}  // namespace

int main() {
  CheckCommonPrefixRows();
  CheckReusablePrefixRows();
  CheckMru();
  CheckKvSnapshot();
  std::cout << "PASS qwen3_tts_prefix_cache_test\n";
  return 0;
}
