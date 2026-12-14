#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_ENGRAM_ROW_CACHE_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_ENGRAM_ROW_CACHE_H_

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>

/* Raw Engram rows kept in host memory. The table stays on the SSD and each
 * row (176 bytes in Q5_K) costs one 4 KiB page read; prompts and decoding
 * look up the same frequent n-grams again, and a run of small reads slows a
 * DRAM-less drive's large expert reads for about a minute. Holding the rows
 * themselves keeps 23 times more of them than the page cache would in the
 * same memory. Rows are immutable, so a hit returns the bytes a read would.
 * Four ways per set, replaced in insertion order, one spin flag per set. */
class EngramRowCache {
public:
  static constexpr uint32_t kWays = 4;

  /* Every byte is written here, so the memory is resident before the expert
   * cache sizes itself from what is free. */
  EngramRowCache(uint64_t bytes, uint64_t row_bytes) : row_bytes_(row_bytes) {
    const uint64_t per_set = kWays * (row_bytes + sizeof(int64_t)) + 2;
    uint64_t sets = 1;
    while (sets * 2 * per_set <= bytes)
      sets *= 2;
    mask_ = sets - 1;
    keys_.reset(new int64_t[sets * kWays]);
    data_.reset(new uint8_t[sets * kWays * row_bytes]);
    locks_.reset(new std::atomic<uint8_t>[sets]);
    next_.reset(new uint8_t[sets]);
    for (uint64_t i = 0; i < sets * kWays; ++i)
      keys_[i] = -1;
    std::memset(data_.get(), 0xFF, sets * kWays * row_bytes);
    for (uint64_t s = 0; s < sets; ++s) {
      locks_[s].store(0, std::memory_order_relaxed);
      next_[s] = 0;
    }
  }

  uint64_t Rows() const { return (mask_ + 1) * kWays; }

  /* Copies row `row` into out (row_bytes) when cached. */
  bool Get(int64_t row, uint8_t* out) {
    const uint64_t set = Set(row);
    Lock(set);
    bool hit = false;
    for (uint32_t w = 0; w < kWays; ++w)
      if (keys_[set * kWays + w] == row) {
        std::memcpy(out, data_.get() + (set * kWays + w) * row_bytes_,
                    row_bytes_);
        hit = true;
        break;
      }
    Unlock(set);
    return hit;
  }

  void Put(int64_t row, const uint8_t* raw) {
    const uint64_t set = Set(row);
    Lock(set);
    bool present = false;
    for (uint32_t w = 0; w < kWays; ++w)
      present |= keys_[set * kWays + w] == row;
    if (!present) {
      const uint64_t slot = set * kWays + next_[set];
      next_[set] = (uint8_t)((next_[set] + 1) % kWays);
      keys_[slot] = row;
      std::memcpy(data_.get() + slot * row_bytes_, raw, row_bytes_);
    }
    Unlock(set);
  }

private:
  uint64_t Set(int64_t row) const {
    return ((uint64_t)row * 0x9E3779B97F4A7C15ull >> 20) & mask_;
  }
  void Lock(uint64_t set) {
    while (locks_[set].exchange(1, std::memory_order_acquire))
      std::this_thread::yield();
  }
  void Unlock(uint64_t set) { locks_[set].store(0, std::memory_order_release); }

  uint64_t row_bytes_;
  uint64_t mask_ = 0;
  std::unique_ptr<int64_t[]> keys_;
  std::unique_ptr<uint8_t[]> data_;
  std::unique_ptr<std::atomic<uint8_t>[]> locks_;
  std::unique_ptr<uint8_t[]> next_;
};

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_ENGRAM_ROW_CACHE_H_
