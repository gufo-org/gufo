#ifndef GUFO_MODELS_QWEN3_TTS_NPU_POOLED_HPP_
#define GUFO_MODELS_QWEN3_TTS_NPU_POOLED_HPP_

// Work vectors that keep their memory. The speech decoder needs the same tens
// of megabytes for every chunk; fresh allocations would fault in and clear
// each page again.

#include <cstddef>
#include <map>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

namespace gufo::models::qwen3_tts::npu {

class BlockPool {
public:
  static BlockPool& Get() {
    static BlockPool pool;
    return pool;
  }
  void* Take(std::size_t bytes) {
    {
      std::lock_guard lock(mutex_);
      if (const auto it = free_.find(bytes); it != free_.end()) {
        void* p = it->second;
        free_.erase(it);
        return p;
      }
    }
    return ::operator new(bytes, std::align_val_t(64));
  }
  void Give(void* p, std::size_t bytes) noexcept {
    try {
      std::lock_guard lock(mutex_);
      free_.emplace(bytes, p);
    } catch (...) {
      ::operator delete(p, std::align_val_t(64));
    }
  }

private:
  ~BlockPool() {
    for (const auto& [bytes, p] : free_)
      ::operator delete(p, std::align_val_t(64));
  }
  std::mutex mutex_;
  std::multimap<std::size_t, void*> free_;
};

/// Blocks come from the pool in powers of two, and vector(n) leaves the
/// values uninitialized.
template<typename T>
struct Pooled {
  using value_type = T;
  Pooled() = default;
  template<typename U>
  Pooled(const Pooled<U>&) {}
  static std::size_t Bytes(std::size_t n) {
    std::size_t bytes = 4096;
    while (bytes < n * sizeof(T))
      bytes *= 2;
    return bytes;
  }
  T* allocate(std::size_t n) {
    return static_cast<T*>(BlockPool::Get().Take(Bytes(n)));
  }
  void deallocate(T* p, std::size_t n) noexcept {
    BlockPool::Get().Give(p, Bytes(n));
  }
  template<typename U>
  void construct(U* p) noexcept {
    ::new (static_cast<void*>(p)) U;
  }
  template<typename U, typename... Args>
  void construct(U* p, Args&&... args) {
    ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
  }
  template<typename U>
  bool operator==(const Pooled<U>&) const {
    return true;
  }
};

template<typename T>
using PooledVector = std::vector<T, Pooled<T>>;

}  // namespace gufo::models::qwen3_tts::npu

#endif  // GUFO_MODELS_QWEN3_TTS_NPU_POOLED_HPP_
