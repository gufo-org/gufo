#include "src/ext/memory_need.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>

#include "src/ext/memory_need_observer.hpp"

namespace gufo::ext {
namespace {

std::mutex mutex;
std::optional<MemoryNeed> announced;
std::atomic<void (*)() noexcept> need_observer{nullptr};

}  // namespace

void AnnounceNeed(const MemoryNeed& need) noexcept {
  {
    const std::lock_guard lock(mutex);
    announced = need;
  }
  if (auto* const observer = need_observer.load())
    observer();
}

void SetNeedObserver(void (*observer)() noexcept) noexcept {
  need_observer = observer;
}

void CorrectManaged(std::uint64_t taken_bytes) noexcept {
  const std::lock_guard lock(mutex);
  if (!announced || announced->managed_bytes == taken_bytes)
    return;
  announced->managed_bytes =
      std::min(taken_bytes, announced->weight_bytes + announced->buffer_bytes +
                                announced->state_bytes);
  announced->error_bytes.reset();
}

std::optional<MemoryNeed> AnnouncedNeed() noexcept {
  const std::lock_guard lock(mutex);
  return announced;
}

}  // namespace gufo::ext
