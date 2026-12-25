#include "src/ext/memory_need.hpp"

#include <algorithm>
#include <mutex>

namespace gufo::ext {
namespace {

std::mutex mutex;
std::optional<MemoryNeed> announced;

}  // namespace

void AnnounceNeed(const MemoryNeed& need) noexcept {
  const std::lock_guard lock(mutex);
  announced = need;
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
