#include "src/ext/memory_need.hpp"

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

std::optional<MemoryNeed> AnnouncedNeed() noexcept {
  const std::lock_guard lock(mutex);
  return announced;
}

}  // namespace gufo::ext
