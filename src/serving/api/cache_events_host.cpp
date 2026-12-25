#include "src/serving/api/cache_events_host.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <new>
#include <string_view>
#include <utility>

#include "src/serving/api/model_service_host.hpp"
#include "src/serving/api/server_process.hpp"

namespace gufo::server {
namespace {

using cache::CheckpointEventKind;
using Log = cache::CheckpointEventLog;

const CacheEvents& Of(void* context) {
  return *static_cast<const CacheEvents*>(context);
}

std::uint32_t KindOf(CheckpointEventKind kind) {
  switch (kind) {
    case CheckpointEventKind::kStored:
      return GUFO_API_CACHE_STORED;
    case CheckpointEventKind::kRemoved:
      return GUFO_API_CACHE_REMOVED;
    case CheckpointEventKind::kCleared:
      break;
  }
  return GUFO_API_CACHE_CLEARED;
}

GufoApiCacheEntry EntryOf(const cache::CheckpointEvent& event) {
  GufoApiCacheEntry entry{.sequence = event.sequence,
                          .kind = KindOf(event.kind)};
  entry.reason = Slice(event.reason);
  if (event.kind == CheckpointEventKind::kCleared)
    return entry;
  entry.id = event.id.data();
  if (event.parent)
    entry.parent = event.parent->data();
  if (event.children && !event.children->empty()) {
    static_assert(sizeof(cache::ContentId) == 16);
    entry.children = event.children->front().data();
    entry.child_count = event.children->size();
  }
  entry.depth_tokens = event.depth;
  entry.bytes = event.bytes;
  entry.tier = Slice(cache::TierName(event.tier));
  entry.purpose = Slice(cache::PurposeName(event.purpose));
  entry.partition = event.partition.data();
  return entry;
}

GufoApiCacheEntry EntryOf(const Log::Entry& stored) {
  GufoApiCacheEntry entry{};
  entry.id = stored.id.data();
  if (stored.parent)
    entry.parent = stored.parent->data();
  entry.depth_tokens = stored.depth;
  entry.bytes = stored.bytes;
  entry.tier = Slice(cache::TierName(stored.tier));
  entry.purpose = Slice(cache::PurposeName(stored.purpose));
  entry.partition = stored.partition.data();
  entry.last_used_at = stored.last_used_at;
  return entry;
}

}  // namespace

CacheEvents::CacheEvents(std::shared_ptr<Log> log, std::size_t max_connections)
    : log_(std::move(log)),
      max_streams_(max_connections -
                   std::min<std::size_t>(max_connections, 1)) {}

GufoApiCacheEvents CacheEvents::Table() const {
  return {
      .log = const_cast<CacheEvents*>(this),
      .instance = Slice(log_->Instance()),
      .only_connection = max_streams_ == 0,
      .list = [](void* log, std::uint64_t* sequence, GufoApiCacheEntryFn visit,
                 GufoHttpBytesSink error, void* out) noexcept -> int {
        return Ask(error, out, [&] {
          const auto listing = Of(log).log().List();
          *sequence = listing.sequence;
          for (const auto& stored : listing.entries) {
            const auto entry = EntryOf(stored);
            visit(out, &entry);
          }
          return true;
        });
      },
      .subscribe = [](void* log) noexcept -> void* {
        auto slot = Of(log).log().Subscribe(
            std::min(Log::kMaxSubscribers, Of(log).max_streams()));
        // Without memory the place goes back and the client tries later.
        return slot ? new (std::nothrow) Log::Subscription(std::move(*slot))
                    : nullptr;
      },
      .unsubscribe =
          [](void* slot) noexcept {
            delete static_cast<Log::Subscription*>(slot);
          },
      .sequence = [](void* log) noexcept { return Of(log).log().Sequence(); },
      .since = [](void* log, std::uint64_t after, std::size_t limit,
                  std::uint64_t* sequence, bool* lagged,
                  GufoApiCacheEntryFn visit, GufoHttpBytesSink error,
                  void* out) noexcept -> int {
        return Ask(error, out, [&] {
          // Copied under the log's lock; encoded and written without it.
          const auto batch = Of(log).log().Since(after, limit);
          *sequence = batch.sequence;
          *lagged = batch.lagged;
          for (const auto& event : batch.events) {
            const auto entry = EntryOf(event);
            visit(out, &entry);
          }
          return true;
        });
      },
      .open =
          [](void* log) noexcept {
            return !ShutdownRequested() && !Of(log).log().Closed();
          },
      .wait =
          [](void* log, std::uint64_t after,
             std::uint32_t milliseconds) noexcept {
            Of(log).log().Wait(after, std::chrono::milliseconds(milliseconds));
          },
  };
}

}  // namespace gufo::server
