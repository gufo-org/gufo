#ifndef GUFO_SERVING_API_CACHE_EVENTS_API_HPP_
#define GUFO_SERVING_API_CACHE_EVENTS_API_HPP_

// The experimental `--cache-events` routes over a cache::CheckpointEventLog:
//   GET /cache          the retained checkpoints, one entry per content and
//                       tier, and the event sequence the listing reflects
//   GET /cache/events   CheckpointStored, CheckpointRemoved and CacheCleared
//                       as server-sent events after a sequence
//                       (Last-Event-ID, or ?after=); `lagged` when the ring
//                       no longer holds them
// Neither exposes tokens or prompt text.

#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "src/runtime/cache/checkpoint_events.hpp"

namespace gufo::server {

class HttpServer;
struct HttpRequest;
struct HttpResponse;

void AddCacheEventRoutes(HttpServer&,
                         std::shared_ptr<cache::CheckpointEventLog>);

[[nodiscard]] HttpResponse CacheListing(const cache::CheckpointEventLog&);
// One stream per subscriber slot; 503 when every slot is taken.
[[nodiscard]] HttpResponse CacheEventStream(
    const HttpRequest&, std::shared_ptr<cache::CheckpointEventLog>);
// One event as SSE text: event, id and data lines.
[[nodiscard]] std::string CacheEventText(const cache::CheckpointEvent&);
// The sequence a stream resumes after: Last-Event-ID, else ?after=; none
// (start from now) when neither is a decimal number.
[[nodiscard]] std::optional<std::uint64_t> CacheEventResume(
    std::string_view last_event_id, std::string_view after);

}  // namespace gufo::server

#endif  // GUFO_SERVING_API_CACHE_EVENTS_API_HPP_
