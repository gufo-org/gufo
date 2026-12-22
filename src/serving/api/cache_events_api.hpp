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

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "src/runtime/cache/checkpoint_events.hpp"

namespace gufo::server {

class HttpServer;
struct HttpRequest;
struct HttpResponse;

// `max_connections` is the server's limit (see CacheEventStream).
void AddCacheEventRoutes(HttpServer&,
                         std::shared_ptr<cache::CheckpointEventLog>,
                         std::size_t max_connections);

[[nodiscard]] HttpResponse CacheListing(const cache::CheckpointEventLog&);
// One stream per subscriber slot; 503 when every slot is taken. Streams hold
// a connection each, so they leave at least one of `max_connections` to other
// requests: with a limit of 1, no stream runs. The transport closes a stream
// whose client stops reading (HttpServerOptions::write_stall_timeout), which
// frees its slot.
[[nodiscard]] HttpResponse CacheEventStream(
    const HttpRequest&, std::shared_ptr<cache::CheckpointEventLog>,
    std::size_t max_connections);
// One event as SSE text: event, id and data lines.
[[nodiscard]] std::string CacheEventText(const cache::CheckpointEvent&);
// The sequence a stream resumes after: Last-Event-ID, else ?after=; none
// (start from now) when neither is a decimal number.
[[nodiscard]] std::optional<std::uint64_t> CacheEventResume(
    std::string_view last_event_id, std::string_view after);

}  // namespace gufo::server

#endif  // GUFO_SERVING_API_CACHE_EVENTS_API_HPP_
