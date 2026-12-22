#include "src/serving/api/cache_events_api.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/api/api_routes.hpp"

namespace gufo::server {
namespace {

using cache::CheckpointEventKind;

// Events per write while a subscriber catches up.
constexpr std::size_t kBatchEvents = 256;
// How often a waiting stream checks for a closed client or a shutdown, and
// writes a comment when nothing else was written for kKeepalive.
constexpr auto kPoll = std::chrono::seconds(1);
constexpr auto kKeepalive = std::chrono::seconds(15);

HttpResponse Json(int status, const char* reason, const json::Value& body) {
  return {.status = status,
          .reason = reason,
          .body = body.dump(),
          .headers = {{"Content-Type", "application/json"},
                      {"Cache-Control", "no-store"}},
          .streaming_body = {},
          .log_details = {}};
}

json::Value Id(const std::optional<cache::ContentId>& id) {
  return id ? json::Value(cache::HexId(*id)) : json::Value(nullptr);
}

json::Value Ids(const std::vector<cache::ContentId>* ids) {
  auto list = json::Value::array();
  if (ids)
    for (const auto& id : *ids)
      list.push_back(cache::HexId(id));
  return list;
}

std::string SseEvent(std::string_view name, std::uint64_t sequence,
                     const json::Value& data) {
  return "event: " + std::string(name) + "\nid: " + std::to_string(sequence) +
         "\ndata: " + data.dump() + "\n\n";
}

}  // namespace

std::optional<std::uint64_t> CacheEventResume(std::string_view last_event_id,
                                              std::string_view after) {
  for (const auto text : {last_event_id, after}) {
    std::uint64_t value{};
    const auto* end = text.data() + text.size();
    if (!text.empty() && std::from_chars(text.data(), end, value) ==
                             std::from_chars_result{end, {}})
      return value;
  }
  return std::nullopt;
}

std::string CacheEventText(const cache::CheckpointEvent& event) {
  auto data = json::Value::object();
  data["sequence"] = event.sequence;
  switch (event.kind) {
    case CheckpointEventKind::kStored:
      data["id"] = cache::HexId(event.id);
      data["parent_id"] = Id(event.parent);
      data["child_ids"] = Ids(event.children.get());
      data["depth_tokens"] = event.depth;
      data["tier"] = cache::TierName(event.tier);
      data["bytes"] = event.bytes;
      data["purpose"] = cache::PurposeName(event.purpose);
      data["partition"] = cache::HexId(event.partition);
      return SseEvent("CheckpointStored", event.sequence, data);
    case CheckpointEventKind::kRemoved:
      data["id"] = cache::HexId(event.id);
      data["depth_tokens"] = event.depth;
      data["tier"] = cache::TierName(event.tier);
      data["purpose"] = cache::PurposeName(event.purpose);
      data["partition"] = cache::HexId(event.partition);
      data["reason"] = event.reason;
      return SseEvent("CheckpointRemoved", event.sequence, data);
    case CheckpointEventKind::kCleared:
      data["reason"] = event.reason;
      return SseEvent("CacheCleared", event.sequence, data);
  }
  return {};
}

HttpResponse CacheListing(const cache::CheckpointEventLog& log) {
  const auto listing = log.List();
  auto entries = json::Value::array();
  for (const auto& entry : listing.entries) {
    auto item = json::Value::object();
    item["id"] = cache::HexId(entry.id);
    item["parent_id"] = Id(entry.parent);
    item["depth_tokens"] = entry.depth;
    item["tier"] = cache::TierName(entry.tier);
    item["bytes"] = entry.bytes;
    item["purpose"] = cache::PurposeName(entry.purpose);
    item["partition"] = cache::HexId(entry.partition);
    item["last_used_at"] = entry.last_used_at;
    entries.push_back(std::move(item));
  }
  auto body = json::Value::object();
  body["object"] = "cache.listing";
  body["instance"] = log.Instance();
  body["sequence"] = listing.sequence;
  body["entries"] = std::move(entries);
  return Json(200, "OK", body);
}

HttpResponse CacheEventStream(const HttpRequest& request,
                              std::shared_ptr<cache::CheckpointEventLog> log,
                              std::size_t max_connections) {
  auto subscription = log->Subscribe(
      std::min(cache::CheckpointEventLog::kMaxSubscribers,
               max_connections - std::min<std::size_t>(max_connections, 1)));
  if (!subscription) {
    const bool never = max_connections <= 1;
    auto error = json::Value::object();
    error["message"] =
        never ? "a cache event stream would hold the only connection; start "
                "the server with --max-connections 2 or more"
              : "every cache event subscriber slot is taken; retry later";
    error["type"] = "server_error";
    error["code"] = "cache_events_busy";
    error["param"] = nullptr;
    auto body = json::Value::object();
    body["error"] = std::move(error);
    auto response = Json(503, "Service Unavailable", body);
    if (!never)
      response.headers.emplace_back("Retry-After", "15");
    return response;
  }
  const auto resume = CacheEventResume(request.header("Last-Event-ID"),
                                       request.query_param("after"));
  HttpResponse response;
  response.headers = {{"Content-Type", "text/event-stream"},
                      {"Cache-Control", "no-cache"},
                      {"X-Accel-Buffering", "no"}};
  response.streaming_body =
      [log = std::move(log),
       slot = std::make_shared<cache::CheckpointEventLog::Subscription>(
           std::move(*subscription)),
       resume, cancelled = request.is_cancelled](
          const HttpResponse::BodyWriter& write) {
        (void)slot;
        auto cursor = resume.value_or(log->Sequence());
        // No id: a reconnect resumes where the client's last event left it.
        // A different instance than before means the server restarted.
        auto hello = json::Value::object();
        hello["instance"] = log->Instance();
        hello["sequence"] = cursor;
        if (!write("event: hello\ndata: " + hello.dump() + "\n\n"))
          return;
        auto written = std::chrono::steady_clock::now();
        while (!ShutdownRequested() && !log->Closed() &&
               !(cancelled && cancelled())) {
          // Copied under the log's lock; encoded and written here, so a slow
          // client never holds up the cache.
          const auto batch = log->Since(cursor, kBatchEvents);
          std::string text;
          if (batch.lagged) {
            auto data = json::Value::object();
            data["sequence"] = batch.sequence;
            text = SseEvent("lagged", batch.sequence, data);
          }
          for (const auto& event : batch.events)
            text += CacheEventText(event);
          if (!text.empty()) {
            if (!write(text))
              return;
            cursor = batch.sequence;
            written = std::chrono::steady_clock::now();
            continue;
          }
          if (std::chrono::steady_clock::now() - written >= kKeepalive) {
            if (!write(": keepalive\n\n"))
              return;
            written = std::chrono::steady_clock::now();
          }
          log->Wait(cursor, kPoll);
        }
      };
  return response;
}

void AddCacheEventRoutes(HttpServer& server,
                         std::shared_ptr<cache::CheckpointEventLog> log,
                         std::size_t max_connections) {
  server.add("GET", "/cache",
             [log](const HttpRequest&, TextGenerationBackend&) {
               return CacheListing(*log);
             });
  server.add("GET", "/cache/events",
             [log, max_connections](const HttpRequest& request,
                                    TextGenerationBackend&) {
               return CacheEventStream(request, log, max_connections);
             });
}

}  // namespace gufo::server
