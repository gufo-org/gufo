// GET /cache and GET /cache/events over a real HTTP server with a fake text
// backend and a log fed directly: listing shape, replay after a sequence,
// live delivery, lag, the subscriber cap and the routes being off by default.
#include "src/serving/api/cache_events_api.hpp"

#include <cassert>
#include <chrono>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/cache/checkpoint_events.hpp"
#include "tests/serving/api/http_server_test_support.hpp"

namespace {

namespace cache = gufo::cache;
namespace json = gufo::json;

std::vector<cache::Token> Tokens(std::size_t count, cache::Token first = 1) {
  std::vector<cache::Token> tokens(count);
  for (std::size_t i = 0; i < count; ++i)
    tokens[i] = first + static_cast<cache::Token>(i);
  return tokens;
}

cache::CheckpointFacts Facts(const std::vector<cache::Token>& tokens) {
  cache::CompatibilityDigest partition{};
  partition.fill(3);
  return {partition, tokens, {}, cache::CheckpointPurpose::kPrompt, 4096, 0};
}

// One open response, read as it arrives.
class Stream {
public:
  Stream(RunningServer& server, const std::string& request)
      : fd_(server.Connect()) {
    std::string_view rest = request;
    while (!rest.empty()) {
      const auto count = net::SendNoSignal(fd_, rest.data(), rest.size());
      assert(count > 0);
      rest.remove_prefix(static_cast<std::size_t>(count));
    }
  }
  ~Stream() { net::CloseSocket(fd_); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  // Reads until `needle` arrives after what earlier calls consumed; the
  // socket's 3 s timeout fails the test otherwise.
  void Expect(std::string_view needle) {
    for (;;) {
      if (const auto at = data_.find(needle, consumed_);
          at != std::string::npos) {
        consumed_ = at + needle.size();
        return;
      }
      char buffer[4096];
      const auto count = net::Receive(fd_, buffer, sizeof(buffer));
      if (count <= 0) {
        std::cerr << "missing '" << needle << "' in:\n" << data_ << '\n';
        std::abort();
      }
      data_.append(buffer, static_cast<std::size_t>(count));
    }
  }
  // Reads what is left until the server closes or resets the connection.
  void ExpectClosed() {
    char buffer[65536];
    for (;;) {
      const auto start = std::chrono::steady_clock::now();
      if (net::Receive(fd_, buffer, sizeof(buffer)) > 0)
        continue;
      // Not the socket's 3 s receive timeout.
      assert(std::chrono::steady_clock::now() - start <
             std::chrono::seconds(2));
      return;
    }
  }
  [[nodiscard]] const std::string& Data() const { return data_; }

private:
  net::Socket fd_;
  std::string data_;
  std::size_t consumed_{};
};

std::string Get(std::string_view target, std::string_view headers = {}) {
  return "GET " + std::string(target) + " HTTP/1.1\r\nHost: test\r\n" +
         std::string(headers) + "\r\n";
}

void ResumeParsing() {
  using gufo::server::CacheEventResume;
  assert(CacheEventResume("12", "") == 12);
  assert(CacheEventResume("", "7") == 7);
  assert(CacheEventResume("12", "7") == 12);
  assert(CacheEventResume("x", "7") == 7);
  assert(CacheEventResume("1x", "") == std::nullopt);
  assert(CacheEventResume("", "") == std::nullopt);
  assert(CacheEventResume("-1", "") == std::nullopt);
}

void EventText() {
  cache::CheckpointEvent event;
  event.sequence = 5;
  event.kind = cache::CheckpointEventKind::kRemoved;
  event.tier = cache::CheckpointTier::kDisk;
  event.reason = "evicted";
  const auto text = gufo::server::CacheEventText(event);
  assert(text.starts_with("event: CheckpointRemoved\nid: 5\ndata: {"));
  assert(text.ends_with("}\n\n"));
  const auto start = text.find("data: ") + 6;
  const auto data = json::parse(text.substr(start, text.size() - start - 2));
  assert(data.member_str("tier") == "disk" &&
         data.member_str("reason") == "evicted" &&
         data.member_size("sequence") == 5);
  event.kind = cache::CheckpointEventKind::kStored;
  const auto children = [&] {
    const auto stored = gufo::server::CacheEventText(event);
    const auto at = stored.find("data: ") + 6;
    return json::parse(stored.substr(at, stored.size() - at - 2))
        .find("child_ids")
        ->dump();
  };
  assert(children() == "[]");
  cache::ContentId child{};
  child.fill(0xab);
  event.children =
      std::make_shared<const std::vector<cache::ContentId>>(std::vector{child});
  assert(children() == "[\"abababababababababababababababab\"]");
  event.kind = cache::CheckpointEventKind::kCleared;
  event.reason = "shutdown";
  assert(gufo::server::CacheEventText(event).starts_with(
      "event: CacheCleared\nid: 5\n"));
}

void RoutesServeListingAndEvents() {
  auto log = std::make_shared<cache::CheckpointEventLog>(8, 3);
  cache::CheckpointEventLog::SetActive(log);
  cache::ContentKey key{};
  key.fill(9);
  cache::CheckpointEventSource source(log, key);
  const auto shallow = Tokens(100), deep = Tokens(200);
  source.Stored(cache::CheckpointTier::kRam, 1, Facts(shallow));
  source.Stored(cache::CheckpointTier::kDisk, 1, Facts(deep));
  RunningServer server;
  cache::CheckpointEventLog::SetActive(nullptr);

  const auto listing = server.Send(Get("/cache"));
  ExpectStatus(listing, 200);
  const auto body = json::parse(listing.substr(listing.find("\r\n\r\n") + 4));
  assert(body.member_str("object") == "cache.listing");
  assert(body.member_str("instance") == log->Instance());
  assert(body.member_size("sequence") == 2);
  const auto& entries = body.find("entries")->items();
  assert(entries.size() == 2);
  const auto& first = entries.at(0);
  const auto& second = entries.at(1);
  assert(first.member_size("depth_tokens") == 200);
  assert(first.member_str("tier") == "disk");
  assert(first.member_size("bytes") == 4096);
  assert(first.member_str("purpose") == "prompt");
  assert(first.member_str("id").size() == 32);
  std::string partition;
  for (int i = 0; i < 32; ++i)
    partition += "03";
  assert(first.member_str("partition") == partition);
  assert(first.member_str("parent_id") == second.member_str("id"));
  assert(second.find("parent_id")->is_null());
  assert(first.member_size("last_used_at") > 0);
  // Only these fields: no tokens or text.
  assert(first.size() == 8);

  // Replays from the start, then delivers live events.
  Stream a(server, Get("/cache/events?after=0"));
  a.Expect("HTTP/1.1 200 ");
  a.Expect("text/event-stream");
  a.Expect("event: hello\ndata: {\"instance\":\"" + log->Instance() +
           "\",\"sequence\":0}");
  a.Expect("event: CheckpointStored\nid: 1\ndata: ");
  a.Expect("\"tier\":\"ram\"");
  a.Expect("event: CheckpointStored\nid: 2\ndata: ");
  a.Expect("\"tier\":\"disk\"");
  // Resumes after Last-Event-ID.
  Stream b(server, Get("/cache/events", "Last-Event-ID: 1\r\n"));
  b.Expect("event: hello\ndata: {\"instance\":\"" + log->Instance() +
           "\",\"sequence\":1}");
  b.Expect("event: CheckpointStored\nid: 2\n");
  assert(b.Data().find("id: 1\n") == std::string::npos);
  source.Removed(cache::CheckpointTier::kRam, 1, "byte_capacity");
  a.Expect("event: CheckpointRemoved\nid: 3\ndata: ");
  a.Expect("\"reason\":\"byte_capacity\"");
  b.Expect("event: CheckpointRemoved\nid: 3\n");
  // Past the ring: lagged, at the current sequence. A live stream reaches 13
  // either way: with every event when its writer kept up with the burst, or
  // lagged when the ring dropped the ones it had not read yet.
  for (std::size_t i = 0; i < 10; ++i)
    source.Stored(cache::CheckpointTier::kRam, 10 + i, Facts(Tokens(5 + i)));
  a.Expect("\nid: 13\n");
  Stream c(server, Get("/cache/events?after=1"));
  c.Expect("event: lagged\nid: 13\ndata: {\"sequence\":13}");
  // Every slot is taken.
  const auto busy = server.Send(Get("/cache/events"));
  ExpectStatus(busy, 503);
  assert(busy.find("cache_events_busy") != std::string::npos);
  assert(busy.find("Retry-After: 15") != std::string::npos ||
         busy.find("retry-after: 15") != std::string::npos);
}

// Streams leave a connection to other requests.
void SubscribersFollowTheConnectionLimit() {
  auto log = std::make_shared<cache::CheckpointEventLog>();
  cache::CheckpointEventLog::SetActive(log);
  RunningServer two({.max_connections = 2});
  RunningServer one({.max_connections = 1});
  cache::CheckpointEventLog::SetActive(nullptr);
  {
    Stream stream(two, Get("/cache/events"));
    stream.Expect("event: hello");
    const auto busy = two.Send(Get("/cache/events"));
    ExpectStatus(busy, 503);
    assert(busy.find("retry later") != std::string::npos);
    ExpectStatus(two.Send(Get("/cache")), 200);
  }
  // The only connection is never given to a stream, and retrying is no use.
  const auto refused = one.Send(Get("/cache/events"));
  ExpectStatus(refused, 503);
  assert(refused.find("--max-connections 2") != std::string::npos);
  assert(refused.find("Retry-After") == std::string::npos &&
         refused.find("retry-after") == std::string::npos);
  ExpectStatus(one.Send(Get("/cache")), 200);
}

// A subscriber that stops reading loses its connection and slot after the
// write deadline; a quiet stream whose client still listens does not.
void StalledSubscriberIsReleased() {
  constexpr std::size_t kEvents = 1 << 16;
  auto log = std::make_shared<cache::CheckpointEventLog>(kEvents, 1);
  cache::ContentKey key{};
  cache::CheckpointEventSource source(log, key);
  // About 20 MB of events, more than the socket buffers take.
  const auto tokens = Tokens(4);
  for (std::size_t i = 0; i < kEvents / 2; ++i) {
    source.Stored(cache::CheckpointTier::kRam, i, Facts(tokens));
    source.Removed(cache::CheckpointTier::kRam, i, "byte_capacity");
  }
  cache::CheckpointEventLog::SetActive(log);
  RunningServer server({.write_stall_timeout = std::chrono::milliseconds(200)});
  cache::CheckpointEventLog::SetActive(nullptr);
  Stream quiet(server,
               "POST /sse-held HTTP/1.1\r\nHost: test\r\n"
               "Content-Length: 0\r\n\r\n");
  quiet.Expect("data: first");
  Stream stalled(server, Get("/cache/events?after=0"));
  stalled.Expect("event: hello");
  const auto limit =
      std::chrono::steady_clock::now() + std::chrono::seconds(20);
  while (!log->Subscribe()) {
    assert(std::chrono::steady_clock::now() < limit);
    log->Wait(log->Sequence(), std::chrono::milliseconds(5));
  }
  // The connection is gone too: what was buffered, then no more.
  stalled.ExpectClosed();
  server.held_stream.release();
  quiet.Expect("data: [DONE]");
}

void RoutesAreOffWithoutTheOption() {
  assert(!cache::CheckpointEventLog::Active());
  RunningServer server;
  ExpectStatus(server.Send(Get("/cache")), 404);
  ExpectStatus(server.Send(Get("/cache/events")), 404);
}

}  // namespace

int main() {
  ResumeParsing();
  EventText();
  RoutesServeListingAndEvents();
  SubscribersFollowTheConnectionLimit();
  StalledSubscriberIsReleased();
  RoutesAreOffWithoutTheOption();
  std::cout << "cache_events_api_test passed\n";
  return 0;
}
