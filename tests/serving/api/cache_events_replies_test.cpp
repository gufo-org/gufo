// The bytes that GET /cache and GET /cache/events answer, and their log lines,
// compared with a recording; `--record` prints the current ones.
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/runtime/cache/checkpoint_events.hpp"
#include "tests/serving/api/http_replies_server.hpp"

namespace {

using namespace gufo::http_replies;
namespace cache = gufo::cache;
using Tier = cache::CheckpointTier;
using Purpose = cache::CheckpointPurpose;

/// A log with a source whose content IDs are the same in every run.
struct Events {
  explicit Events(std::size_t ring = 4096, std::size_t subscribers = 4)
      : log(std::make_shared<cache::CheckpointEventLog>(ring, subscribers)),
        source(std::in_place, log, Key()) {}

  static cache::ContentKey Key() {
    cache::ContentKey key{};
    key.fill(9);
    return key;
  }

  void Stored(Tier tier, std::uint64_t internal, std::size_t depth,
              Purpose purpose = Purpose::kPrompt) {
    std::vector<cache::Token> tokens(depth);
    for (std::size_t i = 0; i < depth; ++i)
      tokens[i] = static_cast<cache::Token>(i + 1);
    cache::CompatibilityDigest partition{};
    partition.fill(3);
    source->Stored(tier, internal,
                   {partition, tokens, {}, purpose, 4096 * depth, 1700000000});
  }

  /// A server that reports this log.
  std::unique_ptr<HttpServer> Server(std::size_t max_connections = 16) const {
    cache::CheckpointEventLog::SetActive(log);
    server::HttpServerOptions options;
    options.max_connections = max_connections;
    auto made = Make({.text = std::make_shared<PlainBackend>()}, options);
    cache::CheckpointEventLog::SetActive(nullptr);
    return made;
  }

  std::shared_ptr<cache::CheckpointEventLog> log;
  std::optional<cache::CheckpointEventSource> source;
};

std::string Request(std::string_view method, std::string_view target,
                    std::string_view headers) {
  return std::string(method) + " " + std::string(target) +
         " HTTP/1.1\r\nHost: test\r\nConnection: close\r\n" +
         std::string(headers) + "\r\n";
}

/// Without the log's random name.
void Write(const Events& events, std::string_view name, std::string reply) {
  const std::string& instance = events.log->Instance();
  for (std::size_t at = 0;
       (at = reply.find(instance, at)) != std::string::npos;)
    reply.replace(at, instance.size(), "<instance>");
  transcript << "--- " << name << '\n' << Visible(Stable(std::move(reply)));
}

struct Ask {
  std::string_view method;
  std::string_view target;
  std::string_view headers;
};

/// Asks once the log is closed: a stream then ends after its greeting, so
/// that nothing depends on time.
void Closed(const Events& events, const Served& served,
            const std::vector<Ask>& asks) {
  for (const auto& [method, target, headers] : asks)
    Write(events,
          std::string(method) + " " + std::string(target) + " " +
              Visible(headers),
          served.Raw(Request(method, target, headers)));
}

/// Reads a stream until `last` has arrived, then closes the log and reads on.
std::string Follow(const Events& events, const Served& served,
                   std::string_view target, std::string_view last,
                   std::string_view headers = {}) {
  const net::Socket fd = ConnectTo("127.0.0.1", served.server->port());
  const std::string request = Request("GET", target, headers);
  (void)net::SendNoSignal(fd, request.data(), request.size());
  std::string reply;
  std::array<char, 4096> buffer{};
  bool closed = false;
  for (;;) {
    if (!closed && reply.find(last) != std::string::npos) {
      events.log->Close();
      closed = true;
    }
    const auto count = net::Receive(fd, buffer.data(), buffer.size());
    if (count <= 0)
      break;
    reply.append(buffer.data(), static_cast<std::size_t>(count));
  }
  net::CloseSocket(fd);
  return reply;
}

void Fill(Events& events) {
  events.Stored(Tier::kRam, 1, 100);
  events.Stored(Tier::kDisk, 1, 300, Purpose::kPrompt);
  // Between the two, so it takes over a child.
  events.Stored(Tier::kRam, 2, 200);
  events.Stored(Tier::kDisk, 2, 100);
  events.source->Removed(Tier::kRam, 1, "byte_capacity");
}

void Listing() {
  Section("listing");
  Events events;
  const Served served(events.Server());
  Write(events, "empty", served.Raw(Request("GET", "/cache", {})));
  Fill(events);
  for (const auto& [method, target, headers] :
       std::vector<Ask>{{"GET", "/cache", ""},
                        {"GET", "/cache?after=1", ""},
                        {"HEAD", "/cache", ""},
                        {"POST", "/cache", "Content-Length: 0\r\n"},
                        {"DELETE", "/cache", ""},
                        {"OPTIONS", "/cache", "Origin: http://a\r\n"},
                        {"GET", "/cache/", ""}})
    Write(events, std::string(method) + " " + std::string(target),
          served.Raw(Request(method, target, headers)));
}

void Streams() {
  Section("streams");
  const auto follow = [](std::string_view name, std::string_view target,
                         std::string_view last, std::string_view headers = {}) {
    Events events;
    Fill(events);
    const Served served(events.Server());
    Write(events, name, Follow(events, served, target, last, headers));
  };
  follow("from the start", "/cache/events?after=0", "id: 5\n");
  follow("after the third", "/cache/events?after=3", "id: 5\n");
  // The other purposes, and a model that goes.
  Events cleared;
  Fill(cleared);
  cleared.Stored(Tier::kRam, 7, 50, Purpose::kGenerated);
  cleared.Stored(Tier::kDisk, 8, 60, Purpose::kGrid);
  cleared.source.reset();
  const Served after(cleared.Server());
  Write(cleared, "cleared",
        Follow(cleared, after, "/cache/events?after=5", "id: 8\n"));
  follow("the header wins", "/cache/events?after=0", "id: 5\n",
         "Last-Event-ID: 4\r\n");
  // More events than one write takes, and fewer than were stored.
  Events many;
  for (std::size_t i = 0; i < 300; ++i)
    many.Stored(Tier::kRam, i, 1 + i);
  const Served served(many.Server());
  Write(many, "300 events",
        Follow(many, served, "/cache/events?after=0", "id: 300\n"));
  Events few(8);
  for (std::size_t i = 0; i < 20; ++i)
    few.Stored(Tier::kRam, i, 1 + i);
  const Served lagged(few.Server());
  Write(few, "lagged",
        Follow(few, lagged, "/cache/events?after=2", "id: 20\n"));
}

void Resuming() {
  Section("where a stream resumes");
  Events events;
  Fill(events);
  const Served served(events.Server());
  events.log->Close();
  std::vector<Ask> asks;
  for (const std::string_view target :
       {"/cache/events", "/cache/events?after=", "/cache/events?after=2",
        "/cache/events?after=02", "/cache/events?after=%32",
        "/cache/events?after=+2", "/cache/events?after=-2",
        "/cache/events?after=2x", "/cache/events?after=9",
        "/cache/events?after=18446744073709551615",
        "/cache/events?after=18446744073709551616",
        "/cache/events?after=1&after=2", "/cache/events?After=2"})
    asks.push_back({"GET", target, ""});
  for (const std::string_view header :
       {"Last-Event-ID: 3\r\n", "last-event-id: 3\r\n", "Last-Event-ID: \r\n",
        "Last-Event-ID: x\r\n", "Last-Event-ID: 1\r\nLast-Event-ID: 3\r\n"})
    asks.push_back({"GET", "/cache/events?after=2", header});
  for (const std::string_view method : {"HEAD", "DELETE", "OPTIONS"})
    asks.push_back({method, "/cache/events", ""});
  asks.push_back({"POST", "/cache/events", "Content-Length: 0\r\n"});
  Closed(events, served, asks);
}

void Busy() {
  Section("no subscriber slot");
  {
    Events events;
    const Served served(events.Server(1));
    Write(events, "the only connection",
          served.Raw(Request("GET", "/cache/events", {})));
  }
  Events events(8, 1);
  const Served served(events.Server());
  const auto held = events.log->Subscribe(1);
  Write(events, "taken", served.Raw(Request("GET", "/cache/events", {})));
}

void Off() {
  Section("without the option");
  const Events events;
  const Served served(Make({.text = std::make_shared<PlainBackend>()}));
  for (const std::string_view target : {"/cache", "/cache/events"})
    Write(events, target, served.Raw(Request("GET", target, {})));
}

void Logs() {
  Section("log lines");
  transcript << StableLog(ByRequest(Capture(LogLevel::kInfo, [] {
    Events events;
    Fill(events);
    const Served served(events.Server());
    (void)served.Raw(Request("GET", "/cache", {}));
    (void)Follow(events, served, "/cache/events?after=0", "id: 5\n");
    (void)served.Raw(Request("GET", "/cache/events", {}));
  })));
}

}  // namespace

int main(int argc, char** argv) {
  std::ostringstream logs;
  auto* sink = std::clog.rdbuf(logs.rdbuf());
  Listing();
  Streams();
  Resuming();
  Busy();
  Off();
  Logs();
  std::clog.rdbuf(sink);
  if (argc > 1 && std::string_view(argv[1]) == "--record") {
    std::cout << transcript.str();
    return 0;
  }
  std::ifstream golden(GUFO_CACHE_EVENTS_REPLIES, std::ios::binary);
  if (const int failures = Compare(golden); failures != 0) {
    std::cerr << "cache_events_replies_test: " << failures
              << " section(s) differ\n";
    return 1;
  }
  std::cout << "cache_events_replies_test: ok\n";
  return 0;
}
