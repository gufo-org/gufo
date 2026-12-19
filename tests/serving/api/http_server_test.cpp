#include <gufo/http_server.h>

#include <atomic>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/platform/os/env.hpp"
#include "src/platform/os/net.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/logging/trace.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/api/websocket_upgrade.hpp"
#include "src/serving/decision/decision_service.hpp"
#include "src/serving/embed/embedding_service.hpp"
#include "src/serving/embed/rerank_service.hpp"
#include "src/serving/media/media_service.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/serving/metrics/metrics_values.hpp"

namespace {
using gufo::server::Logger;
using gufo::server::LogLevel;
using gufo::server::LogLevelFromName;
using gufo::server::LogLevelName;

struct CapturedLogs {
  std::string text;
  std::string request_id;
};

// Drives one pass of traffic at a fixed verbosity. The process-wide filter is
// shared by every test in this binary, so the previous level is restored.
CapturedLogs CaptureTraffic(LogLevel level) {
  const LogLevel previous = Logger::Level();
  Logger::SetLevel(level);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  CapturedLogs captured;
  {
    RunningServer server;
    ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
    const auto response = server.Post(
        "/v1/chat/completions?private-query",
        R"({"model":"test","messages":[{"role":"user","content":"private-prompt"}],"stream":true})");
    ExpectStatus(response, 200);
    auto lower_resp = response;
    for (char& c : lower_resp)
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const auto header = lower_resp.find("x-request-id: ");
    assert(header != std::string::npos);
    const auto begin = header + std::string("x-request-id: ").size();
    captured.request_id =
        response.substr(begin, response.find("\r\n", begin) - begin);

    const auto failed = server.Post("/stream-error", "");
    ExpectStatus(failed, 200);
    assert(failed.find("first chunk") != std::string::npos);
    assert(failed.find("HTTP/1.1", 1) == std::string::npos);

    ExpectStatus(server.Send("GET /not-a-route HTTP/1.1\r\n\r\n"), 404);
  }
  Logger::Info("test", "escaped\n\x1b[31m");
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous);
  captured.text = output.str();
  return captured;
}

void TestRequestLogging() {
  const CapturedLogs info = CaptureTraffic(LogLevel::kInfo);
  const std::string& log = info.text;
  assert(log.find("request=" + info.request_id + " event=received") !=
         std::string::npos);
  assert(log.find("request=" + info.request_id + " event=completed") !=
         std::string::npos);
  assert(log.find("cache=memory") != std::string::npos);
  assert(log.find("acceptance_pct=50.0") != std::string::npos);
  assert(log.find("rss_mib=") != std::string::npos);
  assert(log.find("error_code=server_exception") != std::string::npos);
  // A successful poll is quiet at the default level, and so is the received
  // line for a GET that is not on the inference list.
  assert(log.find("path=/health") == std::string::npos);
  // Statuses never are: 4xx keeps escalating to WARN under any filter.
  assert(log.find("path=/not-a-route status=404") != std::string::npos);
  assert(log.find("[WARN]") != std::string::npos);
  assert(log.find("private-query") == std::string::npos);
  assert(log.find("private-prompt") == std::string::npos);
  assert(log.find("escaped\\x0a\\x1b[31m") != std::string::npos);
  // The startup confirmation is INFO-tier, so the default level reports it.
  // TestQuietTiersSuppressLifecycle covers the tiers that do not.
  assert(log.find("event=listening monotonic_us=") != std::string::npos);

  const CapturedLogs debug = CaptureTraffic(LogLevel::kDebug);
  assert(debug.text.find("[DEBUG]") != std::string::npos);
  assert(debug.text.find("event=received method=GET path=/health") !=
         std::string::npos);
  assert(debug.text.find("path=/health status=200") != std::string::npos);
  // Debug adds lines; it must not downgrade an inference completion to DEBUG,
  // nor pull a refused 4xx back under the threshold.
  assert(debug.text.find("[INFO] [http] request=" + debug.request_id +
                         " event=completed") != std::string::npos);
  assert(debug.text.find("path=/not-a-route status=404") != std::string::npos);
  // The higher tier must still hide every byte of the request.
  assert(debug.text.find("private-query") == std::string::npos);
  assert(debug.text.find("private-prompt") == std::string::npos);
  // Options are echoed by `gufo serve`, not by the HTTP layer itself.
  assert(debug.text.find("event=options") == std::string::npos);
}

std::string ResponseRequestId(const std::string& response) {
  auto lower_resp = response;
  for (char& c : lower_resp)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  const auto header = lower_resp.find("x-request-id: ");
  assert(header != std::string::npos);
  const auto begin = header + std::string("x-request-id: ").size();
  return response.substr(begin, response.find("\r\n", begin) - begin);
}

// One header's value from a raw response, matched case-insensitively over the
// header block only; empty when the header is absent.
std::string HeaderField(const std::string& response, std::string_view name) {
  const auto lower = [](std::string_view text) {
    std::string out(text);
    for (char& character : out)
      character = static_cast<char>(
          std::tolower(static_cast<unsigned char>(character)));
    return out;
  };
  const auto header_end = response.find("\r\n\r\n");
  assert(header_end != std::string::npos);
  auto line_start = response.find("\r\n");
  assert(line_start != std::string::npos);
  line_start += 2;  // past the status line
  while (line_start < header_end) {
    const auto next = response.find("\r\n", line_start);
    const auto stop =
        next == std::string::npos || next > header_end ? header_end : next;
    const std::string_view line(response.data() + line_start,
                                stop - line_start);
    const auto colon = line.find(':');
    if (colon != std::string_view::npos &&
        lower(line.substr(0, colon)) == lower(name)) {
      auto value = line.substr(colon + 1);
      while (!value.empty() && value.front() == ' ')
        value.remove_prefix(1);
      return std::string(value);
    }
    line_start = stop + 2;
  }
  return {};
}

// `--trace` keeps what a text request carried in and out under the id the
// logs name. Polls and other routes stay out.
void TestContentTrace() {
  namespace fs = std::filesystem;
  using gufo::server::Trace;
  const auto path = fs::temp_directory_path() /
                    ("gufo-trace-test-" +
                     std::to_string(gufo::platform::ProcessId()) + ".jsonl");
  fs::remove(path);
  assert(!Trace::Open(path.string()).has_value());
  std::string plain_id;
  std::string stream_id;
  std::string stream_wire;
  std::string invalid_id;
  {
    RunningServer server(
        {.sse_heartbeat_interval = std::chrono::milliseconds(5)});
    server.backend->SetOutput("<tool_call>leak");
    const auto post = [&](std::string_view route, std::string_view body) {
      return server.Send("POST " + std::string(route) + " HTTP/1.1\r\n" +
                         "Content-Length: " + std::to_string(body.size()) +
                         "\r\n\r\n" + std::string(body));
    };
    const auto plain = post("/v1/completions",
                            R"({"prompt":"private-prompt","max_tokens":8})");
    ExpectStatus(plain, 200);
    plain_id = ResponseRequestId(plain);
    // The id is bound where the backend generates, so the scheduler's record
    // can name it.
    assert(server.backend->LastCall().trace_request == plain_id);
    // Admission commits the stream before a slow first token, so keepalives
    // reach the client and must reach the trace too.
    server.backend->admit = true;
    server.backend->token_delay = std::chrono::milliseconds(40);
    const auto streamed =
        post("/v1/completions",
             R"({"prompt":"streamed-prompt","max_tokens":8,"stream":true})");
    ExpectStatus(streamed, 200);
    stream_id = ResponseRequestId(streamed);
    stream_wire = ChunkedBody(streamed);
    assert(stream_wire.find(": ping\n\n") != std::string::npos);
    assert(server.backend->LastCall().trace_request == stream_id);
    const auto invalid = post("/v1/completions", "{");
    ExpectStatus(invalid, 400);
    invalid_id = ResponseRequestId(invalid);
    ExpectStatus(post("/echo", "echo-body"), 200);
    ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
  }
  Trace::Close();

  assert((fs::status(path).permissions() & fs::perms::all) ==
         (fs::perms::owner_read | fs::perms::owner_write));
  std::vector<gufo::json::Value> records;
  {
    std::ifstream input(path);
    for (std::string line; std::getline(input, line);) {
      assert(line.find("echo-body") == std::string::npos);
      records.push_back(gufo::json::parse(line));
    }
  }
  fs::remove(path);
  assert(records.size() == 6);
  const auto record = [&](std::string_view event,
                          const std::string& id) -> const gufo::json::Value& {
    for (const auto& candidate : records) {
      if (candidate.member_str("event") == event &&
          candidate.member_str("request") == id) {
        assert(!candidate.member_str("time").empty());
        return candidate;
      }
    }
    std::abort();
  };

  const auto& request = record("request", plain_id);
  assert(request.member_str("method") == "POST");
  assert(request.member_str("path") == "/v1/completions");
  assert(request.member_str("body") ==
         R"({"prompt":"private-prompt","max_tokens":8})");
  const auto& reply = record("response", plain_id);
  assert(reply.member_size("status") == 200);
  assert(reply.member_str("outcome") == "completed");
  assert(!reply.find("stream")->as_bool());
  const auto body = gufo::json::parse(reply.member_str("body"));
  assert(body.find("choices")->items()[0].member_str("text") ==
         "<tool_call>leak");

  assert(
      record("request", stream_id).member_str("body").find("streamed-prompt") !=
      std::string::npos);
  const auto& streamed = record("response", stream_id);
  assert(streamed.find("stream")->as_bool());
  assert(streamed.member_str("body") == stream_wire);
  assert(stream_wire.find("<tool_call>leak") != std::string::npos);

  assert(record("request", invalid_id).member_str("body") == "{");
  assert(record("response", invalid_id).member_size("status") == 400);
}

// The threshold covers the lifecycle lines too: `--log-level=warn|error` boots
// and stops without a word, which docs/internal/server.md states, while an
// escalation keeps its own tier and a filtered INFO receipt line never reaches
// the log.
void TestQuietTiersSuppressLifecycle() {
  const CapturedLogs warn = CaptureTraffic(LogLevel::kWarn);
  assert(warn.text.find("event=listening") == std::string::npos);
  assert(warn.text.find("event=received") == std::string::npos);
  assert(warn.text.find("path=/not-a-route status=404") != std::string::npos);

  const CapturedLogs error = CaptureTraffic(LogLevel::kError);
  assert(error.text.find("event=listening") == std::string::npos);
  assert(error.text.find("event=received") == std::string::npos);
  assert(error.text.find("path=/not-a-route status=404") == std::string::npos);
}

void TestLogLevelFilter() {
  const LogLevel previous = Logger::Level();
  assert(previous == LogLevel::kInfo);

  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  Logger::SetLevel(LogLevel::kError);
  Logger::Debug("probe", "hidden-debug");
  Logger::Info("probe", "hidden-info");
  Logger::Warn("probe", "hidden-warn");
  Logger::Error("probe", "visible-error");
  // The printf-style entry point the imported DeepSeek runtime uses has to
  // filter before it formats: an INFO loader line stays silent at an absolute
  // threshold while an ERROR line survives.
  Logger::LogFormatted(LogLevel::kInfo, "ds4", "hidden-ds4-info %d", 1);
  Logger::LogFormatted(LogLevel::kError, "ds4", "visible-ds4-error %d", 2);
  Logger::LogRequest("r-quiet", "GET", "/health", 200, 1.0, "", "completed",
                     LogLevel::kDebug);
  Logger::LogRequest("r-404", "GET", "/missing", 404, 1.0);
  Logger::LogRequest("r-500", "POST", "/boom", 500, 1.0);
  Logger::SetLevel(LogLevel::kWarn);
  Logger::Debug("probe", "still-hidden-debug");
  Logger::Warn("probe", "visible-at-warn");
  Logger::LogFormatted(LogLevel::kInfo, "ds4", "still-hidden-ds4-info");
  Logger::LogFormatted(LogLevel::kWarn, "ds4", "visible-ds4-warn");
  Logger::LogRequest("r-404b", "GET", "/missing", 404, 1.0);
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous);

  const std::string log = output.str();
  assert(log.find("hidden-debug") == std::string::npos);
  assert(log.find("hidden-info") == std::string::npos);
  assert(log.find("hidden-warn") == std::string::npos);
  assert(log.find("still-hidden-debug") == std::string::npos);
  assert(log.find("hidden-ds4-info") == std::string::npos);
  assert(log.find("still-hidden-ds4-info") == std::string::npos);
  assert(log.find("visible-error") != std::string::npos);
  assert(log.find("visible-at-warn") != std::string::npos);
  assert(log.find("visible-ds4-error 2") != std::string::npos);
  assert(log.find("visible-ds4-warn") != std::string::npos);
  assert(log.find("[DEBUG]") == std::string::npos);
  // A poll that is quiet by default stays filtered, while an escalation keeps
  // its own tier: `--log-level error` means errors only, not "hide failures".
  assert(log.find("request=r-quiet event=completed") == std::string::npos);
  assert(log.find("request=r-404 event=completed") == std::string::npos);
  assert(log.find("request=r-500 event=completed") != std::string::npos);
  assert(log.find("request=r-404b event=completed") != std::string::npos);
  assert(Logger::Level() == LogLevel::kInfo);
}

void TestLogLevelNames() {
  assert(LogLevelFromName("debug") == LogLevel::kDebug);
  assert(LogLevelFromName("info") == LogLevel::kInfo);
  assert(LogLevelFromName("warn") == LogLevel::kWarn);
  assert(LogLevelFromName("error") == LogLevel::kError);
  assert(!LogLevelFromName("trace").has_value());
  assert(!LogLevelFromName("DEBUG").has_value());
  assert(!LogLevelFromName("").has_value());
  assert(LogLevelName(LogLevel::kDebug) == "debug");
  assert(LogLevelName(LogLevel::kError) == "error");
}

// #1737: browser OpenAI clients (the OpenAI JS SDK, ONLYOFFICE's AI plugin)
// preflight with their own `x-stainless-*` headers. The preflight echoes the
// requested names once each is a valid token, and keeps the fixed list
// otherwise.
void TestCorsPreflight() {
  RunningServer server;
  const auto preflight = [&](std::string_view path,
                             std::string_view request_headers) {
    std::string request = "OPTIONS " + std::string(path) +
                          " HTTP/1.1\r\nHost: x\r\n"
                          "Origin: onlyoffice://plugin\r\n"
                          "Access-Control-Request-Method: POST\r\n";
    if (!request_headers.empty()) {
      request +=
          "Access-Control-Request-Headers: " + std::string(request_headers) +
          "\r\n";
    }
    const auto response = server.Send(request + "\r\n");
    ExpectStatus(response, 204);
    return response;
  };
  const auto allow_headers_count = [](const std::string& response) {
    std::string head = response.substr(0, response.find("\r\n\r\n"));
    for (char& c : head)
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    std::size_t count = 0;
    for (auto at = head.find("\r\naccess-control-allow-headers:");
         at != std::string::npos;
         at = head.find("\r\naccess-control-allow-headers:", at + 1)) {
      ++count;
    }
    return count;
  };
  constexpr std::string_view kStainless =
      "authorization,x-stainless-arch,x-stainless-lang,x-stainless-os,"
      "x-stainless-package-version,x-stainless-retry-count,x-stainless-"
      "runtime,x-stainless-runtime-version";
  constexpr std::string_view kEchoed =
      "authorization, x-stainless-arch, x-stainless-lang, x-stainless-os, "
      "x-stainless-package-version, x-stainless-retry-count, x-stainless-"
      "runtime, x-stainless-runtime-version";
  for (const std::string_view path :
       {"/v1/models", "/v1/chat/completions", "/v1/completions",
        "/v1/responses", "/v1/messages", "/v1/embeddings",
        "/v1/audio/transcriptions", "/v1/audio/speech",
        "/v1/images/generations", "/v1/files/abc/content"}) {
    const auto response = preflight(path, kStainless);
    assert(HeaderField(response, "Access-Control-Allow-Origin") == "*");
    assert(HeaderField(response, "Access-Control-Allow-Headers") == kEchoed);
    assert(allow_headers_count(response) == 1);
    assert(HeaderField(response, "Vary") == "Access-Control-Request-Headers");
    assert(HeaderField(response, "Access-Control-Allow-Methods").find("POST") !=
           std::string::npos);
  }
  // Optional whitespace is trimmed, and empty list elements are skipped.
  assert(HeaderField(preflight("/v1/models", " Content-Type ,\tX-Foo "),
                     "Access-Control-Allow-Headers") == "Content-Type, X-Foo");
  assert(HeaderField(preflight("/v1/models", ",authorization,,x-a, "),
                     "Access-Control-Allow-Headers") == "authorization, x-a");
  // Repeated fields form one list, in order.
  const auto repeated = server.Send(
      "OPTIONS /v1/models HTTP/1.1\r\nHost: x\r\n"
      "Access-Control-Request-Headers: authorization\r\n"
      "Access-Control-Request-Headers: x-a, x-b\r\n\r\n");
  ExpectStatus(repeated, 204);
  assert(HeaderField(repeated, "Access-Control-Allow-Headers") ==
         "authorization, x-a, x-b");
  // A malformed list falls back to the fixed list, and so does a list with no
  // names or no list at all.
  for (const std::string_view bad :
       {"authorization, bad header", "x-a;b", "\"x-a\"", "x-\xc3\xa9", ", ,"}) {
    const auto response = preflight("/v1/models", bad);
    assert(HeaderField(response, "Access-Control-Allow-Headers") ==
           "Content-Type, Authorization, Range");
    assert(allow_headers_count(response) == 1);
  }
  const auto plain = preflight("/v1/models", "");
  assert(HeaderField(plain, "Access-Control-Allow-Headers") ==
         "Content-Type, Authorization, Range");
  assert(HeaderField(plain, "Vary") == "Access-Control-Request-Headers");
  // The actual requests still carry the allowed origin.
  const auto models = server.Send(
      "GET /v1/models HTTP/1.1\r\nOrigin: onlyoffice://plugin\r\n\r\n");
  ExpectStatus(models, 200);
  assert(HeaderField(models, "Access-Control-Allow-Origin") == "*");
  assert(HeaderField(models, "Access-Control-Allow-Headers") ==
         "Content-Type, Authorization, Range");
  const auto chat = server.Send(
      "POST /v1/chat/completions HTTP/1.1\r\nOrigin: onlyoffice://plugin\r\n"
      "Content-Length: 1\r\n\r\n{");
  assert(HeaderField(chat, "Access-Control-Allow-Origin") == "*");
}

void TestCorsOriginPolicy() {
  const std::string exact_max = "https://" + std::string(243, 'a') + ".test";
  assert(exact_max.size() == 256);
  for (const std::string_view valid :
       {"*", "none", "http://localhost:3000", "https://app.example.com",
        "http://[::1]:8080", "https://[::1]", "http://[::ffff:127.0.0.1]:8080",
        "onlyoffice://plugin", "chrome-extension://abcdef",
        exact_max.c_str()}) {
    assert(gufo::server::IsValidCorsOrigin(valid));
  }
  const std::string too_long = "https://" + std::string(244, 'a') + ".test";
  assert(too_long.size() == 257);
  for (const std::string_view invalid : {"",
                                         "NONE",
                                         "null",
                                         "HTTPS://a.test",
                                         "https://A.test",
                                         "http://a.test:80",
                                         "https://a.test:443",
                                         "http://[::1]:80",
                                         "https://[::1]:443",
                                         "http://:8080",
                                         "http://a.test:",
                                         "http://a.test:0",
                                         "http://a.test:08080",
                                         "http://a.test:65536",
                                         "http://a.test:abc",
                                         "http://[]",
                                         "http://[:]",
                                         "http://[:::]",
                                         "http://[::1",
                                         "http://[::1]extra",
                                         "http://[1234]",
                                         "http://[1:2:3:4:5:6:7:8:9]",
                                         "http://[...:]/",
                                         "http://[not-ipv6]",
                                         "http://-",
                                         "http://-a.test",
                                         "http://a-.test",
                                         "http://a.test.",
                                         "http://a.test;b=1",
                                         "http://<script>",
                                         "http://.a.test",
                                         "http://a..test",
                                         "http://localhost:3000/",
                                         "https://a.test/path",
                                         "https://a.test?q=1",
                                         "https://a.test#f",
                                         "https://u@a.test",
                                         "https://*.a.test",
                                         "https://a.test,https://b.test",
                                         "https://a.test\r\nX: 1",
                                         "https://a.test ",
                                         "1http://a.test",
                                         "https://",
                                         too_long.c_str()}) {
    assert(!gufo::server::IsValidCorsOrigin(invalid));
  }
  {
    HttpServer bad("127.0.0.1", 0, std::make_shared<FakeBackend>(), nullptr,
                   nullptr, nullptr, {.cors_origin = "null"});
    std::string error;
    assert(!bad.start(&error));
    assert(error.find("cors_origin") != std::string::npos);
  }

  const auto header_count = [](const std::string& response,
                               std::string_view lower_name) {
    std::string head = response.substr(0, response.find("\r\n\r\n"));
    for (char& c : head)
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const std::string needle = "\r\n" + std::string(lower_name) + ":";
    std::size_t count = 0;
    for (auto at = head.find(needle); at != std::string::npos;
         at = head.find(needle, at + 1)) {
      ++count;
    }
    return count;
  };
  const auto ws_handshake =
      [](std::string_view host,
         std::initializer_list<std::string_view> origins) {
        std::string req =
            "GET /ws-cors HTTP/1.1\r\nHost: " + std::string(host) +
            "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
            "Sec-WebSocket-Version: 13\r\n";
        for (const auto origin : origins)
          req += "Origin: " + std::string(origin) + "\r\n";
        req += "\r\n";
        return req;
      };
  struct ScopedSocket {
    net::Socket fd{net::kInvalidSocket};
    ScopedSocket(const ScopedSocket&) = delete;
    ScopedSocket& operator=(const ScopedSocket&) = delete;
    explicit ScopedSocket(net::Socket s) : fd(s) {}
    ~ScopedSocket() {
      if (fd != net::kInvalidSocket)
        net::CloseSocket(fd);
    }
  };
  // Hold the single lane of a max_connections=1 server with a partial body so
  // `GET /health` takes the out-of-pipeline `WriteAnswerBytes` liveness path,
  // releasing cleanly on scope exit without any semaphore deadlock risk.
  const auto saturated_health = [&](std::string cors_origin, bool device_lost) {
    RunningServer server({.max_connections = 1, .cors_origin = cors_origin});
    server.backend->lost.store(device_lost);
    ScopedSocket held{server.Connect()};
    const std::string partial =
        "POST /echo HTTP/1.1\r\nContent-Length: 4\r\n\r\n";
    assert(net::SendNoSignal(held.fd, partial.data(), partial.size()) ==
           static_cast<std::intptr_t>(partial.size()));
    std::string reply;
    for (int attempt = 0; attempt < 50; ++attempt) {
      reply = server.Send("GET /health HTTP/1.1\r\n\r\n");
      if (header_count(reply, "x-request-id") == 0)
        break;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    assert(header_count(reply, "x-request-id") == 0);
    return reply;
  };

  // `--cors-origin none`: omit every `Access-Control-*` header across normal,
  // streaming/SSE, preflight, error, oversized, and saturated health replies;
  // reject cross-origin browser requests (including CORS-safelisted POSTs,
  // WebSockets, empty/duplicate `Origin` headers, malformed/missing/duplicate
  // `Host` headers, and DNS-rebound `Host` headers) with 403.
  {
    std::atomic<bool> ws_handler_called{false};
    RunningServer server(
        {.max_request_body_bytes = 256, .cors_origin = "none"});
    server.server.add("GET", "/ws-cors", [&](const auto& req, auto&) {
      ws_handler_called.store(true);
      return gufo::server::UpgradeWebSocket(req,
                                            [](gufo::server::WebSocket&) {});
    });
    const int port = server.server.port();
    const std::string host = "127.0.0.1:" + std::to_string(port);

    // Non-browser client (no Origin) succeeds without CORS headers, including
    // on streaming SSE responses (`resp.streaming_body` header path).
    const auto models = server.Send("GET /v1/models HTTP/1.1\r\n\r\n");
    ExpectStatus(models, 200);
    assert(header_count(models, "access-control-allow-origin") == 0);
    assert(header_count(models, "access-control-allow-methods") == 0);
    assert(header_count(models, "access-control-allow-headers") == 0);
    assert(header_count(models, "vary") == 0);

    const auto sse_none = server.Post("/sse-finish", "");
    ExpectStatus(sse_none, 200);
    assert(header_count(sse_none, "access-control-allow-origin") == 0);
    assert(header_count(sse_none, "vary") == 0);

    // Cross-origin browser GET and CORS-safelisted text/plain POST (CSRF) are
    // rejected with 403 before handler dispatch.
    const auto cross_get =
        server.Send("GET /v1/models HTTP/1.1\r\nHost: " + host +
                    "\r\nOrigin: https://evil.example\r\n\r\n");
    ExpectStatus(cross_get, 403);
    assert(cross_get.find("\"code\":\"forbidden_origin\"") !=
           std::string::npos);
    assert(header_count(cross_get, "access-control-allow-origin") == 0);

    const std::string lora_body = R"([{"id":0,"scale":0.0}])";
    const auto cross_post = server.Send(
        "POST /lora-adapters HTTP/1.1\r\nHost: " + host +
        "\r\nOrigin: https://evil.example\r\nContent-Type: text/plain\r\n"
        "Content-Length: " +
        std::to_string(lora_body.size()) + "\r\n\r\n" + lora_body);
    ExpectStatus(cross_post, 403);
    assert(cross_post.find("\"code\":\"forbidden_origin\"") !=
           std::string::npos);

    // DNS rebinding, malformed `Host` authorities, and missing/duplicate
    // `Host` headers are rejected, while valid bracketed `[::1]` loopback
    // same-origin requests succeed.
    for (const std::string& bad_host_req :
         {"GET /v1/models HTTP/1.1\r\nHost: evil.example:" +
              std::to_string(port) + "\r\nOrigin: http://evil.example:" +
              std::to_string(port) + "\r\n\r\n",
          "GET /v1/models HTTP/1.1\r\nHost: [::1].evil.example:" +
              std::to_string(port) + "\r\nOrigin: http://[::1].evil.example:" +
              std::to_string(port) + "\r\n\r\n",
          std::string("GET /v1/models HTTP/1.1\r\nHost: [::1\r\n"
                      "Origin: http://[::1\r\n\r\n"),
          std::string(
              "GET /v1/models HTTP/1.1\r\nHost: localhost:foo@evil.example\r\n"
              "Origin: http://localhost:foo@evil.example\r\n\r\n"),
          std::string("GET /v1/models HTTP/1.1\r\nHost: :80\r\n"
                      "Origin: http://\r\n\r\n"),
          "GET /v1/models HTTP/1.1\r\nOrigin: http://" + host + "\r\n\r\n",
          "GET /v1/models HTTP/1.1\r\nHost: " + host + "\r\nHost: " + host +
              "\r\nOrigin: http://" + host + "\r\n\r\n"}) {
      ExpectStatus(server.Send(bad_host_req), 403);
    }
    ExpectStatus(
        server.Send(
            "GET /v1/models HTTP/1.1\r\nHost: [::1]:" + std::to_string(port) +
            "\r\nOrigin: http://[::1]:" + std::to_string(port) + "\r\n\r\n"),
        200);

    const auto preflight = server.Send(
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: " + host +
        "\r\nOrigin: https://evil.example\r\n"
        "Access-Control-Request-Method: POST\r\n"
        "Access-Control-Request-Headers: authorization, x-test\r\n\r\n");
    ExpectStatus(preflight, 204);
    assert(header_count(preflight, "access-control-allow-origin") == 0);
    assert(header_count(preflight, "access-control-allow-methods") == 0);
    assert(header_count(preflight, "access-control-allow-headers") == 0);
    assert(header_count(preflight, "vary") == 0);

    const auto too_large =
        server.Post("/v1/chat/completions", std::string(512, 'a'));
    ExpectStatus(too_large, 413);
    assert(header_count(too_large, "access-control-allow-origin") == 0);

    // WebSocket rejection runs before route handler dispatch, rejecting bad,
    // null, explicitly empty, duplicate, and DNS-rebound Origin headers.
    for (const auto& bad_ws :
         {ws_handshake(host, {"https://evil.example"}),
          ws_handshake(host, {"null"}), ws_handshake(host, {""}),
          ws_handshake(host, {"   "}),
          ws_handshake(host, {"http://" + host, "https://evil.example"}),
          ws_handshake("evil.example:" + std::to_string(port),
                       {"http://evil.example:" + std::to_string(port)})}) {
      const auto rejected = server.Send(bad_ws);
      ExpectStatus(rejected, 403);
      assert(rejected.find("\"code\":\"forbidden_origin\"") !=
             std::string::npos);
      assert(header_count(rejected, "access-control-allow-origin") == 0);
    }
    assert(!ws_handler_called.load());

    // Non-browser (no Origin) and same-origin loopback WebSockets upgrade
    // cleanly without emitting CORS headers on 101 Switching Protocols.
    const auto ws_no_origin = server.Send(ws_handshake(host, {}));
    ExpectStatus(ws_no_origin, 101);
    assert(header_count(ws_no_origin, "access-control-allow-origin") == 0);
    const auto ws_same = server.Send(ws_handshake(host, {"http://" + host}));
    ExpectStatus(ws_same, 101);
    assert(ws_handler_called.load());
  }

  // Wildcard (`0.0.0.0`) and non-canonical IPv6 loopback (`0::1`) binds must
  // also block DNS rebinding instead of trusting arbitrary `Host` names.
  {
    RunningServer wildcard({.cors_origin = "none"}, false, "0.0.0.0");
    const std::string port = std::to_string(wildcard.server.port());
    ExpectStatus(
        wildcard.Send(
            "GET /v1/models HTTP/1.1\r\nHost: rebind.evil.example:" + port +
            "\r\nOrigin: http://rebind.evil.example:" + port + "\r\n\r\n"),
        403);
    ExpectStatus(
        wildcard.Send("GET /v1/models HTTP/1.1\r\nHost: localhost:" + port +
                      "\r\nOrigin: http://localhost:" + port + "\r\n\r\n"),
        200);

    RunningServer v6_loopback({.cors_origin = "none"}, false, "0::1");
    const std::string v6_port = std::to_string(v6_loopback.server.port());
    ExpectStatus(
        v6_loopback.Send(
            "GET /v1/models HTTP/1.1\r\nHost: rebind.evil.example:" + v6_port +
                "\r\nOrigin: http://rebind.evil.example:" + v6_port +
                "\r\n\r\n",
            false, "::1"),
        403);
    ExpectStatus(
        v6_loopback.Send("GET /v1/models HTTP/1.1\r\nHost: [::1]:" + v6_port +
                             "\r\nOrigin: http://[::1]:" + v6_port + "\r\n\r\n",
                         false, "::1"),
        200);
  }

  // Saturated liveness replies (`WriteAnswerBytes`) obey `--cors-origin`
  // including `none`, explicit origin, and a worst-case 256-byte origin on
  // device-lost 503.
  {
    const auto none_health = saturated_health("none", false);
    ExpectStatus(none_health, 200);
    assert(header_count(none_health, "access-control-allow-origin") == 0);
    assert(header_count(none_health, "vary") == 0);

    const auto explicit_health =
        saturated_health("https://app.example.com", false);
    ExpectStatus(explicit_health, 200);
    assert(HeaderField(explicit_health, "Access-Control-Allow-Origin") ==
           "https://app.example.com");
    assert(HeaderField(explicit_health, "Vary") == "Origin");

    const auto max_lost = saturated_health(exact_max, true);
    ExpectStatus(max_lost, 503);
    assert(max_lost.find("\"code\":\"device_lost\"") != std::string::npos);
    assert(max_lost.size() <= GUFO_HTTP_LIVENESS_REPLY_MAX);
    assert(HeaderField(max_lost, "Access-Control-Allow-Origin") == exact_max);
    assert(HeaderField(max_lost, "Vary") == "Origin");
  }

  // Explicit origin: emits exact origin + `Vary: Origin`, merges `Origin` into
  // pre-existing `Vary` headers (handling `*`, empty, and multi-`Vary`),
  // streams SSE with CORS headers, allows matching/same-origin/non-browser
  // requests, prevents HTTPS-to-HTTP downgrade, and omits CORS on 101.
  {
    RunningServer server({.max_request_body_bytes = 256,
                          .cors_origin = "https://app.example.com"});
    server.server.add("GET", "/ws-cors", [](const auto& req, auto&) {
      return gufo::server::UpgradeWebSocket(req,
                                            [](gufo::server::WebSocket&) {});
    });
    server.server.add("GET", "/vary-test", [](const auto&, auto&) {
      return gufo::server::HttpResponse{
          .body = "{}", .headers = {{"Vary", "Accept-Encoding"}}};
    });
    server.server.add("GET", "/vary-star", [](const auto&, auto&) {
      return gufo::server::HttpResponse{.body = "{}",
                                        .headers = {{"Vary", "*"}}};
    });
    server.server.add("GET", "/vary-empty", [](const auto&, auto&) {
      return gufo::server::HttpResponse{.body = "{}",
                                        .headers = {{"Vary", "  "}}};
    });
    server.server.add("GET", "/vary-multi", [](const auto&, auto&) {
      return gufo::server::HttpResponse{
          .body = "{}",
          .headers = {{"Vary", "Accept-Encoding"}, {"Vary", "Origin"}}};
    });
    const int port = server.server.port();
    const std::string host = "127.0.0.1:" + std::to_string(port);

    const auto models = server.Send(
        "GET /v1/models HTTP/1.1\r\nOrigin: https://app.example.com\r\n\r\n");
    ExpectStatus(models, 200);
    assert(HeaderField(models, "Access-Control-Allow-Origin") ==
           "https://app.example.com");
    assert(HeaderField(models, "Vary") == "Origin");
    assert(header_count(models, "vary") == 1);

    const auto sse_explicit = server.Send(
        "POST /sse-finish HTTP/1.1\r\nOrigin: https://app.example.com\r\n"
        "Content-Length: 0\r\n\r\n");
    ExpectStatus(sse_explicit, 200);
    assert(HeaderField(sse_explicit, "Access-Control-Allow-Origin") ==
           "https://app.example.com");
    assert(HeaderField(sse_explicit, "Vary") == "Origin");

    const auto merged_vary = server.Send(
        "GET /vary-test HTTP/1.1\r\nOrigin: https://app.example.com\r\n\r\n");
    ExpectStatus(merged_vary, 200);
    assert(HeaderField(merged_vary, "Vary") == "Accept-Encoding, Origin");
    assert(header_count(merged_vary, "vary") == 1);

    const auto star_vary = server.Send(
        "GET /vary-star HTTP/1.1\r\nOrigin: https://app.example.com\r\n\r\n");
    ExpectStatus(star_vary, 200);
    assert(HeaderField(star_vary, "Vary") == "*");

    const auto empty_vary = server.Send(
        "GET /vary-empty HTTP/1.1\r\nOrigin: https://app.example.com\r\n\r\n");
    ExpectStatus(empty_vary, 200);
    assert(HeaderField(empty_vary, "Vary") == "Origin");

    const auto multi_vary = server.Send(
        "GET /vary-multi HTTP/1.1\r\nOrigin: https://app.example.com\r\n\r\n");
    ExpectStatus(multi_vary, 200);
    assert(HeaderField(multi_vary, "Vary") == "Accept-Encoding");
    assert(header_count(multi_vary, "vary") == 2);

    const auto preflight = server.Send(
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: " + host +
        "\r\nOrigin: https://app.example.com\r\n"
        "Access-Control-Request-Method: POST\r\n"
        "Access-Control-Request-Headers: authorization, x-test\r\n\r\n");
    ExpectStatus(preflight, 204);
    assert(HeaderField(preflight, "Access-Control-Allow-Origin") ==
           "https://app.example.com");
    assert(HeaderField(preflight, "Access-Control-Allow-Headers") ==
           "authorization, x-test");
    assert(HeaderField(preflight, "Vary") ==
           "Origin, Access-Control-Request-Headers");
    assert(header_count(preflight, "vary") == 1);

    const auto ws_match =
        server.Send(ws_handshake(host, {"https://app.example.com"}));
    ExpectStatus(ws_match, 101);
    assert(header_count(ws_match, "access-control-allow-origin") == 0);
    assert(header_count(ws_match, "vary") == 0);
    ExpectStatus(server.Send(ws_handshake(host, {})), 101);
    ExpectStatus(server.Send(ws_handshake(host, {"http://" + host})), 101);
    ExpectStatus(
        server.Send(ws_handshake("localhost:443", {"https://localhost"})), 101);
    const auto rejected =
        server.Send(ws_handshake(host, {"https://evil.example"}));
    ExpectStatus(rejected, 403);
    assert(rejected.find("\"code\":\"forbidden_origin\"") != std::string::npos);
    assert(HeaderField(rejected, "Access-Control-Allow-Origin") ==
           "https://app.example.com");
  }

  // Explicit `https://` origins must never downgrade the same host to `http://`
  // regardless of port (default `:80`, explicit port, or non-default port).
  {
    RunningServer server({.cors_origin = "https://localhost:8443"});
    const auto downgrade = server.Send(
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n"
        "Origin: http://localhost\r\n\r\n");
    ExpectStatus(downgrade, 403);
    const auto downgrade_port80 = server.Send(
        "GET /v1/models HTTP/1.1\r\nHost: localhost:80\r\n"
        "Origin: http://localhost\r\n\r\n");
    ExpectStatus(downgrade_port80, 403);
    const auto downgrade_other_port = server.Send(
        "GET /v1/models HTTP/1.1\r\nHost: localhost:8080\r\n"
        "Origin: http://localhost:8080\r\n\r\n");
    ExpectStatus(downgrade_other_port, 403);
    const auto https_ok = server.Send(
        "GET /v1/models HTTP/1.1\r\nHost: localhost:443\r\n"
        "Origin: https://localhost\r\n\r\n");
    ExpectStatus(https_ok, 200);
  }
}

void TestFramingAndMetrics() {
  RunningServer server({.max_request_body_bytes = 8192});
  const auto lowercase_head = [](const std::string& response) {
    const auto end = response.find("\r\n\r\n");
    assert(end != std::string::npos);
    auto head = response.substr(0, end + 2);
    for (char& c : head)
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return head;
  };
  const auto preflight =
      server.Send("OPTIONS /v1/models HTTP/1.1\r\nHost: x\r\n\r\n");
  ExpectStatus(preflight, 204);
  assert(preflight.find("\r\n\r\n") == preflight.size() - 4);
  assert(lowercase_head(preflight).find("\r\ncontent-length:") ==
         std::string::npos);
  ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
  // The root path answers like /health so llama-swap Load and preload
  // succeed (#957).
  const auto root = server.Send("GET / HTTP/1.1\r\n\r\n");
  ExpectStatus(root, 200);
  assert(root.find("\"status\":\"ok\"") != std::string::npos);
  for (const std::string header :
       {"Content-Length: nope", "Content-Length: -1", "Content-Length: 4junk",
        "Content-Length: 18446744073709551616",
        "Content-Length: 4\r\nContent-Length: 3", "Transfer-Encoding: gzip",
        "Transfer-Encoding: gzip, chunked",
        "Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked",
        "Content-Length: 5\r\nTransfer-Encoding: chunked", "broken-header",
        "Transfer-Encoding : chunked", "Content-Length\t: 5",
        "X-Test: one\r\n folded", "Bad Name: x"}) {
    ExpectStatus(server.Send("POST /echo HTTP/1.1\r\n" + header + "\r\n\r\n"),
                 400);
  }
  ExpectStatus(server.Send("POST /echo\r\n\r\n"), 400);
  ExpectStatus(server.Send("POST /echo HTTP/1.1 extra\r\n\r\n"), 400);
  // RFC 9112 2.2: a bare LF ends a line and one empty line before the request
  // line is ignored; the request line needs single spaces and a token
  // method, and field values no control bytes.
  ExpectStatus(server.Send("GET /health HTTP/1.1\nHost: a\n\n"), 200);
  ExpectStatus(server.Send("\r\nGET /health HTTP/1.1\r\n\r\n"), 200);
  using std::string_view_literals::operator""sv;
  for (const std::string_view request :
       {"GET  /health HTTP/1.1\r\n\r\n"sv, "GET\t/health HTTP/1.1\r\n\r\n"sv,
        "G@T /health HTTP/1.1\r\n\r\n"sv,
        "GET /health HTTP/1.1\r\nX: a\x01"
        "b\r\n\r\n"sv,
        "GET /health HTTP/1.1\r\nX: a\0b\r\n\r\n"sv}) {
    ExpectStatus(server.Send(request, true), 400);
  }
  // RFC 9112 2.2: hyper ignores multiple leading empty lines ("at least one").
  ExpectStatus(server.Send("\r\n\r\nGET /health HTTP/1.1\r\n\r\n"), 200);
  // At most 100 header fields; more get 431 (RFC 6585 5).
  std::string fields;
  for (int i = 0; i < 100; ++i) {
    fields += "X-" + std::to_string(i) + ": v\r\n";
  }
  ExpectStatus(server.Send("GET /health HTTP/1.1\r\n" + fields + "\r\n"), 200);
  const auto too_many =
      server.Send("GET /health HTTP/1.1\r\n" + fields + "X: v\r\n\r\n");
  ExpectStatus(too_many, 431);
  assert(too_many.find("request_header_fields_too_large") != std::string::npos);
  ExpectStatus(
      server.Send("POST /echo HTTP/1.1\r\nContent-Length: 4\r\n\r\nx", true),
      400);
  // A refused request is answered like any other: a browser client can read
  // the error, and the log names it by request ID.
  const auto too_large =
      server.Send("POST /echo HTTP/1.1\r\nContent-Length: 8193\r\n\r\n");
  ExpectStatus(too_large, 413);
  assert(too_large.find("payload_too_large") != std::string::npos);
  assert(too_large.find("Access-Control-Allow-Origin: *") != std::string::npos);
  assert(!ResponseRequestId(too_large).empty());
  const std::string payload(5000, 'x');
  const auto echo = server.Send(
      "POST /echo HTTP/1.1\r\nContent-Length: 5000\r\nContent-Length: "
      "5000\r\n\r\n" +
      payload);
  ExpectStatus(echo, 200);
  assert(lowercase_head(echo).find("\r\ncontent-length: 5000\r\n") !=
         std::string::npos);
  assert(echo.substr(echo.find("\r\n\r\n") + 4) == payload);
  // Chunked bodies, as aiohttp streams an upload from a generator (#1418),
  // are decoded and held to the same limit as Content-Length bodies.
  const auto chunked = server.Send(
      "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
      "3\r\nabc\r\n4;ext=1\r\ndefg\r\n0\r\n\r\n");
  ExpectStatus(chunked, 200);
  assert(chunked.substr(chunked.find("\r\n\r\n") + 4) == "abcdefg");
  const auto chunked_too_large = server.Send(
      "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
      "2001\r\n" +
      std::string(8193, 'x') + "\r\n0\r\n\r\n");
  ExpectStatus(chunked_too_large, 413);
  assert(chunked_too_large.find("payload_too_large") != std::string::npos);

  const std::string body = R"({"prompt":"hi","n_predict":1})";
  const auto response =
      server.Send("POST /completion HTTP/1.1\r\nContent-Length: " +
                  std::to_string(body.size()) + "\r\n\r\n" + body);
  ExpectStatus(response, 200);
  const auto parsed =
      gufo::json::parse(response.substr(response.find("\r\n\r\n") + 4));
  const auto* timings = parsed.find("timings");
  assert(timings != nullptr);
  assert(timings->member_double("prompt_n") == 2);
  assert(timings->member_double("cache_n") == 8);
  assert(timings->member_double("prompt_per_second") == 500);
  assert(timings->member_double("prompt_per_token_ms") == 2);
}

// curl sends "Expect: 100-continue" before a body over 1 MiB and waits for
// the interim response; without it, every large upload stalls for a second.
void TestExpectContinue() {
  RunningServer server({.max_request_body_bytes = 8192});
  for (const std::string expect :
       {"Expect: 100-continue", "expect: 100-Continue"}) {
    const net::Socket fd = server.Connect();
    const std::string head =
        "POST /echo HTTP/1.1\r\n" + expect + "\r\nContent-Length: 5\r\n\r\n";
    assert(net::SendNoSignal(fd, head.data(), head.size()) ==
           static_cast<std::intptr_t>(head.size()));
    // The interim response arrives before any body byte is sent.
    const std::string_view interim = "HTTP/1.1 100 Continue\r\n\r\n";
    std::string response;
    char buffer[4096];
    while (response.size() < interim.size()) {
      const auto count =
          net::Receive(fd, buffer, interim.size() - response.size());
      assert(count > 0);
      response.append(buffer, static_cast<std::size_t>(count));
    }
    assert(response == interim);
    assert(net::SendNoSignal(fd, "hello", 5) == 5);
    response.clear();
    for (;;) {
      const auto count = net::Receive(fd, buffer, sizeof(buffer));
      assert(count >= 0);
      if (count == 0)
        break;
      response.append(buffer, static_cast<std::size_t>(count));
    }
    net::CloseSocket(fd);
    ExpectStatus(response, 200);
    assert(response.substr(response.find("\r\n\r\n") + 4) == "hello");
  }
  // An oversized body gets its final status instead of the interim one.
  ExpectStatus(server.Send("POST /echo HTTP/1.1\r\nExpect: 100-continue\r\n"
                           "Content-Length: 8193\r\n\r\n"),
               413);
}

// The images of a request share 3/4 of the body limit, at least 20 MiB
// (#1971): two 11 MiB images fit a 32 MiB body in every chat API.
void TestImageBudgetFollowsBodyLimit() {
  RunningServer server({.max_request_body_bytes = std::size_t{32} << 20});
  server.backend->image_support = true;
  const auto url = "data:image/png;base64," +
                   std::string((std::size_t{11} << 20) / 3 * 4, 'A');
  const auto chat_image =
      R"({"type":"image_url","image_url":{"url":")" + url + R"("}})";
  ExpectStatus(server.Post("/v1/chat/completions",
                           R"({"model":"test","messages":[{"role":"user",)"
                           R"("content":[)" +
                               chat_image + "," + chat_image + "]}]}"),
               200);
  assert(server.backend->LastCall().chat.messages.back().images.size() == 2);
  const auto input_image =
      R"({"type":"input_image","image_url":")" + url + R"("})";
  ExpectStatus(server.Post("/v1/responses",
                           R"({"model":"test","input":[{"role":"user",)"
                           R"("content":[)" +
                               input_image + "," + input_image + "]}]}"),
               200);
  assert(server.backend->LastCall().chat.messages.back().images.size() == 2);
}

void TestFallbackBackendMetrics() {
  namespace metrics = gufo::server::testing;
  RunningServer server;
  struct Endpoint {
    const char* path;
    const char* body;
  };
  for (const auto& endpoint : {
           Endpoint{"/v1/chat/completions",
                    R"({"messages":[{"role":"user","content":"hi"}]})"},
           Endpoint{"/v1/completions", R"({"prompt":"hi"})"},
           Endpoint{"/v1/responses", R"({"input":"hi"})"},
       }) {
    for (const bool stream : {false, true}) {
      const auto prompt_before = metrics::TotalPromptTokens();
      const auto generated_before = metrics::TotalGenTokens();
      const auto cached_before = metrics::TotalCachedPromptTokens();
      const auto rounds_before = metrics::TotalDraftRounds();
      const auto drafts_before = metrics::TotalDraftTokens();
      const auto accepted_before = metrics::TotalDraftAcceptedTokens();
      const auto prompt_seconds_before = metrics::TotalPromptSeconds();
      const auto gen_seconds_before = metrics::TotalGenSeconds();
      auto body = gufo::json::parse(endpoint.body);
      body["model"] = "test";
      body["stream"] = stream;
      ExpectStatus(server.Post(endpoint.path, body.dump()), 200);
      const auto response = server.Send("GET /metrics HTTP/1.1\r\n\r\n");
      ExpectStatus(response, 200);
      // The backend reports 10 prompt tokens, of which 8 were cached.
      assert(response.find("llamacpp:prompt_tokens_total " +
                           std::to_string(prompt_before + 2) + "\n") !=
             std::string::npos);
      assert(response.find("llamacpp:prompt_tokens_cached_total " +
                           std::to_string(cached_before + 8) + "\n") !=
             std::string::npos);
      assert(response.find("llamacpp:spec_decode_num_drafts_total " +
                           std::to_string(rounds_before + 2) + "\n") !=
             std::string::npos);
      assert(response.find("llamacpp:spec_decode_num_draft_tokens_total " +
                           std::to_string(drafts_before + 8) + "\n") !=
             std::string::npos);
      assert(response.find("llamacpp:spec_decode_num_accepted_tokens_total " +
                           std::to_string(accepted_before + 4) + "\n") !=
             std::string::npos);
      assert(metrics::TotalPromptSeconds() - prompt_seconds_before > 0.0039 &&
             metrics::TotalGenSeconds() - gen_seconds_before > 0.0019);
      assert(metrics::MaxSequenceTokens() >= 11);
      assert(response.find("llamacpp:tokens_predicted_total " +
                           std::to_string(generated_before + 1) + "\n") !=
             std::string::npos);
    }
  }
  struct Case {
    std::size_t prefill, cached;
    bool cancelled;
    std::size_t expected_prompt;
  };
  for (const auto& test : {
           Case{6, 4, false, 6},
           Case{0, 4, false, 6},
           Case{0, 10, false, 0},
           Case{0, 20, false, 0},
           Case{0, 0, true, 0},
           Case{3, 0, true, 3},
       }) {
    const auto prompt_before = metrics::TotalPromptTokens();
    const auto generated_before = metrics::TotalGenTokens();
    TextGenerationBackend::Result result;
    result.prompt_tokens = 10;
    result.cached_prompt_tokens = test.cached;
    result.prefill_tokens = test.prefill;
    result.completion_tokens = 2;
    result.cancelled = test.cancelled;
    gufo::server::RecordServerMetrics(result);
    assert(metrics::TotalPromptTokens() ==
           prompt_before + test.expected_prompt);
    assert(metrics::TotalGenTokens() == generated_before + 2);
  }
}

// /props reports what the server runs, as llama-server's does, so a client
// can record which model, build and settings answered it.
void TestLlamaProps() {
  RunningServer server;
  const auto props = [&](const std::string& path) {
    const auto response = server.Send("GET " + path + " HTTP/1.1\r\n\r\n");
    ExpectStatus(response, 200);
    return gufo::json::parse(response.substr(response.find("\r\n\r\n") + 4));
  };

  // Nothing is invented for what the backend does not report.
  const auto bare = props("/props");
  assert(bare.member_str("model") == "test");
  assert(bare.member_str("model_alias") == "test");
  assert(!bare.contains("model_path"));
  assert(!bare.contains("build_info"));
  assert(!bare.contains("total_slots"));
  const auto* generation = bare.find("default_generation_settings");
  assert(generation != nullptr && generation->member_size("n_ctx") == 65536);
  const auto* params = generation->find("params");
  assert(params->contains("temperature"));
  assert(params->find("n_predict")->as_double() == -1.0);
  assert(params->find("max_tokens")->as_double() == -1.0);
  assert(!bare.find("modalities")->find("vision")->as_bool(true));

  server.backend->served_path = "/models/model-00001-of-00002.gguf";
  server.backend->served_build = "0.2.0 (abc1234)";
  server.backend->sessions.resize(2);
  server.backend->image_support = true;
  server.backend->defaults.max_tokens = 512;
  const auto full = props("/props");
  assert(full.member_str("model_path") == "/models/model-00001-of-00002.gguf");
  assert(full.member_str("build_info") == "0.2.0 (abc1234)");
  assert(full.member_size("total_slots") == 2);
  assert(full.find("default_generation_settings")
             ->find("params")
             ->member_size("n_predict") == 512);
  assert(full.find("modalities")->find("vision")->as_bool());

  // ?model= is accepted and not required, as outside llama-server router mode.
  const auto named = props("/props?model=alias");
  assert(named.member_str("model") == "alias");
  assert(named.member_str("model_alias") == "test");
  assert(named.member_str("build_info") == "0.2.0 (abc1234)");
}

void TestApplyTemplate() {
  RunningServer server;
  const std::string chat = R"({"messages":[{"role":"system","content":"sys"},
      {"role":"user","content":"ping"}],
      "tools":[{"type":"function","function":{"name":"t","parameters":
        {"type":"object","properties":{"a":{"type":"string"}}}}}]})";
  const int calls = server.backend->calls;

  // A backend that cannot render its template as text says so.
  ExpectStatus(server.Post("/apply-template", chat), 501);

  // The prompt is the backend's render of the parsed Chat request; no model
  // field is needed, as outside llama-server router mode.
  server.backend->rendered_prompt = "<rendered>";
  server.backend->reasoning.enabled = true;
  server.backend->reasoning.effort = gufo::ReasoningEffort::kMedium;
  const auto response = server.Post("/apply-template", chat);
  ExpectStatus(response, 200);
  const auto body =
      gufo::json::parse(response.substr(response.find("\r\n\r\n") + 4));
  assert(body.member_str("prompt") == "<rendered>");
  assert(body.find("model") == nullptr);
  const auto rendered = server.backend->rendered_chat;
  assert(rendered.messages.size() == 2 && rendered.tools.size() == 1);
  // A request that sets no reasoning renders at the server's defaults, which
  // is what makes them observable; a request's own effort wins.
  assert(rendered.reasoning.enabled == true &&
         rendered.reasoning.effort == gufo::ReasoningEffort::kMedium);
  ExpectStatus(server.Post("/apply-template",
                           R"({"reasoning_effort":"low",
                               "messages":[{"role":"user","content":"hi"}]})"),
               200);
  assert(server.backend->rendered_chat.reasoning.effort ==
         gufo::ReasoningEffort::kLow);

  ExpectStatus(server.Post("/apply-template", R"({"messages":[]})"), 400);
  // A forwarded streaming Chat body renders like any other.
  ExpectStatus(
      server.Post(
          "/apply-template",
          R"({"stream":true,"messages":[{"role":"user","content":"hi"}]})"),
      200);
  ExpectStatus(server.Post("/apply-template",
                           R"({"model":"other",
                               "messages":[{"role":"user","content":"hi"}]})"),
               404);
  // A template error is the request's, as in Chat.
  server.backend->render_error = "No user query found in messages.";
  const auto invalid = server.Post("/apply-template", chat);
  ExpectStatus(invalid, 400);
  assert(invalid.find("No user query found") != std::string::npos);
  server.backend->render_error.reset();
  // Rendering never generates.
  assert(server.backend->calls == calls);
  server.backend->rendered_prompt.reset();
  server.backend->reasoning = {};
}

void TestLlamaTokenize() {
  RunningServer server;
  const int calls = server.backend->calls;

  // A backend that cannot tokenize says so.
  ExpectStatus(server.Post("/tokenize", R"({"content":"hi"})"), 501);

  // The ids are the backend's for the content, unchanged; the control-token
  // spelling reaches it as text, for the tokenizer to parse.
  server.backend->token_ids = std::vector<std::uint32_t>{151644, 872, 7};
  const auto response =
      server.Post("/tokenize", R"({"content":"<|im_start|>user hi"})");
  ExpectStatus(response, 200);
  const auto body =
      gufo::json::parse(response.substr(response.find("\r\n\r\n") + 4));
  const auto* tokens = body.find("tokens");
  assert(tokens != nullptr && tokens->is_array() && tokens->size() == 3);
  assert(tokens->items()[0].as_size() == 151644 &&
         tokens->items()[2].as_size() == 7);
  assert(server.backend->tokenized_text == "<|im_start|>user hi");

  // llama-server's defaults are accepted when sent; other values change the
  // tokens and are refused rather than ignored.
  ExpectStatus(server.Post("/tokenize", R"({"content":"hi","add_special":false,
                                            "parse_special":true,
                                            "with_pieces":false})"),
               200);
  ExpectStatus(
      server.Post("/tokenize", R"({"content":"hi","add_special":true})"), 400);
  ExpectStatus(
      server.Post("/tokenize", R"({"content":"hi","parse_special":false})"),
      400);
  ExpectStatus(
      server.Post("/tokenize", R"({"content":"hi","with_pieces":true})"), 400);
  ExpectStatus(
      server.Post("/tokenize", R"({"content":"hi","add_special":"no"})"), 400);
  ExpectStatus(server.Post("/tokenize", R"({"content":["hi"]})"), 400);
  ExpectStatus(server.Post("/tokenize", R"({})"), 400);
  ExpectStatus(server.Post("/tokenize", "not json"), 400);

  // Empty content is no tokens, as in llama-server.
  server.backend->token_ids = std::vector<std::uint32_t>{};
  const auto empty = server.Post("/tokenize", R"({"content":""})");
  ExpectStatus(empty, 200);
  const auto none = gufo::json::parse(empty.substr(empty.find("\r\n\r\n") + 4));
  assert(none.find("tokens") != nullptr && none.find("tokens")->is_array() &&
         none.find("tokens")->empty());
  // Tokenizing never generates.
  assert(server.backend->calls == calls);
  server.backend->token_ids.reset();
}

void TestOpenAiInputTokens() {
  RunningServer server;
  const auto body_of = [](const std::string& wire) {
    return gufo::json::parse(wire.substr(wire.find("\r\n\r\n") + 4));
  };
  struct Endpoint {
    const char* path;
    const char* body;
    const char* input;
  };
  const Endpoint endpoints[] = {
      {"/v1/chat/completions",
       R"({"model":"test","messages":[{"role":"system","content":"sys"},
           {"role":"user","content":"café 東京"}]})",
       "messages"},
      {"/v1/responses",
       R"({"model":"test","instructions":"sys","input":"café 東京"})", "input"},
  };
  server.backend->reasoning.enabled = true;
  server.backend->reasoning.effort = gufo::ReasoningEffort::kMedium;
  for (const auto& endpoint : endpoints) {
    const auto path = std::string(endpoint.path) + "/input_tokens";
    auto body = gufo::json::parse(endpoint.body);
    const int calls = server.backend->calls;
    // A registered endpoint reports an unsupported backend, not a fake count.
    const auto unsupported = server.Post(path, body.dump());
    ExpectStatus(unsupported, 501);
    assert(body_of(unsupported).find("error")->member_str("code") ==
           "not_implemented");

    // Sizing must not reject a prompt merely because it exceeds the context.
    server.backend->chat_token_count = server.backend->max_context() + 1;
    const auto slots_before =
        body_of(server.Send("GET /slots HTTP/1.1\r\n\r\n")).dump();
    for (const auto stream : {gufo::json::Value(), gufo::json::Value(false),
                              gufo::json::Value(true)}) {
      body["stream"] = stream;
      const auto wire = server.Post(path, body.dump());
      ExpectStatus(wire, 200);
      assert(wire.find("text/event-stream") == std::string::npos);
      const auto counted = body_of(wire);
      assert(counted.size() == 2);
      assert(counted.member_str("object") == "response.input_tokens");
      assert(counted.member_size("input_tokens") == 65537);
      const auto& chat = server.backend->counted_chat;
      assert(chat.messages.size() == 2);
      assert(chat.messages[0].role == gufo::tokenization::ChatRole::kSystem);
      assert(chat.messages[0].content == "sys");
      assert(chat.messages[1].content == "café 東京");
      assert(chat.reasoning.enabled == true);
      assert(chat.reasoning.effort == gufo::ReasoningEffort::kMedium);
      assert(!chat.client_id.empty());
    }
    assert(server.backend->calls == calls);
    assert(body_of(server.Send("GET /slots HTTP/1.1\r\n\r\n")).dump() ==
           slots_before);
    // Generation still receives the same conversation and defaults.
    body["stream"] = false;
    ExpectStatus(server.Post(endpoint.path, body.dump()), 200);
    const auto generated = server.backend->LastCall().chat;
    assert(generated.messages.size() ==
           server.backend->counted_chat.messages.size());
    assert(generated.messages[0].content == "sys");
    assert(generated.messages[1].content == "café 東京");
    assert(generated.reasoning.effort == gufo::ReasoningEffort::kMedium);
    assert(generated.client_id == server.backend->counted_chat.client_id);

    for (const auto* invalid : {"{", "[]", "null"})
      ExpectStatus(server.Post(path, invalid), 400);
    for (const auto* field : {"model", "stream"}) {
      auto invalid = body;
      invalid[field] = 42;
      ExpectStatus(server.Post(path, invalid.dump()), 400);
    }
    auto invalid = body;
    invalid[endpoint.input] = gufo::json::Value::array();
    ExpectStatus(server.Post(path, invalid.dump()), 400);
    invalid = body;
    invalid["model"] = "not-loaded";
    ExpectStatus(server.Post(path, invalid.dump()), 404);
    for (int failure : {1, 2}) {
      server.backend->count_failure = failure;
      const auto rejected = server.Post(path, body.dump());
      ExpectStatus(rejected, 400);
      assert(body_of(rejected).find("error")->member_str("code") ==
             (failure == 1 ? "invalid_prompt" : "context_length_exceeded"));
    }
    server.backend->count_failure = 0;
    server.backend->chat_token_count = 0;
    const auto zero = server.Post(path, body.dump());
    ExpectStatus(zero, 200);
    assert(body_of(zero).member_size("input_tokens", 99) == 0);
    server.backend->chat_token_count.reset();
    assert(server.backend->calls == calls + 1);
  }

  server.backend->chat_token_count = 1234;
  const int calls = server.backend->calls;
  for (const auto& [path, body] :
       {std::pair{"/v1/chat/completions/input_tokens",
                  R"({"model":"test","messages":[
                       {"role":"user","content":"look"},
                       {"role":"assistant","content":null,"tool_calls":[
                         {"id":"call_1","type":"function","function":
                           {"name":"look","arguments":"{}"}}]},
                       {"role":"tool","tool_call_id":"call_1","content":"found"}],
                       "tools":[{"type":"function","function":{"name":"look",
                         "parameters":{"type":"object"}}}],
                       "tool_choice":{"type":"function","function":{"name":"look"}},
                       "parallel_tool_calls":false,"reasoning_effort":"high"})"},
        std::pair{"/v1/responses/input_tokens",
                  R"({"model":"test","input":[
                       {"role":"user","content":"look"},
                       {"type":"function_call","call_id":"call_1","name":"look","arguments":"{}"},
                       {"type":"function_call_output","call_id":"call_1","output":"found"}],
                       "tools":[{"type":"function","name":"look","parameters":{"type":"object"}}],
                       "tool_choice":{"type":"function","name":"look"},
                       "parallel_tool_calls":false,"reasoning":{"effort":"high"}})"}}) {
    ExpectStatus(server.Post(path, body), 200);
    const auto& chat = server.backend->counted_chat;
    assert(chat.messages.size() == 3 && chat.tools.size() == 1);
    assert(chat.tools[0].name == "look");
    assert(chat.messages[1].tool_calls.size() == 1);
    assert(chat.messages[2].tool_call_id == "call_1");
    assert(chat.messages[2].content == "found");
    assert(chat.forced_tool_name == "look" && !chat.parallel_tool_calls);
    assert(chat.reasoning.effort == gufo::ReasoningEffort::kHigh);
  }
  for (const auto& [path, body] :
       {std::pair{"/v1/chat/completions/input_tokens",
                  R"({"model":"test","messages":[{"role":"user","content":[
                       {"type":"text","text":"pixels:"},
                       {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID","detail":"low"}}]}],
                       "response_format":{"type":"json_schema","json_schema":{
                         "name":"color","description":"Return a color.","schema":{"type":"object"}}}})"},
        std::pair{"/v1/responses/input_tokens",
                  R"({"model":"test","input":[{"role":"user","content":[
                       {"type":"input_text","text":"pixels:"},
                       {"type":"input_image","image_url":"data:image/png;base64,AQID","detail":"low"}]}],
                       "text":{"format":{"type":"json_schema","name":"color",
                         "description":"Return a color.","schema":{"type":"object"}}}})"}}) {
    server.backend->image_support = false;
    ExpectStatus(server.Post(path, body), 400);
    server.backend->image_support = true;
    ExpectStatus(server.Post(path, body), 200);
    const auto& chat = server.backend->counted_chat;
    assert(chat.messages.size() == 1 && chat.messages[0].images.size() == 1);
    const auto& image = chat.messages[0].images[0];
    assert(image.offset == 7);
    assert(*image.bytes == std::vector<std::uint8_t>({1, 2, 3}));
    assert(image.detail == gufo::tokenization::ChatMessage::ImageDetail::kLow);
    assert(chat.response_format != nullptr);
    assert(chat.response_format_description == "Return a color.");
  }
  assert(server.backend->calls == calls);
}

void TestLlamaSlotsAndMetrics() {
  RunningServer server;
  const auto get = [&](const std::string& path) {
    const auto response = server.Send("GET " + path + " HTTP/1.1\r\n\r\n");
    ExpectStatus(response, 200);
    return response.substr(response.find("\r\n\r\n") + 4);
  };
  const auto expect_slot = [](const gufo::json::Value& slot, std::size_t id,
                              bool processing) {
    assert(slot.member_size("id", 99) == id);
    assert(slot.member_size("n_ctx") == 65536);
    assert(slot.find("speculative")->is_bool());
    assert(slot.find("is_processing")->as_bool(!processing) == processing);
    assert(slot.find("state")->as_double() == (processing ? 1 : 0));
    assert(slot.find("task_id")->as_double() ==
           slot.find("id_task")->as_double());
    for (const char* key :
         {"n_prompt_tokens", "n_prompt_tokens_cache",
          "n_prompt_tokens_processed", "prompt_ms", "predicted_ms",
          "draft_rounds", "draft_proposed", "draft_accepted"}) {
      assert(slot.find(key)->is_number());
    }
    assert(slot.find("prompt")->is_string() &&
           slot.member_str("prompt").empty());
    assert(slot.member_str("model") == "test");
    const auto* next = slot.find("next_token");
    assert(next != nullptr && next->is_array() && next->size() == 1);
    const auto& token = next->items().front();
    assert(token.find("has_next_token")->as_bool(!processing) == processing);
    assert(token.find("has_new_line")->is_bool());
    assert(token.find("n_remain")->is_number() &&
           token.find("n_decoded")->is_number());
  };

  // Backends without a session pool report one idle slot.
  auto slots = gufo::json::parse(get("/slots"));
  assert(slots.is_array() && slots.size() == 1);
  const auto& fallback = slots.items().front();
  expect_slot(fallback, 0, false);
  assert(fallback.find("id_task")->as_double() == -1);
  assert(fallback.member_size("n_prompt_tokens", 99) == 0);
  assert(fallback.find("next_token")
             ->items()
             .front()
             .find("n_remain")
             ->as_double() == -1);
  assert(get("/metrics").find("llamacpp:kv_cache_usage_ratio 0\n") !=
         std::string::npos);

  server.backend->sessions.resize(2);
  server.backend->sessions[1] = {
      .processing = true,
      .speculative = true,
      .request_id = 42,
      .prompt_tokens = 10,
      .cached_prompt_tokens = 8,
      .processed_prompt_tokens = 2,
      .generated_tokens = 3,
      .remaining_tokens = 5,
      .prefill_ms = 12.5,
      .decode_ms = 30.25,
      .draft_rounds = 2,
      .draft_tokens = 7,
      .draft_accepted_tokens = 5,
  };
  slots = gufo::json::parse(get("/v1/slots"));
  assert(slots.size() == 2);
  expect_slot(slots.items()[0], 0, false);
  const auto& busy = slots.items()[1];
  expect_slot(busy, 1, true);
  assert(busy.find("speculative")->as_bool() &&
         busy.member_size("id_task") == 42 &&
         busy.member_size("n_prompt_tokens") == 10 &&
         busy.member_size("n_prompt_tokens_cache") == 8 &&
         busy.member_size("n_prompt_tokens_processed") == 2 &&
         busy.find("prompt_ms")->as_double() == 12.5 &&
         busy.find("predicted_ms")->as_double() == 30.25 &&
         busy.member_size("draft_rounds") == 2 &&
         busy.member_size("draft_proposed") == 7 &&
         busy.member_size("draft_accepted") == 5);
  assert(slots.items()[0].find("predicted_ms")->as_double() == 0.0 &&
         slots.items()[0].member_size("draft_proposed", 99) == 0);
  const auto& token = busy.find("next_token")->items().front();
  assert(token.member_size("n_remain") == 5 &&
         token.member_size("n_decoded") == 3);

  const auto metrics = get("/metrics");
  assert(metrics.find("# HELP gufo_device_lost_total ") != std::string::npos);
  assert(metrics.find("# TYPE gufo_device_lost_total counter\n") !=
         std::string::npos);
  assert(metrics.find("gufo_device_lost_total 0\n") != std::string::npos);
  for (const std::string counter : {"gufo_spec_lookup_tokens_total",
                                    "gufo_spec_lookup_accepted_tokens_total"}) {
    assert(metrics.find("# TYPE " + counter + " counter\n") !=
           std::string::npos);
  }
  const std::string ratio_prefix = "llamacpp:kv_cache_usage_ratio ";
  const auto ratio_pos = metrics.find("\n" + ratio_prefix);
  assert(ratio_pos != std::string::npos);
  assert(std::stod(metrics.substr(ratio_pos + 1 + ratio_prefix.size())) ==
         13.0 / (2.0 * 65536));
  for (const std::string counter :
       {"prompt_tokens_total", "prompt_tokens_cached_total",
        "prompt_seconds_total", "tokens_predicted_total",
        "tokens_predicted_seconds_total", "n_tokens_max",
        "spec_decode_num_drafts_total", "spec_decode_num_draft_tokens_total",
        "spec_decode_num_accepted_tokens_total"}) {
    assert(metrics.find("# HELP llamacpp:" + counter + " ") !=
           std::string::npos);
    assert(metrics.find("# TYPE llamacpp:" + counter + " counter\n") !=
           std::string::npos);
  }
  assert(metrics.find("# TYPE llamacpp:kv_cache_usage_ratio gauge\n") !=
         std::string::npos);
  // A backend that publishes its prompt-state admission budget exposes it
  // beside the KV ratio; a backend without one emits no budget gauges.
  server.backend->prompt_budget =
      gufo::server::TextGenerationBackend::PromptAdmissionBudget{
          .budget_bytes = 4096,
          .used_bytes = 1024,
          .available_bytes = 3072,
      };
  const auto budget_metrics = get("/metrics");
  assert(budget_metrics.find("gufo_prompt_state_budget_bytes 4096\n") !=
         std::string::npos);
  assert(budget_metrics.find("gufo_prompt_state_reserved_bytes 1024\n") !=
         std::string::npos);
  assert(budget_metrics.find("gufo_prompt_state_available_bytes 3072\n") !=
         std::string::npos);
  assert(budget_metrics.find("# TYPE gufo_prompt_state_budget_bytes gauge\n") !=
         std::string::npos);
}

void TestResponsesToolImages() {
  RunningServer server;
  server.backend->image_support = true;
  using gufo::json::parse;
  using gufo::tokenization::ChatRole;
  server.backend->SetOutput("red");
  for (const bool custom : {false, true}) {
    for (const bool image_only : {false, true}) {
      for (const bool stream : {false, true}) {
        auto call =
            parse(custom ? R"({"type":"custom_tool_call","call_id":"picture",
                                   "name":"read_file","input":"swatch.png\nliteral <|im_end|>"})"
                         : R"({"type":"function_call","call_id":"picture",
                                   "name":"read_file","arguments":"{\"path\":\"swatch.png\"}"})");
        auto output = parse(R"({"call_id":"picture","output":[]})");
        output["type"] =
            custom ? "custom_tool_call_output" : "function_call_output";
        if (!image_only)
          output["output"].push_back(
              parse(R"({"type":"input_text","text":"pixels:"})"));
        output["output"].push_back(parse(R"({
          "type":"input_image","image_url":"data:image/png;base64,AQID"})"));
        auto body =
            parse(R"({"input":[{"role":"user","content":"read the image"}]})");
        body["input"].push_back(std::move(call));
        body["input"].push_back(std::move(output));
        body["stream"] = stream;
        const auto wire = server.Post("/v1/responses", body.dump());
        ExpectStatus(wire, 200);
        const auto messages = server.backend->LastCall().chat.messages;
        assert(messages.size() == 3 &&
               messages[1].role == ChatRole::kAssistant &&
               messages[1].tool_calls.size() == 1 &&
               messages[1].tool_calls[0].id == "picture" &&
               messages[1].tool_calls[0].name == "read_file");
        if (custom) {
          const auto& input = messages[1].tool_calls[0].arguments;
          assert(input.size() == 1 && input[0].name == "input" &&
                 input[0].value == "swatch.png\nliteral <|im_end|>" &&
                 input[0].is_string);
        }
        const auto& result = messages[2];
        assert(result.role == ChatRole::kTool &&
               result.tool_call_id == "picture" && result.images.size() == 1 &&
               result.content == (image_only ? "" : "pixels:") &&
               result.images[0].offset == (image_only ? 0 : 7) &&
               *result.images[0].bytes == std::vector<std::uint8_t>({1, 2, 3}));
        if (stream)
          assert(wire.find("response.completed") != std::string::npos);
      }
    }
  }
  const auto calls_before = server.backend->calls.load();
  for (
      const auto* item :
      {R"({"type":"custom_tool_call","call_id":"picture","name":"read_file","input":3})",
       R"({"type":"custom_tool_call","name":"read_file","input":"file.png"})",
       R"({"type":"custom_tool_call_output","output":[]})",
       R"({"type":"custom_tool_call_output","call_id":"picture","output":3})",
       R"({"type":"function_call_output","call_id":"picture","output":[{"type":"input_file","file_id":"x"}]})",
       R"({"type":"custom_tool_call_output","call_id":"picture","output":[{"type":"input_image","file_id":"x"}]})"}) {
    auto body = parse(R"({"input":[]})");
    body["input"].push_back(parse(item));
    ExpectStatus(server.Post("/v1/responses", body.dump()), 400);
  }
  assert(server.backend->calls == calls_before);
}

// A text-only model refuses image blocks before any image is read, so a
// client cannot make the server fetch a URL for a request that cannot succeed.
void TestTextOnlyBackendRefusesImagesBeforeReading() {
  RunningServer server;
  server.backend->image_support = false;
  const int calls = server.backend->calls;
  // An unresolvable host or invalid base64 would produce a different error
  // if the image were fetched or decoded.
  for (const auto* url : {"https://image-fetch-must-not-happen.invalid/x.png",
                          "data:image/png;base64,!!!not-base64!!!"}) {
    const std::string messages =
        std::string(R"({"messages":[{"role":"user","content":[{"type":"image",)"
                    R"("source":{"type":"url","url":")") +
        url + R"("}}]}]})";
    const std::string responses =
        std::string(
            R"({"input":[{"role":"user","content":[{"type":"input_image",)"
            R"("image_url":")") +
        url + R"("}]}]})";
    for (const auto& [path, body] :
         {std::pair<std::string, std::string>{"/v1/messages", messages},
          {"/v1/messages/count_tokens", messages},
          {"/v1/responses", responses}}) {
      const auto rejected = server.Post(path, body);
      ExpectStatus(rejected, 400);
      assert(rejected.find("does not support image input") !=
             std::string::npos);
    }
  }
  assert(server.backend->calls == calls);
}

// The server reads image URLs on its blocking threads, where the HTTP client
// runs its own runtime. Loopback destinations are refused before connecting,
// with the ordinary message rather than an internal failure.
void TestImageUrlsRefuseLoopback() {
  RunningServer server;
  server.backend->image_support = true;
  for (const auto* url :
       {"https://127.0.0.1:9/x.png", "https://localhost:9/x.png",
        "https://[::1]:9/x.png"}) {
    const std::string body =
        std::string(R"({"max_tokens":8,"messages":[{"role":"user","content":[)"
                    R"({"type":"image","source":{"type":"url","url":")") +
        url + R"("}}]}]})";
    const auto rejected = server.Post("/v1/messages", body);
    ExpectStatus(rejected, 400);
    assert(rejected.find("cannot download image within size/time limits") !=
           std::string::npos);
  }
}

void TestCompatibilityRequests() {
  RunningServer server;
  server.backend->image_support = true;
  using gufo::json::parse;
  const auto response_body = [](const std::string& response) {
    ExpectStatus(response, 200);
    return parse(response.substr(response.find("\r\n\r\n") + 4));
  };
  struct Endpoint {
    const char *path, *body, *limit;
  };
  for (const auto& endpoint : {
           Endpoint{"/v1/completions", R"({"prompt":"hi"})", "max_tokens"},
           Endpoint{"/v1/responses", R"({"input":"hi"})", "max_output_tokens"},
           Endpoint{"/v1/messages",
                    R"({"messages":[{"role":"user","content":"hi"}]})",
                    "max_tokens"},
           Endpoint{"/completion", R"({"prompt":"hi"})", "n_predict"},
       }) {
    auto body = parse(endpoint.body);
    response_body(server.Post(endpoint.path, body.dump()));
    assert(server.backend->LastCall().max_tokens == 0);
    auto unset = body;
    for (const auto* field : {"stream", "echo", "store", "background"})
      unset[field] = nullptr;
    response_body(server.Post(endpoint.path, unset.dump()));
    assert(server.backend->LastCall().max_tokens == 0);
    server.backend->defaults.provider = gufo::sampling::PresetDefaults(
        gufo::sampling::TextModelPreset::kQwen38);
    server.backend->defaults.supplied = {};
    server.backend->reasoning.enabled = false;
    response_body(server.Post(endpoint.path, body.dump()));
    const auto preset = server.backend->LastCall().sampling;
    assert(preset.temperature == 0.7F && preset.top_p == 0.8F &&
           preset.top_k == 20 && preset.presence_penalty == 1.5F);
    server.backend->defaults.sampling.top_k = 0;
    server.backend->defaults.supplied.top_k = true;
    body["temperature"] = 0;
    body["presence_penalty"] = 0;
    response_body(server.Post(endpoint.path, body.dump()));
    const auto overridden = server.backend->LastCall().sampling;
    assert(overridden.temperature == 0 && overridden.top_k == 0 &&
           overridden.top_p == 0.8F && overridden.presence_penalty == 0);
    server.backend->defaults = {};
    server.backend->reasoning = {};
    body["model"] = "test";
    body[endpoint.limit] = 1;
    body["temperature"] = 0.6;
    body["top_k"] = 40;
    body["top_p"] = 0.9;
    body["seed"] = 123;
    body["repeat_penalty"] = 1.1;
    const auto output = response_body(server.Post(endpoint.path, body.dump()));
    const auto last = server.backend->LastCall();
    for (int failure : {1, 2}) {
      server.backend->failure = failure;
      const auto rejected = server.Post(endpoint.path, body.dump());
      ExpectStatus(rejected, 400);
      assert(rejected.find(failure == 1
                               ? "context_length_exceeded"
                               : "invalid_prompt") != std::string::npos);
    }
    // Messages names the sizes in Anthropic's wording, which Claude Code
    // answers by compacting; the other endpoints keep the server's message.
    server.backend->failure = 9;
    const bool messages = std::string_view(endpoint.path) == "/v1/messages";
    const auto too_long = server.Post(endpoint.path, body.dump());
    ExpectStatus(too_long, 400);
    assert(too_long.find("context_length_exceeded") != std::string::npos);
    assert(
        (too_long.find("prompt is too long: 300000 tokens > 262143 maximum") !=
         std::string::npos) == messages);
    assert((too_long.find("prompt exceeds the context") != std::string::npos) !=
           messages);
    server.backend->failure = 0;
    assert(last.client_id == "127.0.0.1");
    assert(last.max_tokens == 1 && last.sampling.temperature == 0.6F &&
           last.sampling.top_k == 40 && last.sampling.top_p == 0.9F &&
           last.sampling.seed == 123 && last.sampling.repeat_penalty == 1.1F);
    if (std::string_view(endpoint.path) == "/v1/responses") {
      assert(output.member_str("status") == "incomplete");
      assert(output.find("incomplete_details")->member_str("reason") ==
             "max_output_tokens");
      assert(output.find("usage")->contains("input_tokens_details"));
    } else if (std::string_view(endpoint.path) == "/v1/messages") {
      assert(output.member_str("stop_reason") == "max_tokens");
      // input_tokens excludes cache reads; together they cover the prompt.
      assert(output.find("usage")->member_size("input_tokens") == 2 &&
             output.find("usage")->member_size("cache_read_input_tokens") == 8);
    } else if (std::string_view(endpoint.path) == "/completion") {
      assert(output.find("stopped_length")->as_bool());
      assert(!output.find("stopped_eos")->as_bool());
    } else {
      assert(output.find("choices")->items()[0].member_str("finish_reason") ==
             "length");
    }
    const int calls = server.backend->calls;
    for (const auto& [field, value] :
         {std::pair{"temperature", 2.01}, std::pair{"presence_penalty", 2.01},
          std::pair{"frequency_penalty", -2.01}}) {
      auto invalid = body;
      invalid[field] = value;
      ExpectStatus(server.Post(endpoint.path, invalid.dump()), 400);
    }
    for (const auto value : {"0", "-1", "1.5", "1e100", "\"1\"", "null"}) {
      auto invalid = body;
      invalid[endpoint.limit] = parse(value);
      ExpectStatus(server.Post(endpoint.path, invalid.dump()), 400);
    }
    for (const auto field :
         {"stream", "echo", "store", "background", "tools", "stop", "reasoning",
          "output_config", "logit_bias", "ignore_eos"}) {
      const std::string_view path(endpoint.path);
      const std::string_view name(field);
      if ((path == "/v1/responses" || path == "/v1/completions" ||
           path == "/v1/messages") &&
          name == "stream")
        continue;
      if (path == "/v1/completions" && name == "ignore_eos")
        continue;
      auto invalid = body;
      invalid[field] = true;
      ExpectStatus(server.Post(endpoint.path, invalid.dump()), 400);
    }
    const bool streams = std::string_view(endpoint.path) != "/completion";
    if (streams) {
      auto invalid = body;
      invalid["stream"] = "true";
      const auto rejected = server.Post(endpoint.path, invalid.dump());
      ExpectStatus(rejected, 400);
      assert(rejected.find("'stream' must be a boolean") != std::string::npos);
    }
    auto invalid = body;
    invalid["n"] = 1.4;
    ExpectStatus(server.Post(endpoint.path, invalid.dump()), 400);
    invalid = body;
    invalid["model"] = "wrong";
    ExpectStatus(server.Post(endpoint.path, invalid.dump()), 404);
    ExpectStatus(server.Post(endpoint.path, "[]"), 400);
    ExpectStatus(server.Post(endpoint.path, "{"), 400);
    assert(server.backend->calls == calls);
    if (streams) {
      // A null stream is unset, as on Chat Completions.
      auto unset = body;
      unset["stream"] = gufo::json::Value();
      const auto buffered = server.Post(endpoint.path, unset.dump());
      assert(buffered.find("text/event-stream") == std::string::npos);
      response_body(buffered);
    }
  }
  const int calls = server.backend->calls;
  ExpectStatus(server.Post("/v1/completions", R"({"prompt":["one","two"]})"),
               400);
  ExpectStatus(server.Post("/v1/responses",
                           R"({"input":[{"role":"assistant","content":[
                           {"type":"input_text","text":"describe"},
                           {"type":"input_image","image_url":"data:image/png;base64,AA=="}]}]})"),
               400);
  ExpectStatus(server.Post("/v1/messages",
                           R"({"messages":[{"role":"tool","content":"hi"}]})"),
               400);
  ExpectStatus(server.Post("/v1/messages", R"({"messages":[]})"), 400);
  ExpectStatus(
      server.Post("/infill", R"({"input_prefix":"one","input_suffix":"two"})"),
      501);
  ExpectStatus(server.Post("/v1/messages/count_tokens",
                           R"({"messages":[{"role":"user","content":"hi"}]})"),
               501);
  assert(server.backend->calls == calls);

  // With a backend that can count, count_tokens reports the prompt size of
  // the same parsed request Messages would generate from, without generating.
  server.backend->chat_token_count = 1234;
  const auto counted = response_body(
      server.Post("/v1/messages/count_tokens", R"({"system":"Be brief.",
      "messages":[{"role":"user","content":[
        {"type":"text","text":"what is it?"}]}],
      "tools":[{"name":"look","input_schema":{"type":"object"}}]})"));
  assert(counted.find("input_tokens") != nullptr &&
         counted.find("input_tokens")->as_double() == 1234.0);
  assert(server.backend->counted_messages == 2 &&
         server.backend->counted_tools == 1);
  assert(server.backend->calls == calls);
  for (const auto* invalid :
       {R"({"stream":true,"messages":[{"role":"user","content":"hi"}]})",
        R"({"messages":[]})",
        R"({"messages":[{"role":"user","content":"hi"}],"thinking":true})"})
    ExpectStatus(server.Post("/v1/messages/count_tokens", invalid), 400);
  ExpectStatus(server.Post("/v1/messages/count_tokens",
                           R"({"model":"other","messages":[
                             {"role":"user","content":"hi"}]})"),
               404);
  server.backend->chat_token_count.reset();

  for (const auto& [url, expected] :
       {std::pair{"data:image/gif;base64,AA==", "image/gif"},
        std::pair{"data:image/png,AA==", "base64"},
        std::pair{"data:image/png;base64,A===", "base64"}}) {
    const auto input = parse(
        R"({"input":[{"role":"user","content":[{"type":"input_image","image_url":)" +
        gufo::json::Value(url).dump() +
        R"(},{"type":"input_text","text":"describe"}]}]})");
    const auto rejected = server.Post("/v1/responses", input.dump());
    ExpectStatus(rejected, 400);
    const auto parsed = parse(rejected.substr(rejected.find("\r\n\r\n") + 4));
    const auto& error = *parsed.find("error");
    assert(error.member_str("code") == "invalid_request");
    assert(error.member_str("message").find(expected) != std::string::npos);
  }
  ExpectStatus(server.Post("/v1/responses",
                           R"({"input":[{"role":"user","content":[
        {"type":"input_image","image_url":"data:image/png;base64,AA==","detail":"ultra"}]}]})"),
               400);
  assert(server.backend->calls == calls);

  // Codex's view_image sends detail "high"; it is served as automatic detail.
  response_body(server.Post("/v1/responses",
                            R"({"input":[{"role":"user","content":[
        {"type":"input_text","text":"describe"},
        {"type":"input_image","image_url":"data:image/png;base64,AA==","detail":"high"}]}]})"));
  assert(server.backend->LastCall().chat.messages.back().images.size() == 1);

  const auto structured =
      response_body(server.Post("/v1/responses",
                                R"({"input":[{"role":"user","content":[
        {"type":"input_text","text":"describe"},
        {"type":"input_image","image_url":"data:image/png;base64,AA=="}]}],
        "reasoning":{"effort":"none"},
        "text":{"format":{"type":"json_schema","name":"answer","strict":true,
          "schema":{"type":"object","properties":{"score":{"type":"integer","minimum":1,"maximum":5}},
          "required":["score"],"additionalProperties":false}}}})"));
  const auto request = server.backend->LastCall().chat;
  assert(request.response_format && request.reasoning.enabled == false &&
         request.messages.back().images.size() == 1 &&
         request.messages.back().images[0].offset == 8);

  // Only detail "low" reaches the backend as a resolution bound.
  response_body(server.Post("/v1/responses",
                            R"({"input":[{"role":"user","content":[
        {"type":"input_text","text":"describe"},
        {"type":"input_image","image_url":"data:image/png;base64,AA==","detail":"low"}]}]})"));
  assert(server.backend->LastCall().chat.messages.back().images[0].detail ==
         gufo::tokenization::ChatMessage::ImageDetail::kLow);

  const auto response = response_body(server.Post(
      "/v1/responses",
      R"({"instructions":"Be concise.","input":[{"role":"user","content":[
          {"type":"input_text","text":"hi"}]}],"max_output_tokens":2,"store":false})"));
  assert(response.member_str("status") == "completed");
  const auto messages = server.backend->LastCall().chat.messages;
  assert(messages.size() == 2);
  assert(messages[0].role == gufo::tokenization::ChatRole::kSystem &&
         messages[0].content == "Be concise." && messages[1].content == "hi");
  for (const auto limit : {1, 2}) {
    const auto streaming = server.Post(
        "/v1/responses",
        std::string(R"({"input":"hi","stream":true,"max_output_tokens":)") +
            std::to_string(limit) + "}");
    ExpectStatus(streaming, 200);
    assert(streaming.find("text/event-stream") != std::string::npos);
    assert(streaming.find("event: response.created") != std::string::npos);
    assert(streaming.find("event: response.output_text.delta") !=
           std::string::npos);
    assert(streaming.find(limit == 1 ? "event: response.incomplete"
                                     : "event: response.completed") !=
           std::string::npos);
  }
  server.backend->failure = 6;
  const auto failed_stream =
      server.Post("/v1/responses", R"({"input":"hi","stream":true})");
  ExpectStatus(failed_stream, 200);  // Fake backend fails after headers.
  assert(failed_stream.find("event: response.failed") != std::string::npos);
  assert(failed_stream.find("event: response.completed") == std::string::npos);
  const auto failed_data = failed_stream.find(
      "data: ", failed_stream.find("event: response.failed"));
  assert(failed_data != std::string::npos);
  const auto failed_event = gufo::json::parse(
      std::string_view(failed_stream)
          .substr(failed_data + 6,
                  failed_stream.find("\n\n", failed_data) - failed_data - 6));
  assert(failed_event.find("response")->find("error")->member_str("code") ==
         "server_error");
  assert(failed_stream.ends_with("0\r\n\r\n"));
  server.backend->failure = 0;
  const auto continued = response_body(
      server.Post("/v1/responses",
                  R"({"input":[{"role":"user","content":"First question"},
        {"type":"reasoning","id":"rs_1","status":"completed",
         "summary":[{"type":"summary_text","text":"Thoughts"}]},
        {"type":"message","role":"assistant","content":[
          {"type":"output_text","text":"Answer","annotations":[]}]},
        {"role":"user","content":"Next question"}]})"));
  assert(continued.member_str("status") == "completed");
  const auto replay_messages = server.backend->LastCall().chat.messages;
  assert(replay_messages.size() == 3 &&
         replay_messages[1].thought == "Thoughts" &&
         replay_messages[1].content == "Answer");

  // Codex replays reasoning items with the null content and encrypted_content
  // fields it serialized from the response; only non-null payload is rejected.
  const auto null_replay = response_body(
      server.Post("/v1/responses",
                  R"({"input":[{"role":"user","content":"First question"},
        {"type":"reasoning","id":"rs_1","status":"completed",
         "summary":[{"type":"summary_text","text":"Thoughts"}],
         "content":null,"encrypted_content":null},
        {"type":"message","role":"assistant","content":[
          {"type":"output_text","text":"Answer","annotations":[]}]}]})"));
  assert(null_replay.member_str("status") == "completed");
  const auto null_replay_messages = server.backend->LastCall().chat.messages;
  assert(null_replay_messages.size() == 2 &&
         null_replay_messages[1].thought == "Thoughts" &&
         null_replay_messages[1].content == "Answer");
  const auto opaque_replay =
      server.Post("/v1/responses",
                  R"({"input":[{"role":"user","content":"question"},
        {"type":"reasoning","id":"rs_1",
         "summary":[],"encrypted_content":"gAAAA"}]})");
  ExpectStatus(opaque_replay, 400);

  // Codex re-sends developer items mid-conversation. They stay in place, so
  // the prompt before them is unchanged and reusable.
  const auto in_place =
      response_body(server.Post("/v1/responses",
                                R"({"instructions":"Base rules.","input":[
        {"role":"user","content":"first"},
        {"type":"message","role":"assistant","content":[
          {"type":"output_text","text":"noted","annotations":[]}]},
        {"type":"message","role":"developer","content":[
          {"type":"input_text","text":"Compacted state"}]},
        {"role":"user","content":"second"}]})"));
  assert(in_place.member_str("status") == "completed");
  const auto in_place_messages = server.backend->LastCall().chat.messages;
  assert(in_place_messages.size() == 5 &&
         in_place_messages[0].role == gufo::tokenization::ChatRole::kSystem &&
         in_place_messages[0].content == "Base rules." &&
         in_place_messages[1].content == "first" &&
         in_place_messages[2].content == "noted" &&
         in_place_messages[3].role ==
             gufo::tokenization::ChatRole::kDeveloper &&
         in_place_messages[3].content == "Compacted state" &&
         in_place_messages[4].content == "second");

  // A developer item inside a replayed reasoning/function_call group waits
  // for the group to end instead of splitting the assistant turn.
  const auto replay_items = gufo::json::parse(R"([
      {"role":"user","content":"Check state."},
      {"type":"reasoning","summary":[
        {"type":"summary_text","text":"I will inspect."}]},
      {"type":"function_call","call_id":"call_1","name":"lookup",
       "arguments":"{\"key\":\"state\"}"},
      {"type":"function_call_output","call_id":"call_1","output":"OK"}])");
  const auto developer =
      gufo::json::parse(R"({"role":"developer","content":"Follow policy."})");
  for (const std::size_t position : {2U, 3U}) {
    auto input = gufo::json::Value::array();
    for (std::size_t i = 0; i < replay_items.size(); ++i) {
      if (i == position)
        input.push_back(developer);
      input.push_back(replay_items.items()[i]);
    }
    auto body = gufo::json::Value::object();
    body["input"] = std::move(input);
    const auto replay =
        response_body(server.Post("/v1/responses", body.dump()));
    assert(replay.member_str("status") == "completed");
    const auto grouped = server.backend->LastCall().chat.messages;
    assert(grouped.size() == 4);
    assert(grouped[0].role == gufo::tokenization::ChatRole::kUser &&
           grouped[1].role == gufo::tokenization::ChatRole::kAssistant &&
           grouped[1].content.empty() &&
           grouped[1].thought == "I will inspect." &&
           grouped[1].tool_calls.size() == 1 &&
           grouped[1].tool_calls[0].id == "call_1" &&
           grouped[2].role == gufo::tokenization::ChatRole::kDeveloper &&
           grouped[2].content == "Follow policy." &&
           grouped[3].role == gufo::tokenization::ChatRole::kTool &&
           grouped[3].tool_call_id == "call_1" && grouped[3].content == "OK");
  }

  // The Responses API carries request-only fields with no native effect here
  // (hosted tool types, include, reasoning.summary, text.verbosity). Accept
  // them and keep every executable function tool, flattening the client-side
  // namespace grouping. Codex is one such client.
  const auto hosted = response_body(server.Post(
      "/v1/responses",
      R"({"model":"test","instructions":"You are a coding agent.","input":[
          {"type":"message","role":"developer","content":[
            {"type":"input_text","text":"AGENTS instructions"}]},
          {"type":"message","role":"user","content":[
            {"type":"input_text","text":"say hi"}]}],
        "reasoning":{"effort":"medium","summary":"auto"},
        "text":{"verbosity":"low"},
        "tool_choice":"auto","parallel_tool_calls":true,
        "store":false,"stream":false,
        "include":["reasoning.encrypted_content"],
        "prompt_cache_key":"cache-1","client_metadata":{"thread_id":"t-1"},
        "tools":[
          {"type":"function","name":"exec_command","strict":false,
           "parameters":{"type":"object",
             "properties":{"cmd":{"type":"string"}},"required":["cmd"]}},
          {"type":"namespace","name":"multi_agent_v1","tools":[
            {"type":"function","name":"close_agent","strict":false,
             "parameters":{"type":"object","properties":{}}}]},
          {"type":"web_search","external_web_access":false}]})"));
  assert(hosted.member_str("status") == "completed");
  const auto hosted_call = server.backend->LastCall();
  assert(hosted_call.chat.tools.size() == 2 &&
         hosted_call.chat.tools[0].name == "exec_command" &&
         hosted_call.chat.tools[1].name == "close_agent");
  assert(hosted_call.chat.reasoning.enabled == true &&
         hosted_call.chat.reasoning.effort == gufo::ReasoningEffort::kMedium);
  assert(hosted_call.chat.messages.size() == 3 &&
         hosted_call.chat.messages[0].role ==
             gufo::tokenization::ChatRole::kSystem &&
         hosted_call.chat.messages[0].content == "You are a coding agent." &&
         hosted_call.chat.messages[2].content == "say hi");

  // Responses replays function calls and their outputs between turns under the
  // same call_id; the adapter folds them back into the prompt.
  const auto tool_replay = response_body(server.Post("/v1/responses",
                                                     R"({"input":[
          {"type":"message","role":"user","content":[
            {"type":"input_text","text":"list files"}]},
          {"type":"function_call","id":"fc_1","call_id":"call_1",
           "name":"exec_command","arguments":"{\"cmd\":\"ls\"}",
           "status":"completed"},
          {"type":"function_call_output","call_id":"call_1","output":"file.txt"},
          {"type":"message","role":"assistant","content":[
            {"type":"output_text","text":"Here are the files.",
             "annotations":[]}]}]})"));
  assert(tool_replay.member_str("status") == "completed");
  const auto tool_messages = server.backend->LastCall().chat.messages;
  assert(tool_messages.size() == 4);
  assert(tool_messages[1].role == gufo::tokenization::ChatRole::kAssistant &&
         tool_messages[1].tool_calls.size() == 1 &&
         tool_messages[1].tool_calls[0].id == "call_1" &&
         tool_messages[1].tool_calls[0].name == "exec_command");
  assert(tool_messages[2].content == "file.txt" &&
         tool_messages[3].content == "Here are the files.");

  // The include leniency is Responses-only: endpoints that run the shared
  // compatibility validator (Messages) still reject it.
  ExpectStatus(
      server.Post(
          "/v1/messages",
          R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":2,
                      "include":["x"]})"),
      400);

  const auto anthropic = response_body(
      server.Post("/v1/messages",
                  R"({"system":[{"type":"text","text":"Be concise."}],
          "messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],
          "max_tokens":2})"));
  assert(anthropic.member_str("stop_reason") == "end_turn");
  assert(server.backend->LastCall().chat.messages[0].content == "Be concise.");

  // Messages reports reasoning in its own block and restores replayed blocks
  // as the assistant thought.
  server.backend->SetOutput("<think>plan</think>answer");
  const auto thinking = response_body(server.Post(
      "/v1/messages", R"({"messages":[{"role":"user","content":"hi"}],
          "thinking":{"type":"enabled","budget_tokens":1024}})"));
  const auto blocks = thinking.find("content")->items();
  assert(blocks.size() == 2 && blocks[0].member_str("type") == "thinking" &&
         blocks[0].member_str("thinking") == "plan" &&
         blocks[0].contains("signature") &&
         blocks[1].member_str("type") == "text" &&
         blocks[1].member_str("text") == "answer");
  assert(server.backend->LastCall().chat.reasoning.enabled == true);
  // budget_tokens caps the reasoning that the sampler allows (#266).
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{1024});
  response_body(server.Post("/v1/messages", R"({"messages":[
      {"role":"user","content":"hi"},
      {"role":"assistant","content":[
        {"type":"thinking","thinking":"plan","signature":""},
        {"type":"text","text":"answer"}]},
      {"role":"user","content":"next"}],
    "thinking":{"type":"disabled"}})"));
  const auto replayed = server.backend->LastCall().chat;
  assert(replayed.reasoning.enabled == false &&
         !replayed.reasoning.budget_tokens);

  // --reasoning-budget is a server default for Chat, Responses and Messages;
  // Messages budget_tokens overrides it per request.
  server.backend->reasoning.budget_tokens = 50;
  response_body(server.Post("/v1/responses", R"({"input":"hi"})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{50});
  response_body(
      server.Post("/v1/chat/completions", R"({"model":"test","messages":[
      {"role":"user","content":"hi"}]})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{50});
  response_body(server.Post("/v1/messages", R"({"messages":[
      {"role":"user","content":"hi"}],
      "thinking":{"type":"enabled","budget_tokens":8}})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{8});
  // As in llama.cpp, adaptive thinking takes no budget_tokens.
  response_body(server.Post("/v1/messages", R"({"messages":[
      {"role":"user","content":"hi"}],
      "thinking":{"type":"adaptive","budget_tokens":8}})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{50});
  // llama.cpp's thinking_budget_tokens sets it on Chat and Responses; -1
  // keeps the server default and 0 ends reasoning at once.
  response_body(
      server.Post("/v1/chat/completions", R"({"model":"test","messages":[
      {"role":"user","content":"hi"}],"thinking_budget_tokens":0})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{0});
  response_body(
      server.Post("/v1/chat/completions", R"({"model":"test","messages":[
      {"role":"user","content":"hi"}],"thinking_budget_tokens":-1})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{50});
  response_body(server.Post("/v1/responses",
                            R"({"input":"hi","thinking_budget_tokens":12})"));
  assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
         std::size_t{12});
  for (const auto* invalid : {"-2", "1.5", "\"8\""}) {
    const auto rejected = server.Post(
        "/v1/chat/completions", std::string(R"({"model":"test","messages":[
        {"role":"user","content":"hi"}],"thinking_budget_tokens":)") +
                                    invalid + "}");
    ExpectStatus(rejected, 400);
    assert(rejected.find("thinking_budget_tokens") != std::string::npos);
  }
  for (const auto* path : {"/v1/chat/completions", "/v1/responses"}) {
    const auto input = gufo::json::parse(
        std::string_view(path) == "/v1/responses"
            ? R"({"input":"hi"})"
            : R"({"model":"test","messages":[{"role":"user","content":"hi"}]})");
    for (const auto* field :
         {"reasoning_budget_tokens", "thinking_budget_tokens"}) {
      for (const auto* value : {"-1", "0", "16", "2147483647"}) {
        auto body = input;
        body[field] = gufo::json::parse(value);
        response_body(server.Post(path, body.dump()));
        const auto expected =
            std::string_view(value) == "-1"
                ? std::size_t{50}
                : static_cast<std::size_t>(body[field].as_double());
        assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
               expected);
      }
      for (const auto* invalid : {"-2", "1.5", "\"8\"", "2147483648", "1e30"}) {
        auto body = input;
        body[field] = gufo::json::parse(invalid);
        const auto rejected = server.Post(path, body.dump());
        ExpectStatus(rejected, 400);
        assert(rejected.find(field) != std::string::npos);
      }
    }
    auto body = input;
    body["reasoning_budget_tokens"] = 4;
    body["thinking_budget_tokens"] = 16;
    response_body(server.Post(path, body.dump()));
    assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
           std::size_t{4});
    body["reasoning_budget_tokens"] = -1;
    response_body(server.Post(path, body.dump()));
    assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
           std::size_t{50});
    body["reasoning_budget_tokens"] = gufo::json::Value{};
    response_body(server.Post(path, body.dump()));
    assert(server.backend->LastCall().chat.reasoning.budget_tokens ==
           std::size_t{16});
  }
  for (const auto* invalid : {"2147483648", "18446744073709551616", "1e30"}) {
    const auto rejected =
        server.Post("/v1/messages",
                    std::string(R"({"messages":[{"role":"user","content":"hi"}],
        "thinking":{"type":"enabled","budget_tokens":)") +
                        invalid + "}}");
    ExpectStatus(rejected, 400);
    assert(rejected.find("thinking.budget_tokens") != std::string::npos);
  }
  server.backend->reasoning.budget_tokens.reset();
  assert(replayed.messages.size() == 3 &&
         replayed.messages[1].thought == "plan" &&
         replayed.messages[1].content == "answer");

  // An explicit content phase preserves requested literal reasoning tags.
  // The default automatic phase above still recognizes reasoning blocks.
  server.backend->initial_output_state_override =
      FakeBackend::InitialOutputState::kContent;
  const std::string literal_thinking = "<think>literal example</think>";
  server.backend->SetOutput(literal_thinking);
  const auto literal = response_body(
      server.Post("/v1/messages", R"({"messages":[{"role":"user","content":
        "Copy this XML exactly: <think>literal example</think>"}],
        "thinking":{"type":"disabled"}})"));
  assert(server.backend->LastCall().chat.reasoning.enabled == false);
  const auto literal_blocks = literal.find("content")->items();
  assert(literal_blocks.size() == 1 &&
         literal_blocks[0].member_str("type") == "text" &&
         literal_blocks[0].member_str("text") == literal_thinking &&
         "disabled thinking preserves literal tags as one text block");
  server.backend->initial_output_state_override.reset();

  server.backend->SetOutput("answer");
  const auto plain = response_body(server.Post(
      "/v1/messages", R"({"messages":[{"role":"user","content":"hi"}]})"));
  assert(plain.find("content")->items().size() == 1 &&
         plain.find("content")->items()[0].member_str("text") == "answer");
  for (const auto* invalid :
       {R"({"messages":[{"role":"user","content":[
           {"type":"thinking","thinking":"plan"}]}]})",
        R"({"messages":[{"role":"user","content":"hi"}],"thinking":true})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "thinking":{"type":"enabled","budget_tokens":0}})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "thinking":{"type":"adaptive","display":"full"}})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "output_config":{"effort":"adaptive"}})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "output_config":{"effort":"minimal"}})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "output_config":"high"})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "output_config":{"format":{"type":"json_schema"}}})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "reasoning_effort":"high"})",
        R"({"messages":[{"role":"user","content":"hi"}],
            "chat_template_kwargs":{"enable_thinking":true}})"})
    ExpectStatus(server.Post("/v1/messages", invalid), 400);

  // The reasoning fields Claude Code sends on every request. Adaptive keeps
  // the server's thinking default and the reasoning is still returned.
  server.backend->SetOutput("<think>plan</think>answer");
  for (const bool server_thinking : {false, true}) {
    server.backend->reasoning.enabled = server_thinking;
    server.backend->reasoning.effort = gufo::ReasoningEffort::kLow;
    const auto adaptive = response_body(
        server.Post("/v1/messages", R"({"max_tokens":256,"stream":false,
            "thinking":{"type":"adaptive","display":"omitted"},
            "output_config":{"effort":"xhigh"},
            "messages":[{"role":"user","content":"hi"}]})"));
    if (server_thinking)
      assert(adaptive.find("content")->items()[0].member_str("thinking") ==
             "plan");
    const auto reasoning = server.backend->LastCall().chat.reasoning;
    assert(reasoning.enabled == server_thinking);
    assert(reasoning.effort == gufo::ReasoningEffort::kXHigh);
  }
  server.backend->reasoning = {};
  const auto updates = response_body(server.Post(
      "/v1/messages", R"({"messages":[{"role":"user","content":"hi"}],
          "thinking":{"type":"enabled","display":"updates"}})"));
  assert(updates.find("content")->items()[0].member_str("thinking") == "plan");
  // Effort never enables thinking.
  response_body(server.Post("/v1/messages",
                            R"({"messages":[{"role":"user","content":"hi"}],
          "thinking":{"type":"disabled"},"output_config":{"effort":"low"}})"));
  assert(server.backend->LastCall().chat.reasoning.enabled == false);
  assert(server.backend->LastCall().chat.reasoning.effort ==
         gufo::ReasoningEffort::kLow);

  // Messages tools map onto the Chat tool path: declarations, tool_choice,
  // tool_use output and replayed tool_use/tool_result history.
  const std::string weather_tool = R"([{"name":"get_weather",
      "description":"Get weather","input_schema":{"type":"object",
      "properties":{"city":{"type":"string"}},"required":["city"]}}])";
  server.backend->SetOutput(
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
      "</parameter>\n</function>\n</tool_call>");
  const auto called = response_body(server.Post(
      "/v1/messages", R"({"max_tokens":64,"tool_choice":{"type":"any"},
          "messages":[{"role":"user","content":"weather in Rome?"}],
          "tools":)" + weather_tool +
                          "}"));
  assert(called.member_str("stop_reason") == "tool_use");
  const auto call_blocks = called.find("content")->items();
  assert(call_blocks.size() == 1 &&
         call_blocks[0].member_str("type") == "tool_use" &&
         !call_blocks[0].member_str("id").empty() &&
         call_blocks[0].member_str("name") == "get_weather" &&
         call_blocks[0].find("input")->member_str("city") == "Rome");
  const auto declared = server.backend->LastCall().chat;
  assert(declared.tools.size() == 1 &&
         declared.tools[0].name == "get_weather" &&
         declared.tools[0].description == "Get weather" &&
         declared.tool_choice ==
             gufo::server::ChatRequest::ToolChoice::kRequired &&
         declared.constrained_tools);
  response_body(server.Post("/v1/messages",
                            R"({"messages":[{"role":"user","content":"hi"}],
          "tool_choice":{"type":"tool","name":"get_weather"},
          "tools":)" + weather_tool +
                                "}"));
  assert(server.backend->LastCall().chat.forced_tool_name == "get_weather" &&
         !server.backend->LastCall().chat.parallel_tool_calls);
  response_body(server.Post("/v1/messages",
                            R"({"messages":[{"role":"user","content":"hi"}],
          "tool_choice":{"type":"auto","disable_parallel_tool_use":true},
          "tools":)" + weather_tool +
                                "}"));
  assert(server.backend->LastCall().chat.tool_choice ==
             gufo::server::ChatRequest::ToolChoice::kAuto &&
         !server.backend->LastCall().chat.parallel_tool_calls);
  response_body(server.Post("/v1/messages",
                            R"({"messages":[{"role":"user","content":"hi"}],
          "tool_choice":{"type":"none"},"tools":)" +
                                weather_tool + "}"));
  assert(server.backend->LastCall().chat.tool_choice ==
             gufo::server::ChatRequest::ToolChoice::kNone &&
         !server.backend->LastCall().chat.constrained_tools);

  server.backend->SetOutput("It is sunny.");
  const auto answered = response_body(server.Post("/v1/messages", R"({
      "tools":)" + weather_tool + R"(,"messages":[
        {"role":"user","content":"weather in Rome?"},
        {"role":"assistant","content":[
          {"type":"thinking","thinking":"look it up","signature":""},
          {"type":"text","text":"Checking."},
          {"type":"tool_use","id":"toolu_1","name":"get_weather",
           "input":{"city":"Rome"}}]},
        {"role":"user","content":[
          {"type":"tool_result","tool_use_id":"toolu_1","content":"sunny"},
          {"type":"tool_result","tool_use_id":"toolu_2","is_error":true,
           "content":[{"type":"text","text":"timeout"}]},
          {"type":"text","text":"thanks"}]}]})"));
  assert(answered.member_str("stop_reason") == "end_turn" &&
         answered.find("content")->items()[0].member_str("text") ==
             "It is sunny.");
  const auto history = server.backend->LastCall().chat.messages;
  assert(history.size() == 5);
  assert(history[1].role == gufo::tokenization::ChatRole::kAssistant &&
         history[1].thought == "look it up" &&
         history[1].content == "Checking." &&
         history[1].tool_calls.size() == 1 &&
         history[1].tool_calls[0].id == "toolu_1" &&
         history[1].tool_calls[0].name == "get_weather" &&
         history[1].tool_calls[0].arguments.size() == 1 &&
         history[1].tool_calls[0].arguments[0].name == "city" &&
         history[1].tool_calls[0].arguments[0].value == "Rome");
  assert(history[2].role == gufo::tokenization::ChatRole::kTool &&
         history[2].tool_call_id == "toolu_1" && history[2].content == "sunny");
  assert(history[3].role == gufo::tokenization::ChatRole::kTool &&
         history[3].tool_call_id == "toolu_2" &&
         history[3].content == "timeout");
  assert(history[4].role == gufo::tokenization::ChatRole::kUser &&
         history[4].content == "thanks");

  const auto calls_before = server.backend->calls.load();
  for (const auto& invalid : std::vector<std::string>{
           R"({"messages":[{"role":"user","content":"hi"}],"tools":{}})",
           R"({"messages":[{"role":"user","content":"hi"}],
               "tools":[{"type":"web_search_20250305","name":"web_search"}]})",
           R"({"messages":[{"role":"user","content":"hi"}],
               "tools":[{"name":"f"}]})",
           R"({"messages":[{"role":"user","content":"hi"}],
               "tool_choice":{"type":"any"}})",
           R"({"messages":[{"role":"user","content":"hi"}],
               "tool_choice":"auto","tools":)" +
               weather_tool + "}",
           R"({"messages":[{"role":"user","content":"hi"}],
               "tool_choice":{"type":"auto","disable_parallel_tool_use":1},
               "tools":)" +
               weather_tool + "}",
           R"({"messages":[{"role":"assistant","content":[{"type":"tool_use",
               "id":"toolu_1","name":"f","input":"{}"}]}]})",
           R"({"messages":[{"role":"assistant","content":[{"type":"tool_use",
               "name":"f","input":{}}]}]})",
           R"({"messages":[{"role":"user","content":[{"type":"tool_result",
               "content":"x"}]}]})",
           R"({"messages":[{"role":"user","content":[{"type":"tool_result",
               "tool_use_id":"toolu_1","content":[{"type":"image"}]}]}]})",
       })
    ExpectStatus(server.Post("/v1/messages", invalid), 400);
  assert(server.backend->calls == calls_before);
  // Image blocks in a user turn and in a tool result reach the backend as
  // images at their place in the text, from a base64 source.
  server.backend->SetOutput("seen");
  response_body(server.Post("/v1/messages", R"({"max_tokens":8,"messages":[
      {"role":"user","content":[
        {"type":"text","text":"look: "},
        {"type":"image","source":{"type":"base64","media_type":"image/png",
          "data":"AQID"}},
        {"type":"text","text":"what is it?"}]}]})"));
  {
    const auto sent = server.backend->LastCall().chat.messages.back();
    assert(sent.role == gufo::tokenization::ChatRole::kUser &&
           sent.content == "look: what is it?" && sent.images.size() == 1 &&
           sent.images[0].offset == 6 &&
           *sent.images[0].bytes == std::vector<std::uint8_t>({1, 2, 3}));
  }
  response_body(server.Post("/v1/messages", R"({"max_tokens":8,"messages":[
      {"role":"user","content":"read it"},
      {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1",
        "name":"read","input":{}}]},
      {"role":"user","content":[
        {"type":"tool_result","tool_use_id":"toolu_1","content":[
          {"type":"text","text":"swatch.png"},
          {"type":"image","source":{"type":"base64","media_type":"image/jpeg",
            "data":"BAUG"}}]},
        {"type":"text","text":"which color?"}]}]})"));
  {
    const auto sent = server.backend->LastCall().chat.messages;
    assert(sent.size() == 4 &&
           sent[2].role == gufo::tokenization::ChatRole::kTool &&
           sent[2].tool_call_id == "toolu_1" &&
           sent[2].content == "swatch.png" && sent[2].images.size() == 1 &&
           sent[2].images[0].offset == 10 &&
           *sent[2].images[0].bytes == std::vector<std::uint8_t>({4, 5, 6}) &&
           sent[3].role == gufo::tokenization::ChatRole::kUser &&
           sent[3].images.empty() && sent[3].content == "which color?");
  }
  // The streamed path takes the same parsed turn.
  const auto streamed_image = server.Post("/v1/messages", R"({"stream":true,
      "max_tokens":8,"messages":[{"role":"user","content":[
        {"type":"image","source":{"type":"base64","media_type":"image/png",
          "data":"AQID"}},
        {"type":"text","text":"what is it?"}]}]})");
  ExpectStatus(streamed_image, 200);
  assert(streamed_image.find("event: message_start\n") != std::string::npos);
  {
    const auto sent = server.backend->LastCall().chat.messages.back();
    assert(sent.content == "what is it?" && sent.images.size() == 1 &&
           sent.images[0].offset == 0);
  }
  // Unsupported spellings stay errors that name the problem.
  const auto calls_before_images = server.backend->calls.load();
  for (const auto& [body, expected] :
       {std::pair<std::string, std::string>{
            R"({"messages":[{"role":"user","content":[{"type":"image",
                 "source":{"type":"base64","media_type":"image/gif",
                 "data":"AA=="}}]}]})",
            "image/gif"},
        {R"({"messages":[{"role":"user","content":[{"type":"image",
              "source":{"type":"url","url":"file:///tmp/x.png"}}]}]})",
         "HTTPS"},
        {R"({"messages":[{"role":"user","content":[{"type":"image",
              "source":{"type":"file","file_id":"f"}}]}]})",
         "base64 or url source"},
        {R"({"messages":[{"role":"assistant","content":[{"type":"image",
              "source":{"type":"base64","media_type":"image/png",
              "data":"AQID"}}]}]})",
         "'messages' must contain"}}) {
    const auto rejected = server.Post("/v1/messages", body);
    ExpectStatus(rejected, 400);
    const auto error = parse(rejected.substr(rejected.find("\r\n\r\n") + 4));
    assert(error.find("error")->member_str("message").find(expected) !=
           std::string::npos);
  }
  assert(server.backend->calls == calls_before_images);
  // A turn cut by max_tokens reports the cut, as Chat finish_reason does,
  // even when a complete call precedes it.
  server.backend->SetOutput(
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
      "</parameter>\n</function>\n</tool_call>");
  const auto truncated = response_body(server.Post(
      "/v1/messages", R"({"max_tokens":1,"tool_choice":{"type":"auto"},
          "messages":[{"role":"user","content":"weather in Rome?"}],
          "tools":)" + weather_tool +
                          "}"));
  assert(truncated.member_str("stop_reason") == "max_tokens");
  // Without declared tools, call markup stays visible text as before.
  server.backend->SetOutput("<tool_call>leak");
  const auto undeclared = response_body(server.Post(
      "/v1/messages", R"({"messages":[{"role":"user","content":"hi"}]})"));
  assert(undeclared.member_str("stop_reason") == "end_turn" &&
         undeclared.find("content")->items().size() == 1 &&
         undeclared.find("content")->items()[0].member_str("text") ==
             "<tool_call>leak");

  // Streamed Messages use Anthropic SSE events over the same filters.
  const auto sse_events = [](const std::string& wire) {
    std::vector<gufo::json::Value> events;
    for (auto data = wire.find("data: "); data != std::string::npos;
         data = wire.find("data: ", data + 6)) {
      const auto end = wire.find("\n\n", data);
      events.push_back(gufo::json::parse(
          std::string_view(wire).substr(data + 6, end - data - 6)));
    }
    return events;
  };
  server.backend->SetOutput("<think>plan</think>answer");
  const auto streamed_text =
      server.Post("/v1/messages", R"({"stream":true,"max_tokens":64,
          "thinking":{"type":"enabled","budget_tokens":1024},
          "messages":[{"role":"user","content":"hi"}]})");
  ExpectStatus(streamed_text, 200);
  assert(streamed_text.find("text/event-stream") != std::string::npos &&
         streamed_text.find("event: message_start\n") != std::string::npos);
  std::vector<std::string> types;
  std::string thought, answer;
  const auto text_events = sse_events(streamed_text);
  for (const auto& event : text_events) {
    types.push_back(event.member_str("type"));
    if (const auto* delta = event.find("delta");
        delta && delta->member_str("type") == "thinking_delta")
      thought += delta->member_str("thinking");
    else if (delta && delta->member_str("type") == "text_delta")
      answer += delta->member_str("text");
  }
  assert(thought == "plan" && answer == "answer");
  // Thinking blocks keep the trimmed reasoning Messages reported before
  // streaming, buffered and streamed alike.
  server.backend->SetOutput("<think>\nplan\n\nmore\n</think>\n\nanswer");
  for (const bool stream : {false, true}) {
    const auto framed =
        server.Post("/v1/messages",
                    std::string(R"({"max_tokens":64,"stream":)") +
                        (stream ? "true" : "false") +
                        R"(,"thinking":{"type":"enabled","budget_tokens":1024},
            "messages":[{"role":"user","content":"hi"}]})");
    ExpectStatus(framed, 200);
    std::string framed_thought;
    if (stream) {
      for (const auto& event : sse_events(framed))
        if (const auto* delta = event.find("delta");
            delta && delta->member_str("type") == "thinking_delta")
          framed_thought += delta->member_str("thinking");
    } else {
      framed_thought =
          response_body(framed).find("content")->items()[0].member_str(
              "thinking");
    }
    assert(framed_thought == "plan\n\nmore");
  }
  assert(types.front() == "message_start" && types.back() == "message_stop");
  assert(text_events[1].find("content_block")->member_str("type") ==
             "thinking" &&
         text_events[1].member_size("index") == 0);
  const auto& text_done = text_events[text_events.size() - 2];
  assert(text_done.member_str("type") == "message_delta" &&
         text_done.find("delta")->member_str("stop_reason") == "end_turn" &&
         text_done.find("usage")->member_size("input_tokens") == 2 &&
         text_done.find("usage")->member_size("cache_read_input_tokens") == 8);
  assert(std::ranges::count(types, "content_block_start") == 2 &&
         std::ranges::count(types, "content_block_stop") == 2);

  server.backend->SetOutput(
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
      "</parameter>\n</function>\n</tool_call>");
  const auto streamed_tool = server.Post(
      "/v1/messages", R"({"stream":true,"tool_choice":{"type":"any"},
          "messages":[{"role":"user","content":"weather in Rome?"}],
          "tools":)" + weather_tool +
                          "}");
  ExpectStatus(streamed_tool, 200);
  assert(streamed_tool.find("<tool_call>") == std::string::npos);
  bool tool_started = false;
  std::string partial_json, stop_reason;
  for (const auto& event : sse_events(streamed_tool)) {
    if (const auto* block = event.find("content_block"))
      tool_started |= block->member_str("type") == "tool_use" &&
                      block->member_str("name") == "get_weather";
    if (const auto* delta = event.find("delta")) {
      if (delta->member_str("type") == "input_json_delta")
        partial_json += delta->member_str("partial_json");
      if (event.member_str("type") == "message_delta")
        stop_reason = delta->member_str("stop_reason");
    }
  }
  assert(tool_started && stop_reason == "tool_use" &&
         gufo::json::parse(partial_json).member_str("city") == "Rome");

  server.backend->failure = 6;
  const auto failed_messages = server.Post(
      "/v1/messages",
      R"({"stream":true,"messages":[{"role":"user","content":"hi"}]})");
  ExpectStatus(failed_messages, 200);  // Fake backend fails after headers.
  const auto failed_events = sse_events(failed_messages);
  assert(failed_events.back().member_str("type") == "error" &&
         failed_events.back().find("error")->member_str("type") ==
             "api_error" &&
         failed_messages.find("event: message_stop") == std::string::npos);
  server.backend->failure = 0;
  server.backend->SetOutput("ok");
}

void TestModelInputModalities() {
  RunningServer server;
  // Keep the same model ID: capability follows the loaded backend, not its
  // name.
  for (const bool images : {false, true, false}) {
    server.backend->image_support = images;
    const auto response = server.Send("GET /v1/models HTTP/1.1\r\n\r\n");
    ExpectStatus(response, 200);
    const auto listing =
        gufo::json::parse(response.substr(response.find("\r\n\r\n") + 4));
    assert(listing.member_str("object") == "list");
    const auto& models = listing.find("data")->items();
    assert(models.size() == 1);
    const auto& model = models[0];
    assert(model.member_str("id") == "test");
    assert(model.member_str("owned_by") == "gufo");
    assert(model.member_size("context_length") == 65536);
    const auto* architecture = model.find("architecture");
    assert(architecture != nullptr);
    const auto* modalities = architecture->find("input_modalities");
    assert(modalities != nullptr);
    assert(modalities->dump() ==
           (images ? R"(["text","image"])" : R"(["text"])"));
  }
}

void TestServedModelNames() {
  RunningServer server;
  using gufo::json::parse;
  const auto body_of = [](const std::string& response) {
    return parse(response.substr(response.find("\r\n\r\n") + 4));
  };
  const auto listed = [&] {
    std::vector<std::string> ids;
    const auto models = server.Send("GET /v1/models HTTP/1.1\r\n\r\n");
    ExpectStatus(models, 200);
    const auto listing = body_of(models);
    for (const auto& model : listing.find("data")->items()) {
      assert(model.member_size("context_length") == 65536);
      ids.push_back(model.member_str("id"));
    }
    return ids;
  };
  struct Endpoint {
    const char *path, *fields;
    bool echoes = true;
  };
  const Endpoint endpoints[] = {
      {"/v1/chat/completions",
       R"("messages":[{"role":"user","content":"hi"}])"},
      {"/v1/completions", R"("prompt":"hi")"},
      {"/v1/responses", R"("input":"hi")"},
      {"/v1/messages", R"("messages":[{"role":"user","content":"hi"}])"},
      {"/v1/messages/count_tokens",
       R"("messages":[{"role":"user","content":"hi"}])", false},
      {"/apply-template", R"("messages":[{"role":"user","content":"hi"}])",
       false},
      {"/completion", R"("prompt":"hi")", false},
  };
  server.backend->chat_token_count = 1;
  server.backend->rendered_prompt = "p";
  const auto post = [&](const Endpoint& endpoint, const std::string& model) {
    return server.Post(endpoint.path, R"({"model":")" + model + R"(",)" +
                                          endpoint.fields + "}");
  };
  // One name serves as before: it alone is listed and accepted.
  assert(listed() == std::vector<std::string>{"test"});
  for (const auto& endpoint : endpoints) {
    const auto response = post(endpoint, "test");
    ExpectStatus(response, 200);
    assert(!endpoint.echoes || body_of(response).member_str("model") == "test");
    const auto unknown = post(endpoint, "additional");
    ExpectStatus(unknown, 404);
    assert(unknown.find("model_not_found") != std::string::npos);
  }

  server.backend->names = {"test", "additional", "books"};
  assert(listed() == server.backend->names);
  for (const auto& endpoint : endpoints) {
    for (const auto& model : server.backend->names) {
      const auto response = post(endpoint, model);
      ExpectStatus(response, 200);
      assert(!endpoint.echoes ||
             body_of(response).member_str("model") == model);
    }
    const auto unknown = post(endpoint, "other");
    ExpectStatus(unknown, 404);
    assert(unknown.find("model_not_found") != std::string::npos);
    // A missing or empty name selects the primary name, as in llama-server.
    for (const auto& response :
         {post(endpoint, ""),
          server.Post(endpoint.path,
                      "{" + std::string(endpoint.fields) + "}")}) {
      ExpectStatus(response, 200);
      assert(!endpoint.echoes ||
             body_of(response).member_str("model") == "test");
    }
  }
  // Streamed events carry the additional name the request selected.
  const auto streamed = server.Post(
      "/v1/responses", R"({"model":"books","input":"hi","stream":true})");
  ExpectStatus(streamed, 200);
  assert(streamed.find("text/event-stream") != std::string::npos &&
         streamed.find(R"("model":"books")") != std::string::npos &&
         streamed.find(R"("model":"test")") == std::string::npos);
  // Without a model field the primary name answers.
  assert(body_of(server.Post("/v1/responses", R"({"input":"hi"})"))
             .member_str("model") == "test");
  server.backend->names = {"test"};
  server.backend->chat_token_count.reset();
  server.backend->rendered_prompt.reset();
}

void TestRawCompletionStreaming() {
  RunningServer server;
  using gufo::json::parse;
  const auto models = server.Send("GET /v1/models HTTP/1.1\r\n\r\n");
  ExpectStatus(models, 200);
  const auto listing = parse(models.substr(models.find("\r\n\r\n") + 4));
  assert(listing.find("data")->items()[0].member_size("context_length") ==
         65536);

  const auto response = server.Post(
      "/v1/completions",
      R"({"prompt":"hello","max_tokens":256,"stream":true,"stream_options":{"include_usage":true},"ignore_eos":true})");
  ExpectStatus(response, 200);
  assert(response.find("text/event-stream") != std::string::npos);
  std::vector<gufo::json::Value> events;
  std::size_t offset = 0;
  while ((offset = response.find("data: ", offset)) != std::string::npos) {
    const auto begin = offset + 6;
    const auto end = response.find("\n\n", begin);
    assert(end != std::string::npos);
    const auto data = std::string_view(response).substr(begin, end - begin);
    if (data != "[DONE]")
      events.push_back(parse(data));
    offset = end + 2;
  }
  assert(events.size() == 3);
  const auto& content = events[0];
  assert(content.member_str("object") == "text_completion");
  assert(content.find("choices")->items().size() == 1);
  assert(content.find("choices")->items()[0].member_str("text") == "ok");
  assert(content.find("choices")->items()[0].find("finish_reason")->is_null());
  assert(content.find("usage") == nullptr);
  const auto& terminal = events[1];
  assert(terminal.find("choices")->items().size() == 1);
  assert(terminal.find("choices")->items()[0].member_str("text").empty());
  assert(terminal.find("choices")->items()[0].member_str("finish_reason") ==
         "stop");
  assert(terminal.find("usage") == nullptr);
  const auto* timings = terminal.find("timings");
  assert(timings != nullptr);
  assert(timings->member_size("prompt_n") == 2);
  assert(timings->member_double("prompt_ms") == 4);
  assert(timings->member_size("predicted_n") == 1);
  assert(timings->member_size("cache_n") == 8);
  const auto& usage = events[2];
  assert(usage.find("choices")->items().empty());
  assert(usage.find("usage")->member_size("completion_tokens") == 1);
  assert(usage.find("usage")->member_size("cached_tokens") == 8);
  assert(response.find("data: [DONE]\n\n") != std::string::npos);
  assert(server.backend->last_ignore_eos);
  assert(server.backend->LastCall().max_tokens == 256);

  const auto without_usage =
      server.Post("/v1/completions", R"({"prompt":"hello","stream":true})");
  ExpectStatus(without_usage, 200);
  assert(without_usage.find("\"timings\":") != std::string::npos);
  assert(without_usage.find("\"usage\":") == std::string::npos);

  for (const int failure : {1, 5, 6}) {
    server.backend->failure = failure;
    const std::string message =
        failure == 5 ? "generation failed" : "context exceeded";
    for (
        const auto& [path, body] : {
            std::pair{
                "/v1/completions",
                R"({"prompt":"hello","stream":true,"stream_options":{"include_usage":true}})"},
            std::pair{
                "/v1/chat/completions",
                R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"},
            std::pair{"/v1/responses", R"({"input":"hello","stream":true})"},
        }) {
      const auto failed = server.Post(path, body);
      ExpectStatus(failed, failure == 6 ? 200 : 500);
      assert(failed.find("\"message\":\"" + message + "\"") !=
             std::string::npos);
      if (failure != 6) {
        assert(failed.find("Content-Type: application/json") !=
               std::string::npos);
        assert(failed.find("data: ") == std::string::npos);
        assert(failed.find("\"code\":\"server_exception\"") !=
               std::string::npos);
        continue;
      }
      const bool responses = std::string_view(path) == "/v1/responses";
      assert(failed.find(responses ? "\"code\":\"server_error\""
                                   : "\"code\":\"generation_failed\"") !=
             std::string::npos);
      assert(failed.find(responses ? "event: response.failed"
                                   : "data: [DONE]\n\n") != std::string::npos);
      assert(failed.find("event: response.completed") == std::string::npos);
      assert(failed.ends_with("0\r\n\r\n"));
    }
  }
  server.backend->failure = 0;

  for (
      const auto* body : {
          R"({"prompt":"hello","stream_options":{"include_usage":true}})",
          R"({"prompt":"hello","stream":true,"stream_options":{"include_usage":"true"}})",
          R"({"prompt":"hello","stream":true,"stream_options":{"other":true}})",
          R"({"prompt":"hello","ignore_eos":1})",
          R"({"prompt":"hello","stream":true,"text":{"format":{"type":"json_object"}}})",
          R"({"prompt":"hello","stream":true,"reasoning":{"effort":"none"}})",
      })
    ExpectStatus(server.Post("/v1/completions", body), 400);

  // Raw Completions owns the fixed-length contract; every other text endpoint
  // rejects the field instead of silently generating a shorter run.
  ExpectStatus(
      server.Post(
          "/v1/chat/completions",
          R"({"model":"test","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"ignore_eos":true})"),
      400);
}

// A generic failure keeps its cause in the server log, not only in the
// client's response, whether it happens before or after streaming starts.
void TestGenerationFailureLogsCause() {
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  {
    RunningServer server;
    for (const int failure : {1, 6}) {
      server.backend->failure = failure;
      for (const auto* path :
           {"/v1/completions", "/v1/chat/completions", "/v1/responses"}) {
        const std::string body =
            std::string_view(path) == "/v1/chat/completions"
                ? R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"
            : std::string_view(path) == "/v1/responses"
                ? R"({"input":"hello","stream":true})"
                : R"({"prompt":"hello","stream":true})";
        ExpectStatus(server.Post(path, body), failure == 6 ? 200 : 500);
      }
    }
  }
  std::clog.rdbuf(previous_sink);
  const std::string log = output.str();
  const auto count = [&log](std::string_view needle) {
    std::size_t found = 0;
    for (auto at = log.find(needle); at != std::string::npos;
         at = log.find(needle, at + 1))
      ++found;
    return found;
  };
  // Before streaming, the HTTP handler logs the cause with the request ID.
  assert(count("event=server_exception reason=context exceeded") == 3);
  // After streaming starts, each endpoint logs it once beside its stable code.
  assert(count("[ERROR] [chat] context exceeded") == 3);
}

void TestPromptMemoryRefusalDetails() {
  RunningServer server;
  server.backend->reject_memory = true;
  for (const bool stream : {false, true}) {
    for (const auto* path : {"/v1/completions", "/v1/chat/completions",
                             "/v1/responses", "/v1/messages"}) {
      auto request = gufo::json::parse(R"({"model":"test"})");
      const std::string_view endpoint(path);
      if (endpoint == "/v1/completions") {
        request["prompt"] = "hello";
        request["max_tokens"] = 8;
      } else if (endpoint == "/v1/responses") {
        request["input"] = "hello";
        request["max_output_tokens"] = 8;
      } else {
        request["messages"] =
            gufo::json::parse(R"([{"role":"user","content":"hi"}])");
        request[endpoint == "/v1/messages" ? "max_tokens"
                                           : "max_completion_tokens"] = 8;
      }
      request["stream"] = stream;
      const auto response = server.Post(path, request.dump());
      ExpectStatus(response, 503);
      assert(response.find("Retry-After: 1") != std::string::npos);
      const auto body =
          gufo::json::parse(response.substr(response.find("\r\n\r\n") + 4));
      const auto* error = body.find("error");
      assert(error && error->member_str("code") == "insufficient_memory" &&
             error->member_size("required_bytes") == 4096 &&
             error->member_size("remaining_bytes") == 512);
      const auto* usage = body.find("usage");
      const auto* details = usage ? usage->find("gufo") : nullptr;
      assert(details && details->member_size("required_bytes") == 4096 &&
             details->member_size("remaining_bytes") == 512);
    }
  }
}

void TestDeviceLoss() {
  std::atomic<int> hook_calls{0};
  RunningServer server({.on_device_lost = [&] { ++hook_calls; }});
  const std::string chat =
      R"({"model":"test","messages":[{"role":"user","content":"hi"}]})";

  // A failure while the device still accepts work keeps the existing contract.
  server.backend->failure = 4;
  const auto failed = server.Post("/v1/completions", R"({"prompt":"hello"})");
  ExpectStatus(failed, 500);
  assert(failed.find("\"code\":\"server_exception\"") != std::string::npos);
  ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
  ExpectStatus(server.Send("GET /ready HTTP/1.1\r\n\r\n"), 200);
  assert(hook_calls == 0);

  // A stream has committed its status; the terminal event names the loss.
  server.backend->failure = 7;
  const auto stream =
      server.Post("/v1/completions", R"({"prompt":"hello","stream":true})");
  ExpectStatus(stream, 200);
  assert(stream.find("\"code\":\"device_lost\"") != std::string::npos);
  assert(stream.find(gufo::server::kDeviceLostMessage) != std::string::npos);
  assert(hook_calls == 1);

  server.backend->failure = 0;
  for (const std::string path : {"/", "/health", "/v1/health", "/healthz",
                                 "/ready", "/v1/ready", "/readyz"}) {
    const auto response = server.Send("GET " + path + " HTTP/1.1\r\n\r\n");
    ExpectStatus(response, 503);
    assert(response.find("\"status\":\"device_lost\"") != std::string::npos);
    assert(response.find("\"code\":\"device_lost\"") != std::string::npos);
  }
  const int calls = server.backend->calls;
  for (const auto& [path, body] :
       {std::pair<std::string, std::string>{"/v1/chat/completions", chat},
        {"/v1/completions", R"({"prompt":"hello","stream":true})"},
        {"/v1/embeddings", R"({"input":"hello"})"}}) {
    const auto response = server.Post(path, body);
    ExpectStatus(response, 503);
    assert(response.find("\"code\":\"device_lost\"") != std::string::npos);
    assert(response.find("Retry-After") == std::string::npos);
  }
  assert(server.backend->calls == calls);
  // Routes that never reach the device keep answering.
  ExpectStatus(server.Send("GET /v1/models HTTP/1.1\r\n\r\n"), 200);
  ExpectStatus(server.Send("GET /metrics HTTP/1.1\r\n\r\n"), 200);
  assert(hook_calls == 1);

  // Before a response starts, the failing request itself gets the 503.
  std::atomic<int> first_hook_calls{0};
  RunningServer first({.on_device_lost = [&] { ++first_hook_calls; }});
  first.backend->failure = 3;
  for (const auto& [path, body] :
       {std::pair<std::string, std::string>{"/v1/completions",
                                            R"({"prompt":"hello"})"},
        {"/v1/chat/completions", chat}}) {
    const auto response = first.Post(path, body);
    ExpectStatus(response, 503);
    assert(response.find("\"code\":\"device_lost\"") != std::string::npos);
    assert(response.find(gufo::server::kDeviceLostMessage) !=
           std::string::npos);
    assert(response.find("Retry-After") == std::string::npos);
  }
  assert(first.backend->calls == 1);
  assert(first_hook_calls == 1);
  for (
      const auto& [path, body] :
      {std::pair{"/v1/completions", R"({"prompt":"hello","stream":true})"},
       std::pair{
           "/v1/chat/completions",
           R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"},
       std::pair{"/v1/responses", R"({"input":"hello","stream":true})"}}) {
    RunningServer early;
    early.backend->failure = 3;
    const auto response = early.Post(path, body);
    ExpectStatus(response, 503);
    assert(response.find("\"code\":\"device_lost\"") != std::string::npos);
    assert(response.find("data: ") == std::string::npos);
  }
}

void TestDeviceLossWhileWriterBlocked() {
  std::atomic<int> hook_calls{0};
  std::binary_semaphore hook_called{0};
  std::binary_semaphore writing{0};
  std::atomic<bool> write_finished{false};
  RunningServer server({.sse_heartbeat_interval = std::chrono::milliseconds(0),
                        .on_device_lost = [&] {
                          ++hook_calls;
                          hook_called.release();
                        }});
  server.server.add("POST", "/blocked", [&](const auto&, auto&) {
    return gufo::server::HttpResponse{
        .headers = {{"Content-Type", "text/event-stream"}},
        .streaming_body = [&](const auto& write) {
          const std::string chunk(8 * 1024 * 1024, 'x');
          writing.release();
          (void)write(chunk);
          write_finished = true;
        }};
  });
  const int fd = server.Connect();
  const int receive_buffer = 1024;
  assert(::setsockopt(fd, SOL_SOCKET, SO_RCVBUF,
                      reinterpret_cast<const char*>(&receive_buffer),
                      sizeof(receive_buffer)) == 0);
  const std::string request = "POST /blocked HTTP/1.1\r\n\r\n";
  assert(net::SendNoSignal(fd, request.data(), request.size()) ==
         static_cast<std::intptr_t>(request.size()));
  assert(writing.try_acquire_for(std::chrono::seconds(2)));
  // The peer never drains the response. No health request or completed write
  // is available to trigger shutdown; the listener must observe the loss.
  server.backend->lost = true;
  assert(hook_called.try_acquire_for(std::chrono::seconds(2)));
  assert(hook_calls == 1 && !write_finished);
  net::ShutdownSocket(fd, net::ShutdownHow::kReadWrite);
  net::CloseSocket(fd);
}

void TestInvalidBindSettings() {
  for (const int port : {-1, 65536}) {
    HttpServer server("127.0.0.1", port, nullptr);
    std::string error;
    assert(!server.start(&error));
    assert(!error.empty());
  }
  HttpServer invalid("bad.address", 0, nullptr);
  std::string error;
  assert(!invalid.start(&error));
  assert(!error.empty());
}

// Some CI containers have no IPv6 loopback; listener checks skip there.
bool HasIpv6Loopback() {
  const net::Socket fd = net::CreateStreamSocket(AF_INET6);
  if (fd == net::kInvalidSocket)
    return false;
  sockaddr_in6 address{};
  address.sin6_family = AF_INET6;
  address.sin6_addr = in6addr_loopback;
  const bool bound = ::bind(fd, reinterpret_cast<const sockaddr*>(&address),
                            sizeof(address)) == 0;
  net::CloseSocket(fd);
  return bound;
}

void TestListenAddresses() {
  using gufo::server::IsListenAddress;
  for (const char* host : {"127.0.0.1", "0.0.0.0", "::", "::1", "fe80::1%lo"})
    assert(IsListenAddress(host));
  for (const char* host : {"", "localhost", "127.1", "[::1]", "bad.address"})
    assert(!IsListenAddress(host));
  if (!HasIpv6Loopback()) {
    std::cout << "IPv6 loopback unavailable; skipping IPv6 listener checks.\n";
    return;
  }
  const auto peer = [](RunningServer& server, const std::string& address) {
    const auto response =
        server.Send("GET /peer HTTP/1.1\r\n\r\n", false, address);
    ExpectStatus(response, 200);
    return response.substr(response.find("\r\n\r\n") + 4);
  };
  {
    RunningServer loopback({}, false, "::1");
    assert(peer(loopback, "::1") == "::1");
  }
  // `::` is dual-stack, and an IPv4 peer keeps its IPv4 client ID.
  RunningServer dual({}, false, "::");
  assert(peer(dual, "::1") == "::1");
  assert(peer(dual, "127.0.0.1") == "127.0.0.1");
}

// A loopback peer is a local reverse proxy: the client is the rightmost
// address in X-Forwarded-For that is not loopback. The decoder's unit tests
// in src/protocol/http_server cover remote peers and malformed entries.
void TestForwardedClient() {
  RunningServer server;
  const auto peer = [&](const std::string& headers) {
    const auto response =
        server.Send("GET /peer HTTP/1.1\r\n" + headers + "\r\n");
    ExpectStatus(response, 200);
    return response.substr(response.find("\r\n\r\n") + 4);
  };
  assert(peer("") == "127.0.0.1");
  assert(peer("X-Forwarded-For: 198.51.100.1\r\n") == "198.51.100.1");
  assert(peer("X-Forwarded-For: 1.2.3.4, 198.51.100.1, 127.0.0.1\r\n") ==
         "198.51.100.1");
  assert(peer("X-Forwarded-For: 198.51.100.1\r\n"
              "X-Forwarded-For: ::1\r\n") == "198.51.100.1");
  assert(peer("X-Forwarded-For: 198.51.100.1, unknown\r\n") == "127.0.0.1");

  // The scheduler's client is the forwarded one.
  const std::string chat =
      R"({"model":"test","messages":[{"role":"user","content":"hi"}]})";
  ExpectStatus(server.Send("POST /v1/chat/completions HTTP/1.1\r\n"
                           "Content-Type: application/json\r\n"
                           "X-Forwarded-For: 198.51.100.1\r\n"
                           "Content-Length: " +
                           std::to_string(chat.size()) + "\r\n\r\n" + chat),
               200);
  assert(server.backend->LastCall().client_id == "198.51.100.1");

  if (HasIpv6Loopback()) {
    RunningServer ipv6({}, false, "::1");
    const auto response =
        ipv6.Send("GET /peer HTTP/1.1\r\nX-Forwarded-For: 2001:db8::1\r\n\r\n",
                  false, "::1");
    ExpectStatus(response, 200);
    assert(response.substr(response.find("\r\n\r\n") + 4) == "2001:db8::1");
  }
}

// Binds port 0 to find a free port, then releases it for the code under test.
int FreePort(const std::string& host = "127.0.0.1") {
  sockaddr_storage address{};
  net::SocklenT length = 0;
  auto* ipv4 = reinterpret_cast<sockaddr_in*>(&address);
  auto* ipv6 = reinterpret_cast<sockaddr_in6*>(&address);
  if (::inet_pton(AF_INET, host.c_str(), &ipv4->sin_addr) == 1) {
    ipv4->sin_family = AF_INET;
    length = sizeof(*ipv4);
  } else {
    assert(::inet_pton(AF_INET6, host.c_str(), &ipv6->sin6_addr) == 1);
    ipv6->sin6_family = AF_INET6;
    length = sizeof(*ipv6);
  }
  const net::Socket fd = net::CreateStreamSocket(address.ss_family);
  assert(fd != net::kInvalidSocket);
  assert(::bind(fd, reinterpret_cast<const sockaddr*>(&address), length) == 0);
  assert(::getsockname(fd, reinterpret_cast<sockaddr*>(&address), &length) ==
         0);
  net::CloseSocket(fd);
  return ntohs(address.ss_family == AF_INET6 ? ipv6->sin6_port
                                             : ipv4->sin_port);
}

net::Socket ConnectTo(const std::string& host, int port) {
  sockaddr_storage address{};
  net::SocklenT length = 0;
  auto* ipv4 = reinterpret_cast<sockaddr_in*>(&address);
  auto* ipv6 = reinterpret_cast<sockaddr_in6*>(&address);
  if (::inet_pton(AF_INET, host.c_str(), &ipv4->sin_addr) == 1) {
    ipv4->sin_family = AF_INET;
    ipv4->sin_port = htons(static_cast<std::uint16_t>(port));
    length = sizeof(*ipv4);
  } else {
    assert(::inet_pton(AF_INET6, host.c_str(), &ipv6->sin6_addr) == 1);
    ipv6->sin6_family = AF_INET6;
    ipv6->sin6_port = htons(static_cast<std::uint16_t>(port));
    length = sizeof(*ipv6);
  }
  const net::Socket fd = net::CreateStreamSocket(address.ss_family);
  assert(fd != net::kInvalidSocket);
  assert(net::SetSocketTimeouts(fd, 3'000));
  if (::connect(fd, reinterpret_cast<const sockaddr*>(&address), length) != 0) {
    net::CloseSocket(fd);
    return net::kInvalidSocket;
  }
  return fd;
}

// Sends each part separately, pausing between them, and reads to EOF.
std::string SendParts(const std::string& host, int port,
                      const std::vector<std::string>& parts) {
  const net::Socket fd = ConnectTo(host, port);
  assert(fd != net::kInvalidSocket);
  for (std::size_t index = 0; index < parts.size(); ++index) {
    if (index > 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    assert(net::SendNoSignal(fd, parts[index].data(), parts[index].size()) ==
           static_cast<std::intptr_t>(parts[index].size()));
  }
  std::string response;
  char buffer[4096];
  for (;;) {
    const auto count = net::Receive(fd, buffer, sizeof(buffer));
    assert(count >= 0);
    if (count == 0)
      break;
    response.append(buffer, static_cast<std::size_t>(count));
  }
  net::CloseSocket(fd);
  return response;
}

// `progress` and `message` are the top-level fields llama-swap v269 and later
// read from a not-ready health reply (#957).
void ExpectLoading(const std::string& response,
                   std::string_view progress = R"("progress":0,)",
                   std::string_view message = "Loading model") {
  ExpectStatus(response, 503);
  assert(response.find("\r\nRetry-After: 1\r\n") != std::string::npos);
  const auto body = response.substr(response.find("\r\n\r\n") + 4);
  assert(body ==
         R"({"error":{"message":"Loading model","type":"unavailable_error",)"
         R"("code":"loading"},)" +
             std::string(progress) + R"("message":")" + std::string(message) +
             R"("})");
}

void TestLoadingResponder() {
  using gufo::server::LoadingResponder;
  // Nothing to hold for an ephemeral port or an address HttpServer rejects.
  assert(!LoadingResponder("127.0.0.1", 0).listening());
  assert(!LoadingResponder("127.0.0.1", 65536).listening());
  assert(!LoadingResponder("localhost", FreePort()).listening());

  const int port = FreePort();
  LoadingResponder loading("127.0.0.1", port);
  assert(loading.listening());
  // Health and readiness included: a 200 would read as ready to llama-swap
  // and other pollers, then their requests would fail. The root path answers
  // like /health, so the loading gate holds it too (#957).
  for (const std::string path :
       {"/", "/health", "/v1/health", "/healthz", "/ready", "/v1/ready",
        "/readyz", "/v1/models"}) {
    ExpectLoading(
        SendParts("127.0.0.1", port, {"GET " + path + " HTTP/1.1\r\n\r\n"}));
  }
  ExpectLoading(SendParts(
      "127.0.0.1", port,
      {"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}"}));
  // A body the responder leaves unread, whole or arriving after the head,
  // must not reset the connection before the client reads the answer.
  ExpectLoading(SendParts(
      "127.0.0.1", port,
      {"POST /v1/completions HTTP/1.1\r\nContent-Length: 65536\r\n\r\n" +
       std::string(65536, 'x')}));
  ExpectLoading(SendParts(
      "127.0.0.1", port,
      {"POST /v1/completions HTTP/1.1\r\nContent-Length: 4096\r\n\r\n",
       std::string(4096, 'x')}));
  // A body larger than the socket buffers is still being sent when the
  // answer is written; closing then breaks the client's send.
  ExpectLoading(SendParts(
      "127.0.0.1", port,
      {"POST /v1/completions HTTP/1.1\r\nContent-Length: 8388608\r\n\r\n" +
       std::string(8388608, 'x')}));
  // A request head split across segments is answered after it completes.
  ExpectLoading(
      SendParts("127.0.0.1", port, {"GET /hea", "lth HTTP/1.1\r\n", "\r\n"}));

  // Later replies report the latest stage; progress stays within [0, 1].
  loading.SetProgress(0.05, "Loading weights");
  ExpectLoading(SendParts("127.0.0.1", port, {"GET /ready HTTP/1.1\r\n\r\n"}),
                R"("progress":0.05,)", "Loading weights");
  loading.SetProgress(7.0, "Preparing sessions and cache");
  ExpectLoading(SendParts("127.0.0.1", port, {"GET /health HTTP/1.1\r\n\r\n"}),
                R"("progress":1,)", "Preparing sessions and cache");
  loading.SetProgress(std::nan(""), "Loading model");
  ExpectLoading(SendParts("127.0.0.1", port, {"GET / HTTP/1.1\r\n\r\n"}));

  // The port is held: the real server cannot bind it until stop().
  {
    HttpServer early("127.0.0.1", port, nullptr);
    std::string error;
    assert(!early.start(&error));
  }

  // A client that connects and sends nothing delays neither the next client
  // nor stop() beyond the bounded request wait.
  const int idle = ConnectTo("127.0.0.1", port);
  assert(idle >= 0);
  auto started = std::chrono::steady_clock::now();
  ExpectLoading(SendParts("127.0.0.1", port, {"GET /health HTTP/1.1\r\n\r\n"}));
  assert(std::chrono::steady_clock::now() - started < std::chrono::seconds(2));
  const int idle_during_stop = ConnectTo("127.0.0.1", port);
  assert(idle_during_stop >= 0);
  started = std::chrono::steady_clock::now();
  loading.stop();
  assert(std::chrono::steady_clock::now() - started < std::chrono::seconds(2));
  assert(!loading.listening());
  net::CloseSocket(idle);
  net::CloseSocket(idle_during_stop);

  // Handoff: the real server binds the same address and answers health.
  HttpServer server("127.0.0.1", port, nullptr);
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&server] { server.run(); });
  const auto health =
      SendParts("127.0.0.1", port, {"GET /health HTTP/1.1\r\n\r\n"});
  ExpectStatus(health, 200);
  assert(health.ends_with(R"({"status":"ok"})"));
  server.stop();
  worker.join();

  // A port already in use leaves the responder idle and the owner unaffected.
  {
    RunningServer owner;
    LoadingResponder blocked("127.0.0.1", owner.server.port());
    assert(!blocked.listening());
    ExpectStatus(owner.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
  }

  // A second server on a port one already serves fails at bind() and names
  // the port; on Windows SO_REUSEADDR alone would let it share the listener.
  {
    RunningServer owner;
    HttpServer second("127.0.0.1", owner.server.port(), nullptr);
    std::string why;
    assert(!second.start(&why));
    assert(why.find(std::to_string(owner.server.port())) != std::string::npos);
    assert(why.find("already in use") != std::string::npos);
    ExpectStatus(owner.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
  }

  if (!HasIpv6Loopback()) {
    std::cout << "IPv6 loopback unavailable; skipping IPv6 loading checks.\n";
    return;
  }
  const int ipv6_port = FreePort("::1");
  LoadingResponder ipv6("::1", ipv6_port);
  assert(ipv6.listening());
  ExpectLoading(SendParts("::1", ipv6_port, {"GET /health HTTP/1.1\r\n\r\n"}));
}

void TestCompatibilityUtf8() {
  RunningServer server;
  server.backend->SetOutput("é中😀\xE2\x94!\xF0\x9F");
  const std::string expected = "é中😀\xEF\xBF\xBD!\xEF\xBF\xBD";
  for (const auto& [path, input] : {
           std::pair{"/v1/completions", R"({"prompt":"hi"})"},
           std::pair{"/v1/responses", R"({"input":"hi"})"},
           std::pair{"/v1/messages",
                     R"({"messages":[{"role":"user","content":"hi"}]})"},
           std::pair{"/completion", R"({"prompt":"hi"})"},
       }) {
    const auto response = server.Post(path, input);
    ExpectStatus(response, 200);
    const auto output =
        gufo::json::parse(response.substr(response.find("\r\n\r\n") + 4));
    std::string text;
    if (std::string_view(path) == "/v1/completions")
      text = output.find("choices")->items()[0].member_str("text");
    else if (std::string_view(path) == "/v1/responses")
      text = output.find("output")
                 ->items()[0]
                 .find("content")
                 ->items()[0]
                 .member_str("text");
    else if (std::string_view(path) == "/v1/messages")
      text = output.find("content")->items()[0].member_str("text");
    else
      text = output.member_str("content");
    assert(text == expected);
  }
}

void TestQueryParameters() {
  gufo::server::HttpRequest request;
  request.query = "notafter=wrong&note=after=wrong&after=right+value%26x";
  assert(request.query_param("after") == "right value&x");
  request.query = "notafter=wrong&note=after=wrong";
  assert(request.query_param("after").empty());
  request.query = "%61fter=encoded&broken=%xz&empty";
  assert(request.query_param("after") == "encoded");
  assert(request.query_param("broken") == "%xz");
  assert(request.query_param("empty").empty());
}

// Stops the thread that writes a request's completion record, which the
// server emits after the response is on the wire. This holds a worker in its
// closing phase for as long as the test wants. The gate blocks while the
// logger holds its mutex, so a probe request must log nothing at the default
// level; GET /health qualifies.
class CompletionGate final : public std::streambuf {
public:
  bool WaitUntilHeld() {
    return held_.try_acquire_for(std::chrono::seconds(5));
  }
  void Release() {
    open_.store(true);
    released_.release();
  }

protected:
  std::streamsize xsputn(const char* data, std::streamsize count) override {
    if (!open_.load() &&
        std::string_view(data, static_cast<std::size_t>(count))
                .find("event=completed") != std::string_view::npos) {
      held_.release();
      released_.try_acquire_for(std::chrono::seconds(5));
    }
    return count;
  }
  int_type overflow(int_type character) override {
    return traits_type::not_eof(character);
  }

private:
  std::atomic<bool> open_{false};
  std::binary_semaphore held_{0};
  std::binary_semaphore released_{0};
};

// Reads one Content-Length framed response. A read can return several
// responses from a kept-alive connection, so bytes past the first stay in
// `buffered` for the next call instead of being dropped.
std::string ReadFramedResponse(int fd, std::string& buffered) {
  std::size_t total = std::string::npos;
  for (;;) {
    if (total == std::string::npos) {
      const auto head = buffered.find("\r\n\r\n");
      if (head != std::string::npos) {
        const auto length = buffered.find("Content-Length: ");
        assert(length != std::string::npos && length < head);
        total = head + 4 + std::stoul(buffered.substr(length + 16));
      }
    }
    if (total != std::string::npos && buffered.size() >= total) {
      std::string response = buffered.substr(0, total);
      buffered.erase(0, total);
      return response;
    }
    char buffer[4096];
    const auto count = ::read(fd, buffer, sizeof(buffer));
    if (count <= 0) {
      std::string response = std::move(buffered);
      buffered.clear();
      return response;
    }
    buffered.append(buffer, static_cast<std::size_t>(count));
  }
}

std::string ReadFramedResponse(int fd) {
  std::string buffered;
  return ReadFramedResponse(fd, buffered);
}

void TestConnectionLimitIgnoresClosingConnections() {
  CompletionGate gate;
  auto* previous_sink = std::clog.rdbuf(&gate);
  {
    RunningServer server({.max_connections = 2});
    const int idle = server.Connect();
    const int answered = server.Connect();

    // Both slots hold a connection the server is still reading from.
    const int refused = server.Connect();
    const auto refusal = ReadFramedResponse(refused);
    ExpectStatus(refusal, 503);
    assert(refusal.find("connection limit reached") != std::string::npos);
    net::CloseSocket(refused);

    const std::string request =
        "POST /echo HTTP/1.1\r\nContent-Length: 4\r\n\r\nping";
    assert(net::SendNoSignal(answered, request.data(), request.size()) ==
           static_cast<ssize_t>(request.size()));
    assert(ReadFramedResponse(answered).ends_with("ping"));
    // The response is complete but the server has not closed the connection:
    // its worker is parked writing the completion record.
    assert(gate.WaitUntilHeld());

    // A client that reads its response and reconnects at once must be served.
    const int next = server.Connect();
    const std::string health = "GET /health HTTP/1.1\r\n\r\n";
    assert(net::SendNoSignal(next, health.data(), health.size()) ==
           static_cast<ssize_t>(health.size()));
    ExpectStatus(ReadFramedResponse(next), 200);

    gate.Release();
    net::CloseSocket(next);
    net::CloseSocket(answered);
    net::CloseSocket(idle);
  }
  std::clog.rdbuf(previous_sink);
}

// Books every request lane and keeps it booked: each fresh connection is
// admitted as serving, then held mid-body by a head that promises 4096 bytes
// while only 3 arrive, so the lane stays occupied until the socket closes - no
// sleep, no handler, no timer. The caller closes `held` when done.
void HoldEveryLane(RunningServer& server, std::vector<net::Socket>& held) {
  const std::string in_flight =
      "POST /echo HTTP/1.1\r\nContent-Length: 4096\r\n\r\npin";
  for (std::size_t lane = 0; lane < 16; ++lane) {
    const net::Socket socket = server.Connect();
    assert(net::SendNoSignal(socket, in_flight.data(), in_flight.size()) ==
           static_cast<ssize_t>(in_flight.size()));
    held.push_back(socket);
  }
}

// A supervisor's liveness poll must not be refused because the request pool
// is full: a 503 on GET /health reads as "server down" and restarts a server
// that was serving correctly. Saturate every lane with an in-flight request,
// then show a business request is refused while /health still answers.
void TestHealthAnswersWhileAllLanesAreHeld() {
  RunningServer server;  // production default: 16 lanes
  std::vector<net::Socket> held;
  HoldEveryLane(server, held);
  // Saturation is real at the probe instant: a complete business request on
  // a fresh connection is refused. Without this proof, a change that simply
  // lifted the connection limit would pass the health assert below.
  ExpectStatus(
      server.Send("POST /echo HTTP/1.1\r\nContent-Length: 4\r\n\r\nping"), 503);
  // The device-free liveness route answers 200 on its own fresh connection.
  const auto health = server.Send("GET /health HTTP/1.1\r\n\r\n");
  ExpectStatus(health, 200);
  assert(health.ends_with(R"({"status":"ok"})"));
  for (const net::Socket socket : held) {
    net::CloseSocket(socket);
  }
}

// The parity the single answer function is for: with every lane held, the
// reply a poller gets must carry the same headers as the reply it gets when
// the server is idle. Compared as a named set rather than byte-for-byte, and
// not on the status line or `Connection`: the pipeline answers an HTTP/1.0
// probe in kind while the out-of-pipeline answer states HTTP/1.1, and an
// answer on a kept-alive connection says nothing about closing. The compared
// set is exactly what the shared header builder composes - `Content-Type`
// plus the three `Access-Control-*` - because that is the header set whose
// single home this refactor creates. Two headers the idle answer carries are
// absent from the held-lane answer by design, not by oversight: `Date` and
// `X-Request-Id` are composed by the request pipeline (hyper stamps the
// date; the dispatcher appends the id), and the liveness answer is written
// outside that pipeline on purpose. Both exclusions are stated in
// docs/internal/server.md. The bodies are already pinned against the same
// literal here and in `TestHealthReturnsJson`.
void TestSaturatedHealthAnswerMatchesIdle() {
  // The shipped configuration: `gufo serve` turns keep-alive on, so the idle
  // answer compared here is the one that says nothing about closing. The short
  // idle timeout keeps this test's read-to-EOF off the five-second default.
  RunningServer server(
      {.keep_alive = true,
       .keep_alive_idle_timeout = std::chrono::milliseconds(50)});
  const std::string idle = server.Send("GET /health HTTP/1.1\r\n\r\n");
  ExpectStatus(idle, 200);

  std::vector<net::Socket> held;
  HoldEveryLane(server, held);

  const std::string busy = server.Send("GET /health HTTP/1.1\r\n\r\n");
  ExpectStatus(busy, 200);
  // Exactly the BuildResponseHeaders set; `Date` and `X-Request-Id` are out
  // because the pipeline composes them and this answer bypasses it.
  for (std::string_view field :
       {"Content-Type", "Access-Control-Allow-Origin",
        "Access-Control-Allow-Methods", "Access-Control-Allow-Headers"}) {
    const std::string value = HeaderField(idle, field);
    assert(!value.empty());
    assert(HeaderField(busy, field) == value);
  }
  // The busy answer closes because nothing downstream would reuse the socket.
  assert(HeaderField(busy, "Connection") == "close");

  for (const net::Socket socket : held) {
    net::CloseSocket(socket);
  }
}

// The transport's `LIVENESS_PATHS` (connection.rs) restates the dispatcher's
// health alias list, and its `LIVENESS_REPLY_MAX` restates
// `GUFO_HTTP_LIVENESS_REPLY_MAX`. There is no shared header between a Rust
// const and a C++ route table, so both duplications are pinned by behavior
// instead: with every lane held, each alias the dispatcher answers must answer
// 200 off the liveness lane and each path it does not must keep the refusal, so
// a list that drifts fails here; and every answer the lane can produce must fit
// the cap the transport sizes its buffer with, which is the byte account no
// hand-counted arithmetic can keep honest.
void TestSaturatedLivenessMatchesTheAliasListAndReplyCap() {
  RunningServer server;
  std::vector<net::Socket> held;
  HoldEveryLane(server, held);
  // The four aliases of the dispatcher's health branch (api_routes.cpp).
  for (const std::string path : {"/", "/health", "/v1/health", "/healthz"}) {
    const auto response = server.Send("GET " + path + " HTTP/1.1\r\n\r\n");
    ExpectStatus(response, 200);
    assert(response.ends_with(R"({"status":"ok"})"));
    assert(response.size() < GUFO_HTTP_LIVENESS_REPLY_MAX);
  }
  // Readiness is not liveness: it reads service state only the handler can
  // see, so it stays on the refusal even though it is a health-shaped GET.
  ExpectStatus(server.Send("GET /ready HTTP/1.1\r\n\r\n"), 503);
  for (const net::Socket socket : held) {
    net::CloseSocket(socket);
  }
  held.clear();  // so the second round closes only its own sockets

  // The device-lost 503 is the other answer this lane can produce, and the
  // larger of the two; it has to fit the same cap. It runs on a fresh server:
  // the lanes closed above are released only once the transport sees each
  // close, so a request sent right after can still be refused as overloaded,
  // never reach the backend, and leave the device healthy.
  RunningServer lost_server;
  lost_server.backend->failure = 7;
  const auto stream = lost_server.Post("/v1/completions",
                                       R"({"prompt":"hello","stream":true})");
  ExpectStatus(stream, 200);
  assert(stream.find("\"code\":\"device_lost\"") != std::string::npos);
  lost_server.backend->failure = 0;
  HoldEveryLane(lost_server, held);
  const auto lost = lost_server.Send("GET /health HTTP/1.1\r\n\r\n");
  ExpectStatus(lost, 503);
  assert(lost.find("\"status\":\"device_lost\"") != std::string::npos);
  assert(lost.size() < GUFO_HTTP_LIVENESS_REPLY_MAX);
  for (const net::Socket socket : held) {
    net::CloseSocket(socket);
  }
}

void TestKeepAlive() {
  RunningServer server(
      {.keep_alive = true,
       .keep_alive_idle_timeout = std::chrono::milliseconds(200)});
  const int fd = server.Connect();
  const std::string health = "GET /health HTTP/1.1\r\n\r\n";
  // One read can carry several kept-alive responses, so keep the surplus
  // between reads instead of letting it go with the first response.
  std::string buffered;
  for (int request = 0; request < 2; ++request) {
    assert(net::SendNoSignal(fd, health.data(), health.size()) ==
           static_cast<ssize_t>(health.size()));
    const auto response = ReadFramedResponse(fd, buffered);
    ExpectStatus(response, 200);
    assert(response.find("Connection: keep-alive") != std::string::npos);
  }
  // A pipelined pair proves bytes after the first head are carried into the
  // next request instead of being dropped with the body.
  const std::string pair = health + health;
  assert(net::SendNoSignal(fd, pair.data(), pair.size()) ==
         static_cast<ssize_t>(pair.size()));
  ExpectStatus(ReadFramedResponse(fd, buffered), 200);
  ExpectStatus(ReadFramedResponse(fd, buffered), 200);
  // A request body is consumed exactly: bytes past Content-Length belong to
  // the next pipelined request.
  const std::string pipelined_post =
      "POST /echo HTTP/1.1\r\nContent-Length: 4\r\n\r\nping" + health;
  assert(net::SendNoSignal(fd, pipelined_post.data(), pipelined_post.size()) ==
         static_cast<ssize_t>(pipelined_post.size()));
  assert(ReadFramedResponse(fd, buffered).ends_with("ping"));
  ExpectStatus(ReadFramedResponse(fd, buffered), 200);
  // A chunked streaming response ends at its zero-length chunk without closing
  // the connection, so the next request runs on the same socket.
  const std::string streaming =
      "POST /stream HTTP/1.1\r\nContent-Length: 0\r\n\r\n";
  assert(net::SendNoSignal(fd, streaming.data(), streaming.size()) ==
         static_cast<ssize_t>(streaming.size()));
  std::string streamed;
  char stream_buffer[256];
  while (!streamed.ends_with("0\r\n\r\n")) {
    const auto count = ::read(fd, stream_buffer, sizeof(stream_buffer));
    assert(count > 0);
    streamed.append(stream_buffer, static_cast<std::size_t>(count));
  }
  ExpectStatus(streamed, 200);
  assert(streamed.find("Transfer-Encoding: chunked") != std::string::npos);
  assert(net::SendNoSignal(fd, health.data(), health.size()) ==
         static_cast<ssize_t>(health.size()));
  ExpectStatus(ReadFramedResponse(fd, buffered), 200);
  // The close token wins even when the header also lists keep-alive.
  const std::string closing =
      "GET /health HTTP/1.1\r\nConnection: keep-alive, close\r\n\r\n";
  assert(net::SendNoSignal(fd, closing.data(), closing.size()) ==
         static_cast<ssize_t>(closing.size()));
  const auto last = ReadFramedResponse(fd, buffered);
  ExpectStatus(last, 200);
  assert(last.find("Connection: close") != std::string::npos);
  char byte = 0;
  assert(::read(fd, &byte, 1) == 0);
  net::CloseSocket(fd);

  // A stale idle connection is closed without a malformed-request answer.
  const int idle = server.Connect();
  const std::string idle_health = "GET /health HTTP/1.1\r\n\r\n";
  assert(net::SendNoSignal(idle, idle_health.data(), idle_health.size()) ==
         static_cast<ssize_t>(idle_health.size()));
  ExpectStatus(ReadFramedResponse(idle), 200);
  char idle_byte = 0;
  assert(::read(idle, &idle_byte, 1) == 0);
  net::CloseSocket(idle);
}

// Read until the peer closes; false if the receive timeout expires first.
bool ReadsToClose(int fd, std::string& received) {
  char buffer[256];
  for (;;) {
    const auto count = ::read(fd, buffer, sizeof(buffer));
    if (count == 0)
      return true;
    if (count < 0)
      return false;
    received.append(buffer, static_cast<std::size_t>(count));
  }
}

// A parked keep-alive connection holds no request, so it never refuses a new
// client: at the limit the listener closes it to admit the new connection.
// The idle timeout is long, so only that eviction can close it in time.
// A proxy reuses one upstream connection for many clients, so the client is
// chosen per request, not per connection.
void TestForwardedClientPerRequest() {
  RunningServer server({.keep_alive = true});
  const int fd = server.Connect();
  std::string buffered;
  for (const char* client : {"198.51.100.1", "198.51.100.2"}) {
    const std::string request =
        "GET /peer HTTP/1.1\r\nX-Forwarded-For: " + std::string(client) +
        "\r\n\r\n";
    assert(net::SendNoSignal(fd, request.data(), request.size()) ==
           static_cast<ssize_t>(request.size()));
    const auto response = ReadFramedResponse(fd, buffered);
    ExpectStatus(response, 200);
    assert(response.substr(response.find("\r\n\r\n") + 4) == client);
  }
  net::CloseSocket(fd);
}

void TestKeepAliveParkedConnectionYieldsSlot() {
  RunningServer server({.max_connections = 1,
                        .keep_alive = true,
                        .keep_alive_idle_timeout = std::chrono::seconds(30)});
  const int parked = server.Connect();
  const std::string health = "GET /health HTTP/1.1\r\n\r\n";
  assert(net::SendNoSignal(parked, health.data(), health.size()) ==
         static_cast<ssize_t>(health.size()));
  std::string buffered;
  const auto first = ReadFramedResponse(parked, buffered);
  ExpectStatus(first, 200);
  assert(first.find("Connection: keep-alive") != std::string::npos);

  // The worker parks just after its write, so a client that reconnects
  // within that instant can still meet the limit; retry instead of racing.
  bool admitted = false;
  for (int attempt = 0; attempt < 200 && !admitted; ++attempt) {
    const int next = server.Connect();
    assert(net::SendNoSignal(next, health.data(), health.size()) ==
           static_cast<ssize_t>(health.size()));
    const auto response = ReadFramedResponse(next);
    net::CloseSocket(next);
    admitted = response.starts_with("HTTP/1.1 200");
    if (!admitted) {
      ExpectStatus(response, 503);
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }
  assert(admitted);

  (void)net::SetSocketTimeouts(parked, 5'000);
  std::string after;
  assert(ReadsToClose(parked, after));
  assert(after.empty());
  net::CloseSocket(parked);
}

// Without competition, the idle timeout closes a parked connection.
void TestKeepAliveIdleTimeoutCloses() {
  RunningServer server(
      {.keep_alive = true,
       .keep_alive_idle_timeout = std::chrono::milliseconds(100)});
  const int fd = server.Connect();
  const std::string health = "GET /health HTTP/1.1\r\n\r\n";
  assert(net::SendNoSignal(fd, health.data(), health.size()) ==
         static_cast<ssize_t>(health.size()));
  std::string buffered;
  ExpectStatus(ReadFramedResponse(fd, buffered), 200);
  (void)net::SetSocketTimeouts(fd, 5'000);
  std::string after;
  assert(ReadsToClose(fd, after));
  assert(after.empty());
  net::CloseSocket(fd);
}

// The idle limit starts when a response parks the connection: a client may
// connect before it sends its first request.
void TestKeepAliveIdleTimeoutSparesFirstRequest() {
  RunningServer server(
      {.keep_alive = true,
       .keep_alive_idle_timeout = std::chrono::milliseconds(100)});
  const int fd = server.Connect();
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  const std::string health = "GET /health HTTP/1.1\r\n\r\n";
  assert(net::SendNoSignal(fd, health.data(), health.size()) ==
         static_cast<ssize_t>(health.size()));
  ExpectStatus(ReadFramedResponse(fd), 200);
  net::CloseSocket(fd);
}

// A stream that fails without a protocol error stays unterminated, so the
// connection must close at once instead of waiting for the idle timeout.
void TestKeepAliveClosesUnterminatedStream() {
  RunningServer server({.keep_alive = true,
                        .keep_alive_idle_timeout = std::chrono::seconds(30)});
  const int fd = server.Connect();
  const std::string failing =
      "POST /stream HTTP/1.1\r\nContent-Length: 1\r\n\r\nx";
  assert(net::SendNoSignal(fd, failing.data(), failing.size()) ==
         static_cast<ssize_t>(failing.size()));
  (void)net::SetSocketTimeouts(fd, 5'000);
  std::string streamed;
  assert(ReadsToClose(fd, streamed));
  ExpectStatus(streamed, 200);
  assert(!streamed.ends_with("0\r\n\r\n"));
  net::CloseSocket(fd);
}

// A connection holding a pipelined request is serving, not idle: it counts
// toward the limit and is never evicted for a new client.
void TestKeepAlivePipelinedConnectionCounts() {
  RunningServer server({.max_connections = 1,
                        .keep_alive = true,
                        .keep_alive_idle_timeout = std::chrono::seconds(30)});
  const int fd = server.Connect();
  const std::string pipelined = "GET /health HTTP/1.1\r\n\r\nGET /hea";
  assert(net::SendNoSignal(fd, pipelined.data(), pipelined.size()) ==
         static_cast<ssize_t>(pipelined.size()));
  std::string buffered;
  ExpectStatus(ReadFramedResponse(fd, buffered), 200);
  const int next = server.Connect();
  const std::string busy =
      "POST /echo HTTP/1.1\r\nContent-Length: 4\r\n\r\nping";
  assert(net::SendNoSignal(next, busy.data(), busy.size()) ==
         static_cast<ssize_t>(busy.size()));
  ExpectStatus(ReadFramedResponse(next), 503);
  net::CloseSocket(next);
  const std::string rest = "lth HTTP/1.1\r\nConnection: close\r\n\r\n";
  assert(net::SendNoSignal(fd, rest.data(), rest.size()) ==
         static_cast<ssize_t>(rest.size()));
  ExpectStatus(ReadFramedResponse(fd, buffered), 200);
  net::CloseSocket(fd);
}

// A kept-alive connection is serving until its streamed body ends: it counts
// toward the limit and is never evicted while the stream is still writing.
void TestKeepAliveStreamingConnectionCounts() {
  RunningServer server({.max_connections = 1,
                        .keep_alive = true,
                        .keep_alive_idle_timeout = std::chrono::seconds(30)});
  const int fd = server.Connect();
  const std::string request =
      "POST /sse-held HTTP/1.1\r\nContent-Length: 0\r\n\r\n";
  assert(net::SendNoSignal(fd, request.data(), request.size()) ==
         static_cast<ssize_t>(request.size()));
  std::string streamed;
  const auto read_until = [&](std::string_view marker) {
    while (streamed.find(marker) == std::string::npos) {
      char buffer[4096];
      const auto count = ::read(fd, buffer, sizeof(buffer));
      assert(count > 0);
      streamed.append(buffer, static_cast<std::size_t>(count));
    }
  };
  read_until("data: first\n\n");
  ExpectStatus(streamed, 200);

  const int next = server.Connect();
  const std::string busy =
      "POST /echo HTTP/1.1\r\nContent-Length: 4\r\n\r\nping";
  assert(net::SendNoSignal(next, busy.data(), busy.size()) ==
         static_cast<ssize_t>(busy.size()));
  ExpectStatus(ReadFramedResponse(next), 503);
  net::CloseSocket(next);

  server.held_stream.release();
  read_until("0\r\n\r\n");
  assert(streamed.find("data: [DONE]\n\n") != std::string::npos);
  net::CloseSocket(fd);
}

// Responses that cannot be followed on the same socket close it: a HEAD
// answer never carries its body, an upgrade request the route declines keeps
// its trailing bytes, and a malformed request may leave unread bytes. An SSE
// error event and HTTP/1.0 keep-alive leave the connection reusable.
void TestKeepAliveCloseDecisions() {
  RunningServer server({.keep_alive = true,
                        .keep_alive_idle_timeout = std::chrono::seconds(30)});
  const std::string health = "GET /health HTTP/1.1\r\n\r\n";
  const auto reusable = [&](const std::string& first) {
    const int fd = server.Connect();
    assert(net::SendNoSignal(fd, first.data(), first.size()) ==
           static_cast<ssize_t>(first.size()));
    std::string buffered;
    if (first.starts_with("POST /stream")) {
      // Chunked: the zero-length chunk ends the response.
      char byte = 0;
      while (!buffered.ends_with("0\r\n\r\n")) {
        assert(::read(fd, &byte, 1) == 1);
        buffered += byte;
      }
      buffered.clear();
    } else {
      (void)ReadFramedResponse(fd, buffered);
    }
    assert(net::SendNoSignal(fd, health.data(), health.size()) ==
           static_cast<ssize_t>(health.size()));
    const auto next = ReadFramedResponse(fd, buffered);
    net::CloseSocket(fd);
    return next.starts_with("HTTP/1.1 200");
  };
  const auto closes = [&](const std::string& first) {
    const int fd = server.Connect();
    assert(net::SendNoSignal(fd, first.data(), first.size()) ==
           static_cast<ssize_t>(first.size()));
    (void)net::SetSocketTimeouts(fd, 5'000);
    std::string received;
    const bool closed = ReadsToClose(fd, received);
    net::CloseSocket(fd);
    return std::pair{closed, received};
  };

  // HEAD keeps the connection and sends headers only; the next response
  // starts cleanly instead of after a stray body.
  {
    const int fd = server.Connect();
    const std::string head = "HEAD /missing HTTP/1.1\r\n\r\n";
    assert(net::SendNoSignal(fd, head.data(), head.size()) ==
           static_cast<ssize_t>(head.size()));
    std::string headers;
    char byte = 0;
    while (!headers.ends_with("\r\n\r\n")) {
      assert(::read(fd, &byte, 1) == 1);
      headers += byte;
    }
    // An unknown route answers with an error body; HEAD must omit it.
    assert(headers.starts_with("HTTP/1.1 4"));
    assert(headers.find("Content-Length: ") != std::string::npos);
    assert(net::SendNoSignal(fd, health.data(), health.size()) ==
           static_cast<ssize_t>(health.size()));
    std::string buffered;
    ExpectStatus(ReadFramedResponse(fd, buffered), 200);
    net::CloseSocket(fd);
  }
  const auto [upgrade_closed, upgrade] = closes(
      "GET /health HTTP/1.1\r\nConnection: Upgrade\r\nUpgrade: "
      "websocket\r\n\r\n");
  assert(upgrade_closed);
  assert(upgrade.find("Connection: close") != std::string::npos);
  const auto [bad_closed, bad] = closes("POST /echo HTTP/1.1 extra\r\n\r\n");
  assert(bad_closed);
  ExpectStatus(bad, 400);
  assert(
      reusable("POST /stream HTTP/1.1\r\nContent-Length: 8\r\n\r\nreported"));
  // HTTP/1.0 asks for reuse explicitly; its response is length-delimited.
  assert(reusable("GET /health HTTP/1.0\r\nConnection: keep-alive\r\n\r\n"));
}

void TestKeepAliveRequestLimit() {
  RunningServer server({.keep_alive = true, .max_requests_per_connection = 2});
  const int fd = server.Connect();
  const std::string health = "GET /health HTTP/1.1\r\n\r\n";
  std::string buffered;
  for (int request = 0; request < 2; ++request) {
    assert(net::SendNoSignal(fd, health.data(), health.size()) ==
           static_cast<ssize_t>(health.size()));
    const auto response = ReadFramedResponse(fd, buffered);
    ExpectStatus(response, 200);
    // The second response is the last one this connection may serve, so it
    // closes instead of promising a third.
    const bool keep_alive = request == 0;
    assert(response.find(keep_alive
                             ? "Connection: keep-alive"
                             : "Connection: close") != std::string::npos);
  }
  char byte = 0;
  assert(::read(fd, &byte, 1) == 0);
  net::CloseSocket(fd);
}

void TestPeerDisconnect() {
  RunningServer server;
  server.backend->wait_for_disconnect = true;
  const int fd = server.Connect();
  const std::string body = R"({"prompt":"hi","max_tokens":128})";
  const std::string request =
      "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
      "Content-Type: application/json\r\nContent-Length: " +
      std::to_string(body.size()) + "\r\n\r\n" + body;
  assert(net::SendNoSignal(fd, request.data(), request.size()) ==
         static_cast<std::intptr_t>(request.size()));
  assert(server.backend->entered.try_acquire_for(std::chrono::seconds(2)));
  net::CloseSocket(fd);
  assert(server.backend->finished.try_acquire_for(std::chrono::seconds(2)));
  assert(server.backend->disconnected);
}

void TestCompatibilityStopSequences() {
  RunningServer server;
  server.backend->forced_stop_sequence = "END";
  for (
      const auto& [path, body] : {
          std::pair{"/v1/completions", R"({"prompt":"hello","stop":"END"})"},
          std::pair{"/completion", R"({"prompt":"hello","stop":["END"]})"},
          std::pair{
              "/v1/messages",
              R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":32,"stop_sequences":["END"]})"},
      }) {
    const auto response = server.Post(path, body);
    ExpectStatus(response, 200);
    assert(server.backend->LastCall().stop_sequences ==
           std::vector<std::string>{"END"});
    const auto output =
        gufo::json::parse(response.substr(response.find("\r\n\r\n") + 4));
    if (std::string_view(path) == "/v1/messages") {
      assert(output.member_str("stop_reason") == "stop_sequence");
      assert(output.member_str("stop_sequence") == "END");
    } else if (std::string_view(path) == "/completion") {
      assert(output.find("stopped_word")->as_bool());
      assert(!output.find("stopped_eos")->as_bool());
      assert(output.member_str("stopping_word") == "END");
    } else {
      assert(output.find("choices")->items()[0].member_str("finish_reason") ==
             "stop");
    }
  }
  const auto before = server.backend->calls.load();
  for (const auto* stop : {"null", "\"END\"", "[null]", "[\"\"]", "true"}) {
    auto body = gufo::json::parse(
        R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":32})");
    body["stop_sequences"] = gufo::json::parse(stop);
    ExpectStatus(server.Post("/v1/messages", body.dump()), 400);
  }
  ExpectStatus(server.Post("/v1/responses", R"({"input":"hi","stop":"END"})"),
               400);
  assert(server.backend->calls == before);
  auto body = gufo::json::parse(
      R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":32,"stop_sequences":[]})");
  for (int i = 0; i < 65; ++i)
    body["stop_sequences"].push_back(std::to_string(i));
  ExpectStatus(server.Post("/v1/messages", body.dump()), 400);
  body["stop_sequences"] = gufo::json::Value::array();
  for (int i = 0; i < 5; ++i)
    body["stop_sequences"].push_back(std::string(4096, 'x'));
  ExpectStatus(server.Post("/v1/messages", body.dump()), 400);
  server.backend->forced_stop_sequence.clear();
  for (const int limit : {1, 32}) {
    body["stop_sequences"] = gufo::json::Value::array();
    body["max_tokens"] = limit;
    const auto response = server.Post("/v1/messages", body.dump());
    ExpectStatus(response, 200);
    const auto output =
        gufo::json::parse(response.substr(response.find("\r\n\r\n") + 4));
    assert(output.member_str("stop_reason") ==
           (limit == 1 ? "max_tokens" : "end_turn"));
    assert(output.find("stop_sequence")->is_null());
  }
}

void TestCompatibilityThinkingDefaults() {
  RunningServer server;
  for (const bool enabled : {false, true}) {
    server.backend->reasoning = {
        .enabled = enabled,
        .effort = gufo::ReasoningEffort::kHigh,
        .preserve_thinking = true,
    };
    for (
        const auto& [path, body] : {
            std::pair{"/v1/responses", R"({"input":"hello"})"},
            std::pair{
                "/v1/messages",
                R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":32})"},
        }) {
      ExpectStatus(server.Post(path, body), 200);
      const auto reasoning = server.backend->LastCall().chat.reasoning;
      assert(reasoning.enabled == enabled);
      assert(reasoning.effort == gufo::ReasoningEffort::kHigh);
      assert(reasoning.preserve_thinking == true);
    }
  }
}

void TestResponseSamplingDefaults() {
  RunningServer server;
  using gufo::sampling::TextModelPreset;
  // A provider whose defaults do not depend on thinking, beside Qwen's.
  gufo::sampling::TextSamplingValues same;
  same.temperature = 1.0F;
  same.top_p = 0.95F;
  for (const bool qwen : {true, false}) {
    server.backend->defaults.provider =
        qwen ? gufo::sampling::PresetDefaults(TextModelPreset::kQwen38)
             : gufo::sampling::TextSamplingDefaults{same, same, same};
    for (const bool server_thinking : {false, true}) {
      server.backend->reasoning.enabled = server_thinking;
      for (const char* effort :
           {"null", "\"none\"", "\"minimal\"", "\"low\"", "\"medium\"",
            "\"high\"", "\"xhigh\"", "\"max\""}) {
        auto body = gufo::json::parse(
            R"({"input":"hello","max_output_tokens":1,"temperature":null,"top_p":null,"presence_penalty":null,"reasoning":{},"text":{"format":{"type":"json_object"}}})");
        body["reasoning"]["effort"] = gufo::json::parse(effort);
        const bool thinking = std::string_view(effort) == "null"
                                  ? server_thinking
                                  : std::string_view(effort) != "\"none\"";
        const bool qwen_off = qwen && !thinking;
        server.backend->defaults.supplied = {};
        ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
        auto call = server.backend->LastCall();
        assert(call.chat.reasoning.enabled == thinking);
        assert(call.chat.response_format);
        assert(call.sampling.temperature == (qwen_off ? 0.7F : 1.0F));
        assert(call.sampling.top_p == (qwen_off ? 0.8F : 0.95F));
        assert(call.sampling.presence_penalty == (qwen_off ? 1.5F : 0.0F));
        assert(call.sampling.top_k == (qwen ? 20 : 0));
        // Explicit CLI values survive reasoning changes and SDK nulls.
        server.backend->defaults.sampling.temperature = 0.25F;
        server.backend->defaults.sampling.top_k = 0;
        server.backend->defaults.supplied = {.temperature = true,
                                             .top_k = true};
        ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
        call = server.backend->LastCall();
        assert(call.sampling.temperature == 0.25F && call.sampling.top_k == 0);
        assert(call.sampling.top_p == (qwen_off ? 0.8F : 0.95F));
        // Per-request zero overrides both CLI and model values, also streamed.
        body["temperature"] = 0;
        body["presence_penalty"] = 0;
        body["top_k"] = 3;
        body["stream"] = true;
        ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
        call = server.backend->LastCall();
        assert(call.sampling.temperature == 0 && call.sampling.top_k == 3);
        assert(call.sampling.presence_penalty == 0);
      }
    }
  }
  // Responses must preserve the same request-owned cache control as Chat.
  auto body = gufo::json::parse(R"({"input":"hello","max_output_tokens":1})");
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  assert(server.backend->LastCall().chat.cache_prompt);
  for (const bool stream : {false, true}) {
    body["stream"] = stream;
    for (const bool cache : {false, true}) {
      body["cache_prompt"] = cache;
      ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
      assert(server.backend->LastCall().chat.cache_prompt == cache);
    }
  }
  // As in llama-server, null keeps the default.
  body["cache_prompt"] = false;
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  body["cache_prompt"] = gufo::json::Value();
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  assert(server.backend->LastCall().chat.cache_prompt);
  for (const char* invalid : {"0", "\"false\""}) {
    body["cache_prompt"] = gufo::json::parse(invalid);
    const int calls = server.backend->calls;
    ExpectStatus(server.Post("/v1/responses", body.dump()), 400);
    assert(server.backend->calls == calls);
  }
  body["cache_prompt"] = gufo::json::Value();
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  assert(server.backend->LastCall().chat.cache_persist);
  for (const bool persist : {false, true}) {
    body["cache_persist"] = persist;
    ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
    assert(server.backend->LastCall().chat.cache_persist == persist);
    assert(server.backend->LastCall().chat.cache_prompt);
  }
  body["cache_persist"] = false;
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  body["cache_persist"] = gufo::json::Value();
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  assert(server.backend->LastCall().chat.cache_persist);
  for (const char* invalid : {"0", "\"false\""}) {
    body["cache_persist"] = gufo::json::parse(invalid);
    const int calls = server.backend->calls;
    const auto rejected = server.Post("/v1/responses", body.dump());
    ExpectStatus(rejected, 400);
    assert(rejected.find("'cache_persist' must be a boolean") !=
           std::string::npos);
    assert(server.backend->calls == calls);
  }
  body["cache_persist"] = gufo::json::Value();
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  assert(server.backend->LastCall().chat.cache_capture);
  for (const bool capture : {false, true}) {
    body["cache_capture"] = capture;
    ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
    assert(server.backend->LastCall().chat.cache_capture == capture);
    assert(server.backend->LastCall().chat.cache_prompt);
  }
  body["cache_capture"] = false;
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  body["cache_capture"] = gufo::json::Value();
  ExpectStatus(server.Post("/v1/responses", body.dump()), 200);
  assert(server.backend->LastCall().chat.cache_capture);
  for (const char* invalid : {"0", "\"false\""}) {
    body["cache_capture"] = gufo::json::parse(invalid);
    const int calls = server.backend->calls;
    const auto rejected = server.Post("/v1/responses", body.dump());
    ExpectStatus(rejected, 400);
    assert(rejected.find("'cache_capture' must be a boolean") !=
           std::string::npos);
    assert(rejected.find("invalid_cache_capture") != std::string::npos);
    assert(server.backend->calls == calls);
  }
}

void TestStreamingFraming() {
  RunningServer server;
  const std::string chunks = std::string("3\r\na\0b\r\n", 8) + "3\r\nend\r\n";
  for (const std::string body : {"", "fail", "reported"}) {
    const auto response = server.Post("/stream", body);
    ExpectStatus(response, 200);
    assert(response.find("Transfer-Encoding: chunked\r\n") !=
           std::string::npos);
    assert(response.substr(response.find("\r\n\r\n") + 4) ==
           chunks + (body == "fail" ? "" : "0\r\n\r\n"));
  }
  const auto thrown = server.Post("/stream-error", "");
  const auto thrown_body = thrown.substr(thrown.find("\r\n\r\n") + 4);
  assert(thrown_body == "b\r\nfirst chunk\r\n" ||
         thrown_body == "B\r\nfirst chunk\r\n");
  // Existing HTTP/1.0 clients retain close-delimited framing.
  const auto legacy = server.Send("POST /stream HTTP/1.0\r\n\r\n");
  assert(legacy.find("Transfer-Encoding:") == std::string::npos);
  assert(legacy.substr(legacy.find("\r\n\r\n") + 4) ==
         std::string("a\0bend", 6));
}

void TestSseHeartbeat() {
  RunningServer server(
      {.sse_heartbeat_interval = std::chrono::milliseconds(20)});
  const auto response = server.Post("/sse-idle", "");
  ExpectStatus(response, 200);
  const auto first = response.find("data: first\n\n");
  const auto ping = response.find(": ping\n\n", first);
  const auto second_ping = response.find(": ping\n\n", ping + 1);
  const auto last = response.find("data: last\n\n", second_ping);
  assert(first != std::string::npos);
  assert(ping != std::string::npos);
  assert(second_ping != std::string::npos);
  assert(last != std::string::npos);
  assert(response.find("data: [DONE]\n\n", last) != std::string::npos);
  assert(response.ends_with("0\r\n\r\n"));

  const auto legacy = server.Send("POST /sse-idle HTTP/1.0\r\n\r\n");
  assert(legacy.find("Transfer-Encoding:") == std::string::npos);
  assert(legacy.find(": ping\n\n") != std::string::npos);
  assert(legacy.ends_with("data: [DONE]\n\n"));

  RunningServer disabled({.sse_heartbeat_interval = {}});
  assert(disabled.Post("/sse-idle", "").find(": ping") == std::string::npos);
}

void TestDeferredStreamHeaders() {
  RunningServer server(
      {.sse_heartbeat_interval = std::chrono::milliseconds(5)});
  server.server.add("POST", "/early-failure", [](const auto&, auto&) {
    return gufo::server::HttpResponse{
        .headers = {{"Content-Type", "text/event-stream"}},
        .streaming_body =
            [](const auto&) {
              std::this_thread::sleep_for(std::chrono::milliseconds(30));
              throw std::runtime_error("early generation failure");
            },
        .defer_stream_headers = true};
  });
  const auto failed = server.Post("/early-failure", "");
  ExpectStatus(failed, 500);
  assert(failed.find(": ping") == std::string::npos);
  for (
      const auto& [path, body] :
      {std::pair{"/v1/completions", R"({"prompt":"hello","stream":true})"},
       std::pair{
           "/v1/chat/completions",
           R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"},
       std::pair{"/v1/responses", R"({"input":"hello","stream":true})"}}) {
    server.backend->failure =
        8;  // Successful termination without a token callback.
    server.backend->SetOutput("");
    const auto empty = server.Post(path, body);
    ExpectStatus(empty, 200);
    assert(empty.ends_with("0\r\n\r\n"));
  }
  // Opt-in progress deliberately starts the stream before tokens exist.
  server.backend->progress = {{.total = 100, .processed = 10}};
  server.backend->failure = 4;
  const auto progress =
      server.Post("/v1/completions",
                  R"({"prompt":"hello","stream":true,"return_progress":true})");
  ExpectStatus(progress, 200);
  assert(progress.find("prompt_progress") != std::string::npos);
  assert(progress.find("\"code\":\"generation_failed\"") != std::string::npos);
  server.backend->progress.clear();
  for (
      const auto& [path, body] :
      {std::pair{"/v1/completions",
                 R"({"prompt":"hello","stream":true,"return_progress":true})"},
       std::pair{
           "/v1/chat/completions",
           R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true,"return_progress":true})"},
       std::pair{
           "/v1/responses",
           R"({"input":"hello","stream":true,"return_progress":true})"}}) {
    const auto failure = server.Post(path, body);
    ExpectStatus(failure, 200);
    assert(failure.find(std::string_view(path) == "/v1/responses"
                            ? "\"code\":\"server_error\""
                            : "\"code\":\"generation_failed\"") !=
           std::string::npos);
    assert(failure.ends_with("0\r\n\r\n"));
  }
}

void TestAdmittedStreamHeaders() {
  RunningServer server(
      {.sse_heartbeat_interval = std::chrono::milliseconds(5)});
  server.backend->admit = true;
  const std::pair<const char*, const char*> requests[] = {
      {"/v1/completions", R"({"prompt":"hello","stream":true})"},
      {"/v1/chat/completions",
       R"({"model":"test","messages":[{"role":"user","content":"hello"}],"stream":true})"},
      {"/v1/responses", R"({"input":"hello","stream":true})"}};
  // Admission commits headers, so keepalives cover prefill before a token.
  server.backend->token_delay = std::chrono::milliseconds(40);
  for (const auto& [path, body] : requests) {
    const auto response = server.Post(path, body);
    ExpectStatus(response, 200);
    const auto ping = response.find(": ping\n\n");
    assert(ping != std::string::npos);
    const auto token = response.find(R"("ok")");
    assert(token != std::string::npos);
    assert(ping < token);
    assert(response.ends_with("0\r\n\r\n"));
  }
  // After admission, failures before any token are terminal SSE errors.
  for (const auto& [path, body] : requests) {
    RunningServer lost;
    lost.backend->admit = true;
    lost.backend->failure = 3;
    const auto failed = lost.Post(path, body);
    ExpectStatus(failed, 200);
    assert(failed.find(gufo::server::kDeviceLostMessage) != std::string::npos);
    assert(failed.find("data: ") != std::string::npos);
    assert(failed.ends_with("0\r\n\r\n"));
  }
}

void TestSseHeartbeatShutdown() {
  // Quick completion and exceptions can request stop while the heartbeat
  // thread is entering its wait. Cleanup must not wait for this deadline:
  // Send() has a three-second socket timeout.
  RunningServer server({.sse_heartbeat_interval = std::chrono::seconds(30)});
  std::vector<std::jthread> clients;
  for (int client = 0; client < 8; ++client) {
    clients.emplace_back([&] {
      for (int request = 0; request < 16; ++request) {
        const bool fail = request % 2 != 0;
        const auto response = server.Post("/sse-finish", fail ? "fail" : "");
        ExpectStatus(response, 200);
        assert(response.find("data: first\n\n") != std::string::npos);
        assert(response.find(": ping") == std::string::npos);
        assert(response.ends_with("0\r\n\r\n") == !fail);
        assert((response.find("data: [DONE]\n\n") != std::string::npos) ==
               !fail);
      }
    });
  }
}

}  // namespace

void TestRawCompletionCachePrompt() {
  RunningServer server;
  for (const auto* path : {"/v1/completions", "/completion"}) {
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_prompt":false})"), 200);
    assert(!server.backend->last_cache_prompt);
    ExpectStatus(server.Post(path, R"({"prompt":"hello"})"), 200);
    assert(server.backend->last_cache_prompt);
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_prompt":false})"), 200);
    ExpectStatus(server.Post(path, R"({"prompt":"hello","cache_prompt":true})"),
                 200);
    assert(server.backend->last_cache_prompt);
    // As in llama-server, null keeps the default.
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_prompt":false})"), 200);
    ExpectStatus(server.Post(path, R"({"prompt":"hello","cache_prompt":null})"),
                 200);
    assert(server.backend->last_cache_prompt);
    const auto before = server.backend->calls.load();
    for (const auto* value : {"\"false\"", "0"}) {
      const auto rejected = server.Post(
          path,
          std::string(R"({"prompt":"hello","cache_prompt":)") + value + "}");
      ExpectStatus(rejected, 400);
      assert(rejected.find("'cache_prompt' must be a boolean") !=
             std::string::npos);
    }
    assert(server.backend->calls == before);
  }
}

void TestResponsesLogprobsOptions() {
  RunningServer server;
  for (const bool stream : {false, true}) {
    for (const auto* count : {"null", "0", "3", "20"}) {
      const auto response = server.Post(
          "/v1/responses",
          std::string(
              R"({"input":"hello","include":["message.output_text.logprobs"],"top_logprobs":)") +
              count + R"(,"stream":)" + (stream ? "true}" : "false}"));
      ExpectStatus(response, 200);
      const auto requested =
          std::string_view(count) == "null" ? 0 : std::stoi(count);
      assert(server.backend->LastCall().sampling.logprobs == requested);
      assert(response.find(R"("token":"ok")") != std::string::npos);
      assert(response.find(R"("logprob":-3)") != std::string::npos);
      assert(response.find(R"("bytes":[111,107])") != std::string::npos);
    }
  }
  for (const auto* options :
       {R"("top_logprobs":-1)", R"("top_logprobs":21)", R"("top_logprobs":1.5)",
        R"("top_logprobs":true)", R"("top_logprobs":"3")", R"("include":[1])",
        R"("include":"message.output_text.logprobs")", R"("logprobs":true)"}) {
    const auto before = server.backend->calls.load();
    ExpectStatus(
        server.Post("/v1/responses",
                    std::string(R"({"input":"hello",)") + options + "}"),
        400);
    assert(server.backend->calls == before);
  }
  for (const auto* options :
       {R"("include":null)", R"("include":[])", R"("top_logprobs":3)",
        R"("include":["reasoning.encrypted_content"] )"}) {
    ExpectStatus(
        server.Post("/v1/responses",
                    std::string(R"({"input":"hello",)") + options + "}"),
        200);
    assert(!server.backend->LastCall().sampling.logprobs);
  }
}

void TestRawCompletionLogprobs() {
  RunningServer server;
  for (const bool stream : {false, true}) {
    for (const int count : {0, 1, 20}) {
      const auto response = server.Post(
          "/v1/completions", std::string(R"({"prompt":"hello","logprobs":)") +
                                 std::to_string(count) + R"(,"stream":)" +
                                 (stream ? "true}" : "false}"));
      ExpectStatus(response, 200);
      assert(response.find(R"("tokens":["ok"])") != std::string::npos);
      assert(response.find(R"("token_logprobs":[-3])") != std::string::npos);
      assert(response.find(R"("text_offset":[0])") != std::string::npos);
      assert(response.find(
                 count ? R"("top_logprobs":[{"ok":-3,"alternative":-0.5}])"
                       : R"("top_logprobs":[{"ok":-3}])") != std::string::npos);
    }
  }
  for (const auto* value : {"true", "false", "-1", "21", "1.5", "\"1\""}) {
    const auto before = server.backend->calls.load();
    ExpectStatus(server.Post("/v1/completions",
                             std::string(R"({"prompt":"hello","logprobs":)") +
                                 value + "}"),
                 400);
    assert(server.backend->calls == before);
  }
  ExpectStatus(
      server.Post("/v1/completions", R"({"prompt":"hello","logprobs":null})"),
      200);
}

// The applied cache_persist is echoed at the top level of every final
// response object, and of the finishing and usage stream chunks, never of a
// content delta.
void TestCachePersistEcho() {
  RunningServer server;
  const auto payload = [](const std::string& response) {
    return response.find("Transfer-Encoding: chunked") != std::string::npos
               ? ChunkedBody(response)
               : response.substr(response.find("\r\n\r\n") + 4);
  };
  // The JSON of each `data:` line except [DONE], in order.
  const auto events = [&](const std::string& response) {
    std::vector<gufo::json::Value> result;
    const auto body = payload(response);
    for (std::size_t at = body.find("data: "); at != std::string::npos;
         at = body.find("data: ", at + 6)) {
      const auto end = body.find('\n', at);
      const auto data = body.substr(at + 6, end - at - 6);
      if (data != "[DONE]")
        result.push_back(gufo::json::parse(data));
    }
    return result;
  };
  const auto echoed = [](const gufo::json::Value& value) {
    const auto* field = value.find("cache_persist");
    return field != nullptr && field->is_bool()
               ? std::optional<bool>(field->as_bool())
               : std::nullopt;
  };
  const std::string chat =
      R"("model":"test","messages":[{"role":"user","content":"hello"}])";
  for (const std::optional<bool> persist :
       {std::optional<bool>(), std::optional<bool>(false),
        std::optional<bool>(true)}) {
    const bool expected = persist.value_or(true);
    const std::string field = persist ? std::string(R"(,"cache_persist":)") +
                                            (*persist ? "true" : "false")
                                      : std::string();
    const auto plain =
        server.Post("/v1/chat/completions", "{" + chat + field + "}");
    ExpectStatus(plain, 200);
    assert(echoed(gufo::json::parse(payload(plain))) == expected);

    const auto streamed = events(server.Post(
        "/v1/chat/completions",
        "{" + chat + field +
            R"(,"stream":true,"stream_options":{"include_usage":true}})"));
    assert(streamed.size() >= 3);
    for (std::size_t i = 0; i + 2 < streamed.size(); ++i)
      assert(!echoed(streamed[i]).has_value());
    assert(echoed(streamed[streamed.size() - 2]) == expected);
    assert(echoed(streamed.back()) == expected);
    assert(streamed.back().find("usage") != nullptr);

    const auto response =
        server.Post("/v1/responses", R"({"input":"hello")" + field + "}");
    ExpectStatus(response, 200);
    assert(echoed(gufo::json::parse(payload(response))) == expected);
    const auto lifecycle = events(server.Post(
        "/v1/responses", R"({"input":"hello","stream":true)" + field + "}"));
    assert(!lifecycle.empty() &&
           lifecycle.back().member_str("type") == "response.completed");
    assert(echoed(*lifecycle.back().find("response")) == expected);
    assert(!echoed(*lifecycle.front().find("response")).has_value());

    for (const auto* path : {"/v1/completions", "/completion"}) {
      const auto completion =
          server.Post(path, R"({"prompt":"hello")" + field + "}");
      ExpectStatus(completion, 200);
      assert(echoed(gufo::json::parse(payload(completion))) == expected);
    }
    const auto chunks = events(server.Post(
        "/v1/completions",
        R"({"prompt":"hello","stream":true,"stream_options":{"include_usage":true})" +
            field + "}"));
    assert(chunks.size() >= 3);
    for (std::size_t i = 0; i + 2 < chunks.size(); ++i)
      assert(!echoed(chunks[i]).has_value());
    assert(echoed(chunks[chunks.size() - 2]) == expected);
    assert(echoed(chunks.back()) == expected);
  }
}

void TestRawCompletionCachePersist() {
  RunningServer server;
  for (const auto* path : {"/v1/completions", "/completion"}) {
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_persist":false})"), 200);
    assert(!server.backend->last_cache_persist);
    assert(server.backend->last_cache_prompt);
    ExpectStatus(server.Post(path, R"({"prompt":"hello"})"), 200);
    assert(server.backend->last_cache_persist);
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_persist":false})"), 200);
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_persist":null})"), 200);
    assert(server.backend->last_cache_persist);
    const auto before = server.backend->calls.load();
    for (const auto* value : {"\"false\"", "0"}) {
      const auto rejected = server.Post(
          path,
          std::string(R"({"prompt":"hello","cache_persist":)") + value + "}");
      ExpectStatus(rejected, 400);
      assert(rejected.find("'cache_persist' must be a boolean") !=
             std::string::npos);
    }
    assert(server.backend->calls == before);
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_capture":false})"), 200);
    assert(!server.backend->last_cache_capture);
    assert(server.backend->last_cache_prompt);
    assert(server.backend->last_cache_persist);
    ExpectStatus(server.Post(path, R"({"prompt":"hello"})"), 200);
    assert(server.backend->last_cache_capture);
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_capture":false})"), 200);
    ExpectStatus(
        server.Post(path, R"({"prompt":"hello","cache_capture":null})"), 200);
    assert(server.backend->last_cache_capture);
    const auto before_capture = server.backend->calls.load();
    for (const auto* value : {"\"false\"", "0"}) {
      const auto rejected = server.Post(
          path,
          std::string(R"({"prompt":"hello","cache_capture":)") + value + "}");
      ExpectStatus(rejected, 400);
      assert(rejected.find("'cache_capture' must be a boolean") !=
             std::string::npos);
    }
    assert(server.backend->calls == before_capture);
  }
}

void TestRawCompletionPromptProgress() {
  RunningServer server;
  server.backend->progress = {
      {.total = 4, .cache = 1, .processed = 4, .time_ms = 2}};
  const auto response =
      server.Post("/v1/completions",
                  R"({"prompt":"hello","stream":true,"return_progress":true})");
  ExpectStatus(response, 200);
  const auto progress = response.find(
      R"("choices":[{"text":"","index":0,"logprobs":null,"finish_reason":null}],)"
      R"("prompt_progress":{"total":4,"cache":1,"processed":4,"time_ms":2}})");
  assert(progress != std::string::npos);
  assert(progress < response.find(R"("text":"ok")"));

  const auto plain =
      server.Post("/v1/completions", R"({"prompt":"hello","stream":true})");
  ExpectStatus(plain, 200);
  assert(plain.find("prompt_progress") == std::string::npos);
  const auto null_progress =
      server.Post("/v1/completions",
                  R"({"prompt":"hello","stream":true,"return_progress":null})");
  ExpectStatus(null_progress, 200);
  assert(null_progress.find("prompt_progress") == std::string::npos);
  const auto buffered = server.Post(
      "/v1/completions", R"({"prompt":"hello","return_progress":true})");
  ExpectStatus(buffered, 200);
  assert(buffered.find("prompt_progress") == std::string::npos);
  ExpectStatus(server.Post("/v1/completions",
                           R"({"prompt":"hello","return_progress":1})"),
               400);
}

// A server with only an embedding service and no text backend answers
// /v1/embeddings, lists the model, and reports readiness.
std::shared_ptr<gufo::server::EmbeddingService> MakeEmbeddingService(
    bool ready) {
  using gufo::server::EmbeddingBatch;
  using gufo::server::EmbeddingServiceOptions;
  using gufo::server::EmbeddingStatus;
  return std::make_shared<gufo::server::EmbeddingService>(
      EmbeddingServiceOptions{
          .model_root = "/nonexistent/embeddinggemma",
          .validate_model = !ready,  // Validation fails without a checkpoint.
          .model_id = "embedding-test",
          .model_aliases = {"embedding-alias"},
          .prompts = {},
          .default_prompt_name = {},
          .runner =
              [](const std::vector<gufo::server::EmbeddingInput>& texts,
                 const gufo::server::EmbeddingRequestOptions&,
                 EmbeddingBatch* batch, std::string*) {
                for (const auto& text : texts) {
                  batch->embeddings.push_back({1.0F, 0.0F});
                  std::size_t count = 2;
                  for (const auto& part : text.content)
                    count += part.value.size();
                  batch->token_counts.push_back(count);
                }
                return EmbeddingStatus::kOk;
              },
      });
}

std::string EmbeddingPost(int port, std::string_view body,
                          std::string_view extra_headers = {},
                          std::string_view path = "/v1/embeddings") {
  return SendParts("127.0.0.1", port,
                   {"POST " + std::string(path) + " HTTP/1.1\r\n" +
                    std::string(extra_headers) +
                    "Content-Length: " + std::to_string(body.size()) +
                    "\r\n\r\n" + std::string(body)});
}

// A server with only an experimental media service lists the model with its
// capability and routes, reports readiness, and answers the media routes
// before the MiniMax H3 video routes, which stay unconfigured.
class UpscaleRunner final
    : public gufo::ext::experimental::FramePostprocessRunner {
public:
  gufo::ext::experimental::FramePostprocessCapabilities Capabilities()
      const override {
    return {.upscale_factors = {2},
            .interpolate = false,
            .max_interpolation_times = 0,
            .max_input_width = 0,
            .max_input_height = 0,
            .request_options = {}};
  }
};

// Writes a known object so a socket test can check a streamed download.
class PromptObjectRunner final
    : public gufo::ext::experimental::ObjectGenerationRunner {
public:
  bool Generate(const gufo::ext::experimental::ObjectGenerationRequest& request,
                const gufo::ext::CancellationCheck&,
                const gufo::ext::experimental::MediaProgress&,
                gufo::ext::experimental::ObjectGenerationResult* result,
                std::string*) override {
    // Over one streamed chunk, so the download spans several writes.
    const std::string bytes =
        "glTF" + request.prompt + std::string(std::size_t{3} << 19, 'x');
    result->data.assign(bytes.begin(), bytes.end());
    return true;
  }
  gufo::ext::experimental::ObjectGenerationCapabilities Capabilities()
      const override {
    return {.prompt = gufo::ext::experimental::MediaSupport::kRequired,
            .image = gufo::ext::experimental::MediaSupport::kUnsupported,
            .seed = false,
            .steps = false,
            .guidance = false,
            .formats = {"glb"},
            .request_options = {}};
  }
};

void TestMediaService() {
  const auto root =
      std::filesystem::temp_directory_path() / "gufo-http-server-media-test";
  std::filesystem::remove_all(root);
  {
    auto service = std::make_shared<gufo::server::MediaService>(
        std::make_unique<UpscaleRunner>(),
        gufo::server::MediaServiceOptions{.storage_root = root,
                                          .model_id = "upscaler"});
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr, {},
                      nullptr, nullptr, nullptr, nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    const int port = server.port();
    const auto models =
        SendParts("127.0.0.1", port, {"GET /v1/models HTTP/1.1\r\n\r\n"});
    ExpectStatus(models, 200);
    assert(models.find("\"id\":\"upscaler\"") != std::string::npos);
    assert(models.find("\"capability\":\"frame_postprocess\"") !=
           std::string::npos);
    assert(models.find("\"/v1/images/upscale\"") != std::string::npos);
    const auto ready =
        SendParts("127.0.0.1", port, {"GET /ready HTTP/1.1\r\n\r\n"});
    ExpectStatus(ready, 200);
    assert(ready.find("\"model\":\"upscaler\"") != std::string::npos);
    const auto upscale = EmbeddingPost(
        port, "{}", "Content-Type: application/json\r\n", "/v1/videos/upscale");
    ExpectStatus(upscale, 400);
    assert(upscale.find("\"param\":\"video\"") != std::string::npos);
    const auto music = EmbeddingPost(
        port, "{}", "Content-Type: application/json\r\n", "/v1/audio/music");
    ExpectStatus(music, 503);
    const auto videos =
        SendParts("127.0.0.1", port, {"GET /v1/videos/x HTTP/1.1\r\n\r\n"});
    ExpectStatus(videos, 503);
    assert(videos.find("video_service_unavailable") != std::string::npos);
    server.stop();
  }
  {
    // A finished job's content streams through the socket whole.
    auto service = std::make_shared<gufo::server::MediaService>(
        std::make_unique<PromptObjectRunner>(),
        gufo::server::MediaServiceOptions{.storage_root = root,
                                          .model_id = "objects"});
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr, {},
                      nullptr, nullptr, nullptr, nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    const auto response =
        EmbeddingPost(server.port(), R"({"prompt":"chair"})",
                      "Content-Type: application/json\r\nPrefer: wait\r\n",
                      "/v1/3d/generations");
    ExpectStatus(response, 200);
    assert(response.find("model/gltf-binary") != std::string::npos);
    assert(response.find("Preference-Applied: wait") != std::string::npos);
    const auto body_start = response.find("glTFchair");
    assert(body_start != std::string::npos);
    std::size_t xs = 0;
    for (std::size_t i = body_start; i < response.size(); ++i)
      xs += response[i] == 'x' ? 1 : 0;
    assert(xs == (std::size_t{3} << 19));
    server.stop();
  }
  std::filesystem::remove_all(root);
}

void TestDecisionService() {
  auto service = std::make_shared<gufo::server::DecisionService>();
  service->model_id = "d1-test";
  service->model_aliases = {"d1-alias"};
  service->multimodal = true;
  int calls = 0;
  service->decide = [&](const gufo::json::Value& request) {
    ++calls;
    if (!request.contains("questions"))
      throw std::invalid_argument("questions required");
    return gufo::json::parse(
        R"({"answers":{"refund":{"type":"noul","noul":0.9}},"usage":{"input_tokens":38,"output_tokens":0}})");
  };
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                    gufo::server::HttpServerOptions{}, nullptr, nullptr,
                    service);
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&] { server.run(false); });
  const int port = server.port();
  const auto post = [&](std::string_view body) {
    return EmbeddingPost(port, body, {}, "/v1/systemone");
  };
  ExpectStatus(post("{"), 400);
  ExpectStatus(post("{}"), 400);
  ExpectStatus(post(R"({"model":"other","questions":{}})"), 404);
  assert(calls == 1);
  const auto answer = post(R"({"model":"d1-test","questions":{"refund":{}}})");
  ExpectStatus(answer, 200);
  assert(answer.find("\"noul\":0.9") != std::string::npos);
  assert(answer.find("\"output_tokens\":0") != std::string::npos);
  assert(answer.find("\"model\":\"d1-test\"") != std::string::npos);
  // A repeated --served-model-name alias answers and keeps the primary ID
  // in the response (#957).
  const auto aliased =
      post(R"({"model":"d1-alias","questions":{"refund":{}}})");
  ExpectStatus(aliased, 200);
  assert(aliased.find("\"model\":\"d1-test\"") != std::string::npos);
  for (const auto* path : {"/ready", "/v1/models"}) {
    const auto reply = SendParts(
        "127.0.0.1", port, {"GET " + std::string(path) + " HTTP/1.1\r\n\r\n"});
    ExpectStatus(reply, 200);
    assert(reply.find("d1-test") != std::string::npos);
  }
  server.stop();
}

// A server with only a rerank service and no text backend answers the three
// rerank routes, lists the model, and reports readiness. With a text backend
// but no rerank service, the llama-server stubs keep answering.
gufo::server::RerankServiceOptions::Runner SizeScoringRunner() {
  return [](const gufo::server::RerankInput&,
            std::span<const gufo::server::RerankInput> documents,
            const gufo::server::RerankRequestOptions&,
            const std::function<bool()>&, gufo::server::RerankScores* out,
            std::string*) {
    for (const auto& document : documents) {
      const std::size_t size = document.content.front().value.size();
      out->scores.push_back(static_cast<float>(size));
      out->token_counts.push_back(size + 2);
    }
    return gufo::server::RerankStatus::kOk;
  };
}

std::shared_ptr<gufo::server::RerankService> MakeRerankService(bool ready) {
  return std::make_shared<gufo::server::RerankService>(
      gufo::server::RerankServiceOptions{
          .model_root = "/nonexistent/reranker",
          .validate_model = !ready,  // Validation fails without a checkpoint.
          .model_id = "rerank-test",
          .model_aliases = {"rerank-alias"},
          .runner = SizeScoringRunner(),
      });
}

void TestRerankService() {
  const std::string request =
      R"({"model":"rerank-test","query":"q","documents":["a","abc"]})";
  const std::string ranked =
      R"("results":[{"index":1,"relevance_score":3},{"index":0,"relevance_score":1}])";
  {
    auto service = MakeRerankService(true);
    assert(service->ready());
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                      gufo::server::HttpServerOptions{}, nullptr, nullptr,
                      nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    const int port = server.port();
    for (const char* path : {"/v1/rerank", "/v1/reranking", "/rerank",
                             "/reranking", "/v2/rerank"}) {
      const auto response = EmbeddingPost(port, request, {}, path);
      ExpectStatus(response, 200);
      assert(response.find(ranked) != std::string::npos);
      assert(response.find("\"model\":\"rerank-test\"") != std::string::npos);
      assert(response.find("\"prompt_tokens\":8") != std::string::npos);
    }
    const auto tei = EmbeddingPost(
        port, R"({"query":"q","texts":["a","abc"],"return_text":true})", {},
        "/rerank");
    ExpectStatus(tei, 200);
    assert(tei.find("\r\n\r\n[{\"index\":1,\"score\":3,\"text\":\"abc\"},"
                    "{\"index\":0,\"score\":1,\"text\":\"a\"}]") !=
           std::string::npos);
    // An empty name selects the loaded model, as in llama-server.
    const auto empty_model =
        EmbeddingPost(port, R"({"model":"","query":"q","documents":["a"]})", {},
                      "/v1/rerank");
    ExpectStatus(empty_model, 200);
    assert(empty_model.find("\"model\":\"rerank-test\"") != std::string::npos);
    const auto missing_model = EmbeddingPost(
        port, R"({"model":"other","query":"q","documents":["a"]})", {},
        "/v1/rerank");
    ExpectStatus(missing_model, 404);
    assert(missing_model.find("\"code\":\"model_not_found\"") !=
           std::string::npos);
    ExpectStatus(
        EmbeddingPost(
            port, R"({"model":"rerank-alias","query":"q","documents":["a"]})",
            {}, "/v1/rerank"),
        200);
    ExpectStatus(EmbeddingPost(port, R"({"query":"q"})", {}, "/v1/rerank"),
                 400);
    ExpectStatus(
        SendParts("127.0.0.1", port, {"GET /v1/rerank HTTP/1.1\r\n\r\n"}), 405);
    const auto models =
        SendParts("127.0.0.1", port, {"GET /v1/models HTTP/1.1\r\n\r\n"});
    ExpectStatus(models, 200);
    assert(models.find("\"id\":\"rerank-test\"") != std::string::npos);
    assert(models.find("\"id\":\"rerank-alias\"") != std::string::npos);
    assert(models.find("\"capability\":\"rerank\"") != std::string::npos);
    const auto ready =
        SendParts("127.0.0.1", port, {"GET /ready HTTP/1.1\r\n\r\n"});
    ExpectStatus(ready, 200);
    assert(ready.find("\"model\":\"rerank-test\"") != std::string::npos);
    const auto metrics =
        SendParts("127.0.0.1", port, {"GET /metrics HTTP/1.1\r\n\r\n"});
    ExpectStatus(metrics, 200);
    assert(metrics.find("gufo_rerank_requests_total{status=\"ok\"}") !=
           std::string::npos);
    // Routes of other modalities stay absent.
    ExpectStatus(SendParts("127.0.0.1", port,
                           {"POST /v1/chat/completions HTTP/1.1\r\n"
                            "Content-Length: 2\r\n\r\n{}"}),
                 404);
    server.stop();
  }
  {
    // A text backend beside the service: the service answers, not the stubs.
    HttpServer server("127.0.0.1", 0, std::make_shared<FakeBackend>(), nullptr,
                      nullptr, nullptr, gufo::server::HttpServerOptions{},
                      nullptr, nullptr, nullptr, MakeRerankService(true));
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    for (const char* path : {"/v1/rerank", "/v1/reranking", "/rerank",
                             "/reranking", "/v2/rerank"}) {
      const auto response = EmbeddingPost(server.port(), request, {}, path);
      ExpectStatus(response, 200);
      assert(response.find(ranked) != std::string::npos);
    }
    server.stop();
  }
  {
    // A service that failed to start is not ready and answers 503.
    auto service = MakeRerankService(false);
    assert(!service->ready());
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr, {},
                      nullptr, nullptr, nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    const int port = server.port();
    const auto response = EmbeddingPost(port, request, {}, "/v1/rerank");
    ExpectStatus(response, 503);
    assert(response.find("\"code\":\"rerank_service_unavailable\"") !=
           std::string::npos);
    ExpectStatus(SendParts("127.0.0.1", port, {"GET /ready HTTP/1.1\r\n\r\n"}),
                 503);
    const auto models =
        SendParts("127.0.0.1", port, {"GET /v1/models HTTP/1.1\r\n\r\n"});
    assert(models.find("rerank-test") == std::string::npos);
    server.stop();
  }
  {
    // Without a rerank service, a server with no text backend does not serve
    // the routes, and one with a backend keeps its llama-server stubs.
    HttpServer server("127.0.0.1", 0, nullptr);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    for (const char* path :
         {"/v1/rerank", "/v1/reranking", "/rerank", "/reranking", "/v2/rerank"})
      ExpectStatus(EmbeddingPost(server.port(), request, {}, path), 404);
    server.stop();
  }
  {
    RunningServer text;
    for (const char* path : {"/v1/rerank", "/v1/reranking", "/rerank",
                             "/reranking", "/v2/rerank"}) {
      const auto response = text.Post(path, request);
      ExpectStatus(response, 501);
      assert(response.find("\"code\":\"not_implemented\"") !=
             std::string::npos);
    }
  }
  {
    // A lost device answers 503, runs the shutdown hook once, and fails the
    // health probe from then on.
    auto service = std::make_shared<gufo::server::RerankService>(
        gufo::server::RerankServiceOptions{
            .model_root = "/nonexistent/reranker",
            .validate_model = false,
            .model_id = "rerank-test",
            .runner =
                [](const gufo::server::RerankInput&,
                   std::span<const gufo::server::RerankInput>,
                   const gufo::server::RerankRequestOptions&,
                   const std::function<bool()>&, gufo::server::RerankScores*,
                   std::string*) {
                  return gufo::server::RerankStatus::kDeviceLost;
                },
        });
    std::atomic<int> hook_calls{0};
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                      {.on_device_lost = [&] { ++hook_calls; }}, nullptr,
                      nullptr, nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    const int port = server.port();
    ExpectStatus(SendParts("127.0.0.1", port, {"GET /health HTTP/1.1\r\n\r\n"}),
                 200);
    const auto lost = EmbeddingPost(port, request, {}, "/v1/rerank");
    ExpectStatus(lost, 503);
    assert(lost.find("\"code\":\"device_lost\"") != std::string::npos);
    assert(hook_calls.load() == 1);
    ExpectStatus(SendParts("127.0.0.1", port, {"GET /health HTTP/1.1\r\n\r\n"}),
                 503);
    ExpectStatus(EmbeddingPost(port, request, {}, "/rerank"), 503);
    assert(hook_calls.load() == 1);
    server.stop();
  }
}

void TestEmbeddingService() {
  const std::string request = R"({"model":"embedding-test","input":"hi"})";
  {
    auto service = MakeEmbeddingService(true);
    assert(service->ready());
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                      gufo::server::HttpServerOptions{}, nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::binary_semaphore finished{0};
    std::jthread worker([&] {
      server.run(false);
      finished.release();
    });
    const int port = server.port();
    const auto response = EmbeddingPost(port, request);
    ExpectStatus(response, 200);
    assert(response.find("\"object\":\"list\"") != std::string::npos);
    assert(response.find("\"embedding\":[1,0]") != std::string::npos);
    assert(response.find("\"prompt_tokens\":4") != std::string::npos);
    assert(response.find("\"model\":\"embedding-test\"") != std::string::npos);
    // llama.cpp's native route shares the service (#764).
    const std::string native_request =
        R"({"model":"embedding-test","content":[{"prompt_string":"hi"}]})";
    const auto native = EmbeddingPost(port, native_request, {}, "/embeddings");
    ExpectStatus(native, 200);
    assert(native.find("\r\n\r\n[{\"index\":0,\"embedding\":[[1,0]]}]") !=
           std::string::npos);
    const auto empty_model =
        EmbeddingPost(port, R"({"model":"","input":"hi"})");
    ExpectStatus(empty_model, 200);
    assert(empty_model.find("\"model\":\"embedding-test\"") !=
           std::string::npos);
    const auto missing_model =
        EmbeddingPost(port, R"({"model":"other","input":"hi"})");
    ExpectStatus(missing_model, 404);
    assert(missing_model.find("\"code\":\"model_not_found\"") !=
           std::string::npos);
    // A repeated --served-model-name alias reaches the service and is listed
    // beside the primary ID (#957).
    const auto aliased =
        EmbeddingPost(port, R"({"model":"embedding-alias","input":"hi"})");
    ExpectStatus(aliased, 200);
    const auto models =
        SendParts("127.0.0.1", port, {"GET /v1/models HTTP/1.1\r\n\r\n"});
    ExpectStatus(models, 200);
    assert(models.find("\"id\":\"embedding-test\"") != std::string::npos);
    assert(models.find("\"id\":\"embedding-alias\"") != std::string::npos);
    assert(models.find("\"capability\":\"embedding\"") != std::string::npos);
    const auto ready =
        SendParts("127.0.0.1", port, {"GET /ready HTTP/1.1\r\n\r\n"});
    ExpectStatus(ready, 200);
    assert(ready.find("\"model\":\"embedding-test\"") != std::string::npos);
    // Routes of other modalities stay absent.
    ExpectStatus(SendParts("127.0.0.1", port,
                           {"POST /v1/chat/completions HTTP/1.1\r\n"
                            "Content-Length: 2\r\n\r\n{}"}),
                 404);
    server.stop();
    worker.join();
  }
  {
    // A service that failed to start is not ready and answers 503.
    auto service = MakeEmbeddingService(false);
    assert(!service->ready());
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr, {},
                      nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    const int port = server.port();
    const auto response = EmbeddingPost(port, request);
    ExpectStatus(response, 503);
    assert(response.find("\"code\":\"embedding_service_unavailable\"") !=
           std::string::npos);
    ExpectStatus(SendParts("127.0.0.1", port, {"GET /ready HTTP/1.1\r\n\r\n"}),
                 503);
    const auto models =
        SendParts("127.0.0.1", port, {"GET /v1/models HTTP/1.1\r\n\r\n"});
    assert(models.find("embedding-test") == std::string::npos);
    server.stop();
    worker.join();
  }
  {
    // Without an embedding service, a server with no text backend does not
    // serve the route, and one with a backend keeps its stub.
    HttpServer server("127.0.0.1", 0, nullptr);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    ExpectStatus(EmbeddingPost(server.port(), request), 404);
    ExpectStatus(EmbeddingPost(server.port(), request, {}, "/embeddings"), 404);
    server.stop();
    worker.join();
  }
  {
    RunningServer text;
    const auto response = text.Post("/v1/embeddings", R"({"input":"hi"})");
    assert(!response.starts_with("HTTP/1.1 200 "));
    assert(response.find("embedding_service_unavailable") == std::string::npos);
  }
  {
    // A lost device answers 503, runs the shutdown hook once, and fails the
    // health probe from then on.
    auto service = std::make_shared<gufo::server::EmbeddingService>(
        gufo::server::EmbeddingServiceOptions{
            .model_root = "/nonexistent/embeddinggemma",
            .validate_model = false,
            .model_id = "embedding-test",
            .prompts = {},
            .default_prompt_name = {},
            .runner =
                [](const std::vector<gufo::server::EmbeddingInput>&,
                   const gufo::server::EmbeddingRequestOptions&,
                   gufo::server::EmbeddingBatch*, std::string*) {
                  return gufo::server::EmbeddingStatus::kDeviceLost;
                },
        });
    std::atomic<int> hook_calls{0};
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                      {.on_device_lost = [&] { ++hook_calls; }}, nullptr,
                      service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    const int port = server.port();
    ExpectStatus(SendParts("127.0.0.1", port, {"GET /health HTTP/1.1\r\n\r\n"}),
                 200);
    const auto lost = EmbeddingPost(port, request);
    ExpectStatus(lost, 503);
    assert(lost.find("\"code\":\"device_lost\"") != std::string::npos);
    assert(hook_calls.load() == 1);
    ExpectStatus(SendParts("127.0.0.1", port, {"GET /health HTTP/1.1\r\n\r\n"}),
                 503);
    ExpectStatus(EmbeddingPost(port, request), 503);
    assert(hook_calls.load() == 1);
    server.stop();
    worker.join();
  }
  {
    // With both configured, the service answers instead of the text stub.
    auto service = MakeEmbeddingService(true);
    auto backend = std::make_shared<FakeBackend>();
    HttpServer server("127.0.0.1", 0, backend, nullptr, nullptr, nullptr, {},
                      nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    ExpectStatus(EmbeddingPost(server.port(), request), 200);
    server.stop();
    worker.join();
  }
}

int main() {
  // The log assertions below match "[LEVEL] [component]" text written to a
  // redirected stderr sink, so the real stderr's TTY state must not add ANSI
  // tint around the level tag.
  gufo::platform::SetEnv("NO_COLOR", "1");
  TestRequestLogging();
  TestContentTrace();
  TestQuietTiersSuppressLifecycle();
  TestLogLevelFilter();
  TestLogLevelNames();
  TestInvalidBindSettings();
  TestListenAddresses();
  TestForwardedClient();
  TestForwardedClientPerRequest();
  TestLoadingResponder();
  TestQueryParameters();
  TestCorsPreflight();
  TestCorsOriginPolicy();
  TestFramingAndMetrics();
  TestExpectContinue();
  TestImageBudgetFollowsBodyLimit();
  TestFallbackBackendMetrics();
  TestLlamaProps();
  TestApplyTemplate();
  TestLlamaTokenize();
  TestOpenAiInputTokens();
  TestLlamaSlotsAndMetrics();
  TestCompatibilityRequests();
  TestTextOnlyBackendRefusesImagesBeforeReading();
  TestImageUrlsRefuseLoopback();
  TestResponsesToolImages();
  TestModelInputModalities();
  TestServedModelNames();
  TestRawCompletionStreaming();
  TestGenerationFailureLogsCause();
  TestPromptMemoryRefusalDetails();
  TestDeviceLoss();
  TestDeviceLossWhileWriterBlocked();
  TestRawCompletionLogprobs();
  TestResponsesLogprobsOptions();
  TestRawCompletionPromptProgress();
  TestRawCompletionCachePrompt();
  TestRawCompletionCachePersist();
  TestCachePersistEcho();
  TestCompatibilityStopSequences();
  TestCompatibilityThinkingDefaults();
  TestResponseSamplingDefaults();
  TestCompatibilityUtf8();
  TestPeerDisconnect();
  TestConnectionLimitIgnoresClosingConnections();
  TestHealthAnswersWhileAllLanesAreHeld();
  TestSaturatedHealthAnswerMatchesIdle();
  TestSaturatedLivenessMatchesTheAliasListAndReplyCap();
  TestKeepAlive();
  TestKeepAliveParkedConnectionYieldsSlot();
  TestKeepAliveIdleTimeoutCloses();
  TestKeepAliveClosesUnterminatedStream();
  TestKeepAlivePipelinedConnectionCounts();
  TestKeepAliveStreamingConnectionCounts();
  TestKeepAliveIdleTimeoutSparesFirstRequest();
  TestKeepAliveCloseDecisions();
  TestKeepAliveRequestLimit();
  TestStreamingFraming();
  TestSseHeartbeat();
  TestSseHeartbeatShutdown();
  TestDeferredStreamHeaders();
  TestAdmittedStreamHeaders();
  TestEmbeddingService();
  TestRerankService();
  TestMediaService();
  TestDecisionService();
  std::cout << "HTTP transport checks passed.\n";
}
