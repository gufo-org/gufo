#include "tests/serving/api/http_server_test_helpers.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("TestRequestLogging") {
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

// `--trace` keeps what a text request carried in and out under the id the
// logs name. Polls and other routes stay out.
TEST_CASE("TestContentTrace") {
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
    server.backend->token_ids = {1};
    ExpectStatus(post("/tokenize", R"({"content":"untraced-body"})"), 200);
    ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
  }
  Trace::Close();

  {
    // Owner read/write only: mode 0600 and our uid on POSIX; Windows has no
    // mode bits, and OwnerOnly reports its inherited ACLs as acceptable.
    gufo::platform::Directory directory;
    std::error_code error;
    assert(directory.Open(path.parent_path(), error));
    gufo::platform::FileInfo info{};
    assert(gufo::platform::StatAt(directory, path.filename().string(), false,
                                  &info, error));
    assert(info.regular);
    assert(gufo::platform::OwnerOnly(info, 0177, 0600));
  }
  std::vector<gufo::json::Value> records;
  {
    std::ifstream input(path);
    for (std::string line; std::getline(input, line);) {
      assert(line.find("untraced-body") == std::string::npos);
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
TEST_CASE("TestQuietTiersSuppressLifecycle") {
  const CapturedLogs warn = CaptureTraffic(LogLevel::kWarn);
  assert(warn.text.find("event=listening") == std::string::npos);
  assert(warn.text.find("event=received") == std::string::npos);
  assert(warn.text.find("path=/not-a-route status=404") != std::string::npos);

  const CapturedLogs error = CaptureTraffic(LogLevel::kError);
  assert(error.text.find("event=listening") == std::string::npos);
  assert(error.text.find("event=received") == std::string::npos);
  assert(error.text.find("path=/not-a-route status=404") == std::string::npos);
}

TEST_CASE("TestLogLevelFilter") {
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

TEST_CASE("TestLogLevelNames") {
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
TEST_CASE("TestCorsPreflight") {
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

TEST_CASE("TestFramingAndMetrics") {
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
    ExpectStatus(
        server.Send("POST /tokenize HTTP/1.1\r\n" + header + "\r\n\r\n"), 400);
  }
  ExpectStatus(server.Send("POST /tokenize\r\n\r\n"), 400);
  ExpectStatus(server.Send("POST /tokenize HTTP/1.1 extra\r\n\r\n"), 400);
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
      server.Send("POST /tokenize HTTP/1.1\r\nContent-Length: 4\r\n\r\nx",
                  true),
      400);
  // A refused request is answered like any other: a browser client can read
  // the error, and the log names it by request ID.
  const auto too_large =
      server.Send("POST /tokenize HTTP/1.1\r\nContent-Length: 8193\r\n\r\n");
  ExpectStatus(too_large, 413);
  assert(too_large.find("payload_too_large") != std::string::npos);
  assert(too_large.find("Access-Control-Allow-Origin: *") != std::string::npos);
  assert(!ResponseRequestId(too_large).empty());
  const std::string payload(5000, 'x');
  server.backend->token_ids = {1};
  const auto tokens =
      server.Send(TokenizeRequest(payload, "Content-Length: 5014\r\n"));
  ExpectStatus(tokens, 200);
  const auto reply = tokens.substr(tokens.find("\r\n\r\n") + 4);
  assert(lowercase_head(tokens).find(
             "\r\ncontent-length: " + std::to_string(reply.size()) + "\r\n") !=
         std::string::npos);
  assert(server.backend->tokenized_text == payload);
  // Chunked bodies, as aiohttp streams an upload from a generator (#1418),
  // are decoded and held to the same limit as Content-Length bodies.
  const auto chunked = server.Send(
      "POST /tokenize HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
      "9\r\n{\"content\r\nc;ext=1\r\n\":\"abcdefg\"}\r\n0\r\n\r\n");
  ExpectStatus(chunked, 200);
  assert(server.backend->tokenized_text == "abcdefg");
  const auto chunked_too_large = server.Send(
      "POST /tokenize HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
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
TEST_CASE("TestExpectContinue") {
  RunningServer server({.max_request_body_bytes = 8192});
  server.backend->token_ids = {1};
  for (const std::string expect :
       {"Expect: 100-continue", "expect: 100-Continue"}) {
    const net::Socket fd = server.Connect();
    const std::string head = "POST /tokenize HTTP/1.1\r\n" + expect +
                             "\r\nContent-Length: 19\r\n\r\n";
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
    server.backend->tokenized_text.clear();
    SendAll(fd, R"({"content":"hello"})");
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
    assert(server.backend->tokenized_text == "hello");
  }
  // An oversized body gets its final status instead of the interim one.
  ExpectStatus(server.Send("POST /tokenize HTTP/1.1\r\nExpect: 100-continue\r\n"
                           "Content-Length: 8193\r\n\r\n"),
               413);
}

// The images of a request share 3/4 of the body limit, at least 20 MiB
// (#1971): two 11 MiB images fit a 32 MiB body in every chat API.
TEST_CASE("TestImageBudgetFollowsBodyLimit") {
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

TEST_CASE("TestFallbackBackendMetrics") {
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
TEST_CASE("TestLlamaProps") {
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
  assert(!bare.contains("model_ftype"));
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
  server.backend->served_ftype = "Q5_K mixed";
  server.backend->served_build = "0.2.0 (abc1234)";
  server.backend->sessions.resize(2);
  server.backend->image_support = true;
  server.backend->defaults.max_tokens = 512;
  const auto full = props("/props");
  assert(full.member_str("model_path") == "/models/model-00001-of-00002.gguf");
  assert(full.member_str("model_ftype") == "Q5_K mixed");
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

TEST_CASE("TestApplyTemplate") {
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

TEST_CASE("TestLlamaTokenize") {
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

TEST_CASE("TestOpenAiInputTokens") {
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

TEST_CASE("TestLlamaSlotsAndMetrics") {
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

TEST_CASE("TestResponsesToolImages") {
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
TEST_CASE("TestTextOnlyBackendRefusesImagesBeforeReading") {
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
TEST_CASE("TestImageUrlsRefuseLoopback") {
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

// The log assertions match "[LEVEL] [component]" text written to a
// redirected stderr sink, so the real stderr's TTY state must not add ANSI
// tint around the level tag.
void PlainLogs() {
  gufo::platform::SetEnv("NO_COLOR", "1");
}
const gufo::test::Setup kPlainLogs(PlainLogs);

}  // namespace
