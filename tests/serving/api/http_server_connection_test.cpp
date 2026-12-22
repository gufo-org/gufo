#include "tests/serving/api/http_server_test_helpers.hpp"
#include "tests/support/doctest.hpp"

namespace {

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

TEST_CASE("TestLoadingResponder") {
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
  const net::Socket idle = ConnectTo("127.0.0.1", port);
  assert(idle != net::kInvalidSocket);
  auto started = std::chrono::steady_clock::now();
  ExpectLoading(SendParts("127.0.0.1", port, {"GET /health HTTP/1.1\r\n\r\n"}));
  assert(std::chrono::steady_clock::now() - started < std::chrono::seconds(2));
  const net::Socket idle_during_stop = ConnectTo("127.0.0.1", port);
  assert(idle_during_stop != net::kInvalidSocket);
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

TEST_CASE("TestCompatibilityUtf8") {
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

TEST_CASE("TestQueryParameters") {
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
std::string ReadFramedResponse(net::Socket fd, std::string& buffered) {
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
    const auto count = net::Receive(fd, buffer, sizeof(buffer));
    if (count <= 0) {
      std::string response = std::move(buffered);
      buffered.clear();
      return response;
    }
    buffered.append(buffer, static_cast<std::size_t>(count));
  }
}

std::string ReadFramedResponse(net::Socket fd) {
  std::string buffered;
  return ReadFramedResponse(fd, buffered);
}

TEST_CASE("TestConnectionLimitIgnoresClosingConnections") {
  CompletionGate gate;
  auto* previous_sink = std::clog.rdbuf(&gate);
  {
    RunningServer server({.max_connections = 2});
    const net::Socket idle = server.Connect();
    const net::Socket answered = server.Connect();

    // Both slots hold a connection the server is still reading from.
    const net::Socket refused = server.Connect();
    const auto refusal = ReadFramedResponse(refused);
    ExpectStatus(refusal, 503);
    assert(refusal.find("connection limit reached") != std::string::npos);
    net::CloseSocket(refused);

    const std::string request =
        "POST /echo HTTP/1.1\r\nContent-Length: 4\r\n\r\nping";
    assert(net::SendNoSignal(answered, request.data(), request.size()) ==
           static_cast<std::intptr_t>(request.size()));
    assert(ReadFramedResponse(answered).ends_with("ping"));
    // The response is complete but the server has not closed the connection:
    // its worker is parked writing the completion record.
    assert(gate.WaitUntilHeld());

    // A client that reads its response and reconnects at once must be served.
    const net::Socket next = server.Connect();
    const std::string health = "GET /health HTTP/1.1\r\n\r\n";
    assert(net::SendNoSignal(next, health.data(), health.size()) ==
           static_cast<std::intptr_t>(health.size()));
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
           static_cast<std::intptr_t>(in_flight.size()));
    held.push_back(socket);
  }
}

// A supervisor's liveness poll must not be refused because the request pool
// is full: a 503 on GET /health reads as "server down" and restarts a server
// that was serving correctly. Saturate every lane with an in-flight request,
// then show a business request is refused while /health still answers.
TEST_CASE("TestHealthAnswersWhileAllLanesAreHeld") {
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
TEST_CASE("TestSaturatedHealthAnswerMatchesIdle") {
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
TEST_CASE("TestSaturatedLivenessMatchesTheAliasListAndReplyCap") {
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

TEST_CASE("TestKeepAlive") {
  RunningServer server(
      {.keep_alive = true,
       .keep_alive_idle_timeout = std::chrono::milliseconds(200)});
  const net::Socket fd = server.Connect();
  const std::string health = "GET /health HTTP/1.1\r\n\r\n";
  // One read can carry several kept-alive responses, so keep the surplus
  // between reads instead of letting it go with the first response.
  std::string buffered;
  for (int request = 0; request < 2; ++request) {
    assert(net::SendNoSignal(fd, health.data(), health.size()) ==
           static_cast<std::intptr_t>(health.size()));
    const auto response = ReadFramedResponse(fd, buffered);
    ExpectStatus(response, 200);
    assert(response.find("Connection: keep-alive") != std::string::npos);
  }
  // A pipelined pair proves bytes after the first head are carried into the
  // next request instead of being dropped with the body.
  const std::string pair = health + health;
  assert(net::SendNoSignal(fd, pair.data(), pair.size()) ==
         static_cast<std::intptr_t>(pair.size()));
  ExpectStatus(ReadFramedResponse(fd, buffered), 200);
  ExpectStatus(ReadFramedResponse(fd, buffered), 200);
  // A request body is consumed exactly: bytes past Content-Length belong to
  // the next pipelined request.
  const std::string pipelined_post =
      "POST /echo HTTP/1.1\r\nContent-Length: 4\r\n\r\nping" + health;
  assert(net::SendNoSignal(fd, pipelined_post.data(), pipelined_post.size()) ==
         static_cast<std::intptr_t>(pipelined_post.size()));
  assert(ReadFramedResponse(fd, buffered).ends_with("ping"));
  ExpectStatus(ReadFramedResponse(fd, buffered), 200);
  // A chunked streaming response ends at its zero-length chunk without closing
  // the connection, so the next request runs on the same socket.
  const std::string streaming =
      "POST /stream HTTP/1.1\r\nContent-Length: 0\r\n\r\n";
  assert(net::SendNoSignal(fd, streaming.data(), streaming.size()) ==
         static_cast<std::intptr_t>(streaming.size()));
  std::string streamed;
  char stream_buffer[256];
  while (!streamed.ends_with("0\r\n\r\n")) {
    const auto count = net::Receive(fd, stream_buffer, sizeof(stream_buffer));
    assert(count > 0);
    streamed.append(stream_buffer, static_cast<std::size_t>(count));
  }
  ExpectStatus(streamed, 200);
  assert(streamed.find("Transfer-Encoding: chunked") != std::string::npos);
  assert(net::SendNoSignal(fd, health.data(), health.size()) ==
         static_cast<std::intptr_t>(health.size()));
  ExpectStatus(ReadFramedResponse(fd, buffered), 200);
  // The close token wins even when the header also lists keep-alive.
  const std::string closing =
      "GET /health HTTP/1.1\r\nConnection: keep-alive, close\r\n\r\n";
  assert(net::SendNoSignal(fd, closing.data(), closing.size()) ==
         static_cast<std::intptr_t>(closing.size()));
  const auto last = ReadFramedResponse(fd, buffered);
  ExpectStatus(last, 200);
  assert(last.find("Connection: close") != std::string::npos);
  char byte = 0;
  assert(net::Receive(fd, &byte, 1) == 0);
  net::CloseSocket(fd);

  // A stale idle connection is closed without a malformed-request answer.
  const net::Socket idle = server.Connect();
  const std::string idle_health = "GET /health HTTP/1.1\r\n\r\n";
  assert(net::SendNoSignal(idle, idle_health.data(), idle_health.size()) ==
         static_cast<std::intptr_t>(idle_health.size()));
  ExpectStatus(ReadFramedResponse(idle), 200);
  char idle_byte = 0;
  assert(net::Receive(idle, &idle_byte, 1) == 0);
  net::CloseSocket(idle);
}

// Read until the peer closes; false if the receive timeout expires first.
bool ReadsToClose(net::Socket fd, std::string& received) {
  char buffer[256];
  for (;;) {
    const auto count = net::Receive(fd, buffer, sizeof(buffer));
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
TEST_CASE("TestForwardedClientPerRequest") {
  RunningServer server({.keep_alive = true});
  const net::Socket fd = server.Connect();
  std::string buffered;
  for (const char* client : {"198.51.100.1", "198.51.100.2"}) {
    const std::string request =
        "GET /peer HTTP/1.1\r\nX-Forwarded-For: " + std::string(client) +
        "\r\n\r\n";
    assert(net::SendNoSignal(fd, request.data(), request.size()) ==
           static_cast<std::intptr_t>(request.size()));
    const auto response = ReadFramedResponse(fd, buffered);
    ExpectStatus(response, 200);
    assert(response.substr(response.find("\r\n\r\n") + 4) == client);
  }
  net::CloseSocket(fd);
}

TEST_CASE("TestKeepAliveParkedConnectionYieldsSlot") {
  RunningServer server({.max_connections = 1,
                        .keep_alive = true,
                        .keep_alive_idle_timeout = std::chrono::seconds(30)});
  const net::Socket parked = server.Connect();
  const std::string health = "GET /health HTTP/1.1\r\n\r\n";
  assert(net::SendNoSignal(parked, health.data(), health.size()) ==
         static_cast<std::intptr_t>(health.size()));
  std::string buffered;
  const auto first = ReadFramedResponse(parked, buffered);
  ExpectStatus(first, 200);
  assert(first.find("Connection: keep-alive") != std::string::npos);

  // The worker parks just after its write, so a client that reconnects
  // within that instant can still meet the limit; retry instead of racing.
  bool admitted = false;
  for (int attempt = 0; attempt < 200 && !admitted; ++attempt) {
    const net::Socket next = server.Connect();
    assert(net::SendNoSignal(next, health.data(), health.size()) ==
           static_cast<std::intptr_t>(health.size()));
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
TEST_CASE("TestKeepAliveIdleTimeoutCloses") {
  RunningServer server(
      {.keep_alive = true,
       .keep_alive_idle_timeout = std::chrono::milliseconds(100)});
  const net::Socket fd = server.Connect();
  const std::string health = "GET /health HTTP/1.1\r\n\r\n";
  assert(net::SendNoSignal(fd, health.data(), health.size()) ==
         static_cast<std::intptr_t>(health.size()));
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
TEST_CASE("TestKeepAliveIdleTimeoutSparesFirstRequest") {
  RunningServer server(
      {.keep_alive = true,
       .keep_alive_idle_timeout = std::chrono::milliseconds(100)});
  const net::Socket fd = server.Connect();
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  const std::string health = "GET /health HTTP/1.1\r\n\r\n";
  assert(net::SendNoSignal(fd, health.data(), health.size()) ==
         static_cast<std::intptr_t>(health.size()));
  ExpectStatus(ReadFramedResponse(fd), 200);
  net::CloseSocket(fd);
}

// A stream that fails without a protocol error stays unterminated, so the
// connection must close at once instead of waiting for the idle timeout.
TEST_CASE("TestKeepAliveClosesUnterminatedStream") {
  RunningServer server({.keep_alive = true,
                        .keep_alive_idle_timeout = std::chrono::seconds(30)});
  const net::Socket fd = server.Connect();
  const std::string failing =
      "POST /stream HTTP/1.1\r\nContent-Length: 1\r\n\r\nx";
  assert(net::SendNoSignal(fd, failing.data(), failing.size()) ==
         static_cast<std::intptr_t>(failing.size()));
  (void)net::SetSocketTimeouts(fd, 5'000);
  std::string streamed;
  assert(ReadsToClose(fd, streamed));
  ExpectStatus(streamed, 200);
  assert(!streamed.ends_with("0\r\n\r\n"));
  net::CloseSocket(fd);
}

// A connection holding a pipelined request is serving, not idle: it counts
// toward the limit and is never evicted for a new client.
TEST_CASE("TestKeepAlivePipelinedConnectionCounts") {
  RunningServer server({.max_connections = 1,
                        .keep_alive = true,
                        .keep_alive_idle_timeout = std::chrono::seconds(30)});
  const net::Socket fd = server.Connect();
  const std::string pipelined = "GET /health HTTP/1.1\r\n\r\nGET /hea";
  assert(net::SendNoSignal(fd, pipelined.data(), pipelined.size()) ==
         static_cast<std::intptr_t>(pipelined.size()));
  std::string buffered;
  ExpectStatus(ReadFramedResponse(fd, buffered), 200);
  const net::Socket next = server.Connect();
  const std::string busy =
      "POST /echo HTTP/1.1\r\nContent-Length: 4\r\n\r\nping";
  assert(net::SendNoSignal(next, busy.data(), busy.size()) ==
         static_cast<std::intptr_t>(busy.size()));
  ExpectStatus(ReadFramedResponse(next), 503);
  net::CloseSocket(next);
  const std::string rest = "lth HTTP/1.1\r\nConnection: close\r\n\r\n";
  assert(net::SendNoSignal(fd, rest.data(), rest.size()) ==
         static_cast<std::intptr_t>(rest.size()));
  ExpectStatus(ReadFramedResponse(fd, buffered), 200);
  net::CloseSocket(fd);
}

// A kept-alive connection is serving until its streamed body ends: it counts
// toward the limit and is never evicted while the stream is still writing.
TEST_CASE("TestKeepAliveStreamingConnectionCounts") {
  RunningServer server({.max_connections = 1,
                        .keep_alive = true,
                        .keep_alive_idle_timeout = std::chrono::seconds(30)});
  const net::Socket fd = server.Connect();
  const std::string request =
      "POST /sse-held HTTP/1.1\r\nContent-Length: 0\r\n\r\n";
  assert(net::SendNoSignal(fd, request.data(), request.size()) ==
         static_cast<std::intptr_t>(request.size()));
  std::string streamed;
  const auto read_until = [&](std::string_view marker) {
    while (streamed.find(marker) == std::string::npos) {
      char buffer[4096];
      const auto count = net::Receive(fd, buffer, sizeof(buffer));
      assert(count > 0);
      streamed.append(buffer, static_cast<std::size_t>(count));
    }
  };
  read_until("data: first\n\n");
  ExpectStatus(streamed, 200);

  const net::Socket next = server.Connect();
  const std::string busy =
      "POST /echo HTTP/1.1\r\nContent-Length: 4\r\n\r\nping";
  assert(net::SendNoSignal(next, busy.data(), busy.size()) ==
         static_cast<std::intptr_t>(busy.size()));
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
TEST_CASE("TestKeepAliveCloseDecisions") {
  RunningServer server({.keep_alive = true,
                        .keep_alive_idle_timeout = std::chrono::seconds(30)});
  const std::string health = "GET /health HTTP/1.1\r\n\r\n";
  const auto reusable = [&](const std::string& first) {
    const net::Socket fd = server.Connect();
    assert(net::SendNoSignal(fd, first.data(), first.size()) ==
           static_cast<std::intptr_t>(first.size()));
    std::string buffered;
    if (first.starts_with("POST /stream")) {
      // Chunked: the zero-length chunk ends the response.
      char byte = 0;
      while (!buffered.ends_with("0\r\n\r\n")) {
        assert(net::Receive(fd, &byte, 1) == 1);
        buffered += byte;
      }
      buffered.clear();
    } else {
      (void)ReadFramedResponse(fd, buffered);
    }
    assert(net::SendNoSignal(fd, health.data(), health.size()) ==
           static_cast<std::intptr_t>(health.size()));
    const auto next = ReadFramedResponse(fd, buffered);
    net::CloseSocket(fd);
    return next.starts_with("HTTP/1.1 200");
  };
  const auto closes = [&](const std::string& first) {
    const net::Socket fd = server.Connect();
    assert(net::SendNoSignal(fd, first.data(), first.size()) ==
           static_cast<std::intptr_t>(first.size()));
    (void)net::SetSocketTimeouts(fd, 5'000);
    std::string received;
    const bool closed = ReadsToClose(fd, received);
    net::CloseSocket(fd);
    return std::pair{closed, received};
  };

  // HEAD keeps the connection and sends headers only; the next response
  // starts cleanly instead of after a stray body.
  {
    const net::Socket fd = server.Connect();
    const std::string head = "HEAD /missing HTTP/1.1\r\n\r\n";
    assert(net::SendNoSignal(fd, head.data(), head.size()) ==
           static_cast<std::intptr_t>(head.size()));
    std::string headers;
    char byte = 0;
    while (!headers.ends_with("\r\n\r\n")) {
      assert(net::Receive(fd, &byte, 1) == 1);
      headers += byte;
    }
    // An unknown route answers with an error body; HEAD must omit it.
    assert(headers.starts_with("HTTP/1.1 4"));
    assert(headers.find("Content-Length: ") != std::string::npos);
    assert(net::SendNoSignal(fd, health.data(), health.size()) ==
           static_cast<std::intptr_t>(health.size()));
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

TEST_CASE("TestKeepAliveRequestLimit") {
  RunningServer server({.keep_alive = true, .max_requests_per_connection = 2});
  const net::Socket fd = server.Connect();
  const std::string health = "GET /health HTTP/1.1\r\n\r\n";
  std::string buffered;
  for (int request = 0; request < 2; ++request) {
    assert(net::SendNoSignal(fd, health.data(), health.size()) ==
           static_cast<std::intptr_t>(health.size()));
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
  assert(net::Receive(fd, &byte, 1) == 0);
  net::CloseSocket(fd);
}

TEST_CASE("TestPeerDisconnect") {
  RunningServer server;
  server.backend->wait_for_disconnect = true;
  const net::Socket fd = server.Connect();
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

}  // namespace
