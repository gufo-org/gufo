#include "src/serving/launch/loading_responder.hpp"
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

// A proxy reuses one upstream connection for many clients, so the client is
// chosen per request, not per connection.
TEST_CASE("TestForwardedClientPerRequest") {
  RunningServer server({.keep_alive = true});
  const net::Socket fd = server.Connect();
  std::string buffered;
  for (const char* client : {"198.51.100.1", "198.51.100.2"}) {
    const std::string request =
        HelloRequest("X-Forwarded-For: " + std::string(client) + "\r\n");
    SendAll(fd, request);
    ExpectStatus(ReadFramedResponse(fd, buffered), 200);
    assert(server.backend->LastCall().client_id == client);
  }
  net::CloseSocket(fd);
}

// The transport tests (gufo-api, connection_tests.rs) cover what each limit
// does; this one proves that every limit crosses the C ABI in its own field.
TEST_CASE("TestConnectionOptionsReachTheTransport") {
  RunningServer server(
      {.max_connections = 1,
       .keep_alive = true,
       .keep_alive_idle_timeout = std::chrono::milliseconds(100),
       .max_requests_per_connection = 2});
  const std::string health = "GET /health HTTP/1.1\r\n\r\n";
  std::string buffered;
  char byte = 0;
  const net::Socket limited = server.Connect();
  SendAll(limited, health);
  assert(ReadFramedResponse(limited, buffered).find("Connection: keep-alive") !=
         std::string::npos);
  SendAll(limited, health);
  assert(ReadFramedResponse(limited, buffered).find("Connection: close") !=
         std::string::npos);
  net::CloseSocket(limited);

  const net::Socket idle = server.Connect();
  SendAll(idle, health);
  ExpectStatus(ReadFramedResponse(idle, buffered), 200);
  assert(net::Receive(idle, &byte, 1) == 0);
  net::CloseSocket(idle);

  // Holds the only place while its body does not arrive.
  const std::string tokenize =
      "POST /tokenize HTTP/1.1\r\nContent-Length: 4\r\n\r\n";
  const net::Socket held = server.Connect();
  SendAll(held, tokenize + "pin");
  ExpectStatus(server.Send(tokenize + "ping"), 503);
  net::CloseSocket(held);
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
