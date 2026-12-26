// How `gufo serve` ends once a text request loses the device: in prefill, in
// decode, or while another request waits. The server runs in a process of its
// own, this program started again, because the loss ends the process.
#include <algorithm>
#include <chrono>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/platform/os/net.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/platform/os/watched_process.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "tests/serving/api/http_server_test_helpers.hpp"
#include "tests/serving/metrics/metrics_values.hpp"
#include "tests/serving/text/text_generation_scheduler_test_support.hpp"
#include "tests/serving/text/text_reply_test_support.hpp"
#include "tests/support/doctest.hpp"
#include "tests/support/http_server.hpp"
#include "tests/support/test_main.hpp"
#include "tests/support/text/inference_backend.hpp"

namespace {

using namespace std::chrono_literals;

/// `--serve <port> <phase>`: serves a text model that loses its device with
/// its first request, in `phase`.
int ServeText(int argc, char** argv) {
  if (argc != 4)
    return 2;
  gufo::server::ServeServerConfig server;
  server.port = std::stoi(argv[2]);
  const std::string phase(argv[3]);
  const auto control = std::make_shared<FakeControl>();
  // The scheduler asks once a call failed.
  control->device_usable = false;
  if (phase == "decode") {
    // The label is the length of the prompt.
    control->throw_advance_label = 1;
  } else {
    control->before_prefill = [phase](TextRunnerToken) {
      const auto deadline = std::chrono::steady_clock::now() + 20s;
      while (phase == "queue" &&
             gufo::server::testing::RequestsDeferred() == 0 &&
             std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
      throw std::runtime_error("the driver failed");
    };
  }
  const gufo::ext::Registry registry;
  gufo::server::ServeLaunchContext context(registry, server,
                                           {.command = "serve", .tokens = {}});
  const auto backend = std::make_shared<gufo::server::InferenceBackend>();
  std::string error;
  if (!backend->load(std::make_shared<FakeRunner>(control), &error, 1, {}))
    return 5;
  // The name TextBody asks for.
  backend->set_model_ids({"scripted"});
  context.services().backend = backend->model();
  auto served = context.Served();
  return gufo_api_serve(&served);
}
const gufo::test::Command kServe("--serve", ServeText);

/// Free until the server takes it.
int FreePort() {
  gufo::server::HttpServer probe("127.0.0.1", 0, nullptr);
  std::string error;
  if (!probe.start(&error))
    throw std::runtime_error(error);
  return probe.port();
}

/// The whole reply to `body`, sent once the server listens.
std::string Ask(int port, const std::string& body) {
  net::Socket fd = net::kInvalidSocket;
  const auto deadline = std::chrono::steady_clock::now() + 20s;
  while (fd == net::kInvalidSocket &&
         std::chrono::steady_clock::now() < deadline) {
    fd = ConnectTo("127.0.0.1", port);
    if (fd == net::kInvalidSocket)
      std::this_thread::sleep_for(10ms);
  }
  if (fd == net::kInvalidSocket)
    return {};
  SendAll(fd, "POST /v1/completions HTTP/1.1\r\nContent-Length: " +
                  std::to_string(body.size()) + "\r\n\r\n" + body);
  std::string reply;
  char buffer[4096];
  for (;;) {
    const auto count = net::Receive(fd, buffer, sizeof(buffer));
    if (count <= 0)
      break;
    reply.append(buffer, static_cast<std::size_t>(count));
  }
  net::CloseSocket(fd);
  return reply;
}

/// `clients` requests to a server that loses its device in `phase`. Another
/// process may take the free port first; the server then ends with status 1.
void CheckLoss(const std::string& phase, std::size_t clients, bool stream,
               int ports = 5) {
  CAPTURE(phase);
  CAPTURE(stream);
  const int port = FreePort();
  const auto body = TextBody(kTextRoutes[1], "a", 4, stream);
  std::vector<std::future<std::string>> replies;
  for (std::size_t i = 0; i < clients; ++i)
    replies.push_back(std::async(std::launch::async, Ask, port, body));
  const auto self = gufo::platform::ExecutablePath().string();
  const std::vector<std::string> arguments{"--serve", std::to_string(port),
                                           phase};
  // The limit ends a server that does not notice its loss.
  const auto server = gufo::platform::RunWatched(
      self.c_str(), arguments,
      {.output = {}, .is_cancelled = {}, .limits = {.stall = 40s}});
  INFO(server.error);
  CHECK(server.end == gufo::platform::ProcessEnd::kExited);
  if (server.status == 1 && ports > 1) {
    replies.clear();
    CheckLoss(phase, clients, stream, ports - 1);
    return;
  }
  CHECK(server.status == 75);
  for (auto& pending : replies) {
    const auto bytes = pending.get();
    CAPTURE(bytes);
    REQUIRE(!bytes.empty());
    const auto reply = ParseReply(bytes);
    // The scheduler took the request before it lost the device, so a stream has
    // begun and the loss is its last event. One that still waits has not.
    const bool begun = reply.header("Content-Type") == "text/event-stream";
    if (phase != "queue")
      CHECK(begun == stream);
    CHECK(reply.status == (begun ? 200 : 503));
    const auto error = begun ? reply.events().back() : reply.json();
    CHECK(error.find("error")->member_str("code") == "device_lost");
    CHECK(reply.header("Retry-After").empty());
  }
}

TEST_CASE("A device lost in prefill ends gufo serve with status 75") {
  for (const bool stream : {false, true})
    CheckLoss("prefill", 1, stream);
}

TEST_CASE("A device lost in decode ends gufo serve with status 75") {
  for (const bool stream : {false, true})
    CheckLoss("decode", 1, stream);
}

TEST_CASE("A lost device answers the requests that wait") {
  for (const bool stream : {false, true})
    CheckLoss("queue", 2, stream);
}

}  // namespace
