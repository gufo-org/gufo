// How `gufo serve` ends once its device is lost. The server runs in a process
// of its own, this program started again, because the loss ends the process.
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <memory>
#include <span>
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
#include "src/serving/launch/serve_process.hpp"
#include "src/serving/vision/image_service/cpp/image_service.hpp"
#include "tests/serving/api/http_server_test_helpers.hpp"
#include "tests/support/doctest.hpp"
#include "tests/support/http_server.hpp"
#include "tests/support/model_services.hpp"
#include "tests/support/test_main.hpp"

namespace {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

/// Loses the device with its first request.
class LostRunner final : public gufo::ext::ImageRunner {
public:
  gufo::ext::ImageResult Generate(
      const gufo::ext::ImageRequest&,
      const gufo::ext::CancellationCheck&) override {
    lost_ = true;
    throw std::runtime_error("the driver failed");
  }
  bool DeviceLost() const override { return lost_; }

private:
  std::atomic<bool> lost_{false};
};

/// The same as a reranker. Its memory must not be released afterwards.
class LostReranker final : public gufo::ext::RerankRunner {
public:
  ~LostReranker() override { std::_Exit(3); }
  gufo::ext::RerankStatus Rerank(
      const gufo::ext::RerankInput&, std::span<const gufo::ext::RerankInput>,
      const std::function<bool()>&, gufo::ext::RerankScores*, std::string*,
      const gufo::ext::RerankRequestOptions&) override {
    lost_ = true;
    return gufo::ext::RerankStatus::kDeviceLost;
  }
  bool device_lost() const noexcept override { return lost_; }

private:
  std::atomic<bool> lost_{false};
};

/// `--serve <port> <kind>`: what `gufo serve` does once its model is loaded.
int Serve(int argc, char** argv) {
  if (argc != 4)
    return 2;
  gufo::server::ServeServerConfig server;
  server.port = std::stoi(argv[2]);
  const gufo::ext::Registry registry;
  gufo::server::ServeLaunchContext context(
      registry, server, {.command = "serve image", .tokens = {}});
  if (std::string_view(argv[3]) == "image") {
    context.services().images = std::make_shared<gufo::server::ImageService>(
        std::make_shared<LostRunner>(), "image-test");
    return context.Serve().exit_code;
  }
  // As the serve command owns it; the service must not be released either.
  gufo::server::RerankService service(std::make_unique<LostReranker>());
  const GufoServeLaunch owner{.context = nullptr,
                              .launch = nullptr,
                              .release = [](void*) noexcept { std::_Exit(4); }};
  auto& model = context.services().model;
  model.service.reset(&owner);
  model.rerank = service.host();
  return context.Serve().exit_code;
}
const gufo::test::Command kServe("--serve", Serve);

/// Free until the server takes it.
int FreePort() {
  gufo::server::HttpServer probe("127.0.0.1", 0, nullptr);
  std::string error;
  if (!probe.start(&error))
    throw std::runtime_error(error);
  return probe.port();
}

/// Sends one request once the server listens. Empty when no reply came.
std::string Request(int port, std::string_view path, std::string_view body,
                    Clock::time_point* sent) {
  net::Socket fd = net::kInvalidSocket;
  const auto deadline = Clock::now() + 20s;
  while (fd == net::kInvalidSocket && Clock::now() < deadline) {
    fd = ConnectTo("127.0.0.1", port);
    if (fd == net::kInvalidSocket)
      std::this_thread::sleep_for(10ms);
  }
  if (fd == net::kInvalidSocket)
    return {};
  *sent = Clock::now();
  SendAll(fd, "POST " + std::string(path) +
                  " HTTP/1.1\r\nContent-Type: "
                  "application/json\r\nContent-Length: " +
                  std::to_string(body.size()) + "\r\n\r\n" + std::string(body));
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

/// Serves a model of `kind`, whose first request loses the device.
void CheckShutdown(const std::string& kind, std::string_view path,
                   std::string_view body) {
  const int port = FreePort();
  std::string reply;
  Clock::time_point sent;
  gufo::platform::ProcessResult server;
  Clock::time_point ended;
  {
    const std::jthread client(
        [&] { reply = Request(port, path, body, &sent); });
    const auto self = gufo::platform::ExecutablePath().string();
    const std::vector<std::string> arguments{"--serve", std::to_string(port),
                                             kind};
    // The limit ends a server that never lost its device.
    server = gufo::platform::RunWatched(
        self.c_str(), arguments,
        {.output = {}, .is_cancelled = {}, .limits = {.stall = 40s}});
    ended = Clock::now();
  }
  INFO(server.error);
  CHECK(server.end == gufo::platform::ProcessEnd::kExited);
  CHECK(server.status == gufo::server::kDeviceLostExitStatus);
  // A shutdown that hangs is cut off ten seconds after the loss, so this one
  // ran to its end.
  CHECK(ended - sent < 10s);
  // The shutdown closes a connection whose reply is not written yet.
  if (!reply.empty()) {
    CHECK(reply.starts_with("HTTP/1.1 503 "));
    CHECK(reply.find(R"("code":"device_lost")") != std::string::npos);
  }
}

TEST_CASE("A lost device shuts gufo serve down with status 75") {
  CheckShutdown("image", "/v1/images/generations", R"({"prompt":"a cat"})");
}

TEST_CASE("A lost device releases no service or model of the serve command") {
  CheckShutdown("rerank", "/v1/rerank",
                R"({"query":"a cat","documents":["a dog"]})");
}

}  // namespace
