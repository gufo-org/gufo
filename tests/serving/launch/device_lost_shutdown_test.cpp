// How `gufo serve` ends once its device is lost. The server runs in a process
// of its own, this program started again, because the loss ends the process.
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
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
#include "src/platform/os/shutdown_signal.hpp"
#include "src/platform/os/watched_process.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "tests/serving/api/http_server_test_helpers.hpp"
#include "tests/serving/text/text_generation_scheduler_test_support.hpp"
#include "tests/support/doctest.hpp"
#include "tests/support/http_server.hpp"
#include "tests/support/image_service.hpp"
#include "tests/support/model_services.hpp"
#include "tests/support/test_main.hpp"
#include "tests/support/text/inference_backend.hpp"
#include "tests/support/video_jobs.hpp"

namespace {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

/// Between a loss and the end of the request that had it. The server finds the
/// loss before, and must wait for the answer.
constexpr auto kLateAnswer = 300ms;

/// Loses the device with its first request.
class LostRunner final : public gufo::ext::ImageRunner {
public:
  gufo::ext::ImageResult Generate(
      const gufo::ext::ImageRequest&,
      const gufo::ext::CancellationCheck&) override {
    lost_ = true;
    std::this_thread::sleep_for(kLateAnswer);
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
    std::this_thread::sleep_for(kLateAnswer);
    return gufo::ext::RerankStatus::kDeviceLost;
  }
  bool device_lost() const noexcept override { return lost_; }

private:
  std::atomic<bool> lost_{false};
};

/// Set as the server stops: what a job that still runs then finds.
std::atomic<bool> lost_at_stop{false};

/// Loses the device after the last request, as another job of it would.
class LostLaterRunner final : public gufo::ext::ImageRunner {
public:
  gufo::ext::ImageResult Generate(
      const gufo::ext::ImageRequest&,
      const gufo::ext::CancellationCheck&) override {
    throw std::logic_error("no request comes");
  }
  bool DeviceLost() const override { return lost_at_stop; }
};

/// Sends one request, a method with its path, once the server listens. Empty
/// when no reply came.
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
  SendAll(fd, std::string(path) +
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

/// Loses the device of an idle text model once the server answers, and stops
/// the server without another request, so none reports the loss.
void LoseIdle(int port, const gufo::server::InferenceBackend& backend,
              FakeControl& control) {
  Clock::time_point sent;
  while (!Request(port, "GET /health", {}, &sent).starts_with("HTTP/1.1 200"))
    std::this_thread::sleep_for(10ms);
  control.idle_probe_status =
      gufo::ext::TextModelRunner::DeviceProbeStatus::kLost;
  while (!backend.device_lost())
    std::this_thread::sleep_for(1ms);
  gufo::platform::RaiseShutdownSignal();
}

/// Stops the server from outside once it answers.
void StopIdle(int port) {
  Clock::time_point sent;
  while (!Request(port, "GET /health", {}, &sent).starts_with("HTTP/1.1 200"))
    std::this_thread::sleep_for(10ms);
  gufo::platform::RaiseShutdownSignal();
}

/// `--serve <port> <kind>`: what `gufo serve` does once its model is loaded.
int Serve(int argc, char** argv) {
  if (argc != 4)
    return 2;
  gufo::server::ServeServerConfig server;
  server.port = std::stoi(argv[2]);
  const gufo::ext::Registry registry;
  gufo::server::ServeLaunchContext context(
      registry, server, {.command = "serve image", .tokens = {}});
  // As the serve command owns them; no service must be released either.
  const gufo::server::ImageService images(std::make_shared<LostRunner>(),
                                          "image-test");
  const gufo::server::ImageService later(std::make_shared<LostLaterRunner>(),
                                         "image-test");
  const auto storage = std::filesystem::temp_directory_path() /
                       ("gufo-lost-video-" + std::string(argv[2]));
  const gufo::server::VideoJobService videos(
      {.model_root = "model",
       .source_manifest = "manifest",
       .storage_root = storage,
       .device_lost = [] { return lost_at_stop.load(); }});
  gufo::server::RerankService service(std::make_unique<LostReranker>());
  const GufoServeLaunch owner{.context = nullptr,
                              .launch = nullptr,
                              .release = [](void*) noexcept { std::_Exit(4); }};
  auto& model = context.services().model;
  model.service.reset(&owner);
  const std::string_view kind(argv[3]);
  const auto control = std::make_shared<FakeControl>();
  std::jthread loss;
  if (kind == "image") {
    model.images = images.get();
  } else if (kind == "rerank") {
    model.rerank = service.host();
  } else if (kind == "image at stop" || kind == "video at stop") {
    if (kind == "image at stop")
      model.images = later.get();
    else
      model.video = videos.get();
    loss = std::jthread([port = server.port] { StopIdle(port); });
  } else {
    const auto backend = std::make_shared<gufo::server::InferenceBackend>();
    std::string error;
    if (!backend->load(std::make_shared<FakeRunner>(control), &error, 1,
                       {.device_probe_interval = 10ms}))
      return 5;
    context.services().backend = backend->model();
    loss = std::jthread([&, backend, port = server.port] {
      LoseIdle(port, *backend, *control);
    });
  }
  auto served = context.Served();
  if (kind.ends_with("at stop"))
    served.process.signal_handled = [] { lost_at_stop = true; };
  return gufo_api_serve(&served);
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

/// Serves a model of `kind`, whose first request loses the device.
void CheckShutdown(const std::string& kind, std::string_view path,
                   std::string_view body) {
  const int port = FreePort();
  const auto request = "POST " + std::string(path);
  std::string reply;
  Clock::time_point sent;
  gufo::platform::ProcessResult server;
  Clock::time_point ended;
  {
    const std::jthread client(
        [&] { reply = Request(port, request, body, &sent); });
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
  CHECK(server.status == 75);
  // A shutdown that hangs is cut off ten seconds after the loss, so this one
  // ran to its end.
  CHECK(ended - sent < 10s);
  CHECK(reply.starts_with("HTTP/1.1 503 "));
  CHECK(reply.find(R"("code":"device_lost")") != std::string::npos);
}

TEST_CASE("A lost device shuts gufo serve down with status 75") {
  CheckShutdown("image", "/v1/images/generations", R"({"prompt":"a cat"})");
}

TEST_CASE("A lost device releases no service or model of the serve command") {
  CheckShutdown("rerank", "/v1/rerank",
                R"({"query":"a cat","documents":["a dog"]})");
}

/// Serves a model of `kind`, whose loss no request reports.
void CheckUnreported(const std::string& kind) {
  const auto self = gufo::platform::ExecutablePath().string();
  const std::vector<std::string> arguments{"--serve",
                                           std::to_string(FreePort()), kind};
  const auto server = gufo::platform::RunWatched(
      self.c_str(), arguments,
      {.output = {}, .is_cancelled = {}, .limits = {.stall = 40s}});
  INFO(server.error);
  CHECK(server.end == gufo::platform::ProcessEnd::kExited);
  CHECK(server.status == 75);
}

TEST_CASE("A loss that only the text model knows of ends with status 75") {
  CheckUnreported("text");
}

TEST_CASE("A loss that only an image or video job knows of ends likewise") {
  CheckUnreported("image at stop");
  CheckUnreported("video at stop");
}

}  // namespace
