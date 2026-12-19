// server::RunServer's usage errors: every one is reported before a model
// loads, with the exit status and message `gufo serve` has always used.
// Host-only: the registry is empty and no path names a real model.
#include "src/serving/launch/serve_launch.hpp"

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "gufo/ext/registry.hpp"
#include "src/ext/decision.hpp"
#include "src/formats/image/image.hpp"
#include "src/formats/image/image_fetch.hpp"
#include "src/serving/launch/provider_option_selection.hpp"

namespace {
using namespace gufo;

void Require(bool condition, std::string_view message) {
  if (!condition)
    throw std::runtime_error("check failed: " + std::string(message));
}

struct Outcome {
  server::ServeResult result;
  std::string error;
};

Outcome Run(server::ServeConfig config) {
  ext::Registry registry;
  std::ostringstream captured;
  auto* previous = std::cerr.rdbuf(captured.rdbuf());
  server::ServeResult result;
  try {
    result = server::RunServer(registry, std::move(config));
  } catch (...) {
    std::cerr.rdbuf(previous);
    throw;
  }
  std::cerr.rdbuf(previous);
  return {result, captured.str()};
}

template<typename Modality>
server::ServeConfig Config(Modality modality) {
  server::ServeConfig config;
  config.modality = std::move(modality);
  return config;
}

template<typename Modality, typename Edit>
server::ServeConfig Config(Edit edit) {
  Modality modality;
  edit(modality);
  return Config(std::move(modality));
}

void RequireError(server::ServeConfig config, int exit_code,
                  std::string_view message, bool print_usage = false) {
  const auto outcome = Run(std::move(config));
  Require(outcome.result.exit_code == exit_code,
          "exit status for " + std::string(message));
  Require(outcome.result.print_usage == print_usage,
          "usage flag for " + std::string(message));
  Require(outcome.error.find(message) != std::string::npos,
          "message '" + std::string(message) + "' in: " + outcome.error);
}

void TestServerOptions() {
  auto config = Config(server::RerankServeConfig{});
  config.server.host = "bad";
  RequireError(config, 2, "Error: --host must be an IPv4 or IPv6 address\n");
  config.server.host = "::1";
  config.server.port = 70000;
  RequireError(config, 2, "Error: --port must be between 0 and 65535\n");
  config.server.port = 0;
  config.server.max_connections = 0;
  RequireError(config, 2, "Error: server limits must be positive\n");
  config.server.max_connections = 1;
  config.server.verbose = true;
  config.server.log_level = server::LogLevel::kWarn;
  RequireError(config, 2, "it cannot combine with --log-level\n");
}

void TestModalityErrors() {
  RequireError(Config(server::RerankServeConfig{}), 2,
               "Error: --model <DIR> is required for rerank server\n");
  RequireError(Config(server::EmbeddingServeConfig{}), 2,
               "Error: --model <DIR> is required for embedding server\n");
  RequireError(Config<server::DecisionServeConfig>([](auto& c) {
                 c.model = "m";
                 c.context = 0;
               }),
               2, "a positive --context are required for decision server\n");
  RequireError(Config(server::ImageServeConfig{}), 2,
               "Error: --model <DIR> is required for image server\n");
  RequireError(Config<server::SpeechServeConfig>([](auto& c) { c.tts = true; }),
               2, "Error: --model <DIR> is required for tts server\n");
  RequireError(Config<server::SpeechServeConfig>([](auto& c) {
                 c.model = "m";
                 c.context = 31;
               }),
               2, "Error: --context must be at least 32\n");
  // Video prints its usage after a missing model, as it always has.
  RequireError(Config(server::VideoServeConfig{}), 2,
               "Error: --model <DIR> is required for video server\n", true);
  RequireError(
      Config<server::VideoServeConfig>([](auto& c) { c.ttl_seconds = 0; }), 2,
      "Error: --ttl must be a positive duration\n");
}

void TestTextErrors() {
  const auto text = [](auto edit) {
    return Config<server::TextServeConfig>(edit);
  };
  RequireError(text([](auto& c) { c.max_tokens = 0; }), 2,
               "Error: sampling and scheduling limits are invalid\n");
  RequireError(text([](auto& c) {
                 c.max_pending_requests = 2;
                 c.max_pending_requests_per_client = 3;
               }),
               2, "Error: sampling and scheduling limits are invalid\n");
  RequireError(text([](auto& c) { c.stall_timeout_ms = 5; }), 2,
               "Error: sampling and scheduling limits are invalid\n");
  RequireError(text([](auto& c) { c.reasoning_mode = "maybe"; }), 2,
               "Error: --think must be on, off, or auto\n");
  RequireError(text([](auto& c) {
                 c.reasoning_mode = "off";
                 c.reasoning_effort = "high";
               }),
               2, "--reasoning-effort cannot be set while --think is off\n");
  RequireError(text([](auto& c) { c.reasoning_budget = -2; }), 2,
               "Error: --reasoning-budget must be -1 or nonnegative\n");
  RequireError(text([](auto& c) { c.speculative_backend = "foo"; }), 2,
               "Error: speculative backend 'foo' is not supported");
  RequireError(text([](auto&) {}), 2, "Error: --model <PATH> is required\n");
}

void TestProviderOptions() {
  ext::Registry registry;
  // No option given selects nothing, whatever the provider.
  Require(
      server::SelectProviderOptions(registry, "serve", {}, "unknown").empty(),
      "empty selection");
  // Options no provider declares are a usage error.
  auto config = Config(server::RerankServeConfig{});
  config.provider_options.command = "serve rerank";
  config.provider_options.tokens = {"--bogus=1"};
  const auto outcome = Run(std::move(config));
  Require(outcome.result.exit_code == 2, "unknown provider option status");
  Require(outcome.error.starts_with("Error: "), "unknown provider option");
}

void TestRemoteMediaLaunchPolicy() {
  Require(core::RemoteMediaAllowed(), "remote media allowed before RunServer");
  static bool saw_main_disabled = false;
  static bool saw_worker_disabled = false;
  static bool saw_fetch_blocked = false;
  ext::RegisterDecisionProvider(ext::DecisionProvider{
      .id = "remote-media-probe",
      .probe =
          [](std::string_view root) {
            return root == "__remote_media_probe__";
          },
      .resolve = [](std::string_view, std::string*) { return true; },
      .create = [](const ext::DecisionRunnerOptions&,
                   std::string* error) -> std::unique_ptr<ext::DecisionRunner> {
        saw_main_disabled = !core::RemoteMediaAllowed();
        std::jthread([&] {
          saw_worker_disabled = !core::RemoteMediaAllowed();
          try {
            (void)core::ReadImageUrl("https://example.invalid/x.png");
          } catch (const std::invalid_argument& err) {
            saw_fetch_blocked =
                std::string_view(err.what()) == core::kRemoteMediaDisabledError;
          }
        }).join();
        if (error)
          *error = "probe complete";
        return nullptr;
      },
  });
  auto config = Config<server::DecisionServeConfig>([](auto& c) {
    c.model = "__remote_media_probe__";
    c.context = 1024;
  });
  config.server.allow_remote_media = false;
  const auto outcome = Run(std::move(config));
  Require(outcome.result.exit_code == 1, "probe provider returns exit 1");
  Require(saw_main_disabled, "RunServer disables remote media on main thread");
  Require(saw_worker_disabled,
          "RunServer disables remote media on worker threads");
  Require(saw_fetch_blocked, "RunServer blocks ReadImageUrl on worker thread");
  Require(core::RemoteMediaAllowed(), "remote media restored after RunServer");
}

}  // namespace

int main() {
  TestServerOptions();
  TestModalityErrors();
  TestTextErrors();
  TestProviderOptions();
  TestRemoteMediaLaunchPolicy();
  std::cout << "serve_launch_test passed\n";
  return 0;
}
