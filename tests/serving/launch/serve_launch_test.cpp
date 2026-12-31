// server::LoadedServer's usage errors: every one is reported before a model
// loads, with the exit status and message `gufo serve` has always used.
// Host-only: the registry is empty and no path names a real model.
#include "src/serving/launch/serve_launch.hpp"

#include <gufo/serve_host.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/serving/launch/provider_option_selection.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"
#include "src/serving/launch/serve_launch_context.hpp"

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

Outcome Run(server::ServeConfig config, const ext::Registry& registry = {}) {
  std::ostringstream captured;
  auto* previous = std::cerr.rdbuf(captured.rdbuf());
  server::ServeResult result;
  try {
    // Every case ends before there is a model to serve.
    result = server::LoadedServer(registry, std::move(config)).Load().value();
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
                  std::string_view message) {
  const auto outcome = Run(std::move(config));
  Require(outcome.result.exit_code == exit_code,
          "exit status for " + std::string(message));
  Require(!outcome.result.print_usage,
          "usage flag for " + std::string(message));
  Require(outcome.error.find(message) != std::string::npos,
          "message '" + std::string(message) + "' in: " + outcome.error);
}

/// What happened to a model and its service, in order.
std::string events;

struct FakeReranker : ext::RerankRunner {
  ~FakeReranker() override { events += " unloaded"; }
  ext::RerankStatus Rerank(const ext::RerankInput&,
                           std::span<const ext::RerankInput>,
                           const std::function<bool()>&, ext::RerankScores*,
                           std::string*,
                           const ext::RerankRequestOptions&) override {
    return ext::RerankStatus::kFailed;
  }
  std::string ModelId() const override { return "fake"; }
};

/// The launch of a command that owns its service. The context is the exit
/// status after the model opened, 0 to start a server.
std::int32_t LaunchModel(void* context, const GufoServeHost* host,
                         const void** service) noexcept {
  if (!host->parse_provider_options(host->context) ||
      !host->prepare_server(host->context, server::ServeBytes("rerank")))
    return 2;
  if (host->check_only(host->context))
    return 0;
  host->open_runner(
      host->context, server::ServeBytes("model"),
      [](void*, const std::uint8_t* name, std::size_t size) noexcept {
        events += " opened ";
        events += server::ServeText({name, size});
      },
      nullptr);
  const int status = *static_cast<int*>(context);
  if (status == 0)
    *service = &events;
  return status;
}

GufoServeLaunch LaunchOf(int* status) {
  return {.context = status,
          .launch = LaunchModel,
          .release = [](void*) noexcept { events += " released"; }};
}

// The command drops its service while the model is still loaded, and a launch
// that fails has none to drop.
void TestModelOwnership() {
  ext::RegisterRerankProvider(
      {.id = "fake",
       .probe = [](std::string_view root) { return root == "model"; },
       .create_with_options = [](const ext::RerankRunnerOptions&, std::string*)
           -> std::unique_ptr<ext::RerankRunner> {
         return std::make_unique<FakeReranker>();
       }});
  const ext::Registry registry;
  for (int status : {0, 1}) {
    events.clear();
    const auto launch = LaunchOf(&status);
    server::ModelServeConfig config{.capability = ext::Capability::kRerank,
                                    .model = "model",
                                    .launch = &launch,
                                    .served_model_name = {},
                                    .projector = {}};
    {
      server::ServeLaunchContext context(registry, {}, {});
      const auto result = server::LaunchModelServer(context, config);
      Require(result.has_value() == (status != 0), "whether a server starts");
      Require(!result || result->exit_code == status, "the launch's status");
      const auto& host = context.services().model.rerank;
      Require((host.service != nullptr) == (status == 0), "the service");
      if (status == 0)
        Require(events == " opened fake", "loaded:" + events);
    }
    Require(events == (status == 0 ? " opened fake released unloaded"
                                   : " opened fake unloaded"),
            "order:" + events);
  }
}

void TestServerOptions() {
  auto config = Config(server::SpeechServeConfig{});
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
  RequireError(Config<server::SpeechServeConfig>([](auto& c) { c.tts = true; }),
               2, "Error: --model <DIR> is required for tts server\n");
  RequireError(Config<server::SpeechServeConfig>([](auto& c) {
                 c.model = "m";
                 c.context = 31;
               }),
               2, "Error: --context must be at least 32\n");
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
  auto config = Config(server::SpeechServeConfig{});
  config.provider_options.command = "serve asr";
  config.provider_options.tokens = {"--bogus=1"};
  const auto outcome = Run(std::move(config));
  Require(outcome.result.exit_code == 2, "unknown provider option status");
  Require(outcome.error.starts_with("Error: "), "unknown provider option");
}

// `gufo serve` checks a command line before it downloads the model: every
// modality stops before it looks for the files.
void TestCheckOnly() {
  using ext::Capability;
  ext::Registry registry;
  registry.BeginExtension({.name = "e", .version = {}, .source = {}});
  const auto add = [&](std::string id, Capability capability,
                       std::vector<std::string> model_ids = {}) {
    ext::ProviderInfo info;
    info.id = std::move(id);
    info.capability = capability;
    info.model_ids = std::move(model_ids);
    if (capability == Capability::kTextGeneration)
      info.speculative = {"dflash2"};
    registry.AddProvider(std::move(info));
  };
  add("text", Capability::kTextGeneration);
  add("asr", Capability::kSpeechRecognition, {"voice"});
  add("tts", Capability::kSpeechSynthesis, {"voice"});
  add("image", Capability::kImageGeneration);
  add("video", Capability::kVideoGeneration);
  add("embed", Capability::kEmbeddings);
  add("rerank", Capability::kRerank);
  add("decide", Capability::kDecision);
  const auto check = [&](server::ServeConfig config, std::string provider,
                         std::string_view error) {
    std::visit([](auto& modality) { modality.model = "voice"; },
               config.modality);
    const std::string extension = provider == "gone" ? "unbuilt" : "e";
    config.check_only = {.provider = std::move(provider),
                         .extension = extension};
    const auto outcome = Run(std::move(config), registry);
    Require(
        outcome.result.exit_code == (error.empty() ? 0 : 2) &&
            (error.empty() ? outcome.error.empty()
                           : outcome.error.find(error) != std::string::npos),
        "check: " + outcome.error);
  };
  server::SpeechServeConfig asr;
  asr.context = 32;
  auto tts = asr;
  tts.tts = true;
  check(Config(server::TextServeConfig{}), "text", "");
  check(Config(asr), "asr", "");
  // These stop in the launch, which the command owns.
  int status = 1;
  const auto launch = LaunchOf(&status);
  const auto owned = [&](Capability capability) {
    return Config(server::ModelServeConfig{.capability = capability,
                                           .model = {},
                                           .launch = &launch,
                                           .served_model_name = {},
                                           .projector = {}});
  };
  for (const auto& [capability, provider] :
       {std::pair{Capability::kEmbeddings, "embed"},
        {Capability::kRerank, "rerank"},
        {Capability::kDecision, "decide"},
        {Capability::kImageGeneration, "image"},
        {Capability::kVideoGeneration, "video"}})
    check(owned(capability), provider, "");
  // Another provider of the extension that lists the model serves it too.
  check(Config(tts), "asr", "");
  check(Config(tts), "text", "");
  check(owned(Capability::kImageGeneration), "asr", "serves another kind");
  check(Config(server::TextServeConfig{}), "gone",
        "is not built or not loaded");
  // A repository's provider is not known yet.
  check(owned(Capability::kImageGeneration), "", "");
  const auto draft = [](std::string mode) {
    return Config<server::TextServeConfig>(
        [&](auto& c) { c.speculative_backend = std::move(mode); });
  };
  check(draft("dflash2"), "text", "");
  check(draft("off"), "text", "");
  check(draft("mtp"), "text", "does not support --speculative mtp");
}

}  // namespace

/// The end of a served pair is in text_scenario_test, which needs HIP.
void TestStopEndsPairWatch() {
  const ext::Registry registry;
  server::ServeLaunchContext context(registry, {},
                                     {.command = "serve llm", .tokens = {}});
  std::atomic<bool> ended{false};
  context.services().tp_watch = std::jthread([&](std::stop_token stop) {
    while (!stop.stop_requested())
      std::this_thread::yield();
    ended = true;
  });
  const auto served = context.Served();
  served.stopped(served.context);
  Require(ended && !context.services().tp_watch.joinable(),
          "a normal stop ends the pair watch");
}

/// httpx, and so the OpenAI SDK, reuses a connection for up to 5 s, aiohttp for
/// up to 15 s. Closing one at the same moment loses the request sent on it.
void TestIdleConnectionsOutliveClientPools() {
  const ext::Registry registry;
  server::ServeLaunchContext context(registry, {},
                                     {.command = "serve llm", .tokens = {}});
  const auto config = context.Served().config;
  Require(config.keep_alive == 1 && config.keep_alive_idle_timeout_ms > 15'000,
          "the server keeps idle connections longer than its clients do");
}

int main() {
  TestCheckOnly();
  TestModelOwnership();
  TestServerOptions();
  TestModalityErrors();
  TestTextErrors();
  TestProviderOptions();
  TestStopEndsPairWatch();
  TestIdleConnectionsOutliveClientPools();
  std::cout << "serve_launch_test passed\n";
  return 0;
}
