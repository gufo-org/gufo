// `gufo serve embedding|rerank|decision` and `gufo decide` as a process, with
// models that need no weights. services_program_test.py runs it. `main` comes
// from gufo_rust, as in gufo.
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "gufo/ext/memory_need.hpp"
#include "gufo/ext/registry.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/platform/os/fs.hpp"
#include "src/serving/launch/serve_launch.hpp"
#include "src/serving/program/model/cpp/cli_host.hpp"
#include "src/serving/program/model/cpp/loaded_text.hpp"
#include "src/serving/program/model/cpp/program_host.hpp"
#include "src/serving/program/model/cpp/serve_request.hpp"
#include "src/serving/program/model/cpp/video_host.hpp"
#include "tests/cli/src/serve/fake_model.hpp"

void Decide(GufoCliRegistry* registry, const GufoCliDecideRequest* request,
            void* context, GufoCliDecisionRunFn run, GufoCliOut out) noexcept;

namespace {

using namespace gufo;
using fake::Cancel;
using fake::Obey;
using fake::Tell;
using fake::Unload;

/// The directory of the model that loads.
std::string loaded;

/// The runner's own name, without one in `unnamed`.
std::string NameOf(std::string_view name) {
  return loaded == "unnamed" ? std::string() : std::string(name);
}

struct Embedder : ext::EmbeddingRunner {
  ext::EmbeddingStatus EmbedInputs(
      const std::vector<ext::EmbeddingInput>& inputs, const Cancel& cancelled,
      ext::EmbeddingBatch* batch, std::string* error,
      const ext::EmbeddingRequestOptions&) override {
    const std::string& task = inputs.front().content.front().value;
    unload.Keep(cancelled);
    if (!Obey(task, cancelled, &lost))
      return ext::EmbeddingStatus::kCancelled;
    if (lost)
      return ext::EmbeddingStatus::kDeviceLost;
    if (task == "fail") {
      *error = "the graph failed";
      return ext::EmbeddingStatus::kFailed;
    }
    for (const auto& input : inputs) {
      batch->embeddings.push_back({0.6F, 0.8F});
      batch->token_counts.push_back(input.content.front().value.size());
    }
    return ext::EmbeddingStatus::kOk;
  }
  bool device_lost() const noexcept override { return lost; }
  bool lost{false};
  Unload unload;
};

struct Reranker : ext::RerankRunner {
  ext::RerankStatus Rerank(const ext::RerankInput& query,
                           std::span<const ext::RerankInput> documents,
                           const Cancel& cancelled, ext::RerankScores* scores,
                           std::string* error,
                           const ext::RerankRequestOptions&) override {
    const std::string& task = query.content.front().value;
    unload.Keep(cancelled);
    if (!Obey(task, cancelled, &lost))
      return ext::RerankStatus::kCancelled;
    if (lost)
      return ext::RerankStatus::kDeviceLost;
    if (task == "fail") {
      *error = "the graph failed";
      return ext::RerankStatus::kFailed;
    }
    for (const auto& document : documents) {
      const auto size = document.content.front().value.size();
      scores->scores.push_back(static_cast<float>(size) / 4.0F);
      scores->token_counts.push_back(size);
    }
    return ext::RerankStatus::kOk;
  }
  bool device_lost() const noexcept override { return lost; }
  std::string ModelId() const override { return NameOf("fake-reranker-model"); }
  bool lost{false};
  Unload unload;
};

struct Decider : ext::DecisionRunner {
  json::Value Decide(const json::Value& request) override {
    const auto* found = request.find("do");
    const std::string task =
        found != nullptr && found->is_string() ? found->str() : "answer";
    bool lost = false;
    // A decision runner gets no cancellation.
    Obey(task, [] { return true; }, &lost);
    if (task == "refuse")
      throw std::invalid_argument("questions: is required");
    if (task == "silent")
      throw std::runtime_error("");
    if (task == "list" || task == "null")
      return json::parse(task == "list" ? "[1,2]" : "null");
    if (task == "print")
      std::cout << "printed by the model\n";
    auto answer = json::Value::object();
    answer["model"] = "the runner's own";
    answer["request"] = request;
    return answer;
  }
  bool Multimodal() const override { return loaded != "unnamed"; }
  std::string ModelId() const override { return NameOf("fake-decision-model"); }
  Unload unload;
};

/// The directory's name says how the load goes.
template<typename Runner, typename Base, typename Options>
std::unique_ptr<Base> Load(const Options& options, std::string* error) {
  const auto name =
      std::filesystem::path(options.model_root).filename().string();
  if (name == "broken")
    throw std::runtime_error("the load threw");
  if (name == "refused") {
    *error = "weights are missing";
    return nullptr;
  }
  // What the model says it needs, in GiB, how much of it has no room on the
  // GPU, what its first request takes on top, and how much more of it is host
  // memory.
  if (std::ifstream need(std::filesystem::path(options.model_root) / "need");
      need) {
    std::uint64_t gib = 0;
    std::uint64_t managed = 0;
    std::uint64_t later = 0;
    std::uint64_t host = 0;
    need >> gib >> managed >> later >> host;
    ext::AnnounceNeed({.weight_bytes = gib << 30,
                       .managed_bytes = managed << 30,
                       .host_bytes = host << 30,
                       .later_bytes = later << 30,
                       .error_bytes = 0});
  }
  // Until the test adds the file.
  while (name.starts_with("waits") &&
         !std::filesystem::exists(std::filesystem::path(options.model_root) /
                                  "go"))
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  std::string details =
      " options=" + std::to_string(options.provider_options.size());
  if constexpr (std::is_same_v<Options, ext::DecisionRunnerOptions>)
    details += " projector=" + options.projector_path +
               " context=" + std::to_string(options.maximum_context_tokens);
  Tell("loaded " + name + details);
  loaded = name;
  return std::make_unique<Runner>();
}

const bool kRegistered = [] {
  const auto known = [](std::string_view root) {
    return !root.ends_with("unknown") && !root.ends_with("long");
  };
  const auto resolve = [](std::string_view root, std::string* error) {
    *error = "tokenizer.json is missing";
    return !root.ends_with("incomplete");
  };
  ext::RegisterEmbeddingProvider(
      {.id = "fake-embedder",
       .probe = known,
       .create_with_options =
           Load<Embedder, ext::EmbeddingRunner, ext::EmbeddingRunnerOptions>});
  ext::RegisterRerankProvider(
      {.id = "fake-reranker",
       .probe = known,
       .resolve = resolve,
       .create_with_options =
           Load<Reranker, ext::RerankRunner, ext::RerankRunnerOptions>});
  ext::RegisterDecisionProvider(
      {.id = "fake-decider",
       .probe = known,
       .resolve = resolve,
       .create =
           Load<Decider, ext::DecisionRunner, ext::DecisionRunnerOptions>});
  // A model with its own default context; the one above keeps the host's.
  ext::RegisterDecisionProvider(
      {.id = "fake-long-decider",
       .probe = [](std::string_view root) { return root.ends_with("long"); },
       .create = Load<Decider, ext::DecisionRunner, ext::DecisionRunnerOptions>,
       .default_context_tokens = 16384});
  fake::RegisterMediaModels();
  fake::RegisterVisionModels();
  return true;
}();

/// Stands in for the callbacks of the other commands.
template<typename>
struct Unused;
template<typename R, typename... Args>
struct Unused<R (*)(Args...)> {
  static R Call(Args...) { std::abort(); }
};
template<typename... Callbacks>
void FillAll(Callbacks&... callbacks) {
  ((callbacks = &Unused<Callbacks>::Call), ...);
}

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

}  // namespace

void gufo::ext::RegisterBuiltExtensions(gufo::ext::Registry& registry) {
  registry.BeginExtension({.name = "fixture", .version = "1", .source = ""});
  const auto add = [&](std::string id, Capability capability,
                       std::vector<std::string> commands) {
    registry.AddProvider(
        {.id = std::move(id),
         .capability = capability,
         .options = {{"--fake-size", OptionType::kInteger, std::move(commands),
                      "What the runner reports"}}});
  };
  add("fake-embedder", Capability::kEmbeddings, {"serve embedding"});
  add("fake-reranker", Capability::kRerank, {"serve rerank"});
  add("fake-decider", Capability::kDecision, {"serve decision", "decide"});
  add("fake-illustrator", Capability::kImageGeneration, {"serve image"});
  fake::ListMediaModels(registry);
}

std::filesystem::path gufo::cli::DefaultH3SourceManifest() {
  return "pinned.json";
}

void GufoCliArgument(const char* argument, void* context,
                     GufoCliArgumentFn add) noexcept {
  add(context, reinterpret_cast<const std::uint8_t*>(argument),
      std::string_view(argument).size());
}

std::int32_t GufoCliWithHost(void* context, GufoCliRunFn run) noexcept {
  GufoExtensionConfig config{};
  const GufoExtensionHost extensions{};
  GufoCliTranscribeHost transcribe{};
  auto& t = transcribe;
  FillAll(t.create, t.probe, t.find, t.load, t.run, t.facts, t.live_audio,
          t.live_open, t.live_push, t.live_finish, t.live_text, t.free,
          t.native);
  GufoCliHost host{
      .release_version = Bytes("test"),
      .revision = Bytes("test"),
      .text = &cli::kTextHost,
      .extension_config = &config,
      .extension_host = &extensions,
      .model = {
          .list_extensions =
              +[](void* list, GufoCliExtensionListingFn result) {
                const GufoCliExtensionListing none{};
                result(list, &none);
              },
          .open_registry = cli::OpenRegistry,
          .close_registry = cli::CloseRegistry,
          .provider_options = cli::ListProviderOptions,
          .transcribe = &transcribe,
          .prepare_serve_process = +[] { server::PrepareServeProcess(); },
          .open_server = cli::OpenServer,
          .close_server = cli::CloseServer,
          .stderr_is_terminal = +[] { return false; },
          .decide = Decide,
          .flush_output = cli::FlushOutput,
      },
  };
  // Only for peers_program_test.py, which needs a short beat: other tests run
  // beside each other and must not meet.
  static GufoCliPeersHost peers = cli::PeersHost();
  if (const char* beat = std::getenv("GUFO_TEST_PEERS_BEAT_MS")) {
    peers.beat_ms = static_cast<std::uint32_t>(std::stoul(beat));
    host.model.peers = &peers;
    constexpr const char* kNoCgroupFiles = "/dev/null";
    static const std::string cgroups =
        std::getenv("GUFO_TEST_PEERS_CGROUP_ROOT")
            ? std::getenv("GUFO_TEST_PEERS_CGROUP_ROOT")
            : kNoCgroupFiles;
    peers.cgroup_root = {reinterpret_cast<const std::uint8_t*>(cgroups.data()),
                         cgroups.size()};
    static const std::string data = platform::UserDataDirectory().string();
    config.user_data_directory = {
        reinterpret_cast<const std::uint8_t*>(data.data()), data.size()};
    // A machine of its own, as nothing else is known of the real one.
    if (std::getenv("GUFO_TEST_PEERS_AVAILABLE_GIB"))
      peers.machine = [](GufoCliPeersMachine* found) noexcept {
        const auto available =
            std::stoull(std::getenv("GUFO_TEST_PEERS_AVAILABLE_GIB"));
        *found = {.total_bytes = std::uint64_t{128} << 30,
                  .available_bytes = available << 30,
                  .gpu_used_bytes = 0,
                  .gpu_free_bytes = available << 30,
                  .hidden_cache =
                      std::getenv("GUFO_TEST_PEERS_HIDDEN_CACHE") != nullptr};
        return true;
      };
  }
  FillAll(host.model.disable_extension_modules, host.model.video_preset,
          host.model.video_reference_frames, host.model.video_describe,
          host.model.video_generate, host.model.exit_on_signal,
          host.model.probe_hip, host.model.probe_speak,
          host.model.catch_interrupt, host.model.interrupted,
          host.model.speak_driver, host.model.read_memory,
          host.model.measure_bandwidth, host.model.measure_allocation,
          host.model.diagnose_machine);
  return run(context, &host);
}
