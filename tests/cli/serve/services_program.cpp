// `gufo serve embedding|rerank|decision` and `gufo decide` as a process, with
// models that need no weights. services_program_test.py runs it. `main` comes
// from gufo_rust, as in gufo.
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/cli/cli_host.hpp"
#include "src/cli/program_host.hpp"
#include "src/cli/serve/serve_request.hpp"
#include "src/cli/text/text_model.hpp"
#include "src/cli/video/video.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/launch/serve_launch.hpp"

GufoCliDecisionService* DecideCreate(GufoCliRegistry* registry,
                                     const GufoCliDecideRequest* request,
                                     void* context,
                                     GufoCliDecisionResultFn result) noexcept;
void Decide(GufoCliDecisionService* service, GufoCliBytes body, void* context,
            GufoCliDecisionResultWithTimingFn result) noexcept;
void DecideClose(GufoCliDecisionService* service) noexcept;

namespace {

using namespace gufo;
using Cancel = std::function<bool()>;

/// The test waits for these lines.
void Tell(std::string_view what) {
  server::Logger::Error("model", what);
}

/// Does what the text of a request asks; false when it was cancelled.
bool Obey(const std::string& task, const Cancel& cancelled, bool* lost) {
  Tell("began " + task);
  if (task == "throw")
    throw std::runtime_error("the runner threw");
  if (task == "lose")
    *lost = true;
  // Until the client or the server gives up.
  while (task == "wait" && !cancelled())
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  if (task == "wait") {
    Tell("cancelled " + task);
    return false;
  }
  // A runner that does not look at its cancellation.
  if (task == "hold")
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
  Tell("finished " + task);
  return true;
}

/// The directory of the model that loads.
std::string loaded;

/// The runner's own name, without one in `unnamed`.
std::string NameOf(std::string_view name) {
  return loaded == "unnamed" ? std::string() : std::string(name);
}

struct Unload {
  ~Unload() {
    // A runner may keep the check of a request, and ask after it ended.
    if (kept)
      (void)kept();
    Tell("unloaded");
  }
  void Keep(const Cancel& cancelled) {
    const std::lock_guard lock(mutex);
    kept = cancelled;
  }
  std::mutex mutex;
  Cancel kept;
};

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
    return !root.ends_with("unknown");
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

// As src/cli/program_host.cpp: an exception ends the process.
std::int32_t Serve(GufoCliRegistry* registry,
                   const GufoCliServeRequest* request,
                   bool* print_usage) noexcept {
  const auto result =
      server::RunServer(registry->registry, cli::ServeConfigOf(*request));
  *print_usage = result.print_usage;
  cli::FlushOutput();
  return result.exit_code;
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
}

// Only video servers read it.
std::filesystem::path gufo::cli::DefaultH3SourceManifest() {
  std::abort();
}

void GufoCliArgument(const char* argument, void* context,
                     GufoCliArgumentFn add) noexcept {
  add(context, reinterpret_cast<const std::uint8_t*>(argument),
      std::string_view(argument).size());
}

std::int32_t GufoCliWithHost(void* context, GufoCliRunFn run) noexcept {
  const GufoExtensionConfig config{};
  const GufoExtensionHost extensions{};
  GufoCliTranscribeHost transcribe{};
  auto& t = transcribe;
  FillAll(t.create, t.load, t.run, t.facts, t.live_audio, t.live_open,
          t.live_push, t.live_finish, t.live_text, t.free, t.catch_interrupt,
          t.interrupted, t.native);
  GufoCliHost host{
      .release_version = Bytes("test"),
      .revision = Bytes("test"),
      .list_extensions =
          +[](void* list, GufoCliExtensionListingFn result) {
            const GufoCliExtensionListing none{};
            result(list, &none);
          },
      .text = &cli::kTextHost,
      .extension_config = &config,
      .extension_host = &extensions,
      .open_registry = cli::OpenRegistry,
      .close_registry = cli::CloseRegistry,
      .provider_options = cli::ListProviderOptions,
      .parse_float = cli::ParseFloat,
      .transcribe = &transcribe,
      .parse_float_chars = cli::ParseFloatChars,
      .prepare_serve_process = +[] { server::PrepareServeProcess(); },
      .serve = Serve,
      .stderr_is_terminal = +[] { return false; },
      .decide_create = DecideCreate,
      .decide_stream = Decide,
      .decide_close = DecideClose,
  };
  FillAll(host.disable_extension_modules, host.video_preset,
          host.video_describe, host.video_generate, host.exit_on_signal,
          host.probe_hip, host.probe_speak, host.speak_driver,
          host.diagnose_collect, host.diagnose_machine);
  return run(context, &host);
}
