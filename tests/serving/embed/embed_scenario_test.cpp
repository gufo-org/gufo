// Runs fixed scenarios through the embedding and rerank services, their HTTP
// handlers and their `gufo serve` launchers with injected runners and
// providers, and compares the transcript with embed_scenarios.golden. The
// golden was recorded from the C++ services that the gufo-embed crate
// replaced. `--record` prints a new one.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <regex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/serving/api/embeddings_api.hpp"
#include "src/serving/api/rerank_api.hpp"
#include "src/serving/embed/cpp/embed_serve_launch.hpp"
#include "src/serving/launch/serve_launch_context.hpp"

namespace {

namespace fs = std::filesystem;
namespace server = gufo::server;
using gufo::ext::EmbeddingBatch;
using gufo::ext::EmbeddingInput;
using gufo::ext::EmbeddingPart;
using gufo::ext::EmbeddingRequestOptions;
using gufo::ext::EmbeddingStatus;
using gufo::ext::RerankInput;
using gufo::ext::RerankRequestOptions;
using gufo::ext::RerankScores;
using gufo::ext::RerankStatus;
using Cancel = std::function<bool()>;
using Type = EmbeddingPart::Type;

#if defined(ENGINE_ENABLE_HIP)
constexpr bool kHip = true;
#else
constexpr bool kHip = false;
#endif

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

std::ostringstream transcript;

void Section(std::string_view name) {
  transcript << "=== " << name << " ===\n";
}

/// Metrics without the samples that depend on the clock.
std::string Stable(const std::string& metrics) {
  std::istringstream lines(metrics);
  std::string out;
  for (std::string line; std::getline(lines, line);) {
    const bool timed =
        line.find("_request_seconds_bucket") != std::string::npos ||
        line.find("_request_seconds_sum") != std::string::npos;
    if (timed)
      line = line.substr(0, line.rfind(' ')) + " <time>";
    out += line + '\n';
  }
  return out;
}

/// The samples that are not zero, one line.
std::string Counts(const std::string& metrics) {
  std::istringstream lines(Stable(metrics));
  std::string out;
  for (std::string line; std::getline(lines, line);) {
    if (line.starts_with('#') || line.ends_with(" 0") ||
        line.ends_with("<time>"))
      continue;
    out += " | " + line;
  }
  return out;
}

EmbeddingInput Text(std::string text) {
  return {.content = {{Type::kText, std::move(text)}}};
}

Cancel After(int polls) {
  return [left = polls]() mutable { return left-- <= 0; };
}

// ---- Services ----

using EmbedRunner = server::EmbeddingServiceOptions::Runner;

/// One vector per input, of its first text's length and two constants.
EmbeddingStatus Embed(const std::vector<EmbeddingInput>& inputs,
                      const EmbeddingRequestOptions&, EmbeddingBatch* batch,
                      std::string*) {
  for (const auto& input : inputs) {
    const auto size = static_cast<float>(input.content.front().value.size());
    batch->embeddings.push_back({size, 0.1F, -0.3F, 1.0F / 3.0F});
    batch->token_counts.push_back(input.content.front().value.size() + 2);
  }
  return EmbeddingStatus::kOk;
}

EmbedRunner Returns(EmbeddingStatus status, std::string message,
                    double queue_ms = -1.0) {
  return
      [=](const auto&, const auto&, EmbeddingBatch* batch, std::string* error) {
        batch->failed_index = 1;
        batch->queue_ms = queue_ms;
        *error = message;
        return status;
      };
}

EmbedRunner Gives(std::vector<std::vector<float>> vectors,
                  std::vector<std::size_t> tokens) {
  return [=](const auto&, const auto&, EmbeddingBatch* batch, std::string*) {
    batch->embeddings = vectors;
    batch->token_counts = tokens;
    return EmbeddingStatus::kOk;
  };
}

struct Embeddings {
  EmbedRunner runner{Embed};
  int calls{0};
  server::EmbeddingService service;

  explicit Embeddings(server::EmbeddingServiceOptions options = Options())
      : service(With(std::move(options))) {}

  static server::EmbeddingServiceOptions Options() {
    return {.model_root = {},
            .provider_options = {},
            .validate_model = false,
            .model_id = "embed-test",
            .model_aliases = {"embed-alias", "embed-\"quoted\""},
            .prompts = {{"query", "q: "}, {"document", "d: "}},
            .default_prompt_name = {},
            .runner = {}};
  }

  server::EmbeddingServiceOptions With(
      server::EmbeddingServiceOptions options) {
    options.runner = [this](const std::vector<EmbeddingInput>& inputs,
                            const EmbeddingRequestOptions& request,
                            EmbeddingBatch* batch, std::string* error) {
      ++calls;
      return runner(inputs, request, batch, error);
    };
    return options;
  }

  void Call(std::string_view name, std::vector<EmbeddingInput> inputs,
            const Cancel& cancelled = {}, std::size_t truncate_to = 0) {
    EmbeddingBatch batch;
    std::string error;
    transcript << name << ": ";
    try {
      const auto status = service.EmbedInputs(inputs, cancelled, &batch, &error,
                                              {}, truncate_to);
      transcript << "status=" << static_cast<int>(status);
    } catch (const std::exception& thrown) {
      transcript << "threw=" << thrown.what();
    } catch (...) {
      transcript << "threw something else";
    }
    transcript << " calls=" << std::exchange(calls, 0)
               << " vectors=" << batch.embeddings.size()
               << " failed_index=" << batch.failed_index
               << " queue_ms=" << batch.queue_ms << " error='" << error
               << "' lost=" << service.device_lost()
               << Counts(service.RenderMetrics()) << '\n';
  }
};

template<typename Service>
void Describe(std::string_view name, const Service& service) {
  transcript << name << ": ready=" << service.ready() << " id='"
             << service.model_id() << "' aliases=";
  for (const auto& alias : service.model_aliases())
    transcript << '[' << alias << ']';
  transcript << " backend=" << service.backend_name() << " error='"
             << service.initialization_error() << "' serves=";
  for (const std::string_view asked :
       {"", "embed-test", "embed-alias", "Embed-alias", "embeddinggemma-2",
        "rerank-test", "rerank-alias", "rerank"})
    transcript << service.serves_model(asked);
  transcript << '\n';
}

void EmbeddingServices() {
  Section("embedding service");
  Embeddings embed;
  Describe("service", embed.service);
  transcript << Stable(embed.service.RenderMetrics());
  embed.Call("two texts", {Text("a"), Text("bcd")});
  embed.Call("every modality", {{.content = {{Type::kText, "caption"},
                                             {Type::kImage, "i"},
                                             {Type::kAudio, "a"},
                                             {Type::kVideo, "v"},
                                             {Type::kImage, "i"}}}});
  embed.Call("no inputs", {});
  embed.Call("cancelled before", {Text("a")}, After(0));
  embed.Call("cancelled after", {Text("a")}, After(1));
  embed.Call("polls that never cancel", {Text("a")}, After(2));
  embed.Call("cancelled without inputs", {}, After(0));
  embed.Call("cancellation throws", {Text("a")},
             []() -> bool { throw std::runtime_error("cancel threw"); });
  embed.Call("cancellation throws after the run", {Text("a")},
             [polls = 0]() mutable -> bool {
               if (polls++ == 0)
                 return false;
               throw std::runtime_error("late cancel threw");
             });
  const std::pair<EmbeddingStatus, std::string_view> statuses[] = {
      {EmbeddingStatus::kCancelled, "runner cancelled"},
      {EmbeddingStatus::kInputTooLong, "runner too long"},
      {EmbeddingStatus::kInvalidInput, "runner invalid"},
      {EmbeddingStatus::kInvalidAudioInput, "runner audio"},
      {EmbeddingStatus::kInvalidVideoInput, "runner video"},
      {EmbeddingStatus::kFailed, "runner failed"},
  };
  for (const auto& [status, message] : statuses) {
    embed.runner = Returns(status, std::string(message), 300.0);
    embed.Call(message, {Text("a"), Text("b")});
  }
  embed.runner = Returns(EmbeddingStatus::kFailed, "", 0.0);
  embed.Call("runner failed silently, no wait", {Text("a")});
  embed.runner = [](const auto&, const auto&, EmbeddingBatch* batch,
                    std::string*) -> EmbeddingStatus {
    batch->queue_ms = 5.0;
    throw std::runtime_error("runner threw");
  };
  embed.Call("runner throws", {Text("a")});
  embed.runner = [](const auto&, const auto&, EmbeddingBatch*,
                    std::string*) -> EmbeddingStatus { throw 7; };
  embed.Call("runner throws a number", {Text("a")});

  embed.runner = Gives({{1.0F}}, {3, 4});
  embed.Call("a vector missing", {Text("a"), Text("b")});
  embed.runner = Gives({{1.0F}, {1.0F}}, {3});
  embed.Call("a token count missing", {Text("a"), Text("b")});
  embed.runner = Gives({{1.0F}, {1.0F}, {1.0F}}, {1, 1, 1});
  embed.Call("a vector too many", {Text("a"), Text("b")});
  embed.runner = Gives({{1.0F}, {}}, {1, 1});
  embed.Call("an empty vector", {Text("a"), Text("b")});
  for (const float value : {kNan, kInf, -kInf}) {
    embed.runner = Gives({{1.0F, 2.0F, 3.0F, value}}, {1});
    embed.Call("a non-finite value", {Text("a")});
  }
  embed.runner = Gives({{}, {kNan}}, {1, 1});
  embed.Call("empty before non-finite", {Text("a"), Text("b")});
  embed.runner = Gives({{0.0F, 0.0F, 1.0F}}, {1});
  embed.Call("a prefix without a norm", {Text("a")}, {}, 2);
  embed.Call("a prefix with a norm", {Text("a")}, {}, 3);
  embed.Call("a prefix past the end", {Text("a")}, {}, 9);
  embed.runner = Gives({{1e-30F, 1.0F}}, {1});
  embed.Call("a tiny prefix", {Text("a")}, {}, 1);
  embed.runner = Gives({{std::numeric_limits<float>::max(), 1.0F}}, {1});
  embed.Call("a huge prefix", {Text("a")}, {}, 1);

  embed.runner = Returns(EmbeddingStatus::kDeviceLost, "lost", 1500.0);
  embed.Call("device lost", {Text("a")});
  embed.runner = Embed;
  embed.Call("after the loss", {Text("a")});
  embed.Call("after the loss, no inputs", {});
  transcript << Stable(embed.service.RenderMetrics());

  auto options = Embeddings::Options();
  options.model_id.clear();
  options.model_aliases.clear();
  Describe("default id", Embeddings(options).service);
  options.default_prompt_name = "query";
  Embeddings prompted(options);
  const auto named = [&](const std::string& name) {
    const auto prefix = prompted.service.prompt(name);
    return prefix ? "'" + std::string(*prefix) + "'" : "none";
  };
  transcript << "default prompt '" << prompted.service.default_prompt_name()
             << "' query=" << named("query")
             << " document=" << named("document") << " Query=" << named("Query")
             << " empty=" << named("") << '\n';
  options.default_prompt_name = "missing";
  Embeddings unknown(options);
  Describe("unknown default prompt", unknown.service);
  unknown.Call("call when not ready", {Text("a")});
  unknown.Call("no inputs when not ready", {}, After(0));
  options.validate_model = true;
  options.model_root = "no-such-model";
  Embeddings invalid(options);
  Describe("invalid model", invalid.service);
  invalid.Call("call on an invalid model", {Text("a")});
}

using RankRunner = server::RerankServiceOptions::Runner;

RerankStatus Score(const RerankInput&, std::span<const RerankInput> documents,
                   const RerankRequestOptions&, const Cancel&,
                   RerankScores* scores, std::string*) {
  for (const auto& document : documents) {
    const auto size = document.content.front().value.size();
    scores->scores.push_back(static_cast<float>(size) / 3.0F);
    scores->token_counts.push_back(size + 2);
  }
  return RerankStatus::kOk;
}

RankRunner Scores(std::vector<float> values, std::vector<std::size_t> tokens) {
  return [=](const auto&, auto, const auto&, const auto&, RerankScores* scores,
             std::string*) {
    scores->scores = values;
    scores->token_counts = tokens;
    return RerankStatus::kOk;
  };
}

struct Reranker {
  RankRunner runner{Score};
  int calls{0};
  server::RerankService service;

  explicit Reranker(server::RerankServiceOptions options = Options())
      : service(With(std::move(options))) {}

  static server::RerankServiceOptions Options() {
    return {.model_root = {},
            .provider_options = {},
            .validate_model = false,
            .model_id = "rerank-test",
            .model_aliases = {"rerank-alias"},
            .runner = {}};
  }

  server::RerankServiceOptions With(server::RerankServiceOptions options) {
    options.runner =
        [this](const RerankInput& query, std::span<const RerankInput> documents,
               const RerankRequestOptions& request, const Cancel& cancelled,
               RerankScores* scores, std::string* error) {
          ++calls;
          return runner(query, documents, request, cancelled, scores, error);
        };
    return options;
  }

  void Call(std::string_view name, const std::vector<std::string>& texts,
            const Cancel& cancelled = {}) {
    std::vector<RerankInput> documents;
    for (const auto& text : texts)
      documents.push_back({Text(text).content});
    // The service clears what a caller left in the result.
    RerankScores scores{.scores = {9.0F}, .token_counts = {9}};
    std::string error;
    transcript << name << ": ";
    try {
      const auto status = service.Rerank({Text("q").content}, documents,
                                         cancelled, &scores, &error);
      transcript << "status=" << static_cast<int>(status);
    } catch (const std::exception& thrown) {
      transcript << "threw=" << thrown.what();
    } catch (...) {
      transcript << "threw something else";
    }
    transcript << " calls=" << std::exchange(calls, 0)
               << " scores=" << scores.scores.size()
               << " failed_index=" << scores.failed_index << " error='" << error
               << "' lost=" << service.device_lost()
               << Counts(service.RenderMetrics()) << '\n';
  }
};

void RerankServices() {
  Section("rerank service");
  Reranker rank;
  Describe("service", rank.service);
  transcript << Stable(rank.service.RenderMetrics());
  rank.Call("two documents", {"a", "bcd"});
  rank.Call("no documents", {});
  rank.Call("cancelled before", {"a"}, After(0));
  rank.Call("cancelled after", {"a"}, After(1));
  rank.Call("polls that never cancel", {"a"}, After(2));
  rank.Call("cancellation throws", {"a"},
            []() -> bool { throw std::runtime_error("cancel threw"); });
  const std::pair<RerankStatus, std::string_view> statuses[] = {
      {RerankStatus::kCancelled, "runner cancelled"},
      {RerankStatus::kInputTooLong, "runner too long"},
      {RerankStatus::kInvalidInput, "runner invalid"},
      {RerankStatus::kUnsupportedInput, "runner unsupported"},
      {RerankStatus::kFailed, "runner failed"},
  };
  for (const auto& [status, message] : statuses) {
    rank.runner = [status, message](const auto&, auto, const auto&, const auto&,
                                    RerankScores* scores, std::string* error) {
      scores->failed_index = 1;
      *error = message;
      return status;
    };
    rank.Call(message, {"a", "b"});
  }
  rank.runner = [](const auto&, auto, const auto&, const auto&, RerankScores*,
                   std::string*) -> RerankStatus {
    throw std::runtime_error("runner threw");
  };
  rank.Call("runner throws", {"a"});
  rank.runner = Scores({1.0F}, {1, 2});
  rank.Call("a score missing", {"a", "b"});
  rank.runner = Scores({1.0F, 2.0F}, {1});
  rank.Call("a token count missing", {"a", "b"});
  for (const float value : {kNan, kInf, -kInf}) {
    rank.runner = Scores({1.0F, value}, {1, 2});
    rank.Call("a non-finite score", {"a", "b"});
  }
  rank.runner = [](const auto&, auto, const auto&, const auto&, RerankScores*,
                   std::string* error) {
    *error = "lost";
    return RerankStatus::kDeviceLost;
  };
  rank.Call("device lost", {"a"});
  rank.runner = Score;
  rank.Call("after the loss", {"a"});
  rank.Call("after the loss, no documents", {});
  transcript << Stable(rank.service.RenderMetrics());

  auto options = Reranker::Options();
  options.model_id.clear();
  options.model_aliases.clear();
  Describe("default id", Reranker(options).service);
  options.model_root = "models/some-reranker";
  Describe("id from the directory", Reranker(options).service);
  options.model_root = "models/some-reranker/";
  Describe("id from a trailing slash", Reranker(options).service);
  options.model_root = "models/some-reranker";
  options.validate_model = true;
  Reranker invalid(options);
  Describe("invalid model", invalid.service);
  invalid.Call("call on an invalid model", {"a"});
}

// ---- HTTP handlers ----

void Answer(std::string_view name, const server::HttpResponse& response) {
  transcript << name << ": " << response.status << ' ' << response.reason;
  for (const auto& [key, value] : response.headers)
    transcript << " {" << key << ": " << value << '}';
  transcript << "\n  body: " << response.body
             << "\n  log: " << response.log_details << '\n';
}

void EmbeddingRoutes() {
  Section("embedding routes");
  auto options = Embeddings::Options();
  options.default_prompt_name = "document";
  Embeddings embed(options);
  const auto post = [&](std::string_view name, std::string body,
                        std::string path = "/v1/embeddings",
                        Cancel cancelled = {}) {
    server::HttpRequest request;
    request.method = "POST";
    request.path = std::move(path);
    request.body = std::move(body);
    request.is_cancelled = std::move(cancelled);
    try {
      Answer(name, server::HandleEmbeddingsApiRequest(request, embed.service));
    } catch (const std::exception& thrown) {
      transcript << name << ": threw " << thrown.what() << '\n';
    }
  };
  post("one text", R"({"input":"hello"})");
  post("two texts", R"({"model":"embed-alias","input":["a","bcd"]})");
  std::string many = R"({"input":["x")";
  for (int i = 0; i < 40; ++i)
    many += R"(,"x")";
  post("many texts", many + R"(],"dimensions":2})");
  post("dimensions", R"({"input":"hello","dimensions":2})");
  post("dimensions past the width", R"({"input":"hello","dimensions":999})");
  post("dimensions zero", R"({"input":"hello","dimensions":0})");
  post("dimensions negative", R"({"input":"hello","dimensions":-1})");
  post("base64", R"({"input":["a","bc"],"encoding_format":"base64"})");
  post("base64 with dimensions",
       R"({"input":"a","encoding_format":"base64","dimensions":3})");
  post("unknown encoding", R"({"input":"a","encoding_format":"int8"})");
  post("token array", R"({"input":[1,2,3]})");
  post("token arrays", R"({"input":[[1,2],[3]]})");
  post("empty text", R"({"input":""})");
  post("empty list", R"({"input":[]})");
  post("an empty text in a list", R"({"input":["a",""]})");
  post("no input", R"({})");
  post("not JSON", R"({"input":)");
  post("empty body", "");
  post("wrong model", R"({"model":"other","input":"a"})");
  post("prompt", R"({"input":"a","prompt_name":"query"})");
  post("unknown prompt", R"({"input":"a","prompt_name":"nope"})");
  post("native", R"({"content":"hello"})", "/embedding");
  post("native list", R"({"input":["a","bc"]})", "/embeddings");
  post("cancelled", R"({"input":"a"})", "/v1/embeddings", After(0));
  post("cancelled during the run", R"({"input":"a"})", "/v1/embeddings",
       After(1));
  server::HttpRequest get;
  get.method = "GET";
  get.path = "/v1/embeddings";
  Answer("GET", server::HandleEmbeddingsApiRequest(get, embed.service));
  embed.runner = Returns(EmbeddingStatus::kInputTooLong, "");
  post("too long", R"({"input":["a","b"]})");
  for (const auto status :
       {EmbeddingStatus::kInvalidInput, EmbeddingStatus::kInvalidAudioInput,
        EmbeddingStatus::kInvalidVideoInput, EmbeddingStatus::kFailed}) {
    embed.runner = Returns(status, "the runner's text");
    post("runner status", R"({"input":"a"})");
    embed.runner = Returns(status, "");
    post("runner status without a text", R"({"input":"a"})");
  }
  embed.runner = Gives({{0.0F, 1.0F}}, {1});
  post("no prefix norm", R"({"input":"a","dimensions":1})");
  embed.runner = [](const auto&, const auto&, EmbeddingBatch*,
                    std::string*) -> EmbeddingStatus {
    throw std::runtime_error("runner threw");
  };
  post("runner throws", R"({"input":"a"})");
  embed.runner = Returns(EmbeddingStatus::kDeviceLost, "");
  post("device lost", R"({"input":"a"})");
  post("after the loss", R"({"input":"a"})");
  transcript << Counts(embed.service.RenderMetrics()) << '\n';
}

void RerankRoutes() {
  Section("rerank routes");
  Reranker rank;
  const auto post = [&](std::string_view name, std::string body,
                        Cancel cancelled = {}) {
    server::HttpRequest request;
    request.method = "POST";
    request.path = "/v1/rerank";
    request.body = std::move(body);
    request.is_cancelled = std::move(cancelled);
    try {
      Answer(name, server::HandleRerankApiRequest(request, rank.service));
    } catch (const std::exception& thrown) {
      transcript << name << ": threw " << thrown.what() << '\n';
    }
  };
  const std::string asked = R"({"query":"q","documents":["a","abcd","ab"])";
  post("documents", asked + "}");
  post("top_n", asked + R"(,"top_n":1,"return_documents":true})");
  post("texts", R"({"query":"q","texts":["a","bc"],"return_text":true})");
  post("no documents", R"({"query":"q","documents":[]})");
  post("wrong model", R"({"model":"other","query":"q","documents":["a"]})");
  std::string many = R"({"query":"q","top_n":1,"documents":["x")";
  for (std::size_t i = 1; i < server::RerankService::kMaxDocuments; ++i)
    many += R"(,"x")";
  post("the most documents", many + "]}");
  post("too many documents", many + R"(,"x"]})");
  post("cancelled", asked + "}", After(0));
  for (const auto status :
       {RerankStatus::kInputTooLong, RerankStatus::kInvalidInput,
        RerankStatus::kUnsupportedInput, RerankStatus::kFailed,
        RerankStatus::kDeviceLost, RerankStatus::kOk}) {
    rank.runner = [status](const auto&, auto, const auto&, const auto&,
                           RerankScores* scores, std::string* error) {
      scores->failed_index = 2;
      *error = "the runner's text";
      return status;
    };
    post("runner status", asked + "}");
  }
  transcript << Counts(rank.service.RenderMetrics()) << '\n';
}

// ---- `gufo serve` ----

/// What the fake providers answer.
struct Provider {
  bool probe{true};
  bool create{true};
  bool throws{false};
  std::string resolve;
  std::string id;
} provider;

struct FakeEmbedder : gufo::ext::EmbeddingRunner {
  // In the log, so that a failed launch shows what it unloads and when.
  ~FakeEmbedder() override { std::clog << "runner unloaded\n"; }
  EmbeddingStatus EmbedInputs(const std::vector<EmbeddingInput>& inputs,
                              const Cancel&, EmbeddingBatch* batch,
                              std::string* error,
                              const EmbeddingRequestOptions& request) override {
    // A runner can notice the loss while it still answers.
    lost = inputs.size() == 2;
    return Embed(inputs, request, batch, error);
  }
  bool device_lost() const noexcept override { return lost; }
  bool lost{false};
};

struct FakeReranker : gufo::ext::RerankRunner {
  ~FakeReranker() override { std::clog << "runner unloaded\n"; }
  RerankStatus Rerank(const RerankInput& query,
                      std::span<const RerankInput> documents,
                      const Cancel& cancelled, RerankScores* scores,
                      std::string* error,
                      const RerankRequestOptions& request) override {
    lost = documents.size() == 2;
    return Score(query, documents, request, cancelled, scores, error);
  }
  bool device_lost() const noexcept override { return lost; }
  std::string ModelId() const override { return provider.id; }
  bool lost{false};
};

template<typename Runner, typename Base, typename Options>
std::unique_ptr<Base> Create(const Options& options, std::string* error) {
  transcript << "  create root="
             << (options.model_root.empty() ? "none" : "set")
             << " options=" << options.provider_options.size() << '\n';
  if (provider.throws)
    throw std::runtime_error("provider threw");
  if (!provider.create) {
    *error = "weights are missing";
    return nullptr;
  }
  return std::make_unique<Runner>();
}

/// Runs `launch` and records its result and what it logged, in order.
template<typename Config, typename Launch>
void Serve(std::string_view name, Config config, Launch launch,
           const fs::path& base, server::ServeServerConfig shared = {},
           bool check_only = false, std::vector<std::string> tokens = {}) {
  const bool rerank = std::is_same_v<Config, server::RerankServeConfig>;
  transcript << name << ":\n";
  std::ostringstream captured;
  auto* cerr = std::cerr.rdbuf(captured.rdbuf());
  auto* clog = std::clog.rdbuf(captured.rdbuf());
  std::string result;
  std::string after;
  {
    gufo::ext::Registry registry;
    registry.BeginExtension({.name = "fake-extension"});
    registry.AddProvider({.id = "fake"});
    server::ServeLaunchContext context(
        registry, std::move(shared),
        {.command = rerank ? "serve rerank" : "serve embedding",
         .tokens = std::move(tokens)},
        check_only);
    try {
      const auto returned = launch(context, config);
      result = returned ? "exit=" + std::to_string(returned->exit_code) +
                              " usage=" + std::to_string(returned->print_usage)
                        : "serves";
    } catch (const std::exception& thrown) {
      result = "threw " + std::string(thrown.what());
    }
    if (result == "serves") {
      std::ostringstream outer;
      std::swap(transcript, outer);
      if (const auto& service = context.services().embeddings) {
        Describe("  service", *service);
        for (const std::size_t count : {1, 2, 1}) {
          EmbeddingBatch batch;
          std::string error;
          const auto status = service->EmbedInputs(
              std::vector<EmbeddingInput>(count, Text("a")), {}, &batch,
              &error);
          transcript << "  status=" << static_cast<int>(status) << " error='"
                     << error << "' lost=" << service->device_lost() << '\n';
        }
      }
      if (const auto& service = context.services().rerank) {
        Describe("  service", *service);
        for (const std::size_t count : {1, 2, 1}) {
          RerankScores scores;
          std::string error;
          const std::vector<RerankInput> documents(count, {Text("a").content});
          const auto status = service->Rerank({Text("q").content}, documents,
                                              {}, &scores, &error);
          transcript << "  status=" << static_cast<int>(status) << " error='"
                     << error << "' lost=" << service->device_lost() << '\n';
        }
      }
      std::swap(transcript, outer);
      after = outer.str();
    }
  }
  std::cerr.rdbuf(cerr);
  std::clog.rdbuf(clog);
  std::string log = captured.str();
  // The clock, this machine's memory and queues, and the scratch directory.
  log = std::regex_replace(
      log, std::regex(R"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d )"), "");
  log =
      std::regex_replace(log, std::regex(R"((\w+_(?:mib|ms|us))=\d+)"), "$1=N");
  // Other processes' queues can add a warning.
  log = std::regex_replace(
      log, std::regex(R"([^\n]*event=queue_budget_exceeded[^\n]*\n)"), "");
  log = std::regex_replace(log, std::regex(R"(event=queue_budget[^\n]*)"),
                           "event=queue_budget ...");
  // GPU memory fields depend on the build and the driver.
  log = std::regex_replace(log, std::regex(R"( (?:gpu|gtt)_\w+=N)"), "");
  std::ranges::replace(log, '\\', '/');
  const std::string root = base.generic_string();
  for (auto at = log.find(root); at != std::string::npos; at = log.find(root))
    log.replace(at, root.size(), "<base>");
  std::istringstream lines(log);
  for (std::string line; std::getline(lines, line);)
    transcript << "  | " << line << '\n';
  transcript << "  " << result << '\n' << after;
}

void Write(const fs::path& path, std::string_view text) {
  fs::create_directories(path.parent_path());
  std::ofstream(path, std::ios::binary) << text;
}

void EmbeddingLaunches(const fs::path& base) {
  Section(kHip ? "embedding launch (HIP)" : "embedding launch (CPU)");
  const auto run =
      [&](std::string_view name, server::EmbeddingServeConfig config,
          server::ServeServerConfig shared = {}, bool check_only = false,
          std::vector<std::string> tokens = {}) {
        Serve(name, std::move(config), server::LaunchEmbeddingServer, base,
              std::move(shared), check_only, std::move(tokens));
      };
  const auto model = [&](const char* directory) {
    server::EmbeddingServeConfig config;
    config.model = base / directory;
    return config;
  };
  run("no model", {});
  run("check without a model", {}, {}, true);
  run("check", model("plain"), {}, true);
  run("unknown provider option", model("plain"), {}, false, {"--nope"});
  run("a provider option", model("plain"), {}, false, {"--provider", "fake"});
  server::ServeServerConfig shared;
  shared.log_level = server::LogLevel::kError;
  run("quiet", model("plain"), shared);
  shared.port = 70000;
  run("a bad port", model("plain"), shared);
  run("plain", model("plain"));
  const std::pair<const char*, std::string_view> configs[] = {
      {"malformed", R"({"prompts":)"},
      {"empty", ""},
      {"duplicate", R"({"prompts":{"a":"1","a":"2"}})"},
      {"trailing", R"({"prompts":{}} x)"},
      {"array", R"({"prompts":["q: "]})"},
      {"number", R"({"prompts":{"fine":"x","query":3}})"},
      {"null", R"({"prompts":null})"},
      {"list", R"([{"prompts":3}])"},
  };
  for (const auto& [directory, text] : configs) {
    Write(base / directory / "config_sentence_transformers.json", text);
    run(directory, model(directory));
  }
  Write(base / "prompts/config_sentence_transformers.json",
        R"({"prompts":{"query":"q: ","caf\u00e9":"c: "}})");
  auto prompted = model("prompts");
  prompted.served_model_names = {"first", "second", "third"};
  prompted.default_prompt_name = "query";
  run("names and a prompt", prompted);
  prompted.served_model_names = {""};
  run("an empty served name", prompted);
  prompted.default_prompt_name = "nope";
  run("an unknown prompt", prompted);
  provider.probe = false;
  run("another model", model("plain"));
  provider = {};
  provider.create = false;
  run("a failed load", model("plain"));
  provider = {};
  provider.throws = true;
  run("a load that throws", model("plain"));
  provider = {};
}

void RerankLaunches(const fs::path& base) {
  Section("rerank launch");
  const auto run = [&](std::string_view name, server::RerankServeConfig config,
                       server::ServeServerConfig shared = {},
                       bool check_only = false,
                       std::vector<std::string> tokens = {}) {
    Serve(name, std::move(config), server::LaunchRerankServer, base,
          std::move(shared), check_only, std::move(tokens));
  };
  server::RerankServeConfig model;
  model.model = base / "plain";
  run("no model", {});
  run("check", model, {}, true);
  run("unknown provider option", model, {}, false, {"--nope"});
  run("a provider option", model, {}, false, {"--provider", "fake"});
  server::ServeServerConfig shared;
  shared.host = "bad";
  run("a bad host", model, shared);
  run("directory name", model);
  provider.id = "runner-name";
  run("runner name", model);
  auto named = model;
  named.served_model_names = {"first", "second"};
  run("served names", named);
  named.served_model_names = {""};
  run("an empty served name", named);
  provider = {};
  provider.probe = false;
  run("another model", model);
  provider = {};
  provider.resolve = "tokenizer.json is missing";
  run("incomplete files", model);
  provider = {};
  provider.create = false;
  run("a failed load", model);
  provider = {};
  provider.throws = true;
  run("a load that throws", model);
  provider = {};
}

void RegisterProviders() {
  gufo::ext::RegisterEmbeddingProvider(
      {.id = "fake-embedder",
       .probe = [](std::string_view) { return provider.probe; },
       .create_with_options = Create<FakeEmbedder, gufo::ext::EmbeddingRunner,
                                     gufo::ext::EmbeddingRunnerOptions>});
  gufo::ext::RegisterRerankProvider(
      {.id = "fake-reranker",
       .probe = [](std::string_view) { return provider.probe; },
       .resolve =
           [](std::string_view, std::string* error) {
             *error = provider.resolve;
             return provider.resolve.empty();
           },
       .create_with_options = Create<FakeReranker, gufo::ext::RerankRunner,
                                     gufo::ext::RerankRunnerOptions>});
}

/// The sections of a golden, by name.
std::map<std::string, std::string> Sections(std::istream& golden) {
  std::map<std::string, std::string> sections;
  std::string* current = nullptr;
  for (std::string line; std::getline(golden, line);) {
    if (line.ends_with('\r'))
      line.pop_back();
    if (line.starts_with("=== "))
      current = &sections[line];
    else if (current != nullptr)
      *current += line + '\n';
  }
  return sections;
}

int Compare(std::istream& golden) {
  const auto expected = Sections(golden);
  std::istringstream recorded(transcript.str());
  int failures = 0;
  for (const auto& [name, actual] : Sections(recorded)) {
    const auto found = expected.find(name);
    if (found == expected.end()) {
      std::cerr << name << " has no expected transcript\n";
      ++failures;
      continue;
    }
    std::istringstream want_lines(found->second);
    std::istringstream got_lines(actual);
    for (int number = 1;; ++number) {
      std::string want;
      std::string got;
      const bool more_want = static_cast<bool>(std::getline(want_lines, want));
      const bool more_got = static_cast<bool>(std::getline(got_lines, got));
      if (!more_want && !more_got)
        break;
      if (more_want != more_got || want != got) {
        std::cerr << name << " differs at line " << number
                  << "\n  expected: " << (more_want ? want : "<end>")
                  << "\n  actual:   " << (more_got ? got : "<end>") << '\n';
        ++failures;
        break;
      }
    }
  }
  return failures;
}

}  // namespace

int main(int argc, char** argv) {
  const fs::path base =
      fs::temp_directory_path() /
      ("gufo-embed-scenario-" + std::to_string(gufo::platform::ProcessId()));
  fs::create_directories(base / "plain");
  EmbeddingServices();
  RerankServices();
  EmbeddingRoutes();
  RerankRoutes();
  RegisterProviders();
  EmbeddingLaunches(base);
  RerankLaunches(base);
  std::error_code ignored;
  fs::remove_all(base, ignored);
  if (argc > 1 && std::string_view(argv[1]) == "--record") {
    std::cout << transcript.str();
    return 0;
  }
  std::ifstream golden(GUFO_EMBED_SCENARIOS, std::ios::binary);
  if (const int failures = Compare(golden); failures != 0) {
    std::cerr << "embed_scenario_test: " << failures << " section(s) differ\n";
    return 1;
  }
  std::cout << "embed_scenario_test: ok\n";
  return 0;
}
