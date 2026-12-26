// Runs fixed scenarios through the embedding and rerank services and their
// HTTP handlers with injected runners, and compares the transcript with
// embed_scenarios.golden. tests/cli/dispatch/serve has the launches. The golden
// was recorded from the C++ services that the gufo-embed crate replaced.
// `--record` prints a new one.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "tests/serving/api/route_answer.hpp"
#include "tests/support/serve_scenario.hpp"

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
using gufo::test::Finish;
using gufo::test::RecordLog;
using gufo::test::Section;
using gufo::test::transcript;
using gufo::test::Write;
using Cancel = std::function<bool()>;
using Type = EmbeddingPart::Type;

#if defined(ENGINE_ENABLE_HIP)
constexpr bool kHip = true;
#else
constexpr bool kHip = false;
#endif

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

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

/// A request body of `texts`.
std::string Input(const std::vector<std::string>& texts) {
  gufo::json::Value list = gufo::json::Value::array();
  for (const auto& text : texts)
    list.push_back(text);
  return R"({"input":)" + list.dump();
}

/// Posts `body` and records the answer, or what the handler threw.
template<class Handle>
void Post(const Handle& handle, std::string path, std::string body,
          Cancel cancelled) {
  server::HttpRequest request;
  request.method = "POST";
  request.path = std::move(path);
  request.body = std::move(body);
  request.is_cancelled = std::move(cancelled);
  try {
    const server::HttpResponse response = handle(request);
    transcript << response.status << ' ' << response.body;
  } catch (const std::exception& thrown) {
    transcript << "threw=" << thrown.what();
  } catch (...) {
    // What the server answers then.
    transcript << "threw=unknown server error";
  }
}

void PostEmbeddings(server::EmbeddingService& service, std::string body,
                    Cancel cancelled = {}) {
  Post(
      [&](const server::HttpRequest& request) {
        return gufo::test::HandleEmbeddingsApiRequest(request, service);
      },
      "/v1/embeddings", std::move(body), std::move(cancelled));
}

void PostRerank(server::RerankService& service,
                const std::vector<std::string>& texts, Cancel cancelled = {}) {
  gufo::json::Value documents = gufo::json::Value::array();
  for (const auto& text : texts)
    documents.push_back(text);
  Post(
      [&](const server::HttpRequest& request) {
        return gufo::test::HandleRerankApiRequest(request, service);
      },
      "/v1/rerank", R"({"query":"q","documents":)" + documents.dump() + '}',
      std::move(cancelled));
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

  void Call(std::string_view name, const std::vector<std::string>& texts,
            Cancel cancelled = {}, std::size_t dimensions = 0) {
    std::string body = Input(texts);
    if (dimensions != 0)
      body += R"(,"dimensions":)" + std::to_string(dimensions);
    Send(name, body + '}', std::move(cancelled));
  }

  void Send(std::string_view name, std::string body, Cancel cancelled = {}) {
    transcript << name << ": ";
    PostEmbeddings(service, std::move(body), std::move(cancelled));
    transcript << " calls=" << std::exchange(calls, 0)
               << " lost=" << service.device_lost()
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
             << service.initialization_error() << "'\n";
}

void EmbeddingServices() {
  Section("embedding service");
  Embeddings embed;
  Describe("service", embed.service);
  transcript << Stable(embed.service.RenderMetrics());
  embed.Call("two texts", {"a", "bcd"});
  embed.Send("every modality", R"({"input":[{"content":[
      {"type":"text","text":"caption"},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,aQ=="}},
      {"type":"input_audio","input_audio":{"data":"YQ==","format":"wav"}},
      {"type":"input_video","input_video":{"data":"dg=="}},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,aQ=="}}
      ]}]})");
  embed.Call("cancelled before", {"a"}, After(0));
  embed.Call("cancelled after", {"a"}, After(1));
  embed.Call("polls that never cancel", {"a"}, After(2));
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
    embed.Call(message, {"a", "b"});
  }
  embed.runner = Returns(EmbeddingStatus::kFailed, "", 0.0);
  embed.Call("runner failed silently, no wait", {"a"});
  embed.runner = [](const auto&, const auto&, EmbeddingBatch* batch,
                    std::string*) -> EmbeddingStatus {
    batch->queue_ms = 5.0;
    throw std::runtime_error("runner threw");
  };
  embed.Call("runner throws", {"a"});
  embed.runner = [](const auto&, const auto&, EmbeddingBatch*,
                    std::string*) -> EmbeddingStatus { throw 7; };
  embed.Call("runner throws a number", {"a"});

  embed.runner = Gives({{1.0F}}, {3, 4});
  embed.Call("a vector missing", {"a", "b"});
  embed.runner = Gives({{1.0F}, {1.0F}}, {3});
  embed.Call("a token count missing", {"a", "b"});
  embed.runner = Gives({{1.0F}, {1.0F}, {1.0F}}, {1, 1, 1});
  embed.Call("a vector too many", {"a", "b"});
  embed.runner = Gives({{1.0F}, {}}, {1, 1});
  embed.Call("an empty vector", {"a", "b"});
  for (const float value : {kNan, kInf, -kInf}) {
    embed.runner = Gives({{1.0F, 2.0F, 3.0F, value}}, {1});
    embed.Call("a non-finite value", {"a"});
  }
  embed.runner = Gives({{}, {kNan}}, {1, 1});
  embed.Call("empty before non-finite", {"a", "b"});
  // Vectors as wide as the model's, of which a request keeps the first 128.
  const auto wide = [](float first, float later) {
    std::vector<float> values(768, 0.0F);
    values[0] = first;
    values[200] = later;
    return Gives({std::move(values)}, {1});
  };
  embed.runner = wide(0.0F, 1.0F);
  embed.Call("a prefix without a norm", {"a"}, {}, 128);
  embed.Call("a prefix with a norm", {"a"}, {}, 256);
  embed.runner = wide(1e-30F, 1.0F);
  embed.Call("a tiny prefix", {"a"}, {}, 128);
  embed.runner = wide(std::numeric_limits<float>::max(), 1.0F);
  embed.Call("a huge prefix", {"a"}, {}, 128);
  embed.runner = Gives({{0.0F, 0.0F, 1.0F}}, {1});
  embed.Call("a prefix past the end", {"a"}, {}, 128);

  embed.runner = Returns(EmbeddingStatus::kDeviceLost, "lost", 1500.0);
  embed.Call("device lost", {"a"});
  embed.runner = Embed;
  embed.Call("after the loss", {"a"});
  transcript << Stable(embed.service.RenderMetrics());

  auto options = Embeddings::Options();
  options.model_id.clear();
  options.model_aliases.clear();
  Describe("default id", Embeddings(options).service);
  options.default_prompt_name = "query";
  Embeddings prompted(options);
  prompted.Call("default prompt", {"a"});
  options.default_prompt_name = "missing";
  Embeddings unknown(options);
  Describe("unknown default prompt", unknown.service);
  options.validate_model = true;
  options.model_root = "no-such-model";
  Embeddings invalid(options);
  Describe("invalid model", invalid.service);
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
    transcript << name << ": ";
    PostRerank(service, texts, cancelled);
    transcript << " calls=" << std::exchange(calls, 0)
               << " lost=" << service.device_lost()
               << Counts(service.RenderMetrics()) << '\n';
  }
};

void RerankServices() {
  Section("rerank service");
  Reranker rank;
  Describe("service", rank.service);
  transcript << Stable(rank.service.RenderMetrics());
  rank.Call("two documents", {"a", "bcd"});
  rank.Call("cancelled before", {"a"}, After(0));
  rank.Call("cancelled after", {"a"}, After(1));
  rank.Call("polls that never cancel", {"a"}, After(2));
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
      Answer(name,
             gufo::test::HandleEmbeddingsApiRequest(request, embed.service));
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
  Answer("GET", gufo::test::HandleEmbeddingsApiRequest(get, embed.service));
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
      Answer(name, gufo::test::HandleRerankApiRequest(request, rank.service));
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

// ---- Device loss ----

struct FakeEmbedder : gufo::ext::EmbeddingRunner {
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
  RerankStatus Rerank(const RerankInput& query,
                      std::span<const RerankInput> documents,
                      const Cancel& cancelled, RerankScores* scores,
                      std::string* error,
                      const RerankRequestOptions& request) override {
    lost = documents.size() == 2;
    return Score(query, documents, request, cancelled, scores, error);
  }
  bool device_lost() const noexcept override { return lost; }
  bool lost{false};
};

/// Runners that answer and report their device lost at once.
void DeviceLossWithAnAnswer() {
  Section("reranker device lost with an answer");
  server::RerankService reranker(std::make_unique<FakeReranker>());
  for (const std::size_t count : {1, 2, 1}) {
    transcript << "  ";
    PostRerank(reranker, std::vector<std::string>(count, "a"));
    transcript << " lost=" << reranker.device_lost() << '\n';
  }
  Section("device lost with an answer");
  server::EmbeddingService service(std::make_unique<FakeEmbedder>());
  for (const std::size_t count : {1, 2, 1}) {
    PostEmbeddings(service, Input(std::vector<std::string>(count, "a")) + '}');
    transcript << " lost=" << service.device_lost()
               << Counts(service.RenderMetrics()) << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  EmbeddingServices();
  RerankServices();
  EmbeddingRoutes();
  RerankRoutes();
  DeviceLossWithAnAnswer();
  return Finish(argc, argv, "embed_scenario_test", GUFO_EMBED_SCENARIOS);
}
