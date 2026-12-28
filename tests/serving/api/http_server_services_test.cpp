#include <atomic>
#include <chrono>
#include <future>
#include <semaphore>
#include <span>
#include <thread>

#include "tests/serving/api/http_server_test_helpers.hpp"
#include "tests/support/doctest.hpp"
#include "tests/support/image_service.hpp"

// A server with only an embedding service and no text backend answers
// /v1/embeddings, lists the model, and reports readiness.
std::shared_ptr<gufo::server::EmbeddingService> MakeEmbeddingService(
    bool ready) {
  using gufo::server::EmbeddingBatch;
  using gufo::server::EmbeddingServiceOptions;
  using gufo::server::EmbeddingStatus;
  return std::make_shared<gufo::server::EmbeddingService>(
      EmbeddingServiceOptions{
          .model_root = "/nonexistent/embeddinggemma",
          .validate_model = !ready,  // Validation fails without a checkpoint.
          .model_id = "embedding-test",
          .model_aliases = {"embedding-alias"},
          .prompts = {},
          .default_prompt_name = {},
          .runner =
              [](const std::vector<gufo::server::EmbeddingInput>& texts,
                 const gufo::server::EmbeddingRequestOptions&,
                 EmbeddingBatch* batch, std::string*) {
                for (const auto& text : texts) {
                  batch->embeddings.push_back({1.0F, 0.0F});
                  std::size_t count = 2;
                  for (const auto& part : text.content)
                    count += part.value.size();
                  batch->token_counts.push_back(count);
                }
                return EmbeddingStatus::kOk;
              },
      });
}

std::string EmbeddingPost(int port, std::string_view body,
                          std::string_view extra_headers = {},
                          std::string_view path = "/v1/embeddings") {
  return SendParts("127.0.0.1", port,
                   {"POST " + std::string(path) + " HTTP/1.1\r\n" +
                    std::string(extra_headers) +
                    "Content-Length: " + std::to_string(body.size()) +
                    "\r\n\r\n" + std::string(body)});
}

// A server with only an experimental media service lists the model with its
// capability and routes, reports readiness, and answers the media routes
// before the MiniMax H3 video routes, which stay unconfigured.
class UpscaleRunner final
    : public gufo::ext::experimental::FramePostprocessRunner {
public:
  gufo::ext::experimental::FramePostprocessCapabilities Capabilities()
      const override {
    return {.upscale_factors = {2},
            .interpolate = false,
            .max_interpolation_times = 0,
            .max_input_width = 0,
            .max_input_height = 0,
            .request_options = {}};
  }
};

// Writes a known object so a socket test can check a streamed download.
class PromptObjectRunner final
    : public gufo::ext::experimental::ObjectGenerationRunner {
public:
  bool Generate(const gufo::ext::experimental::ObjectGenerationRequest& request,
                const gufo::ext::CancellationCheck&,
                const gufo::ext::experimental::MediaProgress&,
                gufo::ext::experimental::ObjectGenerationResult* result,
                std::string*) override {
    // Over one streamed chunk, so the download spans several writes.
    const std::string bytes =
        "glTF" + request.prompt + std::string(std::size_t{3} << 19, 'x');
    result->data.assign(bytes.begin(), bytes.end());
    return true;
  }
  gufo::ext::experimental::ObjectGenerationCapabilities Capabilities()
      const override {
    return {.prompt = gufo::ext::experimental::MediaSupport::kRequired,
            .image = gufo::ext::experimental::MediaSupport::kUnsupported,
            .seed = false,
            .steps = false,
            .guidance = false,
            .formats = {"glb"},
            .request_options = {}};
  }
};

TEST_CASE("TestMediaService") {
  const auto root =
      std::filesystem::temp_directory_path() / "gufo-http-server-media-test";
  std::filesystem::remove_all(root);
  {
    auto service = std::make_shared<gufo::server::MediaService>(
        std::make_unique<UpscaleRunner>(),
        gufo::server::MediaServiceOptions{.storage_root = root,
                                          .model_id = "upscaler"});
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr, {},
                      nullptr, nullptr, nullptr, nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    const int port = server.port();
    const auto models =
        SendParts("127.0.0.1", port, {"GET /v1/models HTTP/1.1\r\n\r\n"});
    ExpectStatus(models, 200);
    assert(models.find("\"id\":\"upscaler\"") != std::string::npos);
    assert(models.find("\"capability\":\"frame_postprocess\"") !=
           std::string::npos);
    assert(models.find("\"/v1/images/upscale\"") != std::string::npos);
    const auto ready =
        SendParts("127.0.0.1", port, {"GET /ready HTTP/1.1\r\n\r\n"});
    ExpectStatus(ready, 200);
    assert(ready.find("\"model\":\"upscaler\"") != std::string::npos);
    // Job servers report their queue to proxies that stop idle servers
    // (#2291), in readiness and liveness alike.
    assert(ready.find("\"jobs_queued\":0,\"jobs_running\":0") !=
           std::string::npos);
    const auto health =
        SendParts("127.0.0.1", port, {"GET /health HTTP/1.1\r\n\r\n"});
    ExpectStatus(health, 200);
    assert(health.find("\"jobs_queued\":0,\"jobs_running\":0") !=
           std::string::npos);
    const auto upscale = EmbeddingPost(
        port, "{}", "Content-Type: application/json\r\n", "/v1/videos/upscale");
    ExpectStatus(upscale, 400);
    assert(upscale.find("\"param\":\"video\"") != std::string::npos);
    const auto music = EmbeddingPost(
        port, "{}", "Content-Type: application/json\r\n", "/v1/audio/music");
    ExpectStatus(music, 503);
    const auto videos =
        SendParts("127.0.0.1", port, {"GET /v1/videos/x HTTP/1.1\r\n\r\n"});
    ExpectStatus(videos, 503);
    assert(videos.find("video_service_unavailable") != std::string::npos);
    server.stop();
  }
  {
    // A finished job's content streams through the socket whole.
    auto service = std::make_shared<gufo::server::MediaService>(
        std::make_unique<PromptObjectRunner>(),
        gufo::server::MediaServiceOptions{.storage_root = root,
                                          .model_id = "objects"});
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr, {},
                      nullptr, nullptr, nullptr, nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    const auto response =
        EmbeddingPost(server.port(), R"({"prompt":"chair"})",
                      "Content-Type: application/json\r\nPrefer: wait\r\n",
                      "/v1/3d/generations");
    ExpectStatus(response, 200);
    assert(response.find("model/gltf-binary") != std::string::npos);
    assert(response.find("Preference-Applied: wait") != std::string::npos);
    const auto body_start = response.find("glTFchair");
    assert(body_start != std::string::npos);
    std::size_t xs = 0;
    for (std::size_t i = body_start; i < response.size(); ++i)
      xs += response[i] == 'x' ? 1 : 0;
    assert(xs == (std::size_t{3} << 19));
    server.stop();
  }
  std::filesystem::remove_all(root);
}

TEST_CASE("TestDecisionService") {
  int calls = 0;
  struct Runner : gufo::ext::DecisionRunner {
    explicit Runner(int* calls) : calls(calls) {}
    gufo::json::Value Decide(const gufo::json::Value& request) override {
      ++*calls;
      if (!request.contains("questions"))
        throw std::invalid_argument("questions required");
      return gufo::json::parse(
          R"({"answers":{"refund":{"type":"noul","noul":0.9}},"usage":{"input_tokens":38,"output_tokens":0}})");
    }
    // A runner that says nothing of batches gets single requests only.
    std::size_t DecideBatch(std::span<const gufo::json::Value* const>,
                            const BatchAnswer&) override {
      assert(false);
      return 1;
    }
    bool Multimodal() const override { return true; }
    int* calls;
  };
  auto service = std::make_shared<gufo::server::DecisionService>(
      std::make_unique<Runner>(&calls), "runner", "d1-test",
      std::vector<std::string>{"d1-alias"});
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                    gufo::server::HttpServerOptions{}, nullptr, nullptr,
                    service);
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&] { server.run(false); });
  const int port = server.port();
  const auto post = [&](std::string_view body) {
    return EmbeddingPost(port, body, {}, "/v1/systemone");
  };
  ExpectStatus(post("{"), 400);
  ExpectStatus(post("{}"), 400);
  ExpectStatus(post(R"({"model":"other","questions":{}})"), 404);
  assert(calls == 1);
  const auto answer = post(R"({"model":"d1-test","questions":{"refund":{}}})");
  ExpectStatus(answer, 200);
  assert(answer.find("\"noul\":0.9") != std::string::npos);
  assert(answer.find("\"output_tokens\":0") != std::string::npos);
  assert(answer.find("\"model\":\"d1-test\"") != std::string::npos);
  // A repeated --served-model-name alias answers and keeps the primary ID
  // in the response (#957).
  const auto aliased =
      post(R"({"model":"d1-alias","questions":{"refund":{}}})");
  ExpectStatus(aliased, 200);
  assert(aliased.find("\"model\":\"d1-test\"") != std::string::npos);
  for (const auto* path : {"/ready", "/v1/models"}) {
    const auto reply = SendParts(
        "127.0.0.1", port, {"GET " + std::string(path) + " HTTP/1.1\r\n\r\n"});
    ExpectStatus(reply, 200);
    assert(reply.find("d1-test") != std::string::npos);
    // Only servers that run jobs report a queue.
    assert(reply.find("jobs_queued") == std::string::npos);
  }
  server.stop();
}

// Requests that wait for a runner with batches reach it together, and each
// gets its own answer.
TEST_CASE("TestDecisionBatches") {
  struct Runner : gufo::ext::DecisionRunner {
    gufo::json::Value Decide(const gufo::json::Value& request) override {
      const auto* id = request.find("id");
      if (id == nullptr)
        throw std::invalid_argument("id required");
      if (id->as_size() == 7)
        throw std::runtime_error("seven failed");
      gufo::json::Value answer = gufo::json::parse("{}");
      answer["id"] = *id;
      return answer;
    }
    std::size_t MaxBatch() const override { return 3; }
    // Takes two of at most three: the third waits again.
    std::size_t DecideBatch(std::span<const gufo::json::Value* const> requests,
                            const BatchAnswer& answer) override {
      largest = std::max(largest.load(), requests.size());
      if (first.exchange(false)) {
        entered.release();
        go.acquire();
      }
      const auto taken = std::min<std::size_t>(requests.size(), 2);
      for (std::size_t i = 0; i < taken; ++i) {
        DecisionRunner::DecideBatch(
            requests.subspan(i, 1), [&](std::size_t, gufo::json::Value value,
                                        std::exception_ptr failure) {
              answer(i, std::move(value), std::move(failure));
            });
      }
      return taken;
    }
    std::atomic<std::size_t> largest{0};
    std::atomic<bool> first{true};
    std::binary_semaphore entered{0};
    std::binary_semaphore go{0};
  };
  auto owned = std::make_unique<Runner>();
  auto& runner = *owned;
  auto service = std::make_shared<gufo::server::DecisionService>(
      std::move(owned), "runner", "batch-test", std::vector<std::string>{});
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                    gufo::server::HttpServerOptions{}, nullptr, nullptr,
                    service);
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&] { server.run(false); });
  const auto post = [&](std::string body) {
    return std::async(std::launch::async, [port = server.port(), body] {
      return EmbeddingPost(port, body, {}, "/v1/systemone");
    });
  };
  auto first = post(R"({"id":1})");
  runner.entered.acquire();
  auto second = post(R"({"id":2})");
  auto invalid = post("{}");
  auto failed = post(R"({"id":7})");
  auto last = post(R"({"id":3})");
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  runner.go.release();
  for (auto* reply : {&first, &second, &last}) {
    const auto text = reply->get();
    ExpectStatus(text, 200);
    const auto* id = reply == &first    ? "\"id\":1"
                     : reply == &second ? "\"id\":2"
                                        : "\"id\":3";
    assert(text.find(id) != std::string::npos);
    assert(text.find("\"model\":\"batch-test\"") != std::string::npos);
  }
  ExpectStatus(invalid.get(), 400);
  const auto text = failed.get();
  ExpectStatus(text, 500);
  assert(text.find("seven failed") != std::string::npos);
  assert(runner.largest <= 3);
  // Requests that wait together reach the runner together. How long they take
  // to arrive depends on the machine, so a round that came too late repeats.
  for (std::chrono::milliseconds wait{50}; runner.largest < 2; wait *= 2) {
    assert(wait < std::chrono::seconds(10));
    runner.first = true;
    auto front = post(R"({"id":1})");
    runner.entered.acquire();
    auto left = post(R"({"id":2})");
    auto right = post(R"({"id":3})");
    std::this_thread::sleep_for(wait);
    runner.go.release();
    for (auto* reply : {&front, &left, &right})
      ExpectStatus(reply->get(), 200);
  }
  server.stop();
}

// A server with only a rerank service and no text backend answers the three
// rerank routes, lists the model, and reports readiness. With a text backend
// but no rerank service, the llama-server stubs keep answering.
gufo::server::RerankServiceOptions::Runner SizeScoringRunner() {
  return [](const gufo::server::RerankInput&,
            std::span<const gufo::server::RerankInput> documents,
            const gufo::server::RerankRequestOptions&,
            const std::function<bool()>&, gufo::server::RerankScores* out,
            std::string*) {
    for (const auto& document : documents) {
      const std::size_t size = document.content.front().value.size();
      out->scores.push_back(static_cast<float>(size));
      out->token_counts.push_back(size + 2);
    }
    return gufo::server::RerankStatus::kOk;
  };
}

std::shared_ptr<gufo::server::RerankService> MakeRerankService(bool ready) {
  return std::make_shared<gufo::server::RerankService>(
      gufo::server::RerankServiceOptions{
          .model_root = "/nonexistent/reranker",
          .validate_model = !ready,  // Validation fails without a checkpoint.
          .model_id = "rerank-test",
          .model_aliases = {"rerank-alias"},
          .runner = SizeScoringRunner(),
      });
}

TEST_CASE("TestRerankService") {
  const std::string request =
      R"({"model":"rerank-test","query":"q","documents":["a","abc"]})";
  const std::string ranked =
      R"("results":[{"index":1,"relevance_score":3},{"index":0,"relevance_score":1}])";
  {
    auto service = MakeRerankService(true);
    assert(service->ready());
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                      gufo::server::HttpServerOptions{}, nullptr, nullptr,
                      nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    const int port = server.port();
    for (const char* path : {"/v1/rerank", "/v1/reranking", "/rerank",
                             "/reranking", "/v2/rerank"}) {
      const auto response = EmbeddingPost(port, request, {}, path);
      ExpectStatus(response, 200);
      assert(response.find(ranked) != std::string::npos);
      assert(response.find("\"model\":\"rerank-test\"") != std::string::npos);
      assert(response.find("\"prompt_tokens\":8") != std::string::npos);
    }
    const auto tei = EmbeddingPost(
        port, R"({"query":"q","texts":["a","abc"],"return_text":true})", {},
        "/rerank");
    ExpectStatus(tei, 200);
    assert(tei.find("\r\n\r\n[{\"index\":1,\"score\":3,\"text\":\"abc\"},"
                    "{\"index\":0,\"score\":1,\"text\":\"a\"}]") !=
           std::string::npos);
    // An empty name selects the loaded model, as in llama-server.
    const auto empty_model =
        EmbeddingPost(port, R"({"model":"","query":"q","documents":["a"]})", {},
                      "/v1/rerank");
    ExpectStatus(empty_model, 200);
    assert(empty_model.find("\"model\":\"rerank-test\"") != std::string::npos);
    const auto missing_model = EmbeddingPost(
        port, R"({"model":"other","query":"q","documents":["a"]})", {},
        "/v1/rerank");
    ExpectStatus(missing_model, 404);
    assert(missing_model.find("\"code\":\"model_not_found\"") !=
           std::string::npos);
    ExpectStatus(
        EmbeddingPost(
            port, R"({"model":"rerank-alias","query":"q","documents":["a"]})",
            {}, "/v1/rerank"),
        200);
    ExpectStatus(EmbeddingPost(port, R"({"query":"q"})", {}, "/v1/rerank"),
                 400);
    ExpectStatus(
        SendParts("127.0.0.1", port, {"GET /v1/rerank HTTP/1.1\r\n\r\n"}), 405);
    const auto models =
        SendParts("127.0.0.1", port, {"GET /v1/models HTTP/1.1\r\n\r\n"});
    ExpectStatus(models, 200);
    assert(models.find("\"id\":\"rerank-test\"") != std::string::npos);
    assert(models.find("\"id\":\"rerank-alias\"") != std::string::npos);
    assert(models.find("\"capability\":\"rerank\"") != std::string::npos);
    const auto ready =
        SendParts("127.0.0.1", port, {"GET /ready HTTP/1.1\r\n\r\n"});
    ExpectStatus(ready, 200);
    assert(ready.find("\"model\":\"rerank-test\"") != std::string::npos);
    const auto metrics =
        SendParts("127.0.0.1", port, {"GET /metrics HTTP/1.1\r\n\r\n"});
    ExpectStatus(metrics, 200);
    assert(metrics.find("gufo_rerank_requests_total{status=\"ok\"}") !=
           std::string::npos);
    // Routes of other modalities stay absent.
    ExpectStatus(SendParts("127.0.0.1", port,
                           {"POST /v1/chat/completions HTTP/1.1\r\n"
                            "Content-Length: 2\r\n\r\n{}"}),
                 404);
    server.stop();
  }
  {
    // A text backend beside the service: the service answers, not the stubs.
    HttpServer server("127.0.0.1", 0, std::make_shared<FakeBackend>(), nullptr,
                      nullptr, nullptr, gufo::server::HttpServerOptions{},
                      nullptr, nullptr, nullptr, MakeRerankService(true));
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    for (const char* path : {"/v1/rerank", "/v1/reranking", "/rerank",
                             "/reranking", "/v2/rerank"}) {
      const auto response = EmbeddingPost(server.port(), request, {}, path);
      ExpectStatus(response, 200);
      assert(response.find(ranked) != std::string::npos);
    }
    server.stop();
  }
  {
    // A service that failed to start is not ready and answers 503.
    auto service = MakeRerankService(false);
    assert(!service->ready());
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr, {},
                      nullptr, nullptr, nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    const int port = server.port();
    const auto response = EmbeddingPost(port, request, {}, "/v1/rerank");
    ExpectStatus(response, 503);
    assert(response.find("\"code\":\"rerank_service_unavailable\"") !=
           std::string::npos);
    ExpectStatus(SendParts("127.0.0.1", port, {"GET /ready HTTP/1.1\r\n\r\n"}),
                 503);
    const auto models =
        SendParts("127.0.0.1", port, {"GET /v1/models HTTP/1.1\r\n\r\n"});
    assert(models.find("rerank-test") == std::string::npos);
    server.stop();
  }
  {
    // Without a rerank service, a server with no text backend does not serve
    // the routes, and one with a backend keeps its llama-server stubs.
    HttpServer server("127.0.0.1", 0, nullptr);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    for (const char* path :
         {"/v1/rerank", "/v1/reranking", "/rerank", "/reranking", "/v2/rerank"})
      ExpectStatus(EmbeddingPost(server.port(), request, {}, path), 404);
    server.stop();
  }
  {
    RunningServer text;
    for (const char* path : {"/v1/rerank", "/v1/reranking", "/rerank",
                             "/reranking", "/v2/rerank"}) {
      const auto response = text.Post(path, request);
      ExpectStatus(response, 501);
      assert(response.find("\"code\":\"not_implemented\"") !=
             std::string::npos);
    }
  }
  {
    // A lost device answers 503, runs the shutdown hook once, and fails the
    // health probe from then on.
    auto service = std::make_shared<gufo::server::RerankService>(
        gufo::server::RerankServiceOptions{
            .model_root = "/nonexistent/reranker",
            .validate_model = false,
            .model_id = "rerank-test",
            .runner =
                [](const gufo::server::RerankInput&,
                   std::span<const gufo::server::RerankInput>,
                   const gufo::server::RerankRequestOptions&,
                   const std::function<bool()>&, gufo::server::RerankScores*,
                   std::string*) {
                  return gufo::server::RerankStatus::kDeviceLost;
                },
        });
    std::atomic<int> hook_calls{0};
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                      {.on_device_lost = [&] { ++hook_calls; }}, nullptr,
                      nullptr, nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    const int port = server.port();
    ExpectStatus(SendParts("127.0.0.1", port, {"GET /health HTTP/1.1\r\n\r\n"}),
                 200);
    const auto lost = EmbeddingPost(port, request, {}, "/v1/rerank");
    ExpectStatus(lost, 503);
    assert(lost.find("\"code\":\"device_lost\"") != std::string::npos);
    assert(hook_calls.load() == 1);
    ExpectStatus(SendParts("127.0.0.1", port, {"GET /health HTTP/1.1\r\n\r\n"}),
                 503);
    ExpectStatus(EmbeddingPost(port, request, {}, "/rerank"), 503);
    assert(hook_calls.load() == 1);
    server.stop();
  }
}

TEST_CASE("TestEmbeddingService") {
  const std::string request = R"({"model":"embedding-test","input":"hi"})";
  {
    auto service = MakeEmbeddingService(true);
    assert(service->ready());
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                      gufo::server::HttpServerOptions{}, nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::binary_semaphore finished{0};
    std::jthread worker([&] {
      server.run(false);
      finished.release();
    });
    const int port = server.port();
    const auto response = EmbeddingPost(port, request);
    ExpectStatus(response, 200);
    assert(response.find("\"object\":\"list\"") != std::string::npos);
    assert(response.find("\"embedding\":[1,0]") != std::string::npos);
    assert(response.find("\"prompt_tokens\":4") != std::string::npos);
    assert(response.find("\"model\":\"embedding-test\"") != std::string::npos);
    // llama.cpp's native route shares the service (#764).
    const std::string native_request =
        R"({"model":"embedding-test","content":[{"prompt_string":"hi"}]})";
    const auto native = EmbeddingPost(port, native_request, {}, "/embeddings");
    ExpectStatus(native, 200);
    assert(native.find("\r\n\r\n[{\"index\":0,\"embedding\":[[1,0]]}]") !=
           std::string::npos);
    const auto empty_model =
        EmbeddingPost(port, R"({"model":"","input":"hi"})");
    ExpectStatus(empty_model, 200);
    assert(empty_model.find("\"model\":\"embedding-test\"") !=
           std::string::npos);
    const auto missing_model =
        EmbeddingPost(port, R"({"model":"other","input":"hi"})");
    ExpectStatus(missing_model, 404);
    assert(missing_model.find("\"code\":\"model_not_found\"") !=
           std::string::npos);
    // A repeated --served-model-name alias reaches the service and is listed
    // beside the primary ID (#957).
    const auto aliased =
        EmbeddingPost(port, R"({"model":"embedding-alias","input":"hi"})");
    ExpectStatus(aliased, 200);
    const auto models =
        SendParts("127.0.0.1", port, {"GET /v1/models HTTP/1.1\r\n\r\n"});
    ExpectStatus(models, 200);
    assert(models.find("\"id\":\"embedding-test\"") != std::string::npos);
    assert(models.find("\"id\":\"embedding-alias\"") != std::string::npos);
    assert(models.find("\"capability\":\"embedding\"") != std::string::npos);
    const auto ready =
        SendParts("127.0.0.1", port, {"GET /ready HTTP/1.1\r\n\r\n"});
    ExpectStatus(ready, 200);
    assert(ready.find("\"model\":\"embedding-test\"") != std::string::npos);
    // Routes of other modalities stay absent.
    ExpectStatus(SendParts("127.0.0.1", port,
                           {"POST /v1/chat/completions HTTP/1.1\r\n"
                            "Content-Length: 2\r\n\r\n{}"}),
                 404);
    server.stop();
    worker.join();
  }
  {
    // A service that failed to start is not ready and answers 503.
    auto service = MakeEmbeddingService(false);
    assert(!service->ready());
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr, {},
                      nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    const int port = server.port();
    const auto response = EmbeddingPost(port, request);
    ExpectStatus(response, 503);
    assert(response.find("\"code\":\"embedding_service_unavailable\"") !=
           std::string::npos);
    ExpectStatus(SendParts("127.0.0.1", port, {"GET /ready HTTP/1.1\r\n\r\n"}),
                 503);
    const auto models =
        SendParts("127.0.0.1", port, {"GET /v1/models HTTP/1.1\r\n\r\n"});
    assert(models.find("embedding-test") == std::string::npos);
    server.stop();
    worker.join();
  }
  {
    // Without an embedding service, a server with no text backend does not
    // serve the route, and one with a backend keeps its stub.
    HttpServer server("127.0.0.1", 0, nullptr);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    ExpectStatus(EmbeddingPost(server.port(), request), 404);
    ExpectStatus(EmbeddingPost(server.port(), request, {}, "/embeddings"), 404);
    server.stop();
    worker.join();
  }
  {
    RunningServer text;
    const auto response = text.Post("/v1/embeddings", R"({"input":"hi"})");
    assert(!response.starts_with("HTTP/1.1 200 "));
    assert(response.find("embedding_service_unavailable") == std::string::npos);
  }
  {
    // A lost device answers 503, runs the shutdown hook once, and fails the
    // health probe from then on.
    auto service = std::make_shared<gufo::server::EmbeddingService>(
        gufo::server::EmbeddingServiceOptions{
            .model_root = "/nonexistent/embeddinggemma",
            .validate_model = false,
            .model_id = "embedding-test",
            .prompts = {},
            .default_prompt_name = {},
            .runner =
                [](const std::vector<gufo::server::EmbeddingInput>&,
                   const gufo::server::EmbeddingRequestOptions&,
                   gufo::server::EmbeddingBatch*, std::string*) {
                  return gufo::server::EmbeddingStatus::kDeviceLost;
                },
        });
    std::atomic<int> hook_calls{0};
    HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                      {.on_device_lost = [&] { ++hook_calls; }}, nullptr,
                      service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    const int port = server.port();
    ExpectStatus(SendParts("127.0.0.1", port, {"GET /health HTTP/1.1\r\n\r\n"}),
                 200);
    const auto lost = EmbeddingPost(port, request);
    ExpectStatus(lost, 503);
    assert(lost.find("\"code\":\"device_lost\"") != std::string::npos);
    assert(hook_calls.load() == 1);
    ExpectStatus(SendParts("127.0.0.1", port, {"GET /health HTTP/1.1\r\n\r\n"}),
                 503);
    ExpectStatus(EmbeddingPost(port, request), 503);
    assert(hook_calls.load() == 1);
    server.stop();
    worker.join();
  }
  {
    // With both configured, the service answers instead of the text stub.
    auto service = MakeEmbeddingService(true);
    auto backend = std::make_shared<FakeBackend>();
    HttpServer server("127.0.0.1", 0, backend, nullptr, nullptr, nullptr, {},
                      nullptr, service);
    std::string error;
    assert(server.start(&error));
    std::jthread worker([&] { server.run(false); });
    ExpectStatus(EmbeddingPost(server.port(), request), 200);
    server.stop();
    worker.join();
  }
}

TEST_CASE("A runner may keep its cancellation check after the request") {
  std::function<bool()> kept;
  const auto rerank = std::make_shared<gufo::server::RerankService>(
      gufo::server::RerankServiceOptions{
          .validate_model = false,
          .model_id = "rerank-test",
          .runner =
              [&](const gufo::server::RerankInput&,
                  std::span<const gufo::server::RerankInput> documents,
                  const gufo::server::RerankRequestOptions&,
                  const std::function<bool()>& is_cancelled,
                  gufo::server::RerankScores* scores, std::string*) {
                kept = is_cancelled;
                scores->scores.assign(documents.size(), 1.0F);
                scores->token_counts.assign(documents.size(), 1);
                return gufo::server::RerankStatus::kOk;
              },
      });
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr, {},
                    nullptr, nullptr, nullptr, rerank);
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&] { server.run(false); });
  const std::string body = R"({"query":"q","documents":["a"]})";
  const std::string reply =
      SendParts("127.0.0.1", server.port(),
                {"POST /v1/rerank HTTP/1.1\r\nContent-Length: " +
                 std::to_string(body.size()) + "\r\n\r\n" + body});
  ExpectStatus(reply, 200);
  assert(kept);
  assert(!kept());
  // A stop cancels every request, also one that has ended.
  server.stop();
  worker.join();
  assert(kept());
}

TEST_CASE("A rerank request that throws and one after the device is lost") {
  int calls = 0;
  const auto rerank = std::make_shared<gufo::server::RerankService>(
      gufo::server::RerankServiceOptions{
          .validate_model = false,
          .model_id = "rerank-test",
          .runner =
              [&](const gufo::server::RerankInput&,
                  std::span<const gufo::server::RerankInput>,
                  const gufo::server::RerankRequestOptions&,
                  const std::function<bool()>&, gufo::server::RerankScores*,
                  std::string*) {
                if (++calls == 1)
                  throw std::runtime_error("the runner broke");
                return gufo::server::RerankStatus::kDeviceLost;
              },
      });
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr, {},
                    nullptr, nullptr, nullptr, rerank);
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&] { server.run(false); });
  const auto post = [&] {
    const std::string body = R"({"query":"q","documents":["a"]})";
    return SendParts("127.0.0.1", server.port(),
                     {"POST /v1/rerank HTTP/1.1\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body});
  };
  const std::string thrown = post();
  ExpectStatus(thrown, 500);
  assert(thrown.find(R"("message":"the runner broke")") != std::string::npos);
  // The request that finds the loss and the next one answer alike.
  for (int i = 0; i < 2; ++i) {
    const std::string lost = post();
    ExpectStatus(lost, 503);
    assert(lost.find(R"("status":"device_lost")") != std::string::npos);
  }
  assert(calls == 2);
  server.stop();
  worker.join();
}

/// How many image requests hold or wait for the model.
int PendingImages(int port) {
  const std::string reply =
      SendParts("127.0.0.1", port, {"GET /sdapi/v1/progress HTTP/1.1\r\n\r\n"});
  constexpr std::string_view kCount = "\"job_count\":";
  const auto at = reply.find(kCount);
  assert(at != std::string::npos);
  return std::stoi(reply.substr(at + kCount.size()));
}

TEST_CASE("A lost device answers running and queued image requests") {
  struct Runner final : gufo::ext::ImageRunner {
    gufo::ext::ImageResult Generate(
        const gufo::ext::ImageRequest&,
        const gufo::ext::CancellationCheck&) override {
      if (++runs == 1) {
        running.release();
        fail.acquire();
      }
      lost = true;
      throw std::runtime_error("the driver failed");
    }
    void ValidateRequest(
        const gufo::ext::ImageRequest& request) const override {
      if (request.prompt == "refused")
        throw std::invalid_argument("the runner refuses this");
    }
    bool DeviceLost() const override { return lost; }

    std::binary_semaphore running{0};
    std::binary_semaphore fail{0};
    std::atomic<int> runs{0};
    std::atomic<bool> lost{false};
  };
  const auto runner = std::make_shared<Runner>();
  const auto images =
      std::make_shared<gufo::server::ImageService>(runner, "image-test");
  std::atomic<int> hook_calls{0};
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                    {.on_device_lost = [&] { ++hook_calls; }}, images);
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&] { server.run(false); });
  const std::string_view openai = "/v1/images/generations";
  const std::string_view sdapi = "/sdapi/v1/txt2img";
  const auto post = [&](std::string_view path,
                        std::string_view body = R"({"prompt":"a cat"})") {
    return EmbeddingPost(server.port(), body,
                         "Content-Type: application/json\r\n", path);
  };
  const auto expect_lost = [](const std::string& reply, bool a1111) {
    ExpectStatus(reply, 503);
    const std::string message = gufo::server::kDeviceLostMessage;
    const std::string body =
        a1111 ? R"({"status":"device_lost","error":")" + message + R"("})"
              : R"({"error":{"message":")" + message +
                    R"(","type":"server_error","code":"device_lost",)"
                    R"("param":null}})";
    assert(reply.ends_with("\r\n\r\n" + body));
  };

  std::string first;
  std::string second;
  std::string third;
  {
    std::jthread running([&] { first = post(openai); });
    runner->running.acquire();
    const std::jthread queued([&] { second = post(openai); });
    const std::jthread queued_sdapi([&] { third = post(sdapi); });
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (PendingImages(server.port()) < 3 &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const int pending = PendingImages(server.port());
    runner->fail.release();
    assert(pending == 3);
  }
  expect_lost(first, false);
  expect_lost(second, false);
  expect_lost(third, true);
  // So do later requests, except those that would fail on any device. None
  // of them reached the runner.
  expect_lost(post(openai), false);
  expect_lost(post(sdapi), true);
  ExpectStatus(post(openai, "{}"), 400);
  ExpectStatus(post(sdapi, "{}"), 400);
  ExpectStatus(post(openai, R"({"prompt":"refused"})"), 400);
  ExpectStatus(post(sdapi, R"({"prompt":"refused"})"), 400);
  assert(runner->runs == 1);
  assert(hook_calls == 1);
  assert(PendingImages(server.port()) == 0);
  server.stop();
  worker.join();
}

TEST_CASE("An image runner may keep its cancellation check") {
  std::function<bool()> kept;
  const auto images = std::make_shared<gufo::server::ImageService>(
      std::make_shared<gufo::server::CallbackImageRunner>(
          [&](const gufo::ext::ImageRequest&,
              const gufo::ext::CancellationCheck& cancelled) {
            kept = cancelled;
            return gufo::ext::ImageResult{
                .image = {.width = 1, .height = 1, .rgba = {1, 2, 3, 255}},
                .metrics = {}};
          },
          gufo::ext::ImageCapabilities{}),
      "image-test");
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr, {},
                    images);
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&] { server.run(false); });
  const std::string body = R"({"prompt":"a","size":"64x64"})";
  const std::string reply =
      SendParts("127.0.0.1", server.port(),
                {"POST /v1/images/generations HTTP/1.1\r\nContent-Type: "
                 "application/json\r\nContent-Length: " +
                 std::to_string(body.size()) + "\r\n\r\n" + body});
  ExpectStatus(reply, 200);
  assert(kept);
  assert(!kept());
  // A stop cancels every request, also one that has ended.
  server.stop();
  worker.join();
  assert(kept());
}

TEST_CASE("A lost device that stops the server names the loss or nothing") {
  struct Runner final : gufo::ext::ImageRunner {
    gufo::ext::ImageResult Generate(
        const gufo::ext::ImageRequest&,
        const gufo::ext::CancellationCheck&) override {
      ++runs;
      running.release();
      fail.acquire();
      lost = true;
      throw std::runtime_error("the driver failed");
    }
    bool DeviceLost() const override { return lost; }

    std::binary_semaphore running{0};
    std::binary_semaphore fail{0};
    std::atomic<int> runs{0};
    std::atomic<bool> lost{false};
  };
  const auto runner = std::make_shared<Runner>();
  const auto images =
      std::make_shared<gufo::server::ImageService>(runner, "image-test");
  std::binary_semaphore device_lost{0};
  // The loss shuts the server down, which cancels every request and closes the
  // connections whose reply is not written yet. `gufo serve` stops a moment
  // after its hook; here nothing waits, so a client may get no reply.
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr,
                    {.on_device_lost = [&] { device_lost.release(); }}, images);
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&] { server.run(false); });
  // run() may return before stop() does, so this thread ends before the server
  // goes.
  const std::jthread stopping([&] {
    device_lost.acquire();
    server.stop();
  });
  std::array<std::string, 4> replies;
  {
    std::vector<std::jthread> clients;
    const auto post = [&](std::size_t at, std::string_view path) {
      clients.emplace_back([&, at, path] {
        replies[at] = EmbeddingPost(server.port(), R"({"prompt":"a cat"})",
                                    "Content-Type: application/json\r\n", path);
      });
    };
    post(0, "/v1/images/generations");
    runner->running.acquire();
    post(1, "/v1/images/generations");
    post(2, "/sdapi/v1/txt2img");
    post(3, "/v1/images/generations");
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (PendingImages(server.port()) < 4 &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const int pending = PendingImages(server.port());
    runner->fail.release();
    assert(pending == 4);
  }
  for (const auto& reply : replies) {
    if (reply.empty())
      continue;
    ExpectStatus(reply, 503);
    assert(reply.find("device_lost") != std::string::npos);
  }
  assert(runner->runs == 1);
  worker.join();
}
