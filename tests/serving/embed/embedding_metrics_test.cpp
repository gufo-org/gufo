#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/serving/embed/cpp/embedding_service.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/serving/metrics/metrics_scrape.hpp"

namespace {

using gufo::server::EmbeddingBatch;
using gufo::server::EmbeddingInput;
using gufo::server::EmbeddingPart;
using gufo::server::EmbeddingRequestOptions;
using gufo::server::EmbeddingService;
using gufo::server::EmbeddingServiceOptions;
using gufo::server::EmbeddingStatus;
using gufo::server::testing::Expect;
using gufo::server::testing::Sample;
using Type = EmbeddingPart::Type;

EmbeddingInput Input(std::vector<EmbeddingPart> parts) {
  return {.content = std::move(parts)};
}

enum class Shape { kGood, kEmptyVector, kNonFinite, kMissingVector };

class EmbeddingServer {
public:
  EmbeddingServer()
      : service(std::make_shared<EmbeddingService>(EmbeddingServiceOptions{
            .validate_model = false,
            .model_id = "embedding-test",
            .runner =
                [this](const std::vector<EmbeddingInput>& inputs,
                       const EmbeddingRequestOptions&, EmbeddingBatch* batch,
                       std::string* error) {
                  std::this_thread::sleep_for(delay.load());
                  // Reported with every status, as the runners do.
                  batch->queue_ms = queue_ms.load();
                  if (throws.load())
                    throw std::runtime_error("injected throw");
                  if (status.load() != EmbeddingStatus::kOk) {
                    *error = "injected";
                    return status.load();
                  }
                  const Shape wanted = shape.load();
                  for (std::size_t index = 0; index < inputs.size(); ++index) {
                    if (wanted == Shape::kMissingVector && index != 0)
                      break;
                    batch->embeddings.push_back(
                        wanted == Shape::kEmptyVector
                            ? std::vector<float>{}
                            : std::vector<float>{
                                  wanted == Shape::kNonFinite
                                      ? std::numeric_limits<float>::quiet_NaN()
                                      : 1.0F});
                    batch->token_counts.push_back(10 + index);
                  }
                  late_cancel = cancel_after_run.load();
                  return EmbeddingStatus::kOk;
                },
        })),
        server("127.0.0.1", 0, nullptr, nullptr, nullptr, nullptr, {}, nullptr,
               service) {
    std::string error;
    const bool started = server.start(&error);
    assert(started);
    (void)started;
    worker = std::jthread([this] { server.run(false); });
  }
  ~EmbeddingServer() {
    server.stop();
    worker.join();
  }

  EmbeddingStatus Embed(std::vector<EmbeddingInput> inputs,
                        bool cancelled = false) {
    EmbeddingBatch batch;
    std::string error;
    return service->EmbedInputs(
        inputs, [this, cancelled] { return cancelled || late_cancel.load(); },
        &batch, &error);
  }

  std::string Scrape(std::string_view path = "/metrics") {
    return gufo::server::testing::Scrape(server, path);
  }

  std::atomic<EmbeddingStatus> status{EmbeddingStatus::kOk};
  std::atomic<Shape> shape{Shape::kGood};
  std::atomic<bool> throws{false};
  std::atomic<bool> cancel_after_run{false};
  std::atomic<bool> late_cancel{false};
  std::atomic<double> queue_ms{-1.0};
  std::atomic<std::chrono::milliseconds> delay{std::chrono::milliseconds(0)};
  std::shared_ptr<EmbeddingService> service;
  HttpServer server;
  std::jthread worker;
};

std::uint64_t Bucket(const std::string& body, std::string_view bound) {
  return std::stoull(
      Sample(body, "gufo_embedding_request_seconds_bucket{le=\"" +
                       std::string(bound) + "\"}"));
}

}  // namespace

int main() {
  EmbeddingServer server;

  const auto fresh = server.Scrape();
  Expect(fresh, "gufo_embedding_requests_total{status=\"ok\"}", "0");
  Expect(fresh, "gufo_embedding_requests_in_flight", "0");
  Expect(fresh, "gufo_embedding_request_seconds_count", "0");
  Expect(fresh, "gufo_embedding_queue_seconds_count", "0");
  Expect(fresh, "gufo_device_lost_total", "0");
  assert(fresh.find("llamacpp:") == std::string::npos);
  assert(server.Scrape("/v1/metrics") == fresh);

  assert(server.Embed({Input({{Type::kText, "a"}}),
                       Input({{Type::kText, "b"}})}) == EmbeddingStatus::kOk);
  assert(server.Embed({Input({{Type::kText, "caption"},
                              {Type::kImage, "x"}})}) == EmbeddingStatus::kOk);
  auto body = server.Scrape();
  Expect(body, "gufo_embedding_requests_total{status=\"ok\"}", "2");
  Expect(body, "gufo_embedding_inputs_total{modality=\"text\"}", "3");
  Expect(body, "gufo_embedding_inputs_total{modality=\"image\"}", "1");
  Expect(body, "gufo_embedding_inputs_total{modality=\"audio\"}", "0");
  Expect(body, "gufo_embedding_inputs_total{modality=\"video\"}", "0");
  Expect(body, "gufo_embedding_input_tokens_total", "31");
  Expect(body, "gufo_embedding_request_seconds_count", "2");
  Expect(body, "gufo_embedding_requests_in_flight", "0");

  assert(server.Embed({Input({{Type::kText, "a"}})}, true) ==
         EmbeddingStatus::kCancelled);
  server.status = EmbeddingStatus::kFailed;
  assert(server.Embed({Input({{Type::kText, "a"}})}) ==
         EmbeddingStatus::kFailed);
  body = server.Scrape();
  Expect(body, "gufo_embedding_requests_total{status=\"cancelled\"}", "1");
  Expect(body, "gufo_embedding_requests_total{status=\"error\"}", "1");
  Expect(body, "gufo_embedding_requests_total{status=\"ok\"}", "2");
  Expect(body, "gufo_embedding_input_tokens_total", "31");
  Expect(body, "gufo_embedding_request_seconds_count", "4");

  for (const auto status :
       {EmbeddingStatus::kInputTooLong, EmbeddingStatus::kInvalidInput,
        EmbeddingStatus::kInvalidAudioInput,
        EmbeddingStatus::kInvalidVideoInput}) {
    server.status = status;
    assert(server.Embed({Input({{Type::kText, "a"}})}) == status);
  }
  server.status = EmbeddingStatus::kOk;
  body = server.Scrape();
  Expect(body, "gufo_embedding_requests_total{status=\"invalid\"}", "4");
  Expect(body, "gufo_embedding_requests_total{status=\"error\"}", "1");
  Expect(body, "gufo_embedding_input_tokens_total", "31");

  for (const auto shape :
       {Shape::kEmptyVector, Shape::kNonFinite, Shape::kMissingVector}) {
    server.shape = shape;
    assert(server.Embed(
               {Input({{Type::kText, "a"}}), Input({{Type::kText, "b"}})}) ==
           EmbeddingStatus::kFailed);
  }
  server.shape = Shape::kGood;
  body = server.Scrape();
  Expect(body, "gufo_embedding_requests_total{status=\"error\"}", "4");
  Expect(body, "gufo_embedding_requests_total{status=\"ok\"}", "2");
  Expect(body, "gufo_embedding_input_tokens_total", "31");

  server.cancel_after_run = true;
  assert(server.Embed({Input({{Type::kText, "a"}})}) ==
         EmbeddingStatus::kCancelled);
  server.cancel_after_run = false;
  server.late_cancel = false;
  body = server.Scrape();
  Expect(body, "gufo_embedding_requests_total{status=\"cancelled\"}", "2");
  Expect(body, "gufo_embedding_requests_total{status=\"ok\"}", "2");
  Expect(body, "gufo_embedding_input_tokens_total", "31");

  server.throws = true;
  bool threw = false;
  try {
    (void)server.Embed({Input({{Type::kText, "a"}})});
  } catch (const std::runtime_error&) {
    threw = true;
  }
  server.throws = false;
  assert(threw);
  body = server.Scrape();
  Expect(body, "gufo_embedding_requests_total{status=\"error\"}", "5");
  Expect(body, "gufo_embedding_requests_in_flight", "0");
  // A runner that reports no wait adds no observations.
  Expect(body, "gufo_embedding_queue_seconds_count", "0");

  // A reported wait is observed whatever the status.
  server.queue_ms = 300.0;
  assert(server.Embed({Input({{Type::kText, "a"}})}) == EmbeddingStatus::kOk);
  server.status = EmbeddingStatus::kFailed;
  assert(server.Embed({Input({{Type::kText, "a"}})}) ==
         EmbeddingStatus::kFailed);
  server.status = EmbeddingStatus::kOk;
  server.queue_ms = -1.0;
  body = server.Scrape();
  Expect(body, "gufo_embedding_queue_seconds_count", "2");
  Expect(body, "gufo_embedding_queue_seconds_bucket{le=\"0.25\"}", "0");
  Expect(body, "gufo_embedding_queue_seconds_bucket{le=\"0.5\"}", "2");

  const auto fast_before = Bucket(body, "0.01");
  const auto all_before = Bucket(body, "+Inf");
  server.delay = std::chrono::milliseconds(20);
  assert(server.Embed({Input({{Type::kText, "a"}})}) == EmbeddingStatus::kOk);
  server.delay = std::chrono::milliseconds(0);
  body = server.Scrape();
  assert(Bucket(body, "0.01") == fast_before);
  assert(Bucket(body, "30") == Bucket(body, "+Inf"));
  assert(Bucket(body, "+Inf") == all_before + 1);

  server.status = EmbeddingStatus::kDeviceLost;
  assert(server.Embed({Input({{Type::kText, "a"}})}) ==
         EmbeddingStatus::kDeviceLost);
  assert(server.Embed({Input({{Type::kText, "a"}})}) ==
         EmbeddingStatus::kDeviceLost);
  body = server.Scrape();
  Expect(body, "gufo_embedding_requests_total{status=\"device_lost\"}", "2");
  Expect(body, "gufo_device_lost_total", "1");
  Expect(body, "gufo_embedding_requests_in_flight", "0");
  assert(body.find("llamacpp:") == std::string::npos);
}
