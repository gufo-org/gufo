#include <atomic>
#include <cassert>
#include <chrono>
#include <memory>
#include <semaphore>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "gufo/ext/tts.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/serving/metrics/metrics_scrape.hpp"
#include "tests/support/audio_services.hpp"

namespace {

namespace ext = gufo::ext;
using gufo::server::HttpServer;
using gufo::server::TtsService;
using gufo::server::TtsServiceOptions;
using gufo::server::testing::Expect;
using gufo::server::testing::Sample;

constexpr std::string_view kWav =
    R"({"model":"tts-test","input":"hello","voice":"vivian"})";
constexpr std::string_view kPcm =
    R"({"model":"tts-test","input":"hello","voice":"vivian","response_format":"pcm"})";

enum class Mode { kOk, kError, kBlock, kLarge };

// Larger than the buffers of the connection and of both its sockets.
constexpr std::size_t kLargeSamples = 16'000'000;

class TtsServer {
public:
  TtsServer()
      : service(std::make_shared<TtsService>(TtsServiceOptions{
            .validate_model = false,
            .sample_rate = 24000,
            .variant = ext::TtsVariant::kCustomVoice,
            .conditioning = ext::DefaultTtsConditioningCapabilities(
                ext::TtsVariant::kCustomVoice),
            .model_id = "tts-test",
            .voices = {"vivian"},
            .runner =
                [this](const ext::SynthesisRequest& request,
                       const ext::CancellationCheck&,
                       ext::SynthesisResult* result, std::string* error) {
                  if (mode.load() == Mode::kBlock) {
                    ++entered;
                    release.acquire();
                  }
                  if (mode.load() == Mode::kError) {
                    *error = "injected";
                    return false;
                  }
                  result->sample_rate = 24000;
                  result->code_groups = 16;
                  result->codes.assign(32, 7);
                  // A streaming runner leaves its final result without samples.
                  const std::vector<float> samples(
                      mode.load() == Mode::kLarge ? kLargeSamples : 12000,
                      0.25F);
                  if (request.on_audio)
                    (void)request.on_audio(samples);
                  else
                    result->samples = samples;
                  return true;
                },
        })),
        server("127.0.0.1", 0, nullptr, nullptr, service) {
    std::string error;
    const bool started = server.start(&error);
    assert(started);
    (void)started;
    worker = std::jthread([this] { server.run(false); });
  }
  ~TtsServer() {
    server.stop();
    worker.join();
  }

  net::Socket Ask(std::string_view body) {
    const auto fd = ConnectTo("127.0.0.1", server.port());
    assert(fd != net::kInvalidSocket);
    std::string request = "POST /v1/audio/speech HTTP/1.1\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" +
                          std::string(body);
    std::string_view rest = request;
    while (!rest.empty()) {
      const auto count = net::SendNoSignal(fd, rest.data(), rest.size());
      assert(count > 0);
      rest.remove_prefix(static_cast<std::size_t>(count));
    }
    return fd;
  }

  static std::string Read(net::Socket fd, std::size_t limit = SIZE_MAX) {
    std::string response;
    char buffer[4096];
    while (response.size() < limit) {
      const auto count = net::Receive(fd, buffer, sizeof(buffer));
      assert(count >= 0);
      if (count == 0)
        break;
      response.append(buffer, static_cast<std::size_t>(count));
    }
    return response;
  }

  std::string Speak(std::string_view body) {
    const auto fd = Ask(body);
    auto response = Read(fd);
    net::CloseSocket(fd);
    return response;
  }

  std::string Scrape(std::string_view path = "/metrics") {
    return gufo::server::testing::Scrape(server, path);
  }

  std::atomic<Mode> mode{Mode::kOk};
  std::atomic<int> entered{0};
  std::counting_semaphore<> release{0};
  std::shared_ptr<TtsService> service;
  HttpServer server;
  std::jthread worker;
};

void WaitUntilInFlight(TtsServer& server, std::string_view count) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (server.entered.load() < 1 ||
         Sample(server.Scrape(), "gufo_tts_requests_in_flight") != count) {
    assert(std::chrono::steady_clock::now() < deadline);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

}  // namespace

int main() {
  TtsServer server;

  const auto fresh = server.Scrape();
  Expect(fresh, "gufo_tts_requests_total{status=\"ok\"}", "0");
  Expect(fresh, "gufo_tts_requests_in_flight", "0");
  Expect(fresh, "gufo_tts_request_seconds_count", "0");
  Expect(fresh, "gufo_tts_queue_seconds_count", "0");
  Expect(fresh, "gufo_tts_time_to_first_audio_seconds_count", "0");
  assert(fresh.find("llamacpp:") == std::string::npos);
  assert(fresh.find("gufo_asr_") == std::string::npos);
  assert(fresh.find("gufo_device_lost_total") == std::string::npos);
  assert(server.Scrape("/v1/metrics") == fresh);

  ExpectStatus(server.Speak(kWav), 200);
  auto body = server.Scrape();
  Expect(body, "gufo_tts_requests_total{status=\"ok\"}", "1");
  Expect(body, "gufo_tts_input_characters_total", "5");
  Expect(body, "gufo_tts_audio_seconds_total", "0.5");
  Expect(body, "gufo_tts_request_seconds_count", "1");
  Expect(body, "gufo_tts_real_time_factor_count", "1");
  Expect(body, "gufo_tts_queue_seconds_count", "1");
  Expect(body, "gufo_tts_time_to_first_audio_seconds_count", "0");

  ExpectStatus(server.Speak(kPcm), 200);
  body = server.Scrape();
  Expect(body, "gufo_tts_requests_total{status=\"ok\"}", "2");
  Expect(body, "gufo_tts_input_characters_total", "10");
  Expect(body, "gufo_tts_audio_seconds_total", "1");
  Expect(body, "gufo_tts_time_to_first_audio_seconds_count", "1");

  // The route answers a malformed body before the service runs.
  ExpectStatus(server.Speak("{"), 400);
  server.mode = Mode::kError;
  ExpectStatus(server.Speak(kWav), 500);
  body = server.Scrape();
  Expect(body, "gufo_tts_requests_total{status=\"ok\"}", "2");
  Expect(body, "gufo_tts_requests_total{status=\"error\"}", "1");
  Expect(body, "gufo_tts_requests_total{status=\"cancelled\"}", "0");
  Expect(body, "gufo_tts_request_seconds_count", "3");
  Expect(body, "gufo_tts_input_characters_total", "10");
  Expect(body, "gufo_tts_audio_seconds_total", "1");
  Expect(body, "gufo_tts_requests_in_flight", "0");

  // The runner takes one request at a time, so the second waits in the queue
  // while the gauge counts both.
  server.mode = Mode::kBlock;
  std::jthread first([&] { ExpectStatus(server.Speak(kWav), 200); });
  std::jthread second([&] { ExpectStatus(server.Speak(kWav), 200); });
  WaitUntilInFlight(server, "2");
  server.mode = Mode::kOk;
  server.release.release(2);
  first.join();
  second.join();
  body = server.Scrape();
  Expect(body, "gufo_tts_requests_in_flight", "0");
  Expect(body, "gufo_tts_requests_total{status=\"ok\"}", "4");
  Expect(body, "gufo_tts_queue_seconds_count", "5");

  server.mode = Mode::kLarge;
  const auto reader = server.Ask(kWav);
  const auto head = TtsServer::Read(reader, 4096);
  ExpectStatus(head, 200);
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  body = server.Scrape();
  Expect(body, "gufo_tts_requests_in_flight", "1");
  Expect(body, "gufo_tts_requests_total{status=\"ok\"}", "4");
  const auto rest = TtsServer::Read(reader);
  net::CloseSocket(reader);
  assert(head.size() + rest.size() > kLargeSamples * 2);
  body = server.Scrape();
  Expect(body, "gufo_tts_requests_in_flight", "0");
  Expect(body, "gufo_tts_requests_total{status=\"ok\"}", "5");
}
