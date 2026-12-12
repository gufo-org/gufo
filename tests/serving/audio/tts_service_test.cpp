#include "src/serving/audio/tts_service.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <semaphore>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace std::chrono_literals;
using gufo::ext::SynthesisRequest;
using gufo::ext::SynthesisResult;
using gufo::server::TtsService;
using gufo::server::TtsServiceOptions;

void Check(bool condition,
           std::source_location at = std::source_location::current()) {
  if (!condition) {
    std::fprintf(stderr, "tts_service_test failed at line %u\n", at.line());
    std::abort();
  }
}

TtsService MakeService(TtsServiceOptions::Runner runner) {
  TtsServiceOptions options;
  options.validate_model = false;
  options.runner = std::move(runner);
  return TtsService(std::move(options));
}

// The first caller stalls on its first chunk. The runner waits for a second
// caller before reusing its scratch buffer, while it still owns the decoder.
void StalledReader(std::size_t chunks, std::size_t samples, bool overflow) {
  std::binary_semaphore blocked{0}, resume{0}, waiting{0};
  std::atomic<int> decoder{};
  auto service =
      MakeService([&](const auto& request, const auto&, auto* result, auto*) {
        const bool first = request.text == "first";
        const int id = first ? 1 : -1;
        Check(decoder.exchange(id) == 0);
        result->sample_rate = 24000;
        std::vector<float> scratch(first ? samples : 1);
        bool ok = true;
        for (std::size_t i = 0; i < (first ? chunks : 3); ++i) {
          scratch[0] = id * static_cast<float>(i + 1);
          if (!request.on_audio(scratch)) {
            ok = false;
            break;
          }
          if (first && !i)
            Check(waiting.try_acquire_for(5s));
        }
        Check(decoder.exchange(0) == id);
        Check(ok == !(first && overflow));
        return ok;
      });
  const auto start = [&](bool first) {
    return std::async(std::launch::async, [&, first] {
      const auto caller = std::this_thread::get_id();
      bool announced = false;
      const auto cancelled = [&] {
        Check(std::this_thread::get_id() == caller);
        if (!first && !std::exchange(announced, true))
          waiting.release();
        return false;
      };
      std::vector<float> received;
      SynthesisRequest request;
      request.text = first ? "first" : "second";
      request.on_audio = [&](std::span<const float> audio) {
        Check(std::this_thread::get_id() == caller);
        if (first && received.empty()) {
          blocked.release();
          resume.acquire();
        }
        Check(audio.size() == (first ? samples : 1));
        received.push_back(audio.front());
        return true;
      };
      SynthesisResult result;
      std::string error;
      const bool ok = service.Synthesize(request, cancelled, &result, &error);
      Check(ok == !(first && overflow));
      if (!ok)
        Check(!error.empty() && result.sample_rate == 0);
      return received;
    });
  };
  auto slow = start(true);
  Check(blocked.try_acquire_for(5s));
  auto fast = start(false);
  Check(fast.wait_for(5s) == std::future_status::ready);
  Check(fast.get() == std::vector<float>({-1, -2, -3}));
  resume.release();
  Check(slow.get() ==
        (overflow ? std::vector<float>{1} : std::vector<float>{1, 2, 3}));
}

// A provider may emit more than fits in the queue in a single call. A
// temporary stall must preserve every sample when the reader resumes.
void ResumedReader() {
  std::binary_semaphore blocked{0}, resume{0};
  std::vector<float> audio(3 * 512 * 1024 + 1);
  for (std::size_t i = 0; i < audio.size(); ++i)
    audio[i] = static_cast<float>(i);
  auto service =
      MakeService([&](const auto& request, const auto&, auto* result, auto*) {
        result->sample_rate = 24000;
        return request.on_audio(audio);
      });
  auto stream = std::async(std::launch::async, [&] {
    std::size_t offset = 0;
    SynthesisRequest request;
    request.on_audio = [&](std::span<const float> chunk) {
      if (offset == 0) {
        blocked.release();
        resume.acquire();
      }
      Check(!chunk.empty() && chunk.size() <= 512 * 1024);
      for (float sample : chunk) {
        Check(offset < audio.size() && sample == audio[offset]);
        ++offset;
      }
      return true;
    };
    SynthesisResult result;
    Check(service.Synthesize(request, {}, &result));
    Check(offset == audio.size());
  });
  Check(blocked.try_acquire_for(5s));
  resume.release();
  stream.get();
}

void FailedDelivery() {
  auto service = MakeService(
      [](const auto& request, const auto& cancelled, auto* result, auto*) {
        if (request.text == "runner")
          throw std::runtime_error("runner");
        result->sample_rate = 24000;
        const float sample = 1;
        Check(request.on_audio({&sample, 1}));
        // Do not finish until the caller has interrupted the running synthesis.
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (!cancelled()) {
          Check(std::chrono::steady_clock::now() < deadline);
          std::this_thread::yield();
        }
        return false;
      });
  for (std::string_view failure : {"disconnect", "cancel", "sink", "runner"}) {
    unsigned calls = 0;
    SynthesisRequest request;
    request.text = failure;
    request.on_audio = [&](auto) {
      ++calls;
      if (failure == "sink")
        throw std::runtime_error("sink");
      return failure != "disconnect";
    };
    SynthesisResult result;
    const auto cancelled = [&] { return failure == "cancel" && calls > 0; };
    try {
      Check(!service.Synthesize(request, cancelled, &result));
      Check((failure == "disconnect" || failure == "cancel") &&
            result.sample_rate == 0);
    } catch (const std::runtime_error& error) {
      Check(failure == error.what());
    }
    Check(calls == (failure == "runner" ? 0u : 1u));
  }
}
}  // namespace

int main() {
  StalledReader(3, 1, false);
  StalledReader(130, 1, true);         // Pending chunk count.
  StalledReader(3, 300 * 1024, true);  // Pending sample count.
  ResumedReader();
  FailedDelivery();
}
