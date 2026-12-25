// Runs fixed scenarios through the speech services, their HTTP routes and the
// `gufo serve asr` and `gufo serve tts` launches, with injected runners and
// providers, and compares the transcript with audio_scenarios.golden. The
// golden was recorded from the C++ services and launch that the gufo-audio
// crate replaced. `--record` prints a new one. The WebSocket sessions have
// their own golden, in audio_websocket_test.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <regex>
#include <semaphore>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/platform/os/env.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/audio_buffer.hpp"
#include "src/serving/audio/cpp/speech_runner.hpp"
#include "src/serving/audio/cpp/speech_serve_launch.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "tests/serving/api/http_server_test_helpers.hpp"
#include "tests/serving/api/route_answer.hpp"
#include "tests/serving/audio/synthesize.hpp"
#include "tests/support/serve_scenario.hpp"

namespace {

namespace ext = gufo::ext;
namespace fs = std::filesystem;
namespace server = gufo::server;
using gufo::test::Finish;
using gufo::test::RecordLog;
using gufo::test::Section;
using gufo::test::transcript;
using gufo::test::Write;
using Cancel = ext::CancellationCheck;
using namespace std::chrono_literals;

/// Takes stderr and the log while it lives.
class Capture {
public:
  Capture()
      : cerr_(std::cerr.rdbuf(text_.rdbuf())),
        clog_(std::clog.rdbuf(text_.rdbuf())) {}
  ~Capture() {
    std::cerr.rdbuf(cerr_);
    std::clog.rdbuf(clog_);
  }
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;
  std::string str() const { return text_.str(); }

private:
  std::ostringstream text_;
  std::streambuf* cerr_;
  std::streambuf* clog_;
};

void Until(const std::function<bool()>& reached) {
  const auto deadline = std::chrono::steady_clock::now() + 10s;
  while (!reached()) {
    if (std::chrono::steady_clock::now() > deadline) {
      // Threads still wait on the scenario, so nothing can unwind.
      const auto all = transcript.str();
      std::cout << all.substr(all.size() -
                              std::min<std::size_t>(all.size(), 2000))
                << "\naudio_scenario_test: a scenario is stuck here\n"
                << std::flush;
      std::_Exit(1);
    }
    std::this_thread::sleep_for(1ms);
  }
}

/// Metrics without the samples that depend on the clock.
std::string Stable(const std::string& metrics) {
  std::istringstream lines(metrics);
  std::string out;
  for (std::string line; std::getline(lines, line);) {
    if (line.find("_request_seconds_bucket") != std::string::npos ||
        line.find("_request_seconds_sum") != std::string::npos)
      line = line.substr(0, line.rfind(' ')) + " <time>";
    out += line + '\n';
  }
  return out;
}

/// The samples that are not zero.
void Counts(const server::AsrService& service) {
  std::istringstream lines(Stable(service.RenderMetrics()));
  for (std::string line; std::getline(lines, line);)
    if (!line.starts_with('#') && !line.ends_with(" 0") &&
        !line.ends_with("<time>"))
      transcript << "  # " << line << '\n';
}

std::string Seconds(std::string text) {
  text = std::regex_replace(text, std::regex(R"(dur=[-+.e0-9]+)"), "dur=N");
  return std::regex_replace(text, std::regex(R"(synthesis_ms=\d+)"),
                            "synthesis_ms=N");
}

// ---- Transcription service ----

using AsrRun = server::AsrServiceOptions::Runner;

/// Hears its audio's length and repeats what it was asked.
bool Hear(const ext::TranscriptionRequest& request, const Cancel& cancelled,
          ext::TranscriptionResult* result, std::string* error) {
  if (cancelled && cancelled()) {
    if (error)
      *error = "runner cancelled";
    return false;
  }
  const std::string text = "pcm=" + std::to_string(request.pcm16k.size()) +
                           " wav=" + std::to_string(request.wav.size()) +
                           " context=" + request.context +
                           " language=" + request.language.value_or("none") +
                           " tokens=" + std::to_string(request.max_new_tokens);
  for (const std::size_t part : {text.size() / 2, text.size()})
    if (request.on_text && !request.on_text(text.substr(0, part)))
      return false;
  if (result) {
    result->text = text;
    result->language = "English";
    result->audio_samples = 32000;
    result->chunks = 2;
    result->audio_tokens = 7;
    result->generated_ids = {1, 2, 3};
    result->timings.total_ms = 500;
    result->timings.queue_ms = 100;
  }
  return true;
}

AsrRun AsrFails(bool audio, bool request, std::string text) {
  return [=](const auto&, const auto&, auto* result, auto* error) {
    if (result) {
      result->invalid_audio = audio;
      result->invalid_request = request;
      result->timings.queue_ms = 20;
    }
    if (error)
      *error = text;
    return false;
  };
}

void Describe(const server::AsrService& service) {
  transcript << "  ready=" << service.ready() << " error='"
             << service.initialization_error() << "' id='" << service.model_id()
             << "' backend=" << service.backend_name()
             << " tokens=" << service.default_new_tokens() << '/'
             << service.maximum_new_tokens()
             << " seconds=" << service.maximum_audio_seconds()
             << " rate=" << service.input_sample_rate()
             << " live=" << service.supports_live()
             << " voice=" << service.supports_voice() << " aliases=";
  for (const auto& alias : service.model_aliases())
    transcript << '[' << alias << ']';
  transcript << " serves=";
  for (const std::string_view asked :
       {"", "qwen3-asr", "qwen3-asr-1.7b", "Qwen3-ASR", "first", "second",
        "runner-asr", "a-long-primary-model-name", "a-long-second-model-name"})
    transcript << service.serves_model(asked);
  transcript << '\n';
}

/// Answers false `polls` times, then true. Counts how often it was asked.
struct Polls {
  int left;
  int asked{0};
  Cancel check() {
    return [this] {
      ++asked;
      return left-- <= 0;
    };
  }
};

void Hears(std::string_view name, server::AsrService& service,
           const ext::TranscriptionRequest& request = {}, int polls = 1000,
           bool with_result = true, bool with_error = true) {
  transcript << "  " << name << ": ";
  ext::TranscriptionResult result;
  result.text = "stale";
  std::string error = "stale";
  Polls cancel{polls};
  try {
    const bool ok = service.Transcribe(request, cancel.check(),
                                       with_result ? &result : nullptr,
                                       with_error ? &error : nullptr);
    transcript << (ok ? "ok" : "failed");
  } catch (const std::exception& thrown) {
    transcript << "threw " << thrown.what();
  }
  transcript << " error='" << error << "' text='" << result.text
             << "' invalid=" << result.invalid_audio << result.invalid_request
             << " polls=" << cancel.asked << '\n';
}

server::AsrServiceOptions AsrOptions(AsrRun runner) {
  return {.validate_model = false, .runner = std::move(runner)};
}

void AsrServices() {
  Section("transcription service");
  transcript << "defaults:\n";
  AsrRun runner = Hear;
  auto options = AsrOptions(
      [&](const auto& request, const auto& cancelled, auto* result,
          auto* error) { return runner(request, cancelled, result, error); });
  server::AsrService service(options);
  Describe(service);
  transcript << Stable(service.RenderMetrics());
  Hears("a call", service);
  const std::vector<float> samples(160);
  Hears("audio", service,
        {.context = "names",
         .language = "en",
         .max_new_tokens = 9,
         .pcm16k = samples});
  Hears("no result", service, {}, 1000, false);
  Hears("no error text", service, {}, 1000, true, false);
  Counts(service);
  Hears("cancelled before it runs", service, {}, 0);
  Hears("cancelled before it runs, no outputs", service, {}, 0, false, false);
  Hears("cancelled while it runs", service, {}, 1);
  runner = AsrFails(false, false, "runner failed");
  Hears("a failure", service);
  Hears("a failure, no result", service, {}, 1000, false);
  Hears("a failure that ends cancelled", service, {}, 1);
  runner = AsrFails(true, false, "bad audio");
  Hears("bad audio", service);
  Hears("bad audio that ends cancelled", service, {}, 1);
  runner = AsrFails(false, true, "bad request");
  Hears("a bad request", service);
  runner = AsrFails(false, false, "");
  Hears("a failure without a text", service);
  runner = [](const auto&, const auto&, auto* result, auto*) -> bool {
    result->timings.queue_ms = 5;
    throw std::runtime_error("runner threw");
  };
  Hears("a runner that throws", service);
  runner = Hear;
  Hears("after the failures", service);
  try {
    ext::TranscriptionResult result;
    std::string error;
    (void)service.Transcribe(
        {}, []() -> bool { throw std::runtime_error("check threw"); }, &result,
        &error);
    transcript << "  the check returned\n";
  } catch (const std::exception& thrown) {
    transcript << "  a check that throws: " << thrown.what() << '\n';
  }
  Hears("after the check threw", service);
  Counts(service);

  // What the runner reports: no timings, a wait longer than the call, no rate.
  for (const auto& [total, queue, rate, count] :
       std::vector<std::tuple<double, double, std::uint32_t, std::size_t>>{
           {500, -1, 16000, 16000},
           {100, 400, 16000, 16000},
           {500, 0, 0, 16000},
           {500, 700'000, 8000, 0},
           {500, 0, 48000, 12000}}) {
    server::AsrService timed(
        AsrOptions([=](const auto&, const auto&, auto* result, auto*) {
          result->timings.total_ms = total;
          result->timings.queue_ms = queue;
          result->sample_rate = rate;
          result->audio_samples = count;
          return true;
        }));
    transcript << "timings " << total << ' ' << queue << ' ' << rate << ' '
               << count << ":\n";
    Hears("a call", timed);
    Counts(timed);
  }

  transcript << "names:\n";
  options.model_id = "first";
  options.model_aliases = {"second", "third"};
  Describe(server::AsrService(options));
  options.validate_model = true;
  transcript << "no provider:\n";
  server::AsrService invalid(options);
  Describe(invalid);
  Hears("a call", invalid);
  Hears("a cancelled call", invalid, {}, 0);
  Hears("a call without outputs", invalid, {}, 1000, false, false);
  Counts(invalid);
  options.validate_model = false;
  options.runner = {};
  options.model_root = "models/none";
  transcript << "no provider and no runner:\n";
  Describe(server::AsrService(options));
}

// ---- One request at a time ----

/// Requests that wait for each other, in the order they came.
class Line {
public:
  /// A request that stays in the runner until `Release`.
  void Enter(const std::string& name) {
    {
      const std::lock_guard lock(mutex_);
      order_ += name + ' ';
      most_ = std::max(most_, ++inside_);
    }
    release_.acquire();
    const std::lock_guard lock(mutex_);
    --inside_;
  }
  void Release(int count = 1) { release_.release(count); }
  std::size_t entered() {
    const std::lock_guard lock(mutex_);
    return static_cast<std::size_t>(std::ranges::count(order_, ' '));
  }
  std::string Take() {
    const std::lock_guard lock(mutex_);
    return std::exchange(order_, {}) + "most=" + std::to_string(most_);
  }

private:
  std::mutex mutex_;
  std::string order_;
  int inside_{0};
  int most_{0};
  std::counting_semaphore<> release_{0};
};

struct Asked {
  std::atomic<int> polls{0};
  std::atomic<bool> leave{false};
  std::future<std::string> answer;
  bool waiting() const { return polls >= 2; }
};

using Ask = std::function<std::string(const std::string&, const Cancel&)>;

/// Sixteen requests may wait behind the running one. They run in order, and
/// one that leaves gives its place up.
void OneAtATime(Line& line, const Ask& ask) {
  std::vector<std::unique_ptr<Asked>> asked;
  const auto start = [&](const std::string& name) {
    asked.push_back(std::make_unique<Asked>());
    auto& one = *asked.back();
    one.answer = std::async(std::launch::async, [&ask, &one, name] {
      return ask(name, [&one] {
        ++one.polls;
        return one.leave.load();
      });
    });
    return &one;
  };
  start("r0");
  Until([&] { return line.entered() == 1; });
  for (int i = 1; i <= 16; ++i) {
    const auto* one = start("r" + std::to_string(i));
    Until([&] { return one->waiting(); });
  }
  transcript << "  one too many: " << ask("r17", [] { return false; }) << '\n';
  asked[3]->leave = true;
  transcript << "  r3 leaves: " << asked[3]->answer.get() << '\n';
  const auto* last = start("r18");
  Until([&] { return last->waiting(); });
  transcript << "  again one too many: " << ask("r19", {}) << '\n';
  line.Release(17);
  for (std::size_t i = 0; i < asked.size(); ++i)
    if (i != 3)
      transcript << "  " << i << ": " << asked[i]->answer.get() << '\n';
  transcript << "  order: " << line.Take() << '\n';
}

void AsrGate() {
  Section("transcription queue");
  Line line;
  server::AsrService service(AsrOptions(
      [&](const auto& request, const auto&, auto* result, auto*) -> bool {
        line.Enter(request.context);
        if (request.context == "r5")
          throw std::runtime_error("r5 threw");
        result->text = request.context;
        result->timings.total_ms = 1;
        return true;
      }));
  OneAtATime(line, [&](const std::string& name, const Cancel& cancelled) {
    ext::TranscriptionResult result;
    result.text = "stale";
    std::string error;
    try {
      const bool ok =
          service.Transcribe({.context = name}, cancelled, &result, &error);
      return (ok ? "ok '" : "failed '") + error + "' text='" + result.text +
             '\'';
    } catch (const std::exception& thrown) {
      return "threw " + std::string(thrown.what());
    }
  });
  Counts(service);
}

// ---- Speech service ----

using TtsRun = server::TtsServiceOptions::Runner;

/// Three samples at 24 kHz, twice when it streams.
bool Say(const ext::SynthesisRequest& request, const Cancel& cancelled,
         ext::SynthesisResult* result, std::string* error) {
  if (cancelled && cancelled()) {
    if (error)
      *error = "runner cancelled";
    return false;
  }
  const std::vector<float> samples{-0.5F, 0, 2.0F};
  if (result) {
    result->sample_rate = 24000;
    result->code_groups = 16;
    result->codes.resize(48);
    if (!request.on_audio)
      result->samples = samples;
  }
  return !request.on_audio ||
         (request.on_audio(samples) && request.on_audio(samples));
}

TtsRun TtsFails(std::string text) {
  return [=](const auto&, const auto&, auto* result, auto* error) {
    if (result)
      result->samples = {1};
    if (error)
      *error = text;
    return false;
  };
}

void Describe(const server::TtsService& service) {
  const auto& cond = service.conditioning();
  transcript << "  ready=" << service.ready() << " error='"
             << service.initialization_error() << "' id='" << service.model_id()
             << "' backend="
             << server::ServeText(server::SpeechRunner(service).backend)
             << " rate=" << service.sample_rate()
             << " variant=" << static_cast<int>(service.variant())
             << " text_streaming=" << service.supports_text_streaming()
             << "\n   ";
  // Nothing asks a service that is not ready.
  if (service.ready())
    transcript << " conditioning=" << cond.unconditioned << cond.require_voice
               << static_cast<int>(cond.reference_audio)
               << cond.reference_presets << static_cast<int>(cond.instructions)
               << " default='" << cond.default_voice << "'";
  transcript << " voices=";
  for (const auto& voice : service.voices())
    transcript << '[' << voice << ']';
  transcript << " aliases=";
  for (const auto& alias : service.model_aliases())
    transcript << '[' << alias << ']';
  transcript << " serves=";
  for (const std::string_view asked :
       {"", "qwen3-tts", "qwen3-tts-12hz-1.7b-base", "first", "second",
        "runner-tts", "a-long-primary-model-name", "a-long-second-model-name"})
    transcript << service.serves_model(asked);
  transcript << '\n';
  for (const auto& voice : service.voices())
    if (const auto* preset = service.voice_preset(voice))
      transcript << "    preset " << voice
                 << ": rate=" << preset->reference_audio.sample_rate
                 << " channels=" << preset->reference_audio.channels
                 << " samples=" << preset->reference_audio.samples.size()
                 << " text='" << preset->reference_text
                 << "' embedding_only=" << preset->speaker_embedding_only
                 << " language='" << preset->language << "'\n";
}

void Says(std::string_view name, server::TtsService& service,
          const ext::SynthesisRequest& request = {}, int polls = 1000,
          bool with_result = true, bool with_error = true) {
  transcript << "  " << name << ": ";
  ext::SynthesisResult result;
  result.samples = {9, 9};
  result.sample_rate = 1;
  std::string error = "stale";
  Polls cancel{polls};
  try {
    const bool ok = gufo::test::Synthesize(service, request, cancel.check(),
                                           with_result ? &result : nullptr,
                                           with_error ? &error : nullptr);
    transcript << (ok ? "ok" : "failed");
  } catch (const std::exception& thrown) {
    transcript << "threw " << thrown.what();
  }
  transcript << " error='" << error << "' samples=" << result.samples.size()
             << " rate=" << result.sample_rate << " polls=" << cancel.asked
             << '\n';
}

server::TtsServiceOptions TtsOptions(TtsRun runner) {
  return {.validate_model = false, .runner = std::move(runner)};
}

void TtsServices() {
  Section("speech service");
  TtsRun runner = Say;
  auto options = TtsOptions(
      [&](const auto& request, const auto& cancelled, auto* result,
          auto* error) { return runner(request, cancelled, result, error); });
  for (const auto variant :
       {ext::TtsVariant::kBase, ext::TtsVariant::kVoiceDesign,
        ext::TtsVariant::kCustomVoice, ext::TtsVariant::kUnsupported}) {
    transcript << "variant " << static_cast<int>(variant) << ":\n";
    auto of = options;
    of.variant = variant;
    Describe(server::TtsService(of));
    of.model_id = "first";
    of.model_aliases = {"second"};
    of.voices = {"zoe", "adam"};
    Describe(server::TtsService(of));
    of.voice_presets = {{"narrator", {.reference_text = "Hello."}},
                        {"adam", {.language = "italian"}}};
    Describe(server::TtsService(of));
  }
  using Mode = ext::TtsConditioningMode;
  for (const bool unconditioned : {false, true})
    for (const auto audio :
         {Mode::kUnsupported, Mode::kOptional, Mode::kRequired})
      for (const bool presets : {false, true})
        for (const auto instructions : {Mode::kUnsupported, Mode::kRequired}) {
          auto of = options;
          of.conditioning = {.unconditioned = unconditioned,
                             .require_voice = false,
                             .default_voice = {},
                             .reference_audio = audio,
                             .reference_presets = presets,
                             .instructions = instructions};
          Describe(server::TtsService(of));
        }
  for (const std::uint32_t rate : {0U, 1U, 192000U, 192001U}) {
    auto of = options;
    of.sample_rate = rate;
    transcript << "rate " << rate << ":\n";
    server::TtsService service(of);
    Describe(service);
    Says("a call", service);
  }
  for (const bool concurrent : {false, true})
    for (const bool streaming : {false, true}) {
      auto of = options;
      of.concurrent = concurrent;
      of.supports_text_streaming = streaming;
      transcript << "concurrent=" << concurrent << " streaming=" << streaming
                 << " supports="
                 << server::TtsService(of).supports_text_streaming() << '\n';
    }

  for (const bool concurrent : {false, true}) {
    transcript << "calls, concurrent=" << concurrent << ":\n";
    auto of = options;
    of.concurrent = concurrent;
    server::TtsService service(of);
    std::size_t heard = 0;
    const ext::SynthesisRequest streamed{
        .text = "stream", .on_audio = [&](std::span<const float> samples) {
          heard += samples.size();
          return heard < 9;
        }};
    runner = Say;
    Says("a call", service);
    Says("a stream", service, streamed);
    Says("a stream the client leaves", service, streamed);
    transcript << "  heard " << heard << " samples\n";
    Says("no result", service, {}, 1000, false);
    Says("no result and no error", service, {}, 1000, false, false);
    Says("cancelled before it runs", service, {}, 0);
    Says("cancelled before it runs, no outputs", service, {}, 0, false, false);
    Says("cancelled while it runs", service, {}, 1);
    runner = TtsFails("runner failed");
    Says("a failure", service);
    Says("a failure without outputs", service, {}, 1000, false, false);
    runner = [](const auto&, const auto&, auto* result, auto*) {
      result->sample_rate = 22050;
      result->samples = {1, 2, 3};
      return true;
    };
    Says("another rate", service);
    Says("another rate, no error text", service, {}, 1000, true, false);
    runner = [](const auto&, const auto&, auto*, auto*) -> bool {
      throw std::runtime_error("runner threw");
    };
    Says("a runner that throws", service);
    runner = Say;
    Says("after the failures", service);
  }
  transcript << "no provider:\n";
  options.model_id = "first";
  options.validate_model = true;
  server::TtsService invalid(options);
  Describe(invalid);
  Says("a call", invalid);
  Says("a call without outputs", invalid, {}, 1000, false, false);
  options.validate_model = false;
  options.runner = {};
  options.model_root = "models/none";
  transcript << "no provider and no runner:\n";
  Describe(server::TtsService(options));
}

void TtsGate() {
  Section("speech queue");
  Line line;
  auto options =
      TtsOptions([&](const auto& request, const auto&, auto* result, auto*) {
        line.Enter(request.text);
        if (request.text == "r5")
          throw std::runtime_error("r5 threw");
        result->sample_rate = 24000;
        result->samples = {1};
        return true;
      });
  const auto ask = [&line](server::TtsService& service) {
    return [&](const std::string& name, const Cancel& cancelled) {
      ext::SynthesisResult result;
      result.samples = {9, 9};
      std::string error;
      try {
        const bool ok = gufo::test::Synthesize(service, {.text = name},
                                               cancelled, &result, &error);
        return (ok ? "ok '" : "failed '") + error +
               "' samples=" + std::to_string(result.samples.size());
      } catch (const std::exception& thrown) {
        return "threw " + std::string(thrown.what());
      }
    };
  };
  server::TtsService service(options);
  OneAtATime(line, ask(service));
  // A concurrent runner gets every request at once, past the queue's bound.
  options.concurrent = true;
  server::TtsService concurrent(options);
  std::vector<std::future<std::string>> answers;
  for (int i = 0; i < 20; ++i)
    answers.push_back(std::async(std::launch::async,
                                 [&] { return ask(concurrent)("c", {}); }));
  Until([&] { return line.entered() == 20; });
  line.Release(20);
  int ok = 0;
  for (auto& answer : answers)
    ok += answer.get().starts_with("ok");
  transcript << "concurrent: ok=" << ok
             << " most=" << line.Take().ends_with("most=20") << '\n';
}

// ---- HTTP handlers ----

void Answer(std::string_view name, const server::HttpResponse& response,
            int writes = 1000) {
  transcript << name << ": " << response.status << ' ' << response.reason;
  for (const auto& [key, value] : response.headers)
    transcript << " {" << key << ": " << Seconds(value) << '}';
  std::string body = response.body;
  if (response.streaming_body) {
    try {
      response.streaming_body([&](std::string_view part) {
        if (writes-- <= 0)
          return false;
        body += part;
        return true;
      });
    } catch (const std::exception& thrown) {
      body += "<threw " + std::string(thrown.what()) + '>';
    }
  }
  std::string shown;
  for (const char c : body) {
    if (c == '\n') {
      shown += "\\n";
    } else if (c >= ' ' && c <= '~') {
      shown += c;
    } else {
      char hex[5];
      (void)std::snprintf(hex, sizeof(hex), "\\x%02x",
                          static_cast<unsigned char>(c));
      shown += hex;
    }
  }
  transcript << "\n  body: " << shown
             << "\n  log: " << Seconds(response.log_details);
  if (response.stream_log)
    transcript << " stream: " << Seconds(response.stream_log->details)
               << " code='" << response.stream_log->error_code
               << "' sent=" << response.stream_log->error_event_sent;
  transcript << '\n';
}

/// PCM16 WAV of a ramp.
std::string Wav(std::size_t frames, std::uint32_t rate = 16000,
                std::uint16_t channels = 1) {
  std::string out;
  const auto put = [&](std::uint32_t value, int bytes) {
    for (int i = 0; i < bytes; ++i)
      out.push_back(static_cast<char>((value >> (8 * i)) & 255));
  };
  const auto data = static_cast<std::uint32_t>(frames * channels * 2);
  out += "RIFF";
  put(36 + data, 4);
  out += "WAVEfmt ";
  put(16, 4);
  put(1, 2);
  put(channels, 2);
  put(rate, 4);
  put(rate * channels * 2, 4);
  put(channels * 2U, 2);
  put(16, 2);
  out += "data";
  put(data, 4);
  for (std::size_t i = 0; i < frames * channels; ++i)
    put(static_cast<std::uint32_t>(i * 7 % 2000), 2);
  return out;
}

using Fields = std::vector<std::pair<std::string, std::string>>;

server::HttpRequest Upload(const Fields& fields, Cancel cancelled = {}) {
  server::HttpRequest request;
  request.method = "POST";
  request.path = "/v1/audio/transcriptions";
  request.headers = {{"Content-Type", "multipart/form-data; boundary=XyZ"}};
  for (const auto& [name, value] : fields)
    request.body += "--XyZ\r\nContent-Disposition: form-data; name=\"" + name +
                    '"' + (name == "file" ? "; filename=\"a.wav\"" : "") +
                    "\r\n\r\n" + value + "\r\n";
  request.body += "--XyZ--\r\n";
  request.is_cancelled = std::move(cancelled);
  return request;
}

void AsrRoutes() {
  Section("transcription routes");
  AsrRun runner = Hear;
  auto options = AsrOptions(
      [&](const auto& request, const auto& cancelled, auto* result,
          auto* error) { return runner(request, cancelled, result, error); });
  options.model_id = "first";
  options.model_aliases = {"second"};
  server::AsrService service(options);
  const auto post = [&](std::string_view name, Fields fields,
                        Cancel cancelled = {}, int writes = 1000) {
    fields.emplace_back("file", Wav(1600));
    try {
      Answer(name,
             gufo::test::HandleAudioAsrApiRequest(
                 Upload(fields, std::move(cancelled)), service),
             writes);
    } catch (const std::exception& thrown) {
      transcript << name << ": threw " << thrown.what() << '\n';
    }
  };
  post("json", {});
  post("alias", {{"model", "second"}, {"language", "en"}, {"prompt", "names"}});
  post("another model", {{"model", "other"}});
  post("text", {{"response_format", "text"}});
  post("verbose", {{"response_format", "verbose_json"}});
  post("the most tokens", {{"max_tokens", "512"}});
  post("too many tokens", {{"max_tokens", "513"}});
  post("a stream", {{"stream", "true"}});
  post("a stream the client leaves", {{"stream", "true"}}, {}, 1);
  post("cancelled", {}, [] { return true; });
  for (const std::string stream : {"false", "true"}) {
    runner = AsrFails(true, false, "bad audio");
    post("bad audio", {{"stream", stream}});
    runner = AsrFails(false, true, "bad language");
    post("a bad request", {{"stream", stream}});
    runner = AsrFails(false, false, "runner failed");
    post("a failure", {{"stream", stream}});
    runner = [](const auto&, const auto&, auto*, auto*) -> bool {
      throw std::runtime_error("runner threw");
    };
    post("a runner that throws", {{"stream", stream}});
    runner = Hear;
  }
  Counts(service);
}

void TtsRoutes() {
  Section("speech routes");
  std::string asked;
  TtsRun runner = Say;
  auto options = TtsOptions([&](const auto& request, const auto& cancelled,
                                auto* result, auto* error) {
    asked =
        "speaker=" + request.speaker + " language=" + request.language +
        " reference=" + std::to_string(request.reference_audio.samples.size()) +
        '@' + std::to_string(request.reference_audio.sample_rate) + " text='" +
        request.reference_text +
        "' embedding_only=" + std::to_string(request.speaker_embedding_only);
    return runner(request, cancelled, result, error);
  });
  options.model_id = "first";
  options.model_aliases = {"second"};
  options.variant = ext::TtsVariant::kBase;
  options.voice_presets = {{"narrator",
                            {.reference_audio = {24000, 1, {0.1F, 0.2F}},
                             .reference_text = "Ciao.",
                             .language = "italian"}},
                           {"plain",
                            {.reference_audio = {16000, 1, {0.3F}},
                             .speaker_embedding_only = true}}};
  server::TtsService service(options);
  const auto post = [&](std::string_view name, std::string body,
                        Cancel cancelled = {}, int writes = 1000) {
    server::HttpRequest request;
    request.method = "POST";
    request.path = "/v1/audio/speech";
    request.body = std::move(body);
    request.is_cancelled = std::move(cancelled);
    asked = "nothing";
    try {
      Answer(name, gufo::test::HandleAudioTtsApiRequest(request, service),
             writes);
    } catch (const std::exception& thrown) {
      transcript << name << ": threw " << thrown.what() << '\n';
    }
    transcript << "  asked: " << asked << '\n';
  };
  server::HttpRequest voices;
  voices.method = "GET";
  voices.path = "/v1/audio/voices";
  Answer("voices", gufo::test::HandleAudioTtsApiRequest(voices, service));
  post("no model", R"({"input":"Hey","voice":"narrator"})");
  post("a preset", R"({"model":"first","input":"Hi","voice":"narrator"})");
  post(
      "a preset in another language",
      R"({"model":"second","input":"Hi","voice":"plain","language":"french"})");
  post("another model", R"({"model":"x","input":"Hi","voice":"plain"})");
  post("another voice", R"({"model":"first","input":"Hi","voice":"nobody"})");
  post("no reference", R"({"model":"first","input":"Hi"})");
  const std::string pcm =
      R"({"model":"first","input":"Hi","voice":"plain","response_format":"pcm","stream":true)";
  const std::string sse = pcm + R"(,"stream_format":"sse"})";
  post("pcm", pcm + "}");
  post("sse", sse);
  post("pcm the client leaves", pcm + "}", {}, 1);
  post("sse the client leaves", sse, {}, 1);
  post("cancelled", R"({"model":"first","input":"Hi","voice":"plain"})",
       [] { return true; });
  post("pcm cancelled", pcm + "}", [] { return true; });
  const std::vector<std::pair<std::string_view, TtsRun>> failures{
      {"a failure", TtsFails("runner failed")},
      {"a failure without a text", TtsFails("")},
      {"another rate",
       [](const auto&, const auto&, auto* result, auto*) {
         result->sample_rate = 8000;
         return true;
       }},
      {"a runner that throws",
       [](const auto&, const auto&, auto*, auto*) -> bool {
         throw std::runtime_error("runner threw");
       }}};
  for (const auto& [name, fails] : failures) {
    runner = fails;
    post(name, R"({"model":"first","input":"Hi","voice":"plain"})");
    post(std::string(name) + ", pcm", pcm + "}");
    post(std::string(name) + ", sse", sse);
  }
}

// ---- A running server ----

/// A server with both services. Their runners go on until the client leaves or
/// the server stops, and count how they ended.
class Running {
public:
  explicit Running(bool concurrent)
      : tts(std::make_shared<server::TtsService>(server::TtsServiceOptions{
            .validate_model = false,
            .variant = ext::TtsVariant::kCustomVoice,
            .voices = {"vivian"},
            .runner =
                [this](const auto& request, const auto& cancelled, auto* result,
                       auto* error) {
                  result->sample_rate = 24000;
                  result->code_groups = 16;
                  if (request.text == "quick") {
                    result->samples = {0.5F};
                    return !request.on_audio ||
                           request.on_audio(std::vector<float>(2400));
                  }
                  ++entered;
                  // Text "flood" sends more than any socket buffer holds.
                  const std::vector<float> audio(
                      request.text == "flood" ? 480'000 : 240);
                  const bool ok = Hold(cancelled, [&] {
                    return !request.on_audio || request.on_audio(audio);
                  });
                  if (!ok)
                    *error = "stopped";
                  return ok;
                },
            .concurrent = concurrent})),
        asr(std::make_shared<server::AsrService>(server::AsrServiceOptions{
            .validate_model = false,
            .runner =
                [this](const auto& request, const auto& cancelled, auto* result,
                       auto* error) {
                  ++entered;
                  int step = 0;
                  std::string text;
                  const bool ok = Hold(cancelled, [&] {
                    if (++step <= 50)
                      text += 'a';
                    return !request.on_text || request.on_text(text);
                  });
                  result->text = text;
                  if (!ok)
                    *error = "stopped";
                  return ok;
                }})),
        http("127.0.0.1", 0, nullptr, nullptr, tts, asr,
             {.write_stall_timeout = 300ms}) {
    std::string error;
    if (!http.start(&error))
      throw std::runtime_error(error);
    worker_ = std::jthread([this] { http.run(false); });
  }
  ~Running() {
    http.stop();
    worker_.join();
  }
  Running(const Running&) = delete;
  Running& operator=(const Running&) = delete;

  net::Socket Send(const std::string& path, const std::string& body,
                   const std::string& type = "application/json") {
    const auto fd = ConnectTo("127.0.0.1", http.port());
    SendAll(fd, (body.empty() ? "GET " : "POST ") + path +
                    " HTTP/1.1\r\nContent-Type: " + type +
                    "\r\nContent-Length: " + std::to_string(body.size()) +
                    "\r\n\r\n" + body);
    return fd;
  }

  std::shared_ptr<server::TtsService> tts;
  std::shared_ptr<server::AsrService> asr;
  server::HttpServer http;
  std::atomic<int> entered{0};
  std::atomic<int> cancelled_runs{0};
  std::atomic<int> refused_writes{0};

private:
  bool Hold(const Cancel& cancelled, const std::function<bool()>& step) {
    for (;;) {
      if (cancelled()) {
        ++cancelled_runs;
        return false;
      }
      if (!step()) {
        ++refused_writes;
        return false;
      }
      std::this_thread::sleep_for(2ms);
    }
  }
  std::jthread worker_;
};

std::string ReadAll(net::Socket fd) {
  std::string out;
  char buffer[4096];
  for (;;) {
    const auto count = net::Receive(fd, buffer, sizeof(buffer));
    if (count <= 0)
      break;
    out.append(buffer, static_cast<std::size_t>(count));
  }
  net::CloseSocket(fd);
  return out;
}

std::string StatusLine(const std::string& response) {
  return response.empty() ? "nothing"
                          : response.substr(0, response.find("\r\n"));
}

std::string Speak(std::string_view text, bool stream) {
  return R"({"model":"qwen3-tts","voice":"vivian","input":")" +
         std::string(text) + '"' +
         (stream ? R"(,"response_format":"pcm","stream":true})" : "}");
}

void Servers() {
  Section("speech server");
  const Capture quiet;
  const std::string speech = "/v1/audio/speech";
  const std::string hear = "/v1/audio/transcriptions";
  const auto upload = Upload({{"stream", "true"}, {"file", Wav(1600)}});
  const std::string form = "multipart/form-data; boundary=XyZ";
  {
    Running serving(false);
    for (const std::string path :
         {"/health", "/v1/models", "/v1/audio/voices"}) {
      const auto response = ReadAll(serving.Send(path, ""));
      auto body = response.substr(response.find("\r\n\r\n") + 4);
      body = std::regex_replace(body, std::regex(R"("created":\d+)"),
                                "\"created\":N");
      transcript << path << ": " << StatusLine(response) << ' ' << body << '\n';
    }
    // Two wait behind a running stream; the clients leave, waiting ones first.
    const auto running = serving.Send(speech, Speak("hold", true));
    Until([&] { return serving.entered == 1; });
    const auto waiting = serving.Send(speech, Speak("hold", false));
    const auto streamed = serving.Send(speech, Speak("hold", true));
    std::this_thread::sleep_for(100ms);
    net::CloseSocket(waiting);
    net::CloseSocket(streamed);
    std::this_thread::sleep_for(200ms);
    transcript << "waiting clients left: entered=" << serving.entered
               << " cancelled=" << serving.cancelled_runs << '\n';
    net::CloseSocket(running);
    Until([&] { return serving.cancelled_runs + serving.refused_writes == 1; });
    transcript << "the running client left: next "
               << StatusLine(
                      ReadAll(serving.Send(speech, Speak("quick", false))))
               << " entered=" << serving.entered << '\n';
    const auto transcribing = serving.Send(hear, upload.body, form);
    Until([&] { return serving.entered == 2; });
    net::CloseSocket(transcribing);
    Until([&] { return serving.cancelled_runs + serving.refused_writes == 2; });
    transcript << "a transcription client left\n";
  }
  {
    // A client that stops reading holds back no other request.
    Running serving(true);
    const auto stuck = serving.Send(speech, Speak("flood", true));
    Until([&] { return serving.entered == 1; });
    transcript << "beside a client that does not read: "
               << StatusLine(
                      ReadAll(serving.Send(speech, Speak("quick", true))))
               << " ended=" << serving.cancelled_runs + serving.refused_writes
               << '\n';
    Until([&] { return serving.cancelled_runs + serving.refused_writes == 1; });
    transcript << "the client that does not read was dropped\n";
    net::CloseSocket(stuck);
  }
  for (const bool concurrent : {false, true}) {
    // Stopping with streams open: what each runner and client sees.
    Running serving(concurrent);
    std::vector<net::Socket> clients;
    clients.push_back(serving.Send(speech, Speak("hold", true)));
    Until([&] { return serving.entered == 1; });
    clients.push_back(serving.Send(hear, upload.body, form));
    Until([&] { return serving.entered == 2; });
    clients.push_back(serving.Send(speech, Speak("hold", false)));
    if (concurrent)
      Until([&] { return serving.entered == 3; });
    std::this_thread::sleep_for(100ms);
    // Nothing but the stop ends these runners.
    serving.http.stop();
    Until([&] {
      return serving.cancelled_runs + serving.refused_writes == serving.entered;
    });
    transcript << "stop, concurrent=" << concurrent
               << ": entered=" << serving.entered << '\n';
    for (const auto fd : clients)
      transcript << "  client: " << StatusLine(ReadAll(fd)) << '\n';
  }
}

// ---- `gufo serve` ----

/// What the fake providers answer.
struct Provider {
  bool create{true};
  bool factory_throws{false};
  bool probe_throws{false};
  std::string error{"weights are missing"};
  std::string id;
  std::size_t default_tokens{256};
  std::size_t maximum_tokens{512};
  std::uint64_t seconds{1800};
  std::uint32_t input_rate{16000};
  std::uint32_t output_rate{24000};
  bool sessions{false};
  bool concurrent{false};
  ext::TtsVariant variant{ext::TtsVariant::kBase};
  std::optional<ext::TtsConditioningCapabilities> conditioning;
  std::vector<std::string> voices;
} provider;

struct FakeLive : ext::LiveTranscription {
  bool Push(std::span<const float>, const Text& on_text,
            std::string* error) override {
    if (on_text && !on_text("a")) {
      *error = "stopped";
      return false;
    }
    text_ += 'a';
    return true;
  }
  bool Finish(const Text&, std::string*) override { return true; }
  const std::string& text() const override { return text_; }
  std::string text_;
};

struct FakeVoice : ext::VoiceConversation {
  bool Configure(const Settings&, std::string*) override { return true; }
  bool AppendAudio(std::span<const float>, std::string*) override {
    return true;
  }
  bool CommitAudio(std::size_t*, std::string*) override { return true; }
  bool ClearAudio(std::string*) override { return true; }
  bool audio_open() const override { return true; }
  bool AddUserText(std::string_view, std::string*) override { return true; }
  bool AddToolOutputs(std::span<const std::string>, std::string*) override {
    return true;
  }
  bool Respond(const Settings&, const Callbacks&, Reply*,
               std::string*) override {
    return true;
  }
  bool TruncateReply(std::size_t, std::string*) override { return true; }
  std::vector<std::string> voices() const override { return {"own"}; }
};

struct LaunchedAsr : ext::AsrRunner {
  // In the log, so that a failed launch shows what it unloads and when.
  ~LaunchedAsr() override { std::clog << "runner unloaded\n"; }
  bool Transcribe(const ext::TranscriptionRequest& request,
                  const Cancel& cancelled, ext::TranscriptionResult* result,
                  std::string* error) override {
    if (request.context == "enter") {
      std::unique_lock lock(mutex);
      ++inside;
      both.notify_all();
      both.wait_for(lock, 5s, [&] { return inside == 2; });
      return inside == 2;
    }
    return Hear(request, cancelled, result, error);
  }
  std::string ModelId() const override { return provider.id; }
  std::size_t DefaultNewTokens() const override {
    return provider.default_tokens;
  }
  std::size_t MaximumNewTokens() const override {
    return provider.maximum_tokens;
  }
  std::uint64_t MaximumAudioSeconds() const override {
    return provider.seconds;
  }
  std::uint32_t InputSampleRate() const override { return provider.input_rate; }
  std::string BackendName() const override { return "fake-backend"; }
  std::unique_ptr<ext::LiveTranscription> CreateLiveTranscription(
      const ext::LiveTranscriptionOptions& options,
      std::string* error) override {
    if (options.rate == 1) {
      *error = "no such rate";
      return nullptr;
    }
    return std::make_unique<FakeLive>();
  }
  bool SupportsLiveTranscription() const override { return provider.sessions; }
  std::unique_ptr<ext::VoiceConversation> CreateVoiceConversation(
      std::uint32_t rate, std::string* error) override {
    if (rate == 1) {
      *error = "no such rate";
      return nullptr;
    }
    return std::make_unique<FakeVoice>();
  }
  bool SupportsVoiceConversation() const override { return provider.sessions; }
  std::mutex mutex;
  std::condition_variable both;
  int inside{0};
};

struct LaunchedTts : ext::TtsRunner {
  ~LaunchedTts() override { std::clog << "runner unloaded\n"; }
  bool Synthesize(const ext::SynthesisRequest& request, const Cancel& cancelled,
                  ext::SynthesisResult* result, std::string* error) override {
    return Say(request, cancelled, result, error);
  }
  std::vector<std::string> Voices() const override { return provider.voices; }
  ext::TtsVariant Variant() const override { return provider.variant; }
  std::uint32_t SampleRate() const override { return provider.output_rate; }
  ext::TtsConditioningCapabilities Conditioning() const override {
    return provider.conditioning.value_or(
        ext::DefaultTtsConditioningCapabilities(provider.variant));
  }
  std::string ModelId() const override { return provider.id; }
  bool Concurrent() const override { return provider.concurrent; }
  bool SupportsTextStreaming() const override { return true; }
};

std::string FileName(const std::string& path) {
  return fs::path(path).filename().string();
}

template<typename Runner, typename Base>
std::unique_ptr<Base> Create(const std::string& root, std::size_t context,
                             const std::string& projector,
                             const ext::ParsedOptions& options,
                             std::string* error) {
  std::clog << "create " << FileName(root) << " context=" << context
            << " projector=" << FileName(projector);
  for (const auto& [name, value] : options)
    if (const auto* number = std::get_if<std::int64_t>(&value))
      std::clog << ' ' << name << '=' << *number;
  std::clog << '\n';
  if (provider.factory_throws)
    throw std::runtime_error("provider threw");
  if (!provider.create) {
    *error = provider.error;
    return nullptr;
  }
  return std::make_unique<Runner>();
}

bool Probe(std::string_view root, std::string_view name) {
  if (provider.probe_throws)
    throw std::runtime_error("probe threw");
  std::clog << "probe " << name << '\n';
  return root.ends_with(name);
}

/// A provider with options and queues, one with neither, one that cannot
/// create a runner, and the names the transcription service falls back to.
void RegisterProviders() {
  const auto create_asr = [](const ext::AsrRunnerOptions& options,
                             std::string* error) {
    return Create<LaunchedAsr, ext::AsrRunner>(
        options.model_root, options.maximum_context_tokens,
        options.projector_path, options.provider_options, error);
  };
  const auto create_tts = [](const ext::TtsRunnerOptions& options,
                             std::string* error) {
    return Create<LaunchedTts, ext::TtsRunner>(
        options.model_root, options.maximum_context_tokens,
        options.projector_path, options.provider_options, error);
  };
  const auto fake = [](std::string_view root) { return Probe(root, "fake"); };
  const auto other = [](std::string_view root) { return Probe(root, "other"); };
  const auto bare = [](std::string_view root) { return Probe(root, "bare"); };
  ext::RegisterAsrProvider(
      {.id = "fake-asr", .probe = fake, .create_with_options = create_asr});
  ext::RegisterAsrProvider(
      {.id = "other-asr",
       .probe = other,
       .create = [](const std::string& root, std::size_t context,
                    std::string* error) {
         return Create<LaunchedAsr, ext::AsrRunner>(root, context, "none", {},
                                                    error);
       }});
  ext::RegisterAsrProvider({.id = "bare-asr", .probe = bare});
  ext::RegisterTtsProvider(
      {.id = "fake-tts", .probe = fake, .create_with_options = create_tts});
  ext::RegisterTtsProvider(
      {.id = "other-tts",
       .probe = other,
       .create = [](const std::string& root, std::size_t context,
                    std::string* error) {
         return Create<LaunchedTts, ext::TtsRunner>(root, context, "none", {},
                                                    error);
       }});
  ext::RegisterTtsProvider({.id = "bare-tts", .probe = bare});
}

constexpr const char* kQueueCap = "GPU_MAX_HW_QUEUES";
/// Not the default of an audio launch, so that a launch which does not ask the
/// provider shows. The launches count no queues in use, so it always fits.
constexpr std::uint32_t kDeclaredQueues = 3;

struct Launched {
  server::ServeServerConfig shared{};
  bool check_only{false};
  std::vector<std::string> tokens{};
  /// Compute queues other processes hold.
  int queues_in_use{0};
};

/// Runs the launch and records its result, what it logged, in order, and the
/// service it started. The queue count is recorded only where the provider
/// declares one, as the default depends on the machine.
void Serve(std::string_view name, server::SpeechServeConfig config,
           const fs::path& base, Launched how = {},
           const std::function<void(server::ServeServices&)>& use = {}) {
  transcript << name << ":\n";
  std::string result;
  std::string after;
  std::string log;
  (void)gufo::platform::SetEnv(kQueueCap, "");
  {
    const Capture capture;
    ext::Registry registry;
    registry.BeginExtension({.name = "fake-extension"});
    for (const bool tts : {false, true}) {
      const std::string suffix = tts ? "-tts" : "-asr";
      const std::string command = tts ? "serve tts" : "serve asr";
      const auto capability = tts ? ext::Capability::kSpeechSynthesis
                                  : ext::Capability::kSpeechRecognition;
      registry.AddProvider(
          {.id = "fake" + suffix,
           .capability = capability,
           .options = {{"--threads", ext::OptionType::kInteger, {command}, ""}},
           .available = true,
           .hardware_queues = kDeclaredQueues});
      registry.AddProvider({.id = "other" + suffix,
                            .capability = capability,
                            .available = true});
    }
    {
      server::ServeLaunchContext context(
          registry, how.shared,
          {.command = config.tts ? "serve tts" : "serve asr",
           .tokens = how.tokens},
          how.check_only);
      const auto sys_root =
          base / ("gpu-queues-" + std::to_string(how.queues_in_use));
      for (int queue = 0; queue < how.queues_in_use; ++queue) {
        const auto directory =
            sys_root / "class/kfd/kfd/proc/1/queues" / std::to_string(queue);
        fs::create_directories(directory);
        std::ofstream(directory / "type") << 0;
      }
      context.set_sys_root(sys_root);
      try {
        const auto returned = server::LaunchSpeechServer(context, config);
        result = returned
                     ? "exit=" + std::to_string(returned->exit_code) +
                           " usage=" + std::to_string(returned->print_usage)
                     : "serves";
      } catch (const std::exception& thrown) {
        result = "threw " + std::string(thrown.what());
      }
      if (result == "serves") {
        std::ostringstream outer;
        std::swap(transcript, outer);
        auto& services = context.services();
        if (services.asr)
          Describe(*services.asr);
        if (services.tts)
          Describe(*services.tts);
        if (use)
          use(services);
        std::swap(transcript, outer);
        after = outer.str();
      }
    }
    log = capture.str();
  }
  const char* queues = std::getenv(kQueueCap);
  const std::string cap = queues == nullptr ? "" : queues;
  // RecordLog drops the warning, which depends on the machine elsewhere.
  if (const auto at = log.find("event=queue_budget_exceeded");
      at != std::string::npos)
    transcript << "  warned: " << log.substr(at, log.find('\n', at) - at)
               << '\n';
  RecordLog(std::move(log), base);
  if (config.model.filename() == "fake" || cap.empty())
    transcript << "  queues="
               << (cap.empty()                              ? "unset"
                   : cap == std::to_string(kDeclaredQueues) ? "declared"
                                                            : cap)
               << '\n';
  transcript << "  " << result << '\n' << after;
}

void Launches(const fs::path& base, bool tts) {
  Section(tts ? "speech launch" : "transcription launch");
  const auto model = [&](const char* directory) {
    server::SpeechServeConfig config;
    config.tts = tts;
    config.model = base / directory;
    config.context = 4096;
    return config;
  };
  const auto run =
      [&](std::string_view name, server::SpeechServeConfig config,
          Launched how = {},
          const std::function<void(server::ServeServices&)>& use = {}) {
        Serve(name, std::move(config), base, std::move(how), use);
      };
  auto none = model("fake");
  none.model.clear();
  server::ServeServerConfig bad_port;
  bad_port.port = 70000;
  run("no model", none);
  run("check without a model", none, {.check_only = true});
  run("a bad port without a model", none, {.shared = bad_port});
  run("check", model("fake"), {.check_only = true});
  run("a bad port", model("fake"), {.shared = bad_port});
  run("an unknown option", model("fake"), {.tokens = {"--nope"}});
  run("an unknown option and a bad port", model("fake"),
      {.shared = bad_port, .tokens = {"--nope"}});
  auto small = model("fake");
  small.context = tts ? 0 : 31;
  run("too small a context", small);
  run("check too small a context", small, {.check_only = true});
  small.model.clear();
  run("too small a context without a model", small);
  small = model("fake");
  small.context = tts ? 1 : 32;
  run("the smallest context", small);
  server::ServeServerConfig shared;
  shared.log_level = server::LogLevel::kError;
  run("quiet", model("fake"), {.shared = shared});
  server::Logger::SetLevel(server::LogLevel::kInfo);

  auto full = model("fake");
  full.mmproj = base / "mmproj.gguf";
  full.served_model_names = {"first", "second", "third"};
  run("everything", full, {.tokens = {"--threads", "4"}});
  run("the last free queues", model("fake"), {.queues_in_use = 6});
  run("no free queues", model("fake"), {.queues_in_use = 7});
  auto long_names = model("fake");
  // Longer than a string keeps inside itself.
  long_names.served_model_names = {"a-long-primary-model-name",
                                   "a-long-second-model-name"};
  run("long names", long_names);
  auto unnamed = model("fake");
  unnamed.served_model_names = {""};
  run("an empty name", unnamed);
  provider.id = tts ? "runner-tts" : "runner-asr";
  run("the runner's name", model("fake"));
  run("an empty name and the runner's", unnamed);
  run("a name before the runner's", full);
  provider = {};
  run("another provider", model("other"));
  auto projector = model("other");
  projector.mmproj = base / "mmproj.gguf";
  run("a projector it does not take", projector);
  run("a provider that cannot create", model("bare"));
  run("an unknown model", model("unknown"));
  auto named = model("unknown");
  named.served_model_names = {tts ? "fake-tts" : "fake-asr"};
  run("an unknown model with a provider's name", named);

  provider.probe_throws = true;
  run("a probe that throws", model("fake"));
  run("a probe that throws, check", model("fake"), {.check_only = true});
  run("a probe that throws, no model", none);
  run("a probe that throws, a bad port", model("fake"), {.shared = bad_port});
  run("a probe that throws, an unknown option", model("fake"),
      {.tokens = {"--nope"}});
  provider = {};
  provider.create = false;
  run("a failed load", model("fake"));
  provider.error.clear();
  run("a failed load without a text", model("fake"));
  provider = {};
  provider.factory_throws = true;
  run("a load that throws", model("fake"));
  provider = {};
}

void AsrLaunches(const fs::path& base) {
  Launches(base, false);
  server::SpeechServeConfig config;
  config.model = base / "fake";
  config.context = 1024;
  // Voices are a TTS option; the transcription launch does not read them.
  config.voice_specs = {{"a", "missing.wav"}};
  Serve("voices", config, base);
  const auto with = [&](std::string_view name, auto change) {
    provider = {};
    change(provider);
    Serve(name, config, base);
    provider = {};
  };
  with("no seconds", [](auto& p) { p.seconds = 0; });
  with("no default tokens", [](auto& p) { p.default_tokens = 0; });
  with("too many default tokens", [](auto& p) { p.default_tokens = 513; });
  with("as many default tokens", [](auto& p) { p.default_tokens = 512; });
  with("too low a rate", [](auto& p) { p.input_rate = 7999; });
  with("the lowest rate", [](auto& p) { p.input_rate = 8000; });
  with("the highest rate", [](auto& p) { p.input_rate = 192000; });
  with("too high a rate", [](auto& p) { p.input_rate = 192001; });
  // The routes tell the client what the provider says of itself.
  provider.id = "own-id";
  provider.input_rate = 8000;
  provider.default_tokens = 77;
  provider.maximum_tokens = 99;
  provider.seconds = 1;
  Serve("a provider's own values", config, base, {},
        [](server::ServeServices& services) {
          const auto post = [&](std::string_view name, Fields fields,
                                std::size_t samples = 1600) {
            fields.emplace_back("file", Wav(samples));
            Answer(name,
                   gufo::test::HandleAudioAsrApiRequest(Upload(fields, {}),
                                                        *services.asr),
                   1000);
          };
          post("json", {});
          post("verbose", {{"response_format", "verbose_json"}});
          post("stream", {{"stream", "true"}});
          post("as many tokens", {{"max_tokens", "99"}});
          post("too many tokens", {{"max_tokens", "100"}});
          post("its model", {{"model", "own-id"}});
          post("another model", {{"model", "other"}});
          post("too long", {}, 16000 * 2);
        });
  provider = {};
  provider.sessions = true;
  Serve("sessions", config, base, {}, [](server::ServeServices& services) {
    auto& service = *services.asr;
    Hears("a call", service);
    // A native runner admits its requests itself.
    std::vector<std::future<bool>> calls;
    for (int i = 0; i < 2; ++i)
      calls.push_back(std::async(std::launch::async, [&] {
        ext::TranscriptionResult result;
        std::string error;
        return service.Transcribe({.context = "enter"}, {}, &result, &error);
      }));
    for (auto& call : calls)
      transcript << "  together: " << call.get() << '\n';
    std::string error;
    transcript << "  refused: "
               << (service.CreateLiveTranscription({.rate = 1}, &error) ==
                   nullptr)
               << error
               << (service.CreateVoiceConversation(1, &error) == nullptr)
               << error << '\n';
    auto live = service.CreateLiveTranscription({.rate = 16000}, &error);
    auto rateless = service.CreateLiveTranscription({.rate = 0}, &error);
    auto voice = service.CreateVoiceConversation(24000, &error);
    const std::vector<float> samples(4000);
    const auto stop = [](std::string_view) { return false; };
    const auto go = [](std::string_view) { return true; };
    transcript << "  push " << live->Push(samples, go, &error)
               << live->Push(samples, stop, &error) << error
               << rateless->Push(samples, go, &error)
               << live->Finish(go, &error) << live->text() << ' '
               << voice->voices().front() << voice->audio_open()
               << voice->supports_response_options()
               << voice->DeleteUserTurn(&error) << error << '\n';
    Counts(service);
    live.reset();
    voice.reset();
    Counts(service);
  });
  provider = {};
  transcript << "sessions this model has none of:\n";
  const Capture quiet;
  server::AsrService service({.model_root = "models/fake"});
  std::string error;
  transcript << "  " << (service.CreateLiveTranscription({}, &error) == nullptr)
             << error;
  transcript << ' '
             << (service.CreateVoiceConversation(24000, &error) == nullptr)
             << error << '\n';
  // The two built-in names stand for each other.
  transcript << "the built-in names:\n";
  server::AsrServiceOptions options;
  options.validate_model = false;
  options.model_id = "qwen3-asr-1.7b";
  Describe(server::AsrService(options));
  ext::RegisterAsrProvider(
      {.id = "qwen3-asr",
       .create = [](const std::string&, std::size_t, std::string*) {
         return std::unique_ptr<ext::AsrRunner>(
             std::make_unique<LaunchedAsr>());
       }});
  Describe(server::AsrService(options));
  options.model_id.clear();
  Describe(server::AsrService(options));
  options.model_id = "qwen3-asr";
  Describe(server::AsrService(options));
  options.validate_model = true;
  Describe(server::AsrService(options));
}

void TtsLaunches(const fs::path& base) {
  Launches(base, true);
  const auto voices = base / "voices";
  Write(voices / "plain.wav", Wav(240, 24000));
  Write(voices / "stereo.wav", Wav(100, 48000, 2));
  Write(voices / "sidecar.wav", Wav(240, 24000));
  Write(voices / "sidecar.txt", "From the sidecar.\r\n\n");
  Write(voices / "blank.wav", Wav(240, 24000));
  Write(voices / "blank.txt", "\r\n\n");
  Write(voices / "text.txt", "From\na file.\n");
  Write(voices / "empty.txt", "");
  Write(voices / "empty.wav", "");
  // In the code page of a Western Windows, so that the path has a native form.
  const auto accented = voices / u8"caf\u00e9.wav";
  Write(accented, Wav(240, 24000));
  Write(voices / u8"caf\u00e9.txt", "From a caf\u00e9.");
  Write(voices / "broken.wav", "not a WAV");
  Write(voices / "cut.wav", Wav(240, 24000).substr(0, 100));
  Write(voices / "silent.wav", Wav(0, 24000));
  Write(voices / "long.wav", Wav(8000 * 30 + 1, 8000));
  Write(voices / "longest.wav", Wav(8000 * 30, 8000));
  const auto file = [&](const char* name) { return (voices / name).string(); };
  const auto run = [&](std::string_view name,
                       std::vector<std::pair<std::string, std::string>> specs,
                       std::map<std::string, std::string> texts = {},
                       std::map<std::string, std::string> languages = {},
                       Launched how = {}, std::size_t context = 4096) {
    server::SpeechServeConfig config;
    config.tts = true;
    config.model = base / "fake";
    config.context = context;
    config.voice_specs = std::move(specs);
    config.voice_text_specs = std::move(texts);
    config.voice_lang_specs = std::move(languages);
    Serve(name, config, base, std::move(how));
  };
  run("voices",
      {{"z", file("plain.wav")},
       {"side", file("sidecar.wav")},
       {"blank", file("blank.wav")},
       {"stereo", file("stereo.wav")},
       {"longest", file("longest.wav")}},
      {}, {{"side", "italian"}, {"z", ""}});
  run("voice texts",
      {{"file", file("sidecar.wav")},
       {"literal", file("sidecar.wav")},
       {"empty", file("sidecar.wav")},
       {"emptyfile", file("sidecar.wav")},
       {"directory", file("sidecar.wav")}},
      {{"file", file("text.txt")},
       {"literal", "Spoken words.\n"},
       {"empty", ""},
       {"emptyfile", file("empty.txt")},
       {"directory", "."}});
  run("an accented path",
      {{"side", accented.string()}, {"file", file("plain.wav")}},
      {{"file", (voices / u8"caf\u00e9.txt").string()}});
  run("a voice twice", {{"a", file("plain.wav")}, {"a", file("missing.wav")}});
  run("a missing voice", {{"a", file("missing.wav")}});
  run("a missing voice, check", {{"a", file("missing.wav")}}, {}, {},
      {.check_only = true});
  run("a missing voice and no context", {{"a", file("missing.wav")}}, {}, {},
      {}, 0);
  run("voices, check", {{"a", file("plain.wav")}}, {}, {},
      {.check_only = true});
  for (const char* name :
       {"empty.wav", "broken.wav", "cut.wav", "silent.wav", "long.wav"})
    run(name, {{"a", file(name)}});
  run("texts for nobody", {{"a", file("plain.wav")}}, {{"c", "x"}, {"b", "x"}},
      {{"d", "x"}});
  run("a language for nobody", {{"a", file("plain.wav")}}, {{"a", "x"}},
      {{"d", "x"}});

  const auto with = [&](std::string_view name, auto change,
                        bool preset = false) {
    provider = {};
    change(provider);
    run(name,
        preset
            ? std::vector<
                  std::pair<std::string, std::string>>{{"a", file("plain.wav")}}
            : std::vector<std::pair<std::string, std::string>>{});
    provider = {};
  };
  with("custom voices", [](auto& p) {
    p.variant = ext::TtsVariant::kCustomVoice;
    p.voices = {"vivian", "ryan"};
    p.output_rate = 48000;
    p.concurrent = true;
  });
  with(
      "a preset for custom voices",
      [](auto& p) { p.variant = ext::TtsVariant::kCustomVoice; }, true);
  with("voice design",
       [](auto& p) { p.variant = ext::TtsVariant::kVoiceDesign; });
  with("an unsupported variant",
       [](auto& p) { p.variant = ext::TtsVariant::kUnsupported; });
  with("contradicting modes", [](auto& p) {
    p.conditioning = ext::TtsConditioningCapabilities{
        .reference_audio = ext::TtsConditioningMode::kRequired};
  });
  with("no rate", [](auto& p) { p.output_rate = 0; });
  with("too high a rate", [](auto& p) { p.output_rate = 192001; });
}

}  // namespace

int main(int argc, char** argv) {
  const fs::path base =
      fs::temp_directory_path() /
      ("gufo-audio-scenario-" + std::to_string(gufo::platform::ProcessId()));
  fs::create_directories(base);
  AsrServices();
  AsrGate();
  TtsServices();
  TtsGate();
  AsrRoutes();
  TtsRoutes();
  Servers();
  RegisterProviders();
  AsrLaunches(base);
  TtsLaunches(base);
  std::error_code ignored;
  fs::remove_all(base, ignored);
  return Finish(argc, argv, "audio_scenario_test", GUFO_AUDIO_SCENARIOS);
}
