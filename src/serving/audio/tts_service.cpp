#include "src/serving/audio/tts_service.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <thread>
#include <utility>
#include <vector>

#include "src/runtime/sched/cancellable_gate.hpp"

namespace gufo::server {
namespace {

constexpr std::uint32_t kMaximumSampleRate = 192000;

std::string ModelId(ext::TtsVariant variant) {
  switch (variant) {
    case ext::TtsVariant::kBase:
      return "qwen3-tts-12hz-1.7b-base";
    case ext::TtsVariant::kVoiceDesign:
      return "qwen3-tts-12hz-1.7b-voice-design";
    case ext::TtsVariant::kCustomVoice:
      return "qwen3-tts-12hz-1.7b-customvoice";
    case ext::TtsVariant::kUnsupported:
      break;
  }
  return {};
}

// A serial runner owns mutable decoder state for the whole synthesis. Run
// it under one lease and leave both transport callbacks on the calling thread,
// where a blocked write cannot park the decoder until the socket times out.
bool StreamExclusive(const TtsServiceOptions::Runner& runner,
                     core::CancellableGate::Lease lease,
                     const ext::SynthesisRequest& request,
                     const ext::CancellationCheck& is_cancelled,
                     ext::SynthesisResult* result, std::string* error) {
  // 2 MiB of queued mono audio (over 20 seconds at 24 kHz). Bound tiny
  // chunks too. A slow reader gets a little grace, shared across all waits
  // so occasional progress cannot keep the lease indefinitely.
  constexpr std::size_t kMaxSamples = 512 * 1024;
  constexpr std::size_t kMaxChunks = 128;
  using Clock = std::chrono::steady_clock;
  std::mutex mutex;
  std::condition_variable_any changed;
  std::deque<std::vector<float>> chunks;
  std::size_t queued = 0;
  bool done = false;
  std::atomic<bool> overflow = false;
  ext::SynthesisResult output;
  std::string message;
  bool ok = false;
  std::exception_ptr failure;
  std::jthread producer([&, stream = request](std::stop_token stop) mutable {
    try {
      const auto held = std::move(lease);
      Clock::duration grace = std::chrono::seconds(2);
      const auto cancelled = [&] { return stop.stop_requested() || overflow; };
      const auto enqueue = [&](std::span<const float> samples) {
        std::unique_lock lock(mutex);
        const auto room = [&] {
          return chunks.size() < kMaxChunks &&
                 samples.size() <= kMaxSamples - queued;
        };
        if (cancelled())
          return false;
        if (!room()) {
          const auto start = Clock::now();
          if (!changed.wait_for(lock, stop, grace, room)) {
            overflow = !stop.stop_requested();
            chunks.clear();
            queued = 0;
            return false;
          }
          if (cancelled())
            return false;
          grace -= Clock::now() - start;
        }
        chunks.emplace_back(samples.begin(), samples.end());
        queued += samples.size();
        changed.notify_one();
        return true;
      };
      stream.on_audio = [&](std::span<const float> samples) {
        // A provider can return more than one queue's worth in one call.
        while (samples.size() > kMaxSamples) {
          if (!enqueue(samples.first(kMaxSamples)))
            return false;
          samples = samples.subspan(kMaxSamples);
        }
        return enqueue(samples);
      };
      ok = runner(stream, cancelled, &output, &message);
    } catch (...) {
      failure = std::current_exception();
    }
    {
      const std::lock_guard lock(mutex);
      done = true;
    }
    changed.notify_one();
  });

  // Poll for client cancellation even during long stretches without audio.
  // A throwing callback also stops and joins the producer via jthread.
  bool cancelled = false;
  for (;;) {
    std::optional<std::vector<float>> chunk;
    {
      std::unique_lock lock(mutex);
      changed.wait_for(lock, std::chrono::milliseconds(10),
                       [&] { return done || !chunks.empty(); });
      if (!chunks.empty()) {
        chunk = std::move(chunks.front());
        chunks.pop_front();
        queued -= chunk->size();
        changed.notify_one();
      } else if (done) {
        break;
      }
    }
    if ((is_cancelled && is_cancelled()) ||
        (chunk && !request.on_audio(*chunk))) {
      cancelled = true;
      break;
    }
  }
  if (cancelled)
    producer.request_stop();
  producer.join();
  if (failure)
    std::rethrow_exception(failure);
  if (cancelled || overflow) {
    ok = false;
    message = cancelled ? "audio stream cancelled"
                        : "audio stream output buffer full";
  }
  if (result)
    *result = ok ? std::move(output) : ext::SynthesisResult{};
  if (!ok && error)
    *error = std::move(message);
  return ok;
}

}  // namespace

struct TtsService::Impl {
  explicit Impl(TtsServiceOptions supplied) : options(std::move(supplied)) {
    const ext::TtsProvider* provider = nullptr;
    if (!options.model_root.empty()) {
      provider = ext::ProbeTtsProvider(options.model_root.string());
    }
    if (!provider && !options.model_id.empty()) {
      provider = ext::FindTtsProvider(options.model_id);
    }

    if (options.validate_model) {
      if (!provider || !provider->probe ||
          !provider->probe(options.model_root.string())) {
        initialization_error =
            "Qwen3-TTS service requires a supported 1.7B model";
        return;
      }
    }

    if (!options.runner) {
      if (!provider || (!provider->create && !provider->create_with_options)) {
        initialization_error = "TTS provider not available for model: " +
                               options.model_root.string();
        return;
      }
      if (provider->create_with_options)
        native_runtime = provider->create_with_options(
            {.model_root = options.model_root.string(),
             .maximum_context_tokens = options.native_context_tokens,
             .projector_path = options.projector_path.string(),
             .provider_options = options.provider_options},
            &initialization_error);
      else if (!options.projector_path.empty())
        initialization_error =
            "this TTS model does not take a projector sidecar";
      else
        native_runtime = provider->create(options.model_root.string(),
                                          options.native_context_tokens,
                                          &initialization_error);
      if (native_runtime == nullptr) {
        return;
      }
      options.sample_rate = native_runtime->SampleRate();
      options.variant = native_runtime->Variant();
      if (!options.conditioning.has_value()) {
        options.conditioning = native_runtime->Conditioning();
      }
      options.concurrent = options.concurrent || native_runtime->Concurrent();
      if (options.model_id.empty())
        options.model_id = native_runtime->ModelId();
      if (options.voices.empty()) {
        options.voices = native_runtime->Voices();
      }
      options.runner = [this](const ext::SynthesisRequest& request,
                              const ext::CancellationCheck& is_cancelled,
                              ext::SynthesisResult* result,
                              std::string* error) {
        return native_runtime->Synthesize(request, is_cancelled, result, error);
      };
    }

    if (options.sample_rate == 0 || options.sample_rate > kMaximumSampleRate) {
      initialization_error = "invalid TTS output sample rate";
      return;
    }
    if (!options.conditioning.has_value()) {
      options.conditioning =
          ext::DefaultTtsConditioningCapabilities(options.variant);
    }
    const auto& cond = *options.conditioning;
    if (!cond.unconditioned &&
        cond.reference_audio == ext::TtsConditioningMode::kUnsupported &&
        !cond.reference_presets) {
      initialization_error =
          "TTS provider does not support any synthesis conditioning mode";
      return;
    }
    if (cond.unconditioned &&
        cond.reference_audio == ext::TtsConditioningMode::kRequired) {
      initialization_error =
          "TTS provider cannot require reference audio when unconditioned "
          "synthesis is enabled";
      return;
    }

    if (options.model_id.empty()) {
      options.model_id = ModelId(options.variant);
    }
    if (options.voices.empty()) {
      if (!cond.default_voice.empty()) {
        options.voices.push_back(cond.default_voice);
      } else if (cond.instructions == ext::TtsConditioningMode::kRequired) {
        options.voices.push_back("voice-design");
      } else if (cond.reference_audio !=
                 ext::TtsConditioningMode::kUnsupported) {
        options.voices.push_back("voice-clone");
      }
    }
    if (!options.voice_presets.empty() && !cond.reference_presets) {
      initialization_error =
          "voice presets require a TTS model that supports reference "
          "presets";
      return;
    }
    for (const auto& [name, unused] : options.voice_presets) {
      (void)unused;
      if (std::ranges::find(options.voices, name) == options.voices.end()) {
        options.voices.push_back(name);
      }
    }
    std::ranges::sort(options.voices);
    ready = true;
  }

  TtsServiceOptions options;
  std::unique_ptr<ext::TtsRunner> native_runtime;
  std::string initialization_error;
  core::CancellableGate generation_gate;
  bool ready{false};
};

TtsService::TtsService(TtsServiceOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}

TtsService::~TtsService() = default;

bool TtsService::ready() const noexcept {
  return impl_->ready;
}

std::string TtsService::initialization_error() const {
  return impl_->initialization_error;
}

std::string TtsService::model_id() const {
  return impl_->options.model_id;
}

bool TtsService::serves_model(std::string_view name) const {
  return name == model_id() || name == "qwen3-tts" ||
         std::find(impl_->options.model_aliases.begin(),
                   impl_->options.model_aliases.end(),
                   name) != impl_->options.model_aliases.end();
}

const std::vector<std::string>& TtsService::model_aliases() const {
  return impl_->options.model_aliases;
}

std::string TtsService::backend_name() const {
  return "native-hip";
}

std::vector<std::string> TtsService::voices() const {
  return impl_->options.voices;
}

const TtsVoicePreset* TtsService::voice_preset(const std::string& name) const {
  const auto found = impl_->options.voice_presets.find(name);
  return found == impl_->options.voice_presets.end() ? nullptr : &found->second;
}

std::uint32_t TtsService::sample_rate() const noexcept {
  return impl_->options.sample_rate;
}

ext::TtsVariant TtsService::variant() const noexcept {
  return impl_->options.variant;
}

const ext::TtsConditioningCapabilities& TtsService::conditioning()
    const noexcept {
  // Construction always fills `conditioning` before the service can become
  // ready; the fallback only guards use on a service that failed to start.
  static const ext::TtsConditioningCapabilities kNoneSupported{
      /*unconditioned=*/false,
      /*require_voice=*/false,
      /*default_voice=*/{},
      /*reference_audio=*/ext::TtsConditioningMode::kUnsupported,
      /*reference_presets=*/false,
      /*instructions=*/ext::TtsConditioningMode::kUnsupported};
  return impl_->options.conditioning.has_value() ? *impl_->options.conditioning
                                                 : kNoneSupported;
}

bool TtsService::Synthesize(const ext::SynthesisRequest& request,
                            const ext::CancellationCheck& is_cancelled,
                            ext::SynthesisResult* result, std::string* error) {
  if (!impl_->ready) {
    if (error != nullptr) {
      *error = impl_->initialization_error;
    }
    return false;
  }
  const auto run = [&] {
    if (impl_->options.concurrent)
      return impl_->options.runner(request, is_cancelled, result, error);
    auto lease = impl_->generation_gate.Acquire(is_cancelled, error);
    if (!lease) {
      if (result)
        *result = {};
      return false;
    }
    if (request.on_audio)
      return StreamExclusive(impl_->options.runner, std::move(*lease), request,
                             is_cancelled, result, error);
    return impl_->options.runner(request, is_cancelled, result, error);
  };
  if (!run())
    return false;
  if (result == nullptr || result->sample_rate != impl_->options.sample_rate) {
    if (error != nullptr)
      *error = kInvalidSynthesisResultError;
    if (result)
      *result = {};
    return false;
  }
  return true;
}

}  // namespace gufo::server
