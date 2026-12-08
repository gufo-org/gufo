#include "src/serving/api/audio_tts_api.hpp"

#include <gufo/speech_request.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/ext/tts.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/serving/audio/audio_buffer.hpp"
#include "src/serving/audio/audio_stream.hpp"

namespace gufo::server {
namespace {

constexpr std::string_view kSpeechPath = "/v1/audio/speech";
constexpr std::string_view kVoicesPath = "/v1/audio/voices";

std::uint64_t AudioDurationMs(std::size_t samples,
                              std::uint32_t sample_rate) noexcept {
  if (sample_rate == 0)
    return 0;
  const auto count = static_cast<std::uint64_t>(samples);
  return (count / sample_rate) * 1000ULL +
         ((count % sample_rate) * 1000ULL) / sample_rate;
}

HttpResponse Error(int status, std::string reason, std::string message,
                   std::string code) {
  json::Value root = json::Value::object();
  json::Value error = json::Value::object();
  error["message"] = std::move(message);
  error["type"] = "invalid_request_error";
  error["code"] = std::move(code);
  root["error"] = std::move(error);
  return {
      .status = status,
      .reason = std::move(reason),
      .body = root.dump(),
      .headers = {},
      .streaming_body = {},
  };
}

void AppendU16(std::string* output, std::uint16_t value) {
  output->push_back(static_cast<char>(value & 0xFFU));
  output->push_back(static_cast<char>((value >> 8U) & 0xFFU));
}

void AppendU32(std::string* output, std::uint32_t value) {
  for (unsigned shift = 0; shift < 32; shift += 8) {
    output->push_back(static_cast<char>((value >> shift) & 0xFFU));
  }
}

std::string EncodeWav(std::span<const float> samples,
                      std::uint32_t sample_rate) {
  constexpr std::uint16_t channels = 1;
  constexpr std::uint16_t bits_per_sample = 16;
  constexpr std::uint16_t block_align =
      channels * (bits_per_sample / static_cast<std::uint16_t>(8));
  const std::size_t maximum_samples =
      std::numeric_limits<std::uint32_t>::max() / block_align;
  if (sample_rate == 0 || samples.size() > maximum_samples) {
    return {};
  }
  const auto data_bytes =
      static_cast<std::uint32_t>(samples.size() * block_align);
  std::string output;
  output.reserve(44U + data_bytes);
  output.append("RIFF", 4);
  AppendU32(&output, 36U + data_bytes);
  output.append("WAVEfmt ", 8);
  AppendU32(&output, 16);
  AppendU16(&output, 1);
  AppendU16(&output, channels);
  AppendU32(&output, sample_rate);
  AppendU32(&output, sample_rate * block_align);
  AppendU16(&output, block_align);
  AppendU16(&output, bits_per_sample);
  output.append("data", 4);
  AppendU32(&output, data_bytes);
  for (const float sample : samples) {
    if (!std::isfinite(sample))
      return {};
    const float bounded = std::clamp(sample, -1.0F, 1.0F);
    const auto pcm =
        static_cast<std::int16_t>(bounded * static_cast<float>(32767));
    AppendU16(&output, static_cast<std::uint16_t>(pcm));
  }
  return output;
}

HttpResponse Voices(TtsService& service) {
  json::Value root = json::Value::object();
  root["object"] = "list";
  root["schema"] = std::string(kAudioTtsApiSchema);
  json::Value data = json::Value::array();
  json::Value names = json::Value::array();
  for (const std::string& voice : service.voices()) {
    json::Value item = json::Value::object();
    item["id"] = voice;
    item["object"] = "voice";
    item["model"] = service.model_id();
    data.push_back(std::move(item));
    names.push_back(json::Value(voice));
  }
  root["data"] = std::move(data);
  // `data` carries the OpenAI-style {object, data} envelope the rest of this
  // API uses. `voices` repeats the same names as a flat array because clients
  // that front this endpoint accept only a bare array or a `voices` key --
  // llama-swap, for one, silently substitutes its own default list when it
  // finds neither, so registered voices never reach its UI. Keep both.
  root["voices"] = std::move(names);
  return {
      .status = 200,
      .reason = "OK",
      .body = root.dump(),
      .headers = {},
      .streaming_body = {},
  };
}

static_assert(GUFO_SPEECH_MODE_UNSUPPORTED ==
              static_cast<int>(ext::TtsConditioningMode::kUnsupported));
static_assert(GUFO_SPEECH_MODE_OPTIONAL ==
              static_cast<int>(ext::TtsConditioningMode::kOptional));
static_assert(GUFO_SPEECH_MODE_REQUIRED ==
              static_cast<int>(ext::TtsConditioningMode::kRequired));

std::string_view View(const std::uint8_t* data, std::size_t len) {
  return len == 0 ? std::string_view()
                  : std::string_view(reinterpret_cast<const char*>(data), len);
}

GufoSpeechText Borrow(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

struct PresetBlendEntry {
  const TtsVoicePreset* preset{nullptr};
  float weight{1.0F};
};

constexpr std::size_t kMaxPresetBlendTerms = 8;

bool ResolvePresetBlend(std::string_view spec, const TtsService& service,
                        std::vector<PresetBlendEntry>* entries) {
  entries->clear();
  if (spec.find('+') == std::string_view::npos) {
    return false;
  }
  std::vector<PresetBlendEntry> parsed;
  std::vector<double> raw_weights;
  double total_weight = 0.0;
  std::size_t start = 0;
  while (true) {
    const std::size_t plus = spec.find('+', start);
    const std::string_view part = plus == std::string_view::npos
                                      ? spec.substr(start)
                                      : spec.substr(start, plus - start);
    if (part.empty() || parsed.size() >= kMaxPresetBlendTerms) {
      return false;
    }
    const std::size_t colon = part.find(':');
    const std::string_view name =
        colon == std::string_view::npos ? part : part.substr(0, colon);
    if (name.empty()) {
      return false;
    }
    double weight = 1.0;
    if (colon != std::string_view::npos) {
      const std::string_view weight_text = part.substr(colon + 1);
      if (weight_text.empty()) {
        return false;
      }
      for (const unsigned char ch : weight_text) {
        if (std::isspace(ch) != 0) {
          return false;
        }
      }
      const char* begin = weight_text.data();
      const char* end = weight_text.data() + weight_text.size();
      const auto [ptr, ec] = std::from_chars(begin, end, weight);
      if (ec != std::errc{} || ptr != end || !std::isfinite(weight) ||
          weight <= 0.0) {
        return false;
      }
    }
    const TtsVoicePreset* preset = service.voice_preset(std::string(name));
    if (preset == nullptr) {
      return false;
    }
    parsed.push_back({.preset = preset, .weight = 0.0F});
    raw_weights.push_back(weight);
    total_weight += weight;
    if (plus == std::string_view::npos) {
      break;
    }
    start = plus + 1;
  }
  if (parsed.size() < 2 || !std::isfinite(total_weight) ||
      total_weight <= 0.0) {
    return false;
  }
  for (std::size_t i = 0; i < parsed.size(); ++i) {
    parsed[i].weight = static_cast<float>(raw_weights[i] / total_weight);
  }
  *entries = std::move(parsed);
  return true;
}

/// What the Rust decoder (src/protocol/speech_request) asks and reports.
struct Decoder {
  explicit Decoder(TtsService& service) : service(service) {}

  TtsService& service;
  const TtsVoicePreset* preset{nullptr};
  std::size_t primary_blend_index{0};
  std::vector<PresetBlendEntry> blend_presets;
  AudioBuffer reference_audio;
  std::string audio_error;
  std::string text, speaker, language, instruct, reference_text;
  std::optional<HttpResponse> rejection;
  core::ffi::CallbackFailure failure;
};

constexpr GufoSpeechHost kHost{
    .serves_model = [](void* context, const std::uint8_t* name,
                       std::size_t len) noexcept -> int {
      return core::ffi::Call<Decoder>(context, -1, [&](Decoder& decoder) {
        return decoder.service.serves_model(View(name, len)) ? 1 : 0;
      });
    },
    .preset = [](void* context, const std::uint8_t* voice,
                 std::size_t len) noexcept -> int {
      return core::ffi::Call<Decoder>(context, -1, [&](Decoder& decoder) {
        decoder.preset = nullptr;
        decoder.primary_blend_index = 0;
        decoder.blend_presets.clear();
        const std::string_view spec = View(voice, len);
        if (const TtsVoicePreset* single =
                decoder.service.voice_preset(std::string(spec));
            single != nullptr) {
          decoder.preset = single;
          return 1;
        }
        if (ResolvePresetBlend(spec, decoder.service, &decoder.blend_presets)) {
          std::size_t best = 0;
          for (std::size_t i = 1; i < decoder.blend_presets.size(); ++i) {
            if (decoder.blend_presets[i].weight >
                decoder.blend_presets[best].weight) {
              best = i;
            }
          }
          decoder.primary_blend_index = best;
          decoder.preset = decoder.blend_presets[best].preset;
          return 1;
        }
        return 0;
      });
    },
    .reference_audio = [](void* context, const std::uint8_t* base64,
                          std::size_t len, const std::uint8_t** error,
                          std::size_t* error_len) noexcept -> int {
      return core::ffi::Call<Decoder>(context, -1, [&](Decoder& decoder) {
        if (DecodeBase64Wav(View(base64, len), &decoder.reference_audio,
                            &decoder.audio_error))
          return 0;
        const GufoSpeechText message = Borrow(decoder.audio_error);
        *error = message.data;
        *error_len = message.len;
        return 1;
      });
    },
    .accept = [](void* context,
                 const GufoSpeechStrings* strings) noexcept -> int {
      return core::ffi::Call<Decoder>(context, -1, [&](Decoder& decoder) {
        const auto text = [](GufoSpeechText value) {
          return std::string(View(value.data, value.len));
        };
        decoder.text = text(strings->text);
        decoder.speaker = text(strings->speaker);
        decoder.language = text(strings->language);
        decoder.instruct = text(strings->instruct);
        decoder.reference_text = text(strings->reference_text);
        return 0;
      });
    },
    .reject =
        [](void* context, std::int32_t status, const std::uint8_t* code,
           std::size_t code_len, const std::uint8_t* message,
           std::size_t message_len) noexcept {
          core::ffi::Call<Decoder>(context, [&](Decoder& decoder) {
            if (status != 400 && status != 413)
              throw std::logic_error(
                  "speech decoder rejected with a status "
                  "it does not answer");
            decoder.rejection = Error(
                status, status == 400 ? "Bad Request" : "Payload Too Large",
                std::string(View(message, message_len)),
                std::string(View(code, code_len)));
          });
        },
};

HttpResponse Speech(const HttpRequest& request, TtsService& service,
                    bool validate_only = false) {
  // The Rust decoder checks the body and reports its strings; the
  // conditioning and the request defaults go in, the decoded values come out.
  const auto& cond = service.conditioning();
  const std::vector<std::string> voices = service.voices();
  std::vector<GufoSpeechText> voice_texts;
  voice_texts.reserve(voices.size());
  for (const std::string& voice : voices)
    voice_texts.push_back(Borrow(voice));
  const GufoSpeechConditioning conditioning{
      .voices = voice_texts.data(),
      .voice_count = voice_texts.size(),
      .default_voice = Borrow(cond.default_voice),
      .unconditioned = cond.unconditioned,
      .require_voice = cond.require_voice,
      .reference_presets = cond.reference_presets,
      .reference_audio = static_cast<std::uint8_t>(cond.reference_audio),
      .instructions = static_cast<std::uint8_t>(cond.instructions),
  };
  // The request defaults go in; the flags are out only.
  const ext::SynthesisRequest defaults;
  const ext::TtsSamplingOptions& sampling = defaults.sampling;
  GufoSpeechOptions decoded{};
  decoded.seed = sampling.seed;
  decoded.max_new_tokens = defaults.max_new_tokens;
  decoded.top_k = sampling.top_k;
  decoded.predictor_top_k = sampling.predictor_top_k;
  decoded.temperature = sampling.temperature;
  decoded.top_p = sampling.top_p;
  decoded.predictor_temperature = sampling.predictor_temperature;
  decoded.predictor_top_p = sampling.predictor_top_p;
  decoded.repetition_penalty = sampling.repetition_penalty;
  Decoder decoder(service);
  const auto status = gufo_speech_decode(
      reinterpret_cast<const std::uint8_t*>(request.body.data()),
      request.body.size(), &conditioning, &decoded, &kHost, &decoder);
  decoder.failure.Rethrow();
  if (status == GUFO_SPEECH_REJECTED && decoder.rejection)
    return std::move(*decoder.rejection);
  if (status != GUFO_SPEECH_ACCEPTED)
    throw std::logic_error("speech decoder failed");
  if (validate_only)
    return {};
  const bool pcm = decoded.pcm != 0;
  const bool sse = decoded.sse != 0;
  // A registered voice may declare the language it speaks, which spares
  // callers from repeating it -- naming an Italian voice without a language
  // would otherwise synthesize it as English. An explicit request language
  // still wins, so one voice can be driven in another language on purpose.
  const TtsVoicePreset* preset = decoder.preset;
  std::string language = std::move(decoder.language);
  if (language.empty()) {
    language = (preset != nullptr && !preset->language.empty())
                   ? preset->language
                   : std::string("english");
  }
  // A preset carries its reference; otherwise it is the body's.
  AudioBuffer reference_audio = preset != nullptr
                                    ? preset->reference_audio
                                    : std::move(decoder.reference_audio);
  float reference_audio_weight = 1.0F;
  std::vector<ext::TtsSpeakerBlendReference> blend_references;
  if (!decoder.blend_presets.empty()) {
    reference_audio_weight =
        decoder.blend_presets[decoder.primary_blend_index].weight;
    blend_references.reserve(decoder.blend_presets.size() - 1);
    for (std::size_t i = 0; i < decoder.blend_presets.size(); ++i) {
      if (i == decoder.primary_blend_index) {
        continue;
      }
      const auto& secondary = decoder.blend_presets[i].preset->reference_audio;
      blend_references.push_back({
          .reference_audio =
              ext::TtsAudioBuffer{
                  .sample_rate = secondary.sample_rate,
                  .channels = secondary.channels,
                  .samples = secondary.samples,
              },
          .weight = decoder.blend_presets[i].weight,
      });
    }
  }
  ext::SynthesisRequest synthesis{
      .text = std::move(decoder.text),
      .speaker = std::move(decoder.speaker),
      .language = std::move(language),
      .instruct = std::move(decoder.instruct),
      .reference_audio =
          ext::TtsAudioBuffer{
              .sample_rate = reference_audio.sample_rate,
              .channels = reference_audio.channels,
              .samples = std::move(reference_audio.samples),
          },
      .reference_text = preset != nullptr ? preset->reference_text
                                          : std::move(decoder.reference_text),
      .speaker_embedding_only = preset != nullptr
                                    ? preset->speaker_embedding_only
                                    : decoded.speaker_embedding_only != 0,
      .max_new_tokens = decoded.max_new_tokens,
      .sampling =
          {
              .sample = decoded.sample != 0,
              .seed = decoded.seed,
              .top_k = decoded.top_k,
              .temperature = decoded.temperature,
              .top_p = decoded.top_p,
              .predictor_sample = decoded.predictor_sample != 0,
              .predictor_top_k = decoded.predictor_top_k,
              .predictor_temperature = decoded.predictor_temperature,
              .predictor_top_p = decoded.predictor_top_p,
              .repetition_penalty = decoded.repetition_penalty,
          },
      .reference_audio_weight = reference_audio_weight,
      .blend_references = std::move(blend_references),
  };
  if (pcm) {
    auto log = std::make_shared<HttpResponse::StreamLog>();
    HttpResponse response;
    response.headers = {
        {"Content-Type", sse ? "text/event-stream" : "audio/pcm"},
        {"Cache-Control", "no-cache"},
        {"X-Gufo-TTS-Backend", service.backend_name()}};
    response.stream_log = log;
    response
        .streaming_body = [&service, synthesis = std::move(synthesis),
                           cancelled = request.is_cancelled, log,
                           sse](const HttpResponse::BodyWriter& write) mutable {
      const auto started = std::chrono::steady_clock::now();
      std::size_t samples = 0;
      bool disconnected = false;
      bool invalid_audio = false;
      synthesis.on_audio = [&](std::span<const float> chunk) {
        if (cancelled && cancelled())
          return false;
        std::string bytes = EncodePcm16(chunk);
        if (!chunk.empty() && bytes.empty()) {
          invalid_audio = true;
          return false;
        }
        if (sse) {
          auto event = json::Value::object();
          event["type"] = "speech.audio.delta";
          event["audio"] = EncodeAudioBase64(bytes);
          event["response_format"] = "pcm";
          bytes = "event: speech.audio.delta\ndata: " + event.dump() + "\n\n";
        }
        disconnected = !write(bytes);
        samples += chunk.size();
        return !disconnected;
      };
      ext::SynthesisResult result;
      std::string error;
      const auto check = [&] {
        return disconnected || (cancelled && cancelled());
      };
      if (!service.Synthesize(synthesis, check, &result, &error)) {
        const bool invalid_result = error == kInvalidSynthesisResultError;
        log->error_code = (invalid_audio || invalid_result) ? "invalid_audio"
                          : check()                         ? "cancelled"
                                    : "generation_failed";
        if (invalid_audio)
          error = "Qwen3-TTS produced invalid audio";
        if (sse && !check()) {
          auto event = json::Value::object();
          event["type"] = "error";
          event["message"] = error;
          log->error_event_sent =
              write("event: error\ndata: " + event.dump() + "\n\n");
        }
      } else if (sse) {
        (void)write(
            "event: speech.audio.done\ndata: "
            "{\"type\":\"speech.audio.done\"}\n\n");
      }
      synthesis.on_audio = {};
      log->details =
          "model=" + service.model_id() + " stream=" + (sse ? "sse" : "pcm") +
          " audio_ms=" +
          std::to_string(AudioDurationMs(samples, service.sample_rate())) +
          " synthesis_ms=" +
          std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - started)
                             .count());
    };
    return response;
  }
  ext::SynthesisResult result;
  std::string error;
  const auto started = std::chrono::steady_clock::now();
  if (!service.Synthesize(synthesis, request.is_cancelled, &result, &error)) {
    if (request.is_cancelled && request.is_cancelled()) {
      return Error(499, "Client Closed Request", "audio generation cancelled",
                   "cancelled");
    }
    const std::string code = error == kInvalidSynthesisResultError
                                 ? "invalid_audio"
                                 : "generation_failed";
    return Error(500, "Internal Server Error", std::move(error), code);
  }
  std::string wav = EncodeWav(result.samples, result.sample_rate);
  if (wav.empty()) {
    return Error(500, "Internal Server Error",
                 "Qwen3-TTS produced invalid audio", "invalid_audio");
  }
  return {
      .status = 200,
      .reason = "OK",
      .body = std::move(wav),
      .headers =
          {
              {"Content-Type", "audio/wav"},
              {"X-Gufo-Schema", std::string(kAudioTtsApiSchema)},
              {"X-Gufo-TTS-Backend", service.backend_name()},
              {"X-Gufo-Codec-Steps",
               std::to_string(result.codes.size() /
                              std::max<std::uint32_t>(1, result.code_groups))},
          },
      .streaming_body = {},
      .log_details =
          "model=" + service.model_id() + " codec_steps=" +
          std::to_string(result.codes.size() /
                         std::max<std::uint32_t>(1, result.code_groups)) +
          " audio_ms=" +
          std::to_string(
              AudioDurationMs(result.samples.size(), result.sample_rate)) +
          " synthesis_ms=" +
          std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - started)
                             .count()),
  };
}

}  // namespace

HttpResponse ValidateAudioTtsRequest(const HttpRequest& request,
                                     TtsService& service) {
  return Speech(request, service, true);
}

bool IsAudioTtsApiPath(std::string_view path) noexcept {
  return path == kSpeechPath || path == kVoicesPath;
}

HttpResponse HandleAudioTtsApiRequest(const HttpRequest& request,
                                      TtsService& service) {
  if (request.path == kVoicesPath && request.method == "GET") {
    return Voices(service);
  }
  if (request.path == kSpeechPath && request.method == "POST") {
    return Speech(request, service);
  }
  return Error(405, "Method Not Allowed",
               "HTTP method is not supported for this audio endpoint",
               "method_not_allowed");
}

}  // namespace gufo::server
