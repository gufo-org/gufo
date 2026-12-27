#ifndef GUFO_TESTS_SUPPORT_AUDIO_SERVICES_HPP_
#define GUFO_TESTS_SUPPORT_AUDIO_SERVICES_HPP_

// Speech and transcription services without a launch, for the tests: around an
// injected function or a provider's runner, with single requests and sessions
// that no route or socket asked for. Every request goes through the model
// table (gufo/audio_model.h) that the product's services call.
#include <gufo/audio_test.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/asr.hpp"
#include "gufo/ext/tts.hpp"
#include "src/serving/audio/cpp/audio_buffer.hpp"
#include "src/serving/audio/cpp/audio_service.hpp"

namespace gufo::server {

using LiveTranscription = ext::LiveTranscription;
using VoiceConversation = ext::VoiceConversation;

/// Runs one request of `service` on this thread. `run` calls the model and
/// reports what it answered; `error` may be null. Rethrows what `is_cancelled`
/// and `run` throw.
GufoAudioOutcome RunAudio(const GufoAudioService* service,
                          const std::function<bool()>& is_cancelled,
                          const std::function<void(GufoAudioReport*)>& run,
                          std::string* error);

struct AsrServiceOptions {
  using Runner = std::function<bool(const ext::TranscriptionRequest&,
                                    const ext::CancellationCheck&,
                                    ext::TranscriptionResult*, std::string*)>;

  std::filesystem::path model_root;
  std::filesystem::path projector_path;
  ext::ParsedOptions provider_options;
  std::size_t native_context_tokens{1024};
  bool validate_model{true};
  std::string model_id;
  /// Additional IDs accepted from requests; `model_id` stays primary in
  /// listings and responses (#957).
  std::vector<std::string> model_aliases;
  /// Stands in for the provider's runner.
  Runner runner;
  /// Optional realtime streams of models that support them.
  std::function<std::unique_ptr<LiveTranscription>(
      const ext::LiveTranscriptionOptions&, std::string*)>
      live;
  std::function<std::unique_ptr<VoiceConversation>(std::uint32_t, std::string*)>
      voice;
};

class AsrService : public AudioService {
public:
  explicit AsrService(const AsrServiceOptions& options);
  /// The same service as `started`, which a launch made.
  explicit AsrService(const std::shared_ptr<AudioService>& started);

  /// True for the primary ID, a built-in alias, or a configured alias.
  [[nodiscard]] bool serves_model(std::string_view name) const;
  [[nodiscard]] std::string_view backend_name() const noexcept;
  [[nodiscard]] std::size_t default_new_tokens() const;
  [[nodiscard]] std::size_t maximum_new_tokens() const;
  [[nodiscard]] std::uint64_t maximum_audio_seconds() const;
  [[nodiscard]] std::uint32_t input_sample_rate() const;

  /// `result` and `error` may be null.
  [[nodiscard]] bool Transcribe(const ext::TranscriptionRequest& request,
                                const ext::CancellationCheck& is_cancelled,
                                ext::TranscriptionResult* result,
                                std::string* error = nullptr);

  /// Live transcription while audio arrives, when the model supports it.
  [[nodiscard]] bool supports_live() const noexcept;
  [[nodiscard]] std::unique_ptr<LiveTranscription> CreateLiveTranscription(
      const ext::LiveTranscriptionOptions& options, std::string* error);
  /// Spoken conversations, when the model hears and speaks.
  [[nodiscard]] bool supports_voice() const noexcept;
  [[nodiscard]] std::unique_ptr<VoiceConversation> CreateVoiceConversation(
      std::uint32_t rate, std::string* error);

private:
  /// The service's own; null when it has none.
  const GufoAsrModel* model_;
};

/// A named voice and its recording.
struct TtsVoicePreset {
  AudioBuffer reference_audio;
  std::string reference_text;
  bool speaker_embedding_only{false};
  /// Empty: the global default applies.
  std::string language;
};

struct TtsServiceOptions {
  using Runner = std::function<bool(const ext::SynthesisRequest&,
                                    const ext::CancellationCheck&,
                                    ext::SynthesisResult*, std::string*)>;

  std::filesystem::path model_root;
  std::filesystem::path projector_path;
  ext::ParsedOptions provider_options;
  std::size_t native_context_tokens{4096};
  bool validate_model{true};
  std::uint32_t sample_rate{24000};
  ext::TtsVariant variant{ext::TtsVariant::kCustomVoice};
  std::optional<ext::TtsConditioningCapabilities> conditioning;
  std::string model_id;
  /// Additional IDs accepted from requests; `model_id` stays primary in
  /// listings and responses (#957).
  std::vector<std::string> model_aliases;
  std::vector<std::string> voices;
  std::map<std::string, TtsVoicePreset> voice_presets;
  /// Stands in for the provider's runner.
  Runner runner;
  /// The runner admits concurrent requests itself (for example by batching
  /// them); requests then skip the service's one-at-a-time gate.
  bool concurrent{false};
  /// Whether the runner honors `SynthesisRequest::next_text` for live
  /// dual-track text-to-audio streaming. Used only with `concurrent`.
  bool supports_text_streaming{false};
};

class TtsService : public AudioService {
public:
  explicit TtsService(const TtsServiceOptions& options);
  /// The same service as `started`, which a launch made.
  explicit TtsService(const std::shared_ptr<AudioService>& started);

  /// True for the primary ID, a built-in alias, or a configured alias.
  [[nodiscard]] bool serves_model(std::string_view name) const;
  [[nodiscard]] std::string_view backend_name() const noexcept;
  [[nodiscard]] std::vector<std::string> voices() const;
  /// Registered preset for `name`, or nullptr when `name` is not a preset.
  [[nodiscard]] const TtsVoicePreset* voice_preset(
      const std::string& name) const;
  [[nodiscard]] std::uint32_t sample_rate() const noexcept;
  [[nodiscard]] ext::TtsVariant variant() const noexcept;
  [[nodiscard]] const ext::TtsConditioningCapabilities& conditioning()
      const noexcept;
  [[nodiscard]] bool supports_text_streaming() const noexcept;

  /// Calls the model, which the caller gave its turn. `result` and `error` may
  /// be null.
  [[nodiscard]] bool Speak(const ext::SynthesisRequest& request,
                           const ext::CancellationCheck& cancelled,
                           ext::SynthesisResult* result,
                           std::string* error) const;

private:
  void ReadModel();

  /// The service's own; null when it has none.
  const GufoTtsModel* model_;
  std::uint32_t sample_rate_{24000};
  ext::TtsVariant variant_{ext::TtsVariant::kCustomVoice};
  ext::TtsConditioningCapabilities conditioning_;
  std::map<std::string, TtsVoicePreset> presets_;
};

}  // namespace gufo::server

#endif  // GUFO_TESTS_SUPPORT_AUDIO_SERVICES_HPP_
