#ifndef GUFO_SERVER_ASR_SERVICE_HPP_
#define GUFO_SERVER_ASR_SERVICE_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/asr.hpp"
#include "src/serving/audio/cpp/audio_service.hpp"
#include "src/serving/audio/cpp/realtime_audio.hpp"

namespace gufo::server {

struct AsrServiceOptions {
  using Runner = std::function<bool(const ext::TranscriptionRequest&,
                                    const ext::CancellationCheck&,
                                    ext::TranscriptionResult*, std::string*)>;

  std::filesystem::path model_root;
  /// Explicit model sidecar, such as an audio mmproj GGUF.
  std::filesystem::path projector_path;
  /// Values of the options the selected provider declares for this command.
  ext::ParsedOptions provider_options;
  std::size_t native_context_tokens{1024};
  bool validate_model{true};
  std::string model_id;
  /// Additional IDs accepted from requests; `model_id` stays primary in
  /// listings and responses (#957).
  std::vector<std::string> model_aliases;
  Runner runner;
  /// Optional realtime streams of models that support them.
  std::function<std::unique_ptr<LiveTranscription>(
      const ext::LiveTranscriptionOptions&, std::string*)>
      live;
  std::function<std::unique_ptr<VoiceConversation>(std::uint32_t, std::string*)>
      voice;
};

/// Finds the model's provider and loads its runner into `runner`, unless the
/// options bring one. False with why, which may be empty, in `error`.
/// `options.model_id` names a provider for a model none recognizes.
bool OpenAsrRunner(const AsrServiceOptions& options,
                   std::unique_ptr<ext::AsrRunner>* runner, std::string* error);

/// What the service checks of `runner`. Its name points to `name`.
GufoAsrRunner DescribeAsrRunner(const ext::AsrRunner& runner,
                                std::string* name);

/// What the service checks and counts of a result.
void FillReport(const ext::TranscriptionResult& result,
                GufoAudioReport* report);

/// Bounded transcription, on its callers' threads. The gufo-audio crate
/// decides when a request runs and counts it; the runner and each request's
/// audio and text stay here.
class AsrService {
public:
  explicit AsrService(AsrServiceOptions options);
  /// Around a service gufo_audio_launch started.
  AsrService(AudioServiceHandle service, std::unique_ptr<ext::AsrRunner> runner,
             std::vector<std::string> model_aliases);
  ~AsrService();

  AsrService(const AsrService&) = delete;
  AsrService& operator=(const AsrService&) = delete;
  AsrService(AsrService&&) = delete;
  AsrService& operator=(AsrService&&) = delete;

  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] std::string initialization_error() const;
  [[nodiscard]] std::string model_id() const;
  /// True for the primary ID, a built-in alias, or a configured alias.
  [[nodiscard]] bool serves_model(std::string_view name) const;
  [[nodiscard]] const std::vector<std::string>& model_aliases() const;
  /// What the provider calls its backend; valid as long as the service.
  [[nodiscard]] std::string_view backend_name() const noexcept;
  [[nodiscard]] std::size_t default_new_tokens() const;
  [[nodiscard]] std::size_t maximum_new_tokens() const;
  [[nodiscard]] std::uint64_t maximum_audio_seconds() const;
  [[nodiscard]] std::uint32_t input_sample_rate() const;

  [[nodiscard]] std::string RenderMetrics() const;
  /// The Rust service, for a Rust session.
  [[nodiscard]] const GufoAudioService* rust_service() const noexcept;

  /// Calls the runner, which the caller gave its turn.
  [[nodiscard]] bool Hear(const ext::TranscriptionRequest& request,
                          const ext::CancellationCheck& cancelled,
                          ext::TranscriptionResult* result,
                          std::string* error) const;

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
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_ASR_SERVICE_HPP_
