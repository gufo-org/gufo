#include "src/serving/audio/cpp/asr_service.hpp"

#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "src/serving/launch/serve_host/cpp/lent_check.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {

namespace {

/// A session counted in its service's metrics, which it may outlive.
class CountedSession {
public:
  CountedSession(const AudioServiceHandle& service, GufoAudioSessionKind kind)
      : session_(gufo_audio_session_open(service.get(), kind)) {
    if (!session_)
      throw std::logic_error("Rust audio session failed to open");
  }
  void Heard(std::size_t samples, std::uint32_t rate) const {
    gufo_audio_session_heard(session_.get(), samples, rate);
  }

private:
  struct Free {
    void operator()(GufoAudioSession* session) const noexcept {
      gufo_audio_session_free(session);
    }
  };
  std::unique_ptr<GufoAudioSession, Free> session_;
};

class MeteredLiveTranscription final : public LiveTranscription {
public:
  /// `inner` was opened with the check of `lent`.
  MeteredLiveTranscription(std::unique_ptr<LentCheck> lent,
                           std::unique_ptr<LiveTranscription> inner,
                           const AudioServiceHandle& service,
                           std::uint32_t rate)
      : session_(service, GUFO_AUDIO_SESSION_LIVE),
        rate_(rate),
        lent_(std::move(lent)),
        inner_(std::move(inner)) {}

  bool Push(std::span<const float> samples, const Text& on_text,
            std::string* error) override {
    const bool ok = inner_->Push(samples, on_text, error);
    if (ok)
      session_.Heard(samples.size(), rate_);
    return ok;
  }
  bool Finish(const Text& on_text, std::string* error) override {
    return inner_->Finish(on_text, error);
  }
  const std::string& text() const override { return inner_->text(); }

private:
  CountedSession session_;
  std::uint32_t rate_;
  std::unique_ptr<LentCheck> lent_;
  std::unique_ptr<LiveTranscription> inner_;
};

class MeteredVoiceConversation final : public VoiceConversation {
public:
  MeteredVoiceConversation(std::unique_ptr<VoiceConversation> inner,
                           const AudioServiceHandle& service)
      : session_(service, GUFO_AUDIO_SESSION_VOICE), inner_(std::move(inner)) {}

  bool Configure(const Settings& settings, std::string* error) override {
    return inner_->Configure(settings, error);
  }
  bool AppendAudio(std::span<const float> samples,
                   std::string* error) override {
    return inner_->AppendAudio(samples, error);
  }
  bool CommitAudio(std::size_t* samples, std::string* error) override {
    return inner_->CommitAudio(samples, error);
  }
  bool ClearAudio(std::string* error) override {
    return inner_->ClearAudio(error);
  }
  bool audio_open() const override { return inner_->audio_open(); }
  bool AddUserText(std::string_view text, std::string* error) override {
    return inner_->AddUserText(text, error);
  }
  bool AddToolOutputs(std::span<const std::string> outputs,
                      std::string* error) override {
    return inner_->AddToolOutputs(outputs, error);
  }
  bool Respond(const Settings& settings, const Callbacks& callbacks,
               Reply* reply, std::string* error) override {
    const LentCheck lent(callbacks.cancelled);
    Callbacks lending = callbacks;
    lending.cancelled = lent.get();
    return inner_->Respond(settings, lending, reply, error);
  }
  bool TruncateReply(std::size_t samples, std::string* error) override {
    return inner_->TruncateReply(samples, error);
  }
  std::vector<std::string> voices() const override { return inner_->voices(); }
  bool supports_response_options() const override {
    return inner_->supports_response_options();
  }
  bool DeleteUserTurn(std::string* error) override {
    return inner_->DeleteUserTurn(error);
  }

private:
  CountedSession session_;
  std::unique_ptr<VoiceConversation> inner_;
};

}  // namespace

bool OpenAsrRunner(const AsrServiceOptions& options,
                   std::unique_ptr<ext::AsrRunner>* runner,
                   std::string* error) {
  const std::string root = options.model_root.string();
  const std::string requested_id =
      options.model_id.empty() ? "qwen3-asr-1.7b" : options.model_id;
  const ext::AsrProvider* provider = nullptr;
  if (!options.model_root.empty())
    provider = ext::ProbeAsrProvider(root);
  if (!provider) {
    provider = ext::FindAsrProvider(requested_id);
    if (!provider && requested_id == "qwen3-asr-1.7b") {
      provider = ext::FindAsrProvider("qwen3-asr");
    } else if (!provider && requested_id == "qwen3-asr") {
      provider = ext::FindAsrProvider("qwen3-asr-1.7b");
    }
  }
  if (options.validate_model &&
      (!provider || !provider->probe || !provider->probe(root))) {
    *error = "no ASR provider recognized the model for " + requested_id;
    return false;
  }
  if (options.runner)
    return true;
  if (!provider || (!provider->create && !provider->create_with_options)) {
    *error = "ASR provider not available for model: " + root;
    return false;
  }
  if (provider->create_with_options)
    *runner = provider->create_with_options(
        {.model_root = root,
         .maximum_context_tokens = options.native_context_tokens,
         .projector_path = options.projector_path.string(),
         .provider_options = options.provider_options},
        error);
  else if (!options.projector_path.empty())
    *error = "this ASR model does not take a projector sidecar";
  else
    *runner = provider->create(root, options.native_context_tokens, error);
  return *runner != nullptr;
}

GufoAsrRunner DescribeAsrRunner(const ext::AsrRunner& runner,
                                std::string* name) {
  *name = runner.ModelId();
  return {.name = ServeBytes(*name),
          .native = true,
          .maximum_audio_seconds = runner.MaximumAudioSeconds(),
          .default_new_tokens = runner.DefaultNewTokens(),
          .maximum_new_tokens = runner.MaximumNewTokens(),
          .input_sample_rate = runner.InputSampleRate()};
}

struct AsrService::Impl {
  explicit Impl(AsrServiceOptions options) {
    std::string error;
    const bool opened = OpenAsrRunner(options, &native, &error);
    std::string name;
    const GufoAsrRunner facts =
        native ? DescribeAsrRunner(*native, &name) : GufoAsrRunner{};
    const auto names = ServedNameBytes(options.model_id, options.model_aliases);
    const GufoServeBytes reason = ServeBytes(error);
    const GufoAudioServiceOptions service_options{
        .names = names.data(),
        .name_count = names.size(),
        .error = opened ? nullptr : &reason};
    service = AudioServiceHandle(gufo_audio_asr_new(&service_options, &facts));
    runner = std::move(options.runner);
    live = std::move(options.live);
    voice = std::move(options.voice);
    aliases = std::move(options.model_aliases);
    Start();
  }
  Impl(AudioServiceHandle started, std::unique_ptr<ext::AsrRunner> loaded,
       std::vector<std::string> names)
      : native(std::move(loaded)),
        service(std::move(started)),
        aliases(std::move(names)) {
    Start();
  }

  /// The provider's runner stands in for what the caller did not inject.
  void Start() {
    model_id = service.Text(GUFO_AUDIO_TEXT_MODEL_ID);
    if (!native)
      return;
    backend_name = native->BackendName();
    if (!live && native->SupportsLiveTranscription())
      live = [this](const ext::LiveTranscriptionOptions& options,
                    std::string* error) {
        return native->CreateLiveTranscription(options, error);
      };
    if (!voice && native->SupportsVoiceConversation())
      voice = [this](std::uint32_t rate, std::string* error) {
        return native->CreateVoiceConversation(rate, error);
      };
  }

  AsrServiceOptions::Runner runner;
  decltype(AsrServiceOptions::live) live;
  decltype(AsrServiceOptions::voice) voice;
  std::unique_ptr<ext::AsrRunner> native;
  AudioServiceHandle service;
  std::string model_id;
  std::string backend_name{"native-hip"};
  std::vector<std::string> aliases;
};

AsrService::AsrService(AsrServiceOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}

AsrService::AsrService(AudioServiceHandle service,
                       std::unique_ptr<ext::AsrRunner> runner,
                       std::vector<std::string> model_aliases)
    : impl_(std::make_unique<Impl>(std::move(service), std::move(runner),
                                   std::move(model_aliases))) {}

AsrService::~AsrService() = default;

bool AsrService::ready() const noexcept {
  return impl_->service.ready();
}

std::string AsrService::initialization_error() const {
  return impl_->service.Text(GUFO_AUDIO_TEXT_ERROR);
}

std::string AsrService::model_id() const {
  return impl_->model_id;
}

bool AsrService::serves_model(std::string_view name) const {
  return impl_->service.Serves(name);
}

const std::vector<std::string>& AsrService::model_aliases() const {
  return impl_->aliases;
}

std::string_view AsrService::backend_name() const noexcept {
  return impl_->backend_name;
}

std::size_t AsrService::default_new_tokens() const {
  return impl_->native ? impl_->native->DefaultNewTokens() : 256;
}

std::size_t AsrService::maximum_new_tokens() const {
  return impl_->native ? impl_->native->MaximumNewTokens() : 512;
}

std::uint64_t AsrService::maximum_audio_seconds() const {
  return impl_->native ? impl_->native->MaximumAudioSeconds() : 1800;
}

std::uint32_t AsrService::input_sample_rate() const {
  return impl_->native ? impl_->native->InputSampleRate() : 16000;
}

std::string AsrService::RenderMetrics() const {
  return impl_->service.Text(GUFO_AUDIO_TEXT_METRICS);
}

const GufoAudioService* AsrService::rust_service() const noexcept {
  return impl_->service.get();
}

void FillReport(const ext::TranscriptionResult& result,
                GufoAudioReport* report) {
  report->has_result = true;
  report->invalid = result.invalid_audio || result.invalid_request;
  report->queue_ms = result.timings.queue_ms;
  report->total_ms = result.timings.total_ms;
  report->audio_samples = result.audio_samples;
  report->sample_rate = result.sample_rate;
}

bool AsrService::Hear(const ext::TranscriptionRequest& request,
                      const ext::CancellationCheck& cancelled,
                      ext::TranscriptionResult* result,
                      std::string* error) const {
  return impl_->native
             ? impl_->native->Transcribe(request, cancelled, result, error)
             : impl_->runner(request, cancelled, result, error);
}

bool AsrService::Transcribe(const ext::TranscriptionRequest& request,
                            const ext::CancellationCheck& is_cancelled,
                            ext::TranscriptionResult* result,
                            std::string* error) {
  const LentCheck lent(is_cancelled);
  const auto run = [&](GufoAudioReport* report) {
    report->ok = Hear(request, lent.get(), result, error);
    if (result != nullptr)
      FillReport(*result, report);
  };
  const auto outcome = RunAudio(impl_->service.get(), is_cancelled, run, error);
  if (outcome == GUFO_AUDIO_REFUSED && result != nullptr)
    *result = {};
  return outcome == GUFO_AUDIO_OK;
}

bool AsrService::supports_live() const noexcept {
  return ready() && bool(impl_->live);
}

std::unique_ptr<LiveTranscription> AsrService::CreateLiveTranscription(
    const ext::LiveTranscriptionOptions& options, std::string* error) {
  if (!supports_live()) {
    *error = "live transcription is not supported by this model";
    return nullptr;
  }
  auto lent = std::make_unique<LentCheck>(options.is_cancelled);
  auto lending = options;
  lending.is_cancelled = lent->get();
  auto live = impl_->live(lending, error);
  if (live == nullptr)
    return nullptr;
  return std::make_unique<MeteredLiveTranscription>(
      std::move(lent), std::move(live), impl_->service, options.rate);
}

bool AsrService::supports_voice() const noexcept {
  return ready() && bool(impl_->voice);
}

std::unique_ptr<VoiceConversation> AsrService::CreateVoiceConversation(
    std::uint32_t rate, std::string* error) {
  if (!supports_voice()) {
    *error = "spoken conversations are not supported by this model";
    return nullptr;
  }
  auto voice = impl_->voice(rate, error);
  if (voice == nullptr)
    return nullptr;
  return std::make_unique<MeteredVoiceConversation>(std::move(voice),
                                                    impl_->service);
}

}  // namespace gufo::server
