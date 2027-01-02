#include "tests/support/audio_services.hpp"

#include <chrono>
#include <exception>
#include <span>
#include <stdexcept>
#include <utility>

#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/serving/audio/model/cpp/asr_model.hpp"
#include "src/serving/audio/model/cpp/tts_model.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {
namespace {

struct AudioCall {
  const std::function<bool()>& is_cancelled;
  const std::function<void(GufoAudioReport*)>& run;
  std::string* error;
  core::ffi::CallbackFailure failure{};
};

/// What one call of a model table gives.
struct Answer {
  using Piece = std::function<bool(std::string_view)>;

  explicit Answer(Piece piece = {}) : on_piece(std::move(piece)) {}
  Answer(const Answer&) = delete;
  Answer& operator=(const Answer&) = delete;

  /// Whether the call succeeded; otherwise `error`, which may be null, gets
  /// the model's reason. Throws what the call threw.
  bool End(bool ok, std::string* error) const {
    failure.Rethrow();
    if (ok)
      return true;
    if (kind != GUFO_AUDIO_MODEL_REFUSED)
      throw std::runtime_error(kind == GUFO_AUDIO_MODEL_THREW
                                   ? message
                                   : "the model threw no std::exception");
    if (error != nullptr && !message.empty())
      *error = message;
    return false;
  }

  Piece on_piece;
  GufoAudioModelFailureKind kind{GUFO_AUDIO_MODEL_UNKNOWN};
  std::string message;
  std::string text;
  core::ffi::CallbackFailure failure;
  const GufoAudioModelOut out{
      .out = this,
      .failed =
          [](void* out, const GufoAudioModelFailure* failed) noexcept {
            core::ffi::Call<Answer>(out, [&](Answer& self) {
              self.kind = failed->kind;
              self.message = ServeText(failed->message);
            });
          },
      .text =
          [](void* out, GufoServeBytes text) noexcept {
            core::ffi::Call<Answer>(
                out, [&](Answer& self) { self.text = ServeText(text); });
          },
      .piece = [](void* out, GufoServeBytes piece) noexcept -> bool {
        return core::ffi::Call<Answer>(out, false, [&](Answer& self) {
          return !self.on_piece || self.on_piece(ServeText(piece));
        });
      }};
};

/// A request that a test makes itself. The injected runner writes straight to
/// the test's result and error, which may be null, so that the test sees what
/// the table does not carry.
template<class Result>
struct DirectCall {
  Result* result;
  std::string* error;
  bool reached{false};
  std::exception_ptr thrown{};
};

/// The direct call that this thread makes through a table.
template<class Result>
thread_local DirectCall<Result>* direct_call = nullptr;

/// Runs `call(result, error)` of an injected runner, for a table or for the
/// direct call behind it.
template<class Result, class F>
bool RunInjected(Result* result, std::string* error, const F& call) {
  auto* direct = std::exchange(direct_call<Result>, nullptr);
  if (direct == nullptr)
    return call(result, error);
  direct->reached = true;
  try {
    const bool ok = call(direct->result, direct->error);
    if (direct->result != nullptr)
      *result = *direct->result;
    if (direct->error != nullptr)
      *error = *direct->error;
    return ok;
  } catch (...) {
    direct->thrown = std::current_exception();
    throw;
  }
}

/// Makes `call` a direct one. Throws the runner's own exception.
template<class Result, class F>
bool MakeDirect(DirectCall<Result>& direct, const F& call) {
  direct_call<Result> = &direct;
  const bool ok = call();
  direct_call<Result> = nullptr;
  if (direct.thrown)
    std::rethrow_exception(direct.thrown);
  return ok;
}

template<class Opening, class Options>
Opening OpeningOf(const Options& options) {
  Opening opening;
  opening.model_root = options.model_root;
  opening.projector_path = options.projector_path;
  opening.provider_options = options.provider_options;
  opening.native_context_tokens = options.native_context_tokens;
  opening.validate_model = options.validate_model;
  opening.model_id = options.model_id;
  return opening;
}

/// The names and the state of a new service, with the ranges it points to.
template<class F>
GufoAudioService* StartService(const std::string& model_id,
                               const std::vector<std::string>& aliases,
                               bool opened, const std::string& error,
                               const F& start) {
  const auto names = ServedNameBytes(model_id, aliases);
  const GufoServeBytes reason = ServeBytes(error);
  const GufoAudioServiceOptions options{.names = names.data(),
                                        .name_count = names.size(),
                                        .error = opened ? nullptr : &reason};
  return start(&options);
}

bool Serves(const AudioService& service, std::string_view name) {
  return gufo_audio_service_serves(service.get(), ServeBytes(name));
}

// ---- Transcription ----

/// The functions of `options`, and a provider's runner for the others.
class InjectedAsr final : public ext::AsrRunner {
public:
  InjectedAsr(AsrServiceOptions options, std::unique_ptr<ext::AsrRunner> loaded)
      : options_(std::move(options)), loaded_(std::move(loaded)) {}

  bool Transcribe(const ext::TranscriptionRequest& request,
                  const ext::CancellationCheck& cancelled,
                  ext::TranscriptionResult* result,
                  std::string* error) override {
    return RunInjected(result, error, [&](auto* to, std::string* reason) {
      return loaded_ ? loaded_->Transcribe(request, cancelled, to, reason)
                     : options_.runner(request, cancelled, to, reason);
    });
  }
  std::string ModelId() const override { return Facts().ModelId(); }
  std::string BackendName() const override { return Facts().BackendName(); }
  std::size_t DefaultNewTokens() const override {
    return Facts().DefaultNewTokens();
  }
  std::size_t MaximumNewTokens() const override {
    return Facts().MaximumNewTokens();
  }
  std::uint64_t MaximumAudioSeconds() const override {
    return Facts().MaximumAudioSeconds();
  }
  std::uint32_t InputSampleRate() const override {
    return Facts().InputSampleRate();
  }
  bool SupportsLiveTranscription() const override {
    return options_.live || Facts().SupportsLiveTranscription();
  }
  std::unique_ptr<LiveTranscription> CreateLiveTranscription(
      const ext::LiveTranscriptionOptions& options,
      std::string* error) override {
    return options_.live ? options_.live(options, error)
                         : loaded_->CreateLiveTranscription(options, error);
  }
  bool SupportsVoiceConversation() const override {
    return options_.voice || Facts().SupportsVoiceConversation();
  }
  std::unique_ptr<VoiceConversation> CreateVoiceConversation(
      std::uint32_t rate, std::string* error) override {
    return options_.voice ? options_.voice(rate, error)
                          : loaded_->CreateVoiceConversation(rate, error);
  }

private:
  /// What a function says of itself: the defaults of the contract.
  struct Defaults final : ext::AsrRunner {
    bool Transcribe(const ext::TranscriptionRequest& /*request*/,
                    const ext::CancellationCheck& /*cancelled*/,
                    ext::TranscriptionResult* /*result*/,
                    std::string* /*error*/) override {
      return false;
    }
  };
  const ext::AsrRunner& Facts() const {
    static const Defaults defaults{};
    if (loaded_)
      return *loaded_;
    return defaults;
  }

  AsrServiceOptions options_;
  std::unique_ptr<ext::AsrRunner> loaded_;
};

GufoAudioService* StartAsr(const AsrServiceOptions& options) {
  const auto opening = OpeningOf<AsrModelOptions>(options);
  std::string error;
  std::unique_ptr<ext::AsrRunner> loaded;
  bool opened = true;
  if (!options.runner) {
    loaded = OpenAsrRunner(opening, &error);
    opened = loaded != nullptr;
  } else if (options.validate_model) {
    opened = SelectAsrProvider(opening, &error) != nullptr;
  }
  const bool native = loaded != nullptr;
  GufoAsrModel model =
      AsrModelTable(std::make_shared<InjectedAsr>(options, std::move(loaded)));
  // An injected function runs one request at a time.
  model.native = native;
  return StartService(options.model_id, options.model_aliases, opened, error,
                      [&](const GufoAudioServiceOptions* service) {
                        return gufo_audio_asr_new(service, &model);
                      });
}

/// A session counted in its service's metrics, which it may outlive.
class CountedSession {
public:
  CountedSession(const GufoAudioService* service, GufoAudioSessionKind kind)
      : session_(gufo_audio_session_open(service, kind)) {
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

/// The check a live stream may ask until it is freed.
struct LiveCheck {
  explicit LiveCheck(ext::CancellationCheck asked) : check(std::move(asked)) {}
  static bool Cancelled(void* self) noexcept {
    return core::ffi::Call<LiveCheck>(self, true, [](LiveCheck& state) {
      return state.check && state.check();
    });
  }
  ext::CancellationCheck check;
  core::ffi::CallbackFailure failure;
};

class TableLive final : public LiveTranscription {
public:
  TableLive(const GufoAsrModel& model, const GufoAudioService* service,
            std::uint32_t rate, std::unique_ptr<LiveCheck> check, void* live)
      : check_(std::move(check)),
        live_(live, model.live_free),
        model_(model),
        rate_(rate),
        session_(service, GUFO_AUDIO_SESSION_LIVE) {}

  bool Push(std::span<const float> samples, const Text& on_text,
            std::string* error) override {
    Answer answer(on_text);
    if (!answer.End(model_.live_push(live_.get(), samples.data(),
                                     samples.size(), &answer.out),
                    error))
      return false;
    session_.Heard(samples.size(), rate_);
    return true;
  }
  bool Finish(const Text& on_text, std::string* error) override {
    Answer answer(on_text);
    if (!answer.End(model_.live_finish(live_.get(), &answer.out), error))
      return false;
    text_ = std::move(answer.text);
    return true;
  }
  /// Complete once the stream finished.
  const std::string& text() const override { return text_; }

private:
  // The stream goes before the check it may ask.
  std::unique_ptr<LiveCheck> check_;
  std::unique_ptr<void, void (*)(void*)> live_;
  GufoAsrModel model_;
  std::uint32_t rate_;
  std::string text_;
  CountedSession session_;
};

/// Settings as they cross the table. The ranges point into `settings`.
struct TableSettings {
  explicit TableSettings(const VoiceConversation::Settings& settings) {
    for (const auto& tool : settings.tools)
      tools.push_back(ServeBytes(tool));
    raw = {.instructions = ServeBytes(settings.instructions),
           .tools = tools.data(),
           .tool_count = tools.size(),
           .audio_output = settings.audio_output,
           .reasoning = settings.reasoning,
           .max_output_tokens = settings.max_output_tokens,
           .voice = ServeBytes(settings.voice),
           .response_instructions = ServeBytes(settings.response_instructions),
           .call_tools = settings.call_tools,
           .out_of_band = settings.out_of_band};
  }
  TableSettings(const TableSettings&) = delete;
  TableSettings& operator=(const TableSettings&) = delete;

  std::vector<GufoServeBytes> tools;
  GufoAudioConversationSettings raw{};
};

struct ReplyCall {
  const VoiceConversation::Callbacks& callbacks;
  VoiceConversation::Reply* reply;
  core::ffi::CallbackFailure failure{};
};

GufoAudioReplyEvents ReplyEvents(ReplyCall& call) {
  return {
      .call = &call,
      .on_reasoning = [](void* call, GufoServeBytes text) noexcept -> bool {
        return core::ffi::Call<ReplyCall>(call, false, [&](ReplyCall& self) {
          const auto& take = self.callbacks.on_reasoning;
          return !take || take(ServeText(text));
        });
      },
      .on_text = [](void* call, GufoServeBytes text) noexcept -> bool {
        return core::ffi::Call<ReplyCall>(call, false, [&](ReplyCall& self) {
          const auto& take = self.callbacks.on_text;
          return !take || take(ServeText(text));
        });
      },
      .on_audio = [](void* call, const float* samples,
                     std::size_t count) noexcept -> bool {
        return core::ffi::Call<ReplyCall>(call, false, [&](ReplyCall& self) {
          const auto& take = self.callbacks.on_audio;
          return !take || take(std::span(samples, count));
        });
      },
      .cancelled = [](void* call) noexcept -> bool {
        return core::ffi::Call<ReplyCall>(call, true, [](ReplyCall& self) {
          return self.callbacks.cancelled && self.callbacks.cancelled();
        });
      },
      .on_tool_call =
          [](void* call, GufoServeBytes name, GufoServeBytes arguments,
             GufoServeBytes call_id) noexcept {
            core::ffi::Call<ReplyCall>(call, [&](ReplyCall& self) {
              if (self.reply != nullptr)
                self.reply->calls.push_back(
                    {.name = std::string(ServeText(name)),
                     .arguments = std::string(ServeText(arguments)),
                     .call_id = std::string(ServeText(call_id))});
            });
          },
  };
}

class TableConversation final : public VoiceConversation {
public:
  TableConversation(const GufoAsrModel& model, const GufoAudioService* service,
                    void* conversation)
      : conversation_(conversation, model.conversation_free),
        model_(model),
        session_(service, GUFO_AUDIO_SESSION_VOICE) {}

  bool Configure(const Settings& settings, std::string* error) override {
    const TableSettings raw(settings);
    return Ask(error, model_.configure, &raw.raw);
  }
  bool AppendAudio(std::span<const float> samples,
                   std::string* error) override {
    return Ask(error, model_.append_audio, samples.data(), samples.size());
  }
  bool CommitAudio(std::size_t* /*samples*/, std::string* error) override {
    bool committed = false;
    return Ask(error, model_.commit_audio, &committed) && committed;
  }
  bool ClearAudio(std::string* error) override {
    return Ask(error, model_.clear_audio);
  }
  bool audio_open() const override {
    return model_.audio_open(conversation_.get());
  }
  bool AddUserText(std::string_view text, std::string* error) override {
    const GufoAudioItemPart part{.text = ServeBytes(text)};
    const GufoAudioItem item{
        .role = GUFO_AUDIO_ITEM_USER, .parts = &part, .part_count = 1};
    return Ask(error, model_.add_item, &item);
  }
  bool AddToolOutputs(std::span<const std::string> outputs,
                      std::string* error) override {
    std::vector<GufoServeBytes> bytes;
    for (const auto& output : outputs)
      bytes.push_back(ServeBytes(output));
    return Ask(error, model_.add_tool_outputs, bytes.data(), bytes.size());
  }
  DuplexState duplex_state() const noexcept override {
    if (!model_.duplex_state)
      return DuplexState::kTurnBased;
    switch (model_.duplex_state(conversation_.get())) {
      case GUFO_AUDIO_LISTENING:
        return DuplexState::kListening;
      case GUFO_AUDIO_REPLY_READY:
        return DuplexState::kReplyReady;
      case GUFO_AUDIO_TURN_BASED:
        break;
    }
    return DuplexState::kTurnBased;
  }
  std::size_t duplex_unit_samples() const noexcept override {
    return model_.duplex_unit_samples
               ? model_.duplex_unit_samples(conversation_.get())
               : 0;
  }
  bool Interrupt(std::string* error) override {
    return Ask(error, model_.interrupt);
  }
  bool AddToolOutput(std::string_view call_id, std::string_view output,
                     std::string* error) override {
    const GufoAudioItemPart part{.text = ServeBytes(output)};
    const GufoAudioItem item{.role = GUFO_AUDIO_ITEM_TOOL,
                             .call_id = ServeBytes(call_id),
                             .parts = &part,
                             .part_count = 1};
    return Ask(error, model_.add_item, &item);
  }
  bool Respond(const Settings& settings, const Callbacks& callbacks,
               Reply* reply, std::string* error) override {
    const TableSettings raw(settings);
    ReplyCall call{.callbacks = callbacks, .reply = reply};
    const auto events = ReplyEvents(call);
    GufoAudioReply facts{};
    Answer answer;
    const bool ok = model_.respond(conversation_.get(), &raw.raw, &events,
                                   &facts, &answer.out);
    call.failure.Rethrow();
    if (reply != nullptr) {
      reply->cancelled = facts.cancelled;
      reply->incomplete = facts.incomplete;
      reply->input_tokens = facts.input_tokens;
      reply->output_tokens = facts.output_tokens;
      reply->audio_samples = facts.audio_samples;
      reply->first_text_ms = facts.first_text_ms;
      reply->first_audio_ms = facts.first_audio_ms;
      reply->total_ms = facts.total_ms;
      switch (facts.turn) {
        case GUFO_AUDIO_TURN_ENDED:
          reply->turn = Turn::kEnded;
          break;
        case GUFO_AUDIO_TURN_CONTINUES:
          reply->turn = Turn::kContinues;
          break;
        case GUFO_AUDIO_TURN_YIELDED:
          reply->turn = Turn::kYielded;
          break;
      }
    }
    return answer.End(ok, error);
  }
  bool TruncateReply(std::size_t samples, std::string* error) override {
    return Ask(error, model_.truncate_reply, samples);
  }
  std::vector<std::string> voices() const override {
    std::vector<std::string> names;
    Answer answer([&](std::string_view name) {
      names.emplace_back(name);
      return true;
    });
    answer.End(model_.voices(conversation_.get(), &answer.out), nullptr);
    return names;
  }
  bool supports_response_options() const override {
    return model_.supports_response_options(conversation_.get());
  }
  bool DeleteUserTurn(std::string* error) override {
    return Ask(error, model_.delete_user_turn);
  }

private:
  template<class Function, class... Arguments>
  bool Ask(std::string* error, Function function, Arguments... arguments) {
    Answer answer;
    return answer.End(function(conversation_.get(), arguments..., &answer.out),
                      error);
  }

  std::unique_ptr<void, void (*)(void*)> conversation_;
  GufoAsrModel model_;
  CountedSession session_;
};

struct HearCall {
  const ext::TranscriptionRequest& request;
  const ext::CancellationCheck& is_cancelled;
  core::ffi::CallbackFailure failure{};
};

/// One transcription through `model`, as the service reports it.
void Hear(const GufoAsrModel& model, const ext::TranscriptionRequest& request,
          const ext::CancellationCheck& is_cancelled,
          ext::TranscriptionResult* result, std::string* error,
          GufoAudioReport* report) {
  HearCall call{.request = request, .is_cancelled = is_cancelled};
  const GufoAsrInput input{
      .wav = {reinterpret_cast<const std::uint8_t*>(request.wav.data()),
              request.wav.size()},
      .pcm16k = request.pcm16k.data(),
      .pcm16k_count = request.pcm16k.size(),
      .prompt = ServeBytes(request.context),
      .language =
          request.language ? ServeBytes(*request.language) : GufoServeBytes{},
      .maximum_new_tokens = request.max_new_tokens};
  GufoTranscriptionEvents events{};
  events.call = &call;
  if (is_cancelled)
    events.cancelled = [](void* call) noexcept -> bool {
      return core::ffi::Call<HearCall>(
          call, true, [](HearCall& self) { return self.is_cancelled(); });
    };
  if (request.on_text)
    events.on_text = [](void* call, GufoServeBytes text) noexcept {
      return core::ffi::Call<HearCall>(
          call, std::int32_t{0}, [&](HearCall& self) -> std::int32_t {
            return self.request.on_text(ServeText(text)) ? 1 : 0;
          });
    };
  void* raw = nullptr;
  Answer answer;
  DirectCall<ext::TranscriptionResult> direct{.result = result, .error = error};
  const bool ok = MakeDirect(direct, [&] {
    return model.transcribe(model.context, &input, &events, &raw, &answer.out);
  });
  const std::unique_ptr<void, void (*)(void*)> owned(raw, model.result_free);
  call.failure.Rethrow();
  report->ok = answer.End(ok, direct.reached ? nullptr : error);
  if (result == nullptr || !owned)
    return;
  GufoTranscript facts{};
  model.result_read(owned.get(), &facts);
  report->has_result = true;
  report->invalid = facts.invalid_audio || facts.invalid_request;
  report->queue_ms = facts.queue_ms;
  report->total_ms = facts.total_ms;
  report->audio_samples = facts.audio_samples;
  report->sample_rate = facts.sample_rate;
  if (!direct.reached)
    *result = std::move(*static_cast<ext::TranscriptionResult*>(owned.get()));
}

// ---- Speech ----

/// The function and the facts of `options`, completed from a provider's runner.
class InjectedTts final : public ext::TtsRunner {
public:
  InjectedTts(TtsServiceOptions options, std::unique_ptr<ext::TtsRunner> loaded)
      : options_(std::move(options)), loaded_(std::move(loaded)) {
    if (!loaded_)
      return;
    options_.sample_rate = loaded_->SampleRate();
    options_.variant = loaded_->Variant();
    if (!options_.conditioning)
      options_.conditioning = loaded_->Conditioning();
    options_.concurrent = options_.concurrent || loaded_->Concurrent();
    options_.supports_text_streaming =
        options_.supports_text_streaming || loaded_->SupportsTextStreaming();
    if (options_.voices.empty())
      options_.voices = loaded_->Voices();
  }

  bool Synthesize(const ext::SynthesisRequest& request,
                  const ext::CancellationCheck& cancelled,
                  ext::SynthesisResult* result, std::string* error) override {
    return RunInjected(result, error, [&](auto* to, std::string* reason) {
      return loaded_ ? loaded_->Synthesize(request, cancelled, to, reason)
                     : options_.runner(request, cancelled, to, reason);
    });
  }
  std::string ModelId() const override {
    return loaded_ ? loaded_->ModelId() : "";
  }
  std::vector<std::string> Voices() const override { return options_.voices; }
  ext::TtsVariant Variant() const override { return options_.variant; }
  std::uint32_t SampleRate() const override { return options_.sample_rate; }
  ext::TtsConditioningCapabilities Conditioning() const override {
    return options_.conditioning
               ? *options_.conditioning
               : ext::DefaultTtsConditioningCapabilities(options_.variant);
  }
  bool Concurrent() const override { return options_.concurrent; }
  bool SupportsTextStreaming() const override {
    return options_.supports_text_streaming;
  }

private:
  TtsServiceOptions options_;
  std::unique_ptr<ext::TtsRunner> loaded_;
};

GufoAudioService* StartTts(const TtsServiceOptions& options) {
  const auto opening = OpeningOf<TtsModelOptions>(options);
  std::string error;
  std::unique_ptr<ext::TtsRunner> loaded;
  bool opened = true;
  if (!options.runner) {
    loaded = OpenTtsRunner(opening, &error);
    opened = loaded != nullptr;
  } else if (options.validate_model) {
    opened = SelectTtsProvider(opening, &error) != nullptr;
  }
  const GufoTtsModel model =
      TtsModelTable(std::make_shared<InjectedTts>(options, std::move(loaded)));
  std::vector<GufoAudioPreset> presets;
  for (const auto& [name, preset] : options.voice_presets)
    presets.push_back(
        {.name = ServeBytes(name),
         .samples = preset.reference_audio.samples.data(),
         .sample_count = preset.reference_audio.samples.size(),
         .sample_rate = preset.reference_audio.sample_rate,
         .channels = preset.reference_audio.channels,
         .text = ServeBytes(preset.reference_text),
         .language = ServeBytes(preset.language),
         .speaker_embedding_only = preset.speaker_embedding_only});
  return StartService(options.model_id, options.model_aliases, opened, error,
                      [&](const GufoAudioServiceOptions* service) {
                        return gufo_audio_tts_new(
                            service, &model, presets.data(), presets.size());
                      });
}

ext::TtsVariant VariantOf(GufoTtsVariant variant) {
  switch (variant) {
    case GUFO_TTS_BASE:
      return ext::TtsVariant::kBase;
    case GUFO_TTS_VOICE_DESIGN:
      return ext::TtsVariant::kVoiceDesign;
    case GUFO_TTS_CUSTOM_VOICE:
      return ext::TtsVariant::kCustomVoice;
    case GUFO_TTS_UNSUPPORTED:
      break;
  }
  return ext::TtsVariant::kUnsupported;
}

ext::TtsConditioningMode ModeOf(GufoTtsMode mode) {
  switch (mode) {
    case GUFO_TTS_MODE_OPTIONAL:
      return ext::TtsConditioningMode::kOptional;
    case GUFO_TTS_MODE_REQUIRED:
      return ext::TtsConditioningMode::kRequired;
    case GUFO_TTS_MODE_UNSUPPORTED:
      break;
  }
  return ext::TtsConditioningMode::kUnsupported;
}

struct SpeakCall {
  const ext::SynthesisRequest& request;
  const ext::CancellationCheck& is_cancelled;
  /// Null when the test's result is filled already, or there is none.
  ext::SynthesisResult* result;
  const DirectCall<ext::SynthesisResult>& direct;
  core::ffi::CallbackFailure failure{};
};

GufoAudioInput NextText(SpeakCall& call, std::uint64_t wait_ms,
                        GufoServeWriteFn write, void* write_ctx) {
  std::string chunk;
  switch (call.request.next_text(&chunk, std::chrono::milliseconds(wait_ms))) {
    case ext::TtsTextInput::kText: {
      const auto bytes = ServeBytes(chunk);
      write(write_ctx, bytes.data, bytes.len);
      return GUFO_AUDIO_INPUT_TEXT;
    }
    case ext::TtsTextInput::kWaiting:
      return GUFO_AUDIO_INPUT_WAITING;
    case ext::TtsTextInput::kEnd:
      return GUFO_AUDIO_INPUT_END;
    case ext::TtsTextInput::kCancelled:
      break;
  }
  return GUFO_AUDIO_INPUT_CANCELLED;
}

GufoSpeechEvents SpeechEvents(SpeakCall& call) {
  GufoSpeechEvents events{};
  events.call = &call;
  events.cancelled = [](void* call) noexcept -> bool {
    return core::ffi::Call<SpeakCall>(call, true, [](SpeakCall& self) {
      return self.is_cancelled && self.is_cancelled();
    });
  };
  if (call.request.on_audio)
    events.on_audio = [](void* call, const float* samples,
                         std::size_t count) noexcept -> bool {
      return core::ffi::Call<SpeakCall>(call, false, [&](SpeakCall& self) {
        return self.request.on_audio(std::span(samples, count));
      });
    };
  if (call.request.next_text)
    events.next_text = [](void* call, std::uint64_t wait_ms,
                          GufoServeWriteFn write, void* write_ctx) noexcept {
      return core::ffi::Call<SpeakCall>(
          call, GUFO_AUDIO_INPUT_CANCELLED, [&](SpeakCall& self) {
            return NextText(self, wait_ms, write, write_ctx);
          });
    };
  events.on_result = [](void* call, const GufoSpeechAudio* audio) noexcept {
    core::ffi::Call<SpeakCall>(call, [&](SpeakCall& self) {
      if (self.direct.reached || self.result == nullptr)
        return;
      *self.result = {
          .sample_rate = audio->sample_rate,
          .code_groups = 1,
          .samples = {audio->samples, audio->samples + audio->sample_count},
          .codes = std::vector<std::int32_t>(audio->codec_steps)};
    });
  };
  return events;
}

GufoTtsInput SpeechInput(const ext::SynthesisRequest& request) {
  const auto& reference = request.reference_audio;
  const auto& sampling = request.sampling;
  return {.text = ServeBytes(request.text),
          .speaker = ServeBytes(request.speaker),
          .language = ServeBytes(request.language),
          .instruct = ServeBytes(request.instruct),
          .reference_samples = reference.samples.data(),
          .reference_sample_count = reference.samples.size(),
          .reference_sample_rate = reference.sample_rate,
          .reference_channels = reference.channels,
          .reference_text = ServeBytes(request.reference_text),
          .speaker_embedding_only = request.speaker_embedding_only,
          .sampling = {.max_new_tokens = request.max_new_tokens,
                       .sample = sampling.sample,
                       .predictor_sample = sampling.predictor_sample,
                       .seed = sampling.seed,
                       .top_k = sampling.top_k,
                       .predictor_top_k = sampling.predictor_top_k,
                       .temperature = sampling.temperature,
                       .top_p = sampling.top_p,
                       .predictor_temperature = sampling.predictor_temperature,
                       .predictor_top_p = sampling.predictor_top_p,
                       .repetition_penalty = sampling.repetition_penalty}};
}

}  // namespace

GufoAudioOutcome RunAudio(const GufoAudioService* service,
                          const std::function<bool()>& is_cancelled,
                          const std::function<void(GufoAudioReport*)>& run,
                          std::string* error) {
  AudioCall call{.is_cancelled = is_cancelled, .run = run, .error = error};
  const GufoAudioRequest request{
      .context = &call,
      .cancelled = [](void* context) noexcept -> int {
        return core::ffi::Call<AudioCall>(context, -1, [](AudioCall& call) {
          return call.is_cancelled && call.is_cancelled() ? 1 : 0;
        });
      },
      .run = [](void* context, GufoAudioReport* report) noexcept -> bool {
        return core::ffi::Call<AudioCall>(context, false, [&](AudioCall& call) {
          call.run(report);
          return true;
        });
      },
      .set_error =
          [](void* context, GufoServeBytes message) noexcept {
            core::ffi::Call<AudioCall>(context, [&](AudioCall& call) {
              if (call.error != nullptr)
                *call.error = ServeText(message);
            });
          },
  };
  const auto outcome = gufo_audio_service_run(service, &request);
  call.failure.Rethrow();
  if (outcome == GUFO_AUDIO_RAISED || outcome == GUFO_AUDIO_INTERNAL)
    throw std::logic_error("Rust audio service failed internally");
  return outcome;
}

AsrService::AsrService(const AsrServiceOptions& options)
    : AudioService(StartAsr(options), options.model_aliases),
      model_(gufo_audio_service_asr_model(get())) {}

AsrService::AsrService(const std::shared_ptr<AudioService>& started)
    : AudioService(*started), model_(gufo_audio_service_asr_model(get())) {}

bool AsrService::serves_model(std::string_view name) const {
  return Serves(*this, name);
}

std::string_view AsrService::backend_name() const noexcept {
  return model_ ? ServeText(model_->backend) : "native-hip";
}

std::size_t AsrService::default_new_tokens() const {
  return model_ ? model_->default_new_tokens : 256;
}

std::size_t AsrService::maximum_new_tokens() const {
  return model_ ? model_->maximum_new_tokens : 512;
}

std::uint64_t AsrService::maximum_audio_seconds() const {
  return model_ ? model_->maximum_audio_seconds : 1800;
}

std::uint32_t AsrService::input_sample_rate() const {
  return model_ ? model_->input_sample_rate : 16000;
}

bool AsrService::Transcribe(const ext::TranscriptionRequest& request,
                            const ext::CancellationCheck& is_cancelled,
                            ext::TranscriptionResult* result,
                            std::string* error) {
  const auto outcome = RunAudio(
      get(), is_cancelled,
      [&](GufoAudioReport* report) {
        Hear(*model_, request, is_cancelled, result, error, report);
      },
      error);
  if (outcome == GUFO_AUDIO_REFUSED && result != nullptr)
    *result = {};
  return outcome == GUFO_AUDIO_OK;
}

bool AsrService::supports_live() const noexcept {
  return ready() && model_ && model_->supports_live;
}

std::unique_ptr<LiveTranscription> AsrService::CreateLiveTranscription(
    const ext::LiveTranscriptionOptions& options, std::string* error) {
  if (!supports_live()) {
    *error = "live transcription is not supported by this model";
    return nullptr;
  }
  auto check = std::make_unique<LiveCheck>(options.is_cancelled);
  const GufoAudioCancel cancel{.call = check.get(),
                               .cancelled = LiveCheck::Cancelled};
  void* live = nullptr;
  Answer answer;
  if (!answer.End(
          model_->live_open(model_->context, options.rate,
                            options.language ? ServeBytes(*options.language)
                                             : GufoServeBytes{},
                            &cancel, &live, &answer.out),
          error))
    return nullptr;
  return std::make_unique<TableLive>(*model_, get(), options.rate,
                                     std::move(check), live);
}

bool AsrService::supports_voice() const noexcept {
  return ready() && model_ && model_->supports_voice;
}

std::unique_ptr<VoiceConversation> AsrService::CreateVoiceConversation(
    std::uint32_t rate, std::string* error) {
  if (!supports_voice()) {
    *error = "spoken conversations are not supported by this model";
    return nullptr;
  }
  void* conversation = nullptr;
  Answer answer;
  if (!answer.End(model_->conversation_open(model_->context, rate,
                                            &conversation, &answer.out),
                  error))
    return nullptr;
  return std::make_unique<TableConversation>(*model_, get(), conversation);
}

TtsService::TtsService(const TtsServiceOptions& options)
    : AudioService(StartTts(options), options.model_aliases),
      model_(gufo_audio_service_tts_model(get())),
      sample_rate_(options.sample_rate),
      variant_(options.variant) {
  ReadModel();
}

TtsService::TtsService(const std::shared_ptr<AudioService>& started)
    : AudioService(*started), model_(gufo_audio_service_tts_model(get())) {
  ReadModel();
}

void TtsService::ReadModel() {
  for (const auto& name : voices()) {
    GufoAudioPreset preset{};
    if (!gufo_audio_service_preset(get(), ServeBytes(name), &preset))
      continue;
    const std::span samples(preset.samples, preset.sample_count);
    TtsVoicePreset voice;
    voice.reference_audio.sample_rate = preset.sample_rate;
    voice.reference_audio.channels = preset.channels;
    voice.reference_audio.samples.assign(samples.begin(), samples.end());
    voice.reference_text = ServeText(preset.text);
    voice.speaker_embedding_only = preset.speaker_embedding_only;
    voice.language = ServeText(preset.language);
    presets_.emplace(name, std::move(voice));
  }
  if (!model_) {
    conditioning_ =
        ext::DefaultTtsConditioningCapabilities(ext::TtsVariant::kUnsupported);
    return;
  }
  sample_rate_ = model_->sample_rate;
  variant_ = VariantOf(model_->variant);
  conditioning_ = {
      .unconditioned = model_->unconditioned,
      .require_voice = model_->require_voice,
      .default_voice = std::string(ServeText(model_->default_voice)),
      .reference_audio = ModeOf(model_->reference_audio),
      .reference_presets = model_->reference_presets,
      .instructions = ModeOf(model_->instructions)};
}

bool TtsService::serves_model(std::string_view name) const {
  return Serves(*this, name);
}

std::string_view TtsService::backend_name() const noexcept {
  return model_ ? ServeText(model_->backend) : "native-hip";
}

std::vector<std::string> TtsService::voices() const {
  ServeSink sink;
  sink.Check(gufo_audio_service_voices(get(), ServeSink::Write, &sink));
  return std::move(sink.items);
}

const TtsVoicePreset* TtsService::voice_preset(const std::string& name) const {
  const auto found = presets_.find(name);
  return found == presets_.end() ? nullptr : &found->second;
}

std::uint32_t TtsService::sample_rate() const noexcept {
  return sample_rate_;
}

ext::TtsVariant TtsService::variant() const noexcept {
  return variant_;
}

const ext::TtsConditioningCapabilities& TtsService::conditioning()
    const noexcept {
  return conditioning_;
}

bool TtsService::supports_text_streaming() const noexcept {
  return gufo_audio_service_text_streaming(get());
}

bool TtsService::Speak(const ext::SynthesisRequest& request,
                       const ext::CancellationCheck& cancelled,
                       ext::SynthesisResult* result, std::string* error) const {
  DirectCall<ext::SynthesisResult> direct{.result = result, .error = error};
  SpeakCall call{.request = request,
                 .is_cancelled = cancelled,
                 .result = result,
                 .direct = direct};
  const auto input = SpeechInput(request);
  const auto events = SpeechEvents(call);
  Answer answer;
  const bool ok = MakeDirect(direct, [&] {
    return model_->speak(model_->context, &input, &events, &answer.out);
  });
  call.failure.Rethrow();
  return answer.End(ok, direct.reached ? nullptr : error);
}

}  // namespace gufo::server
