#include "src/serving/audio/model/cpp/asr_model.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/api/audio_asr_result.hpp"
#include "src/serving/audio/model/cpp/model_call.hpp"
#include "src/serving/launch/serve_host/cpp/lent_check.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {
namespace {

using Conversation = ext::VoiceConversation;

/// What a table's context points to.
struct Model {
  std::shared_ptr<ext::AsrRunner> runner;
  std::string name;
  std::string backend;
};

/// A live stream with the check it was opened with, which it may ask until it
/// is gone.
struct Live {
  LentCheck cancelled;
  std::unique_ptr<ext::LiveTranscription> stream;
};

ext::AsrRunner& RunnerOf(void* context) {
  return *static_cast<Model*>(context)->runner;
}

ext::TranscriptionResult& ResultOf(void* result) {
  return *static_cast<ext::TranscriptionResult*>(result);
}

ext::LiveTranscription& StreamOf(void* live) {
  return *static_cast<Live*>(live)->stream;
}

Conversation& ConversationOf(void* conversation) {
  return *static_cast<Conversation*>(conversation);
}

std::string Owned(GufoServeBytes text) {
  return std::string(ServeText(text));
}

/// Empty: the model detects the language.
std::optional<std::string> LanguageOf(GufoServeBytes language) {
  return language.len == 0 ? std::nullopt : std::optional(Owned(language));
}

bool Transcribe(void* context, const GufoAsrInput* input,
                const GufoTranscriptionEvents* events, void** result,
                const GufoAudioModelOut* out) noexcept {
  return ModelCall(out, [&](std::string* error) {
    ext::TranscriptionRequest request{
        .wav = std::as_bytes(std::span(input->wav.data, input->wav.len)),
        .context = Owned(input->prompt),
        .language = LanguageOf(input->language),
        .max_new_tokens = input->maximum_new_tokens,
        .pcm16k = std::span(input->pcm16k, input->pcm16k_count),
        .on_text = {},
    };
    if (events->on_text != nullptr)
      request.on_text = [events](std::string_view text) {
        const auto verdict = events->on_text(events->call, ServeBytes(text));
        // Committed SSE deltas cannot be retracted.
        if (verdict < 0)
          throw std::runtime_error(
              "ASR transcript changed its committed prefix");
        return verdict != 0;
      };
    ext::CancellationCheck check;
    if (events->cancelled != nullptr)
      check = [events] { return events->cancelled(events->call); };
    const LentCheck cancelled(std::move(check));
    auto transcript = std::make_unique<ext::TranscriptionResult>();
    const bool ok = RunnerOf(context).Transcribe(request, cancelled.get(),
                                                 transcript.get(), error);
    *result = transcript.release();
    return ok;
  });
}

void ReadResult(void* raw, GufoTranscript* transcript) noexcept {
  const auto& result = ResultOf(raw);
  const auto& timings = result.timings;
  *transcript = {
      .text = ServeBytes(result.text),
      .language = ServeBytes(result.language),
      .invalid_audio = result.invalid_audio,
      .invalid_request = result.invalid_request,
      .chunks = result.chunks,
      .audio_tokens = result.audio_tokens,
      .generated_tokens =
          result.generated_token_count.value_or(result.generated_ids.size()),
      .audio_samples = result.audio_samples,
      .sample_rate = result.sample_rate,
      .decode_audio_ms = timings.decode_audio_ms,
      .feature_extraction_ms = timings.feature_extraction_ms,
      .audio_encoder_ms = timings.audio_encoder_ms,
      .text_decoder_ms = timings.text_decoder_ms,
      .total_ms = timings.total_ms,
      .queue_ms = timings.queue_ms,
  };
}

bool Timestamps(void* result, bool segments, bool words,
                const GufoAudioModelOut* out) noexcept {
  return ModelCall(out, [&](std::string* error) {
    auto body = json::Value::object();
    if (!AppendTranscriptionTimestamps(ResultOf(result), &body, error,
                                       {.segments = segments, .words = words}))
      return false;
    const std::string text = body.dump();
    out->text(out->out, ServeBytes(text));
    return true;
  });
}

bool OpenLive(void* context, std::uint32_t rate, GufoServeBytes language,
              const GufoAudioCancel* cancel, void** live,
              const GufoAudioModelOut* out) noexcept {
  return ModelCall(out, [&](std::string* error) {
    auto opened = std::unique_ptr<Live>(
        new Live{.cancelled = LentCheck([cancel = *cancel] {
                   return cancel.cancelled(cancel.call);
                 }),
                 .stream = nullptr});
    opened->stream = RunnerOf(context).CreateLiveTranscription(
        {.rate = rate,
         .language = LanguageOf(language),
         .is_cancelled = opened->cancelled.get()},
        error);
    if (opened->stream == nullptr)
      return false;
    *live = opened.release();
    return true;
  });
}

ext::LiveTranscription::Text PiecesTo(const GufoAudioModelOut* out) {
  return [out](std::string_view text) {
    return out->piece(out->out, ServeBytes(text));
  };
}

bool PushLive(void* live, const float* samples, std::size_t sample_count,
              const GufoAudioModelOut* out) noexcept {
  return ModelCall(out, [&](std::string* error) {
    return StreamOf(live).Push(std::span(samples, sample_count), PiecesTo(out),
                               error);
  });
}

bool FinishLive(void* live, const GufoAudioModelOut* out) noexcept {
  return ModelCall(out, [&](std::string* error) {
    if (!StreamOf(live).Finish(PiecesTo(out), error))
      return false;
    out->text(out->out, ServeBytes(StreamOf(live).text()));
    return true;
  });
}

bool OpenConversation(void* context, std::uint32_t rate, void** conversation,
                      const GufoAudioModelOut* out) noexcept {
  return ModelCall(out, [&](std::string* error) {
    auto opened = RunnerOf(context).CreateVoiceConversation(rate, error);
    if (opened == nullptr)
      return false;
    *conversation = opened.release();
    return true;
  });
}

Conversation::Settings SettingsOf(const GufoAudioConversationSettings& raw) {
  Conversation::Settings settings;
  settings.instructions = Owned(raw.instructions);
  settings.tools.reserve(raw.tool_count);
  for (const auto& tool : std::span(raw.tools, raw.tool_count))
    settings.tools.push_back(Owned(tool));
  settings.audio_output = raw.audio_output;
  settings.reasoning = raw.reasoning;
  settings.max_output_tokens = raw.max_output_tokens;
  settings.voice = Owned(raw.voice);
  settings.response_instructions = Owned(raw.response_instructions);
  settings.call_tools = raw.call_tools;
  settings.out_of_band = raw.out_of_band;
  return settings;
}

Conversation::Item ItemOf(const GufoAudioItem& raw) {
  using Role = Conversation::Item::Role;
  using Detail = Conversation::ImageDetail;
  Conversation::Item item{
      .id = Owned(raw.id),
      .role = raw.role == GUFO_AUDIO_ITEM_SYSTEM ? Role::kSystem
              : raw.role == GUFO_AUDIO_ITEM_TOOL ? Role::kTool
                                                 : Role::kUser,
      .call_id = Owned(raw.call_id),
      .parts = {},
  };
  item.parts.reserve(raw.part_count);
  for (const auto& part : std::span(raw.parts, raw.part_count)) {
    const std::span image(part.image.data, part.image.len);
    item.parts.push_back(
        {.text = Owned(part.text),
         .image = {image.begin(), image.end()},
         .detail = part.detail == GUFO_AUDIO_IMAGE_LOW    ? Detail::kLow
                   : part.detail == GUFO_AUDIO_IMAGE_HIGH ? Detail::kHigh
                                                          : Detail::kAuto});
  }
  return item;
}

GufoAudioTurn TurnOf(Conversation::Turn turn) {
  switch (turn) {
    case Conversation::Turn::kContinues:
      return GUFO_AUDIO_TURN_CONTINUES;
    case Conversation::Turn::kYielded:
      return GUFO_AUDIO_TURN_YIELDED;
    case Conversation::Turn::kEnded:
      break;
  }
  return GUFO_AUDIO_TURN_ENDED;
}

bool Respond(void* conversation, const GufoAudioConversationSettings* settings,
             const GufoAudioReplyEvents* events, GufoAudioReply* facts,
             const GufoAudioModelOut* out) noexcept {
  return ModelCall(out, [&](std::string* error) {
    const LentCheck cancelled(
        [events] { return events->cancelled(events->call); });
    Conversation::Callbacks callbacks;
    callbacks.on_reasoning = [events](std::string_view text) {
      return events->on_reasoning(events->call, ServeBytes(text));
    };
    callbacks.on_text = [events](std::string_view text) {
      return events->on_text(events->call, ServeBytes(text));
    };
    callbacks.on_audio = [events](std::span<const float> samples) {
      return events->on_audio(events->call, samples.data(), samples.size());
    };
    callbacks.cancelled = cancelled.get();
    Conversation::Reply reply;
    const bool ok =
        ConversationOf(conversation)
            .Respond(SettingsOf(*settings), callbacks, &reply, error);
    *facts = {
        .cancelled = reply.cancelled,
        .incomplete = reply.incomplete,
        .input_tokens = reply.input_tokens,
        .output_tokens = reply.output_tokens,
        .audio_samples = reply.audio_samples,
        .first_text_ms = reply.first_text_ms,
        .first_audio_ms = reply.first_audio_ms,
        .total_ms = reply.total_ms,
        .turn = TurnOf(reply.turn),
    };
    for (const auto& call : reply.calls)
      events->on_tool_call(events->call, ServeBytes(call.name),
                           ServeBytes(call.arguments),
                           ServeBytes(call.call_id));
    return ok;
  });
}

void AddConversationCalls(GufoAsrModel& table) {
  table.conversation_open = OpenConversation;
  table.conversation_free = [](void* conversation) noexcept {
    delete &ConversationOf(conversation);
  };
  table.audio_open = [](void* conversation) noexcept {
    return ConversationOf(conversation).audio_open();
  };
  table.supports_response_options = [](void* conversation) noexcept {
    return ConversationOf(conversation).supports_response_options();
  };
  table.voices = [](void* conversation, const GufoAudioModelOut* out) noexcept {
    return ModelCall(out, [&](std::string*) {
      for (const auto& voice : ConversationOf(conversation).voices())
        out->piece(out->out, ServeBytes(voice));
      return true;
    });
  };
  table.configure = [](void* conversation,
                       const GufoAudioConversationSettings* settings,
                       const GufoAudioModelOut* out) noexcept {
    return ModelCall(out, [&](std::string* error) {
      return ConversationOf(conversation)
          .Configure(SettingsOf(*settings), error);
    });
  };
  table.append_audio = [](void* conversation, const float* samples,
                          std::size_t sample_count,
                          const GufoAudioModelOut* out) noexcept {
    return ModelCall(out, [&](std::string* error) {
      return ConversationOf(conversation)
          .AppendAudio({samples, sample_count}, error);
    });
  };
  table.commit_audio = [](void* conversation, bool* committed,
                          const GufoAudioModelOut* out) noexcept {
    return ModelCall(out, [&](std::string* error) {
      std::size_t samples = 0;
      *committed = ConversationOf(conversation).CommitAudio(&samples, error);
      // An empty turn is no error.
      return *committed || error->empty();
    });
  };
  table.clear_audio = [](void* conversation,
                         const GufoAudioModelOut* out) noexcept {
    return ModelCall(out, [&](std::string* error) {
      return ConversationOf(conversation).ClearAudio(error);
    });
  };
  table.truncate_reply = [](void* conversation, std::size_t samples,
                            const GufoAudioModelOut* out) noexcept {
    return ModelCall(out, [&](std::string* error) {
      return ConversationOf(conversation).TruncateReply(samples, error);
    });
  };
  table.add_tool_outputs = [](void* conversation, const GufoServeBytes* outputs,
                              std::size_t output_count,
                              const GufoAudioModelOut* out) noexcept {
    return ModelCall(out, [&](std::string* error) {
      std::vector<std::string> texts;
      texts.reserve(output_count);
      for (const auto& output : std::span(outputs, output_count))
        texts.push_back(Owned(output));
      return ConversationOf(conversation).AddToolOutputs(texts, error);
    });
  };
  table.delete_user_turn = [](void* conversation,
                              const GufoAudioModelOut* out) noexcept {
    return ModelCall(out, [&](std::string* error) {
      return ConversationOf(conversation).DeleteUserTurn(error);
    });
  };
  table.respond = Respond;
  table.duplex_state = [](void* conversation) noexcept {
    switch (ConversationOf(conversation).duplex_state()) {
      case Conversation::DuplexState::kListening:
        return GUFO_AUDIO_LISTENING;
      case Conversation::DuplexState::kReplyReady:
        return GUFO_AUDIO_REPLY_READY;
      case Conversation::DuplexState::kTurnBased:
        break;
    }
    return GUFO_AUDIO_TURN_BASED;
  };
  table.duplex_unit_samples = [](void* conversation) noexcept {
    return ConversationOf(conversation).duplex_unit_samples();
  };
  table.interrupt = [](void* conversation,
                       const GufoAudioModelOut* out) noexcept {
    return ModelCall(out, [&](std::string* error) {
      return ConversationOf(conversation).Interrupt(error);
    });
  };
  table.item_features = [](void* conversation,
                           GufoAudioItemFeatures* features) noexcept {
    const auto item = ConversationOf(conversation).item_features();
    *features = {.images = item.images,
                 .system_messages = item.system_messages,
                 .consumed = item.consumed};
  };
  table.add_item = [](void* conversation, const GufoAudioItem* item,
                      const GufoAudioModelOut* out) noexcept {
    return ModelCall(out, [&](std::string* error) {
      return ConversationOf(conversation).AddItem(ItemOf(*item), error);
    });
  };
  table.take_consumed_items = [](void* conversation,
                                 const GufoAudioModelOut* out) noexcept {
    return ModelCall(out, [&](std::string*) {
      for (const auto& id : ConversationOf(conversation).TakeConsumedItems())
        out->piece(out->out, ServeBytes(id));
      return true;
    });
  };
}

}  // namespace

const ext::AsrProvider* SelectAsrProvider(const AsrModelOptions& options,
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
    return nullptr;
  }
  return provider;
}

std::unique_ptr<ext::AsrRunner> OpenAsrRunner(const AsrModelOptions& options,
                                              std::string* error) {
  const auto* provider = SelectAsrProvider(options, error);
  if (!provider && options.validate_model)
    return nullptr;
  const std::string root = options.model_root.string();
  if (!provider || (!provider->create && !provider->create_with_options)) {
    *error = "ASR provider not available for model: " + root;
    return nullptr;
  }
  if (provider->create_with_options)
    return provider->create_with_options(
        {.model_root = root,
         .maximum_context_tokens = options.native_context_tokens,
         .projector_path = options.projector_path.string(),
         .provider_options = options.provider_options},
        error);
  if (!options.projector_path.empty()) {
    *error = "this ASR model does not take a projector sidecar";
    return nullptr;
  }
  return provider->create(root, options.native_context_tokens, error);
}

GufoAsrModel AsrModelTable(std::shared_ptr<ext::AsrRunner> runner) {
  auto model = std::make_unique<Model>();
  model->name = runner->ModelId();
  model->backend = runner->BackendName();
  model->runner = std::move(runner);
  const auto& loaded = *model->runner;
  GufoAsrModel table{};
  table.free = [](void* context) noexcept {
    delete static_cast<Model*>(context);
  };
  table.name = ServeBytes(model->name);
  table.backend = ServeBytes(model->backend);
  table.native = true;
  table.maximum_audio_seconds = loaded.MaximumAudioSeconds();
  table.default_new_tokens = loaded.DefaultNewTokens();
  table.maximum_new_tokens = loaded.MaximumNewTokens();
  table.input_sample_rate = loaded.InputSampleRate();
  table.supports_live = loaded.SupportsLiveTranscription();
  table.supports_voice = loaded.SupportsVoiceConversation();
  table.transcribe = Transcribe;
  table.result_read = ReadResult;
  table.result_timestamps = Timestamps;
  table.result_free = [](void* result) noexcept { delete &ResultOf(result); };
  table.live_open = OpenLive;
  table.live_push = PushLive;
  table.live_finish = FinishLive;
  table.live_free = [](void* live) noexcept {
    delete static_cast<Live*>(live);
  };
  AddConversationCalls(table);
  table.context = model.release();
  return table;
}

}  // namespace gufo::server
