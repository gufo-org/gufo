#include "src/serving/api/text_runner_host.hpp"

#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/utf8/utf8.hpp"
#include "src/runtime/logging/trace.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/api/model_service_host.hpp"
#include "src/serving/text/chat_request.hpp"
#include "src/serving/text/generation_metrics.hpp"
#include "src/serving/text/sampling_request.hpp"

namespace gufo::server {
namespace {

const TextHostContext& Of(void* context) {
  return *static_cast<const TextHostContext*>(context);
}

/// The sink of one call.
struct End {
  GufoApiTextEndedFn ended;
  void* out;

  void operator()(std::uint32_t end, std::string_view text = {}) const {
    Send({.end = end, .text = Slice(text)});
  }
  void Count(std::uint64_t count, const std::uint32_t* tokens = nullptr) const {
    GufoApiTextEnded value{};
    value.count = count;
    value.tokens = tokens;
    Send(value);
  }
  void Reject(const HttpResponse& reply) const {
    const auto body = json::parse(reply.body);
    const auto* error = body.find("error");
    const std::string code =
        error == nullptr ? std::string() : error->member_str("code");
    GufoApiTextEnded value{};
    value.end = GUFO_API_END_REJECTED;
    value.text = Slice(reply.body);
    value.status = reply.status;
    value.code = Slice(code);
    Send(value);
  }
  void RejectSampling(const SamplingRequestError& error) const {
    GufoApiTextEnded value{};
    value.end = GUFO_API_END_REJECTED;
    value.text = Slice(error.message);
    value.status = 400;
    value.code = Slice(error.code);
    Send(value);
  }
  void Fail(const TextGenerationError& error) const {
    Send({.end = GUFO_API_END_GENERATION,
          .text = Slice(std::string_view(error.what())),
          .status = error.http_status(),
          .code = Slice(std::string_view(error.stable_code())),
          .retryable = error.retryable(),
          .has_required_bytes = error.required_bytes().has_value(),
          .has_remaining_bytes = error.remaining_bytes().has_value(),
          .required_bytes = error.required_bytes().value_or(0),
          .remaining_bytes = error.remaining_bytes().value_or(0)});
  }

private:
  void Send(const GufoApiTextEnded& value) const { ended(out, &value); }
};

/// Runs a call and sends how an exception ended it.
template<class F>
void Guard(const End& end, const F& call) noexcept {
  try {
    call();
  } catch (const TextGenerationError& error) {
    end.Fail(error);
  } catch (const std::length_error& error) {
    end(GUFO_API_END_TOO_LONG, error.what());
  } catch (const std::invalid_argument& error) {
    end(GUFO_API_END_INVALID, error.what());
  } catch (const std::exception& error) {
    end(GUFO_API_END_THREW, error.what());
  } catch (...) {
    end(GUFO_API_END_UNKNOWN);
  }
}

std::optional<SamplingRequestError> ReadSampling(
    TextGenerationBackend& backend, const GufoChatSampling& options,
    sampling::SamplingConfig* output) {
  *output =
      backend.sampling_defaults().Resolve(backend.reasoning_defaults().enabled);
  return ApplySampling(options, output);
}

std::vector<ext::TextLoraScale> Adapters(const GufoApiLora* lora,
                                         std::size_t len) {
  std::vector<ext::TextLoraScale> entries;
  entries.reserve(len);
  for (const auto& [id, scale] : std::span(lora, len))
    entries.push_back({.id = id, .scale = scale});
  return entries;
}

void Complete(TextGenerationBackend& backend, const GufoApiCaller& caller,
              const GufoApiCompletion& request, GufoApiCancel cancel,
              GufoApiCompletedFn completed, const End& end, void* out) {
  const Trace::RequestScope scope{std::string(Text(caller.request_id))};
  sampling::SamplingConfig sampling;
  if (const auto error = ReadSampling(backend, *request.sampling, &sampling))
    return end(GUFO_API_END_THREW, error->message);
  std::vector<std::string> stops;
  stops.reserve(request.stops_len);
  for (const auto stop : std::span(request.stops, request.stops_len))
    stops.emplace_back(Text(stop));
  const std::size_t max_tokens = request.max_tokens != 0
                                     ? request.max_tokens
                                     : backend.sampling_defaults().max_tokens;
  const auto lora = Adapters(request.lora, request.lora_len);
  const auto client = Text(caller.client);
  const auto cancelled = Cancellation(cancel);
  const auto result =
      lora.empty()
          ? backend.complete(Text(request.prompt), max_tokens, sampling,
                             cancelled, {}, client, stops, request.cache_prompt,
                             request.cache_persist, request.cache_capture)
          : backend
                .start_complete(Text(request.prompt), max_tokens, sampling,
                                cancelled, false, false, client, stops, false,
                                request.cache_prompt, request.cache_persist,
                                request.cache_capture, lora)
                ->Wait();
  RecordServerMetrics(result);
  const std::string text = core::Utf8Decoder{}.Push(result.text, true);
  const std::string timings = GenerationTimings(result).dump();
  const std::string usage = UsageJson(result).dump();
  const std::string details = GenerationLogDetails(result);
  using Finish = TextGenerationBackend::FinishReason;
  const GufoApiCompleted answer{
      .text = Slice(text),
      .limited = result.finish_reason == Finish::kLength,
      .matched = result.finish_reason == Finish::kStopSequence,
      .cancelled = result.cancelled,
      .stop_sequence = Slice(result.stop_sequence),
      .prompt_tokens = result.prompt_tokens,
      .cached_prompt_tokens = result.cached_prompt_tokens,
      .completion_tokens = result.completion_tokens,
      .ttft_ms = result.ttft_ms,
      .mean_inter_token_ms = result.mean_inter_token_ms,
      .max_inter_token_ms = result.max_inter_token_ms,
      .timings = Slice(timings),
      .usage = Slice(usage),
      .log_details = Slice(details),
  };
  completed(out, &answer);
}

void Chat(const TextHostContext& context, const GufoApiCaller& caller,
          std::uint32_t use, std::string_view body, const End& end) {
  const Trace::RequestScope scope{std::string(Text(caller.request_id))};
  auto& backend = *context.backend;
  const ChatApi api = use == GUFO_API_CHAT_COUNT_RESPONSES ? ChatApi::kResponses
                      : use == GUFO_API_CHAT_COUNT_MESSAGES ? ChatApi::kMessages
                                                            : ChatApi::kChat;
  DecodedChatRequest decoded;
  if (const auto rejection = DecodeServerChat(
          api, body, context.image_budget_bytes, backend, &decoded))
    return end.Reject(*rejection);
  if (use == GUFO_API_CHAT_COUNT_MESSAGES && decoded.stream)
    return end(GUFO_API_END_STREAMS);
  if (use != GUFO_API_CHAT_COUNT_MESSAGES)
    decoded.chat.client_id = Text(caller.client);
  if (use == GUFO_API_CHAT_RENDER) {
    const auto prompt = backend.render_chat_prompt(decoded.chat);
    return prompt ? end(GUFO_API_END_OK, *prompt) : end(GUFO_API_END_MISSING);
  }
  const auto tokens = backend.count_chat_tokens(decoded.chat);
  return tokens ? end.Count(*tokens) : end(GUFO_API_END_MISSING);
}

std::string_view Steering(ext::TextAdapterKind kind) {
  switch (kind) {
    case ext::TextAdapterKind::kLora:
      return {};
    case ext::TextAdapterKind::kSteeringAblation:
      return "ablation";
    default:
      return "addition";
  }
}

}  // namespace

GufoApiTextRunner TextHost(const TextHostContext& context) {
  GufoApiTextRunner runner{};
  // The callbacks take a pointer without const; they only read the context.
  runner.context = const_cast<TextHostContext*>(&context);
  runner.lora_count = context.backend->request_capabilities().lora_count;
  runner.serves_model = [](void* context, GufoHttpSliceView name) noexcept {
    try {
      return Of(context).backend->serves_model(Text(name)) ? 1 : 0;
    } catch (...) {
      return 0;
    }
  };
  runner.check_sampling = [](void* context, const GufoChatSampling* options,
                             GufoApiTextEndedFn ended, void* out) noexcept {
    const End end{ended, out};
    Guard(end, [&] {
      sampling::SamplingConfig config;
      if (const auto error =
              ReadSampling(*Of(context).backend, *options, &config))
        return end.RejectSampling(*error);
      end(GUFO_API_END_OK);
    });
  };
  runner.complete = [](void* context, const GufoApiCaller* caller,
                       const GufoApiCompletion* request, GufoApiCancel cancel,
                       GufoApiCompletedFn completed, GufoApiTextEndedFn ended,
                       void* out) noexcept {
    const End end{ended, out};
    Guard(end, [&] {
      Complete(*Of(context).backend, *caller, *request, cancel, completed, end,
               out);
    });
  };
  runner.tokenize = [](void* context, const GufoApiCaller* caller,
                       GufoHttpSliceView text, GufoApiTextEndedFn ended,
                       void* out) noexcept {
    const End end{ended, out};
    Guard(end, [&] {
      const Trace::RequestScope scope{std::string(Text(caller->request_id))};
      const auto tokens = Of(context).backend->tokenize(Text(text));
      return tokens ? end.Count(tokens->size(), tokens->data())
                    : end(GUFO_API_END_MISSING);
    });
  };
  runner.chat = [](void* context, const GufoApiCaller* caller,
                   std::uint32_t use, GufoHttpSliceView body,
                   GufoApiTextEndedFn ended, void* out) noexcept {
    const End end{ended, out};
    Guard(end, [&] { Chat(Of(context), *caller, use, Text(body), end); });
  };
  runner.list_lora = [](void* context, GufoApiLoraFn adapter,
                        GufoApiTextEndedFn ended, void* out) noexcept {
    const End end{ended, out};
    Guard(end, [&] {
      for (const auto& entry : Of(context).backend->lora_adapters()) {
        const GufoApiLoraListing listing{
            .id = entry.id,
            .path = Slice(entry.path),
            .scale = entry.scale,
            .task_name = Slice(entry.task_name),
            .prompt_prefix = Slice(entry.prompt_prefix),
            .steering = Slice(Steering(entry.kind)),
        };
        adapter(out, &listing);
      }
      end(GUFO_API_END_OK);
    });
  };
  runner.replace_lora = [](void* context, const GufoApiLora* lora,
                           std::size_t len, GufoApiTextEndedFn ended,
                           void* out) noexcept {
    const End end{ended, out};
    Guard(end, [&] {
      Of(context).backend->replace_lora(Adapters(lora, len));
      end(GUFO_API_END_OK);
    });
  };
  return runner;
}

}  // namespace gufo::server
