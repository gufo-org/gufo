#include "src/serving/text/model/cpp/text_model_state.hpp"

#include <stdexcept>
#include <utility>

namespace gufo::server::detail {

LoraSnapshot TextModelState::Admit(
    std::span<const ext::TextLoraScale> entries) const {
  if (registry)
    return registry->Admit(entries);
  if (!entries.empty())
    throw std::invalid_argument("lora entry 0: no registered adapters");
  return {};
}

void TextModelState::RequireSupported(const ChatRequest& request,
                                      sampling::SamplingConfig sampling,
                                      std::optional<bool> thinking) const {
  const auto defaults = sampling_defaults.Resolve(thinking);
  const sampling::SamplingConfig neutral;
  const auto keep_own = [&](auto field) {
    if (sampling.*field == defaults.*field)
      sampling.*field = neutral.*field;
  };
  keep_own(&sampling::SamplingConfig::min_p);
  keep_own(&sampling::SamplingConfig::repeat_penalty);
  keep_own(&sampling::SamplingConfig::frequency_penalty);
  keep_own(&sampling::SamplingConfig::presence_penalty);
  std::optional<ChatRequest> own;
  if (request.reasoning.budget_tokens &&
      request.reasoning.budget_tokens == reasoning_defaults.budget_tokens) {
    own = request;
    own->reasoning.budget_tokens.reset();
  }
  if (const auto reason =
          runner().UnsupportedReason(own ? *own : request, sampling);
      !reason.empty())
    throw std::invalid_argument(reason);
}

ModelRecord TextModelState::MakeRecord() const {
  std::vector<std::string> names{model_id};
  names.insert(names.end(), extra_model_ids.begin(), extra_model_ids.end());
  return ModelRecord({
      .names = std::move(names),
      .path = model_path,
      .version = build_info,
      .ftype = model_ftype,
      .context = max_context,
      .images = supports_images,
      .lora_count = registry ? registry->size() : 0,
      .max_tokens = sampling_defaults.max_tokens,
      .reasoning = reasoning_defaults,
      .sampling = {sampling_defaults.Resolve({}),
                   sampling_defaults.Resolve(false),
                   sampling_defaults.Resolve(true)},
  });
}

#if defined(GUFO_HAS_TP2)
std::string TextModelState::TpFailure() const {
  if (tp_runner == nullptr)
    return {};
  auto failure = tp_runner->Failure();
  if (failure.empty() && response_broker != nullptr)
    failure = response_broker->Failure();
  return failure;
}
#endif

}  // namespace gufo::server::detail
