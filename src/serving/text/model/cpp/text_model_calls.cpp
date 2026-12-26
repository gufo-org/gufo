#include "src/serving/text/model/cpp/text_model_calls.hpp"

#include <cstddef>
#include <new>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/model/prompt_too_long.hpp"
#include "src/serving/text/model/cpp/text_error.hpp"

namespace gufo::server::detail {
namespace {

constexpr GufoTextModelError ErrorOf(TextGenerationErrorCode code) {
  return static_cast<GufoTextModelError>(code);
}
static_assert(ErrorOf(TextGenerationErrorCode::kQueueFull) ==
              GUFO_TEXT_MODEL_QUEUE_FULL);
static_assert(ErrorOf(TextGenerationErrorCode::kClientQueueFull) ==
              GUFO_TEXT_MODEL_CLIENT_QUEUE_FULL);
static_assert(ErrorOf(TextGenerationErrorCode::kDeadlineExceeded) ==
              GUFO_TEXT_MODEL_DEADLINE_EXCEEDED);
static_assert(ErrorOf(TextGenerationErrorCode::kOutputLimit) ==
              GUFO_TEXT_MODEL_OUTPUT_LIMIT);
static_assert(ErrorOf(TextGenerationErrorCode::kOutputBackpressure) ==
              GUFO_TEXT_MODEL_OUTPUT_BACKPRESSURE);
static_assert(ErrorOf(TextGenerationErrorCode::kSchedulerStopping) ==
              GUFO_TEXT_MODEL_SCHEDULER_STOPPING);
static_assert(ErrorOf(TextGenerationErrorCode::kToolChoiceUnsatisfied) ==
              GUFO_TEXT_MODEL_TOOL_CHOICE_UNSATISFIED);
static_assert(ErrorOf(TextGenerationErrorCode::kInsufficientMemory) ==
              GUFO_TEXT_MODEL_INSUFFICIENT_MEMORY);
static_assert(ErrorOf(TextGenerationErrorCode::kDeviceLost) ==
              GUFO_TEXT_MODEL_DEVICE_LOST);
static_assert(ErrorOf(TextGenerationErrorCode::kInsufficientMemoryPermanent) ==
              GUFO_TEXT_MODEL_INSUFFICIENT_MEMORY_PERMANENT);
static_assert(ErrorOf(TextGenerationErrorCode::kMemoryPressure) ==
              GUFO_TEXT_MODEL_MEMORY_PRESSURE);

bool Send(const GufoTextModelOut* out, const GufoTextModelFailure& failure) {
  out->failed(out->out, &failure);
  return false;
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

bool Served(void* context, const GufoModelRecord** record,
            const GufoTextModelOut* out) noexcept {
  return WithModel(context, out, [&](const auto& state) {
    *record = state->record->Share();
    return true;
  });
}

bool Ready(void* context) noexcept {
  const auto state = static_cast<const TextModelHost*>(context)->Snapshot();
  if (state == nullptr)
    return false;
#if defined(GUFO_HAS_TP2)
  // A TP2 rank 0 whose pair broke fails every request. Without its reason,
  // assume the worst.
  try {
    return state->TpFailure().empty();
  } catch (...) {
    return false;
  }
#else
  return true;
#endif
}

bool SharedState(void* context, GufoTextModelSharedState* shared) noexcept {
  const auto state = static_cast<const TextModelHost*>(context)->Snapshot();
  if (state == nullptr || state->pool == nullptr ||
      !state->pool->shared_state())
    return false;
  const auto& ledger = mem::StateLedger::Process();
  *shared = {
      .max_prompt_tokens = state->pool->MaxPromptTokens(),
      .shared_bytes = ledger.PromiseCap(),
      .charged_bytes = ledger.ChargedBytes(),
      .reclaimable_bytes = state->pool->ReclaimableStateBytes(),
  };
  return true;
}

bool HostShortfall(void* context, std::size_t* bytes) noexcept {
  const auto state = static_cast<const TextModelHost*>(context)->Snapshot();
  if (state == nullptr || state->pool == nullptr)
    return false;
  const auto shortfall = state->pool->AdmissionShortfall();
  if (!shortfall)
    return false;
  *bytes = *shortfall;
  return true;
}

bool ListLora(void* context,
              void (*adapter)(void* out, const GufoTextModelAdapter* adapter),
              const GufoTextModelOut* out) noexcept {
  return WithModel(context, out, [&](const auto& state) {
    if (!state->registry)
      return true;
    for (const auto& entry : state->registry->List()) {
      const GufoTextModelAdapter listing{
          .id = entry.id,
          .path = Slice(entry.path),
          .scale = entry.scale,
          .task_name = Slice(entry.task_name),
          .prompt_prefix = Slice(entry.prompt_prefix),
          .steering = Slice(Steering(entry.kind)),
      };
      adapter(out->out, &listing);
    }
    return true;
  });
}

bool ReplaceLora(void* context, const GufoTextModelLora* lora,
                 std::size_t count, const GufoTextModelOut* out) noexcept {
  return WithModel(context, out, [&](const auto& state) {
    const auto entries = AdaptersOf(lora, count);
    if (state->registry)
      state->registry->Replace(entries);
    else if (!entries.empty())
      throw std::invalid_argument("lora entry 0: no registered adapters");
    return true;
  });
}

}  // namespace

bool Fail(const GufoTextModelOut* out, GufoTextModelFailureKind kind,
          std::string_view message) noexcept {
  GufoTextModelFailure failure{};
  failure.kind = kind;
  failure.message = Slice(message);
  return Send(out, failure);
}

bool Reject(const GufoTextModelOut* out, int status, std::string_view message,
            std::string_view code) noexcept {
  GufoTextModelFailure failure{};
  failure.kind = GUFO_TEXT_MODEL_REJECTED;
  failure.message = Slice(message);
  failure.status = status;
  failure.code = Slice(code);
  return Send(out, failure);
}

bool Fail(const GufoTextModelOut* out,
          const std::exception_ptr& error) noexcept {
  try {
    std::rethrow_exception(error);
  } catch (const TextGenerationError& thrown) {
    GufoTextModelFailure failure{};
    failure.kind = GUFO_TEXT_MODEL_GENERATION;
    failure.message = Slice(thrown.what());
    failure.error = ErrorOf(thrown.code());
    failure.has_required_bytes = thrown.required_bytes().has_value();
    failure.has_remaining_bytes = thrown.remaining_bytes().has_value();
    failure.required_bytes = thrown.required_bytes().value_or(0);
    failure.remaining_bytes = thrown.remaining_bytes().value_or(0);
    return Send(out, failure);
  } catch (const core::PromptTooLong& thrown) {
    GufoTextModelFailure failure{};
    failure.kind = GUFO_TEXT_MODEL_TOO_LONG;
    failure.message = Slice(thrown.what());
    failure.has_sizes = true;
    failure.prompt_tokens = thrown.tokens();
    failure.max_prompt_tokens = thrown.maximum();
    return Send(out, failure);
  } catch (const std::length_error& thrown) {
    return Fail(out, GUFO_TEXT_MODEL_TOO_LONG, thrown.what());
  } catch (const std::invalid_argument& thrown) {
    return Fail(out, GUFO_TEXT_MODEL_INVALID, thrown.what());
  } catch (const std::exception& thrown) {
    return Fail(out, GUFO_TEXT_MODEL_THREW, thrown.what());
  } catch (...) {
    return Fail(out, GUFO_TEXT_MODEL_UNKNOWN);
  }
}

std::vector<ext::TextLoraScale> AdaptersOf(const GufoTextModelLora* lora,
                                           std::size_t count) {
  std::vector<ext::TextLoraScale> entries;
  entries.reserve(count);
  for (const auto& [id, scale] : std::span(lora, count))
    entries.push_back({.id = id, .scale = scale});
  return entries;
}

GufoTextModel ModelCalls(const TextModelHost& host, bool paired) {
  GufoTextModel calls{};
  // The callbacks take a pointer without const; they only read the host.
  calls.context = const_cast<TextModelHost*>(&host);
  calls.served = Served;
  calls.ready = Ready;
  calls.shared_state = SharedState;
  calls.host_shortfall = HostShortfall;
  calls.list_lora = ListLora;
  calls.replace_lora = ReplaceLora;
  AddPromptCalls(calls);
  AddLaneCalls(calls);
  if (paired)
    AddTpCalls(calls);
  return calls;
}

}  // namespace gufo::server::detail
