#ifndef GUFO_SERVER_TEXT_MODEL_CALLS_HPP_
#define GUFO_SERVER_TEXT_MODEL_CALLS_HPP_

// The callbacks of GufoTextModel, by topic: text_model_calls.cpp has the
// model's facts, text_model_prompts.cpp the prompts, text_model_lanes.cpp the
// requests and text_model_tp.cpp a TP2 pair.
#include <gufo/text_model.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/runtime/logging/trace.hpp"
#include "src/serving/text/chat_request.hpp"
#include "src/serving/text/model/cpp/text_model_state.hpp"
#include "src/serving/text/sampling_request.hpp"
#include "src/serving/text/scheduler/cpp/scheduler_host.hpp"

namespace gufo::server::detail {

/// Every callback, with `host` as the context. `paired`: with a TP2 pair's.
[[nodiscard]] GufoTextModel ModelCalls(const TextModelHost& host, bool paired);
void AddPromptCalls(GufoTextModel& calls);
void AddLaneCalls(GufoTextModel& calls);
/// Nothing in a build without TP2.
void AddTpCalls(GufoTextModel& calls);

[[nodiscard]] std::unique_ptr<GufoTextModelChat> MakeChat(
    std::shared_ptr<const TextModelState> model, DecodedChatRequest request,
    bool places_logprobs, GufoTextModelChatFacts* facts);

/// The sampling of a request that sets `options` over the server's defaults.
[[nodiscard]] std::optional<SamplingRequestError> ReadSampling(
    const TextModelState& state, const GufoChatSampling& options,
    sampling::SamplingConfig* output);

[[nodiscard]] std::vector<ext::TextLoraScale> AdaptersOf(
    const GufoTextModelLora* lora, std::size_t count);

/// What rank 1 rebuilds a constrained chat's constraint from; null without a
/// pair.
[[nodiscard]] std::shared_ptr<const TpConstraintSource> TpConstraintOf(
    const TextModelState& state, const ChatRequest& request,
    const sampling::SamplingConfig& sampling, InitialOutputState initial);

inline GufoTextModelBytes Slice(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

inline std::string_view Text(GufoTextModelBytes bytes) {
  return bytes.len == 0
             ? std::string_view{}
             : std::string_view(reinterpret_cast<const char*>(bytes.data),
                                bytes.len);
}

/// The trace scope of a caller's request.
class CallerScope {
public:
  explicit CallerScope(const GufoTextModelCaller* caller)
      : scope_(Text(caller->request_id)) {}

private:
  const Trace::RequestScope scope_;
};

inline SchedulerLane& LaneOf(void* lane) {
  return *static_cast<SchedulerLane*>(lane);
}

/// Each reports one failure and returns false.
bool Fail(const GufoTextModelOut* out,
          const std::exception_ptr& error) noexcept;
bool Fail(const GufoTextModelOut* out, GufoTextModelFailureKind kind,
          std::string_view message = {}) noexcept;
bool Reject(const GufoTextModelOut* out, int status, std::string_view message,
            std::string_view code) noexcept;

/// Runs a callback's `call`, which returns whether it succeeded, having
/// reported the failure itself if not, and reports what it throws.
template<class F>
bool Guard(const GufoTextModelOut* out, const F& call) noexcept {
  std::exception_ptr error;
  try {
    return call();
  } catch (...) {
    error = std::current_exception();
  }
  return Fail(out, error);
}

/// Guard for a call that needs the loaded model.
template<class F>
bool WithModel(void* context, const GufoTextModelOut* out,
               const F& call) noexcept {
  return Guard(out, [&] {
    const auto state = static_cast<const TextModelHost*>(context)->Snapshot();
    if (state == nullptr || state->pool == nullptr)
      return Fail(out, GUFO_TEXT_MODEL_MISSING);
    return call(state);
  });
}

}  // namespace gufo::server::detail

#endif  // GUFO_SERVER_TEXT_MODEL_CALLS_HPP_
