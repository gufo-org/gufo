#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"

namespace gufo::models::qwen4exp {

bool Session::Encode(std::span<const std::int32_t> prompt,
                     const HiddenSink& sink, std::string* error_msg) {
  const auto fail = [&](const char* message) {
    if (error_msg)
      *error_msg = message;
    return false;
  };
  if (continuation_hooks_ || MtpEnabled() || D2Enabled() ||
      model_->TpCommunicator() != nullptr)
    return fail("hidden states need an autoregressive session on one host");
  if (!sink || prompt.empty())
    return fail("hidden states need a prompt and a sink");
  if (prompt.size() > ContextSize())
    return fail("prompt exceeds the session context");
  Reset();
  valid_ = false;  // no logits follow, so the next Sync starts over
  rocm::Executor& exec = *model_->executor_;
  // The passes Feed takes for the same prompt.
  if (prompt.size() > exec.narrow_batch())
    (void)exec.AcquireWidePasses(prompt.size());
  const std::size_t ratio =
      std::max<std::uint32_t>(1, model_->config().compress_ratio);
  const auto chunk = [&](std::size_t from) {
    const auto rest = prompt.subspan(from);
    if (rest.size() <= exec.pass_rows())
      return rest;
    const auto n = std::min<std::size_t>(model_->PassChunk(), rest.size());
    const auto tail = (from + n) % ratio;
    return rest.first(n > tail ? n - tail : n);
  };
  for (std::size_t done = 0; done < prompt.size();) {
    const auto rows = chunk(done);
    const auto end = done + rows.size();
    if (exec.DynamicYarn() &&
        !exec.SetYarnFactor(*session_, exec.YarnLevelFor(end), error_msg))
      return false;
    if (!exec.Forward(
            *session_, rows, 0, nullptr, rocm::Executor::ForwardMode::kPrefill,
            error_msg, {},
            end < prompt.size() ? chunk(end) : std::span<const std::int32_t>{},
            nullptr, &sink))
      return false;
    done = end;
  }
  return true;
}

}  // namespace gufo::models::qwen4exp
