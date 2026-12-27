#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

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

bool Model::CanPack() const {
  return executor_->CanPack();
}

std::size_t Model::VisionStateBytes(std::uint32_t context) const noexcept {
  return vision_
             ? std::size_t{context} * (config().hidden_size * sizeof(float) +
                                       3 * sizeof(std::int32_t)) +
                   64
             : 0;
}

bool Session::EncodePack(std::span<EncodeItem> items, std::string* error_msg) {
  const auto fail = [&](const char* message) {
    if (error_msg)
      *error_msg = message;
    return false;
  };
  if (items.empty() || items.size() > rocm::Executor::kMaxPackItems)
    return fail("a pack holds one to eight prompts");
  const auto* first = items.front().session;
  if (first == nullptr || !first->model_->CanPack())
    return fail("this model cannot pack prompts");
  // Nothing is reset before every prompt is accepted.
  std::size_t rows = 0;
  for (const auto& item : items) {
    const auto* session = item.session;
    if (session == nullptr || session->model_ != first->model_ ||
        session->continuation_hooks_ || session->MtpEnabled() ||
        session->D2Enabled())
      return fail("a pack needs autoregressive sessions of one model");
    if (std::ranges::count(items, session, &EncodeItem::session) != 1)
      return fail("a session can hold one packed prompt");
    if (item.sink == nullptr || !*item.sink || item.prompt.empty())
      return fail("hidden states need a prompt and a sink");
    if (item.prompt.size() > session->ContextSize())
      return fail("prompt exceeds the session context");
    rows += item.prompt.size();
  }
  rocm::Executor& exec = *first->model_->executor_;
  if (rows > exec.narrow_batch())
    return fail("the packed prompts exceed one batch");
  std::vector<rocm::Executor::PackItem> pack;
  for (const auto& item : items) {
    auto& session = *item.session;
    session.Reset();
    session.valid_ = false;  // as in Encode
    if (exec.DynamicYarn() &&
        !exec.SetYarnFactor(*session.session_,
                            exec.YarnLevelFor(item.prompt.size()), error_msg))
      return false;
    pack.push_back({session.session_.get(), item.prompt, item.sink});
  }
  const bool done = exec.ForwardPack(pack, error_msg);
  for (std::size_t i = 0; i < items.size(); ++i)
    items[i].error = std::move(pack[i].error);
  return done;
}

}  // namespace gufo::models::qwen4exp
