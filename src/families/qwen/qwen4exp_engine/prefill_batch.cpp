#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/engine_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"

namespace gufo::models::qwen4exp {

bool Session::BatchPrefillEligible() const noexcept {
  return !D2Enabled() && !model_->executor_->prompt_layer_hook() &&
         (valid_ || tokens_.empty());
}

std::size_t Session::BatchPrefillRows(std::size_t remaining,
                                      std::size_t capacity) const {
  if (remaining == 0 || capacity == 0)
    return 0;
  std::size_t n = std::min(capacity, remaining);
  const std::size_t ratio =
      std::max<std::uint32_t>(1, model_->config().compress_ratio);
  // A following pass starts on a selection block (WmmaCausalAttention).
  if (n < remaining) {
    const std::size_t end = tokens_.size() + n;
    if (end % ratio != 0 && n > end % ratio)
      n -= end % ratio;
  }
  return n;
}

bool Session::BeginBatchPrefill(std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  lookup_.BeginRequest();
  copy_rows_ = 0;
  copy_streak_ = 0;
  copy_trust_ = 1.0F;
  ResetSampledDraftPolicy();
  if (!valid_)
    Reset();
  if (session_->position() != tokens_.size()) {
    AssignError(error_msg,
                "batched prefill frontier does not match the session");
    return false;
  }
  return true;
}

void Session::EndBatchPrefill(std::span<const std::int32_t> rows) {
  const std::size_t kept =
      std::min<std::size_t>(rows.size(), model_->executor_->max_speculative());
  hidden_base_ =
      static_cast<std::uint32_t>(tokens_.size() + rows.size() - kept);
  tokens_.insert(tokens_.end(), rows.begin(), rows.end());
  valid_ = true;
}

bool Session::PrefillBatch(std::span<PrefillShare> shares,
                           std::string* error_msg, bool* started) {
  constexpr std::size_t kMaxShares = 8;
  if (started != nullptr)
    *started = false;
  if (shares.empty() || shares.size() > kMaxShares) {
    AssignError(error_msg, "a shared prefill pass takes 1..8 sessions");
    return false;
  }
  Model* model = nullptr;
  std::size_t capacity = 0;
  for (auto& share : shares) {
    Session* session = share.session;
    if (session == nullptr) {
      AssignError(error_msg, "shared prefill has a null session");
      return false;
    }
    if (model == nullptr) {
      model = session->model_.get();
      // The widest pass the executor can take; a batch that needs more than
      // the narrow one maps the wide scratch below.
      capacity = model->executor_->max_batch();
    } else if (session->model_.get() != model) {
      AssignError(error_msg, "shared prefill spans two models");
      return false;
    }
    if (share.pending.empty()) {
      AssignError(error_msg, "shared prefill share has no rows or logits");
      return false;
    }
    if (!session->BatchPrefillEligible()) {
      AssignError(error_msg, "session cannot join a shared prefill pass");
      return false;
    }
  }
  // Size every share before feeding anything: a pass that does not fit
  // leaves all the sessions where they were.
  std::size_t rows = 0;
  for (auto& share : shares) {
    const std::size_t left = capacity - std::min(rows, capacity);
    const std::size_t n =
        share.session->BatchPrefillRows(share.pending.size(), left);
    if (n == 0) {
      AssignError(error_msg, "shared prefill exceeds the pass width");
      return false;
    }
    // A share narrower than one vector batch would take the pass's fused
    // routes where a serial pass of that width takes the vector ones: the
    // rows differ from the same rows prefilled alone. Such a share prefills
    // on its own, exactly as the caller's serial retry does.
    if (n < rocm::kMinSharedPrefillRows) {
      AssignError(error_msg, "shared prefill share " +
                                 std::to_string(&share - shares.data()) +
                                 " is narrower than one vector pass");
      return false;
    }
    share.consumed = n;
    rows += n;
  }
  if (rows > model->executor_->narrow_batch())
    (void)model->executor_->AcquireWidePasses(rows);
  if (rows > model->executor_->pass_rows()) {
    AssignError(error_msg, "shared prefill exceeds the pass width");
    return false;
  }
  rocm::Executor& exec = *model->executor_;
  std::vector<rocm::Executor::PrefillItem> items;
  items.reserve(shares.size());
  for (auto& share : shares)
    items.push_back({share.session->session_.get(),
                     share.pending.first(share.consumed),
                     share.session->logits_.data()});
  // Back the state every share will write before the pass becomes
  // unrepeatable: a share that does not fit here fed nothing, and the caller
  // retries the same shares one at a time.
  if (!exec.ReservePrefillBatch(items, error_msg))
    return false;
  // Everything above left the sessions alone; from here a failure can have
  // reset or reshaped them, so the pass is no longer safe to retry serially.
  if (started != nullptr)
    *started = true;
  for (auto& share : shares) {
    Session& session = *share.session;
    if (!session.BeginBatchPrefill(error_msg))
      return false;
    // As in Sync, the context stays invalid until the rows join it: a failure
    // below can leave its recurrent state and draft block partly advanced.
    session.valid_ = false;
    if (exec.DynamicYarn() &&
        !exec.SetYarnFactor(
            *session.session_,
            exec.YarnLevelFor(session.tokens_.size() + share.consumed),
            error_msg))
      return false;
    // The draft block trails the trunk by one token: before this pass
    // consumes the share's first token, it replays the drafts that token
    // makes known, as the serial pass does.
    if (session.MtpEnabled() && !session.tokens_.empty() &&
        !session.DraftCatchUp(share.pending[0], false, error_msg))
      return false;
  }
  if (!exec.ForwardPrefillBatch(items, error_msg))
    return false;
  for (auto& share : shares) {
    Session& session = *share.session;
    session.EndBatchPrefill(share.pending.first(share.consumed));
    // The session keeps its last row, as Sync leaves it: the following
    // DecodeStep samples its anchor from it.
    if (share.logits != nullptr)
      std::copy(session.logits_.begin(), session.logits_.end(), share.logits);
  }
  return true;
}

}  // namespace gufo::models::qwen4exp
