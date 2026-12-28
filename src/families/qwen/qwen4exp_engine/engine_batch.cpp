// Batched decode and evaluation across sessions: one shared pass, with each
// member's failure kept to that member where the pass did not touch it.

#include <array>
#include <cstdint>
#include <exception>
#include <gufo/ext/experimental/device_lora.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/qwen4exp_continuation_hooks.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/runtime/distributed/tp_communicator.hpp"

namespace gufo::models::qwen4exp {
namespace {

// A layer hook can interrupt prefill with a full adapted verification pass.
// Fail at build time rather than advertise widths the executor cannot hold.
constexpr auto kBatchVerifyRows = kMaxDecodeSessions * (1 + kMaxMtpDraftTokens);
static_assert(kMaxDecodeSessions <= rocm::Executor::kAttentionBatchSessions);
static_assert(kBatchVerifyRows <= rocm::Executor::kAttentionBatchRows);
static_assert(kBatchVerifyRows <= rocm::Executor::kHookParkedRows);
static_assert(kBatchVerifyRows <=
              rocm::Executor::kPackedLoraFloats / hip::kLowRankMaxRank);

void AssignError(std::string* error_msg, std::string_view message) {
  if (error_msg != nullptr)
    *error_msg = message;
}

}  // namespace

template<class Request>
bool Session::RunIsolatedBatch(std::span<const Request> requests,
                               std::string* error_msg,
                               const std::optional<std::uint32_t>* plan) {
  if (requests.empty() || requests.size() > kMaxDecodeSessions) {
    AssignError(error_msg, "batch must contain 1..16 sessions");
    return false;
  }
  // Check before hooks or mutation: DFlash2's proposal arrays are smaller.
  for (const auto& r : requests) {
    if (r.session && requests.size() > r.session->model_->MaxBatchWidth()) {
      AssignError(error_msg, "batch exceeds the model's session limit");
      return false;
    }
  }
  std::array<BatchOutcome, kMaxDecodeSessions> outcomes{};
  std::array<std::uint64_t, kMaxDecodeSessions> epochs{};
  std::array<sampling::SamplerState::DrawState, kMaxDecodeSessions> draws{};
  std::array<speculative::PromptLookup<>::State, kMaxDecodeSessions>
      lookup_states{};
  std::vector<Request> active;
  active.reserve(requests.size());
  rocm::Executor::LoraBatch lora;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = outcomes[i];
    if (r.session)
      epochs[i] = r.session->session_->MutationEpoch();
    bool valid = r.session && r.session->valid_;
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      valid = valid && r.sampler && r.result && r.max_tokens > 0 &&
              !r.session->tokens_.empty();
    } else {
      valid = valid && r.token >= 0 &&
              static_cast<std::uint32_t>(r.token) <
                  r.session->model_->VocabSize() &&
              r.session->Position() < r.session->ContextSize();
    }
    for (std::size_t j = 0; j < requests.size(); ++j) {
      if (i == j)
        continue;
      valid = valid && r.session != requests[j].session;
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        valid = valid && r.sampler != requests[j].sampler &&
                r.result != requests[j].result;
    }
    auto candidate = lora;
    if (valid && ((!active.empty() &&
                   r.session->model_ != active.front().session->model_) ||
                  !candidate.Include(*r.session->session_)))
      valid = false;
    if (!valid) {
      outcome.error = "invalid or non-independent batch request";
      continue;
    }
    try {
      if (r.session->continuation_hooks_)
        r.session->continuation_hooks_->BeforeExecution();
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
      outcome.exception = std::current_exception();
      continue;
    }
    if (!r.session->session_->CheckCancellation(&outcome.error))
      continue;
    lora = candidate;
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      draws[i] = r.sampler->SaveDrawState();
      lookup_states[i] = r.session->lookup_.Save();
    }
    auto copy = r;
    copy.outcome = &outcome;
    active.push_back(copy);
  }
  std::string shared_error;
  std::exception_ptr shared_exception;
  // Under TP the peer runs every member this rank was given: a member
  // dropped here (a failed hook, cancellation, an invalid request) changes
  // this rank's batch shape. Abort the pair so the peer fails at once
  // instead of waiting out its exchange timeout, and run nothing.
  const auto tp = requests.front().session == nullptr
                      ? nullptr
                      : requests.front().session->model_->TpCommunicator();
  if (tp != nullptr && active.size() != requests.size()) {
    shared_error = "a batch member failed on this rank before the batch ran";
    for (const auto& outcome : outcomes)
      if (!outcome.error.empty()) {
        shared_error += ": " + outcome.error;
        break;
      }
    tp->Abort(shared_error);
    active.clear();
  }
  try {
    if (!active.empty()) {
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        (void)DecodeBatchImpl(active, plan, &shared_error);
      else
        (void)EvaluateBatchImpl(active, &shared_error);
    }
  } catch (const std::exception& exception) {
    shared_error = exception.what();
    shared_exception = std::current_exception();
  }
  bool success = true;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = outcomes[i];
    if (!outcome.completed && outcome.error.empty()) {
      auto& session = *r.session;
      if (session.session_->Cancelled()) {
        outcome.error = "generation cancelled";
      } else if (session.session_->MutationEpoch() == epochs[i]) {
        // A preparation/batch-allocation failure did not touch this peer.
        // Retry it independently, without changing its cached frontier.
        session.valid_ = true;
        if constexpr (std::is_same_v<Request, DecodeRequest>) {
          r.sampler->RestoreDrawState(draws[i]);
          session.lookup_.Restore(lookup_states[i]);
        }
        // Under TP the peer rank ran this member in the batch: alone here,
        // its exchanges would not match the peer's.
        if (const auto communicator = session.model_->TpCommunicator()) {
          outcome.error =
              "batch execution failed; under tensor parallelism "
              "an untouched member is not retried alone";
          if (!shared_error.empty())
            outcome.error += ": " + shared_error;
          // The peer may still wait in an exchange this rank never started.
          communicator->Abort(outcome.error);
        } else {
          try {
            if constexpr (std::is_same_v<Request, DecodeRequest>)
              outcome.completed = session.DecodeStep(
                  r.max_tokens, *r.sampler, r.result, &outcome.error,
                  r.stop_at_eos, 1, r.drafts);
            else
              outcome.completed = session.Evaluate(r.token, &outcome.error);
          } catch (const std::exception& exception) {
            outcome.error = exception.what();
            outcome.exception = std::current_exception();
          }
        }
      } else {
        outcome.error =
            shared_error.empty() ? "batch execution failed" : shared_error;
        outcome.exception = shared_exception;
      }
    }
    if (!outcome.completed) {
      if (outcome.error.empty())
        outcome.error = "batch request failed";
      if (r.session && r.session->session_->MutationEpoch() != epochs[i])
        r.session->valid_ = false;
      if (success)
        AssignError(error_msg, outcome.error);
      success = false;
    } else {
      r.session->valid_ = true;
    }
    if (r.outcome)
      *r.outcome = std::move(outcome);
  }
  return success;
}

bool Session::DecodeBatch(std::span<const DecodeRequest> requests,
                          std::string* error_msg) {
  if (!requests.empty())
    requests.front().session->model_->ReleaseWidePasses();
  return RunIsolatedBatch(requests, error_msg);
}

bool Session::DecodeBatchPlanned(std::span<const DecodeRequest> requests,
                                 std::optional<std::uint32_t> plan,
                                 std::string* error_msg) {
  if (!requests.empty())
    requests.front().session->model_->ReleaseWidePasses();
  return RunIsolatedBatch(requests, error_msg, &plan);
}

bool Session::EvaluateBatch(std::span<const AdvanceRequest> requests,
                            std::string* error_msg) {
  if (!requests.empty())
    requests.front().session->model_->ReleaseWidePasses();
  return RunIsolatedBatch(requests, error_msg);
}

}  // namespace gufo::models::qwen4exp
