#ifndef GUFO_TESTS_SUPPORT_TEXT_TEXT_BRIDGE_HPP_
#define GUFO_TESTS_SUPPORT_TEXT_TEXT_BRIDGE_HPP_

// TEST-ONLY, never linked into the product: what the C++ test classes of this
// directory and the C exports of gufo/text_backend_testing.h exchange.
#include <gufo/text_backend_testing.h>

#include <cstdint>
#include <exception>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "tests/support/text/text_generation_backend.hpp"

namespace gufo::server::testing {

inline GufoTextModelBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}
inline std::string_view View(GufoTextModelBytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

/// Tells `out` how the exception being handled ends a call; returns false.
bool FailCurrent(const GufoTextModelOut* out) noexcept;

/// Runs a callback of the C interface, whose failures `out` gets.
template<class F>
bool Guarded(const GufoTextModelOut* out, const F& call) noexcept {
  try {
    call();
    return true;
  } catch (...) {
    return FailCurrent(out);
  }
}

/// Refuses a call as one the model cannot do; returns false.
bool FailMissing(const GufoTextModelOut* out) noexcept;

/// What a call into Rust gives.
class Received {
public:
  Received();
  Received(const Received&) = delete;
  Received& operator=(const Received&) = delete;

  [[nodiscard]] const GufoTextModelOut* out() const { return &out_; }
  [[nodiscard]] bool missing() const { return missing_; }
  /// Throws the C++ exception the failure stands for.
  void Check() const;

  std::string text;
  std::vector<std::uint32_t> tokens;

private:
  GufoTextModelOut out_;
  std::exception_ptr failure_;
  bool missing_{false};
};

/// A caller's cancellation check for C. The holder must outlive the call that
/// takes it; a lane keeps its own reference.
class SharedCancel {
public:
  explicit SharedCancel(TextGenerationBackend::CancellationCheck check);
  ~SharedCancel();
  SharedCancel(const SharedCancel&) = delete;
  SharedCancel& operator=(const SharedCancel&) = delete;
  [[nodiscard]] GufoTextModelCancel get() const { return cancel_; }

private:
  GufoTextModelCancel cancel_{};
};

/// The reverse: a check that keeps its own reference.
TextGenerationBackend::CancellationCheck CancellationOf(
    const GufoTextModelCancel& cancel);

/// A result as C sees it; `result` outlives the view.
class GeneratedView {
public:
  explicit GeneratedView(const TextGenerationBackend::Result& result);
  GeneratedView(const GeneratedView&) = delete;
  GeneratedView& operator=(const GeneratedView&) = delete;
  [[nodiscard]] const GufoTestTextGenerated* get() const { return &view_; }

private:
  GufoTestTextGenerated view_{};
  std::vector<std::vector<GufoTextModelLogprob>> rows_;
  std::vector<GufoTextModelLogprobs> logprobs_;
  std::string component_json_;
};

/// The result Rust reports, without the whole `component_cache`.
TextGenerationBackend::Result ResultOf(const GufoTestTextGenerated& generated);

DecodedLogprobs LogprobsOf(const GufoTextModelLogprobs& logprobs);

/// Token probabilities as C names them, valid while `row` and `token` live.
GufoTextModelLogprobs LogprobsView(const DecodedLogprobs& token,
                                   std::vector<GufoTextModelLogprob>* row);

/// A request that a Rust backend runs.
class RustRequest {
public:
  explicit RustRequest(GufoTestTextRequest* request) : request_(request) {}
  ~RustRequest() { gufo_test_text_free(request_); }
  RustRequest(const RustRequest&) = delete;
  RustRequest& operator=(const RustRequest&) = delete;

  /// Runs the request to its end. A callback's exception cancels it and is
  /// thrown when it ended.
  TextGenerationBackend::Result Wait(
      const TextGenerationBackend::TokenCallback& on_token,
      const TextGenerationBackend::ProgressCallback& on_progress,
      const TextGenerationBackend::StartCallback& on_start);
  void Cancel() const noexcept { gufo_test_text_cancel(request_); }
  [[nodiscard]] std::uint64_t id() const { return gufo_test_text_id(request_); }
  [[nodiscard]] std::uint32_t phase() const {
    return gufo_test_text_phase(request_);
  }

private:
  GufoTestTextRequest* request_;
};

/// The sessions, budget and counters of a Rust backend.
std::vector<GufoSchedulerSession> SessionsOf(const GufoTextBackend* backend);
TextGenerationBackend::SessionState SessionStateOf(
    const GufoSchedulerSession& session, bool speculative);
/// The state the sessions of `model` share, with the counters of `backend`.
std::optional<TextGenerationBackend::SharedState> SharedStateOf(
    const GufoTextModel& model, const GufoTextBackend* backend);

/// A GufoTestTextGeneratedFn that fills a Result.
void KeepResult(void* result, const GufoTestTextGenerated* generated);

}  // namespace gufo::server::testing

#endif  // GUFO_TESTS_SUPPORT_TEXT_TEXT_BRIDGE_HPP_
