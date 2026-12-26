#include "src/models/qwen/runner.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/component_cache_resources.hpp"
#include "gufo/ext/experimental/admission_query.hpp"
#include "gufo/ext/experimental/state_memory.hpp"
#include "gufo/ext/families/qwen/control_tokens/control_tokens.hpp"
#include "gufo/ext/families/qwen/text/chat_template.hpp"
#include "gufo/ext/families/qwen/text/tokenizer.hpp"
#include "gufo/ext/families/qwen/vision/encoder.hpp"
#include "gufo/ext/families/qwen/vision/image_cache.hpp"
#include "gufo/ext/families/qwen/vision/prompt.hpp"
#include "gufo/ext/gguf_identity.hpp"
#include "gufo/ext/host_budget.hpp"
#include "gufo/ext/sha256.hpp"
#include "gufo/ext/speculative_verifier.hpp"
#include "src/families/qwen/config/qwen_config.hpp"
#include "src/families/qwen/hip_common/attention_policy.hpp"
#include "src/families/qwen/hip_common/execution_policy.hpp"
#include "src/models/qwen/continuation_adapter.hpp"
#include "src/models/qwen/continuation_identity.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/qwen_speculative_verifier.hpp"
#include "src/models/qwen/prefill_groups.hpp"
#include "src/models/qwen/probe.hpp"

namespace gufo::models::qwen {
namespace {

using namespace gufo::ext;

constexpr std::size_t kQwenMaxResumeTokens = 9;
// A step that keeps more rows than an ordinary verification (a wide copy)
// leaves the draft caught up and cannot rewind (FinishSpeculativeDecode).
static_assert(kQwenMaxResumeTokens ==
              hip::QwenDFlashGpuDraftBackend::kMaxPendingRows + 1);

[[nodiscard]] inline hip::ComponentCacheHooks HipComponentCacheHooks() {
  return {[] { return ext::HostSnapshotCeilingBytes(); },
          [](std::string_view) {}, [](std::string_view) {}};
}

std::size_t ExtraReplayBytes(const core::ModelConfig& config,
                             std::uint32_t rows) {
  const auto ring = std::bit_ceil(std::size_t{rows});
  if (ring <= hip::kSsmReplayCapacity)
    return 0;
  return hip::QwenGpuArena::SsmReplayLogBytes(config, ring) -
         hip::QwenGpuArena::SsmReplayLogBytes(config, hip::kSsmReplayCapacity);
}

template<typename State, typename Tokens>
bool EndsTurn(const State& state, const Tokens& tokens, int token) {
  return state.stop_at_eos() && tokens.IsStopToken(token);
}

struct QwenImageContext final : TextPromptContext {
  explicit QwenImageContext(
      std::shared_ptr<const models::qwen::vision::Prompt> image_prompt)
      : prompt(std::move(image_prompt)) {
    cache_identity = prompt->cache_identity;
    for (const auto& image : prompt->images) {
      const auto identity = prompt->IdentityForPrefix(image.grid.offset);
      cache_prefixes.push_back(
          {image.grid.offset, {identity.begin(), identity.end()}});
    }
  }
  [[nodiscard]] std::shared_ptr<const TextPromptContext> Realigned(
      std::span<const TextRunnerToken> tokens, std::size_t common,
      std::size_t seam, std::size_t aligned_seam) const override {
    auto moved = models::qwen::vision::Realign(*prompt, tokens, common, seam,
                                               aligned_seam);
    if (!moved)
      return nullptr;
    return std::make_shared<QwenImageContext>(
        std::make_shared<const models::qwen::vision::Prompt>(
            std::move(*moved)));
  }
  std::shared_ptr<const models::qwen::vision::Prompt> prompt;
};

tokenization::ChatTemplateOptions QwenChatOptions(const ChatRequest& request,
                                                  std::uint32_t max_context) {
  auto options = tokenization::ResolveQwenChatOptions(request.reasoning,
                                                      request.add_vision_id);
  // gufo #285: the rendered prompt may be as long as the context can hold.
  options.max_output_bytes =
      tokenization::RenderedPromptBoundBytes(max_context);
  return options;
}

// The text before tokenization. An image renders as its one placeholder, not
// the visual tokens Prepare expands it into. Template errors are request
// errors, as in Prepare.
std::optional<std::string> RenderQwenPrompt(const ChatRequest& request,
                                            std::uint32_t max_context) {
  std::string error;
  auto rendered = tokenization::QwenChatTemplate::Render(
      request.messages,
      request.tool_choice == ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools},
      QwenChatOptions(request, max_context), &error);
  if (!rendered)
    throw std::invalid_argument(error);
  return rendered;
}

std::optional<std::size_t> CountQwenPromptTokens(
    const ChatRequest& request, const tokenization::QwenTokenizer& tokenizer,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    std::uint32_t max_context, models::qwen::vision::ImageCache& image_cache) {
  const auto options = QwenChatOptions(request, max_context);
  const auto tools =
      request.tool_choice == ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools};
  if (std::ranges::none_of(request.messages,
                           [](const auto& m) { return !m.images.empty(); })) {
    const auto tokens = tokenization::QwenChatTemplate::RenderAndTokenize(
        tokenizer, request.messages, tools, options);
    if (!tokens)
      return std::nullopt;
    return tokens->size();
  }
  return models::qwen::vision::Prepare(
             tokenizer, request.messages, tools, options,
             encoder ? encoder->identity() : std::string_view{},
             std::numeric_limits<std::int32_t>::max(),
             request.cache_prompt ? &image_cache : nullptr)
      .tokens.size();
}

TextPreparedPrompt PrepareQwenPrompt(
    const ChatRequest& request, const tokenization::QwenTokenizer& tokenizer,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    std::uint32_t max_context, models::qwen::vision::ImageCache& image_cache) {
  const bool has_images = std::ranges::any_of(
      request.messages, [](const auto& m) { return !m.images.empty(); });
  const auto options = QwenChatOptions(request, max_context);
  auto prompt = std::make_shared<models::qwen::vision::Prompt>(
      models::qwen::vision::Prepare(
          tokenizer, request.messages,
          request.tool_choice == ChatRequest::ToolChoice::kNone
              ? std::span<const tokenization::ChatTool>{}
              : std::span<const tokenization::ChatTool>{request.tools},
          options,
          encoder && has_images ? encoder->identity() : std::string_view{},
          max_context, request.cache_prompt ? &image_cache : nullptr));
  const auto cache_prefix = prompt->stable_prefix_tokens;
  const auto shared_prefix = prompt->shared_prefix_tokens;
  if (prompt->images.empty())
    return {std::move(prompt->tokens), {}, cache_prefix, shared_prefix};
  if (!encoder)
    throw std::invalid_argument(
        "image input requires a matching --mmproj BF16 sidecar");
  auto tokens = prompt->tokens;
  return {std::move(tokens), std::make_shared<QwenImageContext>(prompt),
          cache_prefix, shared_prefix};
}

std::shared_ptr<const models::qwen::vision::Prompt> QwenPrompt(
    const std::shared_ptr<const TextPromptContext>& context) {
  if (!context)
    return {};
  const auto* image = dynamic_cast<const QwenImageContext*>(context.get());
  if (!image)
    throw std::invalid_argument("invalid Qwen prompt context");
  return image->prompt;
}

inline std::string_view ChatRoleName(tokenization::ChatRole role) {
  switch (role) {
    case tokenization::ChatRole::kSystem:
      return "system";
    case tokenization::ChatRole::kDeveloper:
      return "developer";
    case tokenization::ChatRole::kAssistant:
      return "assistant";
    case tokenization::ChatRole::kTool:
      return "tool";
    case tokenization::ChatRole::kUser:
      return "user";
  }
  return "user";
}

// === STATE ===
class QwenTextRunnerState final : public TextRunnerState {
public:
  QwenTextRunnerState(std::shared_ptr<const hip::QwenGpuModel> model,
                      models::qwen::ContinuationAdapter& adapter,
                      cache::Slot& slot,
                      speculative::SpeculativeOptions options)
      : reset_selection(adapter.GetFrontier(slot).reset_selection),
        model_(std::move(model)),
        executor_(&adapter.GetExecutor(slot)),
        draft_backend_(adapter.GetDraftBackend(slot)),
        adapter_(&adapter),
        slot_(&slot),
        frontier_(adapter.GetFrontier(slot).token),
        frontier_logits_(adapter.GetFrontier(slot).logits),
        frontier_published_(adapter.GetFrontier(slot).published),
        resume_tokens_(adapter.GetFrontier(slot).pending) {
    resume_tokens_.reserve(kQwenMaxResumeTokens);
    rollback_tokens_.reserve(kQwenMaxResumeTokens);
    if (draft_backend_) {
      verifier_ = hip::CreateQwenGpuSpeculativeVerifier(
          *executor_, *draft_backend_, options);
      executor_->SetPromptHiddenCapture(true,
                                        draft_backend_->TargetHiddenLayerIds());
    }
  }

  void SetCancellationCheck(const CancellationCheck& check) override {
    executor_->SetCancellationCheck(check);
  }
  ~QwenTextRunnerState() override { executor_->SetCancellationCheck({}); }
  [[nodiscard]] std::shared_ptr<mem::StateAccount> state_account()
      const override {
    return executor_->state_account();
  }

  std::shared_ptr<const int> active_lease;
  // The slot's pending reset (ContinuationFrontier::reset_selection).
  bool& reset_selection;

  class PrefillScope {
  public:
    explicit PrefillScope(QwenTextRunnerState& state)
        : state_(state), pending_size_(state.resume_tokens_.size()) {
      std::ranges::copy(state.resume_tokens_, pending_.begin());
      state_.adapter_->BeginPrefill(*state_.slot_);
    }
    ~PrefillScope() { state_.adapter_->FinishPrefill(*state_.slot_); }
    void Rollback() {
      state_.adapter_->RollbackPrefill(*state_.slot_);
      state_.resume_tokens_.assign(pending_.begin(),
                                   pending_.begin() + pending_size_);
    }
    PrefillScope(const PrefillScope&) = delete;
    PrefillScope& operator=(const PrefillScope&) = delete;

  private:
    QwenTextRunnerState& state_;
    std::array<TextRunnerToken, kQwenMaxResumeTokens> pending_{};
    std::size_t pending_size_;
  };
  [[nodiscard]] PrefillScope BeginPrefill() { return PrefillScope(*this); }

  void Invalidate() noexcept override { (void)ResetContinuation(); }
  bool ResetContinuation() noexcept {
    const bool ok = adapter_->Invalidate(*slot_);
    sequence_.clear();
    position_ = 0;
    frontier_.reset();
    frontier_logits_.clear();
    frontier_published_ = false;
    resume_tokens_.clear();
    rollback_position_.reset();
    rollback_tokens_.clear();
    rollback_logits_.clear();
    return ok;
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    try {
      auto usage = executor_->GetMemoryUsage();
      if (draft_backend_ != nullptr) {
        const auto draft = draft_backend_->GetMemoryUsage();
        usage.request_state_bytes += draft.request_state_bytes;
        usage.temporary_scratch_bytes += draft.temporary_scratch_bytes;
      }
      return {
          .per_request_state_bytes = usage.request_state_bytes,
          .temporary_scratch_bytes = usage.temporary_scratch_bytes,
      };
    } catch (...) {
      return {};
    }
  }

  [[nodiscard]] bool HasDecodeFrontier() const {
    return adapter_->HasDecodeFrontier(*slot_);
  }
  // Whether the slot holds rows or a frontier, including rows an unfinished
  // prefill wrote through an earlier wrapper of the same slot.
  [[nodiscard]] bool Populated() const {
    return position_ || frontier_ || adapter_->CommittedPosition(*slot_);
  }

  [[nodiscard]] bool speculative() const noexcept {
    return verifier_ != nullptr;
  }

  void PrimeSpeculative(std::span<const TextRunnerToken> prompt,
                        bool decode_ready) {
    if (verifier_ == nullptr) {
      throw std::logic_error("Qwen state has no speculative verifier");
    }
    frontier_ = verifier_->Prime(prompt, decode_ready);
    frontier_logits_.clear();
    if (decode_ready) {
      const auto logits = verifier_->CopyLastTargetLogits();
      frontier_logits_.assign(logits.begin(), logits.end());
    }
    sequence_.assign(prompt.begin(), prompt.end());
    position_ = prompt.size();
    frontier_published_ = false;
    resume_tokens_.clear();
    rollback_position_.reset();
  }

  void PreparePrefixReuse(std::span<const TextRunnerToken> prefix) {
    if (position_ != prefix.size() || !frontier_.has_value()) {
      throw std::logic_error(
          "Qwen retained prefix does not match its target state");
    }
    if (verifier_ != nullptr) {
      verifier_->BeginRequest();
      sequence_.assign(prefix.begin(), prefix.end());
      // Verification's frontier may be a sampled draw. A new request must
      // select from its distribution again, including when it switches to
      // greedy sampling or omits the previously published pending token.
      if (!resume_tokens_.empty() && !frontier_logits_.empty()) {
        sampling::SamplerState greedy;
        frontier_ = greedy.Sample(frontier_logits_);
      }
    }
    frontier_published_ = false;
    rollback_position_.reset();
  }

  /// Whether a prefill step at `token` replays a published token with
  /// decode arithmetic (ResumeGeneratedToken) instead of running a pass.
  [[nodiscard]] bool ResumesWith(TextRunnerToken token) const noexcept {
    return !resume_tokens_.empty() && resume_tokens_.front() == token;
  }
  /// Drops published tokens the prompt does not continue with, as
  /// ResumeGeneratedToken does for a different token.
  void DropResumeTokens() noexcept { resume_tokens_.clear(); }

  /// Runs an in-pass checkpoint consumer on the frontier the last pass left.
  void CaptureBoundary(const std::function<void()>& capture) {
    adapter_->CaptureAtBoundary(*slot_, capture);
  }

  bool ResumeGeneratedToken(TextRunnerToken token, bool decode_ready) {
    if (resume_tokens_.empty())
      return false;
    if (resume_tokens_.front() != token) {
      resume_tokens_.clear();
      return false;
    }
    resume_tokens_.erase(resume_tokens_.begin());
    // This token was already published by the previous request. Consume it
    // with decode arithmetic, exactly as AR did, before chunking the new
    // prompt suffix. Including it in a prefill chunk changes recurrent state.
    const auto position = static_cast<std::uint32_t>(position_);
    frontier_ = verifier_ != nullptr
                    ? verifier_->AdvanceCommittedToken(token, position)
                    : executor_->ForwardToken(token, position);
    if (verifier_ != nullptr)
      sequence_.push_back(token);
    ++position_;
    frontier_logits_.clear();
    if (decode_ready) {
      const auto logits = executor_->CopyLastLogits();
      frontier_logits_.assign(logits.begin(), logits.end());
    }
    return true;
  }

  void ExtendSpeculative(std::span<const TextRunnerToken> suffix,
                         bool decode_ready) {
    if (verifier_ == nullptr || !frontier_.has_value()) {
      throw std::logic_error("Qwen speculative prefix is not initialized");
    }
    if (sequence_.size() != position_) {
      throw std::logic_error(
          "Qwen speculative sequence does not match retained position");
    }
    frontier_ = verifier_->ExtendPrompt(
        suffix, static_cast<std::uint32_t>(position_), decode_ready);
    sequence_.insert(sequence_.end(), suffix.begin(), suffix.end());
    position_ += suffix.size();
    frontier_logits_.clear();
    if (decode_ready) {
      const auto logits = verifier_->CopyLastTargetLogits();
      frontier_logits_.assign(logits.begin(), logits.end());
    }
    frontier_published_ = false;
  }

  [[nodiscard]] TextRunnerToken SelectFrontier(
      sampling::SamplerState& sampler) const {
    if (!frontier_.has_value()) {
      throw std::logic_error("Qwen state has no next-token frontier");
    }
    if (sampler.config().can_use_unmodified_argmax() ||
        (verifier_ == nullptr && sampler.CanSelectArgmax(*frontier_))) {
      return *frontier_;
    }
    if (frontier_logits_.empty()) {
      return executor_->SampleLastLogits(sampler);
    }
    return executor_->SampleCachedLogits(frontier_logits_, sampler);
  }

  [[nodiscard]] bool PrepareSpeculativeDecode(std::size_t max_tokens,
                                              sampling::SamplerState& sampler,
                                              TextDecodeStep& result) {
    if (verifier_ == nullptr || !frontier_.has_value()) {
      throw std::logic_error("Qwen speculative state has no frontier");
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "Qwen speculative decode budget must be at least one token");
    }
    resume_tokens_.clear();
    if (!frontier_published_) {
      if (!sampler.config().can_use_unmodified_argmax())
        frontier_ = SelectFrontier(sampler);
      const auto logprobs =
          sampler.config().logprobs
              ? sampling::CollectLogprobs(CopyFrontierLogits(), *frontier_,
                                          sampler.config().logprobs)
              : std::nullopt;
      if (!AppendSpeculativeSelection(*frontier_, sampler, result, logprobs))
        return false;
      frontier_published_ = true;
    }
    return result.selections.size() < max_tokens;
  }

  [[nodiscard]] speculative::SpeculativeVerifier::StepRequest
  VerificationRequest(std::size_t remaining, sampling::SamplerState& sampler) {
    // Mixture of Quants gates the rows the acceptance can serve: a greedy
    // one serves rows up to the first disagreement, a sampled one any row.
    const auto& config = sampler.config();
    executor_->SetMoqGateAllRows(
        config.uses_random_sampling() || config.penalties_enabled() ||
        config.constraint != nullptr || config.reasoning_budget != nullptr);
    rollback_position_ = position_;
    rollback_tokens_.assign(1, *frontier_);
    rollback_logits_ = std::move(frontier_logits_);
    // Verification keeps its own EOS handling: the tokenizer stop set already
    // covers EOS, so a sentinel id here would change nothing. An ignore-EOS
    // request instead publishes the stop token in AppendSpeculativeSelection
    // and continues, at the cost of a window clipped on every EOS crossing.
    return {*verifier_,
            sequence_,
            static_cast<std::uint32_t>(position_),
            *frontier_,
            model_->GetTokenizer().GetEosTokenId(),
            static_cast<std::uint32_t>(std::min<std::size_t>(
                remaining, std::numeric_limits<std::uint32_t>::max())),
            sampler};
  }

  void FinishSpeculativeDecode(
      speculative::SpeculativeVerifier::StepResult verification,
      sampling::SamplerState& sampler, TextDecodeStep& result) {
    result.draft_rounds = verification.draft_count > 0 ? 1 : 0;
    result.draft_tokens = verification.draft_count;
    result.draft_accepted_tokens = verification.accepted_count;
    result.lookup_tokens = verification.lookup_tokens;
    result.lookup_accepted_tokens = verification.lookup_accepted_tokens;
    result.execution_plan = {
        .kind = verification.physical_width > 1
                    ? TextExecutionPlanKind::kBatched
                    : TextExecutionPlanKind::kSerial,
        .physical_width = verification.physical_width,
    };
    std::size_t index = 0;
    for (const TextRunnerToken token : verification.emitted_tokens) {
      auto logprobs = verification.logprobs.empty()
                          ? std::nullopt
                          : std::optional(verification.logprobs.at(index++));
      // Each prediction consumes one input, including a terminal prediction.
      // EOS itself remains the unconsumed frontier and is not published.
      ++position_;
      if (!AppendSpeculativeSelection(token, sampler, result,
                                      std::move(logprobs)))
        break;
      rollback_tokens_.push_back(token);
    }
    frontier_ = verification.next_token;
    frontier_logits_ = std::move(verification.next_token_logits);
    frontier_published_ = !result.stop;
    set_pending_token(frontier_published_ ? frontier_ : std::nullopt);
    // A wide copy that kept more rows than the draft may leave pending has
    // already injected them (CatchUpPendingFeatures): its state is final, like
    // a target-only step's.
    if (verification.draft_count == 0 ||
        verification.emitted_tokens.size() >
            hip::QwenDFlashGpuDraftBackend::kMaxPendingRows)
      rollback_position_.reset();
  }

  void PrepareCancellation() {
    if (!rollback_position_)
      return;
    if (rollback_tokens_.empty() ||
        rollback_tokens_.size() > kQwenMaxResumeTokens ||
        rollback_logits_.empty())
      throw std::logic_error(
          "Qwen cancelled verification has no exact frontier");
    // Verification already saved the target state. Its target features are
    // still pending in the draft, so rewinding needs no new per-step copy.
    draft_backend_->DiscardPendingTargetContext(
        static_cast<std::uint32_t>(*rollback_position_));
    executor_->RestoreState();
    executor_->FinishVerification();
    position_ = *rollback_position_;
    sequence_.resize(position_);
    frontier_logits_ = std::move(rollback_logits_);
    sampling::SamplerState greedy;
    frontier_ = greedy.Sample(frontier_logits_);
    frontier_published_ = false;
    resume_tokens_ = std::move(rollback_tokens_);
    rollback_position_.reset();
  }

  [[nodiscard]] TextDecodeStep DecodeSpeculative(
      std::size_t max_tokens, sampling::SamplerState& sampler) {
    TextDecodeStep result;
    sampling::SamplerState working_sampler = sampler;
    if (PrepareSpeculativeDecode(max_tokens, working_sampler, result)) {
      const auto request = VerificationRequest(
          max_tokens - result.selections.size(), working_sampler);
      auto verification = verifier_->VerifyStep(
          sequence_, request.position, request.current_token, request.eos_id,
          request.max_emitted_tokens, working_sampler);
      FinishSpeculativeDecode(std::move(verification), working_sampler, result);
    }
    sampler.SetRngState(working_sampler.rng_state());
    return result;
  }

  [[nodiscard]] hip::QwenGpuExecutor& executor() const { return *executor_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }
  [[nodiscard]] const std::optional<TextRunnerToken>& frontier()
      const noexcept {
    return frontier_;
  }
  void set_frontier(TextRunnerToken frontier) noexcept {
    frontier_ = frontier;
    frontier_logits_.clear();
    frontier_published_ = false;
    resume_tokens_.clear();
  }
  [[nodiscard]] std::vector<float> CopyFrontierLogits() const {
    if (!frontier_logits_.empty()) {
      return frontier_logits_;
    }
    const auto logits = executor_->CopyLastLogits();
    return {logits.begin(), logits.end()};
  }
  void RestoreFrontierLogits(std::vector<float> logits) {
    frontier_logits_ = std::move(logits);
  }
  [[nodiscard]] const std::vector<TextRunnerToken>& pending_tokens()
      const noexcept {
    return resume_tokens_;
  }
  void set_pending_token(std::optional<TextRunnerToken> token) {
    resume_tokens_.clear();
    if (token)
      resume_tokens_.push_back(*token);
  }
  void RestorePendingTokens(std::span<const TextRunnerToken> tokens) {
    resume_tokens_.assign(tokens.begin(), tokens.end());
    rollback_position_.reset();
  }

private:
  bool AppendSpeculativeSelection(
      TextRunnerToken token, sampling::SamplerState& sampler,
      TextDecodeStep& result,
      std::optional<sampling::TokenLogprobs> logprobs = {}) {
    if (stop_at_eos() && model_->GetTokenizer().IsStopToken(token)) {
      result.terminal_logprobs = std::move(logprobs);
      result.stop = true;
      return false;
    }
    result.selections.push_back({
        .stop = false,
        .token = token,
        .piece = std::string(model_->GetTokenizer().DecodeToken(token)),
        .logprobs = std::move(logprobs),
    });
    sequence_.push_back(token);
    set_pending_token(token);
    sampler.Accept(token);
    return true;
  }

  std::shared_ptr<const hip::QwenGpuModel> model_;
  hip::QwenGpuExecutor* executor_{};
  std::unique_ptr<speculative::SpeculativeVerifier> verifier_;
  // Owned by the verifier for standalone execution, or by the component slot.
  hip::QwenDFlashGpuDraftBackend* draft_backend_{nullptr};
  models::qwen::ContinuationAdapter* adapter_{};
  cache::Slot* slot_{};
  std::vector<TextRunnerToken> sequence_;
  std::size_t position_{0};
  std::optional<TextRunnerToken>& frontier_;
  std::vector<float>& frontier_logits_;
  bool& frontier_published_;
  std::vector<TextRunnerToken>& resume_tokens_;
  std::optional<std::size_t> rollback_position_;
  std::vector<TextRunnerToken> rollback_tokens_;
  std::vector<float> rollback_logits_;
};

QwenTextRunnerState& RequireQwenState(TextRunnerState& state) {
  auto* qwen = dynamic_cast<QwenTextRunnerState*>(&state);
  if (qwen == nullptr) {
    throw std::logic_error("text runner state is not Qwen");
  }
  return *qwen;
}

const QwenTextRunnerState& RequireQwenState(const TextRunnerState& state) {
  const auto* qwen = dynamic_cast<const QwenTextRunnerState*>(&state);
  if (qwen == nullptr) {
    throw std::logic_error("text runner state is not Qwen");
  }
  return *qwen;
}

// Arms the session's layer hook from the host's yield for one prefill step.
class PrefillYieldScope {
public:
  PrefillYieldScope(hip::QwenGpuExecutor& executor,
                    const TextRunnerState& state)
      : executor_(executor) {
    if (state.prefill_yield_groups() > 1)
      executor_.SetPrefillYield(state.prefill_yield_groups(),
                                [&state] { state.YieldPrefill(); });
  }
  ~PrefillYieldScope() { executor_.SetPrefillYield(1, {}); }
  PrefillYieldScope(const PrefillYieldScope&) = delete;
  PrefillYieldScope& operator=(const PrefillYieldScope&) = delete;

private:
  hip::QwenGpuExecutor& executor_;
};

// Beside decoders, prompts keep the 4,096-row pass and split it into layer
// groups: one pass takes about 6.5 s, a decode step about 82 ms.
constexpr std::size_t kMaxPrefillLayerGroups = 16;
// Cache boundaries one prefill step captures in place: within a 4,096-row
// pass, its grid checkpoints and both prompt targets.
constexpr std::size_t kMaxInPassCheckpoints = 4;

// Shared runner base for the HIP models. Device-loss probing is the runtime's
// `ext::DeviceProbe` (RFC step 6); the probe holds its buffer and private
// stream from construction, with the 5 s bound the scheduler expects.

// === RUNNER ===
class QwenTextRunner final : public HipTextModelRunner,
                             public TextLoraCapability {
public:
  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }
  QwenTextRunner(
      std::shared_ptr<const hip::QwenGpuModel> model, std::uint32_t max_context,
      std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model = nullptr,
      speculative::SpeculativeOptions speculative_options = {},
      speculative::DFlashDraftPolicy dflash_policy =
          speculative::DFlashDraftPolicy::kAdaptive,
      std::string artifact_fingerprint = {},
      std::string draft_artifact_fingerprint = {})
      : model_(std::move(model)),
        dflash_model_(std::move(dflash_model)),
        max_context_(max_context),
        speculative_options_(speculative_options),
        dflash_policy_(dflash_policy),
        execution_policy_(hip::QwenExecutionPolicy::Production()) {
    if (!artifact_fingerprint.empty()) {
      const bool speculative = dflash_model_ != nullptr;
      component_identity_ = QwenCompatibilityIdentity(
          artifact_fingerprint, draft_artifact_fingerprint, max_context_,
          execution_policy_, speculative, speculative_options_, dflash_policy_);
    } else {
      component_identity_ =
          QwenProcessIdentity(model_.get(), dflash_model_.get(), max_context_);
    }
  }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    (void)ram;
    auto resources = hip::CreateHipComponentCacheResources(
        std::make_unique<models::qwen::ContinuationAdapter>(
            model_, max_context_, component_identity_, execution_policy_,
            dflash_model_,
            hip::QwenDFlashGpuDraftConfig{
                .max_context = max_context_,
                .max_draft_tokens = speculative_options_.max_draft_tokens,
                .policy = dflash_policy_,
                .max_copy_rows = copy_rows_},
            &ledger),
        ledger, HipComponentCacheHooks());
    // Qwen's 256-row chunks are small. Preserve a bounded group before
    // waiting, instead of synchronizing every half-MiB range individually.
    resources->reassignment_batch_size = 16;
    const auto& adapter =
        static_cast<models::qwen::ContinuationAdapter&>(*resources->adapter);
    resources->pinned_bytes = [qwen = &adapter] {
      return qwen->PinnedCaptureBytes();
    };
    return resources;
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    // The verifier admits a wide lookup copy; the draft keeps neural blocks
    // and batched copies at --draft-tokens (QwenDFlashGpuDraftConfig).
    auto verifier_options = speculative_options_;
    if (dflash_model_ != nullptr &&
        copy_rows_ > verifier_options.max_draft_tokens + 1) {
      verifier_options.max_draft_tokens = copy_rows_ - 1;
      verifier_options.initial_draft_tokens = copy_rows_ - 1;
    }
    auto state = std::make_unique<QwenTextRunnerState>(
        model_, dynamic_cast<models::qwen::ContinuationAdapter&>(adapter), slot,
        verifier_options);
    if (state->executor().adapted())
      state->active_lease = leases_.Get();
    return state;
  }
  TextLoraCapability* TextLora() override { return this; }
  TextLoraRegistration Register(const std::string& path) override {
    auto registration =
        factors_.Track([&] { return hip::RegisterQwenLora(*model_, path); });
    leases_.Get();
    return registration;
  }
  TextLoraRegistration RegisterSteering(const std::string& path,
                                        TextAdapterKind kind) override {
    auto registration = factors_.Track(
        [&] { return hip::RegisterQwenSteering(*model_, path, kind); });
    leases_.Get();
    return registration;
  }
  void Install(
      TextRunnerState& state,
      std::shared_ptr<const TextLoraSelection> selection) const override {
    auto& bound = RequireQwenState(state);
    const bool changed = leases_.Install(
        bound.active_lease, std::move(selection), [&](auto next) {
          return bound.executor().InstallLora(std::move(next));
        });
    bound.reset_selection |= changed;
    if (bound.reset_selection && bound.Populated() &&
        !bound.ResetContinuation())
      throw std::runtime_error("Qwen cannot reset changed selection");
    bound.reset_selection = false;
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& qwen = RequireQwenState(state);
    qwen.set_position(position);
    if (!qwen.frontier())
      qwen.set_frontier(
          0);  // Partial prefill: the suffix computes its frontier.
  }
  [[nodiscard]] bool HasDecodeFrontier(
      const TextRunnerState& state) const override {
    return RequireQwenState(state).HasDecodeFrontier();
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    const bool speculative_enabled = dflash_model_ != nullptr;
    return {
        .model_id = model_->GetConfig().model_name,
        .state_abi =
            std::string(QwenStateAbi(
                speculative_enabled, execution_policy_.UsesFp16AttentionKv(),
                execution_policy_.UsesBf16RecurrentState())) +
            "-component-v2",
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .supports_vision = model_->VisionEncoder() != nullptr,
                .incremental_prefill = true,
                .final_token_advance_required = !speculative_enabled,
                .incremental_text_is_exact = true,
                .multi_token_decode = speculative_enabled,
                .batched_multi_token_decode =
                    speculative_enabled && MaximumDecodeBatchWidth() > 1,
                .batched_multi_token_decode_max_width =
                    speculative_enabled ? MaximumDecodeBatchWidth() : 0,
                .prefix_reuse = true,
                .in_pass_checkpoint = true,
                .partial_prefill_retention = true,
                .prefill_rollback = true,
                .max_in_pass_checkpoints = kMaxInPassCheckpoints,
            },
        .sampling_defaults = QwenSamplingDefaults(model_->GetConfig()),
        // Each session owns its executor, so a yield's decodes, batched
        // ones included, share no buffer with the pass they interrupt.
        .scheduling =
            TextSchedulingProfile{
                .pass_tokens = std::min<std::size_t>(
                    max_context_, hip::QwenGpuArena::kMaxPromptBatch),
                .max_layer_groups = kMaxPrefillLayerGroups,
                .max_yield_decode_width = MaximumDecodeBatchWidth(),
            },
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    return ClaimForWidth(copy_rows_);
  }

  [[nodiscard]] TextRunnerResourceClaim ClaimForWidth(
      std::uint32_t rows) const {
    auto usage = hip::QwenGpuExecutor::EstimateMemoryUsage(
        model_->GetConfig(), max_context_, execution_policy_);
    usage.request_state_bytes += hip::QwenGpuArena::RecurrentStateBytes(
        model_->GetConfig(), execution_policy_);
    if (model_->MixtureOfQuants().enabled)
      usage.temporary_scratch_bytes +=
          hip::QwenGpuExecutor::MixtureOfQuantsBytes(model_->GetConfig(),
                                                     execution_policy_);
    std::size_t resident_weights =
        model_->GetResidentBytes() + factors_.Bytes();
    if (dflash_model_ != nullptr) {
      const auto draft = hip::QwenDFlashGpuExecutor::EstimateMemoryUsage(
          *dflash_model_, max_context_, MaximumDecodeBatchWidth());
      usage.request_state_bytes += draft.request_state_bytes;
      usage.temporary_scratch_bytes += draft.temporary_scratch_bytes;
      resident_weights += dflash_model_->GetPackedWeightBytes();
      // A wide copy grows the session's SSM replay ring to every one of its
      // rows (QwenGpuArena::EnsureSsmReplayCapacity).
      usage.temporary_scratch_bytes +=
          ExtraReplayBytes(model_->GetConfig(), rows);
    }
    std::optional<std::size_t> capacity;
    // Snapshot buffers are device allocations, but on a unified-memory APU
    // they are carved from the same RAM as every host allocation, and HIP's
    // free figure does not see host pressure. Cap them by the host budget too.
    // They keep HIP's own free figure: only the state capacity check reads the
    // OS video-memory budget.
    std::size_t snapshot_capacity = HostSnapshotBudgetBytes();
    std::size_t snapshot_ceiling = HostSnapshotCeilingBytes();
    if (const auto memory = gufo::hip::QueryAdmissionMemory()) {
      capacity = memory->free_bytes;
      snapshot_capacity =
          std::min<std::size_t>(snapshot_capacity, memory->hip_free_bytes);
      snapshot_ceiling =
          std::min<std::size_t>(snapshot_ceiling, memory->hip_free_bytes);
      gufo::hip::LogStateCapacity(
          *memory, *capacity,
          usage.request_state_bytes + usage.temporary_scratch_bytes, 0);
    }
    return {
        .resident_weights_bytes = resident_weights,
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = usage.request_state_bytes,
        .temporary_scratch_bytes = usage.temporary_scratch_bytes,
        .retained_snapshot_capacity_bytes = snapshot_capacity,
        .retained_snapshot_ceiling_bytes = snapshot_ceiling,
        .requires_device_runtime_lock = true,
        .demand_mapped_state_bytes =
            mem::DemandMapped()
                ? hip::QwenGpuArena::KvBytes(model_->GetConfig(), max_context_,
                                             execution_policy_)
                : 0,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {
            .kind = TextExecutionPlanKind::kSerial,
            .physical_width = 1,
        },
    };
    // Report actual session widths, including C6. Speculation reserves up to
    // eight token rows per session in the coordinator's existing scratch.
    for (std::size_t width = 2; width <= MaximumDecodeBatchWidth(); ++width) {
      plans.push_back({
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = width,
      });
    }
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->GetTokenizer().GetVocabSize(), [this](std::uint32_t id) {
          const auto& tokenizer = model_->GetTokenizer();
          return sampling::ConstraintVocabulary::Piece{
              tokenizer.DecodeTokenCopy(id), tokenizer.IsStopToken(id)};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(model_->GetTokenizer().GetVocabSize());
  }

  // llama.cpp's Qwen3-Coder format forces "\n</think>" and also ends
  // reasoning at a tool call.
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "\n</think>", {"</think>", "<tool_call>"}};
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return model_->GetTokenizer().Encode(text);
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    return tokenization::QwenChatTemplate::RenderAndTokenize(
        model_->GetTokenizer(), request.messages,
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools},
        QwenChatOptions(request, max_context_));
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    return PrepareQwenPrompt(request, model_->GetTokenizer(),
                             model_->VisionEncoder(), max_context_,
                             image_cache_);
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    return CountQwenPromptTokens(request, model_->GetTokenizer(),
                                 model_->VisionEncoder(), max_context_,
                                 image_cache_);
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    return RenderQwenPrompt(request, max_context_);
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    RequireQwenState(state).executor().ConfigureVision(QwenPrompt(context),
                                                       model_->VisionEncoder());
  }

  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return QwenChatOptions(request, max_context_).enable_thinking
               ? ext::InitialOutputState::kReasoning
               : ext::InitialOutputState::kContent;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return model_->GetTokenizer().Decode(tokens);
  }

  [[nodiscard]] std::optional<TextHiddenStateEncoding> HiddenStateEncoding()
      const override {
    return TextHiddenStateEncoding{
        .width = model_->GetConfig().hidden_size,
        .max_tokens = max_context_,
        .layer_count = model_->GetConfig().num_layers,
    };
  }

  // Runs on a private executor, never on a component-cache slot, so sessions,
  // prefix caches and snapshots are untouched. The capture is each selected
  // decoder layer's residual output, by default the last layer's before
  // output_norm (prefill_chunk.cpp). One prompt pass taps at most
  // kMaxTargetLayerTaps layers, so a longer selection runs one pass per group
  // of layers, each from an empty context; every pass does the same
  // arithmetic for the layers it taps.
  [[nodiscard]] TextHiddenStateStatus EncodeHiddenStates(
      const TextHiddenStateRequest& request, TextHiddenStates* states,
      std::string* error) const override {
    const auto finish = [&](TextHiddenStateStatus status, std::string message) {
      if (states != nullptr)
        *states = {};
      if (error != nullptr)
        *error = std::move(message);
      return status;
    };
    if (states == nullptr)
      throw std::invalid_argument("hidden-state encoding needs an output");
    const auto tokens = request.tokens;
    if (tokens.empty())
      return finish(TextHiddenStateStatus::kInvalidInput,
                    "hidden-state encoding needs at least one token");
    if (tokens.size() > max_context_)
      return finish(TextHiddenStateStatus::kInvalidInput,
                    "prompt exceeds the hidden-state encoding limit");
    const std::size_t vocabulary = model_->GetConfig().vocab_size;
    if (std::ranges::any_of(tokens, [vocabulary](TextRunnerToken token) {
          return token >= vocabulary;
        }))
      return finish(TextHiddenStateStatus::kInvalidInput,
                    "prompt token is outside the model vocabulary");
    const auto layers = request.layers;
    if (!layers.empty() && (layers.back() >= model_->GetConfig().num_layers ||
                            std::ranges::adjacent_find(
                                layers, std::greater_equal{}) != layers.end()))
      return finish(TextHiddenStateStatus::kInvalidInput,
                    "hidden-state layers must be strictly ascending decoder "
                    "layer indices");

    std::lock_guard lock(hidden_state_mutex_);
    try {
      auto& executor = HiddenStateExecutor(tokens.size());
      // Leave the executor empty and unarmed however the call ends.
      struct Release {
        hip::QwenGpuExecutor& executor;
        ~Release() {
          executor.SetCancellationCheck({});
          try {
            executor.SetPromptHiddenCapture(false);
          } catch (...) {
          }
          executor.Reset();
        }
      } release{executor};
      constexpr std::size_t kTaps = hip::QwenGpuArena::kMaxTargetLayerTaps;
      const std::size_t width = model_->GetConfig().hidden_size;
      const std::size_t blocks = std::max<std::size_t>(layers.size(), 1);
      std::vector<float> values(tokens.size() * blocks * width);
      std::size_t first = 0;
      do {
        const auto group =
            layers.subspan(first, std::min(kTaps, layers.size() - first));
        executor.Reset();
        executor.SetCancellationCheck(request.is_cancelled);
        executor.SetPromptHiddenCapture(true, group);
        (void)executor.ForwardPromptBatch(tokens, 0, false);
        // [token][tap][width]; an empty group captures the last layer alone.
        const std::size_t row = std::max<std::size_t>(group.size(), 1) * width;
        const auto hidden = executor.GetPromptHiddenStates();
        if (hidden.size() != tokens.size() * row)
          throw std::logic_error("Qwen hidden-state capture size mismatch");
        for (std::size_t token = 0; token < tokens.size(); ++token)
          std::copy_n(hidden.data() + (token * row), row,
                      values.data() + ((token * blocks + first) * width));
        first += group.size();
      } while (first < layers.size());
      states->rows = tokens.size();
      states->width = width;
      states->values = std::move(values);
      states->layers.assign(layers.begin(), layers.end());
    } catch (const hip::QwenPrefillCancelled&) {
      return finish(TextHiddenStateStatus::kCancelled,
                    "hidden-state encoding cancelled");
    } catch (const std::exception& e) {
      // A failed device pass may leave the executor unusable; the next call
      // builds a fresh one.
      hidden_state_executor_.reset();
      return finish(TextHiddenStateStatus::kFailed, e.what());
    }
    if (error != nullptr)
      error->clear();
    return TextHiddenStateStatus::kOk;
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    auto& qwen = RequireQwenState(state);
    qwen.PreparePrefixReuse(prefix);
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& qwen = RequireQwenState(state);
    // Keep the entry recurrence pinned so cancellation can stop between
    // layers without discarding already completed prompt work.
    auto activity = qwen.BeginPrefill();
    const PrefillYieldScope yield(qwen.executor(), state);
    try {
      if (offset != qwen.position()) {
        throw std::logic_error(
            "Qwen prefill offset does not match retained state");
      }
      if (offset >= prompt.size()) {
        throw std::logic_error("Qwen prefill has no remaining input");
      }
      max_input_tokens = std::min<std::size_t>(
          max_input_tokens, qwen.executor().GetMaxPromptBatch());
      if (max_input_tokens != 0 && offset != 0 &&
          qwen.ResumeGeneratedToken(prompt[offset],
                                    offset + 1 == prompt.size())) {
        return {.consumed_tokens = 1,
                .decode_ready = offset + 1 == prompt.size()};
      }
      const std::size_t consumed =
          std::min(max_input_tokens, prompt.size() - offset);
      const bool decode_ready = offset + consumed == prompt.size();
      PrefillPass(qwen, prompt, offset, consumed, decode_ready);
      return {
          .consumed_tokens = consumed,
          .decode_ready = decode_ready,
      };
    } catch (const hip::QwenPrefillCancelled&) {
      activity.Rollback();
      return {.interrupted = true};
    }
  }

  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    const auto& qwen = RequireQwenState(state);
    const auto end = InPassEnd(qwen, prompt, offset, budget);
    // A boundary joins the step only when at most one prefill unit follows
    // it, which would otherwise run as a step of its own, unsplit beside
    // decoders; a boundary with more after it still ends the step, where the
    // scheduler admits prompts that arrived meanwhile. Nor does a step of one
    // unit or less take one: the scheduler runs it unsplit, so joining the
    // passes would only make decoders wait for both.
    if (!end || boundary <= offset || boundary >= *end ||
        *end - boundary > kPrefillUnitTokens ||
        *end - offset <= kPrefillUnitTokens)
      return std::nullopt;
    // The step ends a pass at the boundary and the consumer reads the live
    // slot there, so it needs no checkpoint memory of its own.
    return 0;
  }

  // Runs the step as the passes a runner without in-pass checkpoints would
  // run as separate steps, ending one at each boundary, so every capture and
  // output keeps the arithmetic of those passes. One step instead of several
  // lets the host's layer groups span the passes: a short pass between two
  // boundaries no longer runs unsplit beside decoders.
  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::span<const std::size_t> boundaries,
      const InPassConsumer& consume) const override {
    auto& qwen = RequireQwenState(state);
    const auto end = InPassEnd(qwen, prompt, offset, budget);
    if (!consume || !end || boundaries.empty() ||
        boundaries.size() > kMaxInPassCheckpoints ||
        boundaries.front() <= offset || boundaries.back() >= *end ||
        std::ranges::adjacent_find(boundaries, std::ranges::greater_equal{}) !=
            boundaries.end())
      throw std::logic_error("invalid Qwen in-pass checkpoint request");
    std::vector<std::size_t> ends(boundaries.begin(), boundaries.end());
    ends.push_back(*end);
    // Groups of about equal time: a short pass costs more per row than a
    // long one, which shares its weight reads.
    // DFlash2 then injects the pass's rows into its draft, about 0.12 ms per
    // row on gfx1151, before the next pass can yield.
    std::vector<PrefillPassTime> times;
    for (std::size_t pass = 0, start = offset; pass < ends.size(); ++pass) {
      const auto rows = ends[pass] - start;
      times.push_back(
          {.layers = qwen.executor().PrefillPassCost(rows),
           .end = qwen.speculative() ? 0.12 * static_cast<double>(rows) : 0});
      start = ends[pass];
    }
    const auto yields = PrefillYieldLayers(
        times, model_->GetConfig().num_layers, state.prefill_yield_groups());
    struct ClearYield {
      hip::QwenGpuExecutor& executor;
      ~ClearYield() { executor.SetPrefillYield(1, {}); }
    } clear_yield{qwen.executor()};
    double capture_ms = 0;
    std::size_t position = offset;
    for (std::size_t pass = 0; pass < ends.size(); ++pass) {
      const bool last = pass + 1 == ends.size();
      if (state.prefill_yield_groups() > 1)
        qwen.executor().SetPrefillYieldLayers(
            yields[pass], [&state] { state.YieldPrefill(); });
      {
        // Each pass pins its own entry recurrence, as a separate step would.
        auto activity = qwen.BeginPrefill();
        // Published tokens the prompt does not continue with are dropped
        // inside the first pass's scope, as Prefill drops them, so cancelling
        // that pass keeps them.
        if (pass == 0 && offset != 0)
          qwen.DropResumeTokens();
        try {
          // A boundary is a complete frontier, logits included, like the
          // prompt snapshot target a pass ends at without in-pass checkpoints.
          PrefillPass(qwen, prompt, position, ends[pass] - position,
                      !last || ends[pass] == prompt.size());
        } catch (const hip::QwenPrefillCancelled&) {
          activity.Rollback();
          if (position == offset)
            return {.interrupted = true};
          // The completed passes stay, as their separate steps would have.
          return {.consumed_tokens = position - offset,
                  .checkpoint_ms = capture_ms};
        }
      }
      position = ends[pass];
      if (last)
        break;
      const auto started = std::chrono::steady_clock::now();
      qwen.CaptureBoundary([&] { consume(pass); });
      capture_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - started)
                        .count();
    }
    return {.consumed_tokens = *end - offset,
            .decode_ready = *end == prompt.size(),
            .checkpoint_ms = capture_ms};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& qwen = RequireQwenState(state);
    const TextRunnerToken token = qwen.SelectFrontier(sampler);
    auto logprobs =
        sampler.config().logprobs
            ? sampling::CollectLogprobs(qwen.CopyFrontierLogits(), token,
                                        sampler.config().logprobs)
            : std::nullopt;
    if (EndsTurn(qwen, model_->GetTokenizer(), token))
      return {.stop = true,
              .token = token,
              .piece = {},
              .logprobs = std::move(logprobs)};
    // Keep the selected token separate from the argmax frontier: sampled
    // cancellation and prompt snapshot restore must not replace that argmax.
    qwen.set_pending_token(token);
    return {
        .stop = false,
        .token = token,
        .piece = std::string(model_->GetTokenizer().DecodeToken(token)),
        .logprobs = std::move(logprobs),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& qwen = RequireQwenState(state);
    if (qwen.speculative()) {
      throw std::logic_error(
          "Qwen DFlash decoding requires a multi-token decode step");
    }
    if (!qwen.frontier().has_value()) {
      throw std::logic_error("Qwen decode state has no retained frontier");
    }
    const auto frontier = qwen.executor().ForwardToken(
        token, static_cast<std::uint32_t>(qwen.position()));
    qwen.set_position(qwen.position() + 1);
    qwen.set_frontier(frontier);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& qwen = RequireQwenState(state);
    if (!qwen.speculative()) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    return qwen.DecodeSpeculative(max_tokens, sampler);
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (dflash_model_ == nullptr || decodes.size() < 2 ||
        decodes.size() > MaximumDecodeBatchWidth()) {
      return TextModelRunner::DecodeBatch(decodes);
    }
    return leases_.Active() ? DecodeBoundBatch<true>(decodes)
                            : DecodeBoundBatch<false>(decodes);
  }

  template<bool MayHaveAdapters>
  std::vector<TextDecodeStep> DecodeBoundBatch(
      std::span<const TextRunnerDecode> decodes) const {
    std::vector<TextDecodeStep> steps(decodes.size());
    std::vector<QwenTextRunnerState*> states;
    std::vector<sampling::SamplerState> samplers;
    std::vector<speculative::SpeculativeVerifier::StepRequest> requests;
    std::vector<std::size_t> indices;
    states.reserve(decodes.size());
    samplers.reserve(decodes.size());
    requests.reserve(decodes.size());
    indices.reserve(decodes.size());
    if constexpr (MayHaveAdapters) {
      QwenTextRunnerState* first = nullptr;
      for (const auto& decode : decodes) {
        auto& state = RequireQwenState(decode.state.get());
        states.push_back(&state);
        if (!decode.max_tokens)
          continue;
        if (first && !first->executor().SameSelection(state.executor()))
          throw std::invalid_argument(
              "Qwen batch has incompatible LoRA selections");
        first = &state;
      }
    }
    for (std::size_t index = 0; index < decodes.size(); ++index) {
      const auto& decode = decodes[index];
      auto& state = MayHaveAdapters ? *states[index]
                                    : RequireQwenState(decode.state.get());
      if constexpr (!MayHaveAdapters)
        states.push_back(&state);
      auto& sampler = samplers.emplace_back(decode.sampler.get());
      if (state.PrepareSpeculativeDecode(decode.max_tokens, sampler,
                                         steps[index])) {
        requests.push_back(state.VerificationRequest(
            decode.max_tokens - steps[index].selections.size(), sampler));
        if constexpr (MayHaveAdapters)
          requests.back().failure = &steps[index].failure;
        indices.push_back(index);
      }
    }
    // Mixture of Quants: sessions verified together read base + residual
    // ungated, including rounds where one of them is left.
    for (auto* state : states)
      state->executor().SetMoqForceFull(true);
    std::vector<speculative::SpeculativeVerifier::StepResult> verified;
    try {
      verified = speculative::SpeculativeVerifier::VerifyBatch(requests);
    } catch (...) {
      for (auto* state : states)
        state->executor().SetMoqForceFull(false);
      throw;
    }
    for (auto* state : states)
      state->executor().SetMoqForceFull(false);
    for (std::size_t item = 0; item < indices.size(); ++item) {
      const std::size_t index = indices[item];
      if (MayHaveAdapters && steps[index].failure) {
        states[index]->Invalidate();
        continue;
      }
      states[index]->FinishSpeculativeDecode(std::move(verified[item]),
                                             samplers[index], steps[index]);
    }
    for (std::size_t index = 0; index < decodes.size(); ++index)
      if (!MayHaveAdapters || !steps[index].failure)
        decodes[index].sampler.get().SetRngState(samplers[index].rng_state());
    return steps;
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    if (dflash_model_ != nullptr) {
      throw std::logic_error(
          "Qwen DFlash sessions do not support batch advance");
    }
    if (advances.size() < 2 || advances.size() > 8) {
      throw std::invalid_argument(
          "Qwen batched decode requires two to eight sessions");
    }

    std::vector<hip::QwenGpuBatchItem> items;
    std::vector<QwenTextRunnerState*> states;
    items.reserve(advances.size());
    states.reserve(advances.size());
    for (const auto& advance : advances) {
      auto& qwen = RequireQwenState(advance.state.get());
      if (!qwen.frontier().has_value()) {
        throw std::logic_error("Qwen batched state has no retained frontier");
      }
      states.push_back(&qwen);
      items.push_back({
          .executor = &qwen.executor(),
          .token_id = advance.token,

          .position = static_cast<std::uint32_t>(qwen.position()),
          .failure = advance.failure,
      });
    }

    const auto frontiers = hip::QwenGpuExecutor::ForwardTokenBatch(items);
    if (frontiers.size() != states.size()) {
      throw std::runtime_error(
          "Qwen batched decode returned an invalid frontier count");
    }
    for (std::size_t index = 0; index < states.size(); ++index) {
      if (advances[index].failure && *advances[index].failure) {
        states[index]->Invalidate();
        continue;
      }
      states[index]->set_position(states[index]->position() + 1);
      states[index]->set_frontier(frontiers[index]);
    }
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireQwenState(state).position();
  }
  void PrepareCancellation(TextRunnerState& state) const override {
    RequireQwenState(state).PrepareCancellation();
  }

private:
  // One prompt pass over `count` tokens from `offset`. `logits` completes the
  // next-token frontier at its end, as a pass ending the model prompt does.
  static void PrefillPass(QwenTextRunnerState& qwen,
                          std::span<const TextRunnerToken> prompt,
                          std::size_t offset, std::size_t count, bool logits) {
    if (qwen.speculative()) {
      if (count == 0) {
        throw std::logic_error(
            offset == 0 ? "Qwen prefill requires a nonzero token budget"
                        : "Qwen DFlash retained prefix has no suffix to "
                          "prefill");
      }
      if (offset == 0)
        qwen.PrimeSpeculative(prompt.first(count), logits);
      else
        qwen.ExtendSpeculative(prompt.subspan(offset, count), logits);
      return;
    }
    const auto frontier = qwen.executor().ForwardPromptBatch(
        prompt.subspan(offset, count), static_cast<std::uint32_t>(offset),
        logits);
    qwen.set_position(offset + count);
    if (logits)
      qwen.set_frontier(frontier);
  }

  // Where a step from `offset` with `budget` tokens ends when it can capture
  // in place; none when Prefill would replay a published token instead.
  [[nodiscard]] static std::optional<std::size_t> InPassEnd(
      const QwenTextRunnerState& qwen, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget) {
    if (offset != qwen.position() || offset >= prompt.size() ||
        (offset != 0 && qwen.ResumesWith(prompt[offset])))
      return std::nullopt;
    const auto count =
        std::min({budget, std::size_t{qwen.executor().GetMaxPromptBatch()},
                  prompt.size() - offset});
    if (count == 0)
      return std::nullopt;
    return offset + count;
  }

  // Shares the loaded weights; only the attention/recurrent state is private.
  // Sized to the longest prompt encoded so far in 1,024-token steps, so a
  // runner with a long serving context does not reserve a second full-length
  // KV cache for short encoder prompts.
  [[nodiscard]] hip::QwenGpuExecutor& HiddenStateExecutor(
      std::size_t tokens) const {
    constexpr std::size_t kStep = 1024;
    if (hidden_state_executor_ == nullptr ||
        hidden_state_executor_->GetMaxContext() < tokens) {
      const auto context = static_cast<std::uint32_t>(std::min<std::size_t>(
          max_context_,
          std::max<std::size_t>(2, (tokens + kStep - 1) / kStep * kStep)));
      hidden_state_executor_.reset();
      hidden_state_executor_ = std::make_unique<hip::QwenGpuExecutor>(
          model_, context, execution_policy_);
    }
    return *hidden_state_executor_;
  }

  [[nodiscard]] std::size_t MaximumDecodeBatchWidth() const noexcept {
    const std::size_t rows_per_session = dflash_model_ != nullptr ? 8 : 1;
    return std::clamp<std::size_t>(max_context_ / rows_per_session, 1, 8);
  }

  void FinalizeRegistration(std::size_t sessions) override {
    if (dflash_model_) {
      const auto ordinary = ClaimForWidth(hip::kSsmReplayCapacity);
      copy_rows_ = FitVerifierRows(model_->GetConfig(), sessions, ordinary)
                       .value_or(hip::kSsmReplayCapacity);
    }
  }
  mutable hip::LoraLeases<const int> leases_;
  hip::ResidentLoraFactors factors_;
  mutable models::qwen::vision::ImageCache image_cache_;
  std::shared_ptr<const hip::QwenGpuModel> model_;
  std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model_;
  std::uint32_t max_context_;
  speculative::SpeculativeOptions speculative_options_;
  speculative::DFlashDraftPolicy dflash_policy_{
      speculative::DFlashDraftPolicy::kAdaptive};
  hip::QwenExecutionPolicy execution_policy_;
  /// Rows a lookup copy of a request decoding alone may verify (DFlash).
  std::uint32_t copy_rows_{static_cast<std::uint32_t>(
      hip::QwenGpuExecutor::kMaxWideVerificationRows)};
  cache::Identity component_identity_;
  mutable std::mutex hidden_state_mutex_;
  mutable std::unique_ptr<hip::QwenGpuExecutor> hidden_state_executor_;
};

// Mixture of Quants: the 8-bit model the residual plane is built from, in
// the 4-bit model's directory or the model store's qwen27-q8 directory.
constexpr std::string_view kMoqReferenceFile = "Qwen3.8-27B-UD-Q8_K_XL.gguf";

std::string FindMoqReference(const std::string& model_path) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path dir =
      fs::absolute(model_path, ec).lexically_normal().parent_path();
  for (const fs::path& candidate :
       {dir / kMoqReferenceFile,
        dir.parent_path() / "qwen27-q8" / kMoqReferenceFile}) {
    if (fs::is_regular_file(candidate, ec) &&
        !fs::equivalent(candidate, model_path, ec))
      return candidate.string();
  }
  return {};
}

}  // namespace

std::optional<std::uint32_t> FitVerifierRows(
    const core::ModelConfig& config, std::size_t sessions,
    const ext::TextRunnerResourceClaim& ordinary) {
  constexpr auto widest = static_cast<std::uint32_t>(
      hip::QwenGpuExecutor::kMaxWideVerificationRows);
  if (!ordinary.state_capacity_bytes || !ordinary.per_request_state_bytes ||
      !ordinary.temporary_scratch_bytes)
    return widest;
  const auto state =
      *ordinary.per_request_state_bytes + *ordinary.temporary_scratch_bytes;
  return SelectVerifierRows(
      widest, static_cast<std::uint32_t>(hip::kSsmReplayCapacity),
      [&](std::uint32_t rows) {
        return FitVerifierRowWidth(
            sessions, state + ExtraReplayBytes(config, rows),
            ordinary.demand_mapped_state_bytes.value_or(0),
            *ordinary.state_capacity_bytes);
      });
}

std::shared_ptr<ext::TextModelRunner> CreateQwenTextRunner(
    std::shared_ptr<const hip::QwenGpuModel> model, std::uint32_t max_context,
    std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model,
    const speculative::SpeculativeOptions& speculative_options,
    speculative::DFlashDraftPolicy dflash_policy,
    std::string artifact_fingerprint, std::string draft_artifact_fingerprint) {
  return std::make_shared<QwenTextRunner>(
      std::move(model), max_context, std::move(dflash_model),
      speculative_options, dflash_policy, std::move(artifact_fingerprint),
      std::move(draft_artifact_fingerprint));
}

std::shared_ptr<ext::TextModelRunner> CreateQwenTextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  std::shared_ptr<const core::GgufReader> reader = options.reader;
  if (!reader) {
    std::string load_error;
    auto reader_owner =
        core::GgufReader::OpenFile(options.model_path, &load_error);
    if (!reader_owner) {
      if (error)
        *error = "Failed to open GGUF: " + load_error;
      return nullptr;
    }
    reader = std::shared_ptr<const core::GgufReader>(std::move(reader_owner));
  }
  std::shared_ptr<models::qwen::vision::Encoder> vision;
  try {
    if (reader->GetMetadataUint64("qwen35.embedding_length") == 5120) {
      vision = models::qwen::vision::Encoder::Open(
          options.model_path, options.vision_model_path, 5120);
    } else if (!options.vision_model_path.empty()) {
      if (error)
        *error = "image input supports Qwen3.8-27B and Flash-Next";
      return nullptr;
    }
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
  // Mixture of Quants (--moq): the 4-bit model is the base plane and a
  // residual plane of what it misses of the 8-bit model (installed beside it)
  // is built at load; single-sequence decode and verification run on the base
  // and recompute a step on base + residual when its top-two probability
  // margin is below --moq-threshold.
  hip::QwenMixtureOfQuants mixture_of_quants;
  const auto* moq = ext::FindOption<bool>(options.provider_options, "--moq");
  mixture_of_quants.enabled = moq != nullptr && *moq;
  if (const auto* threshold = ext::FindOption<double>(options.provider_options,
                                                      "--moq-threshold")) {
    if (!mixture_of_quants.enabled ||
        !(*threshold >= 0.0 && *threshold <= 1.0)) {
      if (error)
        *error = !mixture_of_quants.enabled
                     ? "--moq-threshold requires --moq"
                     : "--moq-threshold must be from 0 to 1";
      return nullptr;
    }
    mixture_of_quants.threshold = static_cast<float>(*threshold);
    mixture_of_quants.verify_threshold = mixture_of_quants.threshold;
  }
  std::shared_ptr<const core::GgufReader> moq_reference;
  if (mixture_of_quants.enabled) {
    const auto path = FindMoqReference(options.model_path);
    if (path.empty()) {
      if (error)
        *error =
            "--moq reads the 8-bit model beside the 4-bit one: install "
            "qwen27-q8 (" +
            std::string(kMoqReferenceFile) + ") and serve qwen27-q4";
      return nullptr;
    }
    std::string reference_error;
    auto owner = core::GgufReader::OpenFile(path, &reference_error);
    if (!owner) {
      if (error)
        *error = "Failed to open the --moq 8-bit GGUF: " + reference_error;
      return nullptr;
    }
    moq_reference = std::move(owner);
  }
  std::string load_error;
  auto model =
      hip::QwenGpuModel::CreateFromGguf(reader, &load_error, std::move(vision),
                                        mixture_of_quants, moq_reference.get());
  if (!model) {
    if (error)
      *error = "Failed to create GPU model: " + load_error;
    return nullptr;
  }
  try {
    models::qwen::vision::PrepareForServing(model->VisionEncoder());
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
  std::uint32_t max_context = options.max_context;
  if (max_context == 0) {
    max_context = model->GetConfig().context_length;
  }
  if (max_context < 2 || max_context > model->GetConfig().context_length) {
    if (error)
      *error = "HTTP context exceeds the loaded Qwen model context";
    return nullptr;
  }
  if (options.speculative.backend == ext::TextSpeculativeBackend::kDSpark) {
    if (error)
      *error = "DSpark HTTP decoding requires a DeepSeek model";
    return nullptr;
  }
  if (options.speculative.backend == ext::TextSpeculativeBackend::kMtp) {
    if (error)
      *error = "MTP HTTP decoding requires a Qwen Flash-Next model";
    return nullptr;
  }
  if (options.speculative.backend == ext::TextSpeculativeBackend::kDFlash &&
      options.speculative.min_draft_tokens != 1) {
    if (error)
      *error =
          "DFlash2 requires --min-draft-tokens 1; bound blocks with "
          "--draft-tokens";
    return nullptr;
  }
  std::string model_fingerprint = options.disk_cache.model_artifact_fingerprint;
  if (!options.disk_cache.directory.empty() && model_fingerprint.empty()) {
    try {
      model_fingerprint = core::GgufIdentityHex(*reader);
    } catch (const std::exception& e) {
      if (error)
        *error =
            std::string("Qwen disk cache fingerprinting failed: ") + e.what();
      return nullptr;
    }
  }
  // Steps decoded on the base plane leave other state, and prefill reads the
  // residual built from the 8-bit model: keep their cache entries apart.
  if (mixture_of_quants.enabled && !model_fingerprint.empty()) {
    try {
      const std::string identity =
          model_fingerprint + ":moq:" + core::GgufIdentityHex(*moq_reference) +
          ":" +
          std::to_string(
              std::bit_cast<std::uint32_t>(mixture_of_quants.threshold)) +
          ":" +
          std::to_string(
              std::bit_cast<std::uint32_t>(mixture_of_quants.verify_threshold));
      model_fingerprint = crypto::Sha256Hex(
          {reinterpret_cast<const std::uint8_t*>(identity.data()),
           identity.size()});
    } catch (const std::exception& e) {
      if (error)
        *error =
            std::string("Qwen disk cache fingerprinting failed: ") + e.what();
      return nullptr;
    }
  }
  moq_reference.reset();
  std::string draft_fingerprint =
      options.disk_cache.draft_model_artifact_fingerprint;
  std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model;
  speculative::SpeculativeOptions speculative_options;
  if (options.speculative.backend == ext::TextSpeculativeBackend::kDFlash) {
    if (options.speculative.draft_model_path.empty()) {
      if (error)
        *error = "DFlash HTTP decoding requires --dflash-model";
      return nullptr;
    }
    std::string dflash_error;
    auto dflash_reader_owner = core::GgufReader::OpenFile(
        options.speculative.draft_model_path, &dflash_error);
    if (!dflash_reader_owner) {
      if (error)
        *error = "Failed to open DFlash GGUF: " + dflash_error;
      return nullptr;
    }
    std::shared_ptr<const core::GgufReader> dflash_reader(
        std::move(dflash_reader_owner));
    if (!options.disk_cache.directory.empty() && draft_fingerprint.empty()) {
      try {
        draft_fingerprint = core::GgufIdentityHex(*dflash_reader);
      } catch (const std::exception& e) {
        if (error)
          *error = std::string("DFlash disk cache fingerprinting failed: ") +
                   e.what();
        return nullptr;
      }
    }
    dflash_model = hip::QwenDFlashGpuModel::Create(std::move(dflash_reader),
                                                   model, &dflash_error);
    if (!dflash_model) {
      if (error)
        *error = "Failed to create DFlash model: " + dflash_error;
      return nullptr;
    }
    speculative_options.max_draft_tokens = options.speculative.max_draft_tokens;
    speculative_options.min_draft_tokens = options.speculative.min_draft_tokens;
    speculative_options.initial_draft_tokens =
        options.speculative.max_draft_tokens;
    speculative_options.use_batched_verification = true;
    speculative_options.retain_frontier_logits = true;
    speculative_options.enable_adaptive_draft_length = false;
  }
  auto dflash_policy =
      options.speculative.dflash_policy == ext::TextDFlashDraftPolicy::kFixed
          ? speculative::DFlashDraftPolicy::kFixed
          : speculative::DFlashDraftPolicy::kAdaptive;
  auto runner = std::make_shared<QwenTextRunner>(
      std::move(model), max_context, std::move(dflash_model),
      speculative_options, dflash_policy, model_fingerprint, draft_fingerprint);
  runner->TextLora()->FinalizeRegistration(
      std::max<std::size_t>(options.session_count, 1));
  return runner;
}

}  // namespace gufo::models::qwen

#endif  // ENGINE_ENABLE_HIP
