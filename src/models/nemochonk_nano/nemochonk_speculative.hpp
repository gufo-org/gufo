// NemoChonk bindings of the core speculative verifier: the engine as an
// ISpeculativeTargetExecutor (Verify/Accept, VerifyBatch across sessions) and
// its MTP head as an IDraftBackend.

#ifndef GUFO_MODELS_NEMOCHONK_NANO_NEMOCHONK_SPECULATIVE_HPP_
#define GUFO_MODELS_NEMOCHONK_NANO_NEMOCHONK_SPECULATIVE_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/draft_backend.hpp>
#include <gufo/ext/experimental/host_allocations.hpp>
#include <gufo/ext/speculative_verifier.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_coupled.hpp"
#include "src/models/nemochonk_nano/nemochonk_engine.hpp"

namespace nemochonk::text {
class Tokenizer;
}

namespace gufo::models::nemochonk {

class NemoChonkSlot;
class NemoChonkTargetExecutor;

/// What every session's executor of one engine shares: the verification
/// logits and the executors whose verification is not yet accepted. Callers
/// hold the engine lock across every call.
class NemoChonkVerifyShared {
public:
  NemoChonkVerifyShared(Engine& engine,
                        const ::nemochonk::text::Tokenizer& tok);
  ~NemoChonkVerifyShared();
  NemoChonkVerifyShared(const NemoChonkVerifyShared&) = delete;
  NemoChonkVerifyShared& operator=(const NemoChonkVerifyShared&) = delete;

  /// Accepts every pending verification (each keeps the rows its verifier
  /// committed, or all of them) and waits for the device.
  void SettleAll();
  /// Drops pending verifications after a failure (their sessions are then
  /// invalid).
  void Abandon() noexcept;

  [[nodiscard]] Engine& engine() const { return *engine_; }
  [[nodiscard]] const ::nemochonk::text::Tokenizer& tokenizer() const {
    return *tok_;
  }
  /// [Engine::kMaxBatchRows][vocab]: the rows of the last verification pass.
  [[nodiscard]] float* verify_logits() const { return verify_logits_; }
  /// Copies `rows` (at most Engine::kMaxVerifyRows) device rows of the
  /// verification logits' layout into pinned host memory and waits; valid
  /// until the next call.
  [[nodiscard]] const float* CopyRowsToHost(const float* device_rows,
                                            std::size_t rows);
  /// Coupled picks of this engine's rows (Engine::stream()).
  [[nodiscard]] CoupledPicker& picker() { return picker_; }
  /// The sessions of the next batched verification, drafting or not.
  void SetBatchSessions(std::size_t n) noexcept { batch_sessions_ = n; }
  [[nodiscard]] std::size_t batch_sessions() const { return batch_sessions_; }

private:
  friend class NemoChonkTargetExecutor;
  Engine* engine_;
  const ::nemochonk::text::Tokenizer* tok_;
  float* verify_logits_{nullptr};
  // host_rows_, kept out of compaction.
  hip::HostAllocations host_storage_;
  float* host_rows_{nullptr};  // pinned [Engine::kMaxVerifyRows][kVocabRow]
  std::vector<NemoChonkTargetExecutor*> pending_;
  CoupledPicker picker_;
  std::size_t batch_sessions_{0};
};

/// One session's target. Verification is accepted lazily: the core verifier
/// reads the rows' logits after FinishVerification and only then names the
/// rows it keeps (RestoreState + CommitVerificationChunk), so the engine's
/// Accept runs when that is known (Settle, SettleAll, or this executor's
/// next pass).
class NemoChonkTargetExecutor final
    : public speculative::ISpeculativeTargetExecutor {
public:
  NemoChonkTargetExecutor(NemoChonkVerifyShared& shared, NemoChonkSlot& slot);
  ~NemoChonkTargetExecutor() override;

  void Reset() noexcept override {}
  /// The screen margin of the next verifications' captured (sampled) rows:
  /// every row that can come within it of its row's maximum keeps its
  /// logit (NemoChonkSampledScreen); none: captured rows are whole.
  void SetSampledScreen(std::optional<float> margin) noexcept {
    sampled_screen_ = margin;
  }
  /// Coupled sampling of the next verifications (none: argmax or sampled
  /// rows): every row's prediction is its coupled pick, its logits screened
  /// with the coupled margin, and the greedy tree drafts coupled picks.
  void SetCoupled(std::optional<CoupledSampling> coupled) noexcept {
    coupled_ = coupled;
  }
  /// Guided selection of the next step's verifications (none: not guided):
  /// `state` has accepted the step's current token. Every prediction is the
  /// rule's choice after the drafts before it; one its row does not prove is
  /// kUnresolved, which ends the step there: the session's frontier logits
  /// then give the token (GuidedSelect).
  void SetGuided(const std::optional<Guided>& guided,
                 const sampling::SamplerState& state);
  static constexpr sampling::TokenId kUnresolved =
      static_cast<sampling::TokenId>(kGuidedUnresolved);
  [[nodiscard]] sampling::TokenId ForwardPromptBatch(
      std::span<const sampling::TokenId> prompt_tokens) override;
  [[nodiscard]] sampling::TokenId ForwardToken(sampling::TokenId token_id,
                                               std::uint32_t pos,
                                               bool compute_logits) override;
  void SaveState(std::uint32_t valid_context) override;
  void RestoreState() override;
  [[nodiscard]] std::span<const float> CopyLastLogits() override;
  [[nodiscard]] std::span<const float> CopyVerificationLogits(
      std::size_t row) override;
  [[nodiscard]] std::size_t VocabularySize() const noexcept override;
  [[nodiscard]] speculative::VerificationChunkResult ForwardVerificationChunk(
      std::span<const sampling::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_hidden,
      bool capture_logits) override;
  [[nodiscard]] speculative::TargetVerificationBatch ForwardVerificationBatch(
      std::span<const speculative::TargetVerificationItem> items) override;
  void CommitVerificationChunk(
      std::span<const sampling::TokenId> committed_tokens,
      std::uint32_t start_pos) override;
  [[nodiscard]] sampling::TokenId GetEosTokenId() const noexcept override;
  [[nodiscard]] bool IsStopToken(
      sampling::TokenId token) const noexcept override;
  [[nodiscard]] std::string_view DecodeToken(
      sampling::TokenId token_id) const noexcept override;

  /// Accepts this session's pending verification (no device wait).
  void Settle();

  /// One MTP step of 1 to kMaxVerifyRows rows, a chain or a 4-row tree by
  /// expected time (RunNemoChonkTreeStep). Returns std::nullopt when context
  /// lookup hits (so the caller uses the wider lookup=7 chain) or when tree
  /// verification does not apply.
  [[nodiscard]] std::optional<speculative::SpeculativeVerifier::StepResult>
  TryVerifyGreedyTree(sampling::TokenId current_token, std::uint32_t budget,
                      const GuidedDrafting* guide = nullptr);

private:
  friend class NemoChonkVerifyShared;
  struct Pending {
    std::size_t pos0{0};
    int rows{0};
    int row0{0};           // first row in the shared verification logits
    int keep{0};           // rows to keep (0: all)
    bool screened{false};  // screened logits
  };
  [[nodiscard]] Session& session() const;
  /// Starts a verification pass of `rows` rows from the session's position.
  void BeginPass(std::uint32_t start_pos, std::size_t rows);
  /// Argmax of `rows` device logits rows (the tokenizer's ids), each checked
  /// finite.
  /// Coupled: each row's coupled pick, row r for the token at position
  /// positions[r] (or first_pos + r).
  [[nodiscard]] std::vector<sampling::TokenId> Predictions(
      const float* logits, int rows, std::uint32_t first_pos,
      const std::uint32_t* positions = nullptr);
  /// Predictions of the verification rows `tokens` from `start_pos`.
  [[nodiscard]] std::vector<sampling::TokenId> RowPredictions(
      const float* logits, std::span<const std::int32_t> tokens,
      std::uint32_t start_pos, int mode = 0,
      const std::uint32_t* positions = nullptr);
  /// The screen of this executor's verification rows.
  [[nodiscard]] std::optional<float> VerifyScreen(bool capture_logits) const;
  [[nodiscard]] std::span<const float> HostRow(const float* device_row);

  NemoChonkVerifyShared* shared_;
  NemoChonkSlot* slot_;
  std::optional<Pending> pending_;
  std::optional<float> sampled_screen_;
  std::optional<CoupledSampling> coupled_;
  std::optional<Guided> guided_;
  /// The guided sampler's state, and the position after the last token it
  /// has accepted.
  std::optional<sampling::SamplerState> guided_state_;
  std::uint32_t guided_pos_{0};
  int last_row0_{0};  // the last pass's first row (CopyVerificationLogits)
  std::vector<float> host_;
};

/// Up to Engine::kDraftDepth MTP drafts, a further one only after one the
/// head gives at least Engine::kDraftGate probability. Sampled requests
/// sample each draft from the head's tempered distribution over the
/// kSampledCandidates most likely tokens of its shortlist, the exact sparse
/// rows lossless rejection sampling needs.
class NemoChonkMtpDraftBackend final : public speculative::IDraftBackend {
public:
  static constexpr std::size_t kSampledCandidates = 32;
  NemoChonkMtpDraftBackend(NemoChonkVerifyShared& shared, NemoChonkSlot& slot);

  [[nodiscard]] std::string_view Name() const noexcept override {
    return "nemochonk-mtp";
  }
  /// `prompt_tokens` ends with the request's current token: the one the
  /// verification runs first, at `current_pos`.
  [[nodiscard]] speculative::DraftProposal Propose(
      std::span<const sampling::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens) override;
  [[nodiscard]] speculative::DraftProposal ProposeSampled(
      std::span<const sampling::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
      std::uint64_t* rng_state) override;
  [[nodiscard]] bool SupportsSampledProposals() const noexcept override {
    return true;
  }
  /// Coupled drafts (none: argmax or sampled): a greedy Propose drafts each
  /// step's coupled pick (CoupledDraftStep), gated on its probability.
  void SetCoupled(std::optional<CoupledSampling> coupled) noexcept {
    coupled_ = coupled;
  }
  /// Guided drafts (none: not guided), after `state`, which has accepted the
  /// step's current token.
  void SetGuided(const std::optional<Guided>& guided,
                 const sampling::SamplerState& state) {
    guide_.reset();
    if (guided)
      guide_.emplace(GuidedDrafting{*guided, state, &shared_->tokenizer()});
  }
  [[nodiscard]] const GuidedDrafting* guide() const {
    return guide_ ? &*guide_ : nullptr;
  }
  /// The sessions of one engine draft their MTP steps together
  /// (Engine::MtpDraftLanes), and the pass's rows go to the drafts that add
  /// the most tokens for their time (BatchVerifyPlanner).
  [[nodiscard]] std::vector<speculative::DraftProposal> ProposeBatch(
      std::span<const speculative::DraftProposalRequest> requests) override;

private:
  [[nodiscard]] speculative::DraftProposal Run(
      std::span<const sampling::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
      std::uint64_t* rng_state);
  /// Run up to its MTP steps: the proposal when a lookup (or nothing)
  /// drafts it, else the MTP steps to run, at most `most` (0: none).
  [[nodiscard]] int Begin(std::span<const sampling::TokenId> prompt_tokens,
                          std::uint32_t current_pos, std::uint32_t max_tokens,
                          int most, bool sampled,
                          speculative::DraftProposal& proposal);
  /// Adds an MTP step's draft to `proposal` (greedy: `pick`; sampled: the
  /// kSampledCandidates candidates `top`, `topv`). False: no further step.
  [[nodiscard]] bool TakeGreedy(speculative::DraftProposal& proposal,
                                std::int32_t token, float prob,
                                std::int32_t& last) const;
  [[nodiscard]] bool TakeSampled(speculative::DraftProposal& proposal,
                                 const std::int32_t* top, const float* topv,
                                 float temperature, std::uint64_t* rng_state,
                                 std::int32_t& last) const;

  NemoChonkVerifyShared* shared_;
  NemoChonkSlot* slot_;
  /// Adds a guided MTP step's draft among its candidates (GuidedDraftPick)
  /// and moves the guide's state past it. False: no further step.
  [[nodiscard]] bool TakeGuided(speculative::DraftProposal& proposal,
                                const std::int32_t* ids, const float* logits,
                                std::uint32_t pos, std::int32_t& last);

  std::optional<CoupledSampling> coupled_;
  std::optional<GuidedDrafting> guide_;
};

/// The verifier options of the MTP policy: a fixed depth of `max_drafts`
/// (clamped to 1..Engine::kLookupDepth; MTP chains stop at
/// Engine::kDraftDepth), gated in Propose.
[[nodiscard]] speculative::SpeculativeOptions NemoChonkSpeculativeOptions(
    std::uint32_t max_drafts, std::uint32_t min_drafts);

}  // namespace gufo::models::nemochonk

#endif  // GUFO_MODELS_NEMOCHONK_NANO_NEMOCHONK_SPECULATIVE_HPP_
