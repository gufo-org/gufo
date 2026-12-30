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
  /// Adds what an instance allocates to `sink`, without allocating.
  static void Count(hip::CountingSink& sink);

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
  /// Coupled picks of this engine's rows (Engine::stream()).
  [[nodiscard]] CoupledPicker& picker() { return picker_; }
  /// The sessions of the next batched verification, drafting or not.
  void SetBatchSessions(std::size_t n) noexcept { batch_sessions_ = n; }
  [[nodiscard]] std::size_t batch_sessions() const { return batch_sessions_; }

private:
  friend class NemoChonkTargetExecutor;
  /// Accepts these executors' pending verifications in one engine call (no
  /// device wait).
  void Settle(std::span<NemoChonkTargetExecutor* const> executors);
  Engine* engine_;
  const ::nemochonk::text::Tokenizer* tok_;
  float* verify_logits_{nullptr};
  std::vector<NemoChonkTargetExecutor*> pending_;
  CoupledPicker picker_;
  std::size_t batch_sessions_{0};
};

/// One session's target. Verification is accepted lazily: the core verifier
/// reads the rows' logits after FinishVerification and only then names the
/// rows it keeps (RestoreState + CommitVerificationChunk), so the engine's
/// Accept runs when that is known: for a batch, once every session of the
/// pass has committed (Settle, SettleAll, or this executor's next pass
/// settle earlier).
class NemoChonkTargetExecutor final
    : public speculative::ISpeculativeTargetExecutor {
public:
  NemoChonkTargetExecutor(NemoChonkVerifyShared& shared, NemoChonkSlot& slot);
  ~NemoChonkTargetExecutor() override;

  void Reset() noexcept override {}
  /// The next verifications' rows go through the request's sampler (else
  /// only their argmax or coupled picks are read). `screen`: what the head
  /// computes of them (NemoChonkSampledScreen); none: whole rows.
  /// `filtered`: the sampler's filters read listed rows (MakeFilteredRows).
  void SetSampled(bool sampled, std::optional<HeadScreen> screen,
                  std::optional<FilteredRows> filtered) noexcept {
    sampled_ = sampled;
    sampled_screen_ = screen;
    filtered_ = filtered;
  }
  /// The verifier reads the rows it samples from where they are, up to the
  /// first rejection (CopyVerificationLogits), and copies no others.
  [[nodiscard]] bool SupportsDeviceResidentSampling() const noexcept override {
    return true;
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
  [[nodiscard]] sampling::TokenId SampleVerificationLogits(
      std::size_t row, sampling::SamplerState& sampler) override;
  [[nodiscard]] speculative::SampledVerificationResult VerifySampledToken(
      std::size_t row, sampling::TokenId draft_token,
      std::span<const sampling::TokenId> draft_candidate_ids,
      std::span<const float> draft_candidate_probabilities,
      double draft_token_probability, sampling::SamplerState& sampler) override;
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

  /// One step of the session alone (RunNemoChonkTreeStep): a copy of its
  /// context, or the MTP head's drafts as a chain or a 4-row tree. Returns
  /// std::nullopt when tree verification does not apply.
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
    bool bounded{false};   // with bounds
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
  /// The tokens of picked rows (`logits`' argmaxes or coupled picks and their
  /// values), each checked finite and in the tokenizer's vocabulary.
  [[nodiscard]] std::vector<sampling::TokenId> CheckedPicks(
      const float* logits, int rows, const std::int32_t* ids,
      const float* values);
  /// Predictions of the verification rows `tokens` from `start_pos`.
  [[nodiscard]] std::vector<sampling::TokenId> RowPredictions(
      const float* logits, std::span<const std::int32_t> tokens,
      std::uint32_t start_pos, int mode = 0,
      const std::uint32_t* positions = nullptr);
  /// The screen of this executor's verification rows.
  [[nodiscard]] std::optional<HeadScreen> VerifyScreen() const;
  [[nodiscard]] std::span<const float> HostRow(const float* device_row);
  /// Lists the last pass's rows of these executors whose samplers read
  /// listed rows, in one launch.
  static void ListRows(NemoChonkVerifyShared& shared,
                       std::span<NemoChonkTargetExecutor* const> executors);
  /// The sampler's distribution over a listed row of the last pass. When the
  /// bounds of its other values do not prove one, from whole rows.
  [[nodiscard]] std::optional<sampling::SamplingDistribution>
  ListedDistribution(std::size_t row, const sampling::SamplerState& sampler);
  /// Whole logits for the last pass's rows, listed again.
  void WholeRows();

  NemoChonkVerifyShared* shared_;
  NemoChonkSlot* slot_;
  std::optional<Pending> pending_;
  bool sampled_{false};
  std::optional<HeadScreen> sampled_screen_;
  std::optional<FilteredRows> filtered_;
  std::vector<ListedRow> listed_;  // the last pass's rows
  std::optional<CoupledSampling> coupled_;
  std::optional<Guided> guided_;
  /// The guided sampler's state, and the position after the last token it
  /// has accepted.
  std::optional<sampling::SamplerState> guided_state_;
  std::uint32_t guided_pos_{0};
  int last_row0_{0};  // the last pass's first row (CopyVerificationLogits)
};

/// MTP drafts as far as they are worth their verification rows
/// (BatchVerifyPlanner), or the tokens that followed the same context before.
/// Sampled requests sample each draft from the head's tempered and filtered
/// distribution over the kSampledCandidates most likely tokens of its
/// shortlist, the exact sparse rows lossless rejection sampling needs.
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
  /// Proposals with the request's sampler: its filters shape sampled drafts.
  [[nodiscard]] speculative::DraftProposal ProposeForRequest(
      const speculative::DraftProposalRequest& request) override;
  /// Coupled drafts (none: argmax or sampled): a greedy step drafts its
  /// coupled pick (CoupledDraftPick).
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
  /// A request up to its MTP steps: the proposal when a lookup (or nothing)
  /// drafts it, else the MTP steps it can run, at most `most` (0: none).
  [[nodiscard]] int Begin(std::span<const sampling::TokenId> prompt_tokens,
                          std::uint32_t current_pos, std::uint32_t max_tokens,
                          int most, bool sampled,
                          speculative::DraftProposal& proposal);
  NemoChonkVerifyShared* shared_;
  NemoChonkSlot* slot_;
  std::optional<CoupledSampling> coupled_;
  std::optional<GuidedDrafting> guide_;
};

/// The verifier options of the MTP policy: at most `max_drafts` drafts
/// (clamped to 1..Engine::kLookupDepth; MTP chains stop at
/// Engine::kDraftDepth). The planners choose how many in Propose and
/// ProposeBatch.
[[nodiscard]] speculative::SpeculativeOptions NemoChonkSpeculativeOptions(
    std::uint32_t max_drafts, std::uint32_t min_drafts);

}  // namespace gufo::models::nemochonk

#endif  // GUFO_MODELS_NEMOCHONK_NANO_NEMOCHONK_SPECULATIVE_HPP_
