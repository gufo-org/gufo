#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ENGINE_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/options.hpp>
#include <gufo/ext/prompt_lookup.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/session_mode.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/draft_vocab/draft_vocab.hpp"
#include "src/families/qwen/qwen4exp_engine/dflash2.hpp"
#include "src/families/qwen/qwen4exp_engine/dflash2_policy.hpp"
#include "src/families/qwen/qwen4exp_engine/mtp_policy.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/families/qwen/vision/encoder.hpp"
#include "src/families/qwen/vision/prompt.hpp"

namespace gufo::core {
class GgufReader;
}

namespace gufo::ext::qwen::qwen4exp {
class Stages;
class WeightSource;
}  // namespace gufo::ext::qwen::qwen4exp

namespace gufo::models::qwen4exp {

inline constexpr std::size_t kDefaultPleShelfBytes =
    std::size_t{128} * 1024 * 1024;

struct ModelWeights;
struct MtpWeights;
struct MtpCandidateLogits;
class ContinuationAdapter;
class ContinuationHooks;
namespace rocm {
class DeviceModel;
class Executor;
class Session;
class SnapshotState;
struct PrefillCheckpoint;
}  // namespace rocm

namespace rocm {
struct Qwen4expOps;
}  // namespace rocm

struct ModelOptions {
  std::uint32_t max_context = 4096;
  /// Zero keeps the legacy unlimited device budget. Positive values are GiB.
  double memory_budget_gb{0.0};
  /// Print SSD/cache/process-memory telemetry after inference.
  bool ssd_stats{false};
  /// Weight learned expert priors during cache victim selection (default off).
  float cache_prior_bias{0.0F};
  /// Expert-cache victim policy: lru, hotness, or decayed (default lru).
  std::string cache_policy{"lru"};
  /// Per-layer expert-cache slots: uniform, skewed, or a JSON profile path.
  /// `skewed` is scaled to the budget-derived slot total.
  std::string cache_slot_profile{"skewed"};
  /// Raw-logit residency bonus for router selection (default off).
  float cache_router_bonus{0.0F};
  /// Keep this many highest-logit experts unbiased by the residency bonus.
  std::uint32_t cache_router_bonus_core{0};
  /// Skip the residency bonus for this many leading layers.
  std::uint32_t cache_router_bonus_skip_layers{0};
  /// Prefetch suppressed non-resident experts that recur across at least this
  /// many MTP verify rows in one decode pass. Zero disables shadow prefetch.
  std::uint32_t shadow_prefetch_streak{0};
  /// Highest unbiased raw-router rank eligible for shadow prefetch.
  std::uint32_t shadow_prefetch_max_rank{1};
  /// Diagnostic: disable provisional intra-pass shadow prefetch and commit
  /// only evidence from the verified prefix.
  bool shadow_accepted_only{false};
  /// Truncate MTP verification to the longest draft prefix whose live
  /// per-draft acceptance confidence reaches this floor. Zero (default)
  /// keeps the full chain verified.
  float mtp_verify_acceptance_floor{0.0F};
  /// Compressed-row PLE shelf size in bytes. Zero disables the shelf.
  std::size_t ple_shelf_bytes{kDefaultPleShelfBytes};
  /// Optional MTP draft sidecar (`mtp-...-shared-*.gguf`). Empty leaves
  /// speculative decoding off.
  std::string mtp_model_path;
  /// Optional DFlash2 draft model (incoai's Q4_K_M GGUF, dflash2.hpp); the
  /// alternative to `mtp_model_path`.
  std::string dflash_model_path;
  /// Maximum proposals per cycle; acceptance history selects the length.
  std::uint32_t max_draft_tokens = kMaxMtpDraftTokens;
  std::string vision_model_path;
  /// Let repeated committed text fill remaining MTP draft slots. Serving and
  /// the benchmark keep it on; the prompt CLI opts in.
  bool prompt_lookup{true};
  /// Fixed serving capacity used by the calibrated MTP cost model. Keeping
  /// it independent of scheduler timing preserves seeded request replay.
  std::uint32_t decode_concurrency = 1;
  /// Physical sessions the memory plan must reserve. Kept separate from the
  /// MTP cost model's `decode_concurrency` calibration so a budgeted model
  /// still reserves its real session count.
  std::uint32_t reserved_sessions = 1;
  /// Static YaRN scaling, derived by the caller (serve, bench) from the
  /// requested context via `RopeScalingForContext`. Empty leaves the
  /// artifact's own setting, which is always off: no GGUF metadata key sets
  /// it today.
  std::optional<RopeScaling> rope_scaling{};
  /// The model this engine runs (required): its geometry, names and the
  /// shared defaults it overrides (model_traits.hpp). Outlives the Model.
  const ModelTraits* traits = nullptr;
  /// The model's per-launch operator table (required; rocm/qwen4exp_ops.hpp
  /// in qwen4exp_kernels). Outlives the Model.
  const rocm::Qwen4expOps* ops = nullptr;
  /// Extra device session capacity the caller reserves for continuation-cache
  /// slots. Text-only callers leave this zero; serve charges cached slots
  /// through its admission ledger.
  std::size_t continuation_cache_bytes{0};
  /// Token-prior prefetch horizon in layers. Two preserves the historical
  /// lookahead; larger values fan priors out to layers 3..N-1.
  std::uint32_t prefetch_layers_ahead{2};
  /// Binary GURT expert-routing trace path; empty disables it.
  std::string dump_routing_path;
  /// Reserve worst-case per-session image state even before an image request.
  /// Text-only callers can disable it; serve keeps it enabled unless budgeted
  /// without an explicit --mmproj.
  bool reserve_vision_session_bytes{true};
};

/// Command-specific defaults for the CLI provider options parsed by
/// ParseModelOptions. Every explicit option overrides its default.
struct ModelOptionDefaults {
  std::string cache_slot_profile{"skewed"};
  std::size_t ple_shelf_bytes{kDefaultPleShelfBytes};
  bool prompt_lookup{true};
  bool reserve_vision_session_bytes{true};
  std::uint32_t prefetch_layers_ahead{2};
  /// DFlash2 ignores the MTP-only acceptance floor (with a warning).
  bool dflash{false};
};

/// Converts and validates the provider options every entry point shares.
/// Ranges are checked before narrowing or multiplying, so a rejected value
/// never reaches ModelOptions in a truncated form.
std::optional<ModelOptions> ParseModelOptions(
    const ext::ParsedOptions& parsed, const ModelOptionDefaults& defaults,
    std::string* error_msg);

/// Validates fields set by typed API callers directly (Model::Load).
bool ValidateModelOptions(const ModelOptions& options, std::string* error_msg);

class Session;
class SessionSnapshot;

/// Gufo-owned API over the ROCm runtime: one resident model, any number of
/// sessions with shared projection batches and independent context state.
class Model final : public std::enable_shared_from_this<Model> {
public:
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  [[nodiscard]] static std::shared_ptr<Model> Load(
      const std::string& model_path, const ModelOptions& options,
      std::string* error_msg = nullptr);
  /// Load with overridden per-layer stages and weight source; a null
  /// argument keeps the GGUF default (stages.hpp, weight_source.hpp).
  [[nodiscard]] static std::shared_ptr<Model> Load(
      const std::string& model_path, const ModelOptions& options,
      std::unique_ptr<ext::qwen::qwen4exp::Stages> stages,
      std::unique_ptr<ext::qwen::qwen4exp::WeightSource> weights,
      std::string* error_msg = nullptr);

  /// The model this engine runs (ModelOptions::traits).
  [[nodiscard]] const ModelTraits& traits() const noexcept {
    return *options_.traits;
  }

  [[nodiscard]] std::unique_ptr<Session> CreateSession(
      core::SessionMode mode, std::uint32_t max_context,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::vector<std::int32_t> Tokenize(std::string_view text) const;
  [[nodiscard]] std::string Decode(std::span<const std::int32_t> tokens) const;
  [[nodiscard]] std::string TokenText(std::int32_t token) const;
  /// Whether the token's text contains a line break.
  [[nodiscard]] bool IsLineBreakToken(std::int32_t token) const;
  /// Whether the token's text is only spaces and tabs.
  [[nodiscard]] bool IsBlankToken(std::int32_t token) const;
  [[nodiscard]] std::int32_t EosToken() const noexcept;
  [[nodiscard]] bool IsStopToken(std::int32_t token) const noexcept;
  [[nodiscard]] std::uint32_t VocabSize() const noexcept;
  [[nodiscard]] std::uint32_t PrefillCapacity() const noexcept;
  [[nodiscard]] std::uint32_t PrefillThroughCapacity() const noexcept;
  /// Rows the next prompt step over `remaining` tokens may take under a
  /// scheduler budget of `budget`: a wide pass when the budget allows more
  /// than a narrow one (no session decodes beside it) and the executor can
  /// map the wide scratch now; otherwise the narrow capacities above.
  [[nodiscard]] std::size_t StepCapacity(std::size_t remaining,
                                         std::size_t budget) const;
  /// The through capacity of that step: the widest single pass it may
  /// take.
  [[nodiscard]] std::size_t StepThrough(std::size_t remaining,
                                        std::size_t budget) const;
  /// The pass widths the cache plans prompt captures around: the widest
  /// passes, which a prompt alone takes when the host has the memory.
  [[nodiscard]] std::size_t PlannedThrough() const noexcept;
  [[nodiscard]] std::size_t PlannedChunk() const noexcept;
  /// The chunk a pass that does not finish its prompt takes at the current
  /// pass width.
  [[nodiscard]] std::size_t PassChunk() const noexcept;
  /// The widest single pass at the current pass width.
  [[nodiscard]] std::size_t PassThrough() const noexcept;
  /// Frees the wide pass scratch; decode steps and the idle scheduler call
  /// it.
  void ReleaseWidePasses() const;
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return options_.max_context;
  }
  [[nodiscard]] bool HasMtp() const noexcept;
  [[nodiscard]] bool HasDflash2() const noexcept { return dflash_ != nullptr; }
  /// Trunk tensors the official GGUF keeps in F32 but this artifact stores
  /// as Q8_0 (see `ExpandedQ8_0Tensors`). The official MTP sidecar ships its
  /// inject as Q8_0, so the draft block is not counted.
  [[nodiscard]] std::size_t ExpandedQ8_0Tensors() const noexcept;
  [[nodiscard]] std::uint32_t DecodeConcurrency() const noexcept {
    return options_.decode_concurrency;
  }
  [[nodiscard]] const ModelOptions& options() const noexcept {
    return options_;
  }
  [[nodiscard]] std::string ModelName() const;
  /// Cache identity the weight source reports; empty for GGUF artifacts,
  /// whose callers hash the reader.
  [[nodiscard]] std::string ArtifactIdentity() const;
  /// WeightSource::DraftIdentity: the bound MTP block's cache identity.
  [[nodiscard]] std::string DraftIdentity() const;
  [[nodiscard]] const Config& config() const noexcept;
  [[nodiscard]] const tokenization::QwenTokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  /// Worst-case private device state, including the configured rollback cap.
  [[nodiscard]] std::size_t SessionBytes(core::SessionMode mode,
                                         std::uint32_t context) const;
  /// The part of SessionBytes() a session maps only as it writes it (K/V
  /// regions); zero without demand mapping.
  [[nodiscard]] std::size_t DemandMappedBytes(core::SessionMode mode,
                                              std::uint32_t context) const;
  [[nodiscard]] std::size_t DeferredScratchBytes() const;
  [[nodiscard]] const std::optional<storage::MemoryBudgetPlan>& MemoryBudget()
      const noexcept {
    return memory_budget_;
  }
  [[nodiscard]] std::string SsdStatsReport() const;
  /// Stage 0: folds a verification cycle's rejected-tail cold demand reads
  /// (expert count, bytes, hard-stall nanoseconds) into the SSD stats.
  void RecordVerifyTailWaste(std::uint64_t cold_experts, std::uint64_t bytes,
                             std::uint64_t stall_nanoseconds) noexcept;
  /// Caps wide copy verification (Executor::LimitCopyRows); call before any
  /// session is created.
  void LimitCopyRows(std::uint32_t rows) noexcept;
  /// Splits the following prefill passes into at most `groups` layer groups
  /// and calls `yield` between them, where other sessions may decode. One
  /// group, or an empty `yield`, restores unsplit passes.
  void SetPrefillYield(std::size_t groups, std::function<void()> yield) const;
  [[nodiscard]] const std::shared_ptr<qwen::vision::Encoder>& VisionEncoder()
      const noexcept {
    return vision_;
  }

private:
  explicit Model(const ModelOptions& options);

  ModelOptions options_;
  std::shared_ptr<storage::SsdStats> ssd_stats_;
  /// Declared first: the weights, device model and stages borrow from it.
  std::unique_ptr<ext::qwen::qwen4exp::WeightSource> source_;
  /// Outlives executor_, which calls it.
  std::unique_ptr<ext::qwen::qwen4exp::Stages> stages_;
  /// Rows of a narrow prompt pass (WeightSource::PreferredPrefillChunk).
  std::uint32_t prefill_chunk_{0};
  std::unique_ptr<ModelWeights> weights_;
  std::unique_ptr<MtpWeights> mtp_weights_;
  std::unique_ptr<Dflash2> dflash_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  // Per token: bit 0 line break, bit 1 blank (filled on first use).
  [[nodiscard]] std::uint8_t TokenShape(std::int32_t token) const;
  mutable std::once_flag token_shapes_once_;
  mutable std::vector<std::uint8_t> token_shapes_;
  std::unique_ptr<NgramTable> ngram_;
  std::unique_ptr<rocm::DeviceModel> device_;
  std::unique_ptr<rocm::Executor> executor_;
  std::shared_ptr<qwen::vision::Encoder> vision_;
  std::optional<storage::MemoryBudgetPlan> memory_budget_;
  MtpBatchController batch_policy_;
  /// MTP drafts may use the small head (draft_vocab.hpp).
  bool draft_subset_{false};
  /// Special tokens at the start of every session's draft table.
  std::uint32_t draft_specials_{0};
  /// Leading output rows the draft head scores (ModelTraits::DraftVocabPrefix).
  std::uint32_t draft_prefix_;
  /// DFlash2: those special tokens, and whether the drafter has the draft
  /// vocabulary.
  std::vector<std::int32_t> d2_specials_;
  bool d2_subset_{false};
  /// Prefix and special tokens: always in the small head.
  [[nodiscard]] bool InDraftSubset(std::int32_t token) const;

  friend class Session;
  friend class ContinuationAdapter;
};

/// One conversation's context. Sync feeds a prompt (reusing whatever prefix
/// the session already holds), Evaluate appends one token, DecodeStep
/// runs a draft-verify cycle. The logits of the last token are kept.
class Session final {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// Makes the session state equal to `prompt`: keeps the longest common
  /// prefix with the current tokens, reprocesses the rest. `next` may name
  /// the tokens the following Sync will append, so their n-gram rows can be
  /// read during this one; it never changes the result.
  [[nodiscard]] bool Sync(std::span<const std::int32_t> prompt,
                          std::string* error_msg = nullptr,
                          std::span<const std::int32_t> next = {});
  /// Prefills through a stable text boundary in the same forward, returning
  /// a checkpoint of that boundary while the live session reaches prompt.
  [[nodiscard]] bool SyncThrough(std::span<const std::int32_t> prompt,
                                 std::uint32_t boundary,
                                 std::unique_ptr<SessionSnapshot>* checkpoint,
                                 std::string* error_msg = nullptr,
                                 double* capture_ms = nullptr);
  /// The same for ascending boundaries anywhere beyond the frontier: each
  /// is captured inside the pass that covers it (at most
  /// rocm::kMaxPassCheckpoints per pass), without splitting it.
  /// `checkpoints` receives one snapshot per boundary.
  [[nodiscard]] bool SyncThrough(
      std::span<const std::int32_t> prompt,
      std::span<const std::uint32_t> boundaries,
      std::vector<std::unique_ptr<SessionSnapshot>>* checkpoints,
      std::string* error_msg = nullptr, double* capture_ms = nullptr);
  [[nodiscard]] bool Evaluate(std::int32_t token,
                              std::string* error_msg = nullptr);
  struct DecodeResult {
    std::vector<std::int32_t> tokens;
    bool stop{false};
    std::vector<sampling::TokenLogprobs> logprobs;
    std::optional<sampling::TokenLogprobs> terminal_logprobs;
  };
  /// Greedy decoding verifies deterministic drafts. Sampled decoding draws
  /// compact MTP proposals and uses target/draft rejection with a residual
  /// correction. Prompt lookup appends copied tokens to the chain as
  /// point-mass proposals. History contains only committed tokens; stochastic
  /// RNG consumption includes proposal and verification draws. A
  /// one-token budget or a model without MTP uses ordinary decoding.
  /// Benchmarks may continue past EOS by setting stop_at_eos to false.
  /// A greedy step prices its drafts as one of `occupancy` decoding requests,
  /// as DecodeBatch does for an unplanned cohort of that width.
  [[nodiscard]] bool DecodeStep(std::size_t max_tokens,
                                sampling::SamplerState& sampler,
                                DecodeResult* result,
                                std::string* error_msg = nullptr,
                                bool stop_at_eos = true,
                                std::uint32_t occupancy = 1);
  struct BatchOutcome {
    bool completed{false};
    std::string error{};
  };
  struct DecodeRequest {
    Session* session;
    std::size_t max_tokens;
    sampling::SamplerState* sampler;
    DecodeResult* result;
    bool stop_at_eos{true};
    BatchOutcome* outcome{nullptr};
  };
  /// A false return may include completed peers. Inspect each outcome; only
  /// sessions whose persistent state was partly mutated become invalid.
  [[nodiscard]] static bool DecodeBatch(std::span<const DecodeRequest> requests,
                                        std::string* error_msg = nullptr);
  struct AdvanceRequest {
    Session* session;
    std::int32_t token;
    BatchOutcome* outcome{nullptr};
  };
  [[nodiscard]] static bool EvaluateBatch(
      std::span<const AdvanceRequest> requests,
      std::string* error_msg = nullptr);
  [[nodiscard]] std::span<const float> Logits() const noexcept {
    return valid_ ? std::span<const float>(logits_) : std::span<const float>{};
  }
  [[nodiscard]] std::uint32_t Position() const noexcept;
  [[nodiscard]] std::uint32_t ContextSize() const noexcept;
  [[nodiscard]] std::span<const std::int32_t> Tokens() const noexcept {
    return valid_ ? std::span<const std::int32_t>(tokens_)
                  : std::span<const std::int32_t>{};
  }
  void Reset();
  /// Cancellation is checked at model, layer and snapshot-copy boundaries.
  void SetCancellationCheck(std::function<bool()> check);
  [[nodiscard]] bool IsValid() const noexcept { return valid_; }
  [[nodiscard]] std::size_t AllocatedBytes() const noexcept;
  /// The account of this session's demand-mapped K/V.
  [[nodiscard]] std::shared_ptr<mem::StateAccount> StateAccount() const;
  void ConfigureVision(std::shared_ptr<const qwen::vision::Prompt> prompt);
  /// A new request reusing cached context starts its own acceptance history.
  void ResetDraftPolicy();

  struct SpeculativeStats {
    std::uint64_t cycles{0};
    std::uint64_t drafted{0};
    /// Draft rows inside the verified prefix (Stage 1; equals drafted when
    /// the verification floor is off).
    std::uint64_t verified{0};
    std::uint64_t accepted{0};
    /// Cycles whose draft scored the small head (draft_vocab.hpp).
    std::uint64_t small_head_cycles{0};
    /// Of drafted/accepted: proposals copied by prompt lookup.
    std::uint64_t lookup{0};
    std::uint64_t lookup_accepted{0};
    /// Stage 0: cold demand expert reads and hard-stall time during
    /// verification, split at the accepted prefix. Rows past the committed
    /// prefix are the rejected tail.
    std::uint64_t prefix_cold_experts{0};
    std::uint64_t prefix_cold_bytes{0};
    std::uint64_t prefix_stall_nanoseconds{0};
    std::uint64_t tail_cold_experts{0};
    std::uint64_t tail_cold_bytes{0};
    std::uint64_t tail_stall_nanoseconds{0};
  };
  [[nodiscard]] const SpeculativeStats& Statistics() const noexcept {
    return stats_;
  }
  /// PLE rows gathered by this execution slot since creation; zero without
  /// a PLE table.
  [[nodiscard]] NgramTotals NgramRowTotals() const noexcept;

  /// Compatibility version; bump on payload or inference arithmetic changes.
  static constexpr std::uint32_t kSnapshotPayloadVersion = 20;
  /// Bytes a snapshot of the current context occupies.
  [[nodiscard]] std::uint64_t SnapshotBytes() const;
  [[nodiscard]] std::uint64_t PrefillCheckpointBytes(
      std::uint32_t position) const;
  /// Captures the whole context and speculative length controller. Mutable
  /// state is copied immediately; append-only cache rows borrow this session
  /// until a rewind, reset, destruction, fork or byte reader needs them.
  enum class SnapshotMode { kBorrowed, kMaterialized };
  [[nodiscard]] std::unique_ptr<SessionSnapshot> SaveSnapshot(
      std::string* error_msg = nullptr,
      SnapshotMode mode = SnapshotMode::kBorrowed) const;
  [[nodiscard]] bool OwnsSnapshot(
      const SessionSnapshot& snapshot) const noexcept;
  /// Replaces this session's context with a snapshot of the same model.
  /// Image snapshots require matching consumed images via ConfigureVision;
  /// the attached prompt may append future images. Pixels are not serialized.
  /// Text snapshots clear images; reattach the request after restoring.
  [[nodiscard]] bool RestoreSnapshot(const SessionSnapshot& snapshot,
                                     std::string* error_msg = nullptr);
  [[nodiscard]] bool RestoreSnapshot(std::span<const std::uint8_t> payload,
                                     std::string* error_msg = nullptr);

private:
  friend class Model;
  friend class ContinuationAdapter;
  Session(std::shared_ptr<Model> model, std::unique_ptr<rocm::Session> session);
  void ResetImpl(bool reuse_mtp);

  /// Receives the index of a boundary and its in-pass checkpoint view, or
  /// null when the live session is at the boundary.
  using PrefillCapture =
      std::function<void(std::size_t, const rocm::PrefillCheckpoint*)>;
  /// `next`, as for Sync, names the tokens the following step appends.
  bool SyncThroughComponents(std::span<const std::int32_t>,
                             std::span<const std::uint32_t>,
                             const PrefillCapture&, std::string*,
                             std::span<const std::int32_t> next = {});
  /// True when `boundaries` ascend strictly beyond the frontier, within
  /// `prompt`.
  bool ValidCheckpointBoundaries(std::span<const std::int32_t> prompt,
                                 std::span<const std::uint32_t> boundaries,
                                 std::string* error_msg) const;

  bool Feed(
      std::span<const std::int32_t> tokens, std::string* error_msg,
      bool prefill = false, std::span<const std::uint32_t> boundaries = {},
      std::vector<std::unique_ptr<SessionSnapshot>>* checkpoints = nullptr,
      double* capture_ms = nullptr, std::span<const std::int32_t> after = {},
      const PrefillCapture& capture = {});
  bool SyncImpl(std::span<const std::int32_t> prompt, std::string* error_msg,
                std::span<const std::uint32_t> boundaries,
                std::vector<std::unique_ptr<SessionSnapshot>>* checkpoints,
                double* capture_ms = nullptr,
                std::span<const std::int32_t> next = {},
                const PrefillCapture& capture = {});
  std::unique_ptr<SessionSnapshot> SaveSnapshotImpl(
      const rocm::Session& state, std::span<const std::int32_t> tokens,
      std::span<const float> logits, std::uint32_t hidden_rows,
      std::string* error_msg, SnapshotMode mode) const;
  bool RestoreSnapshotImpl(std::span<const std::uint8_t> payload,
                           const rocm::SnapshotState* deferred,
                           std::string* error_msg);
  /// Trunk rows the draft block may still read: [hidden_base_, size).
  [[nodiscard]] std::uint32_t KeptHiddenRows() const noexcept;
  bool DraftCatchUp(std::int32_t next_token, bool propose,
                    std::string* error_msg,
                    MtpCandidateLogits* candidates = nullptr,
                    bool draft_subset = false, bool token_output = false);
  bool DraftReplay(std::int32_t next_token, std::vector<std::int32_t>* replay,
                   std::int32_t* hidden_row, std::string* error_msg) const;
  static bool DraftCatchUpBatch(std::span<const AdvanceRequest> requests,
                                std::string* error_msg,
                                std::span<const std::uint8_t> propose = {});
  template<class Request>
  static bool RunIsolatedBatch(std::span<const Request> requests,
                               std::string* error_msg);
  static bool DecodeBatchImpl(std::span<const DecodeRequest> requests,
                              std::string* error_msg);
  static bool EvaluateBatchImpl(std::span<const AdvanceRequest> requests,
                                std::string* error_msg);
  struct PendingDecode;
  bool PrepareDecode(const DecodeRequest& request, PendingDecode* pending,
                     std::string* error_msg, bool defer_head = false,
                     std::optional<std::uint32_t> batch_drafts = {},
                     std::uint32_t occupancy = 1);
  static void AppendDraft(PendingDecode& pending);
  /// Whether the chain ends after its latest neural proposal.
  static bool GateStops(const PendingDecode& pending);
  /// Appends copies within the prepared budget, stopping at EOG when enabled.
  /// `long_match`: a new source needs the sampled match length.
  bool AppendLookup(PendingDecode& pending, bool stop_at_eos,
                    std::size_t minimum = 1, bool require_resume = false,
                    bool long_match = false);
  /// Appends lossless grammar-implied literal tokens within `grammar_cap`.
  bool AppendGrammarDraft(PendingDecode& pending,
                          const sampling::SamplerState& sampler,
                          bool stop_at_eos, std::size_t minimum = 1);
  /// Grammar tokens (0 .. available) worth verifying after DFlash2 drafts.
  [[nodiscard]] std::size_t D2GrammarRows(PendingDecode& pending,
                                          const sampling::SamplerState& sampler,
                                          std::size_t available) const;
  bool FinishDecode(const DecodeRequest& request, const PendingDecode& pending,
                    std::string* error_msg);

  std::shared_ptr<Model> model_;
  std::unique_ptr<rocm::Session> session_;
  std::vector<std::int32_t> tokens_;
  std::vector<float> logits_;
  std::int32_t draft_token_{0};
  float draft_confidence_{1.0F};  ///< the head's probability of draft_token_
  std::vector<float> verify_logits_;
  std::uint32_t hidden_base_{0};  ///< first position whose hidden row is kept
  MtpLengthController draft_length_;
  /// Index of tokens_ for prompt lookup (single-session MTP drafts).
  speculative::PromptLookup<> lookup_;
  /// Verification rows (anchor included) the next copy-only cycle of a
  /// greedy session decoding alone may use; 0 before the first. A copy
  /// accepted whole at this width doubles it up to max_copy_rows(); any
  /// rejected copy returns it to the ordinary verifier width.
  std::uint32_t copy_rows_{0};
  /// Whole copies accepted in a row at copy_rows_ (two widen it).
  std::uint32_t copy_streak_{0};
  /// DFlash2: the request's recent share of accepted copied tokens (decayed
  /// per copy). Below one half, a new copy source must match as long as a
  /// sampled one before it replaces the drafter's proposal.
  float copy_trust_{1.0F};
  SpeculativeStats stats_;
  std::shared_ptr<const qwen::vision::Prompt> image_prompt_;
  [[nodiscard]] std::span<const std::uint8_t> ImageIdentity(
      std::size_t token_count) const;
  bool valid_{true};
  ContinuationHooks* continuation_hooks_{nullptr};
  /// This request's draft vocabulary; the device table follows it.
  speculative::DraftVocab draft_vocab_;
  bool draft_vocab_stale_{false};
  std::vector<std::int32_t> draft_added_;
  /// After the token history is replaced: the table restarts from it.
  void ForgetDraftVocab() noexcept { draft_vocab_stale_ = true; }
  /// Brings the draft table up to the committed tokens.
  bool SyncDraftVocab(std::string* error_msg);
  [[nodiscard]] bool MtpEnabled() const noexcept;

  /// DFlash2 sessions (speculative mode with a DFlash2 drafter): the
  /// drafter's context rings, the model's costs, and the acceptance
  /// calibrations and long-run rates its own widths use (greedy across
  /// requests; sampled per request, so a seeded request replays the same
  /// widths).
  Dflash2::State d2_{};
  Dflash2Costs d2_costs_{model_->traits().dflash2_policy()};
  Dflash2Calibration d2_cal_{model_->traits().dflash2_policy(), false};
  Dflash2Calibration d2_cal_sampled_{model_->traits().dflash2_policy(), true};
  Dflash2Rate d2_rate_{d2_costs_};
  Dflash2Rate d2_rate_sampled_{d2_costs_};
  /// P(every DFlash2 draft survives | its calibrated estimate), observed on
  /// cycles that verify grammar tokens after the drafts.
  Dflash2Calibration d2_chain_cal_{Dflash2ChainPrior()};
  Dflash2Calibration d2_chain_cal_sampled_{Dflash2ChainPrior()};
  /// The same when the last draft is the drafter's own choice (ending a
  /// string, picking a value): observed over / estimated survivals, recent
  /// cycles weighing most, since such guesses succeed or fail by context.
  Dflash2ChainRatio d2_free_{}, d2_free_sampled_{};
  /// Sampled widths learn within the request only.
  void ResetSampledDraftPolicy() {
    d2_cal_sampled_ =
        Dflash2Calibration{model_->traits().dflash2_policy(), true};
    d2_rate_sampled_ = Dflash2Rate{d2_costs_};
    d2_chain_cal_sampled_ = Dflash2Calibration{Dflash2ChainPrior()};
    d2_free_sampled_ = Dflash2ChainRatio{};
    // Whether the drafter guesses where a value ends depends on the request.
    d2_free_ = Dflash2ChainRatio{};
  }
  [[nodiscard]] bool D2Enabled() const noexcept {
    return d2_.memory != nullptr;
  }
  /// Writes the drafter context of the last pass's rows [offset, offset +
  /// keep) (a prompt pass: `prompt`), committed at positions from `pos0`.
  void D2Commit(bool prompt, std::size_t pos0, std::uint32_t keep,
                std::uint32_t offset = 0);
  /// Proposes for `pending` (its anchor at chain[0]); appends the chosen
  /// width of drafts. Batched: DecodeBatchImpl.
  void D2Append(PendingDecode& pending, const Dflash2::Request& rq, int width,
                bool stop_at_eos);
  /// Fills an in-pass checkpoint's drafter window (call after its pass,
  /// before D2Commit): the ring's rows before the pass, then the pass's.
  void D2CheckpointWindow(rocm::PrefillCheckpoint& checkpoint,
                          std::size_t pos0);
  [[nodiscard]] Dflash2::Request D2Request(
      const PendingDecode& pending, const sampling::SamplerState& sampler,
      std::int32_t anchor);
  /// Brings the drafter's draft vocabulary table up to the committed tokens
  /// (SyncDraftVocab's rule); whether a proposal after `anchor` may draft
  /// from the draft vocabulary.
  [[nodiscard]] bool D2DraftSubset(std::int32_t anchor);
  /// One drafter pass for every DFlash2 session of a batched step that
  /// proposes, widths chosen jointly.
  static void D2ProposeBatch(std::span<const DecodeRequest> requests,
                             std::vector<PendingDecode>& pending);
};

/// Immutable session checkpoint. Committed cache rows may still reside in
/// the source session. The complete byte form restores in memory and on disk.
class SessionSnapshot final {
public:
  ~SessionSnapshot();
  SessionSnapshot(const SessionSnapshot&) = delete;
  SessionSnapshot& operator=(const SessionSnapshot&) = delete;
  SessionSnapshot(SessionSnapshot&&) = delete;
  SessionSnapshot& operator=(SessionSnapshot&&) = delete;

  /// Complete payload size, including borrowed rows, for cache admission.
  [[nodiscard]] std::uint64_t SizeBytes() const noexcept { return size_; }
  /// Frozen device storage, counting each shared backing block once.
  /// Borrowed live rows and allocator reservations are excluded.
  [[nodiscard]] std::uint64_t DeviceBytes() const;
  /// Materializes borrowed rows; may throw on a failed device transfer.
  [[nodiscard]] std::span<const std::uint8_t> bytes() const;
  [[nodiscard]] bool CopyTo(std::span<std::uint8_t> destination) const noexcept;

private:
  explicit SessionSnapshot(std::uint64_t size);

  std::shared_ptr<std::uint8_t[]> data_;
  std::uint64_t size_{0};
  std::shared_ptr<rocm::SnapshotState> deferred_;

  friend class Session;
};

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ENGINE_HPP_
