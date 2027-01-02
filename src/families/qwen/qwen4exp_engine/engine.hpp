#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ENGINE_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <gufo/ext/prompt_lookup.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/session_mode.hpp>
#include <gufo/ext/text.hpp>
#include <limits>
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
#include "src/families/qwen/qwen4exp_engine/hidden_rows.hpp"
#include "src/families/qwen/qwen4exp_engine/mask_builder.hpp"
#include "src/families/qwen/qwen4exp_engine/mtp_policy.hpp"
#include "src/families/qwen/qwen4exp_engine/screened_row.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/families/qwen/vision/encoder.hpp"
#include "src/families/qwen/vision/prompt.hpp"

namespace gufo::hip {
class DeviceLoraModel;
template<typename T>
class SelectionFeedback;
}  // namespace gufo::hip

namespace gufo::core {
class GgufReader;
}

namespace gufo::ext::qwen::qwen4exp {
class Stages;
class WeightSource;
}  // namespace gufo::ext::qwen::qwen4exp

namespace gufo::distributed {
class TpCommunicator;
}  // namespace gufo::distributed

namespace gufo::models::qwen4exp {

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
  /// Optional MTP draft sidecar (`mtp-...-shared-*.gguf`). Empty leaves
  /// speculative decoding off.
  std::string mtp_model_path;
  /// Optional DFlash2 draft model (incoai's Q4_K_M GGUF, dflash2.hpp); the
  /// alternative to `mtp_model_path`.
  std::string dflash_model_path;
  /// Maximum proposals per cycle; acceptance history selects the length.
  std::uint32_t max_draft_tokens = kMaxMtpDraftTokens;
  std::string vision_model_path;
  /// Fixed serving capacity used by the calibrated MTP cost model. Keeping
  /// it independent of scheduler timing preserves seeded request replay.
  std::uint32_t decode_concurrency = 1;
  /// Sessions the server will create, for the announced memory need only.
  std::uint32_t sessions = 1;
  /// Whether the server registers adapters once the model is loaded, which
  /// the announced memory need does not count.
  bool adapters = false;
  /// Device memory the caller allocates beside this model, for the announced
  /// memory need only.
  std::uint64_t companion_bytes = 0;
  /// Further sessions the caller creates for shared passes when `CanPack()`,
  /// and their context, for the announced memory need only.
  std::uint32_t pack_sessions = 0;
  std::uint32_t pack_context = 0;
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
  /// TP=2: this rank's connected communicator. Each rank then loads its share
  /// of the split weights and every forward sums the split blocks with the
  /// peer. Null runs the whole model on one host.
  std::shared_ptr<gufo::distributed::TpCommunicator> tp_communicator;
};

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
  /// The TP communicator (ModelOptions::tp_communicator); null on one host.
  [[nodiscard]] const std::shared_ptr<gufo::distributed::TpCommunicator>&
  TpCommunicator() const noexcept {
    return options_.tp_communicator;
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
  [[nodiscard]] std::int32_t ThinkEndToken() const noexcept {
    return think_end_token_;
  }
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
  [[nodiscard]] std::uint32_t MaxBatchWidth() const noexcept {
    return DecodeSessionLimit(traits().geometry(), HasDflash2());
  }
  [[nodiscard]] std::uint32_t DecodeConcurrency() const noexcept {
    return options_.decode_concurrency;
  }
  /// Whether the n-gram table serves its rows from memory.
  [[nodiscard]] bool NgramResident() const noexcept {
    return ngram_ && ngram_->Resident();
  }
  /// Keeps the n-gram table resident when its storage is slow and the host
  /// holds it with `host_needed` bytes to spare (ChooseNgramPlacement), and
  /// logs the choice. Call once after load, before any session exists.
  void PlaceNgramTable(std::uint64_t host_needed);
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
  /// Whether text LoRA can target this model. Custom stages or weight
  /// sources require stages that opt in through kTextAdapters.
  [[nodiscard]] bool SupportsTextLora() const noexcept;
  /// Uploads a GGUF adapter declaring only the supported sites.
  /// Throws std::invalid_argument for an unsupported model or adapter.
  ext::TextLoraRegistration RegisterLora(const std::string& path);
  /// A control-vector GGUF steering every trunk layer's mixer and MoE
  /// writes (ablation) or its MoE write (addition).
  ext::TextLoraRegistration RegisterSteering(const std::string& path,
                                             ext::TextAdapterKind kind);
  [[nodiscard]] const hip::DeviceLoraModel& LoraModel() const noexcept {
    return *lora_model_;
  }
  /// Worst-case private device state, including the configured rollback cap.
  [[nodiscard]] std::size_t SessionBytes(core::SessionMode mode,
                                         std::uint32_t context) const;
  /// What the load allocated, in the terms of ext::MemoryNeed: the trunk's
  /// and the draft model's weights, and the executor's buffers with the share
  /// of the GPU runtime. `host` leaves out the sessions' pinned memory.
  struct AllocatedBytes {
    std::uint64_t weights{0};
    std::uint64_t buffers{0};
    std::uint64_t host{0};
  };
  [[nodiscard]] AllocatedBytes Allocated() const noexcept;
  /// The part of SessionBytes() a session maps only as it writes it (K/V
  /// regions); zero without demand mapping.
  [[nodiscard]] std::size_t DemandMappedBytes(core::SessionMode mode,
                                              std::uint32_t context) const;
  [[nodiscard]] std::size_t DeferredScratchBytes() const;
  /// Caps wide copy verification (Executor::LimitCopyRows); call before any
  /// session is created.
  void LimitCopyRows(std::uint32_t rows) noexcept;
  /// Caps reads of copied tokens (Executor::LimitReadRows), likewise.
  void LimitReadRows(std::uint32_t rows) noexcept;
  /// Logs whether long copies are read as a prompt and what that reserves;
  /// `fits` is FitCopyRows' verdict.
  void LogCopyReads(bool fits) const;
  /// Caps the pinned logit rows (Executor::LimitFrontierRows), likewise.
  void LimitFrontierRows(std::uint32_t rows) noexcept;
  [[nodiscard]] std::uint32_t MaxCopyRows() const noexcept;
  /// Splits the following prefill passes into at most `groups` layer groups
  /// and calls `yield` between them, where other sessions may decode. One
  /// group, or an empty `yield`, restores unsplit passes.
  void SetPrefillYield(std::size_t groups, std::function<void()> yield) const;
  /// Whether Session::EncodePack can run prompts of this model together.
  [[nodiscard]] bool CanPack() const;
  [[nodiscard]] const std::shared_ptr<qwen::vision::Encoder>& VisionEncoder()
      const noexcept {
    return vision_;
  }

private:
  explicit Model(const ModelOptions& options);

  ModelOptions options_;
  /// Declared first: the weights, device model and stages borrow from it.
  std::unique_ptr<ext::qwen::qwen4exp::WeightSource> source_;
  /// Outlives executor_, which calls it.
  std::unique_ptr<ext::qwen::qwen4exp::Stages> stages_;
  /// Stages::Hooks(), read once.
  std::uint32_t stage_hooks_{0};
  /// Rows of a narrow prompt pass (WeightSource::PreferredPrefillChunk).
  std::uint32_t prefill_chunk_{0};
  std::unique_ptr<ModelWeights> weights_;
  std::unique_ptr<MtpWeights> mtp_weights_;
  std::unique_ptr<Dflash2> dflash_;
  /// Opens the DFlash2 drafter at `path` over the trunk's embedding and head
  /// rows (dflash2_attach.cpp). Needs the device model and weight source;
  /// `planar_head`: output() becomes planar (DeviceModel::PrepareHead) after
  /// it.
  [[nodiscard]] bool OpenDflash2(const std::string& path, bool planar_head,
                                 std::string* error_msg);
  /// The small draft vocabulary, chosen from the tokenizer before the upload:
  /// what DeviceModel::SetDraftVocab takes, `used` when MTP drafts over it.
  struct DraftVocabulary {
    bool used{false};
    std::vector<std::int32_t> specials;
    std::vector<std::vector<std::int32_t>> groups;
  };
  [[nodiscard]] bool SelectDraftVocabulary(DraftVocabulary* vocabulary,
                                           std::string* error_msg);
  /// The options of this model's executor, but for the TP exchange.
  struct ExecutorSetup;
  [[nodiscard]] ExecutorSetup SetUpExecutor() const;
  /// Bytes the images of one session may take; zero without an encoder.
  [[nodiscard]] std::size_t VisionStateBytes(
      std::uint32_t context) const noexcept;
  /// Reports the memory this load will hold (ext::AnnounceNeed), counted on
  /// `planned` before the upload makes its first allocation.
  void Announce(rocm::DeviceModel& planned, const DraftVocabulary& vocab) const;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::int32_t think_end_token_{-1};
  // Per token: bit 0 line break, bit 1 blank (filled on first use).
  [[nodiscard]] std::uint8_t TokenShape(std::int32_t token) const;
  mutable std::once_flag token_shapes_once_;
  mutable std::vector<std::uint8_t> token_shapes_;
  std::unique_ptr<NgramTable> ngram_;
  std::unique_ptr<rocm::DeviceModel> device_;
  std::unique_ptr<rocm::Executor> executor_;
  std::shared_ptr<qwen::vision::Encoder> vision_;
  MtpBatchController batch_policy_;
  // A mixed pass must never train its first lane's timing history.
  MtpBatchController mixed_policy_;
  /// Set by the first mixed pass; a restored chain can then be a mixed one.
  bool mixed_decoded_{false};
  MaskBuilder mask_builder_;
  /// MTP drafts may use the small head (draft_vocab.hpp).
  bool draft_subset_{false};
  /// Special tokens at the start of every session's draft table.
  std::uint32_t draft_specials_{0};
  /// MTP: the draft table's on-demand extension groups
  /// (ModelTraits::DraftExtension) by token ID: the bit of the group holding
  /// it, and the bits of the groups it triggers.
  std::vector<std::uint16_t> draft_extension_group_;
  std::vector<std::uint16_t> draft_extension_widens_;
  /// DraftVocab's view of the groups.
  struct DraftExtensionSet {
    const std::vector<std::uint16_t>* group;
    const std::vector<std::uint16_t>* widens;
    [[nodiscard]] std::uint32_t Group(std::int32_t id) const noexcept {
      return At(*group, id);
    }
    [[nodiscard]] std::uint32_t Widens(std::int32_t id) const noexcept {
      return At(*widens, id);
    }
    [[nodiscard]] static std::uint32_t At(
        const std::vector<std::uint16_t>& bits, std::int32_t id) noexcept {
      return id >= 0 && static_cast<std::size_t>(id) < bits.size()
                 ? bits[static_cast<std::size_t>(id)]
                 : 0;
    }
  };
  [[nodiscard]] DraftExtensionSet draft_extension() const noexcept {
    return {&draft_extension_group_, &draft_extension_widens_};
  }
  /// Leading output rows the draft head scores (ModelTraits::DraftVocabPrefix).
  std::uint32_t draft_prefix_;
  /// DFlash2: those special tokens, and whether the drafter has the draft
  /// vocabulary.
  std::vector<std::int32_t> d2_specials_;
  bool d2_subset_{false};
  /// Prefix and special tokens: always in the small head.
  [[nodiscard]] bool InDraftSubset(std::int32_t token) const;
  /// Loaded without custom stages or a custom weight source.
  bool builtin_traversal_{false};
  bool text_lora_traversal_{false};
  bool base_metadata_unreadable_{false};
  /// Request adapter state (the extension's device LoRA runtime), held by
  /// pointer so this header needs no HIP declarations.
  std::unique_ptr<hip::DeviceLoraModel> lora_model_;
  /// Draft widths of batched cycles whose target applies request adapters.
  std::unique_ptr<hip::SelectionFeedback<MtpBatchController>>
      adapted_batch_policy_;

  friend class Session;
  friend class ContinuationAdapter;
  friend struct LoraTestAccess;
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
  /// Runs `prompt` from position zero for its hidden states alone: `sink`
  /// receives every row, in order, one call per pass, and no output head
  /// runs. For autoregressive sessions on one host. It leaves the session
  /// without a frontier: the next Sync starts over.
  [[nodiscard]] bool Encode(std::span<const std::int32_t> prompt,
                            const HiddenSink& sink,
                            std::string* error_msg = nullptr);
  struct EncodeItem {
    Session* session;
    std::span<const std::int32_t> prompt;
    const HiddenSink* sink;
    /// Why this prompt alone failed (cancelled, its image or its sink); empty
    /// when it is done. Its sink may have run.
    std::string error{};
  };
  /// Encode for several sessions of one model in one shared pass: up to eight
  /// prompts of PrefillThroughCapacity() rows together, without adapters, on
  /// a model that CanPack(). Every sink receives the bits Encode gives it,
  /// also when another prompt fails. False when the whole pass failed.
  [[nodiscard]] static bool EncodePack(std::span<EncodeItem> items,
                                       std::string* error_msg = nullptr);
  [[nodiscard]] bool Evaluate(std::int32_t token,
                              std::string* error_msg = nullptr);
  /// Announces that the caller evaluates `token` next and selects from its
  /// row with `sampler` once that has accepted it: the pass may then screen
  /// the output head. Select() reads such a row; Logits() still returns the
  /// full one.
  void ExpectSelection(const sampling::SamplerState& sampler,
                       std::int32_t token);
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
                                std::uint32_t occupancy = 1,
                                std::optional<std::uint32_t> drafts = {});
  /// The draft count DecodeStep would choose for these arguments, if it
  /// drafts; a TP=2 peer runs the step with this count (DecodeStep's
  /// `drafts`), so both ranks verify chains of the same width.
  [[nodiscard]] std::optional<std::uint32_t> PlanDecode(
      std::size_t max_tokens, const sampling::SamplerState& sampler,
      std::uint32_t occupancy = 1) const;
  struct BatchOutcome {
    bool completed{false};
    std::string error{};
    /// What the failure threw, when it threw: its type tells a constraint's
    /// runtime failure, which a TP=2 peer meets too, from this rank's own.
    std::exception_ptr exception{};
  };
  struct DecodeRequest {
    Session* session;
    std::size_t max_tokens;
    sampling::SamplerState* sampler;
    DecodeResult* result;
    bool stop_at_eos{true};
    BatchOutcome* outcome{nullptr};
    /// The draft count to run (PlanDecode's, possibly a peer's) in place of
    /// this session's own choice; a batch's shared plan overrides it.
    std::optional<std::uint32_t> drafts{};
  };
  /// A false return may include completed peers. Inspect each outcome; only
  /// sessions whose persistent state was partly mutated become invalid.
  [[nodiscard]] static bool DecodeBatch(std::span<const DecodeRequest> requests,
                                        std::string* error_msg = nullptr);
  /// DecodeBatch with a given batch plan (PlanBatch's, possibly a peer's) in
  /// place of the timing-based one: none runs each request with its own
  /// `drafts`.
  [[nodiscard]] static bool DecodeBatchPlanned(
      std::span<const DecodeRequest> requests,
      std::optional<std::uint32_t> plan, std::string* error_msg = nullptr);
  /// The draft count a batch of these requests would share, from measured
  /// cycle timings; none when its members plan alone (sampled, no drafter).
  [[nodiscard]] static std::optional<std::uint32_t> PlanBatch(
      std::span<const DecodeRequest> requests);
  struct AdvanceRequest {
    Session* session;
    std::int32_t token;
    BatchOutcome* outcome{nullptr};
  };
  [[nodiscard]] static bool EvaluateBatch(
      std::span<const AdvanceRequest> requests,
      std::string* error_msg = nullptr);
  /// The frontier's full logits; empty before a successful sync, or when a
  /// screened row cannot be completed (CompleteLogits).
  [[nodiscard]] std::span<const float> Logits() const {
    return valid_ && CompleteLogits(nullptr) ? std::span<const float>(logits_)
                                             : std::span<const float>{};
  }
  /// `sampler`'s next token from the frontier's logits, or from its screened
  /// row when that decides it. Throws without logits.
  [[nodiscard]] std::int32_t Select(sampling::SamplerState& sampler) const;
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
  /// Applies `selection` (null or empty: stock) to every following target
  /// pass. A changed selection invalidates a populated context, which the
  /// next Sync replays; an equivalent one keeps it. The draft heads keep
  /// their original weights. Returns whether this call invalidated the
  /// context.
  bool InstallLora(std::shared_ptr<const ext::TextLoraSelection> selection);

  struct SpeculativeStats {
    std::uint64_t cycles{0};
    std::uint64_t drafted{0};
    std::uint64_t accepted{0};
    /// Cycles whose draft scored the small head (draft_vocab.hpp).
    std::uint64_t small_head_cycles{0};
    /// Of drafted/accepted: proposals copied by prompt lookup.
    std::uint64_t lookup{0};
    std::uint64_t lookup_accepted{0};
  };
  [[nodiscard]] const SpeculativeStats& Statistics() const noexcept {
    return stats_;
  }
  /// PLE rows gathered by this execution slot since creation; zero without
  /// a PLE table.
  [[nodiscard]] NgramTotals NgramRowTotals() const noexcept;

  /// Compatibility version; bump on payload or inference arithmetic changes.
  static constexpr std::uint32_t kSnapshotPayloadVersion = 21;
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
  friend struct LoraTestAccess;
  Session(std::shared_ptr<Model> model, std::unique_ptr<rocm::Session> session);
  void ResetImpl(bool reuse_scratch);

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
                    bool draft_subset = false);
  bool DraftReplay(std::int32_t next_token, std::vector<std::int32_t>* replay,
                   std::int32_t* hidden_row, std::string* error_msg) const;
  static bool DraftCatchUpBatch(std::span<const AdvanceRequest> requests,
                                std::string* error_msg,
                                std::span<const std::uint8_t> propose = {});
  template<class Request>
  static bool RunIsolatedBatch(
      std::span<const Request> requests, std::string* error_msg,
      const std::optional<std::uint32_t>* plan = nullptr);
  /// `plan`, when given, replaces the batch's timing-based plan.
  static bool DecodeBatchImpl(std::span<const DecodeRequest> requests,
                              const std::optional<std::uint32_t>* plan,
                              std::string* error_msg);
  static bool EvaluateBatchImpl(std::span<const AdvanceRequest> requests,
                                std::string* error_msg);
  struct PendingDecode;
  bool PrepareDecode(const DecodeRequest& request, PendingDecode* pending,
                     std::string* error_msg, bool defer_head = false,
                     std::optional<std::uint32_t> batch_drafts = {},
                     std::uint32_t occupancy = 1);
  static void AppendDraft(PendingDecode& pending);
  /// Whether the chain ends before its next neural proposal. Decided before
  /// the proposal is drawn: a sampled chain's length may depend only on the
  /// tokens already in it.
  static bool SkipsDraft(PendingDecode& pending);
  /// Whether the chain ends after its latest neural proposal.
  static bool GateStops(const PendingDecode& pending);
  /// Appends copies within the prepared budget, stopping at EOG when enabled.
  /// `long_match`: a new source needs the sampled match length.
  bool AppendLookup(PendingDecode& pending, bool stop_at_eos,
                    std::size_t minimum = 1, bool require_resume = false,
                    bool long_match = false);
  static void AppendCopied(PendingDecode& pending, std::int32_t token);
  /// A copy from view_tokens_ (ExtendLineView) starting at `start`.
  bool AppendViewLookup(PendingDecode& pending, std::size_t start,
                        bool stop_at_eos, std::size_t minimum);
  /// A step without drafts: verifies the grammar's forced tokens after the
  /// anchor, at most `cap` rows in all.
  void AppendForcedSpan(PendingDecode& pending,
                        const sampling::SamplerState& sampler, bool stop_at_eos,
                        std::size_t cap);
  /// Appends lossless grammar-implied literal tokens within `grammar_cap`.
  bool AppendGrammarDraft(PendingDecode& pending,
                          const sampling::SamplerState& sampler,
                          bool stop_at_eos, std::size_t minimum = 1);
  /// Grammar tokens (0 .. available) worth verifying after DFlash2 drafts.
  [[nodiscard]] std::size_t D2GrammarRows(PendingDecode& pending,
                                          const sampling::SamplerState& sampler,
                                          std::size_t available);
  bool FinishDecode(const DecodeRequest& request, const PendingDecode& pending,
                    std::string* error_msg);
  /// Digest of the installed adapter selection, empty for stock. Snapshots
  /// carry it and restore only under the same selection.
  [[nodiscard]] std::span<const std::uint8_t> LoraIdentity() const noexcept;
  /// The batched draft policy of this session's target (stock or adapted).
  /// Shared by the model's sessions, so decode calls on one model are
  /// serialized, as for the stock policy.
  [[nodiscard]] MtpBatchController& BatchPolicy() const;
  static MtpBatchController& CohortPolicy(std::span<const DecodeRequest>);
  /// The greedy DFlash2 calibration and long-run rate of this session's
  /// target.
  [[nodiscard]] Dflash2Calibration& D2Calibration();
  /// What the width rules take for a proposal: writes a value per draft to
  /// `p` and returns the calibration that maps them to its chance to be
  /// accepted.
  [[nodiscard]] const Dflash2Calibration& D2Chances(
      const Dflash2::Request& rq, std::array<float, Dflash2::kMaxDraft>& p);
  [[nodiscard]] Dflash2Calibration& D2ChainCalibration();
  [[nodiscard]] Dflash2Rate& D2Rate();

  std::shared_ptr<Model> model_;
  std::unique_ptr<rocm::Session> session_;
  std::vector<std::int32_t> tokens_;
  // The storage lives with the session. The view selects a retained row of
  // the native pinned frontier, or this fallback row when not pinned.
  std::vector<float> host_logits_;
  std::span<float> logits_;
  // The unpenalized winner belongs to this row, not to the sampler.
  // Replacing the row, including on restore, invalidates it.
  std::optional<std::int32_t> frontier_argmax_;
  [[nodiscard]] float* MutableLogits() noexcept;

  /// A decode step may screen the frontier's logits (rocm::Executor::Forward's
  /// `screen`): logits_screened_ then names that pass and logits_screened_row_
  /// its row, which screened_row_ holds in place of logits_.
  /// CompleteLogits() reads the full row, also for const readers.
  /// MutableLogits() resets logits_screened_ to 0.
  mutable std::uint64_t logits_screened_{0};
  std::uint32_t logits_screened_row_{0};
  ScreenedRow screened_row_;
  /// This session's row `row` of `pass` (0: not screened), `offset` rows into
  /// a batch, becomes the frontier.
  void KeepScreenedRow(std::uint64_t pass, std::uint32_t row,
                       std::uint32_t offset = 0);
  /// `select`'s choice from `screened`, row `row` of screened pass `pass`, or
  /// from the logits of the tokens the grammar allows; nullopt when only the
  /// full row decides.
  template<typename T>
  [[nodiscard]] std::optional<T> DecideScreened(
      std::optional<T> (*select)(const sampling::SamplerState&,
                                 const ScreenedRow&),
      const sampling::SamplerState& sampler, const ScreenedRow& screened,
      std::uint64_t pass, std::uint32_t row) const;
  /// Select()'s token when the frontier is a screened row that decides it.
  [[nodiscard]] std::optional<std::int32_t> SelectScreened(
      sampling::SamplerState& sampler) const;
  /// The token SamplerState::Sample returns for the full row, with its draw,
  /// when `screened` decides it (DecideScreened).
  [[nodiscard]] std::optional<sampling::TokenId> DrawScreened(
      sampling::SamplerState& sampler, const ScreenedRow& screened,
      std::uint64_t pass, std::uint32_t row) const;
  /// The screen plan of the rows after each token of `chain` (PlanScreen);
  /// starts building the grammar masks it lacks.
  [[nodiscard]] std::optional<ScreenPlan> PlanSelections(
      const sampling::SamplerState& sampler,
      std::span<const std::int32_t> chain);
  std::shared_future<void> masks_built_;  ///< those masks
  /// ExpectSelection's plan for the next evaluated token.
  std::optional<ScreenPlan> expected_selection_;
  /// Replaces a screened logits_ row with the full head's; true when it is
  /// full.
  [[nodiscard]] bool CompleteLogits(std::string* error_msg) const;
  std::int32_t draft_token_{0};
  float draft_confidence_{1.0F};  ///< the head's probability of draft_token_
  std::vector<float> verify_logits_;
  std::uint32_t hidden_base_{0};  ///< first position whose hidden row is kept
  // A deferred chain can outlive the controller's last observation.
  struct CatchUp {
    enum Origin { kHomogeneous, kMixed, kUnknown } origin{kHomogeneous};
    std::uint32_t drafts{0};  // Shared plan for kMixed, including zero.
  };
  CatchUp catch_up_;
  void RestoreCatchUp() noexcept;
  MtpLengthController draft_length_;
  /// Index of tokens_ for prompt lookup (single-session MTP drafts).
  speculative::PromptLookup<> lookup_;
  /// The prompt's numbered lines (tool output such as `cat -n`) as an answer
  /// copying them writes them: without their line numbers, retokenized
  /// (speculative::WithoutLineNumbers). Greedy copies also look here; a
  /// negative token separates blocks. Rebuilt from tokens_ when needed, so
  /// snapshots carry no state for it.
  speculative::PromptLookup<> view_lookup_;
  std::vector<std::int32_t> view_tokens_;
  std::size_t view_scanned_{0};
  std::int32_t view_last_{-1};
  void ClearLineView();
  void ExtendLineView();
  /// Cached position of the first `</think>` committed in the current request
  /// (at or after `lookup_`'s `request_start`), recomputed lazily from
  /// `tokens_` so snapshots need no extra state.
  [[nodiscard]] std::size_t SampledLookupSourceEnd();
  void ResetThinkCloseCache() noexcept {
    think_scan_request_start_ = speculative::PromptLookup<>::kNoState;
    think_scan_pos_ = 0;
    think_close_pos_ = std::numeric_limits<std::size_t>::max();
  }
  std::size_t think_close_pos_{std::numeric_limits<std::size_t>::max()};
  std::size_t think_scan_pos_{0};
  std::uint32_t think_scan_request_start_{
      speculative::PromptLookup<>::kNoState};
  /// Verification rows (anchor included) the next copy-only cycle of a
  /// greedy session decoding alone may use; 0 before the first. Copies
  /// accepted whole widen it (ObserveCopyWidth); any rejected copy returns it
  /// to the ordinary verifier width.
  std::uint32_t copy_rows_{0};
  /// Copies are read as a prompt pass once a request has copied this many
  /// tokens and its copies are this long in the mean: below, decode passes of
  /// eight rows are as fast. A pass's fixed part costs as much as
  /// kCopyReadFixed rows (170 ms and 1.25 ms per row, 35B-A3B on a Radeon
  /// 780M). Other chips may use it too: with half or twice the ratio, a read
  /// loses 6 % more time to its fixed part and rejected rows together.
  static constexpr std::uint32_t kCopyReadFrom = 24;
  static constexpr float kCopyReadMean = 32.0F;
  static constexpr float kCopyReadFixed = 136.0F;
  /// Rows a copy of this request may read at once, or 0.
  [[nodiscard]] std::uint32_t ReadRows(
      const sampling::SamplerState& sampler) const;
  /// The same for the next cycle, with the memory of the read taken.
  [[nodiscard]] std::uint32_t PrepareCopyRead(
      const sampling::SamplerState& sampler);
  /// Verifies `chain` as a prompt pass (Executor::ReadCopies).
  bool ReadCopyChain(const sampling::SamplerState& sampler,
                     std::span<const std::int32_t> chain,
                     std::string* error_msg);
  /// The frontier after a read whose row `row` is the last kept one.
  void KeepCopiedRow(std::uint64_t pass, std::uint32_t row);
  /// Sets the width of the next copy-only cycle from one of `rows` rows that
  /// kept `keep`.
  void ObserveCopyWidth(std::uint32_t rows, std::uint32_t keep,
                        const sampling::SamplerState& sampler);
  /// Forgets what the request's copies showed.
  void ResetCopies();
  /// The request's tokens from copies and the copies that broke off, on top
  /// of one of kCopyPrior tokens.
  static constexpr float kCopyPrior = 96.0F;
  std::uint32_t copy_tokens_{0};
  std::uint32_t copy_breaks_{0};
  /// Whole copies accepted in a row at copy_rows_ (two widen it).
  std::uint32_t copy_streak_{0};
  /// The request's recent share of accepted copied tokens (decayed per copy).
  /// Below one half, a new copy source no longer replaces a sampled request's
  /// neural proposal, and with DFlash2 a greedy one's only at the length a
  /// sampled one needs.
  float copy_trust_{1.0F};
  /// The request has verified a copy.
  bool copied_{false};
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
  /// Table slots the draft extension duplicates (SyncDraftVocab).
  std::vector<std::uint32_t> draft_covered_;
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
  /// Greedy DFlash2 acceptance, chain calibration and long-run rate under
  /// one adapter selection, so a request's widths never depend on another
  /// selection's history, stock included (d2_cal_ and d2_rate_ are the stock
  /// ones).
  struct D2Estimates {
    Dflash2Calibration cal, chain_cal;
    Dflash2Rate rate;
  };
  std::unique_ptr<hip::SelectionFeedback<D2Estimates>> d2_adapted_;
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
