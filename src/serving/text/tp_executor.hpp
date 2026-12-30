#ifndef GUFO_SERVER_TP_EXECUTOR_HPP_
#define GUFO_SERVER_TP_EXECUTOR_HPP_

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "src/ext/text_tp.hpp"
#include "src/runtime/cache/tp_peer_store.hpp"
#include "src/serving/text/expert_cache_grant.hpp"
#include "src/serving/text/text_lora.hpp"
#include "src/serving/text/text_model_runner.hpp"
#include "src/serving/text/tp_bulk.hpp"
#include "src/serving/text/tp_control.hpp"

namespace gufo::server {

/// Running digest of the model calls one TP2 request made and their results.
///
/// Rank 0 adds each call as it runs it and rank 1 as it executes the same
/// instruction, through the same functions below, so a difference means the
/// ranks ran different calls or got different results. FNV-1a detects
/// accidents; it is not meant to resist an adversary.
class TpExecutionDigest {
public:
  void Add(std::uint64_t value) noexcept;
  void Add(std::span<const TextRunnerToken> tokens) noexcept;
  [[nodiscard]] std::uint64_t value() const noexcept { return value_; }

private:
  std::uint64_t value_{0xcbf29ce484222325ULL};
};

/// The instruction's operation and arguments, before the call runs. The index
/// and the `kEnd` digest are transport fields and are not part of the digest.
void DigestTpCall(TpExecutionDigest& digest, const TpInstruction& instruction,
                  std::span<const TextRunnerToken> prefill_prompt = {});
/// What a call produced, including the state's checkpoint position after it.
void DigestTpPrefill(TpExecutionDigest& digest, const TextPrefillStep& step,
                     std::size_t checkpoint);
void DigestTpAdvance(TpExecutionDigest& digest, std::size_t checkpoint);
void DigestTpDecode(TpExecutionDigest& digest, const TextDecodeStep& step,
                    std::size_t checkpoint);
/// A call that threw. Both ranks record a deterministic failure identically.
void DigestTpFailure(TpExecutionDigest& digest);

bool TpCacheAcknowledged(TpInstructionOp op) noexcept;

/// Where rank 0's instructions go: the control channel in production, a
/// capture in tests.
class TpInstructionSink {
public:
  virtual ~TpInstructionSink() = default;
  virtual void Synchronize(std::uint64_t sequence, TpInstruction instruction,
                           const std::function<void()>& local) = 0;
  /// Sends one instruction for `sequence` (zero for one that belongs to no
  /// single request) and assigns its channel-wide index, stored in `*index`.
  [[nodiscard]] virtual bool Send(std::uint64_t sequence,
                                  TpInstruction instruction,
                                  std::uint64_t* index, std::string* error) = 0;
  /// Rank 0 found the pair broken: stop the channel, so whatever waits on
  /// rank 1 fails now. Must not call back into the runner.
  virtual void Fail(const std::string& /*reason*/) noexcept {}
};

class TpControlInstructionSink final : public TpInstructionSink {
public:
  explicit TpControlInstructionSink(std::shared_ptr<TpControlChannel> channel,
                                    std::shared_ptr<TpResponseBroker> broker)
      : channel_(std::move(channel)), broker_(std::move(broker)) {}
  void Synchronize(std::uint64_t sequence, TpInstruction instruction,
                   const std::function<void()>& local) override;
  void Fail(const std::string& reason) noexcept override;

  [[nodiscard]] bool Send(std::uint64_t sequence, TpInstruction instruction,
                          std::uint64_t* index, std::string* error) override;

private:
  std::shared_ptr<TpControlChannel> channel_;
  std::shared_ptr<TpResponseBroker> broker_;
  std::mutex mutex_;
  std::uint64_t next_index_{0};
};

/// The collective scope of one model call. Both ranks bind the channel-wide
/// index of the call's instruction around it, so an exchange of one call can
/// never pair with an exchange of another, whichever requests are open.
/// Serving binds the communicator's operation scope; tests without one pass
/// none. A call that fails on one rank (it threw) calls `Abort` instead of
/// `End`: the peer may wait in an exchange this rank never makes, and the
/// abort fails it at once rather than at the transport's exchange timeout.
/// An abort leaves the pair unable to run collectives, so the next call's
/// `Begin` fails and breaks the pair.
class TpCallScope {
public:
  virtual ~TpCallScope() = default;
  [[nodiscard]] virtual bool Begin(std::uint64_t index, std::string* error) = 0;
  [[nodiscard]] virtual bool End(std::uint64_t index, std::string* error) = 0;
  virtual void Abort(std::string reason) noexcept = 0;
};

/// Names the TP2 request a scheduled request belongs to. Serving passes it as
/// the request's prompt context, so `TpMirroredRunner::SetPromptContext`, which
/// the pool calls when it leases a state to the request, binds the state's
/// model calls to the request.
///
/// It keeps the defaults of `TokenizationIndependent` and `Realigned`, so the
/// cache never rewrites a replayed answer to a live frontier's tokens (#1154)
/// under TP: rank 1 prefills from the prompt tokens of the request's command,
/// which rank 0 sends when it submits the request, before its scheduler
/// aligns the prompt, and a rewrite would leave the ranks with different
/// prompts. A TP pair therefore reuses less of such a replay than one host.
struct TpRequestContext final : TextPromptContext {
  explicit TpRequestContext(
      std::uint64_t sequence,
      std::shared_ptr<const TextPromptContext> images = {})
      : sequence(sequence), images(std::move(images)) {
    if (this->images != nullptr) {
      cache_identity = this->images->cache_identity;
      cache_prefixes = this->images->cache_prefixes;
    }
  }
  std::uint64_t sequence;
  /// The request's own prompt context from `PreparePrompt` (its images), which
  /// the model sees; rank 1 receives it with the request.
  std::shared_ptr<const TextPromptContext> images;
};

/// Rank 0's runner in a TP2 pair.
///
/// Runs every call on the wrapped runner. Just before each call that changes
/// model state it sends the call to rank 1 as an instruction, so rank 1 makes
/// the same call on the same state while rank 0 makes it; both then meet in the
/// call's exchanges. Selection (`SelectNext`, `PreviewFirstToken`) reads only
/// logits and stays local. The scheduler above is unchanged, so its stop,
/// cancellation and length decisions reach rank 1 simply as the calls rank 0
/// no longer makes. Several requests may be open: each call belongs to the
/// request whose state it runs on, and a batched call to all of its members.
///
/// Rank 0's component cache owns both ranks' checkpoints: its adapter presents
/// rank 1's state as further components holding references into rank 1's own
/// store (`PairAdapter`, `TpPeerStore`), so rank 1's half stays on rank 1.
/// Cache operations that change a slot are acknowledged before the next
/// forward on it. It never
/// forwards a request's cancellation check to the model session: a session
/// aborting between layers would strand rank 1 inside an exchange, so
/// cancellation acts only between calls, where the scheduler already checks.
///
/// A request may reuse what another computed before rank 1 judged it; it then
/// fails if rank 1 rejects that producer (`AwaitDependencies`), and nothing a
/// rejected request left is reused (`CanContinue`, and a checkpoint's producer
/// at restore), so a disagreement never spreads through the cache.
class TpMirroredRunner final
    : public TextModelRunner,
      public ext::experimental::TpTextRunner,
      public std::enable_shared_from_this<TpMirroredRunner> {
public:
  /// Reads rank 1's cache components from `bulk`, so rank 1's `TpExecutor`
  /// must be coming up meanwhile; it throws when they do not arrive within
  /// the pair's `link.load_timeout`, the bound rank 0 gives rank 1 to load
  /// its model. Rank 1's halves of checkpoints stay in rank 1's store; `bulk`
  /// carries their completions and releases.
  TpMirroredRunner(std::shared_ptr<TextModelRunner> inner,
                   std::shared_ptr<TpInstructionSink> sink,
                   std::shared_ptr<TpBulkSocket> bulk,
                   const TpLinkOptions& link,
                   std::shared_ptr<TpCallScope> scope = {});
  ~TpMirroredRunner() override;

  /// Rank 0, stopping after its cache is gone: sends the bulk notices still
  /// queued and closes the bulk connection, so rank 1 knows it holds every
  /// notice once it reads the connection's end. Later notices are dropped.
  void EndBulk() noexcept;

  /// Opens `sequence`, the request rank 1 was just told about. Its model calls
  /// are those on the state the pool leases to it, which `SetPromptContext`
  /// binds to the request through its `TpRequestContext`.
  /// `constraint_mirrored`: the request's constraint source went to rank 1,
  /// which rebuilds the constraint or breaks the pair. Its multi-token cycles
  /// are then mirrored like an unconstrained request's, and the constraint's
  /// runtime failures end a call on both ranks instead of breaking the pair.
  void BeginRequest(std::uint64_t sequence, bool constraint_mirrored = false,
                    bool lora_mirrored = false);
  /// Withdraws `sequence` after `BeginRequest` when rank 1 was never told
  /// about it: no model call was made, nothing is sent, and nothing of it
  /// is kept (it is no rejected producer).
  void CancelRequest(std::uint64_t sequence) noexcept;
  /// Sends `kEnd` with the request's instruction count and digest and
  /// releases its state. Returns false when the send failed.
  [[nodiscard]] bool EndRequest(std::uint64_t sequence, std::string* error);
  /// Records rank 1's verdict on an ended request, which must include
  /// `AwaitDependencies`. A state it left is not reused once rank 1 disagreed.
  void Settle(std::uint64_t sequence, bool agreed);
  /// Waits for the verdicts on the requests whose state `sequence` reused
  /// before their verdict arrived, however long those requests stay open;
  /// false when rank 1 rejected one, or a verdict did not arrive in time after
  /// its request ended. The request then fails too.
  [[nodiscard]] bool AwaitDependencies(std::uint64_t sequence) const;
  /// How long an ended producer's verdict may take. For tests.
  void SetDependencyGrace(std::chrono::milliseconds grace) {
    const std::lock_guard<std::mutex> lock(mutex_);
    dependency_grace_ = grace;
  }
  /// Why the instruction channel failed, or empty while it works.
  [[nodiscard]] std::string Failure() const;
  /// Tells rank 1 the backing this rank's cache committed, once the cache
  /// exists, for a `TpExecutor` that sizes its store from it (`peer_budget`).
  /// Zero when the cache committed none.
  void SendCacheBudget() const;
  /// The most cache backing rank 1's store can commit, which rank 1 sends
  /// once its slots exist (`TpExecutor` with `peer_budget`). Waits for it at
  /// most `timeout`; throws when it does not come, or the connection is lost
  /// first. Rank 0's automatic RAM cache sizes within it, so rank 1 can hold
  /// what it commits.
  [[nodiscard]] std::size_t PeerCacheCeiling(
      std::chrono::milliseconds timeout) const;
  /// After SendCacheBudget: waits until rank 1 can run calls, so the pair
  /// does not serve while rank 1 still reads the experts it streams. Throws
  /// when that takes longer than `timeout`, or the connection is lost first.
  void AwaitPeer(std::chrono::milliseconds timeout) const;

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override;
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override;
  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override;
  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override;
  [[nodiscard]] sampling::JsonConstraint::ToolFormat ToolFormat()
      const override;
  [[nodiscard]] std::string ToolDialectId() const override;
  [[nodiscard]] bool EnforcesToolArguments(
      const ChatRequest& request) const override;
  /// Rank 1 builds a request's reasoning budget with its own runner, so rank
  /// 0 must build it from the same tags, control tokens and vocabulary.
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override;
  [[nodiscard]] ReasoningMarkup ReasoningDelimiters() const override;
  [[nodiscard]] std::optional<sampling::JsonConstraint::ToolSyntax>
  ToolGrammarSyntax(const ChatRequest& request) const override;
  [[nodiscard]] std::optional<ReasoningMarkup> ReasoningGrammarMarkers(
      const ChatRequest& request) const override;
  [[nodiscard]] std::uint32_t VocabularySize() const override;
  [[nodiscard]] DeviceProbeStatus PollDevice() const override;
  [[nodiscard]] bool DeviceUsable() const override;
  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override;
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override;
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override;
  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override;
  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override;
  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override;
  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override;
  /// The wrapped runner's (`TpHooks`), so serving reaches them through this
  /// one.
  [[nodiscard]] std::vector<std::uint8_t> EncodePromptContext(
      const TextPromptContext& context) const override;
  [[nodiscard]] std::shared_ptr<const TextPromptContext> DecodePromptContext(
      std::span<const std::uint8_t> bytes) const override;
  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override;
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override;
  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override;
  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(cache::ResourceLedger& ledger,
                                           std::size_t ram_bytes,
                                           std::size_t sessions) const override;
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override;
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override;
  [[nodiscard]] bool HasDecodeFrontier(
      const TextRunnerState& state) const override;
  [[nodiscard]] bool CanContinue(const TextRunnerState& state,
                                 std::size_t prompt_tokens) const override;
  [[nodiscard]] bool BeginTpOperation(std::uint64_t index,
                                      std::string* error) const override;
  [[nodiscard]] bool EndTpOperation(std::uint64_t index,
                                    std::string* error) const override;
  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override;
  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override;
  [[nodiscard]] TextRunnerNgramRows NgramRows(
      const TextRunnerState& state) const override;
  void PrepareBatchExecution(TextRunnerState& state) const override;
  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override;
  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::size_t boundary) const override;
  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::span<const std::size_t> boundaries,
      const InPassConsumer& consume) const override;
  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override;
  void Advance(TextRunnerState& state, TextRunnerToken token) const override;
  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override;
  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override;
  void AdvanceBatch(std::span<const TextRunnerAdvance> advances) const override;
  [[nodiscard]] std::string HeldText(
      const TextRunnerState& state,
      std::optional<TextRunnerToken> unadvanced) const override;
  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override;
  void PrepareCancellation(TextRunnerState& state) const override;
  void Idle() const override;
  /// Forwards registration to the wrapped runner and mirrors `Install` to rank
  /// 1 when the wrapped runner supports text LoRA; null otherwise.
  [[nodiscard]] ext::TextLoraCapability* TextLora() override;

private:
  class MirroredLora final : public ext::TextLoraCapability {
  public:
    explicit MirroredLora(const TpMirroredRunner& owner) : owner_(owner) {}
    ext::TextLoraRegistration Register(const std::string& path) override;
    ext::TextLoraRegistration RegisterSteering(
        const std::string& path, ext::TextAdapterKind kind) override;
    void Install(
        TextRunnerState& state,
        std::shared_ptr<const ext::TextLoraSelection> selection) const override;
    void FinalizeRegistration(std::size_t sessions) override;

  private:
    const TpMirroredRunner& owner_;
  };
  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  WrapComponentCacheResources(
      std::unique_ptr<ComponentCacheResources> resources) const;
  class State;
  class CallScope;
  class Bulk;
  class BulkSender;
  class PairSlot;
  class PairAdapter;
  class DiskMirror;
  /// An open request's share of the instruction stream.
  struct Request {
    std::uint64_t count{0};
    TpExecutionDigest digest;
    bool constraint_mirrored{false};
    bool lora_mirrored{false};
  };
  /// Where an instruction went: its request and channel-wide index.
  struct Sent {
    std::uint64_t sequence{0};
    std::uint64_t index{0};
  };

  /// Whether rank 1 can mirror the multi-token cycles of the request `state`
  /// is leased to: always without a constraint, else when it is shared.
  [[nodiscard]] bool CyclesMirrored(
      const TextRunnerState& state,
      const sampling::SamplerState& sampler) const;
  /// Whether `sampler` has a constraint rank 1 holds too: the request `state`
  /// is leased to sent its constraint source.
  [[nodiscard]] bool ConstraintShared(
      const TextRunnerState& state,
      const sampling::SamplerState& sampler) const;
  /// Whether the request `state` is leased to runs with an active LoRA
  /// selection mirrored to rank 1.
  [[nodiscard]] bool LoraShared(const TextRunnerState& state) const;
  /// One token for each member: selected here, then advanced as one mirrored
  /// batch. For a batch rank 1 could not run with rank 0's draft counts.
  [[nodiscard]] std::vector<TextDecodeStep> DecodeOneTokenBatch(
      std::span<const TextRunnerDecode> decodes) const;
  /// Runs a cache call on both ranks and returns the request it belongs to.
  std::uint64_t CacheCall(std::uint32_t state, const TpInstruction& instruction,
                          const std::function<void()>& local) const;

  [[nodiscard]] static State& Mirrored(TextRunnerState& state);
  [[nodiscard]] static const State& Mirrored(const TextRunnerState& state);
  /// Records and sends an instruction for the request `state` is leased to.
  /// Throws when the state serves no request or the channel has failed; the
  /// call must not run then, because rank 1 would never join its exchanges.
  Sent Send(std::uint32_t state, const TpInstruction& instruction,
            std::span<const TextRunnerToken> prefill_prompt = {}) const;
  /// Sends a batched advance or decode, recording each member in its own
  /// request.
  Sent SendBatch(TpInstruction& instruction) const;
  /// Sends a reset, which may happen between requests too. Cannot throw: the
  /// component cache resets states from `noexcept` paths, so a failed send
  /// is kept and fails the next call instead.
  void SendInvalidate(std::uint32_t state) const noexcept;
  void Record(std::uint64_t sequence,
              const std::function<void(TpExecutionDigest&)>& add) const;
  /// A cache operation that belongs to no request, unacknowledged and
  /// acknowledged. Both throw when the channel failed.
  void SendCacheOp(const TpInstruction& instruction) const;
  /// Prefill, or with `boundaries` PrefillThrough, on both ranks.
  [[nodiscard]] TextPrefillStep PrefillCall(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::span<const std::size_t> boundaries,
      const InPassConsumer& consume) const;
  void SyncCacheOp(const TpInstruction& instruction) const;
  /// Fails the pair: records the first reason, stops the sink's channel and
  /// wakes `AwaitDependencies`. `FailLocked` needs `mutex_` held.
  void Fail(const std::string& reason) const noexcept;
  void FailLocked(const std::string& reason) const noexcept;
  /// The request that last changed the state, recorded in its checkpoints.
  [[nodiscard]] std::uint64_t ProducerOf(std::uint32_t state) const;
  /// A restore into `state` completed; false refuses what a rejected request
  /// left. `nonce` names the process that wrote the checkpoint.
  [[nodiscard]] bool AdoptRestored(std::uint32_t state, std::uint64_t nonce,
                                   std::uint64_t producer) const;
  void ForgetProducer(std::uint32_t state) const noexcept;

  std::shared_ptr<TextModelRunner> inner_;
  /// `inner_`'s TP2 hooks, or null without them (no plans, no collectives).
  const ext::experimental::TpTextRunner* tp_{nullptr};
  std::shared_ptr<TpInstructionSink> sink_;
  std::shared_ptr<TpCallScope> scope_;
  MirroredLora lora_{*this};
  mutable std::recursive_mutex call_mutex_;
  bool multi_token_decode_{false};
  mutable std::mutex mutex_;
  mutable std::unordered_map<std::uint64_t, Request> requests_;
  /// State id to the request it is leased to.
  mutable std::unordered_map<std::uint32_t, std::uint64_t> leases_;
  /// State id to the last request that changed it, zero after a reset.
  mutable std::unordered_map<std::uint32_t, std::uint64_t> producers_;
  /// The last LoRA selection sent to rank 1 for a state, and its request.
  struct LoraInstall {
    std::uint64_t sequence{0};
    bool active{false};
  };
  mutable std::unordered_map<std::uint32_t, LoraInstall> lora_installs_;
  /// The kept in-pass checkpoint a state shows while the cache copies it.
  struct Exposed {
    std::uint32_t state;
    std::uint32_t index;
  };
  mutable std::optional<Exposed> exposed_;
  /// Requests rank 1 has not judged yet, and those it disagreed with.
  mutable std::unordered_set<std::uint64_t> unsettled_;
  mutable std::unordered_set<std::uint64_t> rejected_;
  /// Request to the unjudged requests whose live state it reused.
  mutable std::unordered_map<std::uint64_t, std::unordered_set<std::uint64_t>>
      dependencies_;
  mutable std::condition_variable settled_;
  std::chrono::milliseconds dependency_grace_{std::chrono::seconds(60)};
  mutable std::string failure_;
  /// Names this process in the checkpoints it writes, so a restore in the same
  /// process can check the producing request's verdict.
  std::uint64_t nonce_{0};
  /// Rank 1's cache components, as it reported them.
  std::vector<cache::ComponentDescriptor> peer_components_;
  /// Rank 0's bulk notices, shared with the payloads that release.
  std::shared_ptr<BulkSender> sender_;
  /// What the cache committed as backing (`commit_backing`), for rank 1.
  mutable std::atomic<std::size_t> committed_backing_{0};
  /// Last: its reader thread uses everything above.
  std::unique_ptr<Bulk> bulk_;
};

/// The prompt-cache backing rank 1 offers an automatic rank 0 (`peer_budget`):
/// all its host can hold, but the automatic size of `sessions` sessions while
/// it streams experts, which take the memory that size leaves.
[[nodiscard]] std::size_t PeerCacheOffer(
    const ext::TextRunnerResourceClaim& claim, std::size_t sessions);

/// Rank 1's side of a TP2 pair: executes rank 0's instructions on its own
/// states, which it creates up front in the same number and order as rank 0's
/// pool, so a state id names corresponding states on both ranks. It keeps its
/// half of rank 0's checkpoints in a `TpPeerStore` under rank 0's keys.
class TpExecutor {
public:
  /// Sends rank 1's cache components over `bulk`, then allocates the states
  /// and the store's backing (`store.ram_bytes` of pinned host memory, at
  /// most the runner's retained snapshot ceiling). Pass rank 0's resolved
  /// cache RAM size, not an automatic request: rank 1 does not measure. A
  /// disk tier (`store.disk_directory`) needs `store.disk_bytes`, as rank 0's
  /// disk tier does; the store refuses one without it. `load_read_ahead`
  /// bounds the disk loads read ahead of the channel (at most 32); none reads
  /// 8 ahead with a disk tier and loads each inline without one.
  /// `peer_budget`: ignore `store.ram_bytes` and wait for rank 0's committed
  /// backing instead, which `TpMirroredRunner::SendCacheBudget` sends once
  /// rank 0's cache exists (rank 0's own cache sizes alike). Throws when the
  /// bulk connection closes first, or the budget is not there within
  /// `budget_timeout` (the pair's `load_timeout`: rank 0 still loads).
  TpExecutor(
      std::shared_ptr<TextModelRunner> runner, std::size_t state_count,
      std::shared_ptr<TpBulkSocket> bulk,
      std::shared_ptr<TpCallScope> scope = {},
      cache::TpPeerStoreOptions store = {},
      std::optional<std::size_t> load_read_ahead = std::nullopt,
      bool peer_budget = false,
      std::chrono::milliseconds budget_timeout = TpLinkOptions{}.load_timeout,
      std::shared_ptr<const TextLoraRegistry> lora_registry = {});
  ~TpExecutor();

  using Respond = std::function<bool(const TpControlResponse&, std::string*)>;
  [[nodiscard]] std::size_t open_requests() const { return requests_.size(); }
  /// Rank 1's half of rank 0's checkpoints.
  [[nodiscard]] cache::TpPeerStore::Stats PeerStoreStats() const {
    return store_->Snapshot();
  }
  /// See `TpPeerStore::Flush`.
  bool FlushPeerStore(std::chrono::milliseconds timeout) {
    return store_->Flush(timeout);
  }
  /// For a rank about to exit, after its last command: stops the bulk
  /// connection, drops queued spill writes, waits up to `bound` for the rest,
  /// logging what is pending as it goes, and then closes the store. True if
  /// every write finished and the store closed. The executor serves nothing
  /// afterwards. `peer_ended`: rank 0 said goodbye, so the bulk connection
  /// is first read to its end (rank 0's last notices), within `bound` too;
  /// true then also needs every notice applied.
  bool FinishPeerStore(std::chrono::milliseconds bound,
                       bool peer_ended = false);

  /// Executes one command from rank 0: `kSingle` opens a request, and an
  /// instruction makes a model call for the request it names, for the members
  /// of a batch, or (sequence 0) a reset or drop between requests. `respond`
  /// sends cache acknowledgements, and a request's verdict when its `kEnd`
  /// arrives: empty when both ranks agree, else the first difference or
  /// failure. False when the stream broke the protocol or a send failed: the
  /// pair can no longer be trusted.
  [[nodiscard]] bool Execute(const TpControlCommand& command,
                             const Respond& respond, std::string* error);

private:
  struct OwnChoice {
    bool stop{false};
    TextRunnerToken token{0};
  };
  struct Request;
  class Bulk;

  [[nodiscard]] bool ExecuteCommand(const TpControlCommand& command,
                                    const Respond& respond, std::string* error);
  [[nodiscard]] bool Open(const TpControlCommand& begin, std::string* error);
  [[nodiscard]] bool ExecuteIdle(const TpInstruction& instruction,
                                 std::string* error);
  [[nodiscard]] bool ExecuteCall(std::uint64_t sequence, Request& request,
                                 const TpInstruction& instruction,
                                 const Respond& respond, std::string* error);
  [[nodiscard]] bool ExecuteCacheOp(std::uint64_t sequence,
                                    const TpInstruction& instruction,
                                    const Respond& respond, std::string* error);
  [[nodiscard]] bool ExecuteBatch(const TpInstruction& instruction,
                                  std::string* error);
  /// Runs a kStash or kLoadStashed on this thread, so the channel orders it
  /// between the slot's calls; throws when it fails.
  void RunStored(const TpInstruction& instruction);
  /// Host memory for a load read back from disk.
  [[nodiscard]] std::span<std::byte> Staging(std::size_t bytes);
  /// Queues a kLoadStashed whose bytes a worker reads (disk read and checksum)
  /// while the channel goes on; DrainLoads copies them in, in order.
  void QueueLoad(const TpInstruction& instruction);
  /// Copies every queued load in, oldest first, before any other instruction
  /// runs; a failed one fails its slot's restore as an inline load does.
  void DrainLoads() noexcept;
  void DrainOneLoad() noexcept;
  /// Copies a load's bytes into its slot on this thread.
  void CopyStored(const TpInstruction& instruction,
                  std::span<const std::byte> source);
  [[nodiscard]] const cache::ComponentDescriptor& Descriptor(
      cache::ComponentId id) const;
  [[nodiscard]] bool TakeIndex(const TpControlCommand& command,
                               std::string* error);
  [[nodiscard]] TextRunnerState& StateFor(std::uint32_t id);
  /// Rank 1's own greedy choice from state `id`'s current logits, made right
  /// after the call that left them; none when the state has no logits.
  void ChooseEagerly(std::uint32_t id) noexcept;
  /// Checks rank 0's greedy `token` against rank 1's choice for state `id`
  /// (made now if there was none); a difference fails the request.
  void CheckGreedy(Request& request, std::uint32_t id, TextRunnerToken token,
                   const std::string& where);
  /// Binds or releases a forward's collective scope; false when the pair's
  /// collectives can no longer be trusted.
  [[nodiscard]] bool BeginScope(std::uint64_t index, std::string* error);
  [[nodiscard]] bool EndScope(std::uint64_t index, std::string* error);

  std::shared_ptr<TextModelRunner> runner_;
  std::shared_ptr<const TextLoraRegistry> lora_registry_;
  /// `runner_`'s TP2 hooks, or the defaults without them.
  const ext::experimental::TpTextRunner* tp_{nullptr};
  std::shared_ptr<TpCallScope> scope_;
  std::unique_ptr<cache::ResourceLedger> ledger_;
  std::unique_ptr<ComponentCacheResources> resources_;
  cache::Adapter* adapter_{nullptr};
  std::unique_ptr<cache::MutationGuard> guard_;
  std::vector<std::unique_ptr<cache::Slot>> slots_;
  std::vector<std::unique_ptr<TextRunnerState>> states_;
  /// Per state: rank 1's greedy choice from the logits its last call left.
  std::vector<std::optional<OwnChoice>> choices_;
  /// The state whose last prefill kept in-pass checkpoints, while stashes may
  /// still read them.
  std::optional<std::uint32_t> kept_state_;
  std::unordered_map<std::uint64_t, std::unique_ptr<Request>> requests_;
  /// Held while a command runs; `relief_thread_` works between requests.
  std::mutex execute_mutex_;
  std::uint64_t next_index_{0};
  /// Holds payloads from `resources_`' pool.
  std::unique_ptr<cache::TpPeerStore> store_;
  /// Slots whose restore lost a load since its kBeginRestore: its kValidate
  /// refuses.
  std::unordered_set<std::uint32_t> failed_restores_;
  std::shared_ptr<void> staging_owner_;
  std::span<std::byte> staging_;
  /// Read-ahead of queued disk loads (`load_read_ahead`).
  struct LoadBuffer {
    std::shared_ptr<void> owner;
    std::span<std::byte> bytes;
  };
  struct PendingLoad {
    TpInstruction instruction;
    std::size_t buffer{0};
    std::future<std::span<const std::byte>> read;
  };
  std::size_t read_ahead_{0};
  std::mutex load_buffer_mutex_;
  std::vector<LoadBuffer> load_buffers_;
  std::vector<std::size_t> free_load_buffers_;
  std::deque<PendingLoad> pending_loads_;
  /// The threads that read queued loads. After the buffers and the store
  /// they read, so it joins them first.
  class LoadReaders;
  std::unique_ptr<LoadReaders> readers_;
  /// Its thread uses the store above.
  std::unique_ptr<Bulk> bulk_;
  /// While no request is open, gives streamed experts' memory back to the
  /// host when other programs need it, as rank 0's scheduler does for its own.
  void RelieveExperts(std::stop_token stop, ExpertCacheRelief relief);
  std::jthread relief_thread_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_TP_EXECUTOR_HPP_
