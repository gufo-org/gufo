#ifndef GUFO_SERVER_TP_CONTROL_HPP_
#define GUFO_SERVER_TP_CONTROL_HPP_

#include <gufo/tp_pair.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/ext/text.hpp"
#include "src/platform/os/net.hpp"
#include "src/runtime/sampling/sampling.hpp"
#include "src/serving/text/tp_link.hpp"

namespace gufo::server {

struct TpControlConfig {
  std::uint32_t rank{0};
  std::uint32_t world_size{1};
  std::uint32_t max_context{4096};
  std::uint32_t max_draft_tokens{7};
  bool use_mtp{false};
  std::uint32_t prefill_chunk_tokens{512};
  /// Model states per rank: both ranks create the same number, in the same
  /// order, so an instruction's state id names corresponding states.
  std::uint32_t sessions{1};
  /// Both ranks load the vision encoder, or neither: rank 1 encodes the images
  /// of every request itself.
  bool vision{false};
  /// Both ranks apply static YaRN (`--enable-yarn`), or neither: a rank that
  /// rotates positions differently reads another model's attention.
  bool yarn{false};
  /// A digest of the provider and the model files the rank loaded (weights,
  /// MTP or draft model, vision encoder): ranks that loaded different files
  /// would combine partials of different models.
  std::array<std::uint8_t, 32> model_identity{};
  /// The disk tier's capacity (`--cache-disk-*`), zero without one: rank 1
  /// stores its half of what rank 0's disk tier retains, so both ranks give
  /// it the same capacity.
  std::uint64_t disk_cache_bytes{0};
  /// The widest decode step this rank's memory fits
  /// (`TpTextRunner::TpDecodeRows`), zero for no limit. The ranks' may
  /// differ: both use the narrower one (`TpControlChannel::decode_rows`).
  std::uint32_t decode_rows{0};
  /// Registered LoRA adapters and a digest of their files, order, kinds and
  /// initial scales (zero when `lora_count` is zero): ranks started with
  /// different adapters or scales refuse to pair.
  std::uint32_t lora_count{0};
  std::array<std::uint8_t, 32> lora_identity{};
};

enum class TpControlCommandKind : std::uint8_t {
  /// A request: its prompt, budget, cache request and sampling configuration.
  kSingle = 1,
  /// One model call for rank 1 to execute: rank 0's runner sends it just
  /// before running the same call itself, so both ranks make identical model
  /// calls in identical order. See `TpInstruction`.
  kInstruction = 2,
  /// Rank 0 stops serving: rank 1 has run every earlier command, finishes
  /// its store's writes and exits cleanly. Sequence 0, no other field.
  kGoodbye = 3,
};

/// The model call an instruction asks rank 1 to make.
enum class TpInstructionOp : std::uint8_t {
  kNone = 0,
  /// Reset the state's model session. The component cache decides this, so
  /// it may arrive between requests (sequence 0) as well as within one.
  kInvalidate = 1,
  /// `Prefill(state, prompt[0, prompt_size), offset, count)`, where the prompt
  /// is the request's `kSingle` prompt.
  kPrefill = 2,
  /// `Advance(state, token)`.
  kAdvance = 3,
  /// `DecodeStep(state, count)`: one MTP draft-verify cycle. It carries rank
  /// 0's sampler draw state (`rng`, `pending`) from just before the call, so
  /// rank 1's draws, and therefore its decisions, are rank 0's, and rank 0's
  /// draft count (`drafts`), so both ranks run cycles of the same width.
  kDecode = 4,
  /// The request is over. `count` is the number of instructions rank 0 sent
  /// for it and `digest` its execution digest; rank 1 compares both.
  kEnd = 5,
  kReuse = 9,
  kCancelPrepare = 10,
  /// `AdvanceBatch` over `batch`, in order: one forward advances every listed
  /// state by its token. It belongs to the members' requests rather than to
  /// one, so it is sent with sequence 0 and each member names its request.
  kAdvanceBatch = 11,
  /// `SetPromptContext(state, context)`: binds the state to the request, and
  /// the model state to the request's prompt context (its images, if any), as
  /// the pool does whenever it leases a state; with sequence 0 it clears it.
  kPromptContext = 12,
  /// Rank 0's cache starts restoring `positions` into the state's slot; loads
  /// of rank 1's stored rows and private state follow. Acknowledged, like every
  /// call that changes what the cache may do next. The cache ops below belong
  /// to no request: it runs them while it assigns slots, and sends sequence 0.
  kBeginRestore = 16,
  /// The restore of `positions` is complete. Acknowledged: an error makes rank
  /// 0's cache fall back to a cold state on both ranks.
  kValidate = 17,
  /// `ReconcileComponentState(state, first)`.
  kReconcile = 18,
  /// Copy rank 1's rows [first, end) of `component`, or with `is_private` its
  /// whole private state, into rank 1's own store under `key`. Rank 0's cache
  /// keeps only the key, so rank 1's half of a checkpoint never crosses the
  /// link. Unanswered: the control channel orders it after the calls that
  /// produced the rows and before the next, and a failed stash leaves the key
  /// missing, so a later load of it fails.
  kStash = 19,
  /// Load the stored entry `key`, from its row `key_first` on, into rows
  /// [first, end) of `component` of the state's slot, or with `is_private`
  /// its whole private state. Rank 0 sends these only between an acknowledged
  /// kBeginRestore and kValidate, unanswered: a failed load makes that
  /// kValidate refuse the restore.
  kLoadStashed = 20,
  /// `DecodeBatch` over `batch`: one multi-token cycle for every member, with
  /// the batch's draft count from `batch_drafts` (the plan rank 0 chose, plus
  /// one; zero lets each member use its own `drafts`). Sent with
  /// sequence 0; each member names its request and carries its budget and
  /// draw state, like `kDecode`.
  kDecodeBatch = 15,
  /// `TextLoraCapability::Install(state, selection)`: installs the request's
  /// resolved LoRA selection on the leased state, or clears to stock when
  /// sent with sequence 0.
  kInstallLora = 21,
};

/// One member of a batched instruction: a request, the state it leases, and
/// the arguments of its call.
struct TpBatchMember {
  std::uint64_t sequence{0};
  std::uint32_t state{0};
  /// kAdvanceBatch only.
  std::int32_t token{0};
  /// kDecodeBatch only: the member's token budget and draw state, as kDecode.
  std::uint32_t count{0};
  std::uint64_t rng{0};
  std::int32_t pending{-1};
  /// kDecodeBatch only: the member's draft count plus one, or zero for none.
  /// Used when the batch has no shared plan (`batch_drafts` is zero), so both
  /// ranks run each member's cycle at the same width.
  std::uint32_t drafts{0};

  bool operator==(const TpBatchMember&) const = default;
};

struct TpInstruction {
  TpInstructionOp op{TpInstructionOp::kNone};
  /// Channel-wide and monotonic, so rank 1 detects a lost or repeated frame.
  std::uint64_t index{0};
  std::uint32_t state{0};
  std::int32_t token{0};
  std::uint32_t offset{0};
  std::uint32_t count{0};
  std::uint32_t prompt_size{0};
  std::uint64_t digest{0};
  /// kDecode only: the sampler's RNG state and pending deferred draw (-1 for
  /// none) before the call.
  std::uint64_t rng{0};
  std::int32_t pending{-1};
  /// kStash and kLoadStashed only.
  std::uint32_t component{0};
  std::uint32_t is_private{0};
  /// kStash, kLoadStashed and kReconcile only.
  std::uint64_t first{0};
  std::uint64_t end{0};
  /// kStash and kLoadStashed only: the stored entry, and for a load the entry
  /// row that lands on `first`.
  std::uint64_t key{0};
  std::uint64_t key_first{0};
  /// kBeginRestore and kValidate only: rank 1's component positions, as
  /// (component, valid rows).
  std::vector<std::pair<std::uint32_t, std::uint64_t>> positions;
  /// kAdvanceBatch and kDecodeBatch only: two to eight members on distinct
  /// states; a decode batch's members also serve distinct requests.
  std::vector<TpBatchMember> batch;
  /// kDecodeBatch only: the batch's draft count plus one, or zero for none.
  std::uint32_t batch_drafts{0};
  /// kDecode only: the step's draft count plus one, or zero for none.
  std::uint32_t drafts{0};
  /// kPrefill only: how many request prompt tokens past `prompt_size` the
  /// runner may read ahead (TextRunnerState::prefill_lookahead). A hint: it
  /// changes no result, so the execution digest leaves it out.
  std::uint32_t lookahead{0};
  /// kPrefill only: rank 0's TextRunnerState::prefill_prompt_end, which a
  /// runner may use to shape its passes (zero when unset). It can change
  /// results, so the execution digest covers it.
  std::uint32_t prompt_end{0};
  /// kPrefill only: rank 0's prefill plan plus one, or zero for none
  /// (TpTextRunner::PlanPrefill), so rank 1 runs a pass of the same shape.
  std::uint32_t prefill_plan{0};
  // kPrefill also uses `positions` (component zero): the boundaries whose
  // checkpoints both ranks keep inside the pass. A kStash whose `count` is
  // not zero reads kept checkpoint `count` - 1 instead of the live state.

  bool operator==(const TpInstruction&) const = default;
};

enum class TpControlResponseKind : std::uint8_t {
  /// A request's result.
  kSingle = 1,
  /// Completion of a cache operation, before either rank can forward again.
  kInstruction = 2,
};

/// What rank 1 rebuilds a constrained request's constraint from, with the code
/// rank 0 used: the tools and response format as the request carried them.
struct TpConstraintSource {
  struct Tool {
    std::string name;
    std::string description;
    std::string parameters_json;
    std::string definition_json;
    bool operator==(const Tool&) const = default;
  };
  /// Empty without a response format.
  std::string response_format_json;
  /// The response format is in the Responses form.
  bool response_format_responses{false};
  std::vector<Tool> tools;
  /// ChatRequest::ToolChoice.
  std::uint8_t tool_choice{0};
  bool parallel_tool_calls{true};
  /// The runner's initial output state for the request, which decides how
  /// the grammar treats reasoning (kAuto leaves room for an opener).
  ext::InitialOutputState initial_output_state{ext::InitialOutputState::kText};
  /// The history holds tool calls: without allowed calls the constraint bans
  /// the call marker (#1232), which rank 1 cannot see without the messages.
  bool history_tool_calls{false};
  bool operator==(const TpConstraintSource&) const = default;
};

struct TpControlCommand {
  /// The request: the response correlation key, and the request an
  /// instruction belongs to.
  std::uint64_t sequence{0};
  // kSingle only: the request's fields.
  std::uint32_t max_tokens{0};
  bool cache_prompt{false};
  std::uint32_t cache_prefix_tokens{0};
  std::vector<std::int32_t> prompt_tokens;
  /// kSingle only: the request's resolved nonzero LoRA selections sorted by
  /// adapter ID; empty for stock.
  std::vector<ext::TextLoraScale> lora;
  std::string client_id;
  /// The request's prompt context (its images), as the runner encodes it;
  /// empty for a text-only request.
  std::vector<std::uint8_t> prompt_context;
  TpControlCommandKind kind{TpControlCommandKind::kSingle};
  /// kSingle only: the request's sampling configuration. Rank 1 builds the
  /// same sampler for multi-token decoding, and checks rank 0's tokens against
  /// its own choice only when this is greedy.
  sampling::SamplingConfig sampling{};
  /// kSingle only: decoding is constrained (structured output or a tool
  /// call), so rank 1 does not check rank 0's greedy choices against its own
  /// unconstrained ones. Set on the wire when `sampling` has a constraint.
  bool constrained{false};
  /// kSingle only, with `constrained`: what rank 1 rebuilds the constraint
  /// from, so it makes the same draft and acceptance decisions in multi-token
  /// cycles. Without it, rank 0 decodes the request one token at a time.
  std::optional<TpConstraintSource> constraint_source;
  /// kSingle only: the token count of the request's reasoning budget, when
  /// `sampling` has one. Rank 1 rebuilds the budget from it and the prompt as
  /// rank 0's runner built it, so both ranks force the same reasoning end.
  std::optional<std::uint64_t> reasoning_budget;
  /// kSingle only, with `reasoning_budget`: the output state the request
  /// starts in, which rank 0's budget was built from.
  ext::InitialOutputState reasoning_initial{ext::InitialOutputState::kAuto};
  /// kSingle only: false when the request decodes past EOS (a raw completion
  /// with `ignore_eos`). Multi-token cycles stop at EOS on both ranks or on
  /// neither.
  bool stop_at_eos{true};
  /// kInstruction only. An instruction belongs to the `kSingle` request named
  /// by `sequence`, or with sequence 0 to none (a reset or drop between
  /// requests) or to the requests its batch names, and carries no request
  /// fields of its own.
  TpInstruction instruction{};
};

struct TpControlResponse {
  /// kInstruction only: the acknowledged instruction.
  std::uint64_t instruction_index{0};
  /// Response broker correlation key.
  std::uint64_t sequence{0};
  // kSingle only: the request's result.
  std::vector<std::int32_t> tokens;
  std::uint64_t draft_tokens{0};
  std::uint64_t draft_accepted_tokens{0};
  std::uint32_t cached_prompt_tokens{0};
  std::uint64_t cache_snapshot_bytes{0};
  std::string error;
  TpControlResponseKind kind{TpControlResponseKind::kSingle};
};

[[nodiscard]] bool ValidateTpControlCommand(const TpControlCommand& command,
                                            std::string* error);
[[nodiscard]] bool ValidateTpControlResponse(const TpControlResponse& response,
                                             std::string* error);

/// The ordered control channel between the TP=2 ranks: requests and
/// instructions from rank 0, responses from rank 1. Tensor payloads use the
/// RDMA communicator and checkpoint halves the bulk channel.
///
/// The ranks pair first (TpListen/TpConnect: each proves the shared token,
/// and every later frame carries a tag under keys derived from it and both
/// ranks' nonces), then exchange their configurations in Handshake. After
/// pairing receives have no timeout: a worker waits for its next command, and
/// rank 0's reader for its next response, for as long as the server stays
/// idle. TCP keepalive still reports a peer whose host died; sends are
/// bounded by the link's send timeout, and go out in the order their callers
/// came. The channel is the Rust tp_pair component's.
class TpControlChannel final {
public:
  using Handle = std::unique_ptr<GufoTpControl, TpFree<gufo_tp_control_free>>;

  /// `port` is the one rank 0 listened on.
  TpControlChannel(std::uint32_t rank, std::uint16_t port,
                   Handle handle) noexcept
      : rank_(rank), port_(port), handle_(handle.release()) {}
  /// Rank 0: waits up to `options.pair_timeout` for rank 1 to pair.
  [[nodiscard]] static std::shared_ptr<TpControlChannel> Listen(
      const TpLinkOptions& options, std::string* error);
  /// Rank 0 on a listener from TpBind, which this closes.
  [[nodiscard]] static std::shared_ptr<TpControlChannel> Accept(
      net::Socket listener, const TpLinkOptions& options, std::string* error);
  /// Rank 1.
  [[nodiscard]] static std::shared_ptr<TpControlChannel> Connect(
      const TpLinkOptions& options, std::string* error);

  ~TpControlChannel();

  TpControlChannel(const TpControlChannel&) = delete;
  TpControlChannel& operator=(const TpControlChannel&) = delete;

  /// Calls `on_lost` once, from a background thread, if the peer closes the
  /// channel or its connection fails before this rank begins the handshake.
  /// The ranks pair before each loads its model, which takes about a minute;
  /// without the watch a rank whose peer exited meanwhile learns of it only
  /// from the handshake, after its whole load, while the restarted peer waits
  /// for a new pairing. Handshake and the destructor end the watch.
  void WatchPeerUntilHandshake(std::function<void(std::string)> on_lost);
  /// The narrower of the ranks' decode widths (TpControlConfig::decode_rows),
  /// zero for no limit; agreed in Handshake.
  [[nodiscard]] std::uint32_t decode_rows() const noexcept {
    return decode_rows_;
  }
  /// Exchanges and compares both ranks' configurations once each loaded.
  /// The peer may still load its model (and hash its files, on a first
  /// start): its configuration must arrive within `timeout` (a pair's
  /// `load_timeout`), or the channel is shut down and the handshake fails.
  [[nodiscard]] bool Handshake(
      const TpControlConfig& config, std::string* error,
      std::chrono::milliseconds timeout = TpLinkOptions{}.load_timeout);
  [[nodiscard]] bool SendCommand(const TpControlCommand& command,
                                 std::string* error);
  [[nodiscard]] bool ReceiveCommand(TpControlCommand* command,
                                    std::string* error);
  [[nodiscard]] bool SendResponse(const TpControlResponse& response,
                                  std::string* error);
  [[nodiscard]] bool ReceiveResponse(TpControlResponse* response,
                                     std::string* error);
  /// Wake a blocked directional reader/writer during broker shutdown.
  void Interrupt() noexcept;

  [[nodiscard]] std::uint16_t port() const noexcept;
  [[nodiscard]] std::uint32_t rank() const noexcept;
  [[nodiscard]] std::uint32_t world_size() const noexcept;

private:
  friend class TpResponseBroker;

  const std::uint32_t rank_;
  const std::uint16_t port_;
  GufoTpControl* handle_;
  std::uint32_t world_size_{1};
  std::uint32_t decode_rows_{0};
};

/// Rank-zero response owner. The dedicated reader routes final responses by
/// control sequence to their requests, at most `max_pending_responses` at
/// once, and cache acknowledgements to the instruction awaiting one.
class TpResponseBroker final {
public:
  TpResponseBroker(std::shared_ptr<TpControlChannel> control,
                   std::size_t max_pending_responses);
  ~TpResponseBroker();

  TpResponseBroker(const TpResponseBroker&) = delete;
  TpResponseBroker& operator=(const TpResponseBroker&) = delete;
  TpResponseBroker(TpResponseBroker&&) = delete;
  TpResponseBroker& operator=(TpResponseBroker&&) = delete;

  [[nodiscard]] bool RegisterInstruction(std::uint64_t sequence,
                                         std::uint64_t index,
                                         std::string* error);
  [[nodiscard]] bool WaitForInstruction(std::string* error);
  /// Withdraws the registered acknowledgement when its instruction was never
  /// sent; false (and the broker stops) when one already arrived for it.
  [[nodiscard]] bool CancelUnsentInstruction(std::string* error);

  [[nodiscard]] bool RegisterPendingResponse(std::uint64_t sequence,
                                             std::string* error);
  [[nodiscard]] bool CancelUnsentResponse(std::uint64_t sequence,
                                          std::string* error);
  [[nodiscard]] bool WaitForResponse(std::uint64_t sequence,
                                     TpControlResponse* response,
                                     std::string* error);
  void FailAll(std::string reason);
  /// Why the broker stopped, or empty while it works: once the channel to
  /// rank 1 fails, every later request would fail too.
  [[nodiscard]] std::string Failure() const;

private:
  GufoTpBroker* handle_;
};

/// Fills `bytes` from the operating system's random source.
[[nodiscard]] bool TpRandomBytes(std::span<std::uint8_t> bytes);

}  // namespace gufo::server

#endif  // GUFO_SERVER_TP_CONTROL_HPP_
