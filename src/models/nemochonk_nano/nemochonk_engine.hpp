// NemoChonk forward pass on one gfx1151 GPU: the device copy of the weights
// (lossless repacks of the GGUF), per-session state declared to the core
// (mem::StateDeclaration / mem::SessionState) and the layer loop.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <gufo/ext/experimental/device_lora.hpp>
#include <gufo/ext/experimental/expert_stream.hpp>
#include <gufo/ext/experimental/host_allocations.hpp>
#include <gufo/ext/experimental/state_memory.hpp>
#include <gufo/ext/state.hpp>
#include <gufo/ext/text.hpp>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_draft_head.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_head_screen.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_sparse_gemv.hpp"
#include "src/models/nemochonk_nano/nemochonk_batch.hpp"
#include "src/models/nemochonk_nano/nemochonk_config.hpp"
#include "src/models/nemochonk_nano/nemochonk_pass_plan.hpp"

namespace gufo::core {
class GgufReader;
}
namespace gufo::expert_stream {
class Store;
}

namespace gufo::models::nemochonk {

struct BlockWeights;
enum class LoraSlot : std::uint32_t;

/// Device views of one block's weights.
struct DeviceBlock {
  BlockKind kind;
  const float* attn_norm{};
  const float* hc_attn_read{};
  const float* hc_attn_write{};
  const float* hc_attn_mix{};
  // GDP: one fused projection [q | k | v | gate | alpha | beta].
  hipk::Q8Matrix gdp_proj{};
  hipk::Q8Matrix gdp_out{};
  const float* gdp_conv{};
  const float* gdp_a{};
  const float* gdp_dt_bias{};
  const float* gdp_norm{};
  // MQA: one fused projection [q | k | v | indexer k].
  hipk::Q8Matrix mqa_proj{};
  hipk::Q8Matrix mqa_out{};
  hipk::Q8Matrix idx_q_b{};
  const float* idx_k_norm{};
  const float* idx_k_norm_b{};
  const float* idx_q_norm{};
  const float* idx_q_norm_b{};
  hipk::DenseMatrix idx_proj{};
  // FFN.
  const float* ffn_norm{};
  const float* hc_ffn_read{};
  const float* hc_ffn_write{};
  const float* hc_ffn_mix{};
  const float* hc_moe_read{};
  const float* pre_exp_norm{};
  hipk::Q8Matrix dense_up{}, dense_down{};
  hipk::DenseMatrix router{};
  const float* router_bias{};
  hipk::Q8Matrix latent_down{}, latent_up{};
  const float* routed_norm{};
  hipk::Mxfp4Experts up_exps{}, down_exps{};
  /// Streamed routed experts: the expert store's layer (up_exps and
  /// down_exps hold only their shapes); -1 when they are resident.
  int moe_layer{-1};
  /// The expert scales keep the folded F16 weights exact (per matrix).
  bool fold_up{false}, fold_down{false};
  hipk::Q8Matrix up_shexp{}, down_shexp{};
  /// Column copies of the relu2 FFNs' down matrices (decode skips zero
  /// inputs): down_shexp's in MoE blocks, dense_down's in dense blocks.
  hipk::ColQ8Matrix down_col{};
};

/// Offsets inside the fused projections.
struct Fused {
  static constexpr int kGdpGate = Config::kGdpChannels;           // 16896
  static constexpr int kGdpAlpha = kGdpGate + Config::kGdpInner;  // 18432
  static constexpr int kGdpBeta = kGdpAlpha + Config::kGdpHeads;  // 18456
  static constexpr int kGdpRows = kGdpBeta + Config::kGdpBeta;    // 18528
  static constexpr int kMqaK = Config::kQ;                        // 4096
  static constexpr int kMqaV = kMqaK + Config::kHeadDim;          // 4352
  static constexpr int kMqaIdxK = kMqaV + Config::kHeadDim;       // 4608
  static constexpr int kMqaRows = kMqaIdxK + Config::kIdxDim;     // 4736
};

/// Prefill yield: the host's layered-prefill callback, called between layer
/// groups of a pass (TextRunnerState::YieldPrefill).
struct PrefillYield {
  int groups{1};
  std::function<void()> yield;
  /// The request's cancellation check, polled after every block; a
  /// cancelled pass stops there (PrefillCancelled, the session invalid).
  std::function<bool()> cancelled;
};

/// Thrown by a prompt pass whose request was cancelled.
struct PrefillCancelled : std::runtime_error {
  PrefillCancelled() : std::runtime_error("generation cancelled") {}
};

/// What a screened head computes of a row (hipk::ScreenHead).
struct HeadScreen {
  /// The logits that can come within it (0 or below) of the row's maximum.
  float margin{0.0f};
  /// The others are upper bounds, else -inf.
  bool bounds{false};

  HeadScreen(float m, bool b = false) : margin(m), bounds(b) {}  // NOLINT
};
/// The screen that serves the readers of both (none: whole rows).
[[nodiscard]] inline std::optional<HeadScreen> WiderScreen(
    const std::optional<HeadScreen>& a, const std::optional<HeadScreen>& b) {
  if (!a || !b)
    return std::nullopt;
  return HeadScreen(std::min(a->margin, b->margin), a->bounds || b->bounds);
}

class Session {
public:
  ~Session();
  [[nodiscard]] std::size_t position() const { return pos_; }
  void set_position(std::size_t p) { pos_ = p; }
  [[nodiscard]] std::shared_ptr<mem::StateAccount> account() const;
  [[nodiscard]] std::size_t allocated_bytes() const { return bytes_; }
  /// Device logits of the last row that asked for them. When
  /// logits_screened(), only the rows that can be the maximum hold their
  /// values (the others are -inf): Engine::FullLogits recomputes the row.
  [[nodiscard]] float* logits() const { return logits_; }
  [[nodiscard]] bool logits_screened() const { return logits_screened_; }
  /// The margin of screened logits: every row within it of the row's
  /// maximum holds its value (0: the rows that can be the maximum).
  [[nodiscard]] float logits_margin() const { return logits_margin_; }
  /// The other values of screened logits are upper bounds, not -inf.
  [[nodiscard]] bool logits_bounded() const { return logits_bounded_; }

  struct Mqa {
    __half* k{};
    __half* v{};
    __half* idx{};
  };
  struct Gdp {
    float* state{};  // [24][64][128]
    float* conv{};   // [3][16896]
  };
  std::vector<Mqa> mqa;  // per trunk block (empty for GDP blocks)
  std::vector<Gdp> gdp;  // per trunk block (empty for MQA blocks)
  /// MTP head context (engine with a drafter): rows [0, mtp_rows()) are
  /// exact; MTP row p reads the trunk hidden of position p and the token at
  /// p + 1, so a session at position n > 0 holds n - 1 of them and the trunk
  /// hidden of position n - 1 (h_last), unless a draft already ran row n - 1.
  Mqa mtp;
  [[nodiscard]] std::size_t mtp_rows() const { return mtp_rows_; }
  /// Tokens of positions [0, history().size()) when known (the context a
  /// draft lookup searches): set from a prompt (SetHistory), extended by
  /// every pass that runs from its end, cut back by Accept.
  [[nodiscard]] std::span<const std::int32_t> history() const {
    return history_;
  }
  void SetHistory(std::span<const std::int32_t> tokens) {
    history_.assign(tokens.begin(), tokens.end());
  }
  /// Input rows that replace the token embeddings of positions [first,
  /// first + count): `rows` [count][3072] F32 on the device (image
  /// embeddings), in the trunk's three streams and the MTP head's embedding.
  struct InputRows {
    std::size_t first{0};
    std::size_t count{0};
    const float* rows{};
  };
  /// The input rows of this session's prompt passes that follow (Prefill,
  /// PrefillThrough, PrefillRows) until cleared with an empty span; the rows
  /// must stay valid until then. Positions outside every span embed their
  /// tokens.
  void SetInputRows(std::span<const InputRows> rows) {
    input_rows_.assign(rows.begin(), rows.end());
  }
  void set_mtp_rows(std::size_t rows) { mtp_rows_ = rows; }
  /// Device trunk hidden of position position() - 1 [3072].
  [[nodiscard]] float* h_last() const { return h_last_; }
  /// The MTP rows' regions (K, V, indexer key), empty without MTP.
  [[nodiscard]] const std::vector<std::shared_ptr<mem::Region>>& mtp_regions()
      const {
    return mtp_regions_;
  }
  /// The request's installed LoRA plan (null for stock).
  [[nodiscard]] const hip::DeviceLoraPlan* lora() const { return lora_.get(); }

private:
  friend class Engine;
  friend class SessionStateAccess;  // the cache's row/state copies
  /// Backs K/V/indexer rows [first, end) before they are written.
  void BackRows(std::size_t first, std::size_t end);
  /// Same for the MTP head's rows.
  void BackMtpRows(std::size_t first, std::size_t end);

  std::unique_ptr<mem::SessionState> state_;
  std::vector<std::shared_ptr<mem::Region>> regions_;
  std::vector<std::shared_ptr<mem::Region>> mtp_regions_;
  std::size_t mtp_rows_{0};
  std::vector<InputRows> input_rows_;
  std::vector<std::int32_t> history_;
  /// Records `rows` tokens run from position pos0 (history known only
  /// while contiguous).
  void Record(std::size_t pos0, const std::int32_t* tokens, int rows);
  float* h_last_{};
  // Without MTP, the head input of screened logits (FullLogits' input; with
  // MTP that is h_last_). Not session state: screened logits are made whole
  // before a capture, and a restore writes whole ones.
  std::shared_ptr<float> screen_x_;
  [[nodiscard]] float* head_input() const {
    return h_last_ != nullptr ? h_last_ : screen_x_.get();
  }
  /// A Verify leaves the GDP states and conv histories as they were before
  /// its rows and logs the rows (hipk::GdpRowLog) in the engine's buffers;
  /// Accept records the kept ones here. The next one-session pass applies
  /// them as it starts each GDP block, everything else first applies them to
  /// the session's buffers (SettleRollback). `owners` is the engine's record
  /// of the sessions with rows in each of its two logs.
  struct LogOwners {
    std::vector<Session*> side[2];
    void Drop(Session* s) {
      for (auto& v : side)
        std::erase(v, s);
    }
  };
  struct PendingRollback {
    hipk::GdpReplay replay;  // the first GDP block's (n == 0: none pending)
    hipStream_t stream{};
    std::shared_ptr<LogOwners> owners;
  };
  mutable PendingRollback pending_;
  /// Applies the pending rows to the session's GDP buffers (on their
  /// stream; with `wait`, also waits for it).
  void SettleRollback(bool wait) const;
  std::size_t bytes_{0};
  std::size_t pos_{0};
  float* logits_{};
  bool logits_screened_{false};
  float logits_margin_{0.0f};
  bool logits_bounded_{false};
  std::unique_ptr<hip::DeviceLoraPlan> lora_;
  std::unique_ptr<hip::DeviceLoraPlan> retired_lora_;
  std::span<float> lora_scratch_;
  std::span<float> lora_scratch_side_;
};

/// How the trunk's routed experts are held.
struct ExpertStreaming {
  /// Keep the other weights resident and stream the routed experts from the
  /// model files through a bounded device cache (gufo::expert_stream). False
  /// keeps every expert resident, and Load fails when the model does not
  /// fit; nullopt streams only then.
  std::optional<bool> stream;
  /// Most bytes the expert cache may take; nonzero streams. Zero:
  /// what serving grants (TextRunnerExpertCacheClaim).
  std::uint64_t cache_bytes{0};
  /// Memory the host keeps resident beside the engine (the vision
  /// encoder), counted when Load decides whether the model fits.
  std::uint64_t other_resident_bytes{0};
  /// Host memory that must still be free once the engine has loaded, or the
  /// host refuses to serve (its RAM prompt cache). Only counted when Load
  /// chooses by itself: with `stream` false the host says what to change.
  std::uint64_t host_free_bytes{0};
};

class Engine {
public:
  /// Most rows one prefill pass runs; longer prompts take several passes.
  static constexpr int kPassRows = 32768;
  /// Rows of serving's shared prompt passes while the experts stream (another
  /// request could join or decodes): wider than with resident experts, since
  /// most of a pass is reads that its width hardly changes.
  static constexpr int kStreamedSharedPassRows = 8192;
  /// The expert cache's Policy::narrow_rows, which scales what prompt passes
  /// admit.
  static constexpr int kStreamedNarrowRows = 2048;
  /// Prompt passes of at least this many rows read the next MoE block's
  /// uncached experts ahead: they route to about nine in ten of them.
  static constexpr int kPrefetchPassRows = 2048;
  /// Pass widths of the prompt plan (nemochonk_pass_plan.hpp). kLastPassRows is
  /// also the resident scratch's rows (kNarrowPassRows while the experts
  /// stream); wider passes use a transient ScratchArena set (PrefillPassRows).
  static constexpr int kNarrowPassRows = nemochonk::kNarrowPassRows;
  static constexpr int kLastPassRows = nemochonk::kLastPassRows;
  /// Most rows one Verify runs (the token plus its drafts).
  static constexpr int kMaxVerifyRows = 8;
  /// The same for one session's copy of its context, which needs no drafting:
  /// Verify runs a chain of up to so many rows, VerifyBatch does not.
  static constexpr int kMaxCopyRows = 16;
  /// Most MTP drafts a step (the layer was trained for three); how many of
  /// them a pass verifies is up to VerifyPlanner and BatchVerifyPlanner. The
  /// checks' fixed policy drafts on only after a draft of probability
  /// kDraftGate.
  static constexpr int kDraftDepth = 3;
  /// Most drafts a context match proposes, and most of a long match of a
  /// session that decodes alone (RunNemoChonkTreeStep).
  static constexpr int kLookupDepth = kMaxVerifyRows - 1;
  static constexpr int kCopyDepth = kMaxCopyRows - 1;
  static constexpr float kDraftGate = 0.7f;
  /// Most boundaries one PrefillThrough captures inside its pass.
  static constexpr int kMaxPassCheckpoints = hipk::RowCaptures::kMax;

  /// The private state a pass ending at `position` would leave, captured
  /// inside a longer pass (device buffers, valid during the consumer call).
  /// The rows below `position` (and MTP rows below position - 1) are the
  /// session's own.
  struct PrefillCheckpoint {
    std::size_t position{0};
    const float* logits{};     // [kVocab]: of row position - 1
    const float* h_last{};     // [3072], null without MTP
    const float* gdp_state{};  // [GDP blocks][24][64][128], by GDP ordinal
    const float* gdp_conv{};   // [GDP blocks][3][16896]
  };
  using PrefillCheckpointConsumer =
      std::function<void(std::size_t index, const PrefillCheckpoint&)>;

  /// The memory a load holds once it is ready, counted from the file headers
  /// before the first allocation. GPU bytes have the runtime's rounding.
  struct Need {
    std::uint64_t weight_bytes{};
    std::uint64_t managed_bytes{};  // the part of the weights in managed memory
    std::uint64_t buffer_bytes{};
    std::uint64_t host_bytes{};
    // Each session: from its creation, and mapped as it grows.
    std::uint64_t session_bytes{};
    std::uint64_t session_growth_bytes{};
    // Experts are streamed: their cache follows the free memory and is not
    // counted.
    bool streamed{false};
  };

  ~Engine();
  /// Opens the trunk GGUF (first shard), uploads and repacks its weights;
  /// with `mtp_model`, also the MTP head of that sidecar GGUF (its
  /// token_embd and output are byte-identical to the trunk's and are not
  /// loaded twice). `reader`: the trunk GGUF already open (the host's),
  /// else it is opened here.
  /// Streams the routed experts as `streaming` asks; left open, when the
  /// whole model would not fit (expert_stream::DecideResidency). `announce`
  /// gets the need after that decision and before the first allocation.
  [[nodiscard]] static std::unique_ptr<Engine> Load(
      const std::string& model, std::size_t max_context, std::string* error,
      const std::string& mtp_model = {},
      std::shared_ptr<const core::GgufReader> reader = {},
      ExpertStreaming streaming = {},
      const std::function<void(const Need&)>& announce = {});

  /// Register one GGUF LoRA for this engine. The returned registration holds
  /// its device factors until the host releases it.
  [[nodiscard]] ext::TextLoraRegistration RegisterLora(const std::string& path);
  /// Register one control-vector GGUF for this engine.
  [[nodiscard]] ext::TextLoraRegistration RegisterSteering(
      const std::string& path, ext::TextAdapterKind kind);
  /// Install or clear a session's request adapter. True when the plan changed.
  [[nodiscard]] bool InstallLora(
      Session& session,
      std::shared_ptr<const ext::TextLoraSelection> selection);

  [[nodiscard]] const Config& config() const { return config_; }
  [[nodiscard]] std::size_t max_context() const { return max_context_; }
  [[nodiscard]] std::size_t weight_bytes() const { return weight_bytes_; }
  /// What the load's buffers beside the weights took, as Need counts them.
  [[nodiscard]] std::size_t buffer_bytes() const { return device_bytes_; }
  [[nodiscard]] std::size_t pinned_bytes() const { return pinned_bytes_; }
  [[nodiscard]] hipStream_t stream() const { return stream_; }
  /// Waits for everything on stream(), then throws when a wait inside a
  /// launch gave up since the last check (hipk::WaitBound): the results are
  /// wrong and the sessions that ran must be invalidated, not run again (their
  /// recurrent state has moved). Every step ends with it before its tokens or
  /// state are used. The engine itself is ready for the next step.
  void Synchronize(const char* what);
  /// After a step that failed otherwise: waits for the stream and drops a
  /// wait's error, which belongs to that step.
  void Settle() noexcept;
  [[nodiscard]] const core::GgufReader& reader() const { return *reader_; }
  [[nodiscard]] bool has_mtp() const { return mtp_loaded_; }
  /// Whether the main and the side stream ran concurrently at load.
  [[nodiscard]] bool side_concurrent() const { return side_concurrent_; }
  [[nodiscard]] const core::GgufReader* mtp_reader() const {
    return mtp_reader_.get();
  }
  [[nodiscard]] std::size_t mtp_weight_bytes() const { return mtp_bytes_; }
  /// The streamed experts' store; null when the experts are resident.
  [[nodiscard]] expert_stream::Store* expert_store() const {
    return expert_store_.get();
  }
  /// Why the experts stream; needed_bytes is zero when that was asked for.
  [[nodiscard]] const expert_stream::ResidencyDecision& streaming_decision()
      const {
    return streaming_decision_;
  }

  /// The state one session holds, as declared to the core.
  [[nodiscard]] std::size_t session_bytes() const;
  [[nodiscard]] std::size_t demand_mapped_bytes() const;
  [[nodiscard]] std::unique_ptr<Session> NewSession();

  /// Runs `tokens` at the session's position and advances it. The logits of
  /// the last row go to the session's logits buffer when `logits` is set.
  /// Splits into passes of at most PassLimit() rows; with `yield`, calls it
  /// between layer groups of each pass.
  void Prefill(Session& s, std::span<const std::int32_t> tokens, bool logits,
               const PrefillYield* yield = nullptr);
  /// Whether one PrefillThrough of `consumed` tokens from `offset` can
  /// capture `boundary`: a single pass that covers it and ends beyond it.
  [[nodiscard]] bool CanCaptureInPass(std::size_t offset, std::size_t consumed,
                                      std::size_t boundary) const;
  /// Device bytes one in-pass checkpoint holds (preallocated for
  /// kMaxPassCheckpoints).
  [[nodiscard]] std::size_t PrefillCheckpointScratchBytes() const;
  /// Rows the next prompt pass may run (at most `wanted` and PassLimit()):
  /// maps the wide scratch when the pass needs it and memory allows, else
  /// kNarrowPassRows. The mapping stays for the next wide passes until
  /// ReleasePrefillScratch (after the runner's last prompt pass or at idle)
  /// or a failed pass.
  [[nodiscard]] std::size_t PrefillPassRows(std::size_t wanted);
  /// Most rows one prompt pass runs: kPassRows, or kNarrowPassRows while
  /// the experts stream without demand mapping.
  [[nodiscard]] std::size_t PassLimit() const;
  /// Rows of the next pass of a prompt with `remaining` tokens left, at most
  /// `limit` and with the `cover` rows its captures need (PlanPassRows with
  /// this engine's scratch).
  [[nodiscard]] std::size_t PromptPassRows(
      std::size_t remaining,
      std::size_t limit = std::numeric_limits<std::size_t>::max(),
      std::size_t cover = 0) const;
  /// Most rows of a shared prompt pass: kNarrowPassRows, or
  /// kStreamedSharedPassRows while the experts stream.
  [[nodiscard]] std::size_t SharedPassRows() const;
  /// Whether a pass of `rows` rows could run now. With demand mapping it maps
  /// nothing; without, it allocates the wide scratch (then kept) if it fits.
  [[nodiscard]] bool PreparePassRows(std::size_t rows);
  /// Unmaps demand-mapped wide prefill scratch (no pass may be running).
  void ReleasePrefillScratch() noexcept;
  /// Prefill of one pass (at most PassLimit() tokens) that also captures the
  /// ascending `boundaries` inside it (CanCaptureInPass each, at most
  /// kMaxPassCheckpoints): after the pass, `consume(i, checkpoint)` runs for
  /// each, synchronously. Each checkpoint equals the state a pass ending at
  /// its boundary leaves, logits included.
  void PrefillThrough(Session& s, std::span<const std::int32_t> tokens,
                      bool logits, std::span<const std::size_t> boundaries,
                      const PrefillCheckpointConsumer& consume,
                      const PrefillYield* yield = nullptr);
  /// The index of trunk block `block` among the GDP blocks (-1 for MQA).
  [[nodiscard]] int gdp_ordinal(std::size_t block) const {
    return gdp_ordinal_.at(block);
  }
  /// One token per row for a decode/verification batch of `rows` rows of the
  /// same session: logits of every row to `logits_out` [rows][vocab]
  /// (device).
  /// With `screen` (and no `logits_out`), the session's logits are screened
  /// with that margin (Session::logits_margin()).
  void Decode(Session& s, std::span<const std::int32_t> tokens,
              float* logits_out,
              std::optional<HeadScreen> screen = std::nullopt);
  /// Most sessions one DecodeBatch runs.
  static constexpr int kMaxDecodeBatch = 16;
  /// One token for each of `sessions` (distinct, at most kMaxDecodeBatch) in
  /// one pass: row r is token r of session r, and its logits go to that
  /// session's logits(). The weights are read once for all rows; each row's
  /// bytes are those of a Decode of that session alone, MTP rows and h_last
  /// included.
  /// Only stock uses `screen`: every adapted pass checks whole logits.
  /// With `lora_failed`, its size must match `sessions`: an entry is set true
  /// for a lane whose adapted target logits are not finite; the caller must
  /// invalidate that session. Without it, a nonfinite row throws.
  void DecodeBatch(std::span<Session* const> sessions,
                   std::span<const std::int32_t> tokens,
                   std::optional<HeadScreen> screen = std::nullopt,
                   std::span<bool> lora_failed = {});
  /// Most sessions one VerifyBatch runs, and most rows of any batch: rows
  /// that the sessions' tokens leave free verify drafts.
  static constexpr int kMaxVerifyBatch = 16;
  static constexpr int kMaxBatchRows = 16;
  /// Verify of several sessions in one pass: session l runs `tokens[l]`
  /// (1..kMaxVerifyRows), its rows after those of the sessions before it;
  /// the logits of every row go to `logits_out` [rows][vocab] in that order.
  /// Each session's rows have the bytes of its own Verify. Accept of each
  /// session must follow, in any order, before any other pass. `lora_failed`
  /// as in DecodeBatch: failed lanes are left out of the pending verification
  /// and the caller invalidates them; the other lanes stay acceptable.
  void VerifyBatch(std::span<Session* const> sessions,
                   std::span<const std::span<const std::int32_t>> tokens,
                   float* logits_out, std::optional<HeadScreen> screen = {},
                   std::span<bool> lora_failed = {});
  /// A prediction failed after VerifyBatch. Drop only that lane; its
  /// session must be invalidated before reuse.
  void RejectVerification(Session& s);
  /// Drops the verifications not yet accepted (their sessions are then
  /// invalid).
  void AbandonVerify() noexcept;
  /// One MTP draft step (not synchronized). Step 0 runs MTP row
  /// position() - 1 from h_last and `token`, the next token the session
  /// will run; that row is exact and stays. Step i > 0 runs row
  /// position() - 1 + i from step i - 1's MTP hidden and `token`, step i -
  /// 1's draft; it is scratch until Accept recomputes it. The signs of the
  /// output head rank the whole vocabulary; the best kShortlist rows (the
  /// best kShortlist / 128 of each 2048 ids) get their Q8 logits.
  void MtpDraft(Session& s, std::int32_t token, int step);
  /// Runs `tokens` (at most kMaxCopyRows) like Decode, recording the
  /// recurrent state after each row so that Accept can keep any prefix.
  /// Logits of every row go to `logits_out` [rows][vocab]. Accept must
  /// follow before any other call on this engine.
  /// With `screen` (an engine with a drafter), the rows' logits are screened
  /// (hipk::ScreenHead with that margin): the values of every row that can
  /// come within it of the row's maximum are the full head's, the others
  /// -inf (0: greedy verification, the argmax).
  /// tree_mode (when rows == 4):
  ///   0: linear chain [a, d0, d1, d2], parents [-1, 0, 1, 2]
  ///   1: branch at 0  [a, d0, d1, d0_alt], parents [-1, 0, 1, 0]
  ///   2: branch at 1  [a, d0, d1, d1_alt], parents [-1, 0, 1, 1]
  void Verify(Session& s, std::span<const std::int32_t> tokens,
              float* logits_out, std::optional<HeadScreen> screen = {},
              int tree_mode = 0);
  /// Makes `row` (logits of the session's frontier, as Verify left them) the
  /// session's logits; `screened` as Verify's `screen`.
  void SetFrontierLogits(Session& s, const float* row, bool screened);
  struct Frontier {
    Session* s;
    const float* row;
    bool screened;
  };
  /// SetFrontierLogits of at most kMaxVerifyBatch sessions in one launch.
  void SetFrontierLogits(std::span<const Frontier> rows);
  /// Recomputes a screened session's logits with the full head (from
  /// h_last); no-op otherwise.
  void FullLogits(Session& s);
  /// The screen a pass of `rows` head rows takes for `screen`: none (whole
  /// rows) without a screened head, or for more rows than it bounds.
  [[nodiscard]] std::optional<HeadScreen> UsableScreen(
      std::optional<HeadScreen> screen, int rows) const;
  /// The whole logits of rows [row0, row0 + rows) of the last verification
  /// (before anything else runs), to the same place in its `logits_out`.
  void FullVerifyLogits(const Session& s, float* logits_out, int row0,
                        int rows);
  /// Keeps the first `keep` (1..rows) rows of the last Verify: the session
  /// stands after them, as if Decode had run just those tokens.
  void Accept(Session& s, int keep);
  struct Kept {
    Session* s;
    int keep;
  };
  /// Accept of sessions of the last VerifyBatch, their MTP rows in one pass
  /// (which reads the weights once): the same bytes.
  void AcceptBatch(std::span<const Kept> kept);
  /// Commits the verified path ending at row `accept_row` (0..rows-1) of a
  /// Verify(..., tree_mode) pass, copying row 3's MQA KV/idx into the branch
  /// slot when tree_mode != 0 and accept_row == 3.
  void AcceptTree(Session& s, int accept_row);

  /// One pass of up to PassLimit() tokens with the logits of every row in
  /// `logits_dev` [rows][vocab] (the oracle's teacher forcing).
  void PrefillRows(Session& s, std::span<const std::int32_t> tokens,
                   float* logits_dev);
  /// Argmax of each logits row (device ids).
  void Argmax(const float* logits, int rows, std::int32_t* ids_dev);
  /// Argmax of each of `rows` logits rows to the host (synchronizes); with
  /// `values`, also each row's logit at its id (clamped to the row).
  void ArgmaxHost(const float* logits, int rows, std::int32_t* ids,
                  float* values = nullptr);

  /// Rows the shortlist head rescores exactly.
  static constexpr int kShortlist = 2048;
  /// A greedy draft step: MtpDraft, then the shortlist's best token (lower
  /// position on ties) and its probability under the softmax of the
  /// shortlist's logits (synchronizes).
  struct DraftPick {
    std::int32_t token;
    float prob;
  };
  [[nodiscard]] DraftPick MtpDraftGreedy(Session& s, std::int32_t token,
                                         int step);
  /// Most candidates MtpDraftTop returns.
  static constexpr int kMaxDraftTop = 64;
  /// A sampled draft step: MtpDraft, then the `k` (at most kMaxDraftTop)
  /// largest shortlist logits, best first (larger logit, then lower
  /// position), their ids to `ids` and logits to `logits` on the host
  /// (synchronizes).
  void MtpDraftTop(Session& s, std::int32_t token, int step, int k,
                   std::int32_t* ids, float* logits);
  /// MtpDraftGreedy of up to kMaxVerifyBatch distinct sessions at once, one
  /// MTP row each in one pass: picks[i] is what MtpDraftGreedy(*sessions[i],
  /// tokens[i], step) returns (synchronizes). At step i > 0, every session
  /// must have drafted step i - 1 in the previous batched call (any subset,
  /// any order); the single-session calls keep their own steps.
  void MtpDraftGreedyBatch(std::span<Session* const> sessions,
                           std::span<const std::int32_t> tokens, int step,
                           DraftPick* picks);
  /// MtpDraftGreedyBatch with each session's own pick: top_k[i] == 0, its
  /// MtpDraftGreedy pick to picks[i]; top_k[i] > 0 (at most kMaxDraftTop),
  /// what MtpDraftTop(..., top_k[i], ...) gives, to ids and logits
  /// [i][kMaxDraftTop] (host arrays; synchronizes).
  void MtpDraftLanes(std::span<Session* const> sessions,
                     std::span<const std::int32_t> tokens, int step,
                     std::span<const int> top_k, DraftPick* picks,
                     std::int32_t* ids, float* logits);

private:
  struct Scratch;
  /// Takes every device and pinned buffer the load makes beside the weights
  /// from `sink`, by the shapes in blocks_. With `counter`, which is then the
  /// sink too, nothing is allocated: one walk both allocates and counts.
  void TakeBuffers(hip::BufferSink& sink, bool stream,
                   hip::CountingSink* counter = nullptr);
  /// Visits the matrices whose scales the prompt passes read by chunk.
  template<class F>
  void ForChunkedScales(F&& visit);
  /// The need of the planned blocks_; `managed`: where the trunk goes.
  [[nodiscard]] Need Count(std::size_t weights, std::size_t mtp_weights,
                           bool stream, bool managed) const;
  /// Fills the sign head from the output head.
  void BuildSignHead();
  void BuildScreenHead();
  Engine() = default;
  struct StateLayout {
    mem::StateDeclaration state;
    std::vector<mem::StateBufferId> k, v, idx, gdp, conv;
    mem::StateBufferId logits{};
    mem::StateBufferId mtp_k{}, mtp_v{}, mtp_idx{}, h_last{};
    mem::StateBufferId lora_scratch{};
    mem::StateBufferId lora_scratch_side{};
  };
  [[nodiscard]] StateLayout DeclareState() const;
  [[nodiscard]] Scratch& PrefillScratch(int rows);
  /// Sets the rows of the pass whose final streams are read: without the MTP
  /// head, the logit rows and the in-pass checkpoints'.
  void FinalRows(Scratch& sc, int rows, int logit_rows,
                 const hip::DeviceLoraPlan* lora) const;
  /// The last block after its mixer (whose normed output is `mixed`) for
  /// sc.final_rows only.
  void FinishRows(const DeviceBlock& b, Scratch& sc, const _Float16* mixed);
  /// Waits, asleep, for everything a prompt pass queued on stream_.
  void FinishPrefill(const char* what);
  [[nodiscard]] bool WideFits() const;
  /// With streamed experts: the stream_wide_ entry for the next passes of a
  /// prompt (PlanStreamedWidth with what the host has free now), or -1.
  [[nodiscard]] int StreamedWidthFor(std::size_t remaining, std::size_t limit,
                                     std::size_t cover) const;
  /// Bytes the expert cache gives back for stream_wide_[i].
  [[nodiscard]] std::uint64_t StreamedEviction(std::size_t i) const;
  /// Maps the narrowest stream_wide_ entry of `rows` rows, in memory the
  /// expert cache gives back until ReleasePrefillScratch. False, with nothing
  /// mapped, when it does not fit.
  [[nodiscard]] bool MapStreamedWide(std::size_t rows);
  /// Without demand mapping: allocates and carves wide_block_ (false when
  /// the device refuses it).
  [[nodiscard]] bool AllocateWideScratch();
  /// Address space of the wide prefill scratch, and the memory a wide pass
  /// needs beyond it.
  static constexpr std::size_t kWideArenaBytes = std::size_t{24} << 30;
  static constexpr std::size_t kStreamedArenaBytes = std::size_t{48} << 30;
  static constexpr std::size_t kWideSpare = std::size_t{512} << 20;
  /// Alignment of the wide scratch's buffers in wide_block_.
  static constexpr std::size_t kWideAlign = 256;
  /// One pass of `rows` tokens at `pos0`: the layer loop. Writes logits for
  /// the rows [rows - logit_rows, rows) to `logits_out`.
  /// With `follow`, the MTP rows catch up with the pass (MtpFollow).
  void Pass(Session& s, Scratch& sc, const std::int32_t* tokens_host, int rows,
            int logit_rows, float* logits_out, const PrefillYield* yield,
            bool follow);
  void Block(Session& s, Scratch& sc, int il, int rows, std::size_t pos0);
  /// The K, V and indexer-key rows of an MQA block for `xa` (sc.proj holds
  /// them after; with `with_q`, the queries too). With `xq`, the indexer
  /// query's LayerNorm of `xa` to sc.xq as well.
  /// With `il` and `lora`, adds the block's attention q/k/v updates to the
  /// fused projection before the cache/norm epilogue.
  void MqaStoreKv(const DeviceBlock& b, Session::Mqa& kv, Scratch& sc, int rows,
                  std::size_t pos0, const float* xa, bool with_q,
                  bool xq = false, int il = -1,
                  const hip::DeviceLoraPlan* lora = nullptr);
  /// The mixer of block `il` for a DecodeBatch (sc.batch): the projections
  /// for every row at once, each row's cache work on its own session.
  /// il < 0: the MTP layer's mixer (each lane's session's MTP cache).
  void BatchMixer(const DeviceBlock& b, int il, Scratch& sc, int rows,
                  const hip::DeviceLoraPlan* lora = nullptr);
  /// MtpDraft of every session (MtpDraftGreedyBatch): each session's
  /// hidden to draft_hidden_ [step][i], its shortlist ids and logits to
  /// sl_ids_ / sl_logits_ [i][kShortlist].
  void MtpDraftBatch(std::span<Session* const> sessions,
                     std::span<const std::int32_t> tokens, int step);
  /// Rows [row0, row0 + rows) of a batched pass: one session's tokens from
  /// pos0.
  using Lane = BatchLane<Session>;
  /// The layer loop and head over the lanes' rows (logits [rows][vocab]).
  void LanesPass(std::span<const Lane> lanes,
                 std::span<const std::int32_t> tokens, float* logits,
                 std::span<bool> lora_failed = {});
  /// MtpFollow for a lane of the last batched pass that keeps `keep` rows.
  void LaneFollow(const Lane& lane, int keep);
  /// LaneFollow(lanes[l], keep[l]) of every lane (`tokens`: the batched
  /// pass's rows), the MTP rows of all lanes in one pass.
  void LanesFollow(std::span<const Lane> lanes, std::span<const int> keep,
                   std::span<const std::int32_t> tokens);
  /// Records that the session keeps n rows of the last Verify or
  /// VerifyBatch: its log rows row0 + (path & 15), row0 + ((path >> 4) & 15),
  /// ... (Session::PendingRollback).
  void KeepRows(Session& s, int row0, int n, std::uint64_t path);
  /// Turns to the other log for a pass that records its rows, settling the
  /// sessions that still have kept rows there.
  void NextLog();
  /// Hands the session's pending rows to the pass that applies them.
  [[nodiscard]] static hipk::GdpReplay TakeReplay(Session& s);
  /// Sets b.fold_up / b.fold_down from the expert scale ranges (load time).
  void CheckMoeFold(DeviceBlock& b) const;
  /// The streamed experts' store over the trunk's MoE blocks (Load).
  void CreateExpertStore(const std::vector<BlockWeights>& blocks,
                         std::uint64_t cache_bytes);
  /// y = W x: the prefill GEMM in prompt passes, else the decode GEMV.
  void Mm(Scratch& sc, const hipk::Q8Matrix& w, const float* x, int ldx,
          float* y, int ldy, int rows, hipk::Epilogue ep);
  /// Values, `width` a row, that are finite exactly when the logits Head
  /// computed are (a screened row has -inf for each logit it leaves out).
  struct HeadCheck {
    const float* values{};
    std::uint32_t width{};
  };
  /// Logits of `rows` rows of x (kEmbd floats each) into `logits`, screened
  /// with the margin `screen`.
  HeadCheck Head(Scratch& sc, const float* x, float* logits, int rows,
                 std::optional<HeadScreen> screen = {},
                 const hip::DeviceLoraPlan* plan = nullptr);
  /// Mm of an HC read that holds F16 values when `x_f16` (prompt passes).
  void MmRead(Scratch& sc, const hipk::Q8Matrix& w, const float* x, bool x_f16,
              int ldx, float* y, int ldy, int rows, hipk::Epilogue ep);
  /// Whether `site` has at least one factor in the request's plan.
  [[nodiscard]] static bool SiteUpdated(const hip::DeviceLoraPlan* plan,
                                        std::uint32_t site);
  /// Add the selected factors to the base projection. Pitches are in
  /// elements; a zero pitch selects packed rows. Input can be IEEE half.
  void ApplyLora(const Scratch& sc, const hip::DeviceLoraPlan* plan,
                 std::uint32_t site, const void* x, bool x_f16,
                 std::uint32_t x_pitch, float* y, std::uint32_t y_pitch,
                 int rows, hipStream_t stream) const;
  /// Add the updates of block `il`'s mixer input projections, which read
  /// `x`, to their columns of the fused projection.
  void ApplyMixerLora(
      const Scratch& sc, const hip::DeviceLoraPlan* plan, int il,
      std::initializer_list<std::pair<LoraSlot, int>> projections,
      const float* x, float* proj, int ld_proj, int rows) const;
  /// Update the fused MQA projection before reading Q or storing K and V.
  void ApplyMqaLora(const Scratch& sc, const hip::DeviceLoraPlan* plan, int il,
                    const float* x, int rows, bool with_q) const;
  /// Which rows' logits are not finite. Valid until the next check on this
  /// engine.
  [[nodiscard]] std::span<const std::uint32_t> LoraLogitFlags(
      const HeadCheck& check, int rows) const;
  void CheckLoraLogits(const hip::DeviceLoraPlan* plan, HeadCheck check,
                       int rows) const;
  /// Attention mixer of an MQA block on `xa` into sc.upd. Runs held experts
  /// (Scratch::experts_held, with `add_later`) once the keys are selected.
  void MqaMixer(const DeviceBlock& b, Session::Mqa& kv, Scratch& sc, int rows,
                std::size_t pos0, const float* xa, bool add_later = false,
                int il = -1, const hip::DeviceLoraPlan* lora = nullptr);
  /// Dense or shared expert: up, squared ReLU, down. Each LoRA update
  /// follows its projection, before the next operation consumes it.
  void FfnPair(Scratch& sc, const DeviceBlock& b, const float* x, bool x_f16,
               int rows, hipStream_t st, int il,
               const hip::DeviceLoraPlan* lora);
  /// Queues the block's routed experts, from the router to the normed latent
  /// (sc.latn), on side_ (joined by lat_ev_), beside the block's mixer and
  /// shared expert; false, queueing nothing, when not supported. With
  /// `add_later` also their latent_up, to sc.lup: the caller's next residual
  /// write adds sc.upd_add to the update. With `mx`, first makes xs, its norm.
  /// With `routes_only` just the routes and the latent: RunExperts follows.
  /// With `il` and `lora`, adds the block's latent-down update before the
  /// experts read sc.lat.
  bool QueueExperts(const DeviceBlock& b, Scratch& sc, int rows,
                    const float* xs, bool add_later, const float* mx = nullptr,
                    bool routes_only = false, int il = -1,
                    const hip::DeviceLoraPlan* lora = nullptr);
  /// Run the two expert projections with each route in its own row.
  void ExpertSlots(hipStream_t st, const hipk::Mxfp4Experts& up,
                   const hipk::Mxfp4Experts& down, Scratch& sc, int rows,
                   int il, const hip::DeviceLoraPlan* lora);
  void RunExperts(const DeviceBlock& b, Scratch& sc, int rows, bool add_later,
                  int il, const hip::DeviceLoraPlan* lora);
  /// Weight prefetches of narrow passes (hipk::Prefetch) on side_: the block
  /// after `b`'s input projection once its down projection is done, and what
  /// follows `b`'s GDP mixer once its projection is.
  void PrefetchInput(const DeviceBlock& b, int rows);
  void PrefetchAfterGdp(const DeviceBlock& b);
  /// After the last launch of a decode pass or a draft: what a next draft and
  /// a next pass read first, while the host picks the token.
  void PrefetchNext(bool drafting);
  [[nodiscard]] const hipk::Q8Matrix* NextInput(const DeviceBlock& b) const;
  /// Routed + shared experts into sc.upd (shared on `xf`, F16 values when
  /// `xf_f16`; routed on `xs`).
  void MoeFfn(const DeviceBlock& b, Scratch& sc, int rows, const float* xf,
              bool xf_f16, const float* xs, int il = -1,
              const hip::DeviceLoraPlan* lora = nullptr);
  /// Router logits and the top 10 of `xs` into sc.ids / sc.wts, on `on`
  /// (stream_ when null).
  void Route(const DeviceBlock& b, Scratch& sc, int rows, const float* xs,
             hipStream_t on = nullptr);
  /// A streamed block's Route on sc.xs before its mixer, then route_ev_.
  void RouteEarly(const DeviceBlock& b, Scratch& sc, int rows);
  /// The store's tables for the routes RouteEarly recorded, into the
  /// experts' `table`.
  /// In decode without expert updates, the cached experts run and the next
  /// MoE block's misses are predicted (OverlapExperts); returns the ids left
  /// to run: sc.ids, or the read experts alone (the others' slots are -1).
  const std::int32_t* PrepareExperts(const DeviceBlock& b, Scratch& sc,
                                     int rows, hipk::Mxfp4Experts* up,
                                     hipk::Mxfp4Experts* down,
                                     bool update_experts);
  /// Runs a decode pass's cached experts (`hit_ids`: the others are -1) and
  /// routes the next MoE block on the streams they leave, whose misses the
  /// store then reads behind this block's.
  void OverlapExperts(const DeviceBlock& b, Scratch& sc, int rows,
                      const hipk::Mxfp4Experts& up,
                      const hipk::Mxfp4Experts& down,
                      const std::int32_t* hit_ids);
  /// MTP head over `rows` rows from MTP row `mpos0`: tokens (device), trunk
  /// or MTP hidden `h` [rows][3072]. The last row's normed MTP hidden goes
  /// to `hidden_out` when non-null.
  /// Null `tokens`: one row of `token`.
  void MtpRows(Session& s, Scratch& sc, const std::int32_t* tokens,
               const float* h, int rows, std::size_t mpos0, float* hidden_out,
               bool kv_only = false, std::int32_t token = 0);
  /// After a pass of sc rows at `pos0` that keeps `keep` rows: runs the MTP
  /// rows up to position pos0 + keep - 2 and saves h_last.
  void MtpFollow(Session& s, Scratch& sc, std::size_t pos0, int keep);
  /// Overwrites the embedded rows of positions [pos0, pos0 + rows) that the
  /// session's input rows cover: row t at dst + t * copies * kEmbd, `copies`
  /// times.
  void ApplyInputRows(const Session& s, float* dst, int copies,
                      std::size_t pos0, int rows);

  Config config_;
  std::size_t max_context_{0};
  std::shared_ptr<const core::GgufReader> reader_;
  hip::DeviceLoraModel lora_model_;
  std::vector<DeviceBlock> blocks_;
  /// Streamed routed experts (null: resident); the reader's files outlive it.
  std::unique_ptr<expert_stream::Store> expert_store_;
  int moe_layers_{0};
  int last_moe_layer_{-1};  // the store's last prepared layer
  expert_stream::ResidencyDecision streaming_decision_;
  hipEvent_t route_ev_{};  // a streamed block's routes are written
  /// Predicted routes (OverlapExperts): device scratch, and per MoE layer the
  /// pinned ids and the event that signals them (the store's thread reads
  /// them; both outlive it).
  struct RoutePrediction {
    float *latn{}, *upd{}, *xs{}, *logits{}, *wts{};
    std::int32_t* ids{};
    std::int32_t* host{};  // [moe_layers][kMaxBatchRows * 10]
    std::vector<hipEvent_t> ready;
  };
  RoutePrediction predict_;
  hipk::Q8Matrix token_embd_{}, output_{};
  const float* output_norm_{};
  const float* hc_head_read_{};
  void* arena_{nullptr};
  std::size_t weight_bytes_{0};
  std::size_t device_bytes_{0};  // buffer_bytes()
  std::size_t pinned_bytes_{0};
  hipStream_t stream_{};
  // Decode and verification run the latent down and the shared expert here,
  // beside the routed experts on stream_: fork_ev_ hands over the FFN reads,
  // lat_ev_ returns the latent, join_ev_ the shared expert's update.
  hipStream_t side_{};
  hipEvent_t fork_ev_{}, lat_ev_{}, join_ev_{};
  // The MQA indexer's head weights (idx_ev_), beside side_'s experts; in
  // prompt passes the latent down and the shared expert.
  hipStream_t idx_side_{};
  hipEvent_t idx_ev_{};
  unsigned* gdp_sync_{nullptr};  // hipk::GdpDecodeFused counters (stream_)
  std::size_t gdp_sync_bytes_{0};
  unsigned* gdp_pairs_{nullptr};  // hipk::GdpMegaArgs::pairs_done
  unsigned gdp_launches_{0};      // that count into it
  unsigned* down_done_{nullptr};  // hipk::ColGemvQ8's blocks done, and queued
  unsigned down_queued_{0};
  // True when stream_ and side_ executed concurrently at load (distinct
  // hardware queues); false disables cross-stream spin-waits (prefetch, expert
  // hold).
  bool side_concurrent_{false};
  std::unique_ptr<Scratch> prefill_scratch_;  // kNarrowPassRows, resident
  std::unique_ptr<mem::ScratchArena> prefill_arena_;  // wide_scratch_'s rows
  std::unique_ptr<Scratch> wide_scratch_;             // kPassRows
  std::size_t wide_set_{0};                           // its ScratchArena set
  // Streamed experts: one per kStreamedWideRows, in arena sets wide_set_ + i.
  std::vector<std::unique_ptr<Scratch>> stream_wide_;
  bool store_held_{false};  // the expert cache gave memory to the mapped one
  // Without demand mapping: wide_scratch_'s rows, from the first wide pass.
  void* wide_block_{nullptr};
  std::size_t wide_bytes_{0};  // its size (0: no wide passes)
  hipEvent_t cancel_ev_[2]{};  // pacing of the cancellation points
  hipEvent_t pass_ev_{};       // the end of a prompt pass (FinishPrefill)
  std::unique_ptr<Scratch> decode_scratch_;

  // MTP head (sidecar).
  bool mtp_loaded_{false};
  std::unique_ptr<core::GgufReader> mtp_reader_;
  DeviceBlock mtp_block_{};
  hipk::Q8Matrix mtp_eh_proj_{};
  const float* mtp_enorm_{};
  const float* mtp_hnorm_{};
  const float* mtp_head_norm_{};
  void* mtp_arena_{nullptr};
  std::size_t mtp_bytes_{0};
  /// The shortlist head: signs of every output row rank the vocabulary,
  /// the Q8 rows rescore the best kShortlist.
  std::uint32_t* sign_bits_{};
  float* sign_scale_{};
  std::int32_t* sign_dims_{};
  float* sign_spread_{};
  hipk::SignMatrix sign_head_{};
  /// Q4 screen of the output head (greedy verification; with a drafter).
  hipk::ScreenMatrix screen_head_{};
  std::byte* screen_sketch_{nullptr};  // screen_head_'s memory
  void* screen_scratch_{nullptr};
  /// [kMaxBatchRows][vocab]: an adapter's update of the screened head.
  /// Allocated with the first adapter that has one.
  float* head_update_{nullptr};
  float* col_scratch_{nullptr};  // ColGemvQ8 partial sums
  std::size_t col_scratch_bytes_{0};
  /// Device buffers of derived weights (screen head, column copies).
  std::vector<void*> owned_;
  std::int32_t* sl_ids_{};  // [kMaxVerifyBatch][kShortlist]
  float* sl_logits_{};      // [kMaxVerifyBatch][kShortlist]
  float* mtp_hidden_{};     // [kMaxVerifyRows][3072]
  // MtpDraftBatch: [kMaxVerifyRows steps][kMaxVerifyBatch][3072], and the
  // sessions of each step's rows.
  float* draft_hidden_{};
  std::array<std::array<const Session*, kMaxVerifyBatch>, kMaxVerifyRows>
      draft_rows_{};
  /// Pinned host results the draft and argmax kernels write themselves
  /// (read after the stream's synchronization, no copy launches); host_dev_
  /// is its device address.
  struct HostOut {
    std::int32_t pick_token;
    float pick_prob;
    std::int32_t argmax[kMaxBatchRows];
    float argmax_value[kMaxBatchRows];
    std::int32_t top_ids[kMaxDraftTop];
    float top_vals[kMaxDraftTop];
    // Each lane of a batched draft step: its greedy pick, or its best.
    std::int32_t lane_pick[kMaxVerifyBatch];
    float lane_prob[kMaxVerifyBatch];
    std::int32_t lane_ids[kMaxVerifyBatch * kMaxDraftTop];
    float lane_vals[kMaxVerifyBatch * kMaxDraftTop];
    unsigned wait_gave_up;  // hipk::WaitBound, until Synchronize or Settle
    std::uint32_t lora_status[kMaxBatchRows];
  };
  hip::HostAllocations host_storage_;  // host_out_, kept out of compaction
  HostOut* host_out_{};
  HostOut* host_dev_{};
  hipk::WaitBound waits_;  // of every launch with waits
  /// Whether a wait gave up (stream_ idle); then logs it and zeroes the
  /// counters and the word.
  bool TakeWaitError();
  float* batch_logits_{};  // [kMaxBatchRows][vocab]
  float* lane_h_{};        // [kMaxVerifyRows][3072]: a lane's xh_all
  std::vector<Lane> verify_lanes_;
  std::vector<std::int32_t> verify_tokens_;  // the last VerifyBatch's rows
  std::vector<int> gdp_ordinal_;             // per block, -1 for MQA
  int gdp_blocks_{0};
  // In-pass checkpoints [kMaxPassCheckpoints][...].
  float* cp_state_{};   // [GDP blocks][state]
  float* cp_conv_{};    // [GDP blocks][conv]
  float* cp_logits_{};  // [kVocab]
  float* cp_h_last_{};  // [3072]: the boundaries' head rows (h_last with MTP)
  float* logs_{};       // the two verification row logs (RowLog)
  /// Which of the two logs the last verification wrote: the next one applies
  /// its kept rows while it writes the other.
  int log_side_{0};
  /// The sessions with pending rows in each log.
  std::shared_ptr<Session::LogOwners> log_owners_ =
      std::make_shared<Session::LogOwners>();
  std::size_t verify_pos0_{0};
  int verify_rows_{0};
  bool verify_logged_{false};  // the last verification recorded its rows
  int verify_tree_mode_{0};
  std::int32_t verify_row3_token_{0};
  const Session* verify_session_{nullptr};
};

}  // namespace gufo::models::nemochonk
