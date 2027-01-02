#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_EXECUTOR_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_EXECUTOR_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/experimental/device_lora.hpp>
#include <gufo/ext/experimental/host_allocations.hpp>
#include <gufo/ext/experimental/state_memory.hpp>
#include <gufo/ext/session_mode.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "src/families/qwen/kernels/ops/token.hpp"
#include "src/families/qwen/qwen4exp_engine/hidden_rows.hpp"
#include "src/families/qwen/qwen4exp_engine/mtp_sampling.hpp"
#include "src/families/qwen/qwen4exp_engine/qwen4exp_continuation_hooks.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/blaslt.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/step_reader.hpp"
#include "src/families/qwen/qwen4exp_engine/screened_row.hpp"
#include "src/families/qwen/qwen4exp_engine/stages.hpp"
#include "src/families/qwen/qwen4exp_kernels/qwen4exp_ops.hpp"
#include "src/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/families/qwen/vision/device_input.hpp"

namespace gufo::models::qwen4exp {
class Session;
}  // namespace gufo::models::qwen4exp
namespace gufo::distributed {
class TpCommunicator;
}  // namespace gufo::distributed
namespace gufo::hip {
class BufferSink;
}  // namespace gufo::hip
namespace gufo::models::qwen4exp::rocm {
class Executor;
}  // namespace gufo::models::qwen4exp::rocm

namespace gufo::ext::qwen::qwen4exp {
/// The executor behind DefaultStages.
struct DefaultStagesImpl {
  const models::qwen4exp::rocm::Executor* executor{nullptr};
};
}  // namespace gufo::ext::qwen::qwen4exp

namespace gufo::models::qwen4exp::rocm {

class Session;
class SnapshotAllocator;

/// The widest head pass that screens (Executor::Forward's `screen`).
inline constexpr std::uint32_t kScreenRows = 8;
struct ArgmaxCandidate;
struct SnapshotHeader;
struct SnapshotRegistry;
struct SnapshotLineage;
struct PrefillCheckpoint;

struct SnapshotBlock;
struct SnapshotChunk;

/// Mutable checkpoint state is copied immediately; committed rows borrow
/// append-only device storage until a rewind needs their shared device copy.
/// Byte readers assemble the payload under the same lock used by writers.
class SnapshotState {
public:
  void Materialize() const;
  [[nodiscard]] std::uint64_t DeviceBytes() const;

private:
  friend class Executor;
  friend class Session;
  friend struct SnapshotRegistry;
  struct Saved {
    std::uint64_t offset;
    std::uint64_t bytes;
    std::shared_ptr<const SnapshotChunk> chunk;
  };
  struct Region {
    void* device;
    std::uint8_t* host;
    std::uint64_t bytes;
    std::uint64_t live_bytes;
    std::uint64_t pending_bytes;
    std::uint64_t row_bytes;
    bool draft;
    bool pooled;
    std::vector<Saved> saved;
  };
  void Preserve(std::uint32_t position, std::uint32_t mtp_position,
                std::uint32_t blocks, std::uint32_t mtp_blocks,
                bool detach = true) const;
  /// Materialize with the registry mutex already held.
  void MaterializeLocked() const;
  std::shared_ptr<SnapshotRegistry> registry_;
  std::shared_ptr<const SnapshotLineage> lineage_;
  std::shared_ptr<void> storage_;
  mutable std::vector<Region> regions_;
  std::uint8_t* payload_ = nullptr;
  mutable std::shared_ptr<void> mutable_storage_;
  std::uint8_t* mutable_device_ = nullptr;
  std::uint64_t mutable_offset_ = 0;
  std::uint64_t mutable_bytes_ = 0;
  // The other small non-row regions (indexer ring, draft state, kept rows),
  // also frozen on the device until a byte reader needs them. Copying them
  // into untouched pageable payload pages cost several ms per capture.
  struct Extra {
    std::uint64_t offset;
    std::uint64_t bytes;
    std::uint8_t* device;
  };
  mutable std::vector<Extra> extras_;
  mutable std::shared_ptr<void> extra_storage_;
  std::uint64_t extra_bytes_ = 0;
};

/// Per-sequence state on the device: recurrent SSM state, KV and indexer
/// caches, PLE conv history, plus the host-side n-gram window. A
/// speculative forward additionally keeps per-token snapshots of every
/// recurrent buffer so the batch can be cut back to its accepted prefix.
class Session {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  [[nodiscard]] bool mtp_enabled() const noexcept { return mtp_enabled_; }
  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
  [[nodiscard]] std::uint32_t max_context() const noexcept {
    return max_context_;
  }
  /// Drops every token; the next Forward starts at position 0. Cache slot
  /// reassignment may retain the bounded speculative scratch (MTP or
  /// DFlash2 rollback rows) and its recorded graphs.
  void Reset(bool reuse_scratch = false);
  void SetCancellationCheck(std::function<bool()> check);
  [[nodiscard]] bool CheckCancellation(std::string* error) const;
  [[nodiscard]] bool Cancelled() const noexcept { return cancelled_; }
  [[nodiscard]] std::uint64_t MutationEpoch() const noexcept {
    return mutation_epoch_;
  }
  [[nodiscard]] std::size_t AllocatedBytes() const noexcept;
  /// The account of this session's K/V regions.
  [[nodiscard]] const std::shared_ptr<gufo::mem::StateAccount>& state_account()
      const noexcept {
    return account_;
  }
  /// PLE rows this session has gathered, including prefetches, since creation.
  [[nodiscard]] NgramTotals NgramRowTotals() const noexcept {
    return ngram_counters_.Load();
  }
  [[nodiscard]] bool OwnsSnapshot(
      const SnapshotState& snapshot) const noexcept {
    return snapshots_ == snapshot.registry_;
  }
  void ConfigureVision(std::shared_ptr<const qwen::vision::Prompt> prompt,
                       std::shared_ptr<qwen::vision::Encoder> encoder,
                       hipStream_t stream);
  void PrepareVision(hipStream_t stream);
  void RestoreVisionLayout(const qwen::vision::RopeLayout& layout,
                           hipStream_t stream);
  [[nodiscard]] const qwen::vision::RopeLayout& VisionLayout() const noexcept {
    return vision_input_.layout();
  }

private:
  friend class Executor;
  friend struct ExecutorTestAccess;  // eager/replay checks in GPU tests
  friend struct PrefillCheckpoint;
  friend class gufo::models::qwen4exp::ContinuationAdapter;
  friend class gufo::models::qwen4exp::Session;
  friend struct ext::qwen::qwen4exp::AttentionArgs;
  friend struct ext::qwen::qwen4exp::LinearAttentionArgs;
  Session() = default;

  struct LinearState {
    float* conv_state{nullptr};    ///< [kernel-1][channels]
    float* state{nullptr};         ///< [v_heads][d][d]
    RollbackRows conv_snapshots;   ///< [max_spec-1][kernel-1][channels]
    RollbackRows state_snapshots;  ///< [max_spec-1][v_heads][d][d]
    float* ring{nullptr};          ///< GdnChainWords' update rows of this layer
  };
  struct AttentionState {
    const qwen::vision::DeviceRope* rope{nullptr};
    __half* k_cache{nullptr};  ///< [max_context][kv_heads*d]
    __half* v_cache{nullptr};  ///< [max_context][kv_heads*d]
    float* index_k{nullptr};   ///< [index_capacity_][indexer_dim] raw ring
    __half* block_k{nullptr};  ///< [max_context/ratio][indexer_dim]
  };
  /// Per-launch values the kernels read from device memory, so a captured
  /// graph replays at any position.
  struct Control {
    std::uint32_t position;      ///< first position of the trunk batch
    std::uint32_t blocks;        ///< indexer blocks pooled so far
    std::uint32_t mtp_position;  ///< first position of the draft batch
    std::int32_t hidden_row;     ///< kept trunk row the draft reads, or -1
    std::uint32_t mtp_blocks;    ///< complete predictor indexer blocks
    std::uint32_t gdn_keep;      ///< kept rows of a pending rollback, or 0
    GdnChainWords gdn_chain;     ///< the fused route's chained state
    /// A screened head's selections, one per logit row.
    qwen4exp_mmq_screen_selection screen[kScreenRows];
  };
  struct MtpState {
    __half* k_cache{nullptr};
    __half* v_cache{nullptr};
    float* index_k{nullptr};
    __half* block_k{nullptr};
    std::uint32_t blocks{0};
    float* h{nullptr};  ///< [hc_dim] wide residual handed to the next draft
    float* target_hidden{nullptr};  ///< last max_speculative trunk rows
    std::uint32_t position{0};
    bool residual_valid{false};
    /// The request's draft table (draft_vocab.hpp): its own
    /// DeviceModel::draft_table_rows() output() rows, and the token IDs of
    /// those and of the shared extension rows, -1 for an empty slot. Drafts
    /// score `draft_table_rows`: the own rows, plus the rows of the extension
    /// groups it holds (Executor::ExtendDraftTable).
    std::uint8_t* draft_rows{nullptr};
    std::int32_t* draft_ids{nullptr};
    std::uint32_t draft_table_rows{0};
    /// The extension groups the table holds, one bit each.
    std::uint32_t draft_extension{0};
  };

  mutable bool cancelled_{false};
  std::uint64_t mutation_epoch_{0};
  const Executor* owner_{nullptr};
  /// The request adapter plan of this session's target passes (null:
  /// stock), and the plan it replaced, kept until that plan's work ends.
  std::unique_ptr<hip::DeviceLoraPlan> lora_, retired_lora_;
  std::span<float> lora_scratch_;
  qwen::vision::DeviceInput vision_input_;
  std::uint32_t max_context_{0};
  bool mtp_enabled_{false};
  /// Last claim on the executor's projected embedding rows (zero after reset).
  std::uint64_t projection_epoch_{0};
  // Row zero is the usual download target. A narrow solo verification can
  // write all rows here and expose a kept row until the next session mutation.
  hip::HostAllocations frontier_storage_;
  float* pinned_frontier_{nullptr};
  float* mapped_frontier_{nullptr};  ///< device address of the same rows
  std::uint32_t index_capacity_{0};  ///< power-of-two raw indexer ring rows
  std::uint32_t position_{0};
  /// Dynamic YaRN: the factor this session's cached keys are rotated with,
  /// and the rope constants its rope launches use for it.
  float yarn_factor_{1.0F};
  YarnRope yarn_rope_{};
  ContinuationHooks* continuation_hooks_{nullptr};
  std::vector<LinearState> linear_;
  std::vector<AttentionState> attention_;
  float* ple_history_{nullptr};  ///< [PleConvHistory()][hc_dim]
  RollbackRows ple_snapshots_;   ///< [max_spec-1][PleConvHistory()][hc_dim]
  NgramHistory ngram_;
  std::vector<NgramHistory> ngram_snapshots_;
  // Prefetches count against the const session that will consume them.
  mutable NgramCounters ngram_counters_;
  std::uint32_t spec_base_{0};    ///< position before the speculative batch
  std::uint32_t spec_tokens_{0};  ///< tokens of the pending speculative batch
  /// Kept rows of a rollback whose recurrent state and convolution history
  /// the next decode pass rebuilds from the rollback rows (GdnPending), or
  /// 0. Until then those buffers still hold the verification's last rows;
  /// Executor::MaterializeGdn() applies the rollback for any other reader.
  mutable std::atomic<std::uint32_t> gdn_pending_{0};
  /// The chained recurrent state (GdnChainWords) of decode passes: update
  /// rows from ring slot chain_start_ that the state in memory still lacks,
  /// and the kept rows of the last chained verification's convolution
  /// history, or 0. MaterializeGdn() applies both.
  mutable std::uint32_t chain_start_{0};
  mutable std::uint32_t chain_rows_{0};
  mutable std::uint32_t gdn_conv_pending_{0};
  /// The pending speculative batch chained its recurrent state.
  bool chain_spec_{false};
  float* ring_allocation_{nullptr};
  /// The quantized head inputs of this session's last screened pass
  /// (Executor::Forward's `screen`), allocated with its first one, and
  /// that pass's number (Executor::ScreenedPass).
  void* screen_inputs_{nullptr};
  std::uint64_t screen_pass_{0};
  /// The copy read whose rows are being decided (Executor::ReadCopies), or 0.
  std::uint64_t read_pass_{0};
  MtpState mtp_;
  Control* control_{nullptr};
  std::uint32_t blocks_{0};  ///< host shadow of Control::blocks
  /// Captured decode graphs by batch shape, and the shapes that ran eagerly
  /// once (the GEMM tier's arena must be grown before capture).
  std::unordered_map<std::uint64_t, hipGraphExec_t> graphs_;
  std::unordered_set<std::uint64_t> warmed_;
  /// DeviceLoraPlan::SteeringGraphIdentity of the steered target graphs in
  /// graphs_ (key bit 37): their kernel arguments bake its terms.
  std::uint64_t steer_graph_identity_{0};
  /// The session's declared state (Executor::DeclareSessionState); the
  /// pointers above and the regions below point into it.
  std::unique_ptr<gufo::mem::SessionState> state_;
  /// Charges the K/V regions' pages to the shared state budget.
  std::shared_ptr<gufo::mem::StateAccount> account_;
  /// Trunk and MTP K/V, one region per buffer, backed as rows are written.
  std::vector<std::shared_ptr<gufo::mem::Region>> kv_regions_;
  std::vector<std::shared_ptr<gufo::mem::Region>> mtp_kv_regions_;
  /// Pooled indexer keys, one region per attention layer and one for the
  /// predictor. Small (17 MiB at 262,144 tokens), so backed whole; regions
  /// so checkpoints share their pages like the K/V's.
  std::vector<std::shared_ptr<gufo::mem::Region>> pooled_regions_;
  std::vector<std::shared_ptr<gufo::mem::Region>> mtp_pooled_regions_;
  std::size_t allocated_bytes_{0};
  std::size_t rollback_bytes_{0};
  std::function<bool()> is_cancelled_;
  std::vector<float*> rollback_allocations_;
  std::uint32_t rollback_depth_{0};
  /// Device copy of every layer's state_snapshots, then conv_snapshots
  /// ([2][num_layers]), which GdnPending reads; updated as rows are added.
  RollbackRows* rollback_table_{nullptr};
  void TrimRollback(std::uint32_t depth) noexcept;
  mutable std::shared_ptr<SnapshotRegistry> snapshots_;
  mutable std::shared_ptr<const SnapshotLineage> snapshot_lineage_;
  mutable std::uint32_t snapshot_position_{0};
  mutable std::uint32_t snapshot_mtp_position_{0};
  void PreserveSnapshots(std::uint32_t position,
                         std::uint32_t mtp_position) const;
};

/// A frozen mutable frontier with append-only caches owned by its live session.
/// It is consumed before another forward can reuse the checkpoint arena.
struct PrefillCheckpoint {
  ~PrefillCheckpoint();
  std::unique_ptr<Session> state;
  Session* source = nullptr;
  std::uint32_t tokens = 0;
  std::uint32_t hidden_rows = 0;
  std::vector<float> logits;
  /// DFlash2: the checkpoint's context window (Executor::kDflashPrefillRows
  /// encoded rows of hidden F16, the first `dflash_rows` valid), in its slot.
  void* dflash_window = nullptr;
  std::uint32_t dflash_rows = 0;
};

/// Runs the trunk graph on the GPU for one session at a time. Buffers are
/// sized once for `max_batch` tokens; longer prompts are fed in chunks.
class Executor {
public:
  /// Dynamic YaRN (with a configured YaRN factor): a session runs unscaled
  /// while it fits the native context and takes the smallest whole factor
  /// covering its positions past it, up to the configured one; its cached
  /// keys are re-rotated when the factor changes.
  [[nodiscard]] bool DynamicYarn() const noexcept { return dynamic_yarn_; }
  [[nodiscard]] float YarnLevelFor(std::size_t end_position) const noexcept;
  /// Rows, at most `cap`, from YarnLevelFor(end) on that keep its level
  /// (DynamicYarnLevelRows); `cap` without dynamic YaRN.
  [[nodiscard]] std::size_t YarnLevelRows(std::size_t end,
                                          std::size_t cap) const noexcept;
  [[nodiscard]] float YarnFactor(const Session& s) const noexcept {
    return s.yarn_factor_;
  }
  bool SetYarnFactor(Session& s, float factor, std::string* error_msg);
  /// After a restore: the session's keys are rotated with `factor`.
  void AdoptYarnFactor(Session& s, float factor);
  /// Writes `count` key rows from `first` as the native rotation would have
  /// written them, for a session whose factor is not 1. `pooled` selects the
  /// indexer block layout; `destination` holds only the requested rows.
  void CopyNativeKeys(const Session& s, const __half* rows, std::uint32_t first,
                      std::uint32_t count, bool pooled,
                      const qwen::vision::DeviceRope* rope, __half* destination,
                      hipStream_t stream, bool draft = false) const;

  struct Options {
    /// The model's per-launch operator table (required).
    const Qwen4expOps* ops{nullptr};
    /// Widest pass. Rows past `narrow_batch` take memory only while
    /// AcquireWidePasses() holds them (#952); without demand mapping the
    /// executor allocates `narrow_batch` rows and never runs wider passes.
    std::uint32_t max_batch{1};
    /// Rows every pass may take, backed for the executor's life. Zero (or
    /// a value of at least max_batch) means max_batch.
    std::uint32_t narrow_batch{0};
    /// Rows of logits (and hidden states) a Forward call may return.
    std::uint32_t max_logit_rows{1};
    /// Longest speculative batch; bounds the recurrent snapshot storage.
    std::uint32_t max_speculative{1};
    /// Longest kVerify batch, at least max_speculative and at most
    /// max_logit_rows; zero means max_speculative. An autoregressive session
    /// verifies grammar forced tokens (Session::PrepareDecode) in batches of
    /// up to this many rows; its snapshots keep no hidden rows for them.
    std::uint32_t max_verify{0};
    /// Largest session context. Zero selects the native context; values
    /// above it require YaRN (Config::MaxContextLength()).
    std::uint32_t max_context{0};
    /// Per-layer stages (stages.hpp); null runs the GGUF defaults. Must
    /// outlive the executor.
    ext::qwen::qwen4exp::Stages* stages{nullptr};
    std::uint32_t stage_hooks{ext::qwen::qwen4exp::kNoStageHooks};
    /// A DFlash2 drafter is attached (dflash2.hpp): speculative sessions
    /// verify its proposals, and every pass captures its target features
    /// (DflashFeatures) at these layers (Dflash2::TargetLayers; incoai's
    /// Flash-Next drafter: 6, 16, 26, 36 and 46, whose inputs are the
    /// completed outputs of layers 5..45); all zero: none.
    std::array<std::uint32_t, 5> dflash2_layers{};
    /// The features are each layer's mixed read, the hyper-connection mix its
    /// attention consumes, rather than the four-stream mean of the residual
    /// entering it (Dflash2::Feature).
    bool dflash2_mixed{false};
    /// Wide prefill passes keep the residual as BF16 between their combines
    /// (ModelTraits::bf16_prefill_residual).
    bool bf16_prefill_residual{false};
    /// Reserve a rank vector per verification row in adapter-capable slots.
    bool text_lora{false};
    bool mixed_lora{false};
    /// TP=2: exchanges `bytes` of this rank's partial sum at `data` with the
    /// peer and adds the peer's partial in place, queued on `stream` without
    /// waiting (see gufo::distributed::MakeTpAllReduce). Required, with
    /// `reduce_status`, for a split model.
    std::function<bool(float*, std::size_t, hipStream_t, std::string*)>
        all_reduce;
    /// The two halves of `all_reduce`, for sums that overlap other rows'
    /// computation (ForwardPair; see distributed::TpAllReduce). Required for
    /// a split model.
    std::function<bool(float*, std::size_t, hipStream_t, std::string*)>
        start_reduce;
    std::function<bool(float*, std::size_t, hipStream_t, std::string*)>
        finish_reduce;
    /// After the stream has drained: false with the first failure of a
    /// queued exchange.
    std::function<bool(std::string*)> reduce_status;
    /// Watches the GPU while Synchronize waits for it.
    std::shared_ptr<gufo::distributed::TpCommunicator> communicator;
  };

  /// Target feature rows of the last pass (DFlash2): F16 [rows][5 x hidden],
  /// each capture layer's feature (Options::dflash2_mixed). `ranges` map pass
  /// rows [first, first + rows) to buffer rows from `row`.
  struct DflashRange {
    std::uint32_t first{0};
    std::uint32_t rows{0};
    std::uint32_t row{0};
  };
  struct DflashFeatures {
    const _Float16* data{nullptr};
    std::array<DflashRange, kMaxPassCheckpoints + 1> ranges{};
    std::uint32_t count{0};
    /// The buffer row of pass row `r`, or -1 when it was not captured.
    [[nodiscard]] std::int64_t Row(std::uint32_t r) const noexcept {
      for (std::uint32_t i = 0; i < count; ++i)
        if (r >= ranges[i].first && r < ranges[i].first + ranges[i].rows)
          return ranges[i].row + (r - ranges[i].first);
      return -1;
    }
  };
  /// The drafter's context window: a prompt pass keeps the rows ending at
  /// its end and at each in-pass checkpoint.
  static constexpr std::uint32_t kDflashPrefillRows = 2048;
  [[nodiscard]] bool dflash2() const noexcept {
    return options_.dflash2_layers[0] != 0;
  }
  /// Whether speculative sessions are possible (MTP or DFlash2).
  [[nodiscard]] bool speculative() const noexcept {
    return has_mtp() || dflash2();
  }
  /// The last prompt pass's (`prompt`; empty after ClearDflashFeatures
  /// until one captures them) or other pass's features. Other passes replay
  /// captured graphs without the host: their rows [0, n) (n <= kWideRows)
  /// are always at the start of the small buffer.
  [[nodiscard]] DflashFeatures LastDflashFeatures(bool prompt) const noexcept {
    if (prompt)
      return dflash_last_[1];
    DflashFeatures f;
    f.data = dflash_small_;
    f.ranges[0] = {0, kWideRows, 0};
    f.count = 1;
    return f;
  }
  void ClearDflashFeatures(bool prompt) const noexcept {
    dflash_last_[prompt ? 1 : 0] = {};
  }

  ~Executor();
  /// For the thread that runs passes. Cache captures and restores beside
  /// them must not operate on it, nor read it: a pass may be recording a
  /// decode graph on it, or on the side stream it swaps in.
  [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }
  /// hipStreamSynchronize; a TP=2 rank's GPU that stops meanwhile is restarted.
  [[nodiscard]] hipError_t Synchronize(hipStream_t stream) const;
  Executor(const Executor&) = delete;
  Executor& operator=(const Executor&) = delete;

  /// What Create() and then CreateSession() allocate, in bytes.
  struct Need {
    /// GPU memory, and pinned host memory beside it.
    std::size_t buffer_bytes{0};
    std::size_t host_bytes{0};
    /// Per session: allocated with it, and only as it is used (its K/V and
    /// the rollback rows of its first verification).
    std::size_t session_bytes{0};
    std::size_t session_host_bytes{0};
    std::size_t session_growth_bytes{0};
  };
  /// Counts them for the model `planned` describes (DeviceModel::MeasuredFn)
  /// by the walk Create() allocates with. Asks the device for its name,
  /// allocates nothing on it and touches no executor that runs.
  [[nodiscard]] static Need Count(const DeviceModel& planned,
                                  const Options& options,
                                  core::SessionMode mode);
  /// Bytes Create() allocated: Count()'s buffer_bytes and host_bytes for this
  /// model.
  [[nodiscard]] std::size_t buffer_bytes() const noexcept {
    return buffer_bytes_;
  }
  [[nodiscard]] std::size_t host_bytes() const noexcept { return host_bytes_; }
  [[nodiscard]] static std::unique_ptr<Executor> Create(
      const DeviceModel& model, NgramTable* ngram, Options options,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::unique_ptr<Session> CreateSession(
      core::SessionMode mode, std::uint32_t max_context,
      std::string* error_msg = nullptr) const;
  [[nodiscard]] bool EnsureRollback(Session& session, std::uint32_t depth,
                                    std::string* error_msg) const;
  /// Bytes one session's state takes: its declared state
  /// (DeclareSessionState) plus `rollback_depth` rollback rows.
  [[nodiscard]] std::size_t SessionBytes(core::SessionMode mode,
                                         std::uint32_t max_context,
                                         std::uint32_t rollback_depth) const;
  /// Bytes of `depth` rollback rows of a session (EnsureRollback).
  [[nodiscard]] std::size_t RollbackBytes(std::uint32_t depth) const noexcept;
  /// The part of SessionBytes() a session maps only as it writes it: its
  /// K/V regions, zero without demand mapping.
  [[nodiscard]] std::size_t DemandMappedBytes(core::SessionMode mode,
                                              std::uint32_t max_context) const;
  [[nodiscard]] std::size_t DeferredScratchBytes() const;
  /// Backs the K/V rows of trunk positions below `trunk_end` and MTP
  /// positions below `mtp_end`, plus a tile of rows past each, before they
  /// are written or read; asks the page pool to map further ahead. Every
  /// K/V writer calls it first, cache restores included.
  [[nodiscard]] bool EnsureKv(Session& session, std::uint32_t trunk_end,
                              std::uint32_t mtp_end, std::string* error) const;
  /// Asks the page pool to back the rows EnsureKv() would, without waiting.
  void MapKvAhead(Session& session, std::uint32_t trunk_end,
                  std::uint32_t mtp_end) const;
  /// Before rows [first, end) of the trunk's K/V and blocks [first_block,
  /// end_block) of its pooled keys (the predictor's with `draft`) are
  /// written: pages of them that a checkpoint or another session shares
  /// become the session's own, copied where they hold rows below `kept`
  /// (blocks below `kept_block`) and cleared otherwise
  /// (mem::Region::PrepareWrite). One atomic read per buffer when nothing
  /// in it can be shared.
  [[nodiscard]] bool UnshareKv(Session& session, bool draft,
                               std::uint32_t first, std::uint32_t end,
                               std::uint32_t kept, std::uint32_t first_block,
                               std::uint32_t end_block,
                               std::uint32_t kept_block,
                               std::string* error) const;

  enum class ForwardMode { kDecode, kVerify, kPrefill, kVerifyShared };
  /// True between a successful shared verification and the next target pass.
  [[nodiscard]] bool SharedVerification(const Session& session) const noexcept {
    return session.mapped_frontier_ &&
           selected_logits_ == session.mapped_frontier_;
  }
  /// Commits checkpoint slot 0 on first use. False when the device lacks
  /// headroom for it; the caller then captures at a pass boundary.
  [[nodiscard]] bool ReservePrefillCheckpoint(const Session& session) const;
  /// A view of `session` after `prefix` rows of the pass over `tokens`,
  /// filled by the Forward that runs it. Each of a pass's checkpoints takes
  /// its own `slot` (below kMaxPassCheckpoints) of executor storage, which
  /// the next pass overwrites: consume the view before it. `previous` is the
  /// prefix of the pass's preceding checkpoint (zero for the first), so the
  /// view keeps the hidden rows a pass starting there would. Slot 0 requires
  /// ReservePrefillCheckpoint and is counted in DeferredScratchBytes; the
  /// others are allocated when a pass first needs them and fail (returning
  /// null) without device headroom.
  [[nodiscard]] std::unique_ptr<PrefillCheckpoint> MakePrefillCheckpoint(
      Session& session, std::span<const std::int32_t> tokens,
      std::uint32_t prefix, std::string* error_msg, std::uint32_t slot = 0,
      std::uint32_t previous = 0) const;
  /// Returns the storage of checkpoint slots above 0 to the snapshot pool.
  void ReleasePassCheckpointStorage() const noexcept;

  /// Appends `tokens` (at most max_batch) to the session and returns the
  /// logits of the last `n_logits` tokens in `logits` (n_logits * vocab
  /// floats, host memory). A null `logits` keeps the rows on the GPU for
  /// verification. The final wide residual of those tokens stays on
  /// the device for MtpForward. kVerify permits Rollback (at most
  /// max_speculative rows). kVerifyShared additionally permits writing all
  /// verification rows into the session's own GPU-visible frontier storage.
  /// kPrefill uses consistent prompt arithmetic at
  /// every chunk width. A kPrefill call may name the `next` chunk of the same
  /// prompt: once its own n-gram rows have arrived it starts reading the
  /// next chunk's, so that read overlaps this chunk's layers. The rows are
  /// used only if the next batch has exactly those tokens.
  ///
  /// `screen` says what the caller reads of each logit row: a decode-sized
  /// pass may then screen the head (DeviceModel::head_planar), which leaves
  /// `logits` as it is. ScreenedPass then names the pass, ReadScreenedRow
  /// returns its rows and FullHeadRow a row's full logits; nothing else
  /// reads them.
  ///
  /// `hidden` (a kPrefill pass without checkpoints, logits or MTP) receives
  /// every row's output head input before the pass ends.
  [[nodiscard]] bool Forward(
      Session& session, std::span<const std::int32_t> tokens,
      std::uint32_t n_logits, float* logits, ForwardMode mode,
      std::string* error_msg,
      std::span<PrefillCheckpoint* const> checkpoints = {},
      std::span<const std::int32_t> next = {},
      const ScreenPlan* screen = nullptr,
      const HiddenSink* hidden = nullptr) const;
  /// The number of `session`'s last pass if its logit rows were screened, else
  /// 0. A prefill pass runs peers' passes between its layer groups
  /// (PrefillYield), so another session's pass may have ended last.
  [[nodiscard]] static std::uint64_t ScreenedPass(
      const Session& session) noexcept {
    return session.screen_pass_;
  }
  /// Logit row `row` of the last pass, a screened one (in batch order).
  [[nodiscard]] ScreenedRow ReadScreenedRow(std::uint32_t row) const;
  /// Row `row` of `session`'s screened pass `pass` with exactly the tokens of
  /// `mask`, or an incomplete one when they are more than it holds.
  [[nodiscard]] ScreenedRow ReadAllowedRow(
      const Session& session, std::uint64_t pass, std::uint32_t row,
      std::shared_ptr<const sampling::TokenBitmask> mask) const;
  /// The full logits of row `row` of `session`'s screened pass `pass` into
  /// `logits` (vocab floats, host memory), bit for bit those of an unscreened
  /// pass. Fails once a later screened pass of the session replaced its
  /// inputs.
  [[nodiscard]] bool FullHeadRow(const Session& session, std::uint64_t pass,
                                 std::uint32_t row, std::span<float> logits,
                                 std::string* error_msg) const;

  /// Layer boundaries for splitting a prefill pass into at most `groups`
  /// groups of about equal depth, never before the PLE layer has read its
  /// n-gram rows: its table read uses buffers a decode would reuse.
  [[nodiscard]] std::vector<std::uint32_t> LayerHookBoundaries(
      std::size_t groups) const;
  /// During kPrefill passes, after each layer in `after_layers` (ascending,
  /// from LayerHookBoundaries), call `between` with the pass's cross-layer
  /// rows parked and its deferred work set aside. `between` may decode other
  /// sessions; every layer of the pass keeps its unsplit arithmetic. An
  /// empty hook disables the split.
  void SetLayerHook(std::vector<std::uint32_t> after_layers,
                    std::function<void()> between) const {
    hook_layers_ = std::move(after_layers);
    hook_ = std::move(between);
  }

  /// Request adapter sites: each trunk layer's `slot` projections take site
  /// LoraSite(layer, slot) of a session's plan.
  enum LoraSlot : std::uint32_t {
    kLoraMixerOut,
    kLoraSharedDown,
    kLoraRoutedDown,
    kLoraAttnQ,
    kLoraAttnK,
    kLoraAttnV,
    kLoraSsmQkv,  ///< includes the gate on a fused GGUF
    kLoraSsmGate,
    kLoraSharedGate,
    kLoraSharedUp,
    kLoraSlots
  };
  [[nodiscard]] static constexpr std::uint32_t LoraSite(
      std::uint32_t layer, LoraSlot slot) noexcept {
    return layer * kLoraSlots + slot;
  }
  [[nodiscard]] static constexpr std::uint32_t OutputLoraSite(
      std::uint32_t layers) noexcept {
    return layers * kLoraSlots;
  }
  [[nodiscard]] static constexpr std::uint32_t LoraSiteCount(
      std::uint32_t layers) noexcept {
    return OutputLoraSite(layers) + 1;
  }
  /// Steering sites: each trunk layer's single-stream F32 writes before
  /// they join the hyper-connection streams, its mixer then its MoE output.
  [[nodiscard]] static constexpr std::uint32_t SteerSite(std::uint32_t layer,
                                                         bool moe) noexcept {
    return 2 * layer + (moe ? 1 : 0);
  }

  [[nodiscard]] bool SupportsMixedLora(const ext::TextLoraHandle&) const;
  [[nodiscard]] bool SupportsMixedSteering(const ext::TextLoraHandle&) const;
  // Check the whole cohort before changing session state. Equivalent plans
  // may use different registrations, but a mixed pass needs one handle.
  struct LoraBatch {
    bool Include(const Session&);
    const hip::DeviceLoraPlan* plan{};
    bool mixed{false};

  private:
    bool empty_{true};
    bool can_mix_{true};
    bool all_mtp_{true};
  };

  /// A whole prompt of a packed pass, in a session at position zero.
  struct PackItem {
    Session* session;
    std::span<const std::int32_t> tokens;
    const HiddenSink* hidden;  ///< receives the prompt's rows
    /// Why this prompt alone failed (cancelled, its image or its sink); empty
    /// when it is done. Its sink may have run.
    std::string error{};
  };
  static constexpr std::size_t kMaxPackItems = 8;
  /// Whether the bits of a row do not depend on the other rows of its experts.
  /// True for Q8_0 experts; the Q4_K kernels sum in an order that follows a
  /// row's place among them.
  [[nodiscard]] static bool PacksExperts(const DeviceModel& model);
  /// What `sessions` further ones of `context` tokens take, each with
  /// `vision_bytes` for images; zero when prompts cannot share a pass.
  [[nodiscard]] static std::uint64_t PackGrowthBytes(
      const DeviceModel& planned, Options options, std::uint32_t sessions,
      std::uint32_t context, std::uint64_t vision_bytes);
  /// Whether prompts can share a pass.
  [[nodiscard]] bool CanPack() const;
  /// One prefill pass over up to kMaxPackItems prompts of narrow_batch() rows
  /// together, for their hidden rows alone. Every prompt gets the bits of a
  /// Forward of its own, also when another one fails. False when the whole
  /// pass failed: then no session keeps a frontier.
  [[nodiscard]] bool ForwardPack(std::span<PackItem> items,
                                 std::string* error_msg) const;
  struct BatchItem {
    Session* session;
    std::span<const std::int32_t> tokens;
    bool speculative;
    const ScreenPlan* screen{nullptr};  ///< as Forward's
  };
  /// Packs independent decode chains for shared projections. Every chain
  /// keeps its own recurrent/KV state and the decode arithmetic (<=8 rows).
  /// Logit rows remain in batch order until SelectBatchLogits is called, or
  /// are screened (ScreenedPass) when every item has a plan and they are few.
  [[nodiscard]] bool ForwardBatch(std::span<const BatchItem> items,
                                  std::string* error_msg) const;
  [[nodiscard]] bool SelectBatchLogits(std::uint32_t offset, std::uint32_t rows,
                                       float* logits,
                                       std::string* error_msg) const;
  /// Greedy verification of a whole decode batch: the argmax of each of the
  /// batch's first `rows` logit rows (the kernels and per-row arithmetic of
  /// GreedyMtpPredictions without penalties), downloaded with one
  /// synchronization.
  [[nodiscard]] bool BatchGreedyPredictions(
      std::span<ArgmaxCandidate> predictions, std::string* error_msg) const;
  /// Between BeginDeferredRows and FlushDeferredRows, one-row downloads of
  /// SelectBatchLogits and Rollback's frontier rows go to their own rows of
  /// the pinned logits buffer, and their passes skip the closing
  /// synchronization: FlushDeferredRows waits once and copies every row to
  /// its destination. The stream order is unchanged.
  void BeginDeferredRows() const;
  [[nodiscard]] bool FlushDeferredRows(std::string* error_msg) const;
  /// Rows a single session may verify at once when every proposal after the
  /// anchor is copied from its history (ForwardWide), or 0 without MTP.
  static constexpr std::uint32_t kWideRows = 64;
  /// Most logit rows a session pins for shared verification.
  static constexpr std::uint32_t kMaxFrontierRows = 8;
  /// Keep packed chains separate from a single wide copy verification.
  static constexpr std::uint32_t kAttentionBatchSessions = kDecodeSessions;
  static constexpr std::uint32_t kAttentionBatchRows = kDecodeBatchRows;
  /// A layer hook parks the prefill rows that a decode can overwrite.
  static constexpr std::uint32_t kHookParkedRows =
      std::max(kWideRows, kDecodeBatchRows);
  // SmallRows stages one rank vector per packed row, even for the head.
  // Keep the larger allocation local to this executor, not the shared ABI.
  static constexpr std::size_t kPackedLoraFloats =
      std::size_t{kHookParkedRows} * hip::kLowRankMaxRank;
  [[nodiscard]] std::uint32_t max_copy_rows() const noexcept {
    return speculative()
               ? std::min({kWideRows, options_.max_batch, copy_rows_cap_})
               : 0;
  }
  /// Most tokens of one copy read (ReadCopies). A pass of this size spends
  /// three quarters of its time on its rows, so a longer one gains little,
  /// and the rows kept for KeepCopies take memory.
  static constexpr std::uint32_t kReadRows = 512;
  /// Rows ReadCopies may take for `session`, or 0 where it cannot run: it
  /// needs DFlash2, the screened head and MayReadCopies.
  [[nodiscard]] std::uint32_t max_read_rows(const Session& session) const;
  [[nodiscard]] std::uint32_t max_read_rows() const noexcept;
  /// No adapter or second host, and the whole shared scratch is free: between
  /// two layers of another session's prompt only kHookParkedRows of it are
  /// parked, and that prompt's drafter features stay in place.
  [[nodiscard]] bool MayReadCopies(const Session& session) const;
  /// Memory of copy reads, which all sessions share.
  [[nodiscard]] std::size_t CopyReadBytes() const;
  /// Takes that memory right before the first read; false, and no reads from
  /// then on, when there is none to spare.
  [[nodiscard]] bool ReserveCopyRead(Session& session) const;
  /// Reads `tokens` (the anchor and copied proposals) as one prompt pass and
  /// scores every row's `plan` selection (ReadCopiedRow; ScreenedPass names
  /// the pass). A prompt pass shares every layer's weights among its rows,
  /// where ForwardWide repeats the work of a decode pass for each row. The
  /// session then stands after all of them; KeepCopies cuts it back.
  [[nodiscard]] bool ReadCopies(Session& session,
                                std::span<const std::int32_t> tokens,
                                const ScreenPlan& plan,
                                std::string* error_msg) const;
  [[nodiscard]] ScreenedRow ReadCopiedRow(std::uint32_t row) const;
  /// Leaves the session after the first `keep` tokens of its last copy read,
  /// whose last row becomes row 0 of the same ScreenedPass. Only the
  /// recurrences run again, over the input rows that pass kept.
  [[nodiscard]] bool KeepCopies(Session& session, std::uint32_t keep,
                                std::string* error_msg) const;
  /// Caps max_copy_rows() before any session is created, so the wide
  /// rollback rows fit beside the configured sessions.
  void LimitCopyRows(std::uint32_t rows) noexcept { copy_rows_cap_ = rows; }
  /// Caps a copy read (ReadCopies), before any session is created; 0: none.
  /// DeferredScratchBytes counts its buffers, which the first one allocates.
  void LimitReadRows(std::uint32_t rows) noexcept { read_rows_cap_ = rows; }
  /// Caps the pinned frontier rows of each session, before any is created.
  /// Zero keeps the frontier in ordinary host memory.
  void LimitFrontierRows(std::uint32_t rows) noexcept {
    frontier_rows_cap_ = rows;
  }
  /// Whether a sampled verification of `rows` rows can stay compact.
  [[nodiscard]] static bool CanCompactWideVerification(
      const sampling::SamplerState& sampler, std::size_t rows);
  /// Verifies one session's chain of up to max_copy_rows() tokens in one
  /// pass. The shared projections read their weights once for every row;
  /// recurrent state, attention and PLE run as consecutive segments of at
  /// most eight rows, so every row has the arithmetic of an ordinary
  /// verification. Logit rows are selected as after ForwardBatch, and
  /// Rollback() cuts the chain back to any kept prefix.
  [[nodiscard]] bool ForwardWide(Session& session,
                                 std::span<const std::int32_t> tokens,
                                 std::string* error_msg) const;
  /// Moves kept trunk hidden row `row` to row 0 (the draft block caught up
  /// to it, so the rows before it are no longer needed).
  [[nodiscard]] bool KeepHiddenRow(Session& session, std::uint32_t row,
                                   std::string* error_msg) const;
  [[nodiscard]] bool ReadVerificationRows(std::uint32_t row,
                                          std::span<float> logits,
                                          std::string* error_msg) const;

  /// Keeps the first `keep` (1..n) tokens of the last speculative batch and
  /// discards the rest. If `logits` is supplied, copies the kept frontier
  /// into it using the same synchronization as rollback.
  [[nodiscard]] bool Rollback(Session& session, std::uint32_t keep,
                              std::string* error_msg,
                              float* logits = nullptr) const;
  /// Applies a rollback the next decode pass would otherwise rebuild
  /// (Session::gdn_pending_) to the session's recurrent state and
  /// convolution history, and waits for it. Every reader of those buffers
  /// other than a decode Forward calls this first.
  /// With `chain` false, the chained state (Session::chain_rows_) and its
  /// history stay pending (Rollback trims them instead).
  [[nodiscard]] bool MaterializeGdn(const Session& session,
                                    std::string* error_msg = nullptr,
                                    bool chain = true) const;
  /// MaterializeGdn() for a parked session, from any thread (cache
  /// captures beside other sessions' passes): it queues on a stream of its
  /// own, never stream(). The session's passes have completed, as each
  /// synchronizes before it returns.
  [[nodiscard]] bool MaterializeGdnBeside(const Session& session,
                                          std::string* error_msg) const;

  /// Runs the draft block over `tokens` (at most max_batch) at the session's
  /// MTP position. The hidden input of token i is the trunk residual of row
  /// `hidden_row + i` of the last Forward batch, or, with hidden_row < 0
  /// (single token), the draft block's own residual from the previous call.
  /// Only requested outputs are computed. Production requests a greedy
  /// token or compact candidate logits. Catch-up skips the output head
  /// when only the draft state is needed.
  struct MtpOutput {
    std::int32_t* token{nullptr};
    /// With `token`: the draft head's softmax probability of it.
    float* confidence{nullptr};
    MtpCandidateLogits* candidates{nullptr};
    MtpTrace* trace{nullptr};  ///< final-row diagnostic; disables graph capture
    /// Prefill and headless steps need only persistent KV. A full forward with
    /// known trunk hidden rows is required before heads/recursive proposals.
    bool kv_only{false};
    /// Draft through the small head (the output() prefix plus the
    /// session's draft table) when the model has one.
    bool draft_subset{false};
    /// A singleton predictor pass still belongs to a batch. Cancellation
    /// drops that member without failing the batch's other chains.
    bool batch_member{false};
  };
  struct MtpHeadItem {
    Session* session;
    MtpOutput output;
  };
  struct MtpBatchItem {
    Session* session;
    std::span<const std::int32_t> tokens;
    std::int32_t hidden_row;
    bool kv_only{false};
  };
  /// Copies output() rows `ids` into the session's draft table from slot
  /// `first` on. Enqueued on stream(); never during graph capture.
  [[nodiscard]] bool AppendDraftRows(Session& session, std::uint32_t first,
                                     std::span<const std::int32_t> ids,
                                     std::string* error_msg) const;
  /// Empties the session's draft table from slot `first` on, and drops its
  /// extension.
  [[nodiscard]] bool ClearDraftRows(Session& session, std::uint32_t first,
                                    std::string* error_msg) const;
  /// Sets the session's draft table extension to the shared
  /// DeviceModel::draft_extension() groups whose bits are in `groups`; a
  /// no-op when it holds them already. The table slots in `covered` hold
  /// tokens of those groups; they are emptied, so no token is proposed from
  /// two rows (a sampled proposal's candidates must be distinct). Enqueued on
  /// stream(); never during graph capture.
  [[nodiscard]] bool ExtendDraftTable(Session& session, std::uint32_t groups,
                                      std::span<const std::uint32_t> covered,
                                      std::string* error_msg) const;
  /// The extension groups the session's draft table holds, one bit each.
  [[nodiscard]] std::uint32_t DraftTableExtension(
      const Session& session) const noexcept;
  /// Runs independent short predictor chains with shared projections and
  /// private attention caches, positions and carried hidden states.
  [[nodiscard]] bool MtpForwardBatch(std::span<const MtpBatchItem> items,
                                     std::string* error_msg) const;
  /// Projects each session's carried draft hidden state with shared weights.
  [[nodiscard]] bool MtpHeads(std::span<const MtpHeadItem> items,
                              std::string* error_msg) const;
  [[nodiscard]] bool MtpForward(Session& session,
                                std::span<const std::int32_t> tokens,
                                std::int32_t hidden_row, MtpOutput output,
                                std::string* error_msg,
                                const float* hidden_source = nullptr) const;
  /// Leading kept trunk rows, for independent predictor qualification.
  [[nodiscard]] bool CopyTrunkHidden(const Session& session,
                                     std::span<float> hidden,
                                     std::string* error_msg) const;

  /// Greedy verification keeps full logit rows on the GPU, including penalties.
  /// With next_anchor, also select from the last, unpenalized verifier row.
  [[nodiscard]] bool GreedyMtpPredictions(
      std::span<ArgmaxCandidate> predictions,
      const sampling::SamplerState& sampler,
      std::span<const std::int32_t> drafts, std::string* error_msg,
      bool next_anchor = false) const;
  [[nodiscard]] static bool CanCompactMtpVerification(
      const sampling::SamplerState& sampler);
  /// Candidate spans remain valid until this executor next verifies a
  /// request. One transfer serves all rows; no full CPU rows are reconstructed.
  /// A wide copy leaves the rows after the reasoning budget's end empty: read
  /// those with ReadVerificationRows.
  [[nodiscard]] bool SampledMtpCandidates(
      std::span<std::span<const sampling::LogitCandidate>> rows,
      const sampling::SamplerState& sampler,
      std::span<const std::int32_t> drafts, std::string* error_msg) const;

  /// A session's complete context as one host byte payload: recurrent and
  /// PLE state, KV and indexer caches up to the position, and the draft
  /// block's caches plus the `hidden_rows` most recent kept trunk rows.
  /// The payload restores into any session of this executor whose context
  /// holds the position; the pending speculative batch must be empty.
  struct SnapshotInfo {
    std::uint32_t position{0};
    std::uint32_t hidden_rows{0};
  };
  [[nodiscard]] std::uint64_t SnapshotBytes(const Session& session,
                                            std::uint32_t hidden_rows) const;
  [[nodiscard]] std::uint64_t PrefillCheckpointBytes(
      const Session& session, std::uint32_t position) const;
  [[nodiscard]] bool SaveSnapshot(
      const Session& session, std::uint32_t hidden_rows,
      std::span<std::uint8_t> payload, std::string* error_msg,
      std::shared_ptr<SnapshotState>* deferred = nullptr,
      std::shared_ptr<void> storage = {}) const;
  /// Reuse at most the rollback rows needed by the restored operation;
  /// restoration never grows scratch. Callers derive this bound from the
  /// restored policy (or the concrete verifier width in a diagnostic).
  [[nodiscard]] bool RestoreSnapshot(
      Session& session, std::span<const std::uint8_t> payload,
      SnapshotInfo* info, std::string* error_msg, std::uint32_t next_drafts = 0,
      const SnapshotState* deferred = nullptr) const;

  /// Rewinds the draft block's own context.
  void MtpRewind(Session& session, std::uint32_t position) const {
    if (session.continuation_hooks_ && position < session.mtp_.position)
      session.continuation_hooks_->BeforeWrite(
          true, position, session.mtp_.position,
          std::min(session.mtp_.blocks, position / config().compress_ratio),
          session.mtp_.blocks);
    if (session.mtp_.position != position)
      session.mtp_.residual_valid = false;
    session.mtp_.position = position;
    session.mtp_.blocks =
        std::min(session.mtp_.blocks, position / config().compress_ratio);
  }
  [[nodiscard]] std::uint32_t MtpPosition(
      const Session& session) const noexcept {
    return session.mtp_.position;
  }

  [[nodiscard]] const Config& config() const noexcept {
    return model_->config();
  }
  [[nodiscard]] std::uint32_t max_batch() const noexcept {
    return options_.max_batch;
  }
  [[nodiscard]] std::uint32_t narrow_batch() const noexcept {
    return narrow_batch_;
  }
  /// Rows one pass may take now: the mapped wide set's, otherwise
  /// narrow_batch. A TP=2 rank's prompt pass always takes two narrow batches
  /// (ForwardPair).
  /// Whether a TP=2 prompt pass of `tokens` rows from `position` can run as
  /// two batches (ForwardPair). A TP rank runs no wider pass otherwise.
  [[nodiscard]] bool PairsPass(std::uint32_t position,
                               std::uint32_t tokens) const noexcept {
    return PairLead(position, tokens) != 0;
  }
  [[nodiscard]] std::uint32_t pass_rows() const noexcept {
    if (pair_.scratch.res != nullptr)
      return options_.max_batch;
    return scratch_arena_ && scratch_arena_->transient_mapped()
               ? wide_set_rows_[scratch_arena_->mapped_set()]
               : narrow_batch_;
  }
  /// Maps the wide pass scratch when the host can spare it: free 2 MiB
  /// blocks above the host floor and room in the device heap after the
  /// state promised to sessions. It never evicts the RAM cache or waits.
  /// True when wide passes may run. It maps the narrowest set of at least
  /// min(rows, max_batch) rows, which pass_rows() then reports; a mapped
  /// set that is narrower is exchanged for it. A TP=2 rank's paired passes
  /// keep their scratch, so they may always run.
  [[nodiscard]] bool AcquireWidePasses(std::size_t rows) const;
  /// Returns the wide scratch to the driver. Waits for in-flight GPU work;
  /// call it between passes. A no-op while a wide pass runs.
  void ReleaseWidePasses() const;
  [[nodiscard]] std::uint32_t max_speculative() const noexcept {
    return options_.max_speculative;
  }
  [[nodiscard]] std::uint32_t max_logit_rows() const noexcept {
    return options_.max_logit_rows;
  }
  [[nodiscard]] std::uint32_t max_verify() const noexcept {
    return options_.max_verify;
  }
  [[nodiscard]] bool has_mtp() const noexcept { return model_->has_mtp(); }
  /// The heads of every trunk layer (see DeviceModel).
  [[nodiscard]] const MixerHeads& trunk_heads() const noexcept {
    return model_->trunk_heads();
  }

  /// Reads the first layer's leading weights on a stream of their own after
  /// the queued work, while the host waits for it and launches the next
  /// target pass. Nothing waits for these reads.
  void PrefetchStep() const;
  /// Bytes `from` to `to` of what a one-row step reads first.
  PrefetchRanges StepStart(std::size_t from, std::size_t to) const;

private:
  friend struct ExecutorTestAccess;  // capture failure injection in GPU tests
  friend class ext::qwen::qwen4exp::DefaultStages;
  Executor() = default;
  /// Resolves the pass widths and the context the buffers are sized for.
  void SetWidths(const Options& options, std::string* error_msg);
  /// Decides which routes this device and these stages allow; some of them
  /// have session state of their own. Call it after SetWidths().
  void SetRoutes(const Options& options);
  /// Takes every buffer that exists from the load on. A new one belongs here,
  /// where the announced need counts it as well.
  [[nodiscard]] bool TakeBuffers(hip::BufferSink& sink);
  /// Set on the throwaway executor of Count(), which owns nothing.
  bool counting_{false};
  std::size_t buffer_bytes_{0};
  std::size_t host_bytes_{0};

  /// One session's state as the core allocates it (mem::SessionState), and
  /// the buffer each of the session's pointers takes. Linear layers use
  /// `conv` and `state`, attention layers the others.
  struct SessionStateLayout {
    struct Layer {
      gufo::mem::StateBufferId conv{0};
      gufo::mem::StateBufferId state{0};
      gufo::mem::StateBufferId k{0};
      gufo::mem::StateBufferId v{0};
      gufo::mem::StateBufferId index_k{0};
      gufo::mem::StateBufferId block_k{0};
    };
    explicit SessionStateLayout(std::size_t margin_tokens)
        : state(margin_tokens) {}
    gufo::mem::StateDeclaration state;
    // Fixed host storage, not a demand-mapped device region.
    std::size_t frontier_bytes{0};
    std::vector<Layer> layers;
    std::optional<gufo::mem::StateBufferId> ple_history, lora_scratch;
    gufo::mem::StateBufferId control{0};
    /// MTP sessions only: `mtp` holds k, v, index_k and block_k.
    std::optional<Layer> mtp;
    gufo::mem::StateBufferId mtp_target_hidden{0};
    gufo::mem::StateBufferId mtp_h{0};
    std::optional<gufo::mem::StateBufferId> mtp_draft_rows;
    gufo::mem::StateBufferId mtp_draft_ids{0};
  };
  /// The state CreateSession() allocates and SessionBytes() and
  /// DemandMappedBytes() count.
  [[nodiscard]] SessionStateLayout DeclareSessionState(
      core::SessionMode mode, std::uint32_t max_context) const;

  /// Visits every device region of a snapshot in payload order with
  /// (device pointer or null when sizing, payload offset, bytes, name).
  /// Returns the payload size, or 0 once a visit failed.
  template<typename Visit>
  static std::uint64_t WalkSnapshot(const SnapshotHeader& h,
                                    const Session* session, Visit&& visit);

  /// An activation batch quantized once for the decode GEMVs; `data` is
  /// null when the batch is wide enough for the tiled path.
  struct Q8Input {
    const float* x;
    const void* data;
    std::uint32_t n;
    std::uint32_t k;
  };
  bool Quantize(const float* x, std::uint32_t n_tokens, std::uint32_t k,
                Q8Input* q, std::string* error_msg) const;
  /// Q8_1 rows of a small-batch input that its producer kernel already
  /// wrote (byte-identical to Quantize's), or null.
  const void* ReadyQ8(const float* x, std::uint32_t n_tokens,
                      std::uint32_t k) const;
  /// Forgets the producer-written Q8_1 rows (their sources are rewritten).
  void DropReadyQ8() const;
  bool Dense(const DeviceTensor& w, const Q8Input& q, float* out,
             std::string* error_msg) const;
  bool Dense(const DeviceTensor& w, const float* x, float* out,
             std::uint32_t n_tokens, std::string* error_msg) const;
  /// Drafts also call Dense with the output weight while pass_lora_ is set.
  /// Only the target projects through this entry point.
  bool TargetHead(std::uint32_t rows, bool packed, std::string* error,
                  float* logits = nullptr) const;
  /// `w` is the output head in its planar layout (DeviceModel::head_planar):
  /// its projections take the planar routes. Copies of the head tensor (the
  /// draft tables) are Q8_0 rows.
  [[nodiscard]] bool PlanarHead(const DeviceTensor& w) const noexcept {
    return &w == &model_->output() && model_->head_planar() &&
           model_->output_q6k().empty();
  }
  /// The screened head's full logits of a kept input row (ScreenedInput).
  bool ScreenedHeadRow(const void* input, float* out, hipStream_t stream,
                       std::string* error) const;
  /// Bytes of `rows` input rows as the head's screen takes them: floats for a
  /// BF16 head, else quantized.
  std::size_t ScreenInputBytes(std::uint32_t rows) const;
  /// The screen's scratch words and one full row of logits (FullHeadRow);
  /// null without a head screen.
  void* screen_scratch_{nullptr};
  float* screen_row_{nullptr};
  /// Row masks on the device (read by the pass's graph) and in pinned
  /// staging: each session's quiet tokens, then a cache of grammar masks.
  unsigned* screen_masks_{nullptr};
  unsigned* screen_masks_host_{nullptr};
  struct ScreenSlot {
    std::shared_ptr<const sampling::TokenBitmask> mask;
    std::uint64_t used{0};  ///< the last plan that read it (screen_plans_)
  };
  mutable std::array<ScreenSlot, 24> screen_slots_;
  mutable std::uint64_t screen_plans_{0};
  /// Host and device views of the kept rows, how many entries of each row
  /// the host has to clear before the next launch, and the rows' masks.
  qwen4exp_mmq_screen_entry* screen_kept_host_{nullptr};
  qwen4exp_mmq_screen_entry* screen_kept_{nullptr};
  mutable std::array<std::size_t, kScreenRows> screen_used_{};
  mutable std::array<std::shared_ptr<const sampling::TokenBitmask>, kScreenRows>
      screen_allowed_;
  /// ReadCopies: the recurrent state, histories and position before the pass,
  /// its selections and kept rows (as the screen's, for kReadRows rows).
  /// Allocated with the first one.
  struct CopyRead;
  mutable std::shared_ptr<CopyRead> copy_read_;
  /// A screened row from the entries a launch kept, and how many of them the
  /// host has to clear before the next one.
  static ScreenedRow KeptRow(const qwen4exp_mmq_screen_entry* kept,
                             std::size_t* written);
  bool MoveReadState(Session& session, bool save, std::string* error) const;
  /// Floats of every recurrent layer's state and history.
  [[nodiscard]] std::size_t RecurrentFloats(const Session& session) const;
  [[nodiscard]] std::size_t ReadRowBytes(const Session& session) const;
  /// Where a copy read keeps layer `il`'s input rows, or past the last layer
  /// the PLE rows.
  [[nodiscard]] float* ReadInputRows(const Session& session,
                                     std::size_t il) const;
  bool KeepReadRows(const Session& session, std::size_t il, const float* rows,
                    std::uint32_t n, std::string* error) const;
  /// Notes where the session stands before a copy read.
  bool StartCopyRead(Session& session, std::span<const std::int32_t> tokens,
                     std::string* error) const;
  bool ScreenCopies(const HiddenRows& rows, std::string* error) const;
  /// The head input of a row of the session's undecided copy read, or null.
  [[nodiscard]] const void* ReadInput(const Session& session,
                                      std::uint64_t pass,
                                      std::uint32_t row) const;
  /// Host and device views of ReadAllowedRow's tokens and logits.
  struct ScreenList;
  ScreenList* screen_list_host_{nullptr};
  ScreenList* screen_list_{nullptr};
  bool AllocateScreen(hip::BufferSink& sink);
  bool UploadScreenMask(std::size_t slot, std::string* error) const;
  /// A session of a screened pass: its rows follow the previous one's.
  struct ScreenItem {
    Session* session;
    const ScreenPlan* plan;
  };
  /// Sets `selections` (a pass's control block) and the masks, rows and input
  /// copies of a screened pass.
  bool PrepareScreen(std::span<const ScreenItem> items,
                     qwen4exp_mmq_screen_selection* selections,
                     std::string* error) const;
  bool PrepareScreenRow(std::uint32_t i, const ScreenPlan::Row& row,
                        std::int32_t quiet, float penalty,
                        qwen4exp_mmq_screen_selection* selections,
                        std::string* error) const;
  /// Numbers the completed pass, whose rows are then readable.
  void FinishScreen(std::span<const ScreenItem> items) const;
  /// TargetHead of a screened pass; `bounds` is its scratch row per input.
  bool ScreenedHead(std::uint32_t rows, float* bounds,
                    std::string* error) const;
  /// The pass being recorded screens its head with these selections and
  /// keeps its inputs for each session (TargetHead).
  mutable const qwen4exp_mmq_screen_selection* screen_selections_{nullptr};
  struct ScreenInputs {
    void* to;
    std::uint32_t row, rows;
  };
  mutable std::vector<ScreenInputs> screen_copies_;
  /// Screened passes so far, and the logit rows of the last pass if it was
  /// one (else 0).
  mutable std::uint64_t screen_passes_{0};
  mutable std::uint32_t screened_rows_{0};
  /// The use of screen_row_ and screen_list_ outside passes.
  mutable std::mutex screen_row_mutex_;
  /// The head input of a session's screened row, or null when a
  /// later screened pass replaced it.
  const void* ScreenedInput(const Session& session, std::uint64_t pass,
                            std::uint32_t row) const;
  /// The output head over Q6_K rows (DeviceModel::output_q6k) on int8
  /// WMMA, 32 rows per weight pass: every head row takes this one route at
  /// any batch width.
  bool HeadQ6K(const float* x, float* out, std::uint32_t n_tokens,
               std::string* error_msg) const;
  /// The output head over its BF16 rows (DeviceModel::output_bf16) in groups
  /// of decode rows, so a row's logits do not depend on the batch width.
  void HeadBF16(const float* x, float* out, std::uint32_t n_tokens,
                hipStream_t stream) const;
  /// A projection's 12.25-bit copy in groups of decode rows, whose bytes and
  /// order every row keeps. False where SmallGemmC12 refuses the shape.
  bool DenseC12(const DeviceTensor& w, const float* x, float* out,
                std::uint32_t rows) const;
  /// The shared expert's out = (up . x + du) * silu(gate . x + dg), with
  /// the pass plan's updates; s_.shexp_gate is scratch (the updated up rows).
  /// With `down` (the projection that consumes the result), a wide batch
  /// leaves only that projection's staged input form (F16 rows in
  /// s_.x_half or the tiled Q8 layout in s_.x_q8t, registered in the input
  /// cache); `out` then holds the gate projection, not the result.
  /// `defer_swiglu` (decode rows of F16 projections) leaves the gate
  /// projection in `out` and the up projection in s_.shexp_gate for a down
  /// projection that forms SwiGLU itself (SmallGemmC12Swiglu).
  bool GatedDense(const DeviceLayer& l, const float* x, float* out,
                  std::uint32_t n_tokens, const DeviceTensor* down,
                  std::string* error_msg, bool defer_swiglu = false) const;
  /// Halves s_.x_half holds beyond max_half_cols per row.
  static constexpr std::size_t kHalfRowPad = 64;
  /// Halves between the rows of s_.x_half. Hidden rows are 4 or 5 KiB, a
  /// pitch that puts a K stage of a whole token tile in the same few cache
  /// channels: they lie a cache line further apart (the 12288 x 2048 SSM
  /// projection takes 9.9 instead of 11.3 ms at 8,192 tokens). An adapter's
  /// update reads them packed (AddMixerInputs).
  [[nodiscard]] std::size_t HalfStride(std::size_t cols) const {
    return cols == config().hidden_size && pass_lora_ == nullptr
               ? cols + kHalfRowPad
               : cols;
  }
  /// Halves between the token rows of s_.xn_half: a token's four 4 KiB
  /// streams would otherwise meet every other token's in the same cache
  /// channels as the mixer gathers 64 columns of 128 tokens (Qwen4-35B-A3B,
  /// 8,192 tokens: 1.55 to 1.21 ms).
  [[nodiscard]] std::size_t XnHalfPad() const {
    const Config& c = config();
    return c.hc_count == 4 && c.hidden_size % 128 == 0 &&
                   c.hidden_size <= kMaxKnownHidden
               ? 128
               : 0;
  }
  [[nodiscard]] std::size_t XnHalfStride() const {
    return config().HcDim() + XnHalfPad();
  }
  /// Halves between the routed down projection's F16 rows. The combine
  /// gathers every expert row of a token at once; 4 KiB apart they share
  /// their cache channels (Qwen4-35B-A3B, 8,192 tokens: 4.85 to 4.46 ms).
  [[nodiscard]] std::size_t PaddedExpertStride() const {
    const std::size_t hidden = config().hidden_size;
    return hidden % 2048 == 0 ? hidden + 128 : hidden;
  }
  /// Reuse or populate the F16 activation staging buffer, its rows
  /// HalfStride(cols) halves apart, or `cols` with `packed`.
  void PrepareHalfInput(const float* x, std::uint32_t rows, std::uint32_t cols,
                        bool packed = false) const;
  /// DenseF16Gemm of `rows` F32 rows of x through s_.x_half, in the rows
  /// DenseF16PaddedStride asks for or PrepareHalfInput's.
  bool HalfRowsGemm(const DeviceTensor& w, const float* x, float* out,
                    std::uint32_t rows) const;
  /// Whether a wide dense Q8_0 projection takes the F16 WMMA GEMM.
  bool DenseF16Route(const DeviceTensor& w, std::uint32_t n_tokens) const;
  void RoutedHints(const DeviceTensor& w, std::uint32_t n_tokens) const;
  /// Reads the routing of the current batch back and derives the tile
  /// hints for its expert GEMMs (tiled batches only).
  /// `layer`: the layer whose experts follow, when its kernels take tiles of
  /// their own (Int8Experts).
  bool RouteHints(std::uint32_t n_tokens, std::string* error_msg,
                  const DeviceLayer* layer = nullptr) const;
  /// The host wait of RouteHints alone (expert counts of a wide pass).
  bool WaitCounts(std::uint32_t n_tokens, std::string* error_msg) const;
  /// Routed gate/up projections followed by SwiGLU.
  bool GatedExperts(const DeviceTensor& a, const DeviceTensor& b,
                    const float* x, const std::int32_t* ids, float* out,
                    std::uint32_t n_tokens, std::uint32_t n_used,
                    std::string* error_msg,
                    qwen4exp_mmq_progress* launch = nullptr) const;
  bool Experts(const DeviceTensor& w, const float* x, const std::int32_t* ids,
               float* out, std::uint32_t n_rows, std::uint32_t n_used,
               std::uint32_t n_tokens, std::string* error_msg,
               qwen4exp_mmq_progress* launch = nullptr) const;
  /// `normed` says the previous Combine already produced m's grouped norm
  /// of res (F32 in s_.xn, or F16 plus tiled Q8 on the wide route).
  /// `half_only` leaves only the F16 copy of `mixed`; `no_f32` keeps its
  /// F16 and tiled Q8 copies but skips the F32 rows nothing reads.
  bool HcMix(const DeviceMixer& m, const float* res, bool normed, float* mixed,
             float* inject, std::uint32_t n_tokens, std::string* error_msg,
             bool half_only = false, bool no_f32 = false) const;
  /// Share mixer projections across decode requests without selecting the
  /// prefill arithmetic. Injection rows are compact across the whole batch.
  bool HcMixBatch(const DeviceMixer& m, const float* res, bool normed,
                  float* mixed, float* inject, std::uint32_t rows,
                  std::string* error) const;
  void CombineBatch(float* res, const float* gamma, std::uint32_t rows) const;
  /// Residual update by the block output plus the grouped norm for the next
  /// mixer (`gamma`); wide batches write it as F16 and tiled Q8. With that
  /// mixer's F32 `inject_w`, the fused MoE combine also leaves its inject
  /// partials in s_.inject (inject_fused_). A decode combine whose `next`
  /// mixer HcMix runs immediately after, with nothing reading res or xn in
  /// between, is left to that mixer's single launch (FusedMixer).
  void Combine(float* res, const float* gamma, std::uint32_t n_tokens,
               const float* inject_w = nullptr,
               const DeviceMixer* next = nullptr) const;
  /// Whether HcMix runs a decode batch of `m` as one HcMixQ8Fused launch.
  bool FusedMixer(const DeviceMixer& m, std::uint32_t n_tokens) const;
  /// Whether a one-token pass quantizes its down input in the gated launch.
  bool FusedDownInput(const DeviceLayer& l) const;
  /// Whether qwen4exp_mmq_moe_gated_down_vec takes a layer's rows in one
  /// launch.
  bool OneExpertLaunch(const DeviceLayer& l, std::uint32_t n_tokens) const;
  /// Hashes the batch's n-gram rows and starts reading them from disk, so
  /// the read overlaps the layers before the PLE one.
  bool PleFetch(Session& s, std::span<const std::int32_t> tokens,
                bool speculative, std::string* error_msg) const;
  bool WaitPle(std::string* error_msg) const;
  /// Starts reading `next`'s rows into the prefetch buffer. Best effort: a
  /// prefetch that cannot start is skipped.
  void PrefetchPle(const Session& s, std::span<const std::int32_t> next) const;
  /// Waits for a prefetch in flight before another read; its rows stay
  /// claimable.
  void FinishPrefetch() const;
  bool Ple(const DeviceLayer& l, Session& s, std::uint32_t n_tokens, float* res,
           bool speculative, std::string* error_msg,
           bool embeddings_ready = false,
           std::span<PrefillCheckpoint* const> checkpoints = {},
           bool projected = false) const;
  /// The LinearAttention stage (stages_); DefaultLinearAttention is its
  /// GGUF default.
  bool LinearAttention(const DeviceLayer& l, Session::LinearState& s,
                       const float* x, float* out, std::uint32_t n_tokens,
                       bool speculative, std::string* error_msg,
                       bool projections_ready = false,
                       bool project_output = true,
                       GdnCheckpoint checkpoint = {}) const;
  bool DefaultLinearAttention(const DeviceLayer& l, Session::LinearState& s,
                              const float* x, float* out,
                              std::uint32_t n_tokens, bool speculative,
                              std::string* error_msg, bool projections_ready,
                              bool project_output,
                              GdnCheckpoint checkpoint) const;
  /// DefaultLinearAttention's wide prefill from this many tokens, in parts of
  /// `part` tokens (a multiple of 128; the last part takes the rest). Each
  /// part's recurrence runs on the side stream beside the next part's input
  /// projection and the previous part's output projection. The rows equal the
  /// undivided pass's bit for bit, as at any split of a prompt. Reads the
  /// prepared F16 input and s_.alpha_beta. Writes the gated rows to
  /// `gated_half`, or to s_.gdn_out when it is null. A non-null `out` receives
  /// their output projection too (needs `gated_half`).
  static constexpr std::uint32_t kRecurrencePartsMinTokens = 2048;
  bool RecurrenceInParts(const DeviceLayer& l, Session::LinearState& s,
                         float* out, std::uint32_t n_tokens, std::uint32_t part,
                         __half* gated_half, std::uint32_t half_stride,
                         const GdnCheckpoint& checkpoint,
                         std::string* error_msg) const;
  /// The Attention stage (stages_); DefaultAttention is its GGUF default.
  /// `pos`/`first_block` are device values; `start_pos` and `pool_grid`
  /// are their host-side counterparts for the eager-only decisions.
  bool Attention(const DeviceLayer& l, Session::AttentionState& s,
                 const float* x, float* out, std::uint32_t n_tokens,
                 const std::uint32_t* pos, const std::uint32_t* first_block,
                 std::uint32_t start_pos, std::uint32_t pool_grid,
                 std::uint32_t max_context, bool sparse, std::string* error_msg,
                 bool last_only = false, bool projections_ready = false,
                 bool project_output = true,
                 PassCheckpoints checkpoints = {}) const;
  bool DefaultAttention(const DeviceLayer& l, Session::AttentionState& s,
                        const float* x, float* out, std::uint32_t n_tokens,
                        const std::uint32_t* pos,
                        const std::uint32_t* first_block,
                        std::uint32_t start_pos, std::uint32_t pool_grid,
                        std::uint32_t max_context, bool sparse,
                        std::string* error_msg, bool last_only,
                        bool projections_ready, bool project_output,
                        PassCheckpoints checkpoints) const;
  /// Blocks per prefetch launch: five or seven are slower for Flash-Next and
  /// both Qwen4-35B-A3B formats.
  static constexpr std::uint32_t kPrefetchBlocks = 6;
  /// Nine for a decode row's BF16 SSM output projection beside the recurrence
  /// and BF16 shared expert beside the router (Qwen4 UD-Q8).
  static constexpr std::uint32_t kPrefetchBf16Blocks = 9;
  /// Queues reads of the first `bytes` of each weight on side_stream_
  /// once the main stream reaches this point (decode passes only).
  void Prefetch(std::uint32_t n_tokens, const DeviceTensor* a,
                std::size_t a_bytes, const DeviceTensor* b = nullptr,
                std::size_t b_bytes = 0,
                std::uint32_t blocks = kPrefetchBlocks) const;
  /// Queues reads of the draft head's sketch beside the kernels between the
  /// draft layer's experts and that head.
  void PrefetchDraftHead() const;
  void QueuePrefetch(const PrefetchRanges& ranges, std::uint32_t blocks) const;
  /// Whether a pass prefetches a layer's output projection beside its
  /// `input` projection instead of after it: one-token steps with Q8_0
  /// inputs. Beside BF16 ones (Qwen4 UD-Q8) steps were 3-8% slower, and
  /// passes with verification rows 3%.
  [[nodiscard]] static bool PrefetchOutputEarly(const DeviceTensor& input,
                                                std::uint32_t n_tokens);
  /// Orders the main stream after the queued prefetches.
  void JoinPrefetch() const;
  /// Whether a decode step of `model` runs beside a StepReader instead of
  /// Prefetch: every projection of the trunk has a compact BF16 copy, and
  /// its experts are Q8_0 (Qwen4 UD-Q8); or its Q8_0 projections run as
  /// stored.
  [[nodiscard]] static bool StepReaderCovers(const DeviceModel& model);
  /// Before the capture of the trunk graph `key`, which forbids allocation,
  /// at its start and after it.
  bool ReserveStepPlan(std::uint64_t key) const;
  bool BeginStepReader(std::uint64_t key, std::uint32_t rows) const;
  /// The main stream's next vector launch, which says where it is to the
  /// step's reader; null without one. After it, TrackedReads lists the
  /// weights it took: `bytes` at `data`, or of routed experts (null).
  [[nodiscard]] qwen4exp_mmq_progress* TrackLaunch() const;
  void TrackedReads(const qwen4exp_mmq_progress* launch, const void* data,
                    std::size_t bytes) const;
  bool EndStepReader(std::uint64_t key, std::string* error_msg) const;
  /// Expands a live BF16 residual (`rows` rows of s_) back to s_.res.
  void EnsureRes32(std::uint32_t rows) const;
  /// Forks a side launch, publishes its writes and joins on early exits.
  struct SideLaunch;
  /// Orders the main stream after the work queued on side_stream_.
  bool JoinSide(std::string* error_msg) const;
  /// Routing, then the MoeFfn stage (stages_).
  bool Moe(const DeviceLayer& l, const float* x, float* out,
           std::uint32_t n_tokens, std::string* error_msg,
           bool last_only = false) const;
  /// The GGUF MoeFfn: shared expert (overlapped when routing.overlap),
  /// routed experts and epilogue.
  bool DefaultMoeFfn(const DeviceLayer& l,
                     const ext::qwen::qwen4exp::MoeRouting& routing,
                     const float* x, float* out, std::uint32_t n_tokens,
                     std::string* error_msg) const;
  /// Whether a two-row MTP catch-up may run only its last row through an
  /// all-Q8_0 routed expert set (one row rounds as two do).
  bool TailExpertsQ8(const DeviceLayer& l) const;
  /// Whether layer l's shared expert may run on the side stream beside the
  /// routed experts at n_tokens rows: Q8_0 projections, or decode rows of
  /// 12.25-bit copies (every launch then takes stream_).
  [[nodiscard]] bool SharedExpertOverlaps(const DeviceLayer& l,
                                          std::uint32_t n_tokens) const;
  /// The shared expert's rows into s_.shexp_out, on stream_.
  bool SharedExpertRows(const DeviceLayer& l, const float* x,
                        std::uint32_t n_tokens, std::string* error_msg) const;
  /// The MoE epilogue into `out` (MoeExperts' tail): F16 down rows leave it
  /// to the following combine when `out` is s_.block_out.
  void MoeEpilogueRows(float* out, std::uint32_t n_tokens,
                       bool half_down) const;
  /// The F32 epilogue MoeEpilogueRows left to the combine, into s_.block_out.
  void PendingMoeEpilogue(std::uint32_t n_tokens) const;
  /// Whether MoeExperts takes the routed F16 WMMA route, whose epilogue the
  /// following combine absorbs (see Moe).
  bool WmmaExperts(const DeviceLayer& l, std::uint32_t n_tokens) const;
  /// Whether the pass runs the layer's all-Q4_K experts with RoutedInt8Q4K.
  /// Only passes that return hidden rows do (Session::Encode): no text model
  /// at hand has Q4_K down experts to qualify it on.
  [[nodiscard]] bool Int8Experts(const DeviceLayer& l) const;
  /// Runs routed experts after the router and shared expert are ready.
  bool MoeExperts(const DeviceLayer& l, const float* x, float* out,
                  std::uint32_t n_tokens, std::string* error_msg) const;
  bool MoeBatch(const DeviceLayer& l, const float* x, float* out,
                std::uint32_t rows, std::string* error) const;
  /// Whether a draft of `session` requesting the small head gets it.
  bool UseDraftSubset(const Session& session, bool requested) const noexcept {
    return requested && !model_->draft_output().empty() &&
           session.mtp_.draft_rows != nullptr;
  }
  /// The session's own draft table rows as a weight
  /// (DeviceModel::draft_table_rows() rows).
  DeviceTensor DraftTable(const Session& session) const noexcept;
  /// Logits of the session's draft table: its own rows with empty slots at
  /// -infinity, then the rows of the shared DeviceModel::draft_extension()
  /// groups it holds, in group order; draft_table_rows values in all. The
  /// prefix's launch left its largest sketch logit in `sketch_max` if the
  /// table is SketchedExtension.
  bool DraftTableLogits(const Session& session, const float* x, float* logits,
                        std::uint32_t* sketch_max,
                        std::string* error_msg) const;
  /// Whether the session's table holds extension rows read through a sketch.
  [[nodiscard]] bool SketchedExtension(const Session& session) const noexcept;
  /// The Q4_K draft prefix's logits of `rows` (1-8) draft rows, rows
  /// draft_output().rows apart, through its two-bit sketch (DraftLogits'
  /// route for each row); *sketched stays false, with nothing launched, for
  /// a head without one. Rows set in `keep_max` leave their largest sketch
  /// logit in word 2 + row of the sketch's counters.
  bool DraftSketchLogits(const float* x, std::uint32_t rows, float* logits,
                         std::uint32_t keep_max, bool* sketched,
                         std::string* error_msg) const;
  /// Small-head draft logits: prefix rows, then the table rows with empty
  /// slots at -infinity. The prefix rows near the largest logit are exact;
  /// the rest come from DeviceModel::draft_sketch() when the head has one.
  bool DraftLogits(const Session& session, const float* x, float* logits,
                   std::string* error_msg) const;
  /// The tokens of the session's small draft head rows.
  [[nodiscard]] DraftIds DraftRows(const Session& draft) const noexcept;
  /// Selects the greedy token or compact candidates from MTP draft logits.
  /// With `draft`, the logits come from that session's small head and the
  /// returned IDs are remapped to token IDs.
  bool MtpHead(const DeviceMixer& head, const float* res, bool token,
               bool candidates, const Session* draft,
               std::string* error_msg) const;
  bool DefaultMtpHead(const DeviceMixer& head, const float* res, bool token,
                      bool candidates, const Session* draft,
                      std::string* error_msg) const;
  /// Enqueues one trunk batch (control and token upload through logits).
  bool ForwardBody(Session& session, std::uint32_t n, std::uint32_t n_logits,
                   bool download_logits, bool speculative, bool sparse,
                   std::uint32_t start_pos, std::uint32_t pool_grid,
                   std::uint32_t first_layer, std::uint32_t end_layer,
                   std::string* error_msg,
                   std::span<PrefillCheckpoint* const> checkpoints = {},
                   bool embeddings_ready = false,
                   float* shared_logits = nullptr,
                   const HiddenSink* hidden = nullptr) const;
  /// Trunk layer `il`'s mixer input: the residual mixed into s_.mixed.
  /// `sparse`: the pass's attention layers select their key blocks.
  bool MixerInput(const DeviceLayer& l, std::uint32_t il, std::uint32_t rows,
                  bool normed, bool sparse, std::string* error_msg) const;
  /// The layer from its mixer's output to its MoE output, both in
  /// s_.block_out. `defer_epilogue` lets a decode pass leave the MoE epilogue
  /// to the combine that follows.
  bool FfnOutput(const DeviceLayer& l, std::uint32_t rows, bool defer_epilogue,
                 std::string* error_msg) const;
  /// The grouped norm layer `il + 1`'s mixer starts with, which layer `il`'s
  /// last combine computes; null for the last layer and before a PLE layer.
  [[nodiscard]] const float* NextNorm(std::uint32_t il) const;
  /// Starts the n-gram read of a packed pass: every prompt's rows, hashed
  /// from its own history.
  [[nodiscard]] bool ReadPackNgrams(std::span<const PackItem> items,
                                    std::string* error_msg) const;
  struct PairLane;
  /// Rows of the first batch of a TP=2 prompt pass of `tokens` rows from
  /// `position`, or zero when the pass runs as one batch: the batches are
  /// about equal, and the second starts where a following pass would.
  [[nodiscard]] std::uint32_t PairLead(std::uint32_t position,
                                       std::uint32_t tokens) const noexcept;
  /// A prompt pass as two batches of `lead` and the remaining rows whose
  /// layers alternate, so each batch's partial sums cross the link while the
  /// other batch computes. Equals two passes of those rows, bit for bit.
  /// Forward has validated the pass, staged its tokens and the first batch's
  /// control, and started the n-gram read for all its rows.
  bool ForwardPair(Session& session, std::span<const std::int32_t> tokens,
                   std::uint32_t lead, std::uint32_t n_logits, float* logits,
                   std::string* error_msg) const;
  /// Runs the lane's parts up to the next sum it starts, or to the end.
  bool AdvanceLane(Session& session, PairLane& lane,
                   std::string* error_msg) const;
  /// Finishes the lane's sum in flight and the layer it ends.
  bool FinishLaneSum(PairLane& lane, std::string* error_msg) const;
  void EnterLane(const PairLane& lane) const;
  void LeaveLane(PairLane& lane) const;
  bool MtpBody(Session& session, std::uint32_t n, std::uint32_t pos,
               const MtpOutput& output, std::string* error_msg,
               std::uint32_t pool_grid, const float* hidden_source,
               bool draft_subset, float* embedding, bool reuse_embedding) const;
  /// Runs `body` eagerly, or as the session's captured graph for `key`
  /// when `graph` is set. A prefix may leave its work queued so the host
  /// can wait for disk reads while the GPU computes it.
  /// `warm` false keeps an eager pass from counting as `key`'s warm-up (an
  /// adapted target, whose shape a later stock pass may capture).
  bool Run(Session& session, std::uint64_t key, bool graph,
           const std::function<bool()>& body, std::string* error_msg,
           bool synchronize = true, bool warm = true) const;
  /// The host-side dispatch state a pass advances. A pass that is executed
  /// and then recorded again must restore it first (Run).
  [[nodiscard]] auto DispatchState() const {
    return std::tie(moe_pending_, expert_stride_, defer_residual_,
                    res_deferred_, shexp_half_ready_, q8t_src_, q8t_rows_,
                    q8t_cols_, half_src_, half_rows_, half_cols_, half_stride_,
                    half_bf16_, xn_half_, inject_parts_, inject_fused_,
                    q8_slot_, xn_q8_ready_, mixed_q8_ready_, pending_combine_);
  }
  /// A copy of the DispatchState values, to assign back to it.
  [[nodiscard]] auto SavedDispatch() const {
    return std::apply(
        [](const auto&... fields) { return std::make_tuple(fields...); },
        DispatchState());
  }
  /// Times every layer's one-row MoE with and without the shared-expert
  /// overlap and keeps the faster layout in decode_overlap_. Create calls it
  /// once, after allocating scratch (about 120 ms). Touches only scratch and
  /// restores DispatchState: no session or model state.
  bool CalibrateDecodeOverlap(std::string* error_msg);

  const DeviceModel* model_{nullptr};
  NgramTable* ngram_{nullptr};
  Options options_;

  // Stages (stages.hpp). GGUF projections never reach them; tensors with a
  // format_state go through Linear / LinearGroup.
  ext::qwen::qwen4exp::Stages* stages_{nullptr};
  /// Sums a split block's `rows` partial rows at `data` with the peer's;
  /// nothing on one rank. Inside ForwardPair it only starts the sum,
  /// which the pass finishes after the other lane's part.
  [[nodiscard]] bool AllReduce(float* data, std::uint32_t rows,
                               std::string* error_msg) const;
  struct PinnedInputGuard;
  /// As Synchronize, for the event `counts_ready_`.
  [[nodiscard]] hipError_t SynchronizeCounts() const;
  /// Synchronize, then the failure of any exchange it waited for.
  [[nodiscard]] bool Drained(const char* what, std::string* error_msg) const;
  /// Rank 0 alone adds a shared expert both ranks hold whole: the other
  /// clears its output rows.
  [[nodiscard]] bool ClearPeerSharedExpert(const DeviceLayer& l, float* out,
                                           std::uint32_t rows,
                                           std::string* error_msg) const;
  bool allow_decode_graphs_{true};
  bool allow_decode_overlap_{true};
  bool halo_wave32_{false};
  bool halo_mtp_{false};
  bool reduce_output_hook_{false};
  /// Rollbacks of a verification leave the recurrent state for the next
  /// decode pass to rebuild (Session::gdn_pending_); only with the GGUF
  /// stages, which read that state through GatedDeltaNet alone.
  bool lazy_rollback_{false};
  /// The pending-rollback word a Forward's GatedDeltaNet launches read
  /// (Session::Control::gdn_keep), or null outside Forward.
  mutable const std::uint32_t* gdn_keep_{nullptr};
  /// The chain words a Forward's fused GatedDeltaNet launches read, or null
  /// when the pass does not chain its recurrent state.
  mutable const GdnChainWords* gdn_chain_{nullptr};
  mutable const RollbackRows* gdn_table_{nullptr};
  mutable const Session::LinearState* gdn_layers_{nullptr};
  /// The GdnPending of layer state `s` of the Forward in progress (none
  /// outside one).
  [[nodiscard]] GdnPending PendingFor(const Session::LinearState& s) const {
    if (gdn_keep_ == nullptr)
      return {};
    const auto il = static_cast<std::size_t>(&s - gdn_layers_);
    return {gdn_keep_, gdn_table_ + il, gdn_table_ + config().num_layers + il,
            gdn_chain_, gdn_chain_ != nullptr ? s.ring : nullptr};
  }
  /// The adapter plan of the target pass in progress (Forward,
  /// ForwardBatch), or null for a stock target. It can stay set through a
  /// scalar pass's MTP catch-up and draft passes inside a layer yield;
  /// LoraAt never applies it to the draft block (Layer::kMtp).
  mutable const hip::DeviceLoraPlan* pass_lora_{nullptr};
  // Nonempty only for mixed target passes. Offsets count tokens, not sessions.
  struct LoraRun {
    const hip::DeviceLoraPlan* plan;
    std::uint32_t first, rows;
  };
  mutable std::span<const LoraRun> lora_runs_;
  void AddLoraRows(std::uint32_t site, const float* x, float* y,
                   std::uint32_t rows, hip::LowRankRegime regime) const;
  void AddLoraSlots(std::uint32_t site, const float* x, float* y,
                    std::uint32_t slots, const int* ids) const;
  static hip::LowRankRegime LoraRegime(std::uint32_t rows);
  static constexpr std::uint32_t kSharedLoraMask =
      (1U << kLoraSharedGate) | (1U << kLoraSharedUp) | (1U << kLoraSharedDown);
  static constexpr std::uint32_t kMoeLoraMask =
      kSharedLoraMask | (1U << kLoraRoutedDown);
  /// Sites covered by the current MoeFfn call through DefaultStages.
  mutable std::uint32_t moe_lora_mask_{0};
  /// Rows of the current MoeFfn call, which every covered update must span.
  mutable std::uint32_t moe_lora_rows_{0};
  /// Adapted updates that read F16 projection rows (AddFp16), counted on
  /// the host so GPU tests can report the route; passes run one at a time.
  mutable std::uint32_t lora_half_adds_{0};
  /// Sets pass_lora_ for one target pass and restores the plan of a pass it
  /// runs inside (a decode in a layer hook).
  /// With `fuse`, a plan with one steering term per site has its steering
  /// fused into the combines (FusesSteering).
  struct PassLora {
    PassLora(const Executor& executor, const hip::DeviceLoraPlan* plan,
             bool fuse = false, const float* steer_scales = nullptr)
        : executor(executor),
          saved(executor.pass_lora_),
          saved_lora_runs(executor.lora_runs_),
          saved_fuse(executor.fuse_steer_),
          saved_steer(executor.steer_),
          saved_steer_scales(executor.steer_scales_) {
      executor.pass_lora_ = plan;
      executor.lora_runs_ = {};
      executor.fuse_steer_ = fuse && executor.FusesSteering(plan);
      executor.steer_ = {};
      executor.steer_scales_ = executor.fuse_steer_ ? steer_scales : nullptr;
    }
    ~PassLora() {
      executor.pass_lora_ = saved;
      executor.lora_runs_ = saved_lora_runs;
      executor.fuse_steer_ = saved_fuse;
      executor.steer_ = saved_steer;
      executor.steer_scales_ = saved_steer_scales;
    }
    PassLora(const PassLora&) = delete;
    PassLora& operator=(const PassLora&) = delete;
    const Executor& executor;
    const hip::DeviceLoraPlan* saved;
    std::span<const LoraRun> saved_lora_runs;
    bool saved_fuse;
    hip::SteeringTerm saved_steer;
    const float* saved_steer_scales;
  };
  /// Whether a pass under `plan` folds its steering into the combines that
  /// read each write, so the deferred epilogues and fused combines stay on:
  /// a steering plan with one term per site, on one device without an
  /// output hook. Its LoRA updates, if any, keep their eager kernels, and a
  /// LoRA term then leaves the steered route unchanged (a zero B is exact).
  [[nodiscard]] bool FusesSteering(
      const hip::DeviceLoraPlan* plan) const noexcept {
    return plan != nullptr && plan->Steering() && plan->OneSteerPerSite() &&
           !reduce_output_hook_ && model_->tp_world_size() == 1;
  }
  /// The pass fuses its plan's steering (FusesSteering); steer_ is then the
  /// term of the write in s_.block_out the next combine reads.
  mutable bool fuse_steer_{false};
  mutable hip::SteeringTerm steer_{};
  /// Per-token steering coefficients [n_tokens] for a mixed steering batch,
  /// or null when every row shares steer_.coefficient.
  mutable const float* steer_scales_{nullptr};
  /// The site of trunk layer `l`'s `slot` projection when the pass's plan
  /// updates it (never the draft block's).
  [[nodiscard]] std::optional<std::uint32_t> LoraAt(
      const DeviceLayer& l, LoraSlot slot) const noexcept;
  /// Whether trunk outputs must be materialized in `out` before their
  /// combine: an output hook or a steering plan (no deferred epilogues).
  [[nodiscard]] bool KeepsOutputs() const noexcept {
    // A split block's output is summed with the peer's before the next
    // combine reads it, so it must be written out.
    return reduce_output_hook_ || model_->tp_world_size() > 1 ||
           (pass_lora_ != nullptr && pass_lora_->Steering() && !fuse_steer_);
  }
  /// Applies the pass plan's steering to trunk layer `l`'s F32 write `out`
  /// ([rows][hidden]); a no-op for a stock pass and the draft block. A
  /// fused pass instead records the write's term in steer_ for the combine
  /// that reads it.
  void SteerOutput(const DeviceLayer& l, float* out, std::uint32_t rows,
                   bool moe) const;
  bool HasMixerInputLora(const DeviceLayer& l) const noexcept;
  /// Whether the pass plan updates the shared expert's gate or up.
  bool HasSharedInputLora(const DeviceLayer& l) const noexcept;
  void AddMixerInputs(const DeviceLayer& l, const float* x, std::uint32_t rows,
                      hip::LowRankRegime regime) const;
  /// Queues the pass plan's nonfinite-row flags of `rows` logit rows into
  /// tokens_host_ (zero: finite), read once the pass synchronizes.
  bool ReadLoraStatus(const float* logits, std::uint32_t rows,
                      std::string* error_msg) const;
  /// Rows of the last adapted ForwardBatch with nonfinite logits; empty
  /// after a stock one. SelectBatchLogits fails their lanes alone.
  mutable std::vector<bool> lora_failed_rows_;
  [[nodiscard]] bool UploadRollbackTable(Session& session,
                                         std::string* error_msg) const;
  /// Allocates every linear layer's Session::LinearState::ring.
  [[nodiscard]] bool AllocateGdnRing(Session& session,
                                     std::string* error_msg) const;
  ext::qwen::qwen4exp::DefaultStagesImpl stage_impl_{};
  ext::qwen::qwen4exp::DefaultStages stage_defaults_{&stage_impl_};
  void* stage_scratch_{nullptr};
  std::vector<ext::qwen::qwen4exp::Layer> stage_layers_;
  /// Stages::Hooks() has kPromptLayers: prompt passes run prompt_layers_.
  bool prompt_layer_hook_{false};
  mutable std::vector<DeviceLayer> prompt_layers_;
  /// The handle stages see of `l` (a trunk layer, its prompt view, or the
  /// draft block).
  [[nodiscard]] ext::qwen::qwen4exp::Layer LayerHandle(
      const DeviceLayer& l) const noexcept;
  [[nodiscard]] ext::qwen::qwen4exp::StageContext StageCtx(
      const DeviceLayer* l, std::uint32_t n_tokens,
      std::string* error_msg) const noexcept;
  /// Linear / LinearGroup stage calls for tensors with a format_state.
  bool StageLinear(const DeviceTensor& w,
                   const ext::qwen::qwen4exp::LinearInput& in, float* out,
                   std::uint32_t n_tokens, std::string* error_msg) const;
  bool StageGroup(std::span<const ext::qwen::qwen4exp::LinearJob> jobs,
                  const ext::qwen::qwen4exp::LinearInput& in,
                  std::uint32_t n_tokens, std::string* error_msg) const;
  /// kPromptLayers: the layer prompt pass rows of layer `il` run on.
  bool PromptLayer(std::uint32_t il, std::uint32_t n_tokens,
                   const DeviceLayer** layer, std::string* error_msg) const;
  [[nodiscard]] std::shared_ptr<SnapshotAllocator> GetSnapshotAllocator() const;
  mutable std::once_flag snapshot_allocator_once_;
  mutable std::shared_ptr<SnapshotAllocator> snapshot_allocator_;
  /// One region per in-pass checkpoint slot, allocated on first use.
  mutable std::shared_ptr<void> checkpoint_storage_[kMaxPassCheckpoints];
  /// The bytes of one checkpoint slot for `session`.
  [[nodiscard]] std::size_t CheckpointSlotBytes(const Session& session) const;
  /// The stream kernels are queued on. Overlapped work swaps in side_stream_
  /// for its launches and joins back through side_done_ (JoinSide).
  mutable hipStream_t stream_{nullptr};
  /// Work beside the main stream: the shared expert and the weight prefetch.
  /// They share one stream because `gufo serve llm` runs on two hardware
  /// queues; with a third stream a decode graph's branches collide on them
  /// and the prefetch waits for the kernels it should run beside.
  hipStream_t side_stream_{nullptr};
  hipEvent_t side_start_{nullptr};
  hipEvent_t side_done_{nullptr};
  /// Rows of s_.logits: the speculative rows, or a pass's tail row plus its
  /// in-pass checkpoints, whichever is more.
  [[nodiscard]] std::uint32_t HeadRowCapacity() const {
    return std::max(options_.max_logit_rows, 1 + kMaxPassCheckpoints);
  }
  mutable bool side_pending_{false};  ///< side_done_ not yet waited on
  /// The weights the kernel after the next fused decode mixer reads.
  mutable const DeviceTensor* mix_next_{nullptr};
  /// Decode weight prefetch (Prefetch): read-only side stream launches that
  /// warm the last-level cache with the weights a later kernel of the pass
  /// reads, while short latency-bound kernels leave DRAM idle.
  hipEvent_t prefetch_fork_{nullptr};
  /// The next decode step's first weights, read while the host samples.
  hipEvent_t step_fork_{nullptr};
  mutable bool step_prefetch_{false};
  /// How many of those bytes the running pass reads at its own end.
  mutable std::size_t step_started_{0};
  hipEvent_t prefetch_done_{nullptr};
  mutable StepReader step_reader_;
  mutable qwen4exp_mmq_progress launch_progress_{};
  StepProgress* step_progress_{nullptr};
  /// StepReaderCovers on Strix Halo, and Prefetch pays off.
  bool reads_steps_{false};
  /// One plan per trunk graph shape: its launches are the same for every
  /// session.
  struct DevicePlan {
    StepPlan* device{nullptr};
    std::unique_ptr<StepPlan> host;
    std::unique_ptr<StepPlan> copied;  ///< what `device` holds
  };
  mutable std::unordered_map<std::uint64_t, DevicePlan> step_plans_;
  mutable std::uint32_t read_step_{0};  ///< the next Run's rows, a trunk step
  mutable std::size_t read_start_{0};   ///< read before it (StepReader::Begin)
  mutable bool prefetch_pending_{false};
  /// MaterializeGdnBeside's stream: work for parked sessions from other
  /// threads, which must never join a decode graph being recorded.
  hipStream_t beside_stream_{nullptr};
  /// MaterializeGdn's work on `stream`.
  [[nodiscard]] bool MaterializeGdnOn(const Session& session,
                                      std::string* error_msg, bool chain,
                                      hipStream_t stream) const;
  /// Enabled with decode_overlap_ at creation.
  bool decode_prefetch_{false};
  /// Whether 1-8-row decode passes overlap the shared expert and, for
  /// eligible sparse layers, QKV with the indexer. The cost of the two
  /// cross-stream dependencies per fork depends on the runtime. On Linux/ROCm
  /// 10.1 they are cheap and the overlap speeds decode up about 1.5%. On
  /// Windows/TheRock 10.0 they cost about 50 us per layer, more than the
  /// whole shared expert takes (issue #1107). Create measures both layouts
  /// (CalibrateDecodeOverlap). Wide and prefill passes always overlap.
  bool decode_overlap_{false};
  /// True only while Run records a graph. Overlapped launches check capture
  /// membership at the fork; eager/replay tests separately check the results.
  /// False on replay, which executes no host dispatch or membership queries.
  mutable bool capturing_{false};
  hipEvent_t counts_ready_{nullptr};
  hipblasHandle_t blas_{nullptr};
  std::unique_ptr<BlasLt> blaslt_;

  // Scratch, sized for max_batch tokens. Names follow reference.cpp.
  struct Scratch {
    std::int32_t* tokens;
    void* x_half;   ///< activations narrowed to the weight's 16-bit type
    void* x_q8[2];  ///< Q8_1 activations of a decode batch, alternating
    /// Q8_1 rows of a decode batch written by the kernel that produces
    /// them: xn by HcCombine, lo by SiluScale, mixed by the mix epilogue.
    void* xn_q8_1;
    void* lo_q8_1;
    void* mixed_q8_1;
    void* gdn_q8_1;  ///< by the GDN epilogue (ssm_out's input)
    void* ctx_q8_1;  ///< by the attention output gate (attn_out's input)
    void* x_q8t;     ///< tiled Q8 activations of a wide batch (W8A8 route)
    void* head_q8;   ///< Q8_1 rows of one WMMA output-head launch (32)
    float* res;
    /// The residual as BF16 between a wide prefill pass's combines.
    std::uint16_t* res16;
    float* xn;
    __half* xn_half;  ///< xn as F16 on the F16 mixer input route
    void* xn_q8t;     ///< xn as tiled Q8 for the W8A8 mixer down projection
    float* lo;
    float* hc_gate;
    float* mixed;
    float* inject;
    float* block_out;
    float* hc_defer_w;  ///< [t][4] stream weights of a deferred combine
    // linear attention
    float* qkv;
    float* z;
    float* qkvz;  ///< [t][qkv | z] from the stacked projection
    float* alpha_beta;
    float* conv_scratch;
    float* qn;
    float* kn;
    float* gdn_raw;
    float* gdn_out;
    // attention
    float* qg;  ///< [t][q|gate (; k ; v)]
    float* q;
    float* attn_gate;
    float* k;
    float* v;
    float* iq;
    float* ik;
    std::uint32_t* mask;
    float* scores;
    /// SelectBlocksDeep scratch for kSelectDeepRows prompt rows (null when
    /// the context stays shallower than kSelectDeepMinBlocks).
    void* select_deep;
    float* ctx;
    float* attn_partials;        ///< split-key partials of a narrow batch
    std::uint32_t* attn_lists;   ///< [row][selection budget] compacted blocks
    std::uint32_t* attn_counts;  ///< selected blocks per narrow-batch row
    // ple
    float* ple_emb;
    float* ple_key;
    float* ple_value;
    float* ple_query;
    float* ple_gated;
    float* ple_norm;
    float* ple_conv;
    float* ple_history_scratch;
    // moe
    float* router;
    std::int32_t* ids;
    std::uint32_t* expert_counts;
    // Routed WMMA route: 16-row padded bucket bounds, scatter cursors, the
    // compact row -> (token, slot) maps and the tiled Q8 gathered rows.
    std::int32_t* routed_bounds;
    std::int32_t* routed_cursors;
    std::int32_t* rows_token;
    std::int32_t* rows_slot;
    std::int32_t* routed_tiles;  ///< (expert | tile << 16) per launched tile
    float* weights;
    float* gate_e;
    float* up_e;
    float* down_e;
    float* shexp_gate;
    float* shexp_up;
    float* shexp_out;
    /// Shared-expert SwiGLU rows narrowed for the F16 down projection, so
    /// s_.x_half keeps the routed experts' token rows.
    __half* shexp_half;
    // head and hidden rows kept for the draft block
    float* logits;
    // mtp
    float* mtp_h;
    float* mtp_embd;
    float* mtp_eproj;
    float* mtp_res;
    ArgmaxCandidate* mtp_argmax;
    /// Expert IDs (all zero) of the Q4_K draft head's rows.
    std::int32_t* draft_head_ids;
    std::uint32_t* mtp_ids;
    std::uint32_t* mtp_scratch_ids;
  };
  mutable Scratch s_{};
  /// Carves the buffers with a row per pass token for `rows` rows with
  /// `allocate`; the other fields of `scratch` stay as they are.
  [[nodiscard]] bool CarveRowScratch(
      Scratch& scratch, std::size_t rows,
      const std::function<void*(std::size_t)>& allocate) const;
  /// The scratch every pass of at most narrow_batch_ rows runs on, and the
  /// sets of wider passes: the same buffers except the row buffers, which
  /// live in scratch_arena_ (set i in arena set i, carved for wide_set_rows_[i]
  /// rows) and are mapped only while AcquireWidePasses() holds them. Null
  /// arena without demand mapping (max_batch is then narrow_batch_).
  Scratch narrow_s_{};
  std::vector<Scratch> wide_sets_;
  std::vector<std::uint32_t> wide_set_rows_;
  /// One of the two batches of a TP=2 prompt pass (ForwardPair): what its
  /// layers carry from one part to the next. Everything else a part writes
  /// dies within it, so the lanes share it.
  struct PairLane {
    Scratch scratch;
    std::uint32_t rows{0};
    std::uint32_t start_pos{0};
    std::uint32_t blocks{0};    ///< indexer blocks pooled before the batch
    std::uint32_t complete{0};  ///< and after it
    std::uint32_t pool_grid{0};
    bool sparse{false};
    const Session::Control* control{nullptr};  ///< device
    std::uint32_t part{0};                     ///< the next part: two per layer
    bool pending{false};  ///< the last part's sum is in flight
    bool normed{false};
    bool res16_ok{false};
    bool res16_live{false};
    std::uint32_t inject_parts{1};
  };
  /// What the second batch of a TP=2 prompt pass keeps beside the first's
  /// (PairLane): its tokens, residual, inject partials and block output, at
  /// the narrow width, and its control block. Null on one host.
  struct PairStorage {
    Scratch scratch{};
    Session::Control* control{nullptr};
  };
  PairStorage pair_{};
  /// Set while ForwardPair runs a lane's parts (see AllReduce).
  mutable bool pair_sums_{false};
  std::unique_ptr<gufo::mem::ScratchArena> scratch_arena_;
  std::uint32_t narrow_batch_{1};
  /// Rows of the set s_ belongs to: the mapped wide set's during a wide pass.
  mutable std::uint32_t scratch_rows_{1};
  /// Set while a pass wider than narrow_batch_ is in flight.
  mutable bool wide_pass_running_{false};
  [[nodiscard]] Scratch RowScratch(const Scratch& base,
                                   std::uint32_t offset) const;
  /// The same view for rows whose GDN and attention activations have the
  /// widths of `heads`.
  [[nodiscard]] Scratch RowScratch(const Scratch& base, std::uint32_t offset,
                                   const MixerHeads& heads) const;
  void UseScratch(const Scratch& scratch) const;
  bool DenseBatch(const DeviceTensor& w, const float* x, float* out,
                  std::uint32_t rows, std::string* error_msg) const;
  bool GatedDenseBatch(const DeviceLayer& l, const float* x, float* out,
                       std::uint32_t rows, std::string* error) const;
  bool QuantizeBatch(const float* x, std::uint32_t rows, std::uint32_t cols,
                     std::string* error) const;
  [[nodiscard]] std::size_t BatchLogitRows() const noexcept {
    return std::max(max_copy_rows(),
                    kDecodeSessions * std::min(kDecodeRows, max_speculative()));
  }
  bool AllocateBatch(std::string* error_msg) const;
  /// Every session's sparse attention of a decode batch in one launch per
  /// kernel (AttentionBatchTable). BatchAttentionLayer: the layer's weights
  /// and geometry take the batched launches; BatchAttention enqueues them
  /// for layer `il` over the batch's rows of `base`.
  struct AttentionBytes {
    std::size_t table, partials, lists, counts;
  };
  [[nodiscard]] AttentionBytes BatchAttentionSize() const;
  bool AllocateBatchAttention(std::string* error_msg) const;
  [[nodiscard]] bool BatchAttentionLayer(const DeviceLayer& l) const;
  /// A decode batch's PLE projections, norms and gate over all `rows` at
  /// once (Ple with `projected` then runs each session's convolution). Only
  /// where each segment's Ple would take SmallGemm's whole-pass route, whose
  /// per-row arithmetic is the same at any width; false launches nothing.
  [[nodiscard]] bool PleProjectRows(const DeviceLayer& l, const Scratch& base,
                                    std::uint32_t rows) const;
  void BatchAttention(const DeviceLayer& l, std::uint32_t il,
                      const Scratch& base, std::uint32_t rows,
                      std::uint32_t sessions, std::uint32_t pool_grid,
                      std::uint32_t max_context, bool sparse) const;
  /// Shared transient storage, grown only for penalty-aware verification.
  mutable sampling::TokenPenalty* verification_penalties_{nullptr};
  mutable std::size_t verification_penalty_capacity_{0};
  static constexpr std::size_t kCompactPenaltyLimit = 4096;
  std::uint32_t* verification_ids_{nullptr};
  std::uint32_t* verification_scratch_ids_{nullptr};
  std::uint32_t* verification_allowed_masks_{nullptr};
  std::uint32_t* verification_allowed_masks_host_{nullptr};
  sampling::LogitCandidate* verification_candidates_{nullptr};
  sampling::LogitCandidate* verification_candidates_host_{nullptr};
  mutable std::vector<sampling::TokenPenalty> verification_penalty_host_;
  /// Allocated only when concurrent decoding is first requested.
  mutable float* batch_logits_{nullptr};
  mutable Session::Control* batch_controls_{nullptr};
  mutable MtpCandidateLogits* batch_candidates_host_{nullptr};
  mutable float* batch_steer_scales_host_{nullptr};
  mutable float* batch_steer_scales_{nullptr};
  // Mapped descriptors, one slice per layer: GPU reads cannot race the host
  // preparing the next layer. ForwardBatch drains before reusing this table.
  mutable GdnBatchItem* batch_gdn_host_{nullptr};
  mutable GdnBatchItem* batch_gdn_{nullptr};
  // Batched attention tables: kBatchRows rows, then one kBatchSessions slice
  // per layer. Staged in pinned memory and copied once per pass; ForwardBatch
  // drains before restaging. Split partials and selection lists cover every
  // row of a batch.
  mutable void* attn_batch_host_{nullptr};
  mutable void* attn_batch_table_{nullptr};
  mutable float* attn_batch_partials_{nullptr};
  mutable std::uint32_t* attn_batch_lists_{nullptr};
  mutable std::uint32_t* attn_batch_counts_{nullptr};
  /// The built-in stages run every layer (no extension overrides).
  bool default_stages_{false};
  /// Layers whose attention ran batched (BatchAttention), for tests.
  mutable std::uint64_t attention_batches_{0};
  mutable std::uint32_t batch_rows_{0};
  /// Rollback rows of a wide verification's later segments. Only one wide
  /// pass is pending at a time (Forward/Rollback of the session decoding
  /// alone), so the executor owns them. Segment s >= 1 keeps the state at
  /// its start (restored when every row before it is kept) and its own
  /// snapshot rows.
  struct WideSegment {
    std::vector<RollbackRows> conv;   ///< per layer, linear layers only
    std::vector<RollbackRows> state;  ///< per layer, linear layers only
    std::vector<float*> conv_start;   ///< per layer
    std::vector<float*> state_start;  ///< per layer
    RollbackRows ple;
    float* ple_start{nullptr};
  };
  mutable std::vector<WideSegment> wide_segments_;
  mutable std::vector<float*> wide_allocations_;
  mutable Session::Control* wide_controls_{nullptr};
  /// Rows of the pending wide verification, or 0.
  mutable std::uint32_t wide_rows_{0};
  std::uint32_t copy_rows_cap_{kWideRows};
  mutable std::uint32_t read_rows_cap_{kReadRows};
  std::uint32_t frontier_rows_cap_{kMaxFrontierRows};
  /// DFlash2 feature rows (Options::dflash2_layers): decode, verification
  /// and batched passes (at most kWideRows rows), and prompt passes (their
  /// last kDflashPrefillRows rows), separate so a decode step between a
  /// prompt pass's layer groups keeps the prompt's rows.
  _Float16* dflash_small_{nullptr};
  _Float16* dflash_wide_{nullptr};
  mutable std::array<DflashFeatures, 2> dflash_last_{};
  /// Captures layer `il`'s features of an n-row pass when `il` is a DFlash2
  /// layer (call after its attention mixer, which settled `res` and wrote
  /// `mixed`): a prompt pass (`wide`) its windows ending at its end and at
  /// each checkpoint, others all rows.
  void CaptureDflash(std::uint32_t il, const float* res, const float* mixed,
                     std::uint32_t n, bool wide,
                     std::span<PrefillCheckpoint* const> checkpoints) const;
  /// Whether layer `il` is a DFlash2 capture layer.
  [[nodiscard]] bool DflashLayer(std::uint32_t il) const noexcept {
    const auto& l = options_.dflash2_layers;
    return dflash2() && std::find(l.begin(), l.end(), il) != l.end();
  }
  /// F16 values of a feature row: five hidden-wide features.
  [[nodiscard]] std::size_t DflashFeatureValues() const noexcept;
  /// Compact sampled candidates of a wide verification's rows.
  mutable std::vector<std::vector<sampling::LogitCandidate>> wide_candidates_;
  bool EnsureWideSegments(std::uint32_t segments, std::string* error) const;
  [[nodiscard]] std::size_t WideSegmentFloats() const;
  /// A session's recurrent states, convolution and PLE histories.
  [[nodiscard]] std::size_t MutableBytes() const;
  bool ForwardBatchImpl(std::span<const BatchItem> items, bool wide,
                        std::string* error) const;
  mutable const float* selected_logits_{nullptr};
  [[nodiscard]] const float* VerificationLogits() const {
    return selected_logits_ != nullptr ? selected_logits_ : s_.logits;
  }
  std::uint32_t mask_words_{0};
  /// Session capacity the sparse-mask rows and score scratch are sized for:
  /// max(native context, Options::max_context).
  std::uint32_t context_capacity_{0};
  /// YaRN constants every rope launch receives (disabled: original path).
  /// With dynamic YaRN they are the running session's (UseYarn).
  mutable YarnRope yarn_{};
  /// Dynamic YaRN: point the rope launches at `s`'s constants before a
  /// per-session forward, so sessions at different factors never share them.
  void UseYarn(const Session& s) const noexcept {
    if (dynamic_yarn_)
      yarn_ = s.yarn_rope_;
  }
  bool dynamic_yarn_{false};
  RopeScaling yarn_max_{};  ///< configured static scaling (dynamic ceiling)
  /// Bounded score scratch, shared by sequential selector chunks.
  std::size_t select_score_floats_{0};
  std::vector<void*> allocations_;
  /// Coherent pinned storage, read directly by the GPU through s_.ple_emb.
  /// Reused only after the preceding forward has drained its stream.
  mutable hip::HostAllocations host_allocations_;
  float* host_emb_{nullptr};
  mutable std::vector<std::uint32_t> host_rows_;
  mutable std::vector<NgramGatherOwner> ngram_owners_;
  mutable bool ple_pending_{false};
  /// The rows a prefill chunk reads are a pure function of its tokens and
  /// the n-gram history before them, so prefetched rows are claimed only by
  /// a batch with that history whose tokens extend, or are extended by, the
  /// prefetched ones, whichever session it belongs to. A claim copies them
  /// into host_emb_, whose stable address is retained by captured graphs.
  struct PlePrefetch {
    bool pending{false};  ///< read in flight
    bool ready{false};    ///< rows complete in `rows`
    /// Leading batch tokens whose rows WaitPle collects from `rows`.
    std::size_t claimed{0};
    /// The batch extends past `tokens`; the table reads its remaining rows.
    bool tail{false};
    NgramHistory before;
    NgramHistory after;
    std::vector<std::int32_t> tokens;
    std::vector<float> rows;
  };
  mutable PlePrefetch prefetch_;
  mutable std::span<const std::int32_t> prefetch_next_;
  // Pinned host staging the launched (or captured) work reads and writes.
  Session::Control* control_host_{nullptr};
  std::int32_t* tokens_host_{nullptr};
  std::uint32_t* counts_host_{nullptr};
  /// Token rows the last expert-count download covers.
  mutable std::uint32_t counts_tokens_{0};
  /// The pass returns its hidden rows (Forward).
  mutable bool hidden_pass_{false};
  mutable bool reading_copies_{false};

  std::int32_t* tiles_host_{nullptr};           ///< routed tile map staging
  std::size_t tiles_host_capacity_{0};          ///< entries of tiles_host_
  mutable std::uint32_t routed_max_rows_{0};    ///< 0 = no readback yet
  mutable std::uint32_t routed_n_tiles_{0};     ///< routed_tile_rows_ tiles
  mutable std::uint32_t routed_int8_tiles_{0};  ///< prefill Q4_K tiles
  mutable std::uint32_t routed_wide_tiles_{0};  ///< prefill 128-row tiles
  /// A narrower pass's 128-row tiles, after its routed_n_tiles_: the Q6_K
  /// down projection takes only RoutedDownF16Kernel, so a row's value does
  /// not depend on the pass width.
  mutable std::uint32_t routed_down_tiles_{0};
  mutable std::uint32_t routed_tile_rows_{48};  ///< token rows per tile
  mutable int routed_tile_cols_{0};
  float* logits_host_{nullptr};
  /// Destinations of the rows staged since BeginDeferredRows, by row of
  /// logits_host_ (empty when not deferring).
  mutable std::vector<float*> deferred_rows_;
  mutable bool defer_rows_{false};
  /// The pinned row a one-row download uses: row 0, or the next free row
  /// while deferring (flushing first when every row is taken).
  [[nodiscard]] float* StagingRow(float* destination,
                                  std::string* error_msg) const;
  /// Waits for the stream and copies the staged rows out.
  [[nodiscard]] bool WaitDeferredRows(std::string* error_msg) const;
  std::int32_t* mtp_token_host_{nullptr};
  MtpCandidateLogits* mtp_candidates_host_{nullptr};
  // The first half of the split predictor projection depends only on the
  // token and immutable weights. Keep its FP32 rows outside pass scratch.
  float* mtp_embeddings_{nullptr};
  mutable std::array<std::int32_t, 256> mtp_embedding_ids_{};
  mutable std::uint64_t projection_epoch_{0};
  /// Host and device views of one coherent greedy verification result.
  ArgmaxCandidate* greedy_host_{nullptr};
  ArgmaxCandidate* greedy_mapped_{nullptr};
  /// The model geometry allows the wide mixer route (see Combine).
  bool wide_mixer_{false};
  /// Set by Moe when its epilogue is left for the combine that follows.
  mutable bool moe_pending_{false};
  /// The pending epilogue has the F32 rows of the routed Q4_K kernel.
  mutable bool moe_pending_f32_{false};
  /// A wide prefill layer may keep its residual as BF16 (s_.res16): the
  /// combines read and write it there; any other reader first expands it
  /// (EnsureRes32). res16_live_: s_.res16, not s_.res, holds the residual.
  mutable bool res16_ok_{false};
  mutable bool res16_live_{false};
  /// Set around a decode pass's Moe whose combine joins the next fused
  /// mixer (see ForwardBody): its F32 epilogue may then run in that launch.
  mutable bool moe_defer_ok_{false};
  /// Set during a multi-session decode batch: its mixers of up to
  /// kFusedMixerRows rows take the fused launch (FusedMixer).
  mutable bool batch_mixer_rows_{false};
  // MoeBatch already wrote this chunk's gated expert rows (s_.gate_e) and,
  // with down_ready_, their down projections (s_.down_e).
  mutable bool gated_ready_{false};
  mutable bool down_ready_{false};
  /// RouterFused wrote the current layer's narrow gate/up groups in up_e.
  mutable std::int32_t* gate_groups_{nullptr};
  /// Set by MoeEpilogueRows when it left the F32 epilogue to Combine.
  mutable bool moe_vec_pending_{false};
  /// Set before an attention-side combine whose FFN combine fuses the MoE
  /// epilogue: that combine may then leave its residual update to the next
  /// one (res_deferred_), which reads s_.block_out and s_.hc_defer_w.
  mutable bool defer_residual_{false};
  mutable bool res_deferred_{false};
  /// Set by GatedDense when s_.shexp_half holds the SwiGLU rows its F16
  /// down projection reads.
  mutable bool shexp_half_ready_{false};
  // What s_.x_q8t / s_.x_half currently hold (input pointer, rows, cols,
  // and the half type), so a projection over the same rows skips its
  // activation pass. Cleared whenever the source buffer is rewritten.
  mutable const float* q8t_src_{nullptr};
  mutable std::uint32_t q8t_rows_{0};
  mutable std::size_t q8t_cols_{0};
  mutable const float* half_src_{nullptr};
  mutable std::uint32_t half_rows_{0};
  mutable std::size_t half_cols_{0};
  mutable std::size_t half_stride_{0};
  mutable bool half_bf16_{false};
  /// Halves between the F16 expert rows the last MoeExperts left in s_.down_e.
  mutable std::size_t expert_stride_{0};
  /// Set by a combine that wrote s_.xn_half / s_.xn_q8t instead of s_.xn.
  mutable bool xn_half_{false};
  /// Partial sums per inject logit the last HcMix left in s_.inject.
  mutable std::uint32_t inject_parts_{1};
  /// Inject weights whose partials the last combine already wrote to
  /// s_.inject, so the following HcMix skips its inject pass.
  mutable const float* inject_fused_{nullptr};
  mutable unsigned q8_slot_{0};
  /// Producer-written Q8_1 rows (see ReadyQ8): source, rows and width.
  struct ReadyRows {
    const float* src{nullptr};
    const void* data{nullptr};
    std::uint32_t n{0};
    std::uint32_t k{0};
  };
  mutable ReadyRows xn_q8_ready_;
  mutable ReadyRows mixed_q8_ready_;
  /// A decode combine left to the next mixer's one-launch HcMixQ8Fused
  /// (see Combine): HcCombineQ8_1's operands when Combine ran.
  struct PendingCombine {
    const DeviceMixer* mixer{nullptr};
    float* res{nullptr};
    const float* gamma{nullptr};
    const float* block_out{nullptr};
    const float* inject{nullptr};
    std::uint32_t inject_parts{1};
    float* xn{nullptr};
    void* xn_q8{nullptr};
    std::uint32_t n{0};
    /// block_out is the MoE epilogue's, still to be computed from its slot
    /// rows (see MoeEpilogueRows).
    bool moe{false};
    /// The steering term of block_out's write (steer_).
    hip::SteeringTerm steer{};
    /// Per-token steering coefficients [n] for a mixed steering batch, or null.
    const float* steer_scales{nullptr};
  };
  mutable PendingCombine pending_combine_;
  mutable std::vector<std::uint32_t> hook_layers_;
  mutable std::function<void()> hook_;
  mutable void* hook_park_{nullptr};    ///< parked rows; allocated on first use
  mutable bool between_layers_{false};  ///< RunLayerHook runs the hook
  /// This pass reads its n-gram rows at its start rather than from a
  /// previous pass's prefetch.
  mutable bool ple_cold_{false};
  /// The next chunk's n-gram prefetch waits for this pass's first yield.
  mutable bool prefetch_deferred_{false};
  [[nodiscard]] std::size_t HookParkBytes() const;
  bool RunLayerHook(Session& session, std::string* error_msg) const;
  void* hc_fused_state_{nullptr};  ///< HcMixQ8Fused's counters (zeroed)
  /// kFusedMixerRows zero rows: the block output and inject logits of a fused
  /// mixer that follows no combine (HcMix).
  float* mix_zeros_{nullptr};
  void* gdn_fused_state_{nullptr};      ///< GatedDeltaNet's fused-pass counters
  std::uint32_t* c11_claims_{nullptr};  ///< SmallGemmC11's (zeroed)
  void* gdn_batch_fused_state_{nullptr};  ///< the same, per batched request
  void* router_fused_state_{nullptr};     ///< RouterFused's counters
  void* router_batch_state_{nullptr};     ///< RouterBatch's counters
  /// RouterBatch's routings for MoeBatch: gate/up expert groups and the down
  /// projection's slot order and runs (kRouteRows rows at most).
  std::int32_t* route_groups_{nullptr};
  std::int32_t* route_order_{nullptr};
  // Must match MMVQ_MAX_ROUTED_BATCH; slot capacity is checked separately.
  static constexpr std::uint32_t kRouteRows = kDecodeBatchRows;
  /// The shared expert's down projection input in MoeBatch while the routed
  /// gate/up reads x's Q8_1 rows from the activation scratch.
  void* moe_side_q8_{nullptr};
  std::size_t moe_side_q8_bytes_{0};
  /// A device copy of the batch's PLE n-gram embeddings (PleProjectRows):
  /// the scratch rows are host-coherent memory, which the GPU caches not at
  /// all, and every projection wave rereads them.
  float* ple_emb_dev_{nullptr};
  /// The one-token gated expert launch's group counters (zeroed; see
  /// qwen4exp_mmq_moe_gated_down_vec), 32 slots of kMoeDownQ8Rows rows.
  void* moe_down_q8_state_{nullptr};
  static constexpr std::uint32_t kMoeDownQ8Rows = 1024;
  void* indexer_fused_state_{nullptr};  ///< IndexerDecodeFused's counters
};

}  // namespace gufo::models::qwen4exp::rocm

namespace gufo::ext::qwen::qwen4exp {

/// Layer and LayerEdit over device layers.
struct LayerAccess {
  [[nodiscard]] static Layer Make(
      const models::qwen4exp::rocm::DeviceLayer* layer,
      std::uint32_t index) noexcept {
    Layer handle;
    handle.impl_ = layer;
    handle.index_ = index;
    return handle;
  }
  [[nodiscard]] static LayerEdit MakeEdit(
      models::qwen4exp::rocm::DeviceLayer* layer,
      std::uint32_t index) noexcept {
    LayerEdit edit;
    edit.impl_ = layer;
    edit.index_ = index;
    return edit;
  }
  [[nodiscard]] static const models::qwen4exp::rocm::DeviceLayer& Device(
      const Layer& layer) noexcept {
    return *static_cast<const models::qwen4exp::rocm::DeviceLayer*>(
        layer.impl_);
  }
  [[nodiscard]] static models::qwen4exp::rocm::DeviceLayer& Device(
      const LayerEdit& edit) noexcept {
    return *static_cast<models::qwen4exp::rocm::DeviceLayer*>(edit.impl_);
  }
};

struct AttentionArgs {
  using Session = models::qwen4exp::rocm::Session;
  Session::AttentionState& state;
  std::uint32_t n_tokens;
  const std::uint32_t* pos;
  const std::uint32_t* first_block;
  std::uint32_t start_pos;
  std::uint32_t pool_grid;
  std::uint32_t max_context;
  bool sparse;
  bool last_only;
  bool projections_ready;
  bool project_output;
  models::qwen4exp::rocm::PassCheckpoints checkpoints;
};

struct LinearAttentionArgs {
  using Session = models::qwen4exp::rocm::Session;
  Session::LinearState& state;
  std::uint32_t n_tokens;
  bool speculative;
  bool projections_ready;
  bool project_output;
  models::qwen4exp::rocm::GdnCheckpoint checkpoint;
};

struct MtpHeadArgs {
  const models::qwen4exp::rocm::DeviceMixer& head;
  const float* res;
  bool token;
  bool candidates;
  const models::qwen4exp::rocm::Session* draft;
};

}  // namespace gufo::ext::qwen::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_EXECUTOR_HPP_
