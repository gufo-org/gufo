#ifndef GUFO_MODELS_QWEN_HIP_EXECUTOR_HPP_
#define GUFO_MODELS_QWEN_HIP_EXECUTOR_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <gufo/ext/model_config.hpp>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "src/families/qwen/hip_common/continuation_hooks.hpp"
#include "src/models/qwen/forward.hpp"
#include "src/models/qwen/generator.hpp"
#include "src/models/qwen/state.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <gufo/ext/experimental/buffer_sink.hpp>
#include <gufo/ext/experimental/hip_graph_decode_executor.hpp>
#include <gufo/ext/experimental/state_memory.hpp>
#include <gufo/ext/families/qwen/kernels/ops/token.hpp>
#include <gufo/ext/families/qwen/vision/device_input.hpp>

#include "src/families/qwen/hip_common/execution_policy.hpp"
#include "src/families/qwen/kernels/ops/gemm.hpp"
#include "src/families/qwen/kernels/ops/ssm.hpp"
#include "src/models/qwen/hip/lora.hpp"
#include "src/models/qwen/hip/prompt_hidden_buffer.hpp"

namespace gufo::hip {

class QwenPrefillCancelled final : public std::runtime_error {
public:
  QwenPrefillCancelled() : std::runtime_error("Qwen prefill cancelled") {}
};

class HipblasLtGemm;
class QwenGpuExecutor;

struct QwenGpuBatchItem {
  QwenGpuExecutor* executor{nullptr};
  tokenization::TokenId token_id{0};
  std::uint32_t position{0};
  std::exception_ptr* failure{};
};

struct QwenGpuVerificationItem {
  QwenGpuExecutor* executor{nullptr};
  std::span<const tokenization::TokenId> tokens;
  std::uint32_t position{0};
  bool capture_logits{false};
  std::exception_ptr* failure{};
};

struct QwenSampledVerificationResult {
  tokenization::TokenId token{0};
  bool accepted{false};
};

struct QwenGpuWeightRegion {
  // Original reader address for tensor offsets; host_copy owns GPU-visible
  // immutable bytes, backed by transparent huge pages when available.
  const void* host_data{nullptr};
  void* device_data{nullptr};
  void* host_copy{nullptr};
  std::size_t size{0};
  // Device placement, used whenever the heap has room: device_data is a
  // hipMalloc allocation uploaded from the shard, and host_copy stays null.
  // Mapped registration is the fallback when the heap is too small.
  bool owns_device_allocation{false};
};

struct QwenGpuMemoryUsage {
  std::size_t request_state_bytes{0};
  std::size_t temporary_scratch_bytes{0};

  [[nodiscard]] std::size_t TotalBytes() const noexcept {
    return request_state_bytes + temporary_scratch_bytes;
  }
};

/// Immutable GPU-visible Qwen model resources shared by executor sessions.
class QwenGpuModel {
public:
  QwenGpuModel(std::shared_ptr<const core::GgufReader> reader,
               models::QwenModelWeights weights,
               std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
               std::vector<QwenGpuWeightRegion> weight_regions,
               std::shared_ptr<models::qwen::vision::Encoder> vision = {});
  ~QwenGpuModel();

  QwenGpuModel(const QwenGpuModel&) = delete;
  QwenGpuModel& operator=(const QwenGpuModel&) = delete;
  QwenGpuModel(QwenGpuModel&&) = delete;
  QwenGpuModel& operator=(QwenGpuModel&&) = delete;

  using PlannedConsumer =
      std::function<void(const std::shared_ptr<const QwenGpuModel>&)>;
  /// `planned` gets the model before the first device allocation: its weights
  /// still point into the file and must not be run.
  [[nodiscard]] static std::shared_ptr<const QwenGpuModel> CreateFromGguf(
      std::shared_ptr<const core::GgufReader> reader,
      std::string* error_msg = nullptr,
      std::shared_ptr<models::qwen::vision::Encoder> vision = {},
      const PlannedConsumer& planned = {});
  /// The device and the pinned memory the weights of `reader` will take, a
  /// shard at a time as CreateFromGguf places them.
  struct WeightPlan {
    std::uint64_t device_bytes{};
    std::uint64_t host_bytes{};
  };
  [[nodiscard]] static WeightPlan PlanWeights(const core::GgufReader& reader);

  [[nodiscard]] const std::shared_ptr<models::qwen::vision::Encoder>&
  VisionEncoder() const noexcept {
    return vision_;
  }
  [[nodiscard]] const models::QwenModelWeights& GetWeights() const noexcept {
    return weights_;
  }
  [[nodiscard]] const tokenization::QwenTokenizer& GetTokenizer()
      const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] const std::shared_ptr<const tokenization::QwenTokenizer>&
  SharedTokenizer() const noexcept {
    return tokenizer_;
  }
  [[nodiscard]] const core::ModelConfig& GetConfig() const noexcept {
    return weights_.config;
  }
  [[nodiscard]] const core::GgufReader& Reader() const { return *reader_; }
  /// The weights in registered host memory: shards the device heap refused.
  [[nodiscard]] std::uint64_t HostWeightBytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& region : weight_regions_)
      if (!region.owns_device_allocation)
        bytes += region.size;
    return bytes;
  }
  [[nodiscard]] std::size_t GetWeightRegionCount() const noexcept {
    return weight_regions_.size();
  }
  [[nodiscard]] std::size_t GetResidentBytes() const noexcept;
  [[nodiscard]] const DeviceLoraModel& LoraModel() const noexcept {
    return lora_model_;
  }

private:
  // Keep the mapped GGUF storage alive until every registered region is
  // released.
  std::shared_ptr<const core::GgufReader> reader_;
  models::QwenModelWeights weights_;
  std::shared_ptr<const tokenization::QwenTokenizer> tokenizer_;
  std::vector<QwenGpuWeightRegion> weight_regions_;
  std::shared_ptr<models::qwen::vision::Encoder> vision_;
  DeviceLoraModel lora_model_;
};

class QwenGpuSnapshot final {
public:
  ~QwenGpuSnapshot();

  QwenGpuSnapshot(const QwenGpuSnapshot&) = delete;
  QwenGpuSnapshot& operator=(const QwenGpuSnapshot&) = delete;
  QwenGpuSnapshot(QwenGpuSnapshot&&) = delete;
  QwenGpuSnapshot& operator=(QwenGpuSnapshot&&) = delete;

  [[nodiscard]] std::size_t PayloadBytes() const noexcept {
    return payload_bytes_ + vision_layout_.images.size() *
                                sizeof(models::qwen::vision::ImageGrid);
  }
  [[nodiscard]] std::uint32_t ValidContext() const noexcept {
    return valid_context_;
  }
  [[nodiscard]] QwenKvCacheStorage KvStorage() const noexcept {
    return kv_storage_;
  }
  [[nodiscard]] QwenRecurrentStateStorage RecurrentStateStorage()
      const noexcept {
    return recurrent_state_storage_;
  }
  [[nodiscard]] std::size_t CompactPayloadBytes() const;
  [[nodiscard]] std::size_t SerializeCompact(
      std::span<std::uint8_t> destination) const;
  [[nodiscard]] static models::qwen::vision::RopeLayout ReadRopeLayout(
      std::span<const std::uint8_t> payload);

private:
  QwenGpuSnapshot() = default;

  void* d_kv_f32_{nullptr};
  void* d_kv_f16_{nullptr};
  void* d_ssm_conv_{nullptr};
  void* d_ssm_deltanet_{nullptr};
  std::size_t kv_elements_per_plane_{0};
  std::size_t conv_elements_{0};
  std::size_t deltanet_elements_{0};
  std::size_t conv_elements_per_layer_{0};
  std::size_t deltanet_elements_per_layer_{0};
  std::uint32_t num_layers_{0};
  std::uint32_t attention_layers_{0};
  std::uint32_t full_attention_interval_{0};
  std::uint32_t kv_width_{0};
  std::uint32_t max_context_{0};
  std::uint32_t valid_context_{0};
  std::size_t payload_bytes_{0};
  QwenKvCacheStorage kv_storage_{QwenKvCacheStorage::kFp32};
  QwenRecurrentStateStorage recurrent_state_storage_{
      QwenRecurrentStateStorage::kFp32};

  friend class QwenGpuArena;
  friend class QwenGpuExecutor;
  models::qwen::vision::RopeLayout vision_layout_;
};

/// Shared decode-lifetime workspaces over stable arena allocations.
struct QwenDecodeScratch {
  std::span<float> hidden;
  std::span<float> normed;
  std::span<float> logits;
  std::span<hip_bfloat16> bf16;
  std::span<hip_bfloat16> weight_bf16;
  std::span<std::uint32_t> prompt_tokens;

  /// Aliases the first element of QwenSsmScratch::alpha. It is legal only
  /// after all layer execution has completed, during the sampling/output epoch.
  std::span<std::uint32_t> sampled_token;
};

struct QwenAttentionScratch {
  std::span<float> q;
  std::span<float> k;
  std::span<float> v;
  std::span<float> output;
  std::span<float> split_k;
};

struct QwenSsmScratch {
  std::span<float> qkv;
  std::span<float> conv_out;
  std::span<float> gate;
  std::span<float> out;
  std::span<float> alpha;
  std::span<float> beta;
};

struct QwenFfnScratch {
  std::span<float> gate;
  std::span<float> up;
  std::span<float> activation;
  std::span<float> out;
};

/// Typed non-owning capability views over stable Qwen GPU arena allocations.
/// The nested aggregates carry element counts without owning memory or changing
/// any address used by kernels or graph capture.
struct QwenGpuScratchView {
  QwenDecodeScratch decode;
  QwenAttentionScratch attention;
  QwenSsmScratch ssm;
  QwenFfnScratch ffn;
};

static_assert(std::is_trivially_copyable_v<QwenDecodeScratch>);
static_assert(std::is_trivially_copyable_v<QwenAttentionScratch>);
static_assert(std::is_trivially_copyable_v<QwenSsmScratch>);
static_assert(std::is_trivially_copyable_v<QwenFfnScratch>);
static_assert(std::is_trivially_copyable_v<QwenGpuScratchView>);
static_assert(std::is_same_v<decltype(QwenDecodeScratch::sampled_token),
                             std::span<std::uint32_t>>);

template<typename T>
[[nodiscard]] constexpr T* OffsetIfPresent(T* pointer,
                                           std::size_t offset) noexcept {
  return pointer == nullptr ? nullptr : pointer + offset;
}

/// Queue a pitched Qwen KV transfer within each operand's backing pages.
void CopyKvRows(void* destination, std::size_t dst_pitch, const void* source,
                std::size_t src_pitch, std::size_t width, std::size_t rows,
                hipMemcpyKind kind, hipStream_t stream);

/// Preallocated, zero-allocation GPU execution arena on gfx1151.
class QwenGpuArena {
public:
  /// Rows of one prompt pass, or the context when it is shorter.
  static constexpr std::uint32_t kMaxPromptBatch = 4096;
  /// Most layers `SetTargetLayerCapture` taps in one pass.
  static constexpr std::size_t kMaxTargetLayerTaps = 5;
  /// K/V rows backed past the frontier: tile-rounded attention reads and
  /// the next steps' writes.
  static constexpr std::size_t kKvTileRows = 2048;

  explicit QwenGpuArena(
      const core::ModelConfig& config, std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());
  ~QwenGpuArena();

  QwenGpuArena(const QwenGpuArena&) = delete;
  QwenGpuArena& operator=(const QwenGpuArena&) = delete;
  QwenGpuArena(QwenGpuArena&&) noexcept;
  QwenGpuArena& operator=(QwenGpuArena&&) noexcept;

  void Reset();
  /// Pins the live recurrent state for rollback. Neither save nor restore
  /// copies anything: the state lives in one of two buffers, and the first
  /// pass after either call reads the pinned buffer and writes the other one.
  void SaveState(std::uint32_t valid_context);
  void RestoreState();
  /// Names the buffers one recurrent-state pass reads and writes. Call exactly
  /// once per forward, replay or prefill pass, before its first launch; every
  /// launch of the pass then writes `*_out`, so the pinned buffer survives
  /// until the next SaveState.
  [[nodiscard]] QwenRecurrentStateIo BeginRecurrentWrite();
  /// Buffer indices of the most recent BeginRecurrentWrite, for graph keys.
  [[nodiscard]] std::uint64_t RecurrentIoIdentity() const noexcept;
  [[nodiscard]] bool BeginSsmReplayCapture();
  void DisableSsmReplayCapture();
  void MarkSsmReplayPosition(std::uint32_t position) noexcept;
  [[nodiscard]] bool CanReplaySsmPosition(
      std::uint32_t position) const noexcept;
  [[nodiscard]] SsmReplayCapture GetSsmReplayCapture() const noexcept;
  [[nodiscard]] bool IsSsmReplayCaptureActive() const noexcept {
    return replay_capture_active_;
  }
  [[nodiscard]] const float* GetReplayQkv(std::uint32_t layer,
                                          std::uint32_t position) const;
  [[nodiscard]] const float* GetReplayAlpha(std::uint32_t layer,
                                            std::uint32_t position) const;
  [[nodiscard]] const float* GetReplayBeta(std::uint32_t layer,
                                           std::uint32_t position) const;
  /// Grows the replay ring to hold `rows` rows of one pass (a power of two
  /// slots). Call before the pass captures; returns true when buffers moved.
  [[nodiscard]] bool EnsureSsmReplayCapacity(std::size_t rows);
  [[nodiscard]] static std::size_t SsmReplayLogBytes(
      const core::ModelConfig& config, std::size_t capacity);

  float* d_hidden{nullptr};
  float* d_normed{nullptr};
  float* d_q{nullptr};
  float* d_k{nullptr};
  float* d_v{nullptr};
  float* d_attn_out{nullptr};
  float* d_ffn_gate{nullptr};
  float* d_ffn_up{nullptr};
  float* d_ffn_act{nullptr};
  float* d_ffn_out{nullptr};
  float* d_ssm_qkv{nullptr};
  float* d_conv_out{nullptr};
  float* d_ssm_gate{nullptr};
  float* d_ssm_out{nullptr};
  float* d_alpha_buf{nullptr};
  float* d_beta_buf{nullptr};
  // opt-c170-deltanet-rowsplit prologue scratch: 3 floats per (token, key head)
  // for the k/q norms and the unnormalized k . q, and 2 floats per (token,
  // value head) for the decay and beta gates.
  float* d_ssm_kq_scales{nullptr};
  float* d_ssm_alpha_beta{nullptr};
  float* d_logits{nullptr};
  // K and V planes of [layer][position][width], one of the two per policy.
  // Both point into kv_region_, backed as positions are written.
  void* d_attention_kv_f16{nullptr};
  float* d_kv_cache{nullptr};
  // Mirrors of the live recurrent buffers (see BeginRecurrentWrite); reassigned
  // whenever the live buffer changes, so snapshots and resets read and write
  // the current state without knowing about the rollback pair.
  float* d_ssm_conv_state{nullptr};
  void* d_ssm_deltanet_state{nullptr};
  std::uint32_t* d_prompt_tokens{nullptr};
  float* d_target_layer_features{nullptr};

  hipStream_t stream{nullptr};
  hipblasHandle_t hipblas_handle{nullptr};
  std::unique_ptr<HipblasLtGemm> hipblaslt_gemm;
  void* d_scratch_bf16{nullptr};
  float* d_split_k_attention{nullptr};
  hip_bfloat16* d_weights_bf16{nullptr};
  void* d_scratch_q8_act{nullptr};

  [[nodiscard]] std::uint32_t GetMaxBatch() const noexcept {
    return max_batch_;
  }
  [[nodiscard]] std::uint32_t GetMaxContext() const noexcept {
    return max_context_;
  }
  /// Backs the K/V rows of positions below `end`, plus a tile of rows past
  /// it, before they are written or read; maps further ahead on the page
  /// pool's thread. Every writer calls it first, cache restores included.
  /// Throws std::bad_alloc when no memory is left.
  void EnsureKvRows(std::uint32_t end);
  [[nodiscard]] std::size_t GetAttentionKvPlaneElements() const noexcept {
    // Qwen27B reaches 2^32 elements per plane at context 262144.
    return static_cast<std::size_t>(config_.FullAttentionLayerCount()) *
           config_.num_key_value_heads * max_context_ * config_.head_dim;
  }
  [[nodiscard]] QwenRecurrentStateStorage GetRecurrentStateStorage()
      const noexcept {
    return policy_.recurrent_state_storage;
  }
  [[nodiscard]] static QwenGpuMemoryUsage EstimateMemoryUsage(
      const core::ModelConfig& config, std::uint32_t max_context,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());
  [[nodiscard]] static std::size_t RecurrentStateBytes(
      const core::ModelConfig& config, QwenExecutionPolicy policy);
  /// The state of one arena the core allocates (mem::SessionState): the
  /// attention K/V, one region whose segments are FP16 planes
  /// [layer][position][width] or FP32 planes [layer][head][position][dim],
  /// followed by the slot's fixed LoRA scratch. Recurrent-only stacks
  /// omit the K/V region. The arena owns the recurrent replay buffers.
  [[nodiscard]] static gufo::mem::StateDeclaration DeclareState(
      const core::ModelConfig& config, std::uint32_t max_context,
      QwenExecutionPolicy policy);
  /// Attention K/V bytes at `max_context` (DeclareState): the demand-mapped
  /// part of EstimateMemoryUsage().
  [[nodiscard]] static std::size_t KvBytes(const core::ModelConfig& config,
                                           std::uint32_t max_context,
                                           QwenExecutionPolicy policy);
  /// The account of this arena's K/V region (shared session state, #715).
  [[nodiscard]] const std::shared_ptr<gufo::mem::StateAccount>& state_account()
      const noexcept {
    return account_;
  }
  [[nodiscard]] QwenGpuMemoryUsage GetMemoryUsage() const;
  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      std::uint32_t valid_context) const;

  [[nodiscard]] std::unique_ptr<QwenGpuSnapshot> SaveSnapshot(
      std::uint32_t valid_context);
  void RestoreSnapshot(const QwenGpuSnapshot& snapshot);
  void RestoreCompactSnapshot(std::span<const std::uint8_t> payload,
                              std::uint32_t expected_valid_context);
  [[nodiscard]] QwenGpuScratchView GetScratchView(
      std::size_t batch_size = 1) noexcept;
  void SetTargetLayerCapture(std::span<const std::uint32_t> target_layer_ids);
  [[nodiscard]] std::span<const std::uint32_t> GetTargetLayerCapture()
      const noexcept {
    return target_layer_ids_;
  }
  [[nodiscard]] std::optional<std::size_t> GetTargetLayerCaptureIndex(
      std::uint32_t layer) const noexcept;

  /// Adds an arena's buffers to `sink`, without allocating. The K/V rows
  /// (KvBytes) are not in it.
  static void Count(const core::ModelConfig& config, std::uint32_t max_context,
                    QwenExecutionPolicy policy, gufo::hip::CountingSink& sink);

private:
  struct Unallocated {};
  QwenGpuArena(Unallocated, const core::ModelConfig& config,
               std::uint32_t max_context, QwenExecutionPolicy policy);
  /// Every buffer of an arena but the K/V rows, from `sink`.
  void TakeBuffers(gufo::hip::BufferSink& sink);
  /// The second recurrent buffer pair (AllocateRecurrentSnapshot).
  [[nodiscard]] bool TakeRecurrentSnapshot(gufo::hip::BufferSink& sink,
                                           float** conv, void** deltanet) const;

  void FreeAll() noexcept;
  friend class models::qwen::ContinuationAdapter;
  friend class QwenGpuExecutor;
  void AllocateRecurrentSnapshot();
  void SyncLivePointers() noexcept;
  [[nodiscard]] bool AllocateSsmReplayLog();

  core::ModelConfig config_;
  static constexpr gufo::mem::StateBufferId LoraScratchId(
      const core::ModelConfig& config) noexcept {
    return config.FullAttentionLayerCount() == 0 ? 0 : 1;
  }
  /// The declared state (DeclareState); account_ and kv_region_ are its.
  std::unique_ptr<gufo::mem::SessionState> state_;
  std::shared_ptr<gufo::mem::StateAccount> account_;
  std::shared_ptr<gufo::mem::Region> kv_region_;
  std::uint32_t max_context_;
  std::uint32_t max_batch_;
  QwenExecutionPolicy policy_;
  std::vector<std::uint32_t> target_layer_ids_;
  // Buffer 0 comes from the constructor; buffer 1 is allocated by the first
  // SaveState. `live_recurrent_` holds the current state, `saved_recurrent_`
  // the pinned one (meaningful while has_saved_state_), `source_recurrent_`
  // the buffer the most recent pass read.
  std::array<float*, 2> d_ssm_conv_buffers_{};
  std::array<void*, 2> d_ssm_deltanet_buffers_{};
  std::uint8_t live_recurrent_{0};
  std::uint8_t saved_recurrent_{0};
  std::uint8_t source_recurrent_{0};
  float* d_ssm_replay_qkv_{nullptr};
  float* d_ssm_replay_alpha_{nullptr};
  float* d_ssm_replay_beta_{nullptr};
  std::uint32_t* d_ssm_replay_enabled_{nullptr};
  std::size_t replay_capacity_{kSsmReplayCapacity};
  std::uint32_t saved_context_{0};
  std::uint32_t replay_last_position_{0};
  std::size_t replay_captured_positions_{0};
  bool has_saved_state_{false};
  bool replay_capture_active_{false};
};

/// End-to-end GPU model executor running directly on the gfx1151 RDNA 3.5 CUs.
class QwenGpuExecutor {
public:
  explicit QwenGpuExecutor(
      std::shared_ptr<const QwenGpuModel> model,
      std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());
  ~QwenGpuExecutor();

  [[nodiscard]] static std::unique_ptr<QwenGpuExecutor> Create(
      std::shared_ptr<const QwenGpuModel> model,
      std::string* error_msg = nullptr, std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());

  [[nodiscard]] static std::unique_ptr<QwenGpuExecutor> CreateFromGguf(
      std::shared_ptr<const core::GgufReader> reader,
      std::string* error_msg = nullptr, std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());

  /// Generates tokens auto-regressively on GPU with streaming callback.
  std::vector<tokenization::TokenId> Generate(
      std::span<const tokenization::TokenId> prompt_tokens,
      const models::GenerationOptions& options,
      const std::function<bool(tokenization::TokenId, std::string_view)>&
          on_token = nullptr);

  /// Continues generation from an exact retained prompt prefix.
  ///
  /// The executor state must represent prompt_tokens[0:cached_prefix_tokens].
  /// A zero prefix is a cold prefill over the complete prompt.
  std::vector<tokenization::TokenId> GenerateFromPrefix(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::size_t cached_prefix_tokens,
      const models::GenerationOptions& options,
      const std::function<bool(tokenization::TokenId, std::string_view)>&
          on_token = nullptr);

  [[nodiscard]] const core::ModelConfig& GetConfig() const noexcept {
    return weights_.config;
  }

  [[nodiscard]] const tokenization::QwenTokenizer& GetTokenizer()
      const noexcept {
    return *tokenizer_;
  }

  [[nodiscard]] const QwenGpuModel& GetModel() const noexcept {
    return *model_;
  }

  [[nodiscard]] const std::shared_ptr<const QwenGpuModel>& GetSharedModel()
      const noexcept {
    return model_;
  }

  [[nodiscard]] const QwenExecutionPolicy& GetExecutionPolicy() const noexcept {
    return policy_;
  }

  /// Runs one single token forward step on GPU, returning next token ID.
  [[nodiscard]] tokenization::TokenId ForwardToken(
      tokenization::TokenId token_id, std::uint32_t pos,
      bool compute_logits = true);

  [[nodiscard]] bool SameSelection(const QwenGpuExecutor& peer) const {
    return DeviceLoraPlan::Compatible(lora_.get(), peer.lora_.get());
  }
  [[nodiscard]] bool adapted() const { return lora_ != nullptr; }
  bool InstallLora(std::shared_ptr<const ext::TextLoraSelection> selection);
  /// Advances two to eight independent retained sessions in one
  /// layer-synchronous decode step. Stateless projections share weight reads;
  /// every row still addresses its own KV cache and recurrent state.
  [[nodiscard]] static std::vector<tokenization::TokenId> ForwardTokenBatch(
      std::span<const QwenGpuBatchItem> items);

  /// Runs batched prompt prefill on GPU, returning the first predicted token
  /// ID.
  [[nodiscard]] tokenization::TokenId ForwardPromptBatch(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos = 0, bool compute_logits = true);

  /// Rows one session may verify in a single pass. A chain longer than eight
  /// rows (a prompt-lookup copy) shares every projection across its rows and
  /// runs attention in eight-row segments, so each row has the arithmetic of
  /// consecutive ordinary verifications; the replay ring grows to hold it.
  static constexpr std::size_t kMaxWideVerificationRows = 64;
  static_assert(kMaxWideVerificationRows <=
                kLoraScratchFloats / kLowRankMaxRank);

  /// Verifies a chunk of speculative draft candidate tokens in a single
  /// parallel prefill forward pass on the GPU.
  [[nodiscard]] std::vector<tokenization::TokenId> ForwardVerificationChunk(
      std::span<const tokenization::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_logits = false);
  /// Shares exact projections across independent speculative chunks. Each
  /// sequence retains its own causal attention, recurrence and replay state.
  [[nodiscard]] static std::vector<std::vector<tokenization::TokenId>>
  ForwardVerificationBatch(std::span<const QwenGpuVerificationItem> items);
  void CommitVerificationChunk(
      std::span<const tokenization::TokenId> committed_tokens,
      std::uint32_t start_pos);
  [[nodiscard]] std::span<const float> GetVerificationHiddenStates()
      const noexcept {
    return h_verification_hidden_;
  }
  [[nodiscard]] std::span<const float> GetVerificationLogits() const noexcept {
    return h_verification_logits_;
  }
  [[nodiscard]] std::span<const float> CopyVerificationLogits(std::size_t row);

  /// Copies the logits produced by the most recent forward pass to host memory.
  [[nodiscard]] std::span<const float> CopyLastLogits();

  /// Runs output RMSNorm on the final hidden state from the most recent
  /// forward pass (when `compute_logits=false`) and projects onto a packed
  /// `[out_logits.size(), hidden_size]` device weight subset.
  void ComputeSubsetLogits(const void* d_subset_weight,
                           core::GgmlType weight_type,
                           std::span<float> out_logits);

  /// Runs multiple independent question suffixes against a pinned shared
  /// prefix (`pin_len > 0` after `SaveState`) in a single layer-synchronous
  /// pass, reading the pinned KV/recurrent state without modifying it, and
  /// projecting each suffix's final hidden state onto its packed codebook
  /// weight subset.
  void ForwardSharedPrefixSuffixBatch(
      std::uint32_t pin_len,
      std::span<const std::span<const tokenization::TokenId>> suffixes,
      std::span<const void* const> subset_weights, core::GgmlType weight_type,
      std::span<const std::span<float>> out_logits);

  /// Enables upper-stale context prefill: when `cut > 0`, layers
  /// `[cut, num_layers)` read the hidden state entering layer `cut` and only
  /// update their KV/recurrent state. Requires `compute_logits=false`.
  void SetUpperStaleCut(std::uint32_t cut) noexcept { upper_stale_cut_ = cut; }

  /// Samples the most recent device-resident logit row and transfers one token.
  [[nodiscard]] tokenization::TokenId SampleLastLogits(
      sampling::SamplerState& sampler);

  /// Restores a saved frontier row and samples with the same GPU operations
  /// as a fresh autoregressive request.
  [[nodiscard]] tokenization::TokenId SampleCachedLogits(
      std::span<const float> logits, sampling::SamplerState& sampler);

  /// Samples one row from the most recent verification batch without copying
  /// its vocabulary-sized logits to the host.
  [[nodiscard]] tokenization::TokenId SampleVerificationLogits(
      std::size_t row, sampling::SamplerState& sampler);

  /// Performs one exact sampled-speculation accept/residual decision on the
  /// GPU, returning only the decision and selected token.
  [[nodiscard]] QwenSampledVerificationResult VerifySampledToken(
      std::size_t row, tokenization::TokenId draft_token,
      std::span<const tokenization::TokenId> draft_candidate_ids,
      std::span<const float> draft_candidate_probabilities,
      double draft_token_probability, sampling::SamplerState& sampler);

  /// Floats the prompt capture reserves for a context: pinned host memory.
  [[nodiscard]] static std::size_t PromptHiddenFloats(
      const core::ModelConfig& config, std::uint32_t max_context,
      std::size_t layer_count) noexcept;
  /// Pins the prompt-capture bound for `layer_count` captured layers up front,
  /// so no request pays for the pinned allocation. A ledger is charged for
  /// the pinned bytes while the executor holds them.
  void ReservePromptHiddenCapture(std::size_t layer_count,
                                  cache::ResourceLedger* ledger = nullptr);
  [[nodiscard]] std::size_t PromptHiddenChargedBytes() const noexcept {
    return h_prompt_hidden_.ChargedBytes();
  }

  /// Enables host capture of every final-layer prompt hidden state. Disabled
  /// by default so ordinary prefill does not incur device-to-host copies.
  void SetPromptHiddenCapture(
      bool enabled, std::span<const std::uint32_t> target_layer_ids = {});

  /// Returns the flattened [prompt_tokens, hidden_size] capture from the most
  /// recent ForwardPromptBatch call.
  [[nodiscard]] std::span<const float> GetPromptHiddenStates() const noexcept {
    return h_prompt_hidden_.View();
  }

  /// Copies the final-layer hidden state from the most recent forward pass.
  [[nodiscard]] std::span<const float> CopyLastHidden();

  [[nodiscard]] std::uint32_t GetMaxPromptBatch() const noexcept {
    return arena_.GetMaxBatch();
  }
  [[nodiscard]] std::uint32_t GetMaxContext() const noexcept {
    return arena_.GetMaxContext();
  }
  /// Adds the buffers of one executor to `sink`, without allocating.
  static void Count(const core::ModelConfig& config, std::uint32_t max_context,
                    QwenExecutionPolicy policy, gufo::hip::CountingSink& sink);
  [[nodiscard]] static QwenGpuMemoryUsage EstimateMemoryUsage(
      const core::ModelConfig& config, std::uint32_t max_context,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());
  [[nodiscard]] const std::shared_ptr<gufo::mem::StateAccount>& state_account()
      const noexcept {
    return arena_.state_account();
  }
  [[nodiscard]] QwenGpuMemoryUsage GetMemoryUsage() const;
  void SetCancellationCheck(std::function<bool()> check) {
    cancellation_check_ = std::move(check);
    vision_input_.SetCancellationCheck(cancellation_check_);
  }
  /// Splits the following prompt passes into at most `groups` layer groups
  /// of about equal depth and calls `yield` between them, once the queued
  /// layers have finished; other sessions may decode there on their own
  /// executors. One group, or an empty `yield`, restores unsplit passes.
  void SetPrefillYield(std::size_t groups, std::function<void()> yield);
  /// Yields before the given ascending `layers` of each following prompt
  /// pass instead; layer zero yields before the pass's first layer.
  void SetPrefillYieldLayers(std::vector<std::uint32_t> layers,
                             std::function<void()> yield);
  /// Estimated milliseconds of one prompt pass of `rows` rows on gfx1151, for
  /// spreading layer groups over passes of different widths.
  [[nodiscard]] double PrefillPassCost(std::size_t rows) const;
  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      std::uint32_t valid_context) const;
  void ConfigureVision(
      std::shared_ptr<const models::qwen::vision::Prompt> prompt,
      std::shared_ptr<models::qwen::vision::Encoder> encoder);
  [[nodiscard]] models::qwen::vision::DeviceInput& VisionInput() noexcept {
    return vision_input_;
  }
  [[nodiscard]] const models::qwen::vision::RopeLayout& VisionLayout()
      const noexcept {
    return vision_input_.layout();
  }
  [[nodiscard]] std::unique_ptr<QwenGpuSnapshot> SaveSnapshot(
      std::uint32_t valid_context);
  void RestoreSnapshot(const QwenGpuSnapshot& snapshot);
  void RestoreCompactSnapshot(std::span<const std::uint8_t> payload,
                              std::uint32_t expected_valid_context);

  /// Resets GPU state. Any reset failure is retained and rethrown by the next
  /// fallible operation; invalidation/cleanup itself remains noexcept.
  void Reset() noexcept;
  void SaveState(std::uint32_t valid_context);
  void RestoreState();
  /// Ends replay capture after the last verification chunk.
  void FinishVerification();

private:
  friend class QwenGpuExecutorTestAccess;
  friend class models::qwen::ContinuationAdapter;
  models::qwen::ContinuationHooks* continuation_hooks_{nullptr};
  void CheckPrefillCancellation() const;
  void PrefillLayerCheckpoint(std::uint32_t layer);
  std::function<bool()> cancellation_check_;
  std::array<hipEvent_t, 2> prefill_events_{};
  std::vector<std::uint32_t> yield_layers_;  ///< yield before these, ascending
  std::function<void()> yield_;
  void CheckReset() const {
    if (reset_failure_)
      std::rethrow_exception(reset_failure_);
    if (continuation_hooks_)
      continuation_hooks_->BeforeExecution();
  }
  template<bool Adapted>
  static tokenization::TokenId ForwardTokenImpl(QwenGpuExecutor&,
                                                tokenization::TokenId,
                                                std::uint32_t, bool);
  decltype(&ForwardTokenImpl<false>) forward_token_ = &ForwardTokenImpl<false>;
  template<bool Adapted>
  tokenization::TokenId ForwardPromptChunkImpl(
      std::span<const tokenization::TokenId>, std::uint32_t, bool);
  template<bool Adapted>
  static std::vector<tokenization::TokenId> ForwardTokenBatchImpl(
      std::span<const QwenGpuBatchItem>);
  template<bool Adapted>
  static std::vector<std::vector<tokenization::TokenId>>
      ForwardVerificationBatchImpl(std::span<const QwenGpuVerificationItem>);
  std::exception_ptr reset_failure_;
  void ReplaySsmState(std::uint32_t position, std::uint32_t count = 1);
  void EnsureVerificationLogits(std::size_t batch_size);
  [[nodiscard]] GpuSamplingParameters PrepareGpuSamplingParameters(
      const sampling::SamplerState& sampler);

  [[nodiscard]] tokenization::TokenId ForwardPromptChunk(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos, bool compute_logits);
  [[nodiscard]] std::vector<tokenization::TokenId>
  ForwardDecodeEquivalentVerificationChunk(
      std::span<const tokenization::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_logits);

  std::shared_ptr<const QwenGpuModel> model_;
  const QwenGpuModel* stock_batch_model_{model_.get()};
  const models::QwenModelWeights& weights_;
  const tokenization::QwenTokenizer* tokenizer_;
  const QwenExecutionPolicy policy_;
  QwenGpuArena arena_;
  std::unique_ptr<DeviceLoraPlan> lora_, retired_lora_;
  const detail::HipGraphCaptureKey graph_key_;
  detail::HipGraphDecodeExecutor graph_executor_;
  // The decode step of a steering-only plan, keyed by the plan's steering
  // identity, so toggling between stock and steered requests keeps both.
  detail::HipGraphDecodeExecutor steered_graph_executor_;
  void ResetGraphs() noexcept {
    graph_executor_.Reset();
    steered_graph_executor_.Reset();
  }
  models::qwen::vision::DeviceInput vision_input_;
  std::vector<float> h_logits_;
  PromptHiddenBuffer h_prompt_hidden_;
  std::vector<float> h_verification_hidden_;
  std::vector<float> h_verification_logits_;
  std::vector<float> h_last_hidden_;
  float* d_verification_logits_{nullptr};
  std::size_t verification_logits_capacity_{0};
  std::size_t last_verification_rows_{0};
  std::size_t last_hidden_offset_{0};
  float* d_target_layer_features_{nullptr};
  GpuSamplingWorkspace sampling_workspace_;
  std::optional<tokenization::TokenId> next_token_;
  std::uint32_t upper_stale_cut_{0};
  bool capture_prompt_hidden_{false};
  bool replaying_ssm_state_{false};
};

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_MODELS_QWEN_HIP_EXECUTOR_HPP_
