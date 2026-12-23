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

class QwenGpuModel;

/// Whether prefill of these weights takes the FP16 route of a low-bit target.
[[nodiscard]] bool UseQwen27bFp16Prefill(
    const models::QwenModelWeights& weights);

/// Mixture of Quants (https://doi.org/10.20944/preprints202610.2435.v1).
/// When `enabled`, the loaded 4-bit model is the base plane and a 4-bit
/// residual plane of what it misses of the 8-bit model is built at load
/// (BuildMixtureOfQuantsResidual), so base + residual approximates the 8-bit
/// weights. Single-sequence decode runs each step on the base and recomputes
/// it on base + residual when the base's top-1 minus top-2 probability is
/// below `threshold`. A speculative verification gates every row it serves
/// with `verify_threshold`: it serves the rows before the first uncertain one,
/// and the next verification starts there on base + residual. Prefill, decoding
/// several sequences together, and adapted or steered requests always read base
/// + residual.
struct QwenMixtureOfQuants {
  bool enabled{false};
  float threshold{0.5F};
  float verify_threshold{0.1F};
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

  /// With `mixture_of_quants.enabled`, `moq_reference` is the 8-bit GGUF of
  /// the same model; it is read only during the call.
  [[nodiscard]] static std::shared_ptr<const QwenGpuModel> CreateFromGguf(
      std::shared_ptr<const core::GgufReader> reader,
      std::string* error_msg = nullptr,
      std::shared_ptr<models::qwen::vision::Encoder> vision = {},
      QwenMixtureOfQuants mixture_of_quants = {},
      const core::GgufReader* moq_reference = nullptr);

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
  [[nodiscard]] const core::ModelConfig& GetConfig() const noexcept {
    return weights_.config;
  }
  [[nodiscard]] const core::GgufReader& Reader() const { return *reader_; }
  [[nodiscard]] std::size_t GetWeightRegionCount() const noexcept {
    return weight_regions_.size();
  }
  [[nodiscard]] std::size_t GetResidentBytes() const noexcept;
  [[nodiscard]] const DeviceLoraModel& LoraModel() const noexcept {
    return lora_model_;
  }
  /// Mixture of Quants settings, and the residual planes (the model's
  /// layout; null when it is off).
  [[nodiscard]] const QwenMixtureOfQuants& MixtureOfQuants() const noexcept {
    return mixture_of_quants_;
  }
  [[nodiscard]] const models::QwenModelWeights* MoqResidual() const noexcept {
    return mixture_of_quants_.enabled ? &moq_residual_ : nullptr;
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
  QwenMixtureOfQuants mixture_of_quants_;
  models::QwenModelWeights moq_residual_;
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
  /// True while the live recurrent buffers are the pinned rollback point, so
  /// the next pass writes the other pair and leaves them as they are.
  [[nodiscard]] bool LiveRecurrentPinned() const noexcept {
    return has_saved_state_ && live_recurrent_ == saved_recurrent_;
  }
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

private:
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
  [[nodiscard]] static QwenGpuMemoryUsage EstimateMemoryUsage(
      const core::ModelConfig& config, std::uint32_t max_context,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());
  /// Device bytes each executor adds under --moq: the recurrent state backup
  /// and the residual projections' scratch.
  [[nodiscard]] static std::size_t MixtureOfQuantsBytes(
      const core::ModelConfig& config,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());
  /// Mixture of Quants counts since the executor was created: gated steps
  /// (a decoded token or a verification chunk) and those recomputed on base +
  /// residual, and the last gated step's base margin and outcome.
  struct MoqCounters {
    std::uint64_t steps{0};
    std::uint64_t recomputed{0};
    float last_margin{0.0F};
    bool last_recomputed{false};
  };
  [[nodiscard]] const MoqCounters& GetMoqCounters() const noexcept {
    return moq_counters_;
  }
  /// Mixture of Quants: read base + residual without gating (several
  /// sequences decoding together).
  void SetMoqForceFull(bool force) noexcept { moq_force_full_ = force; }
  /// Rows of the last verification chunk its caller may serve; 0 is all.
  /// Mixture of Quants stops before the first uncertain row, which the next
  /// step then starts from on base + residual.
  [[nodiscard]] std::size_t VerificationServedRows() const noexcept {
    return moq_served_rows_;
  }
  /// Mixture of Quants: gate every row of a verification chunk (sampled
  /// acceptance can serve any row) rather than the rows a greedy acceptance
  /// serves.
  void SetMoqGateAllRows(bool all) noexcept { moq_gate_all_rows_ = all; }
  /// Mixture of Quants: the gate's threshold (0 never recomputes, 1 always),
  /// for measurement tools; serving takes it from the model.
  void SetMoqThreshold(float threshold) noexcept {
    moq_threshold_ = threshold;
    moq_verify_threshold_ = threshold;
  }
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
  // Mixture of Quants (QwenMixtureOfQuants): the residual plane's weights,
  // the decode graph of a base + residual step, scratch for one residual
  // projection, and a copy of the recurrent state a step (a token or a
  // verification chunk) starts from, put back when it is recomputed.
  const models::QwenModelWeights* moq_residual_{nullptr};
  detail::HipGraphDecodeExecutor moq_graph_executor_;
  bool moq_full_pass_{false};
  float* moq_residual_scratch_{nullptr};
  float moq_threshold_{0.0F};
  float moq_verify_threshold_{0.0F};
  bool moq_force_full_{false};
  bool moq_gate_all_rows_{true};
  MoqCounters moq_counters_;
  std::size_t moq_served_rows_{0};
  // The position the last verification chunk found uncertain and left to the
  // next step.
  std::optional<std::uint32_t> moq_full_at_;
  float* moq_conv_backup_{nullptr};
  void* moq_deltanet_backup_{nullptr};
  std::size_t moq_conv_bytes_{0};
  std::size_t moq_deltanet_bytes_{0};
  float* moq_margin_device_{nullptr};
  float* moq_margin_host_{nullptr};  // pinned, one per verification row
  // Margins of `rows` contiguous device rows, on the host.
  const float* MoqMargins(const float* device_rows, std::size_t rows);
  void RecordMoqGate(float margin, std::size_t rows, bool recomputed);
  bool TakeMoqFullAt(std::uint32_t pos) noexcept;
  void BindMixtureOfQuants();
  void FreeMixtureOfQuants() noexcept;
  // Whether the last verification chunk read base + residual.
  bool moq_chunk_full_{false};
  void CopyMoqState(bool restore);
  tokenization::TokenId MoqForwardToken(tokenization::TokenId token_id,
                                        std::uint32_t pos);
  std::vector<tokenization::TokenId> MoqVerificationChunk(
      std::span<const tokenization::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_logits);
  // The decode step of a steering-only plan, keyed by the plan's steering
  // identity, so toggling between stock and steered requests keeps both.
  detail::HipGraphDecodeExecutor steered_graph_executor_;
  void ResetGraphs() noexcept {
    graph_executor_.Reset();
    moq_graph_executor_.Reset();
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
  bool capture_prompt_hidden_{false};
  bool replaying_ssm_state_{false};
};

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_MODELS_QWEN_HIP_EXECUTOR_HPP_
