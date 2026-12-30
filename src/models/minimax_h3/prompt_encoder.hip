#if defined(ENGINE_ENABLE_HIP)

// Qwen3-VL layer sequencing and tensor boundaries adapted from antirez/h3.c
// h3_text_encoder.c at 8974cc055ea9c02fcd14cc27dfda3e1027c05153 (MIT).
// Dense projections and layer streaming are independent ROCm/HIP code.

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <gufo/ext/experimental/arch.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "src/models/minimax_h3/attention.hip.hpp"
#include "src/models/minimax_h3/prompt_encoder.hpp"
#include "src/models/minimax_h3/prompt_encoder_ops.hip.hpp"
#include "src/models/minimax_h3/weight_loader.hpp"

namespace gufo::minimax_h3 {
namespace {

using Clock = std::chrono::steady_clock;

constexpr float kRmsEpsilon = 1.0e-6F;
constexpr float kRopeTheta = 5'000'000.0F;
// Rows of one dense product. The feed-forward buffers hold this many.
constexpr std::size_t kDenseRows = 8192;
constexpr std::size_t kGemmWorkspaceBytes = 64ULL << 20U;
constexpr std::size_t kMaximumGemmAlgorithms = 16;
// Layers that load together while the previous ones run.
constexpr std::size_t kLayerTensors = 11;
constexpr std::size_t kTensorAlignment = 256;

std::atomic<bool> g_prompt_encoder_active{false};

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

std::string HipError(std::string_view operation, hipError_t status) {
  return std::string(operation) + ": " + hipGetErrorString(status);
}

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

class PromptPhaseLease {
public:
  static std::optional<PromptPhaseLease> Acquire(std::string* error) {
    bool expected = false;
    if (!g_prompt_encoder_active.compare_exchange_strong(
            expected, true, std::memory_order_acq_rel)) {
      SetError(error, "MiniMax H3 prompt encoder already has an active phase");
      return std::nullopt;
    }
    return PromptPhaseLease();
  }

  ~PromptPhaseLease() {
    if (active_) {
      g_prompt_encoder_active.store(false, std::memory_order_release);
    }
  }
  PromptPhaseLease(const PromptPhaseLease&) = delete;
  PromptPhaseLease& operator=(const PromptPhaseLease&) = delete;
  PromptPhaseLease(PromptPhaseLease&& other) noexcept
      : active_(std::exchange(other.active_, false)) {}
  PromptPhaseLease& operator=(PromptPhaseLease&&) = delete;

private:
  PromptPhaseLease() = default;
  bool active_{true};
};

bool ValidateTarget(int* device, std::string* error) {
  hipError_t status = hipGetDevice(device);
  if (status != hipSuccess) {
    SetError(error, HipError("hipGetDevice", status));
    return false;
  }
  hipDeviceProp_t properties{};
  status = hipGetDeviceProperties(&properties, *device);
  if (status != hipSuccess) {
    SetError(error, HipError("hipGetDeviceProperties", status));
    return false;
  }
  if (!(gufo::hip::IsRdna35(properties.gcnArchName) ||
        gufo::hip::IsRdna3(properties.gcnArchName)) ||
      properties.integrated == 0) {
    SetError(error,
             "MiniMax H3 prompt encoder supports only integrated RDNA 3/3.5 "
             "APUs (gfx1151 Strix Halo, gfx1150 Strix Point, gfx1103 "
             "Phoenix/Hawk Point); detected " +
                 std::string(properties.gcnArchName));
    return false;
  }
  return true;
}

class DeviceBuffer {
public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { Reset(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        bytes_(std::exchange(other.bytes_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      data_ = std::exchange(other.data_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
  }

  bool Allocate(std::size_t bytes, std::string* error) {
    Reset();
    if (bytes == 0) {
      return true;
    }
    const hipError_t status = hipMalloc(&data_, bytes);
    if (status != hipSuccess) {
      SetError(error, HipError("hipMalloc", status));
      return false;
    }
    bytes_ = bytes;
    return true;
  }

  void Reset() noexcept {
    if (data_ != nullptr) {
      (void)hipFree(data_);
      data_ = nullptr;
    }
    bytes_ = 0;
  }

  [[nodiscard]] void* data() noexcept { return data_; }
  [[nodiscard]] const void* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

  template<typename T>
  [[nodiscard]] T* As() noexcept {
    return static_cast<T*>(data_);
  }
  template<typename T>
  [[nodiscard]] const T* As() const noexcept {
    return static_cast<const T*>(data_);
  }

private:
  void* data_{nullptr};
  std::size_t bytes_{0};
};

bool HasShape(const TensorDescriptor& descriptor,
              std::initializer_list<std::uint64_t> expected) {
  return descriptor.dtype == DType::kBFloat16 &&
         descriptor.shape ==
             std::vector<std::uint64_t>(expected.begin(), expected.end());
}

const TensorDescriptor* RequireTensor(
    const ModelInventory& inventory, std::string_view name,
    std::initializer_list<std::uint64_t> shape, std::string* error) {
  const TensorDescriptor* descriptor = inventory.FindTensor(name);
  if (descriptor == nullptr) {
    SetError(error, "required H3 text tensor is absent: " + std::string(name));
    return nullptr;
  }
  if (descriptor->phase != Phase::kPromptEncoder ||
      !HasShape(*descriptor, shape)) {
    SetError(error, "H3 text tensor contract mismatch: " + std::string(name));
    return nullptr;
  }
  return descriptor;
}

bool ReadEmbeddingRows(const ModelInventory& inventory,
                       const TensorDescriptor& descriptor,
                       std::span<const std::uint32_t> token_ids,
                       std::vector<std::uint16_t>* rows, std::string* error) {
  constexpr std::size_t kRowBytes =
      kPromptEncoderHiddenSize * sizeof(std::uint16_t);
  const auto path = inventory.model_root() / descriptor.shard;
  std::string open_error;
  const platform::PlatformFile file = platform::OpenReadFile(path, &open_error);
  if (!platform::FileValid(file)) {
    SetError(error,
             "cannot open H3 text shard " + path.string() + ": " + open_error);
    return false;
  }
  rows->resize(token_ids.size() * kPromptEncoderHiddenSize);
  bool read = true;
  for (std::size_t row = 0; read && row < token_ids.size(); ++row) {
    read =
        platform::ReadFileAt(
            file, rows->data() + row * kPromptEncoderHiddenSize, kRowBytes,
            descriptor.file_offset + token_ids[row] * kRowBytes) == kRowBytes;
  }
  platform::CloseFile(file);
  if (!read) {
    SetError(error, "short read loading H3 text shard " + path.string());
  }
  return read;
}

// One layer's weights on the device, reused by later layers.
struct LayerSlot {
  LayerSlot() = default;
  LayerSlot(const LayerSlot&) = delete;
  LayerSlot& operator=(const LayerSlot&) = delete;
  ~LayerSlot() {
    if (start_event != nullptr) {
      (void)hipEventDestroy(start_event);
    }
    if (stop_event != nullptr) {
      (void)hipEventDestroy(stop_event);
    }
  }

  DeviceBuffer storage;
  std::array<const std::uint16_t*, kLayerTensors> tensors{};
  std::uint64_t loaded{0};
  hipEvent_t start_event{nullptr};
  hipEvent_t stop_event{nullptr};
  PromptEncoderLayerTelemetry telemetry;
};

// Queues one layer. The slot is ready once the loader reaches `loaded`.
bool LoadLayer(const ModelInventory& inventory, std::size_t layer,
               WeightLoader& loader, LayerSlot* slot,
               const CancellationToken* cancellation, std::string* error) {
  const std::string prefix =
      "model.language_model.layers." + std::to_string(layer) + ".";
  struct Expected {
    std::string_view suffix;
    std::initializer_list<std::uint64_t> shape;
  };
  static const std::array<Expected, kLayerTensors> kExpected = {{
      {"input_layernorm.weight", {kPromptEncoderHiddenSize}},
      {"self_attn.q_proj.weight",
       {kPromptEncoderQueryHeads * kPromptEncoderHeadDimension,
        kPromptEncoderHiddenSize}},
      {"self_attn.k_proj.weight",
       {kPromptEncoderKeyValueHeads * kPromptEncoderHeadDimension,
        kPromptEncoderHiddenSize}},
      {"self_attn.v_proj.weight",
       {kPromptEncoderKeyValueHeads * kPromptEncoderHeadDimension,
        kPromptEncoderHiddenSize}},
      {"self_attn.q_norm.weight", {kPromptEncoderHeadDimension}},
      {"self_attn.k_norm.weight", {kPromptEncoderHeadDimension}},
      {"self_attn.o_proj.weight",
       {kPromptEncoderHiddenSize,
        kPromptEncoderQueryHeads * kPromptEncoderHeadDimension}},
      {"post_attention_layernorm.weight", {kPromptEncoderHiddenSize}},
      {"mlp.gate_proj.weight",
       {kPromptEncoderIntermediateSize, kPromptEncoderHiddenSize}},
      {"mlp.up_proj.weight",
       {kPromptEncoderIntermediateSize, kPromptEncoderHiddenSize}},
      {"mlp.down_proj.weight",
       {kPromptEncoderHiddenSize, kPromptEncoderIntermediateSize}},
  }};
  std::array<const TensorDescriptor*, kLayerTensors> descriptors{};
  std::array<std::size_t, kLayerTensors> offsets{};
  std::size_t bytes = 0;
  slot->telemetry = {};
  slot->telemetry.layer = layer;
  for (std::size_t index = 0; index < kLayerTensors; ++index) {
    descriptors[index] =
        RequireTensor(inventory, prefix + std::string(kExpected[index].suffix),
                      kExpected[index].shape, error);
    if (descriptors[index] == nullptr) {
      return false;
    }
    offsets[index] = bytes;
    bytes += (descriptors[index]->payload_bytes + kTensorAlignment - 1U) /
             kTensorAlignment * kTensorAlignment;
    slot->telemetry.weight_bytes += descriptors[index]->payload_bytes;
  }
  if (slot->storage.bytes() < bytes && !slot->storage.Allocate(bytes, error)) {
    return false;
  }
  for (std::size_t index = 0; index < kLayerTensors; ++index) {
    auto* target = slot->storage.As<std::byte>() + offsets[index];
    slot->tensors[index] = reinterpret_cast<const std::uint16_t*>(target);
    if (!loader.Load(*descriptors[index], target, cancellation, error)) {
      return false;
    }
  }
  slot->loaded = loader.Position();
  return true;
}

class Bf16Gemm {
public:
  Bf16Gemm() {
    if (hipblasLtCreate(&handle_) != HIPBLAS_STATUS_SUCCESS) {
      handle_ = nullptr;
      return;
    }
    if (hipMalloc(&workspace_, kGemmWorkspaceBytes) == hipSuccess) {
      workspace_capacity_ = kGemmWorkspaceBytes;
    }
  }
  ~Bf16Gemm() {
    plans_.clear();
    if (workspace_ != nullptr) {
      (void)hipFree(workspace_);
    }
    if (handle_ != nullptr) {
      (void)hipblasLtDestroy(handle_);
    }
  }
  Bf16Gemm(const Bf16Gemm&) = delete;
  Bf16Gemm& operator=(const Bf16Gemm&) = delete;

  [[nodiscard]] std::size_t workspace_bytes() const noexcept {
    return workspace_capacity_;
  }

  bool Run(const std::uint16_t* weight, const std::uint16_t* input,
           std::uint16_t* output, std::size_t batch, std::size_t rows,
           std::size_t columns, hipStream_t stream, std::string* error) {
    Plan* plan = FindPlan(batch, rows, columns, error);
    if (plan == nullptr) {
      return false;
    }
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    const hipblasStatus_t status = hipblasLtMatmul(
        handle_, plan->operation, &alpha, weight, plan->weight_layout, input,
        plan->input_layout, &beta, output, plan->output_layout, output,
        plan->output_layout, &plan->algorithm, workspace_,
        plan->workspace_bytes, stream);
    if (status != HIPBLAS_STATUS_SUCCESS) {
      SetError(error, "hipBLASLt BF16 matmul dispatch failed");
      return false;
    }
    return true;
  }

private:
  struct Plan {
    std::size_t batch{0};
    std::size_t rows{0};
    std::size_t columns{0};
    hipblasLtMatmulDesc_t operation{nullptr};
    hipblasLtMatrixLayout_t weight_layout{nullptr};
    hipblasLtMatrixLayout_t input_layout{nullptr};
    hipblasLtMatrixLayout_t output_layout{nullptr};
    hipblasLtMatmulAlgo_t algorithm{};
    std::size_t workspace_bytes{0};

    ~Plan() {
      if (output_layout != nullptr) {
        (void)hipblasLtMatrixLayoutDestroy(output_layout);
      }
      if (input_layout != nullptr) {
        (void)hipblasLtMatrixLayoutDestroy(input_layout);
      }
      if (weight_layout != nullptr) {
        (void)hipblasLtMatrixLayoutDestroy(weight_layout);
      }
      if (operation != nullptr) {
        (void)hipblasLtMatmulDescDestroy(operation);
      }
    }
  };

  Plan* FindPlan(std::size_t batch, std::size_t rows, std::size_t columns,
                 std::string* error) {
    for (const auto& plan : plans_) {
      if (plan->batch == batch && plan->rows == rows &&
          plan->columns == columns) {
        return plan.get();
      }
    }
    if (handle_ == nullptr || batch == 0 || rows == 0 || columns == 0 ||
        batch > std::numeric_limits<std::uint32_t>::max() ||
        rows > std::numeric_limits<std::uint32_t>::max() ||
        columns > std::numeric_limits<std::uint32_t>::max()) {
      SetError(error, "invalid hipBLASLt BF16 matmul dimensions");
      return nullptr;
    }
    auto plan = std::make_unique<Plan>();
    plan->batch = batch;
    plan->rows = rows;
    plan->columns = columns;
    if (hipblasLtMatmulDescCreate(&plan->operation, HIPBLAS_COMPUTE_32F,
                                  HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) {
      SetError(error, "cannot create hipBLASLt operation");
      return nullptr;
    }
    const hipblasOperation_t transpose = HIPBLAS_OP_T;
    if (hipblasLtMatmulDescSetAttribute(
            plan->operation, HIPBLASLT_MATMUL_DESC_TRANSA, &transpose,
            sizeof(transpose)) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&plan->weight_layout, HIP_R_16BF, columns,
                                    rows, columns) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&plan->input_layout, HIP_R_16BF, columns,
                                    batch, columns) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&plan->output_layout, HIP_R_16BF, rows,
                                    batch, rows) != HIPBLAS_STATUS_SUCCESS) {
      SetError(error, "cannot create hipBLASLt BF16 layouts");
      return nullptr;
    }
    hipblasLtMatmulPreference_t preference = nullptr;
    if (hipblasLtMatmulPreferenceCreate(&preference) !=
        HIPBLAS_STATUS_SUCCESS) {
      SetError(error, "cannot create hipBLASLt preference");
      return nullptr;
    }
    const hipblasStatus_t preference_status =
        hipblasLtMatmulPreferenceSetAttribute(
            preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &workspace_capacity_, sizeof(workspace_capacity_));
    std::array<hipblasLtMatmulHeuristicResult_t, kMaximumGemmAlgorithms>
        results{};
    int count = 0;
    const hipblasStatus_t heuristic_status =
        preference_status == HIPBLAS_STATUS_SUCCESS
            ? hipblasLtMatmulAlgoGetHeuristic(
                  handle_, plan->operation, plan->weight_layout,
                  plan->input_layout, plan->output_layout, plan->output_layout,
                  preference, static_cast<int>(results.size()), results.data(),
                  &count)
            : preference_status;
    (void)hipblasLtMatmulPreferenceDestroy(preference);
    if (heuristic_status != HIPBLAS_STATUS_SUCCESS || count <= 0) {
      SetError(error, "hipBLASLt has no BF16 algorithm for H3 projection");
      return nullptr;
    }
    bool selected = false;
    for (int index = 0; index < count; ++index) {
      if (results[index].state == HIPBLAS_STATUS_SUCCESS &&
          results[index].workspaceSize <= workspace_capacity_) {
        plan->algorithm = results[index].algo;
        plan->workspace_bytes = results[index].workspaceSize;
        selected = true;
        break;
      }
    }
    if (!selected) {
      SetError(error, "hipBLASLt BF16 algorithms exceed workspace");
      return nullptr;
    }
    Plan* result = plan.get();
    plans_.push_back(std::move(plan));
    return result;
  }

  hipblasLtHandle_t handle_{nullptr};
  void* workspace_{nullptr};
  std::size_t workspace_capacity_{0};
  std::vector<std::unique_ptr<Plan>> plans_;
};

struct Activations {
  DeviceBuffer hidden;
  DeviceBuffer norm;
  DeviceBuffer query;
  DeviceBuffer key;
  DeviceBuffer rope_cosine;
  DeviceBuffer rope_sine;
  DeviceBuffer value;
  DeviceBuffer attention;
  DeviceBuffer projection;
  DeviceBuffer gate;
  DeviceBuffer up;
  DeviceBuffer attention_scratch;

  [[nodiscard]] std::uint64_t Bytes() const noexcept {
    return hidden.bytes() + norm.bytes() + query.bytes() + key.bytes() +
           rope_cosine.bytes() + rope_sine.bytes() + value.bytes() +
           attention.bytes() + projection.bytes() + gate.bytes() + up.bytes() +
           attention_scratch.bytes();
  }
};

bool AllocateActivations(std::size_t tokens, Activations* activations,
                         std::string* error) {
  const auto allocate_bf16 = [&](DeviceBuffer* buffer, std::size_t elements) {
    if (elements >
        std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
      SetError(error, "H3 prompt activation size overflows");
      return false;
    }
    return buffer->Allocate(elements * sizeof(std::uint16_t), error);
  };
  const auto allocate_f32 = [&](DeviceBuffer* buffer, std::size_t elements) {
    if (elements > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
      SetError(error, "H3 prompt activation size overflows");
      return false;
    }
    return buffer->Allocate(elements * sizeof(float), error);
  };
  return allocate_bf16(&activations->hidden,
                       tokens * kPromptEncoderHiddenSize) &&
         allocate_bf16(&activations->norm, tokens * kPromptEncoderHiddenSize) &&
         allocate_bf16(&activations->query, tokens * kPromptEncoderQueryHeads *
                                                kPromptEncoderHeadDimension) &&
         allocate_bf16(&activations->key, tokens * kPromptEncoderKeyValueHeads *
                                              kPromptEncoderHeadDimension) &&
         allocate_f32(&activations->rope_cosine,
                      tokens * (kPromptEncoderHeadDimension / 2U)) &&
         allocate_f32(&activations->rope_sine,
                      tokens * (kPromptEncoderHeadDimension / 2U)) &&
         allocate_bf16(&activations->value, tokens *
                                                kPromptEncoderKeyValueHeads *
                                                kPromptEncoderHeadDimension) &&
         allocate_bf16(
             &activations->attention,
             tokens * kPromptEncoderQueryHeads * kPromptEncoderHeadDimension) &&
         allocate_bf16(&activations->projection,
                       tokens * kPromptEncoderHiddenSize) &&
         allocate_bf16(&activations->gate, std::min(tokens, kDenseRows) *
                                               kPromptEncoderIntermediateSize) &&
         allocate_bf16(&activations->up, std::min(tokens, kDenseRows) *
                                             kPromptEncoderIntermediateSize) &&
         allocate_bf16(&activations->attention_scratch,
                       dit_ops::CausalAttentionScratch(
                           static_cast<std::uint32_t>(tokens)));
}

bool SubmitLayer(LayerSlot* slot, std::size_t tokens, Bf16Gemm* gemm,
                 Activations* activations, hipStream_t stream,
                 std::string* error) {
  const auto& [input_norm, query_weight, key_weight, value_weight, query_norm,
               key_norm, output_weight, post_norm, gate_weight, up_weight,
               down_weight] = slot->tensors;
  if ((slot->start_event == nullptr &&
       hipEventCreate(&slot->start_event) != hipSuccess) ||
      (slot->stop_event == nullptr &&
       hipEventCreate(&slot->stop_event) != hipSuccess)) {
    SetError(error, "cannot create H3 prompt encoder timing events");
    return false;
  }
  const auto submit_begin = Clock::now();
  (void)hipEventRecord(slot->start_event, stream);
  const auto token_count = static_cast<std::uint32_t>(tokens);
  ops::LaunchRmsNorm(activations->hidden.As<std::uint16_t>(), input_norm,
                     activations->norm.As<std::uint16_t>(), token_count,
                     kPromptEncoderHiddenSize, kRmsEpsilon, stream);
  const auto project = [&](const std::uint16_t* weight, DeviceBuffer& input,
                           DeviceBuffer& result, std::size_t rows,
                           std::size_t columns) {
    for (std::size_t first = 0; first < tokens; first += kDenseRows) {
      if (!gemm->Run(weight, input.As<std::uint16_t>() + first * columns,
                     result.As<std::uint16_t>() + first * rows,
                     std::min(kDenseRows, tokens - first), rows, columns,
                     stream, error)) {
        return false;
      }
    }
    return true;
  };
  if (!project(query_weight, activations->norm, activations->query,
               kPromptEncoderQueryHeads * kPromptEncoderHeadDimension,
               kPromptEncoderHiddenSize) ||
      !project(key_weight, activations->norm, activations->key,
               kPromptEncoderKeyValueHeads * kPromptEncoderHeadDimension,
               kPromptEncoderHiddenSize) ||
      !project(value_weight, activations->norm, activations->value,
               kPromptEncoderKeyValueHeads * kPromptEncoderHeadDimension,
               kPromptEncoderHiddenSize)) {
    return false;
  }
  ops::LaunchHeadRmsNorm(activations->query.As<std::uint16_t>(), query_norm,
                         token_count, kPromptEncoderQueryHeads,
                         kPromptEncoderHeadDimension, kRmsEpsilon, stream);
  ops::LaunchHeadRmsNorm(activations->key.As<std::uint16_t>(), key_norm,
                         token_count, kPromptEncoderKeyValueHeads,
                         kPromptEncoderHeadDimension, kRmsEpsilon, stream);
  ops::LaunchRope(activations->query.As<std::uint16_t>(),
                  activations->key.As<std::uint16_t>(),
                  activations->rope_cosine.As<float>(),
                  activations->rope_sine.As<float>(), token_count,
                  kPromptEncoderQueryHeads, kPromptEncoderKeyValueHeads,
                  kPromptEncoderHeadDimension, stream);
  dit_ops::LaunchCausalWmmaAttention(
      activations->query.As<std::uint16_t>(),
      activations->key.As<std::uint16_t>(),
      activations->value.As<std::uint16_t>(),
      activations->attention.As<std::uint16_t>(),
      activations->attention_scratch.As<std::uint16_t>(), token_count, stream);
  if (!project(output_weight, activations->attention, activations->projection,
               kPromptEncoderHiddenSize,
               kPromptEncoderQueryHeads * kPromptEncoderHeadDimension)) {
    return false;
  }
  ops::LaunchAdd(activations->hidden.As<std::uint16_t>(),
                 activations->projection.As<std::uint16_t>(),
                 activations->hidden.As<std::uint16_t>(),
                 tokens * kPromptEncoderHiddenSize, stream);
  ops::LaunchRmsNorm(activations->hidden.As<std::uint16_t>(), post_norm,
                     activations->norm.As<std::uint16_t>(), token_count,
                     kPromptEncoderHiddenSize, kRmsEpsilon, stream);
  for (std::size_t first = 0; first < tokens; first += kDenseRows) {
    const std::size_t rows = std::min(kDenseRows, tokens - first);
    const std::size_t offset = first * kPromptEncoderHiddenSize;
    if (!gemm->Run(gate_weight, activations->norm.As<std::uint16_t>() + offset,
                   activations->gate.As<std::uint16_t>(), rows,
                   kPromptEncoderIntermediateSize, kPromptEncoderHiddenSize,
                   stream, error) ||
        !gemm->Run(up_weight, activations->norm.As<std::uint16_t>() + offset,
                   activations->up.As<std::uint16_t>(), rows,
                   kPromptEncoderIntermediateSize, kPromptEncoderHiddenSize,
                   stream, error)) {
      return false;
    }
    ops::LaunchSwiGlu(activations->gate.As<std::uint16_t>(),
                      activations->up.As<std::uint16_t>(),
                      activations->gate.As<std::uint16_t>(),
                      rows * kPromptEncoderIntermediateSize, stream);
    if (!gemm->Run(down_weight, activations->gate.As<std::uint16_t>(),
                   activations->projection.As<std::uint16_t>() + offset, rows,
                   kPromptEncoderHiddenSize, kPromptEncoderIntermediateSize,
                   stream, error)) {
      return false;
    }
  }
  ops::LaunchAdd(activations->hidden.As<std::uint16_t>(),
                 activations->projection.As<std::uint16_t>(),
                 activations->hidden.As<std::uint16_t>(),
                 tokens * kPromptEncoderHiddenSize, stream);
  const hipError_t launch_status = hipGetLastError();
  if (launch_status != hipSuccess) {
    SetError(error, HipError("H3 prompt encoder kernel launch", launch_status));
    return false;
  }
  (void)hipEventRecord(slot->stop_event, stream);
  slot->telemetry.submit_ms = Milliseconds(submit_begin, Clock::now());
  slot->telemetry.dispatches = 17;
  return true;
}

// Waits for a submitted layer and records it.
bool CompleteLayer(LayerSlot* slot, PromptEncoderTelemetry* telemetry,
                   std::string* error) {
  const hipError_t wait_status = hipEventSynchronize(slot->stop_event);
  if (wait_status != hipSuccess) {
    SetError(error, HipError("H3 prompt encoder layer wait", wait_status));
    return false;
  }
  float elapsed_ms = 0.0F;
  if (hipEventElapsedTime(&elapsed_ms, slot->start_event, slot->stop_event) !=
      hipSuccess) {
    SetError(error, "cannot read H3 prompt encoder GPU timing");
    return false;
  }
  slot->telemetry.gpu_ms = elapsed_ms;
  telemetry->total_dispatches += slot->telemetry.dispatches;
  telemetry->layers.push_back(slot->telemetry);
  return true;
}

}  // namespace

namespace {

// Device-side bundle of FL2VA vision data for one multimodal prompt
// (issue #177). All pointers are device memory owned by the caller of
// EncodePromptCore for the duration of the call.
struct PromptVisionData {
  std::uint32_t row_count{0};
  const std::uint32_t* rows_device{nullptr};        // [row_count] image rows
  const std::uint16_t* embeddings_device{nullptr};  // [row_count][width]
  const std::uint16_t* deepstack_device{nullptr};   // 3 x [row_count][width]
  const std::int32_t* positions_device{nullptr};    // [sequence][3] (t,h,w)
};

bool EncodePromptCore(const ModelInventory& inventory,
                      std::span<const std::uint32_t> token_ids,
                      const PromptEncoderOptions& options,
                      const PromptVisionData* vision,
                      const CancellationToken* cancellation,
                      PromptEmbedding* output,
                      PromptEncoderTelemetry* telemetry, std::string* error);

}  // namespace

bool EncodePromptLayer50(const ModelInventory& inventory,
                         std::span<const std::uint32_t> token_ids,
                         const PromptEncoderOptions& options,
                         const CancellationToken* cancellation,
                         PromptEmbedding* output,
                         PromptEncoderTelemetry* telemetry,
                         std::string* error) {
  if (options.vision_inputs || options.deepstack_inputs) {
    SetError(error,
             "MiniMax H3 initial prompt encoder is text-only; vision and "
             "deepstack inputs are rejected");
    return false;
  }
  return EncodePromptCore(inventory, token_ids, options, nullptr, cancellation,
                          output, telemetry, error);
}

namespace {

bool EncodePromptCore(const ModelInventory& inventory,
                      std::span<const std::uint32_t> token_ids,
                      const PromptEncoderOptions& options,
                      const PromptVisionData* vision,
                      const CancellationToken* cancellation,
                      PromptEmbedding* output,
                      PromptEncoderTelemetry* telemetry, std::string* error) {
  if (output != nullptr) {
    *output = {};
  }
  if (telemetry != nullptr) {
    *telemetry = {};
  }
  if (token_ids.size() > kPromptEncoderMaximumTokens) {
    SetError(error, "MiniMax H3 prompt exceeds " +
                        std::to_string(kPromptEncoderMaximumTokens) +
                        " tokens");
    return false;
  }
  if (output == nullptr || telemetry == nullptr || token_ids.empty() ||
      options.layer_count == 0 || options.layer_count > kPromptEncoderLayers) {
    SetError(error, "invalid MiniMax H3 prompt encoder arguments");
    return false;
  }
  for (const std::uint32_t token : token_ids) {
    if (token >= kPromptEncoderVocabularySize) {
      SetError(error, "MiniMax H3 prompt token is outside the vocabulary");
      return false;
    }
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 prompt encoder cancelled");
    return false;
  }
  auto phase_lease = PromptPhaseLease::Acquire(error);
  if (!phase_lease.has_value()) {
    return false;
  }

  int device = 0;
  if (!ValidateTarget(&device, error)) {
    return false;
  }
  std::vector<std::uint16_t> embeddings;
  const TensorDescriptor* embedding_descriptor = RequireTensor(
      inventory, "model.language_model.embed_tokens.weight",
      {kPromptEncoderVocabularySize, kPromptEncoderHiddenSize}, error);
  if (embedding_descriptor == nullptr ||
      !ReadEmbeddingRows(inventory, *embedding_descriptor, token_ids,
                         &embeddings, error)) {
    return false;
  }
  Activations activations;
  // One layer runs while the next one loads.
  std::array<LayerSlot, 2> slots;
  const auto loader = WeightLoader::Create(inventory, error);
  if (loader == nullptr) {
    return false;
  }
  const WeightLoader::Drain drain(*loader);
  auto load_begin = Clock::now();
  for (std::size_t layer = 0;
       layer < std::min(slots.size(), options.layer_count); ++layer) {
    if (!LoadLayer(inventory, layer, *loader, &slots[layer], cancellation,
                   error)) {
      return false;
    }
  }

  struct Stream {
    ~Stream() {
      if (value != nullptr) {
        (void)hipStreamDestroy(value);
      }
    }
    hipStream_t value{nullptr};
  } stream;
  hipError_t status =
      hipStreamCreateWithFlags(&stream.value, hipStreamNonBlocking);
  if (status != hipSuccess) {
    SetError(error, HipError("hipStreamCreateWithFlags", status));
    return false;
  }
  hipStream_t compute_stream = stream.value;
  if (!AllocateActivations(token_ids.size(), &activations, error)) {
    return false;
  }
  telemetry->activation_bytes = activations.Bytes();
  telemetry->embedding_weight_bytes = embeddings.size() * sizeof(std::uint16_t);
  status = hipMemcpy(activations.hidden.data(), embeddings.data(),
                     embeddings.size() * sizeof(std::uint16_t),
                     hipMemcpyHostToDevice);
  if (status != hipSuccess) {
    SetError(error, HipError("hipMemcpy(H3 prompt embeddings)", status));
    return false;
  }
  if (vision == nullptr) {
    ops::LaunchPrepareRope(
        activations.rope_cosine.As<float>(), activations.rope_sine.As<float>(),
        static_cast<std::uint32_t>(token_ids.size()),
        kPromptEncoderHeadDimension, kRopeTheta, compute_stream);
  } else {
    ops::LaunchPrepareRopeMulti(
        activations.rope_cosine.As<float>(), activations.rope_sine.As<float>(),
        vision->positions_device, static_cast<std::uint32_t>(token_ids.size()),
        kPromptEncoderHeadDimension, kRopeTheta, compute_stream);
  }

  if (vision != nullptr && vision->row_count != 0U) {
    ops::LaunchReplaceRows(vision->rows_device, vision->embeddings_device,
                           activations.hidden.As<std::uint16_t>(),
                           vision->row_count, kPromptEncoderHiddenSize,
                           compute_stream);
    if (hipGetLastError() != hipSuccess) {
      SetError(error, "MiniMax H3 prompt encoder vision row splice failed");
      return false;
    }
    status = hipStreamSynchronize(compute_stream);
    if (status != hipSuccess) {
      SetError(error, HipError("H3 vision row splice", status));
      return false;
    }
  }

  Bf16Gemm gemm;
  auto wait_begin = Clock::now();
  for (std::size_t layer = 0; layer < options.layer_count; ++layer) {
    LayerSlot& slot = slots[layer % slots.size()];
    if (!loader->Wait(slot.loaded, error)) {
      return false;
    }
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 prompt encoder cancelled between layers");
      return false;
    }
    const auto loaded = Clock::now();
    slot.telemetry.load_ms = Milliseconds(load_begin, loaded);
    slot.telemetry.prefetch_wait_ms = Milliseconds(wait_begin, loaded);
    load_begin = loaded;
    if (!SubmitLayer(&slot, token_ids.size(), &gemm, &activations,
                     compute_stream, error)) {
      return false;
    }
    if (vision != nullptr && layer < 3U && vision->row_count != 0U) {
      // Qwen3-VL deepstack: tower taps (blocks 8/16/24) add into the hidden
      // state at language layers 0, 1, 2 on the image rows.
      ops::LaunchAddRows(
          vision->rows_device,
          vision->deepstack_device + static_cast<std::size_t>(layer) *
                                         vision->row_count *
                                         kPromptEncoderHiddenSize,
          activations.hidden.As<std::uint16_t>(), vision->row_count,
          kPromptEncoderHiddenSize, compute_stream);
      if (hipGetLastError() != hipSuccess) {
        SetError(error, "MiniMax H3 prompt encoder deepstack add failed");
        return false;
      }
    }
    if (!CompleteLayer(&slot, telemetry, error)) {
      return false;
    }
    wait_begin = Clock::now();
    // The queue still holds the next layer, so the disk never waits.
    const std::size_t next = layer + slots.size();
    if (next < options.layer_count &&
        !LoadLayer(inventory, next, *loader, &slot, cancellation, error)) {
      return false;
    }
  }
  telemetry->peak_device_bytes =
      telemetry->activation_bytes + gemm.workspace_bytes();
  for (const LayerSlot& slot : slots) {
    telemetry->peak_device_bytes += slot.storage.bytes();
  }

  output->tokens = token_ids.size();
  output->width = kPromptEncoderHiddenSize;
  output->values.resize(token_ids.size() * kPromptEncoderHiddenSize);
  status = hipMemcpy(output->values.data(), activations.hidden.data(),
                     output->values.size() * sizeof(std::uint16_t),
                     hipMemcpyDeviceToHost);
  if (status != hipSuccess) {
    *output = {};
    SetError(error, HipError("hipMemcpy(H3 prompt output)", status));
    return false;
  }
  return true;
}

}  // namespace

bool EncodePromptMultimodal(const ModelInventory& inventory,
                            const Tokenizer& tokenizer,
                            std::string_view prompt,
                            std::span<const PromptPiece> pieces,
                            std::span<const KeyframeVision> visions,
                            const CancellationToken* cancellation,
                            PromptEmbedding* output,
                            PromptEncoderTelemetry* telemetry,
                            std::string* error) {
  if (output != nullptr) {
    *output = {};
  }
  if (telemetry != nullptr) {
    *telemetry = {};
  }
  if (output == nullptr || telemetry == nullptr || visions.empty()) {
    SetError(error, "MiniMax H3 multimodal prompt requires pictures");
    return false;
  }
  PromptPresentation presentation;
  if (!BuildPresentation(tokenizer, prompt, pieces, &presentation, error)) {
    return false;
  }
  std::size_t expected_rows = 0;
  for (const KeyframeVision& vision : visions) {
    expected_rows +=
        static_cast<std::size_t>(vision.grid_h / 2) * (vision.grid_w / 2);
  }
  if (expected_rows != presentation.image_rows.size()) {
    SetError(error, "MiniMax H3 pictures do not match their presentation");
    return false;
  }

  // Tower encodes, concatenated in presentation order; deepstack is laid out
  // [tap][row][width] to match the core's per-layer offset.
  std::size_t total_rows = presentation.image_rows.size();
  std::vector<std::uint16_t> all_embeddings;
  all_embeddings.reserve(total_rows * kPromptEncoderHiddenSize);
  std::vector<std::uint16_t> all_deep;
  all_deep.reserve(3U * total_rows * kPromptEncoderHiddenSize);
  std::vector<std::vector<std::uint16_t>> tap_buffers(3);
  std::shared_ptr<const VisionTowerWeights> tower =
      LoadVisionTower(inventory, cancellation, error);
  if (tower == nullptr) {
    return false;
  }
  for (const KeyframeVision& vision : visions) {
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 multimodal prompt cancelled");
      return false;
    }
    std::vector<std::uint16_t> embedded;
    std::vector<std::uint16_t> deep;
    if (!EncodeVision(*tower, vision, cancellation, &embedded, &deep, error)) {
      return false;
    }
    const std::size_t rows =
        static_cast<std::size_t>(vision.grid_h / 2) * (vision.grid_w / 2);
    if (embedded.size() != rows * kPromptEncoderHiddenSize ||
        deep.size() != 3U * rows * kPromptEncoderHiddenSize) {
      SetError(error, "MiniMax H3 vision tower output shape differs");
      return false;
    }
    all_embeddings.insert(all_embeddings.end(), embedded.begin(),
                          embedded.end());
    const std::size_t tap_stride = rows * kPromptEncoderHiddenSize;
    for (std::size_t tap = 0; tap < 3U; ++tap) {
      tap_buffers[tap].insert(tap_buffers[tap].end(),
                              deep.begin() +
                                  static_cast<std::ptrdiff_t>(tap *
                                                              tap_stride),
                              deep.begin() + static_cast<std::ptrdiff_t>(
                                                 (tap + 1U) * tap_stride));
    }
  }
  tower.reset();
  for (const std::vector<std::uint16_t>& tap_buffer : tap_buffers) {
    all_deep.insert(all_deep.end(), tap_buffer.begin(), tap_buffer.end());
  }
  std::vector<std::uint8_t>& tags = presentation.tags;
  std::vector<std::uint32_t>& image_rows = presentation.image_rows;

  // Device staging (synchronous copies on the default stream; freed below).
  auto device_alloc = [](void** slot, std::size_t bytes,
                         std::string* failure) -> bool {
    if (hipMalloc(slot, bytes) != hipSuccess) {
      SetError(failure, "MiniMax H3 multimodal device staging failed");
      return false;
    }
    return true;
  };
  void* rows_device = nullptr;
  void* embeddings_device = nullptr;
  void* deep_device = nullptr;
  void* positions_device = nullptr;
  const auto free_all = [&]() {
    if (rows_device != nullptr) {
      (void)hipFree(rows_device);
    }
    if (embeddings_device != nullptr) {
      (void)hipFree(embeddings_device);
    }
    if (deep_device != nullptr) {
      (void)hipFree(deep_device);
    }
    if (positions_device != nullptr) {
      (void)hipFree(positions_device);
    }
  };
  bool staged =
      device_alloc(&rows_device, image_rows.size() * sizeof(std::uint32_t),
                   error) &&
      device_alloc(&embeddings_device,
                   all_embeddings.size() * sizeof(std::uint16_t), error) &&
      device_alloc(&deep_device, all_deep.size() * sizeof(std::uint16_t),
                   error) &&
      device_alloc(&positions_device,
                   presentation.rope_positions.size() * sizeof(std::int32_t),
                   error);
  if (staged) {
    staged =
        hipMemcpy(rows_device, image_rows.data(),
                  image_rows.size() * sizeof(std::uint32_t),
                  hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(embeddings_device, all_embeddings.data(),
                  all_embeddings.size() * sizeof(std::uint16_t),
                  hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(deep_device, all_deep.data(),
                  all_deep.size() * sizeof(std::uint16_t),
                  hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(positions_device, presentation.rope_positions.data(),
                  presentation.rope_positions.size() * sizeof(std::int32_t),
                  hipMemcpyHostToDevice) == hipSuccess;
    if (!staged) {
      SetError(error, "MiniMax H3 multimodal staging copy failed");
    }
  }
  if (!staged) {
    free_all();
    return false;
  }
  const PromptVisionData data{static_cast<std::uint32_t>(image_rows.size()),
                              static_cast<const std::uint32_t*>(rows_device),
                              static_cast<const std::uint16_t*>(
                                  embeddings_device),
                              static_cast<const std::uint16_t*>(deep_device),
                              static_cast<const std::int32_t*>(
                                  positions_device)};
  const PromptEncoderOptions options{
      .layer_count = kPromptEncoderLayers,
      .vision_inputs = true,
      .deepstack_inputs = true,
  };
  const bool ok = EncodePromptCore(inventory, presentation.ids, options,
                                   &data, cancellation,
                                   output, telemetry, error);
  free_all();
  if (ok) {
    output->tags = std::move(tags);
  }
  return ok;
}

}  // namespace gufo::minimax_h3

#endif
