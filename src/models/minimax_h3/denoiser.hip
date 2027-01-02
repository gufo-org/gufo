#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <gufo/ext/experimental/arch.hpp>
#include <gufo/ext/experimental/rocblas_gemm.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/platform/os_info.hpp>
#include <limits>
#include <memory>
#include <numeric>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "src/models/minimax_h3/attention.hip.hpp"
#include "src/models/minimax_h3/denoiser.hpp"
#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/dit_ops.hip.hpp"
#include "src/models/minimax_h3/h3_lora_fold.hpp"
#include "src/models/minimax_h3/weight_loader.hpp"

namespace gufo::minimax_h3 {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kTimeInputWidth = 256;
constexpr std::size_t kTimeHiddenWidth = 5376;
constexpr std::size_t kTimeOutputWidth = 2688;
constexpr std::size_t kDitModalities = 3;
constexpr std::size_t kFinalModulationSlots = 2;
constexpr std::size_t kBlockModulationWidth =
    kDitModalities * kDitModulationSlots * kDitHiddenSize;
constexpr std::size_t kFinalModulationWidth =
    kFinalModulationSlots * kDitHiddenSize;
constexpr std::size_t kRopeFrequencies = 16;
constexpr rocblas_int kGfx1151RocblasBf16Solution = -1162085109;
// The rows of one batch of blocks, about 0.15 s of work on gfx1151. A block
// with more rows is a batch of its own.
constexpr std::size_t kRowsPerBatch = 8192;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

std::string HipError(std::string_view operation, hipError_t status) {
  return std::string(operation) + ": " + hipGetErrorString(status);
}

std::uint16_t ToBf16(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>(bits >> 16U);
}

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
             "MiniMax H3 denoising supports only integrated RDNA 3/3.5 APUs "
             "(gfx1151 Strix Halo, gfx1150 Strix Point, gfx1103 "
             "Phoenix/Hawk Point); detected " +
                 std::string(properties.gcnArchName));
    return false;
  }
  return true;
}

using Faults = platform::PageFaults;
Faults ReadFaults() {
  return platform::ReadPageFaults();
}

std::uint64_t ReadSwapBytes() {
  std::ifstream status("/proc/self/status");
  std::string key;
  std::uint64_t kib = 0;
  std::string unit;
  while (status >> key) {
    if (key == "VmSwap:") {
      status >> kib >> unit;
      return kib * 1024ULL;
    }
    status.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  }
  return 0;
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
      SetError(error, HipError("hipMalloc MiniMax H3 denoiser", status));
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

  template<typename T>
  [[nodiscard]] T* As() noexcept {
    return static_cast<T*>(data_);
  }
  template<typename T>
  [[nodiscard]] const T* As() const noexcept {
    return static_cast<const T*>(data_);
  }
  [[nodiscard]] void* data() noexcept { return data_; }
  [[nodiscard]] const void* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

private:
  void* data_{nullptr};
  std::size_t bytes_{0};
};

bool HasShape(const TensorDescriptor& descriptor, DType dtype,
              std::initializer_list<std::uint64_t> shape) {
  return descriptor.dtype == dtype &&
         descriptor.shape ==
             std::vector<std::uint64_t>(shape.begin(), shape.end());
}

const TensorDescriptor* RequireTensor(
    const ModelInventory& inventory, std::string_view name, DType dtype,
    std::initializer_list<std::uint64_t> shape, std::string* error) {
  const TensorDescriptor* descriptor = inventory.FindTensor(name);
  if (descriptor == nullptr) {
    SetError(error,
             "MiniMax H3 denoiser tensor is missing: " + std::string(name));
    return nullptr;
  }
  if (!HasShape(*descriptor, dtype, shape)) {
    SetError(error, "MiniMax H3 denoiser tensor contract differs: " +
                        std::string(name));
    return nullptr;
  }
  return descriptor;
}

bool ReadTensorHost(const ModelInventory& inventory,
                    const TensorDescriptor& descriptor, void* output,
                    std::size_t bytes, std::string* error) {
  if (bytes != descriptor.payload_bytes) {
    SetError(error, "invalid MiniMax H3 host tensor read size");
    return false;
  }
  const std::filesystem::path path = inventory.model_root() / descriptor.shard;
  std::string open_error;
  const platform::PlatformFile file = platform::OpenReadFile(path, &open_error);
  if (!platform::FileValid(file)) {
    SetError(error, "cannot open MiniMax H3 shard " + path.string() + ": " +
                        open_error);
    return false;
  }
  std::size_t completed = 0;
  while (completed < bytes) {
    const std::size_t result = platform::ReadFileAt(
        file, static_cast<std::byte*>(output) + completed, bytes - completed,
        descriptor.file_offset + completed);
    if (result == 0) {
      platform::CloseFile(file);
      SetError(error,
               "short host read loading MiniMax H3 tensor " + descriptor.name);
      return false;
    }
    completed += static_cast<std::size_t>(result);
  }
  platform::CloseFile(file);
  return true;
}

bool CheckLaunch(std::string_view operation, std::string* error) {
  const hipError_t status = hipPeekAtLastError();
  if (status == hipSuccess) {
    return true;
  }
  SetError(error, HipError(operation, status));
  return false;
}

class Bf16Gemm {
private:
  struct Plan {
    std::size_t batch{0};
    std::size_t rows{0};
    std::size_t columns{0};
    bool selected{false};
  };

public:
  Bf16Gemm() {
    if (rocblas_create_handle(&handle_) != rocblas_status_success) {
      handle_ = nullptr;
      return;
    }
    (void)rocblas_set_atomics_mode(handle_, rocblas_atomics_not_allowed);
    plans_.reserve(8);
  }
  ~Bf16Gemm() { Reset(); }
  void Reset() noexcept {
    if (handle_ != nullptr) {
      (void)rocblas_destroy_handle(handle_);
      handle_ = nullptr;
    }
    plans_.clear();
  }
  Bf16Gemm(const Bf16Gemm&) = delete;
  Bf16Gemm& operator=(const Bf16Gemm&) = delete;

  bool Select(const std::uint16_t* weight, const std::uint16_t* input,
              std::uint16_t* output, DeviceBuffer* reference,
              DeviceBuffer* first_mismatch, std::size_t batch, std::size_t rows,
              std::size_t columns, hipStream_t stream, std::string* error) {
    if (!Prepare(batch, rows, columns, error) ||
        !reference->Allocate(batch * rows * sizeof(std::uint16_t), error) ||
        !first_mismatch->Allocate(sizeof(unsigned long long), error) ||
        rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "cannot prepare MiniMax H3 deterministic BF16 GEMM");
      return false;
    }
    if (Execute(weight, input, output, batch, rows, columns) !=
        rocblas_status_success) {
      // Solution indices belong to a rocBLAS database, not to a matrix
      // shape. Validate the current library's default when that database
      // no longer contains the pinned index (as the DiT GEMM does).
      solution_index_ = 0;
      if (Execute(weight, input, output, batch, rows, columns) !=
          rocblas_status_success) {
        SetError(error,
                 "pinned gfx1151 MiniMax H3 BF16 GEMM solution is unavailable");
        return false;
      }
    }
    hipError_t status =
        hipMemcpyAsync(reference->data(), output, reference->bytes(),
                       hipMemcpyDeviceToDevice, stream);
    if (status == hipSuccess && Execute(weight, input, output, batch, rows,
                                        columns) != rocblas_status_success) {
      status = hipErrorUnknown;
    }
    if (status == hipSuccess) {
      status = hipMemsetAsync(first_mismatch->data(), 0xFF,
                              first_mismatch->bytes(), stream);
    }
    if (status == hipSuccess) {
      dit_ops::LaunchFirstMismatch(
          reference->As<std::uint16_t>(), output, batch * rows,
          first_mismatch->As<unsigned long long>(), stream);
      status = hipPeekAtLastError();
    }
    unsigned long long mismatch = 0;
    if (status == hipSuccess) {
      status = hipMemcpyAsync(&mismatch, first_mismatch->data(),
                              sizeof(mismatch), hipMemcpyDeviceToHost, stream);
    }
    if (status == hipSuccess) {
      status = hipStreamSynchronize(stream);
    }
    reference->Reset();
    first_mismatch->Reset();
    if (status != hipSuccess) {
      SetError(error, HipError("validate MiniMax H3 BF16 GEMM", status));
      return false;
    }
    if (mismatch != std::numeric_limits<unsigned long long>::max()) {
      SetError(error, "MiniMax H3 BF16 GEMM is not byte deterministic");
      return false;
    }
    Find(batch, rows, columns)->selected = true;
    return true;
  }

  bool Run(const std::uint16_t* weight, const std::uint16_t* input,
           std::uint16_t* output, std::size_t batch, std::size_t rows,
           std::size_t columns, hipStream_t stream, std::string* error) {
    Plan* plan = Find(batch, rows, columns);
    if (plan == nullptr || !plan->selected ||
        rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "MiniMax H3 BF16 GEMM plan is not selected");
      return false;
    }
    const rocblas_status status =
        Execute(weight, input, output, batch, rows, columns);
    if (status != rocblas_status_success) {
      SetError(error, "MiniMax H3 BF16 GEMM dispatch failed: " +
                          std::to_string(static_cast<int>(status)));
      return false;
    }
    return true;
  }

private:
  bool Prepare(std::size_t batch, std::size_t rows, std::size_t columns,
               std::string* error) {
    if (handle_ == nullptr || batch == 0 || rows == 0 || columns == 0 ||
        batch >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        rows >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        columns >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max())) {
      SetError(error, "invalid MiniMax H3 BF16 GEMM dimensions");
      return false;
    }
    if (Find(batch, rows, columns) == nullptr) {
      plans_.push_back({batch, rows, columns, false});
    }
    return true;
  }

  Plan* Find(std::size_t batch, std::size_t rows, std::size_t columns) {
    for (Plan& plan : plans_) {
      if (plan.batch == batch && plan.rows == rows && plan.columns == columns) {
        return &plan;
      }
    }
    return nullptr;
  }

  rocblas_status Execute(const std::uint16_t* weight,
                         const std::uint16_t* input, std::uint16_t* output,
                         std::size_t batch, std::size_t rows,
                         std::size_t columns) const {
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    return rocblas_gemm_ex(
        handle_, rocblas_operation_transpose, rocblas_operation_none,
        static_cast<rocblas_int>(rows), static_cast<rocblas_int>(batch),
        static_cast<rocblas_int>(columns), &alpha, weight,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(columns), input,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(columns), &beta,
        output, rocblas_datatype_bf16_r, static_cast<rocblas_int>(rows), output,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(rows),
        rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index,
        solution_index_, 0);
  }

  rocblas_handle handle_{nullptr};
  std::vector<Plan> plans_;
  rocblas_int solution_index_{kGfx1151RocblasBf16Solution};
};

class F32Gemm {
public:
  F32Gemm() {
    if (rocblas_create_handle(&handle_) != rocblas_status_success) {
      handle_ = nullptr;
      return;
    }
    (void)rocblas_set_atomics_mode(handle_, rocblas_atomics_not_allowed);
  }
  ~F32Gemm() {
    if (handle_ != nullptr) {
      (void)rocblas_destroy_handle(handle_);
    }
  }
  F32Gemm(const F32Gemm&) = delete;
  F32Gemm& operator=(const F32Gemm&) = delete;

  [[nodiscard]] std::size_t workspace_bytes() const noexcept {
    std::size_t bytes = 0;
    if (handle_ != nullptr)
      (void)rocblas_get_device_memory_size(handle_, &bytes);
    return bytes;
  }

  bool Run(const float* weight, const float* input, float* output,
           std::size_t batch, std::size_t rows, std::size_t columns,
           hipStream_t stream, std::string* error) {
    if (handle_ == nullptr || batch == 0 || rows == 0 || columns == 0 ||
        batch >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        rows >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        columns >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "invalid MiniMax H3 F32 projection GEMM");
      return false;
    }
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    const rocblas_status status = rocblas_gemm_ex(
        handle_, rocblas_operation_transpose, rocblas_operation_none,
        static_cast<rocblas_int>(rows), static_cast<rocblas_int>(batch),
        static_cast<rocblas_int>(columns), &alpha, weight,
        rocblas_datatype_f32_r, static_cast<rocblas_int>(columns), input,
        rocblas_datatype_f32_r, static_cast<rocblas_int>(columns), &beta,
        gufo::hip::BetaZeroGemmC(output, rows, batch), rocblas_datatype_f32_r,
        static_cast<rocblas_int>(rows), output, rocblas_datatype_f32_r,
        static_cast<rocblas_int>(rows), rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0);
    if (status != rocblas_status_success) {
      SetError(error, "MiniMax H3 F32 projection GEMM failed: " +
                          std::to_string(static_cast<int>(status)));
      return false;
    }
    return true;
  }

private:
  rocblas_handle handle_{nullptr};
};

struct RefinerWeights {
  DeviceBuffer norm1;
  DeviceBuffer norm2;
  DeviceBuffer qkv;
  DeviceBuffer query_norm;
  DeviceBuffer key_norm;
  DeviceBuffer output;
  DeviceBuffer fc1;
  DeviceBuffer fc2;
};

bool IsFinite(std::span<const float> values, std::string_view name,
              std::string* first_non_finite) {
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (!std::isfinite(values[index])) {
      *first_non_finite = std::string(name) + "[" + std::to_string(index) + "]";
      return false;
    }
  }
  return true;
}

}  // namespace

struct DenoiserModulations {
  // The timestep of every modulation row.
  std::vector<float> times;
  // One buffer per block, then the final layer's.
  std::array<DeviceBuffer, kDitBlocks + 1U> projections;
  std::vector<std::uint16_t> block0;
  // Filled when a session first skips blocks.
  std::vector<double> gate_scores;

  [[nodiscard]] std::uint64_t bytes() const {
    std::uint64_t total = 0;
    for (const DeviceBuffer& projection : projections) {
      total += projection.bytes();
    }
    return total;
  }
};

struct DenoiserSession::Impl {
  const ModelInventory* inventory{nullptr};
  GenerationGeometry geometry;
  PackedLayout layout;
  SigmaSchedule schedule;
  TimeRowSchedule time_rows;
  std::vector<EulerStepPlan> euler_plan;
  std::vector<std::uint8_t> text_tags;
  std::vector<std::vector<std::uint32_t>> row_maps;
  std::vector<std::uint16_t> refined_text_host;
  std::shared_ptr<DenoiserModulations> modulations;
  std::vector<float> video_rows_host;
  std::vector<float> audio_rows_host;
  std::vector<std::unique_ptr<DitBlockSession>> blocks;
  std::vector<double> forward_history;

  int device{0};
  hipStream_t stream{nullptr};
  // The ends of the last two batches of blocks; see BoundQueuedBlocks.
  std::array<hipEvent_t, 2> batch_done{};
  Bf16Gemm gemm;
  F32Gemm projection_gemm;

  DeviceBuffer video_patch_weight;
  DeviceBuffer video_patch_bias;
  DeviceBuffer audio_patch_weight;
  DeviceBuffer audio_patch_bias;
  DeviceBuffer final_norm_weight;
  DeviceBuffer final_video_weight;
  DeviceBuffer final_video_bias;
  DeviceBuffer final_audio_weight;
  DeviceBuffer final_audio_bias;

  DeviceBuffer video_sample;
  DeviceBuffer audio_sample;
  DeviceBuffer projection_scratch_f32;
  // The refined text and the projected conditions, equal in every step.
  DeviceBuffer prefix;
  DeviceBuffer hidden_device;
  DeviceBuffer block_row_maps;
  DeviceBuffer video_velocity_f32;
  DeviceBuffer audio_velocity_f32;
  DeviceBuffer previous_video_velocity_f32;
  DeviceBuffer previous_audio_velocity_f32;

  DenoiserTelemetry base_telemetry;
  int active_blocks{static_cast<int>(kDitBlocks)};
  int reuse_interval{1};
  bool row_parallel_attention{true};
  // The prompt has references.
  bool referenced{false};
  // Kept until all weights are loaded.
  std::unique_ptr<LoraFold> lora_fold;
  // Declared last: its readers stop before the weights are freed.
  std::unique_ptr<WeightLoader> loader;

  ~Impl() {
    for (hipEvent_t event : batch_done) {
      if (event != nullptr) {
        (void)hipEventDestroy(event);
      }
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  bool CopyAsync(void* target, const void* source, std::size_t bytes,
                 hipMemcpyKind kind, std::string_view label,
                 std::string* error) {
    const hipError_t status =
        hipMemcpyAsync(target, source, bytes, kind, stream);
    if (status != hipSuccess) {
      SetError(error, HipError(label, status));
      return false;
    }
    return true;
  }

  // Allocates and queues one tensor; loader->Finish makes it readable.
  bool Load(std::string_view name, DType dtype,
            std::initializer_list<std::uint64_t> shape, DeviceBuffer* output,
            const CancellationToken* cancellation, std::string* error) {
    const TensorDescriptor* descriptor =
        RequireTensor(*inventory, name, dtype, shape, error);
    if (descriptor == nullptr ||
        !output->Allocate(static_cast<std::size_t>(descriptor->payload_bytes),
                          error) ||
        !loader->Load(*descriptor, output->data(), cancellation, error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes += descriptor->payload_bytes;
    return true;
  }

  bool LoadRefinerBlock(std::size_t block, RefinerWeights* weights,
                        const CancellationToken* cancellation,
                        std::string* error) {
    const std::string prefix =
        "token_refiner.blocks." + std::to_string(block) + ".";
    const auto load = [&](std::string_view name,
                          std::initializer_list<std::uint64_t> shape,
                          DeviceBuffer* output) {
      return Load(prefix + std::string(name), DType::kBFloat16, shape, output,
                  cancellation, error);
    };
    return load("norm1.weight", {kDitHiddenSize}, &weights->norm1) &&
           load("norm2.weight", {kDitHiddenSize}, &weights->norm2) &&
           load("attn.qkv_proj.weight",
                {kDitAttentionWidth * 3U, kDitHiddenSize}, &weights->qkv) &&
           load("attn.q_norm.weight", {kDitHeadDimension},
                &weights->query_norm) &&
           load("attn.k_norm.weight", {kDitHeadDimension},
                &weights->key_norm) &&
           load("attn.out_proj.weight", {kDitHiddenSize, kDitAttentionWidth},
                &weights->output) &&
           load("mlp.fc1.weight", {kDitFeedForwardSize * 2U, kDitHiddenSize},
                &weights->fc1) &&
           load("mlp.fc2.weight", {kDitHiddenSize, kDitFeedForwardSize},
                &weights->fc2);
  }

  bool FoldRefinerBlock(std::size_t block, RefinerWeights* weights,
                        std::string* error) {
    const std::string prefix =
        "token_refiner.blocks." + std::to_string(block) + ".";
    const auto apply = [&](const char* name, DeviceBuffer& weight) {
      return lora_fold->Apply(prefix + name, weight.As<std::uint16_t>(), error);
    };
    return apply("attn.qkv_proj.weight", weights->qkv) &&
           apply("attn.out_proj.weight", weights->output) &&
           apply("mlp.fc1.weight", weights->fc1) &&
           apply("mlp.fc2.weight", weights->fc2);
  }

  bool RefineText(std::span<const std::uint16_t> conditioning,
                  const CancellationToken* cancellation, std::string* error) {
    const auto begin = Clock::now();
    const std::size_t rows = layout.text_rows;
    const std::size_t hidden_elements = rows * kDitHiddenSize;
    const std::size_t attention_elements = rows * kDitAttentionWidth;
    const std::size_t qkv_elements = attention_elements * 3U;
    const std::size_t fc1_elements = rows * kDitFeedForwardSize * 2U;
    const std::size_t activated_elements = rows * kDitFeedForwardSize;
    // The kernel for prompts without references scores a row in shared memory.
    // It keeps their output, but is slow for long prompts and ends at 16,384
    // rows.
    constexpr std::size_t kSharedAttentionRows = 4'096;
    const bool native_attention = referenced || rows > kSharedAttentionRows;

    DeviceBuffer source;
    DeviceBuffer hidden;
    DeviceBuffer norm;
    DeviceBuffer qkv;
    DeviceBuffer query;
    DeviceBuffer key;
    DeviceBuffer value;
    DeviceBuffer heads;
    DeviceBuffer attention_scratch;
    DeviceBuffer branch;
    DeviceBuffer fc1;
    DeviceBuffer activated;
    DeviceBuffer condition_weight_device;
    DeviceBuffer condition_bias_device;
    DeviceBuffer final_norm_device;
    std::array<RefinerWeights, 2> refiner;
    DeviceBuffer reference;
    DeviceBuffer mismatch;
    const WeightLoader::Drain drain(*loader);
    const auto bf16 = [](std::size_t elements) {
      return elements * sizeof(std::uint16_t);
    };
    if (!source.Allocate(conditioning.size_bytes(), error) ||
        !hidden.Allocate(bf16(hidden_elements), error) ||
        !norm.Allocate(bf16(hidden_elements), error) ||
        !qkv.Allocate(bf16(qkv_elements), error) ||
        !query.Allocate(bf16(attention_elements), error) ||
        !key.Allocate(bf16(attention_elements), error) ||
        !value.Allocate(bf16(attention_elements), error) ||
        !heads.Allocate(bf16(attention_elements), error) ||
        (native_attention &&
         !attention_scratch.Allocate(bf16(dit_ops::RefinerAttentionScratch(
                                         static_cast<std::uint32_t>(rows))),
                                     error)) ||
        !branch.Allocate(bf16(hidden_elements), error) ||
        !fc1.Allocate(bf16(fc1_elements), error) ||
        !activated.Allocate(bf16(activated_elements), error) ||
        !Load("condition_proj.weight", DType::kBFloat16,
              {kDitHiddenSize, kH3TextConditionWidth}, &condition_weight_device,
              cancellation, error) ||
        !Load("condition_proj.bias", DType::kBFloat16, {kDitHiddenSize},
              &condition_bias_device, cancellation, error) ||
        !Load("token_refiner.final_norm.weight", DType::kBFloat16,
              {kDitHiddenSize}, &final_norm_device, cancellation, error) ||
        !LoadRefinerBlock(0, &refiner[0], cancellation, error) ||
        !LoadRefinerBlock(1, &refiner[1], cancellation, error) ||
        !loader->Finish(error) ||
        (lora_fold != nullptr && (!FoldRefinerBlock(0, &refiner[0], error) ||
                                  !FoldRefinerBlock(1, &refiner[1], error))) ||
        !CopyAsync(source.data(), conditioning.data(),
                   conditioning.size_bytes(), hipMemcpyHostToDevice,
                   "copy H3 text conditioning", error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes +=
        source.bytes() + hidden.bytes() + norm.bytes() + qkv.bytes() +
        query.bytes() + key.bytes() + value.bytes() + heads.bytes() +
        attention_scratch.bytes() + branch.bytes() + fc1.bytes() +
        activated.bytes();

    dit_ops::LaunchFillBf16Pattern(hidden.As<std::uint16_t>(), hidden_elements,
                                   0x170001U, stream);
    if (!CheckLaunch("fill H3 text refiner", error) ||
        !gemm.Select(condition_weight_device.As<std::uint16_t>(),
                     source.As<std::uint16_t>(), hidden.As<std::uint16_t>(),
                     &reference, &mismatch, rows, kDitHiddenSize,
                     kH3TextConditionWidth, stream, error)) {
      return false;
    }
    dit_ops::LaunchAddBiasBf16(
        hidden.As<std::uint16_t>(), condition_bias_device.As<std::uint16_t>(),
        static_cast<std::uint32_t>(rows), kDitHiddenSize, stream);
    if (!CheckLaunch("H3 condition projection bias", error)) {
      return false;
    }

    for (std::size_t block = 0; block < refiner.size(); ++block) {
      const RefinerWeights& weights = refiner[block];
      dit_ops::LaunchRmsNorm(
          hidden.As<std::uint16_t>(), weights.norm1.As<std::uint16_t>(),
          norm.As<std::uint16_t>(), static_cast<std::uint32_t>(rows),
          kDitHiddenSize, kDitNormEpsilon, stream);
      if (!CheckLaunch("H3 refiner attention norm", error)) {
        return false;
      }
      if (block == 0) {
        if (!gemm.Select(weights.qkv.As<std::uint16_t>(),
                         norm.As<std::uint16_t>(), qkv.As<std::uint16_t>(),
                         &reference, &mismatch, rows, kDitAttentionWidth * 3U,
                         kDitHiddenSize, stream, error)) {
          return false;
        }
      } else if (!gemm.Run(weights.qkv.As<std::uint16_t>(),
                           norm.As<std::uint16_t>(), qkv.As<std::uint16_t>(),
                           rows, kDitAttentionWidth * 3U, kDitHiddenSize,
                           stream, error)) {
        return false;
      }
      dit_ops::LaunchGroupedQkvNormRope(
          qkv.As<std::uint16_t>(), weights.query_norm.As<std::uint16_t>(),
          weights.key_norm.As<std::uint16_t>(), nullptr, nullptr,
          query.As<std::uint16_t>(), key.As<std::uint16_t>(),
          value.As<std::uint16_t>(), static_cast<std::uint32_t>(rows),
          kDitAttentionHeads, kDitHeadDimension, 0, kDitNormEpsilon, stream);
      if (native_attention) {
        dit_ops::LaunchRefinerWmmaAttention(
            query.As<std::uint16_t>(), key.As<std::uint16_t>(),
            value.As<std::uint16_t>(), heads.As<std::uint16_t>(),
            attention_scratch.As<std::uint16_t>(),
            static_cast<std::uint32_t>(rows), stream);
      } else {
        dit_ops::LaunchFullAttention(
            query.As<std::uint16_t>(), key.As<std::uint16_t>(),
            value.As<std::uint16_t>(), heads.As<std::uint16_t>(),
            static_cast<std::uint32_t>(rows), kDitAttentionHeads,
            kDitHeadDimension,
            1.0F / std::sqrt(static_cast<float>(kDitHeadDimension)), stream,
            row_parallel_attention);
      }
      if (!CheckLaunch("H3 text refiner attention", error)) {
        return false;
      }
      if (block == 0) {
        if (!gemm.Select(weights.output.As<std::uint16_t>(),
                         heads.As<std::uint16_t>(), branch.As<std::uint16_t>(),
                         &reference, &mismatch, rows, kDitHiddenSize,
                         kDitAttentionWidth, stream, error)) {
          return false;
        }
      } else if (!gemm.Run(weights.output.As<std::uint16_t>(),
                           heads.As<std::uint16_t>(),
                           branch.As<std::uint16_t>(), rows, kDitHiddenSize,
                           kDitAttentionWidth, stream, error)) {
        return false;
      }
      dit_ops::LaunchAddSubtract(
          hidden.As<std::uint16_t>(), branch.As<std::uint16_t>(),
          hidden.As<std::uint16_t>(), hidden_elements, false, stream);
      dit_ops::LaunchRmsNorm(
          hidden.As<std::uint16_t>(), weights.norm2.As<std::uint16_t>(),
          norm.As<std::uint16_t>(), static_cast<std::uint32_t>(rows),
          kDitHiddenSize, kDitNormEpsilon, stream);
      if (!CheckLaunch("H3 refiner residual/norm", error)) {
        return false;
      }
      if (block == 0) {
        if (!gemm.Select(weights.fc1.As<std::uint16_t>(),
                         norm.As<std::uint16_t>(), fc1.As<std::uint16_t>(),
                         &reference, &mismatch, rows, kDitFeedForwardSize * 2U,
                         kDitHiddenSize, stream, error)) {
          return false;
        }
      } else if (!gemm.Run(weights.fc1.As<std::uint16_t>(),
                           norm.As<std::uint16_t>(), fc1.As<std::uint16_t>(),
                           rows, kDitFeedForwardSize * 2U, kDitHiddenSize,
                           stream, error)) {
        return false;
      }
      dit_ops::LaunchSwiGlu(
          fc1.As<std::uint16_t>(), activated.As<std::uint16_t>(),
          static_cast<std::uint32_t>(rows), kDitFeedForwardSize, stream);
      if (!CheckLaunch("H3 refiner SwiGLU", error)) {
        return false;
      }
      if (block == 0) {
        if (!gemm.Select(
                weights.fc2.As<std::uint16_t>(), activated.As<std::uint16_t>(),
                branch.As<std::uint16_t>(), &reference, &mismatch, rows,
                kDitHiddenSize, kDitFeedForwardSize, stream, error)) {
          return false;
        }
      } else if (!gemm.Run(weights.fc2.As<std::uint16_t>(),
                           activated.As<std::uint16_t>(),
                           branch.As<std::uint16_t>(), rows, kDitHiddenSize,
                           kDitFeedForwardSize, stream, error)) {
        return false;
      }
      dit_ops::LaunchAddSubtract(
          hidden.As<std::uint16_t>(), branch.As<std::uint16_t>(),
          hidden.As<std::uint16_t>(), hidden_elements, false, stream);
      if (!CheckLaunch("H3 refiner MLP residual", error)) {
        return false;
      }
    }
    dit_ops::LaunchRmsNorm(
        hidden.As<std::uint16_t>(), final_norm_device.As<std::uint16_t>(),
        hidden.As<std::uint16_t>(), static_cast<std::uint32_t>(rows),
        kDitHiddenSize, kDitNormEpsilon, stream);
    if (!CheckLaunch("H3 refiner final norm", error)) {
      return false;
    }
    refined_text_host.resize(hidden_elements);
    if (!CopyAsync(refined_text_host.data(), hidden.data(),
                   refined_text_host.size() * sizeof(std::uint16_t),
                   hipMemcpyDeviceToHost, "read H3 refined text", error) ||
        hipStreamSynchronize(stream) != hipSuccess) {
      if (error != nullptr && error->empty()) {
        *error = "cannot synchronize MiniMax H3 text refinement";
      }
      return false;
    }
    base_telemetry.text_refiner_ms = Milliseconds(begin, Clock::now());
    return true;
  }

  bool BuildText(DenoiserReuse* reuse, std::span<const std::uint16_t> layer50,
                 const CancellationToken* cancellation, std::string* error) {
    if (reuse->row_parallel_attention != row_parallel_attention ||
        !std::ranges::equal(reuse->layer50, layer50)) {
      if (!RefineText(layer50, cancellation, error)) {
        return false;
      }
      reuse->row_parallel_attention = row_parallel_attention;
      reuse->layer50.assign(layer50.begin(), layer50.end());
      reuse->refined_text = refined_text_host;
    }
    refined_text_host = reuse->refined_text;
    return true;
  }

  bool BuildRope(std::vector<std::uint16_t>* cosine,
                 std::vector<std::uint16_t>* sine, std::string* error) {
    const TensorDescriptor* descriptor =
        RequireTensor(*inventory, "rope.inv_freq", DType::kFloat32,
                      {kRopeFrequencies}, error);
    if (descriptor == nullptr) {
      return false;
    }
    std::array<float, kRopeFrequencies> inverse{};
    if (!ReadTensorHost(*inventory, *descriptor, inverse.data(),
                        sizeof(inverse), error)) {
      return false;
    }
    cosine->resize(layout.rows() * kDitRopeHalf);
    sine->resize(layout.rows() * kDitRopeHalf);
    for (std::size_t row = 0; row < layout.rows(); ++row) {
      const std::array<double, 3> axes = {layout.positions[row].temporal,
                                          layout.positions[row].height,
                                          layout.positions[row].width};
      for (std::size_t axis = 0; axis < axes.size(); ++axis) {
        for (std::size_t frequency = 0; frequency < kRopeFrequencies;
             ++frequency) {
          const std::size_t index =
              row * kDitRopeHalf + axis * kRopeFrequencies + frequency;
          const float angle =
              static_cast<float>(axes[axis]) * inverse[frequency];
          (*cosine)[index] = ToBf16(std::cos(angle));
          (*sine)[index] = ToBf16(std::sin(angle));
        }
      }
    }
    return true;
  }

  bool BuildTimeEmbedding(std::span<const float> times, DeviceBuffer* output,
                          const CancellationToken* cancellation,
                          std::string* error) {
    std::vector<float> features(time_rows.time_rows * kTimeInputWidth);
    for (std::size_t row = 0; row < time_rows.time_rows; ++row) {
      for (std::size_t index = 0; index < kTimeInputWidth / 2U; ++index) {
        const float frequency =
            std::exp(-std::log(10000.0F) * static_cast<float>(index) /
                     static_cast<float>(kTimeInputWidth / 2U));
        const float angle = times[row] * frequency;
        features[row * kTimeInputWidth + index] = std::cos(angle);
        features[row * kTimeInputWidth + kTimeInputWidth / 2U + index] =
            std::sin(angle);
      }
    }
    DeviceBuffer input;
    DeviceBuffer hidden;
    DeviceBuffer activated;
    DeviceBuffer projected;
    DeviceBuffer input_weight_device;
    DeviceBuffer input_bias_device;
    DeviceBuffer output_weight_device;
    DeviceBuffer output_bias_device;
    const WeightLoader::Drain drain(*loader);
    if (!input.Allocate(features.size() * sizeof(float), error) ||
        !hidden.Allocate(time_rows.time_rows * kTimeHiddenWidth * sizeof(float),
                         error) ||
        !activated.Allocate(hidden.bytes(), error) ||
        !projected.Allocate(
            time_rows.time_rows * kTimeOutputWidth * sizeof(float), error) ||
        !output->Allocate(
            time_rows.time_rows * kTimeOutputWidth * sizeof(std::uint16_t),
            error) ||
        !Load("time_embedder.proj_in.weight", DType::kFloat32,
              {kTimeHiddenWidth, kTimeInputWidth}, &input_weight_device,
              cancellation, error) ||
        !Load("time_embedder.proj_in.bias", DType::kFloat32, {kTimeHiddenWidth},
              &input_bias_device, cancellation, error) ||
        !Load("time_embedder.proj_out.weight", DType::kFloat32,
              {kTimeOutputWidth, kTimeHiddenWidth}, &output_weight_device,
              cancellation, error) ||
        !Load("time_embedder.proj_out.bias", DType::kFloat32,
              {kTimeOutputWidth}, &output_bias_device, cancellation, error) ||
        !loader->Finish(error) ||
        !CopyAsync(input.data(), features.data(),
                   features.size() * sizeof(float), hipMemcpyHostToDevice,
                   "copy H3 timestep features", error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes +=
        input.bytes() + hidden.bytes() + activated.bytes() + projected.bytes() +
        output->bytes();
    dit_ops::LaunchF32Projection(
        input.As<float>(), input_weight_device.As<float>(),
        input_bias_device.As<float>(), hidden.As<float>(), time_rows.time_rows,
        kTimeInputWidth, kTimeHiddenWidth, stream);
    dit_ops::LaunchSiluF32(hidden.As<float>(), activated.As<float>(),
                           time_rows.time_rows * kTimeHiddenWidth, stream);
    dit_ops::LaunchF32Projection(
        activated.As<float>(), output_weight_device.As<float>(),
        output_bias_device.As<float>(), projected.As<float>(),
        time_rows.time_rows, kTimeHiddenWidth, kTimeOutputWidth, stream);
    // The released timestep MLP is F32. Each BF16 AdaLN projection applies
    // SiLU at the timestep embedding's own precision and casts only the
    // activated result. Rounding before SiLU introduces the same coherent
    // modulation bias in every transformer block.
    dit_ops::LaunchSiluF32(projected.As<float>(), hidden.As<float>(),
                           time_rows.time_rows * kTimeOutputWidth, stream);
    dit_ops::LaunchF32ToBf16(hidden.As<float>(), output->As<std::uint16_t>(),
                             time_rows.time_rows * kTimeOutputWidth, stream);
    if (!CheckLaunch("H3 timestep embedding", error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 timestep embedding", status));
      return false;
    }
    return true;
  }

  struct AdaLnProjection {
    std::string prefix;
    std::size_t output_width{0};
    DeviceBuffer* output{nullptr};
  };

  // Applies the AdaLN projections to every timestep. The next weights are read
  // while one projection is applied; the first projection is the widest.
  bool ComputeModulations(std::span<const AdaLnProjection> projections,
                          const DeviceBuffer& time_embedding,
                          const CancellationToken* cancellation,
                          std::string* error) {
    struct Slot {
      DeviceBuffer weight;
      DeviceBuffer bias;
      std::uint64_t loaded{0};
    };
    const auto begin = Clock::now();
    const std::size_t rows = time_rows.time_rows;
    std::array<Slot, 3> slots;
    DeviceBuffer reference;
    DeviceBuffer mismatch;
    const WeightLoader::Drain drain(*loader);
    const std::size_t column_bytes =
        projections.front().output_width * sizeof(std::uint16_t);
    for (Slot& slot : slots) {
      if (!slot.weight.Allocate(column_bytes * kTimeOutputWidth, error) ||
          !slot.bias.Allocate(column_bytes, error)) {
        return false;
      }
      base_telemetry.cumulative_allocation_bytes +=
          slot.weight.bytes() + slot.bias.bytes();
    }
    const auto load = [&](std::size_t index) {
      const AdaLnProjection& projection = projections[index];
      Slot& slot = slots[index % slots.size()];
      const TensorDescriptor* weight = RequireTensor(
          *inventory, projection.prefix + ".linear.weight", DType::kBFloat16,
          {projection.output_width, kTimeOutputWidth}, error);
      const TensorDescriptor* bias =
          RequireTensor(*inventory, projection.prefix + ".linear.bias",
                        DType::kBFloat16, {projection.output_width}, error);
      if (weight == nullptr || bias == nullptr ||
          !loader->Load(*weight, slot.weight.data(), cancellation, error) ||
          !loader->Load(*bias, slot.bias.data(), cancellation, error)) {
        return false;
      }
      slot.loaded = loader->Position();
      return true;
    };
    const auto synchronize = [&] {
      const hipError_t status = hipStreamSynchronize(stream);
      if (status != hipSuccess) {
        SetError(error, HipError("synchronize H3 AdaLN projection", status));
      }
      return status == hipSuccess;
    };
    std::size_t selected_width = 0;
    for (std::size_t index = 0;
         index < std::min(slots.size(), projections.size()); ++index) {
      if (!load(index)) {
        return false;
      }
    }
    for (std::size_t index = 0; index < projections.size(); ++index) {
      const AdaLnProjection& projection = projections[index];
      Slot& slot = slots[index % slots.size()];
      const std::size_t width = projection.output_width;
      if (!projection.output->Allocate(rows * width * sizeof(std::uint16_t),
                                       error) ||
          !loader->Wait(slot.loaded, error) ||
          (lora_fold != nullptr &&
           !lora_fold->Apply(projection.prefix + ".linear.weight",
                             slot.weight.As<std::uint16_t>(), error))) {
        return false;
      }
      base_telemetry.cumulative_allocation_bytes += projection.output->bytes();
      const auto* weight = slot.weight.As<std::uint16_t>();
      const auto* input = time_embedding.As<std::uint16_t>();
      auto* output = projection.output->As<std::uint16_t>();
      if (width == selected_width
              ? !gemm.Run(weight, input, output, rows, width, kTimeOutputWidth,
                          stream, error)
              : !gemm.Select(weight, input, output, &reference, &mismatch, rows,
                             width, kTimeOutputWidth, stream, error)) {
        return false;
      }
      selected_width = width;
      dit_ops::LaunchAddBiasBf16(output, slot.bias.As<std::uint16_t>(), rows,
                                 width, stream);
      if (!CheckLaunch("H3 AdaLN projection bias", error) || !synchronize()) {
        return false;
      }
      const std::size_t next = index + slots.size();
      if (next < projections.size() && !load(next)) {
        return false;
      }
    }
    base_telemetry.adaln_precompute_ms = Milliseconds(begin, Clock::now());
    return true;
  }

  bool ReadModulation(std::size_t block, std::vector<std::uint16_t>* output,
                      std::string* error) {
    const DeviceBuffer& projection = modulations->projections[block];
    output->resize(projection.bytes() / sizeof(std::uint16_t));
    if (!CopyAsync(output->data(), projection.data(), projection.bytes(),
                   hipMemcpyDeviceToHost, "read H3 AdaLN projection", error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 AdaLN projection", status));
      return false;
    }
    return true;
  }

  bool BuildModulations(DenoiserReuse* reuse,
                        const CancellationToken* cancellation,
                        std::string* error) {
    std::vector<float> times = TimeRowValues(schedule, time_rows);
    if (reuse->modulations != nullptr && reuse->modulations->times == times) {
      modulations = reuse->modulations;
      return true;
    }
    reuse->modulations.reset();
    DeviceBuffer time_embedding;
    if (!BuildTimeEmbedding(times, &time_embedding, cancellation, error)) {
      return false;
    }
    modulations = std::make_shared<DenoiserModulations>();
    modulations->times = std::move(times);
    std::vector<AdaLnProjection> projections;
    projections.reserve(kDitBlocks + 1U);
    for (std::size_t block = 0; block < kDitBlocks; ++block) {
      projections.push_back({"blocks." + std::to_string(block) + ".adaln_proj",
                             kBlockModulationWidth,
                             &modulations->projections[block]});
    }
    projections.push_back({"final_layer.adaln_proj", kFinalModulationWidth,
                           &modulations->projections[kDitBlocks]});
    if (!ComputeModulations(projections, time_embedding, cancellation, error) ||
        !ReadModulation(0, &modulations->block0, error)) {
      return false;
    }
    reuse->modulations = modulations;
    return true;
  }

  bool ScoreGates(std::string* error) {
    if (!modulations->gate_scores.empty()) {
      return true;
    }
    std::vector<double> scores(kDitBlocks, 0.0);
    std::vector<std::uint16_t> modulation;
    for (std::size_t block = 2; block + 1 < kDitBlocks; ++block) {
      if (!ReadModulation(block, &modulation, error)) {
        return false;
      }
      const auto score =
          DenoiserGateScore(modulation, time_rows.time_rows, error);
      if (!score.has_value()) {
        return false;
      }
      scores[block] = *score;
    }
    modulations->gate_scores = std::move(scores);
    return true;
  }

  bool BuildBlocks(DenoiserReuse* reuse, const CancellationToken* cancellation,
                   std::string* error) {
    std::vector<std::size_t> selected_blocks;
    if (active_blocks == static_cast<int>(kDitBlocks)) {
      selected_blocks.resize(kDitBlocks);
      std::iota(selected_blocks.begin(), selected_blocks.end(), 0);
    } else {
      if (!ScoreGates(error)) {
        return false;
      }
      auto selected = SelectGateRankedDenoiserBlocks(modulations->gate_scores,
                                                     active_blocks, error);
      if (!selected.has_value()) {
        return false;
      }
      selected_blocks = std::move(*selected);
    }

    const auto load_begin = Clock::now();
    if (reuse->weights == nullptr ||
        !reuse->weights->Holds(selected_blocks, row_parallel_attention)) {
      reuse->weights.reset();
      reuse->weights = DitWeights::Load(*inventory, *loader, selected_blocks,
                                        row_parallel_attention, cancellation,
                                        error, lora_fold.get());
      if (reuse->weights == nullptr) {
        return false;
      }
      base_telemetry.cumulative_allocation_bytes += reuse->weights->bytes();
    }
    const auto weights = reuse->weights;
    lora_fold.reset();
    std::vector<std::uint16_t> rope_cos;
    std::vector<std::uint16_t> rope_sin;
    if (!BuildRope(&rope_cos, &rope_sin, error)) {
      return false;
    }
    const auto block_workspace = DitBlockWorkspace::Create(
        {.rows = layout.rows(),
         .row_parallel_attention = row_parallel_attention},
        error);
    if (block_workspace == nullptr ||
        !block_workspace->PrepareRope(rope_cos, rope_sin, error)) {
      return false;
    }
    blocks.reserve(selected_blocks.size());
    for (const std::size_t block : selected_blocks) {
      auto session = DitBlockSession::Create(
          {.block_index = block,
           .rows = layout.rows(),
           .modulation_rows =
               static_cast<std::size_t>(time_rows.time_rows) * kDitModalities,
           .row_parallel_attention = row_parallel_attention,
           .validate_gemm_plans = blocks.empty(),
           .modulation = modulations->projections[block].As<std::uint16_t>()},
          block_workspace, weights, error);
      if (session == nullptr) {
        return false;
      }
      base_telemetry.scratch_bytes += session->activation_bytes();
      base_telemetry.core_gemm_plan_validations +=
          session->gemm_plan_validations();
      base_telemetry.cumulative_allocation_bytes += session->activation_bytes();
      blocks.push_back(std::move(session));
    }
    base_telemetry.core_weight_bytes = weights->bytes();
    base_telemetry.core_load_ms = Milliseconds(load_begin, Clock::now());
    return true;
  }

  bool LoadHeads(const CancellationToken* cancellation, std::string* error) {
    constexpr std::uint64_t kHidden = kDitHiddenSize;
    constexpr std::uint64_t kVideo = kH3VideoPatchWidth;
    constexpr std::uint64_t kAudio = kH3AudioLatentChannels;
    const auto load = [&](std::string_view name, DType dtype,
                          std::initializer_list<std::uint64_t> shape,
                          DeviceBuffer* output) {
      return Load(name, dtype, shape, output, cancellation, error);
    };
    if (!load("video_patch_proj.weight", DType::kFloat32, {kHidden, kVideo},
              &video_patch_weight) ||
        !load("video_patch_proj.bias", DType::kFloat32, {kHidden},
              &video_patch_bias) ||
        !load("audio_patch_proj.weight", DType::kFloat32, {kHidden, kAudio},
              &audio_patch_weight) ||
        !load("audio_patch_proj.bias", DType::kFloat32, {kHidden},
              &audio_patch_bias) ||
        !load("final_layer.norm.weight", DType::kBFloat16, {kHidden},
              &final_norm_weight) ||
        !load("final_layer.video_out.weight", DType::kFloat32,
              {kVideo, kHidden}, &final_video_weight) ||
        !load("final_layer.video_out.bias", DType::kFloat32, {kVideo},
              &final_video_bias) ||
        !load("final_layer.audio_out.weight", DType::kFloat32,
              {kAudio, kHidden}, &final_audio_weight) ||
        !load("final_layer.audio_out.bias", DType::kFloat32, {kAudio},
              &final_audio_bias) ||
        !loader->Finish(error)) {
      return false;
    }
    return true;
  }

  bool AllocateIo(std::string* error) {
    const std::size_t video_elements =
        kH3VideoLatentChannels *
        static_cast<std::size_t>(geometry.temporal.video_latent_frames) *
        static_cast<std::size_t>(geometry.latent_height) *
        static_cast<std::size_t>(geometry.latent_width);
    const std::size_t audio_elements =
        kH3AudioLatentChannels * kH3AudioTracks *
        static_cast<std::size_t>(geometry.temporal.audio_latent_frames);
    const std::size_t video_rows = layout.video_target_rows;
    const std::size_t audio_rows = layout.audio_target_rows;
    const std::size_t hidden_elements = layout.rows() * kDitHiddenSize;
    const std::size_t maximum_projection_rows =
        std::max(video_rows, audio_rows);
    const auto bf16 = [](std::size_t elements) {
      return elements * sizeof(std::uint16_t);
    };
    if (!video_sample.Allocate(video_elements * sizeof(float), error) ||
        !audio_sample.Allocate(audio_elements * sizeof(float), error) ||
        !projection_scratch_f32.Allocate(
            maximum_projection_rows * kDitHiddenSize * sizeof(float), error) ||
        !prefix.Allocate(bf16(layout.prefix_rows() * kDitHiddenSize), error) ||
        !hidden_device.Allocate(bf16(hidden_elements), error) ||
        !block_row_maps.Allocate(
            row_maps.size() * layout.rows() * sizeof(std::uint32_t), error) ||
        !video_velocity_f32.Allocate(video_elements * sizeof(float), error) ||
        !audio_velocity_f32.Allocate(audio_elements * sizeof(float), error) ||
        (reuse_interval > 1 && (!previous_video_velocity_f32.Allocate(
                                    video_elements * sizeof(float), error) ||
                                !previous_audio_velocity_f32.Allocate(
                                    audio_elements * sizeof(float), error)))) {
      return false;
    }
    video_rows_host.resize(video_elements);
    audio_rows_host.resize(audio_elements);
    forward_history.reserve(static_cast<std::size_t>(schedule.evaluations()) +
                            16U);
    const std::array<const DeviceBuffer*, 10> buffers = {
        &video_sample,
        &audio_sample,
        &projection_scratch_f32,
        &prefix,
        &hidden_device,
        &block_row_maps,
        &video_velocity_f32,
        &audio_velocity_f32,
        &previous_video_velocity_f32,
        &previous_audio_velocity_f32,
    };
    std::uint64_t bytes = projection_gemm.workspace_bytes();
    for (const DeviceBuffer* buffer : buffers) {
      bytes += buffer->bytes();
    }
    base_telemetry.persistent_bytes =
        base_telemetry.core_weight_bytes + video_patch_weight.bytes() +
        video_patch_bias.bytes() + audio_patch_weight.bytes() +
        audio_patch_bias.bytes() + final_norm_weight.bytes() +
        final_video_weight.bytes() + final_video_bias.bytes() +
        final_audio_weight.bytes() + final_audio_bias.bytes() +
        modulations->bytes() + bytes;
    base_telemetry.cumulative_allocation_bytes += bytes;
    base_telemetry.peak_live_bytes =
        base_telemetry.persistent_bytes + base_telemetry.scratch_bytes;
    base_telemetry.scratch_address =
        blocks.empty() ? 0 : blocks.front()->scratch_address();
    return true;
  }

  bool UploadLatents(std::span<const float> video_latent,
                     std::span<const float> audio_latent, std::string* error) {
    if (!PatchifyVideo(video_latent, kH3VideoLatentChannels,
                       geometry.temporal.video_latent_frames,
                       geometry.latent_height, geometry.latent_width,
                       video_rows_host, error) ||
        !PackAudio(audio_latent, kH3AudioLatentChannels,
                   geometry.temporal.audio_latent_frames, audio_rows_host,
                   error) ||
        !CopyAsync(video_sample.data(), video_rows_host.data(),
                   video_rows_host.size() * sizeof(float),
                   hipMemcpyHostToDevice, "copy H3 video latent", error) ||
        !CopyAsync(audio_sample.data(), audio_rows_host.data(),
                   audio_rows_host.size() * sizeof(float),
                   hipMemcpyHostToDevice, "copy H3 audio latent", error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 latent upload", status));
      return false;
    }
    return true;
  }

  // Projects latent rows into BF16 tokens with one of the patch projections.
  bool ProjectRows(const DeviceBuffer& weight, const DeviceBuffer& bias,
                   const DeviceBuffer& sample, std::size_t rows,
                   std::size_t width, std::uint16_t* output,
                   std::string* error) {
    if (!projection_gemm.Run(weight.As<float>(), sample.As<float>(),
                             projection_scratch_f32.As<float>(), rows,
                             kDitHiddenSize, width, stream, error)) {
      return false;
    }
    dit_ops::LaunchAddBiasF32ToBf16(
        projection_scratch_f32.As<float>(), bias.As<float>(), output,
        static_cast<std::uint32_t>(rows), kDitHiddenSize, stream);
    return CheckLaunch("H3 patch projection", error);
  }

  // Projects the rows of one condition segment. They pass through the sample
  // buffer of the generated rows, which no step has filled yet.
  bool ProjectCondition(const LayoutSegment& segment,
                        std::span<const float>* video,
                        std::span<const float>* audio, std::string* error) {
    const bool is_audio = segment.kind == SegmentKind::kAudioCondition;
    const std::size_t width =
        is_audio ? kH3AudioLatentChannels : kH3VideoPatchWidth;
    std::span<const float>* source = is_audio ? audio : video;
    DeviceBuffer& sample = is_audio ? audio_sample : video_sample;
    const std::size_t capacity = sample.bytes() / (width * sizeof(float));
    for (std::size_t row = segment.begin; row < segment.end;) {
      const std::size_t rows = std::min(segment.end - row, capacity);
      if (!CopyAsync(sample.data(), source->data(),
                     rows * width * sizeof(float), hipMemcpyHostToDevice,
                     "copy H3 condition rows", error) ||
          !ProjectRows(is_audio ? audio_patch_weight : video_patch_weight,
                       is_audio ? audio_patch_bias : video_patch_bias, sample,
                       rows, width,
                       prefix.As<std::uint16_t>() + row * kDitHiddenSize,
                       error)) {
        return false;
      }
      *source = source->subspan(rows * width);
      row += rows;
    }
    return true;
  }

  // Uploads what stays fixed for the whole Euler trajectory: the refined text,
  // the conditions (the reference writes them once before the loop; updates
  // touch generated rows only) and each step's modulation rows.
  bool UploadConstants(const DenoiserConditioning& conditioning,
                       std::string* error) {
    if (!CopyAsync(prefix.data(), refined_text_host.data(),
                   refined_text_host.size() * sizeof(std::uint16_t),
                   hipMemcpyHostToDevice, "copy H3 refined text", error)) {
      return false;
    }
    std::span<const float> video = conditioning.condition_rows;
    std::span<const float> audio = conditioning.audio_condition_rows;
    for (const LayoutSegment& segment : layout.segments) {
      if ((segment.kind == SegmentKind::kVideoCondition ||
           segment.kind == SegmentKind::kAudioCondition) &&
          !ProjectCondition(segment, &video, &audio, error)) {
        return false;
      }
    }
    for (std::size_t step = 0; step < row_maps.size(); ++step) {
      if (!CopyAsync(StepRowMap(step), row_maps[step].data(),
                     row_maps[step].size() * sizeof(std::uint32_t),
                     hipMemcpyHostToDevice, "copy H3 block row map", error)) {
        return false;
      }
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 constant upload", status));
      return false;
    }
    return true;
  }

  std::uint32_t* StepRowMap(std::size_t step) {
    return block_row_maps.As<std::uint32_t>() + step * layout.rows();
  }

  // Comes after the launch of each block. One batch of blocks runs while the
  // next one is queued: the GPU never waits for the host, and the host sees a
  // cancellation within two batches instead of queueing the whole step ahead
  // of it. Each batch is a submission with a fixed cost, so short blocks share
  // one.
  bool BoundQueuedBlocks(std::size_t block, std::string* error) {
    const std::size_t blocks_per_batch =
        std::max<std::size_t>(1U, kRowsPerBatch / layout.rows());
    if ((block + 1U) % blocks_per_batch != 0) {
      return true;
    }
    const std::size_t batch = block / blocks_per_batch;
    hipEvent_t event = batch_done[batch % batch_done.size()];
    hipError_t status = hipEventRecord(event, stream);
    if (status == hipSuccess) {
      // HIP on Windows submits queued work when asked for its state.
      status = hipEventQuery(event);
      if (status == hipErrorNotReady) {
        (void)hipGetLastError();
        status = hipSuccess;
      }
    }
    if (status == hipSuccess && batch != 0) {
      status =
          hipEventSynchronize(batch_done[(batch - 1U) % batch_done.size()]);
    }
    if (status != hipSuccess) {
      SetError(error, HipError("wait for H3 denoiser blocks", status));
      return false;
    }
    return true;
  }

  bool ForwardDevice(int step, const CancellationToken* cancellation,
                     bool read_velocity, DenoiserVelocity* velocity,
                     std::string* error) {
    if (step < 0 || step >= schedule.evaluations()) {
      SetError(error, "MiniMax H3 denoiser step is out of range");
      return false;
    }
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 denoiser cancelled before forward");
      return false;
    }
    const auto begin = Clock::now();
    const std::size_t audio_offset = layout.prefix_rows() * kDitHiddenSize;
    const std::size_t video_offset =
        audio_offset + layout.audio_target_rows * kDitHiddenSize;
    // Compose the token sequence directly in its first trunk input buffer.
    // Separate projected-token allocations and D2D copies serve no purpose.
    if (!ProjectRows(video_patch_weight, video_patch_bias, video_sample,
                     layout.video_target_rows, kH3VideoPatchWidth,
                     hidden_device.As<std::uint16_t>() + video_offset, error) ||
        !ProjectRows(audio_patch_weight, audio_patch_bias, audio_sample,
                     layout.audio_target_rows, kH3AudioLatentChannels,
                     hidden_device.As<std::uint16_t>() + audio_offset, error) ||
        !CopyAsync(hidden_device.data(), prefix.data(), prefix.bytes(),
                   hipMemcpyDeviceToDevice, "copy H3 text and conditions",
                   error)) {
      return false;
    }
    const std::uint32_t* row_map = StepRowMap(static_cast<std::size_t>(step));
    const auto* final_modulation =
        modulations->projections[kDitBlocks].As<std::uint16_t>();

    std::uint64_t block_dispatches = 0;
    // A block consumes its input before producing the final gated residual;
    // carry the trunk in place instead of reserving a second full hidden state.
    std::uint16_t* hidden_input = hidden_device.As<std::uint16_t>();
    for (std::size_t block = 0; block < blocks.size(); ++block) {
      if (IsCancelled(cancellation)) {
        // The session stays usable, so nothing of this step may keep running.
        (void)hipStreamSynchronize(stream);
        SetError(error, "MiniMax H3 denoiser cancelled after block " +
                            std::to_string(block));
        return false;
      }
      DitBlockTelemetry block_telemetry;
      if (!blocks[block]->RunPreparedDevice(
              hidden_input, row_map, hidden_input, static_cast<void*>(stream),
              block != 0, block + 1U < blocks.size(), cancellation,
              &block_telemetry, error) ||
          !BoundQueuedBlocks(block, error)) {
        (void)hipStreamSynchronize(stream);
        return false;
      }
      block_dispatches += block_telemetry.dispatches;
    }

    dit_ops::LaunchFinalAdaLn(
        hidden_input + audio_offset, final_norm_weight.As<std::uint16_t>(),
        final_modulation, time_rows.audio_rows[step],
        projection_scratch_f32.As<float>(),
        static_cast<std::uint32_t>(layout.audio_target_rows), kDitHiddenSize,
        kFinalModulationSlots, 0, 1, kDitNormEpsilon, stream);
    if (!CheckLaunch("H3 final audio normalization", error) ||
        !projection_gemm.Run(
            final_audio_weight.As<float>(), projection_scratch_f32.As<float>(),
            audio_velocity_f32.As<float>(), layout.audio_target_rows,
            kH3AudioLatentChannels, kDitHiddenSize, stream, error)) {
      return false;
    }
    dit_ops::LaunchAddBiasF32(
        audio_velocity_f32.As<float>(), final_audio_bias.As<float>(),
        static_cast<std::uint32_t>(layout.audio_target_rows),
        kH3AudioLatentChannels, stream);
    dit_ops::LaunchFinalAdaLn(
        hidden_input + video_offset, final_norm_weight.As<std::uint16_t>(),
        final_modulation, time_rows.video_rows[step],
        projection_scratch_f32.As<float>(),
        static_cast<std::uint32_t>(layout.video_target_rows), kDitHiddenSize,
        kFinalModulationSlots, 0, 1, kDitNormEpsilon, stream);
    if (!CheckLaunch("H3 final video normalization", error) ||
        !projection_gemm.Run(
            final_video_weight.As<float>(), projection_scratch_f32.As<float>(),
            video_velocity_f32.As<float>(), layout.video_target_rows,
            kH3VideoPatchWidth, kDitHiddenSize, stream, error)) {
      return false;
    }
    dit_ops::LaunchAddBiasF32(
        video_velocity_f32.As<float>(), final_video_bias.As<float>(),
        static_cast<std::uint32_t>(layout.video_target_rows),
        kH3VideoPatchWidth, stream);
    if (!CheckLaunch("H3 final velocity heads", error)) {
      return false;
    }
    if (read_velocity) {
      if (velocity == nullptr ||
          velocity->video.size() !=
              video_velocity_f32.bytes() / sizeof(float) ||
          velocity->audio.size() !=
              audio_velocity_f32.bytes() / sizeof(float)) {
        SetError(error, "MiniMax H3 velocity output shape differs");
        return false;
      }
      if (!CopyAsync(velocity->video.data(), video_velocity_f32.data(),
                     video_velocity_f32.bytes(), hipMemcpyDeviceToHost,
                     "read H3 video velocity", error) ||
          !CopyAsync(velocity->audio.data(), audio_velocity_f32.data(),
                     audio_velocity_f32.bytes(), hipMemcpyDeviceToHost,
                     "read H3 audio velocity", error)) {
        return false;
      }
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 full forward", status));
      return false;
    }
    if (read_velocity && (!IsFinite(velocity->video, "video_velocity",
                                    &base_telemetry.first_non_finite) ||
                          !IsFinite(velocity->audio, "audio_velocity",
                                    &base_telemetry.first_non_finite))) {
      SetError(error, "MiniMax H3 forward produced non-finite velocity");
      return false;
    }
    forward_history.push_back(Milliseconds(begin, Clock::now()));
    // Two patch projections and their casts; two final norms, projections
    // and biases. Memory copies are not model-kernel dispatches.
    base_telemetry.dispatches += 4 + block_dispatches + 6;
    return true;
  }

  void PublishTelemetry(DenoiserTelemetry* telemetry) const {
    if (telemetry == nullptr) {
      return;
    }
    *telemetry = base_telemetry;
    telemetry->forward_ms = forward_history;
  }
};

DenoiserSession::DenoiserSession(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
DenoiserSession::~DenoiserSession() = default;
DenoiserSession::DenoiserSession(DenoiserSession&&) noexcept = default;
DenoiserSession& DenoiserSession::operator=(DenoiserSession&&) noexcept =
    default;

std::unique_ptr<DenoiserSession> DenoiserSession::Create(
    const ModelInventory& inventory, const DenoiserOptions& options,
    const DenoiserConditioning& conditioning,
    const CancellationToken* cancellation, DenoiserTelemetry* telemetry,
    std::string* error, DenoiserReuse* reuse) {
  const auto setup_begin = Clock::now();
  const Faults faults_before = ReadFaults();
  if (options.evaluations < 2 || options.evaluations > kH3MaximumEvaluations ||
      options.active_blocks < 3 ||
      options.active_blocks > static_cast<int>(kDitBlocks) ||
      options.reuse_interval < 1 || options.reuse_interval > 32 ||
      options.text_rows == 0 ||
      conditioning.layer50.size() !=
          options.text_rows * kH3TextConditionWidth ||
      (!conditioning.tags.empty() &&
       conditioning.tags.size() != options.text_rows) ||
      (!conditioning.anchor_temporal.empty() &&
       !conditioning.references.empty()) ||
      IsCancelled(cancellation)) {
    SetError(error, "invalid MiniMax H3 denoiser creation arguments");
    return nullptr;
  }
  auto layout =
      !conditioning.anchor_temporal.empty()
          ? BuildKeyframeLayout(options.text_rows, options.geometry,
                                conditioning.anchor_temporal, error)
      : !conditioning.references.empty()
          ? BuildReferenceLayout(options.text_rows, options.geometry,
                                 conditioning.references, error)
          : BuildTextOnlyLayout(options.text_rows, options.geometry, error);
  auto schedule = BuildServingSchedule(options.evaluations, error);
  if (!layout || !schedule) {
    return nullptr;
  }
  if (!CheckSequenceRows(layout->rows(), error)) {
    return nullptr;
  }
  if (conditioning.condition_rows.size() !=
          layout->video_condition_rows * kH3VideoPatchWidth ||
      conditioning.audio_condition_rows.size() !=
          layout->audio_condition_rows * kH3AudioLatentChannels) {
    SetError(error, "MiniMax H3 condition rows differ from the packed layout");
    return nullptr;
  }
  auto time_rows = BuildConditionedTimeRowSchedule(
      *schedule, layout->video_condition_rows != 0,
      layout->audio_condition_rows != 0, error);
  if (!time_rows) {
    return nullptr;
  }
  auto euler_plan = BuildEulerPlan(*schedule, options.reuse_interval, error);
  if (!euler_plan) {
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->inventory = &inventory;
  impl->geometry = options.geometry;
  impl->layout = std::move(*layout);
  impl->schedule = std::move(*schedule);
  impl->time_rows = std::move(*time_rows);
  impl->euler_plan = std::move(*euler_plan);
  impl->active_blocks = options.active_blocks;
  impl->reuse_interval = options.reuse_interval;
  impl->row_parallel_attention = options.row_parallel_attention;
  impl->base_telemetry.row_parallel_attention = options.row_parallel_attention;
  impl->referenced = !conditioning.references.empty();
  impl->text_tags.assign(conditioning.tags.begin(), conditioning.tags.end());
  if (impl->text_tags.empty()) {
    impl->text_tags.assign(options.text_rows, 1);
  }
  impl->row_maps.reserve(static_cast<std::size_t>(options.evaluations));
  for (int step = 0; step < options.evaluations; ++step) {
    auto rows = BuildModulationRowMap(impl->time_rows, step, impl->layout,
                                      impl->text_tags, error);
    if (!rows) {
      return nullptr;
    }
    impl->row_maps.push_back(std::move(*rows));
  }
  if (!ValidateTarget(&impl->device, error)) {
    return nullptr;
  }
  hipError_t status =
      hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking);
  for (hipEvent_t& event : impl->batch_done) {
    if (status == hipSuccess) {
      status = hipEventCreateWithFlags(&event, hipEventDisableTiming);
    }
  }
  if (status != hipSuccess) {
    SetError(error, HipError("create MiniMax H3 denoiser resources", status));
    return nullptr;
  }
  impl->loader = WeightLoader::Create(inventory, error);
  if (impl->loader == nullptr) {
    return nullptr;
  }
  if (options.loras != nullptr) {
    impl->lora_fold = LoraFold::Create(*options.loras, error);
    if (impl->lora_fold == nullptr) {
      return nullptr;
    }
  }
  DenoiserReuse unshared;
  if (reuse == nullptr) {
    reuse = &unshared;
  }
  if (!impl->BuildText(reuse, conditioning.layer50, cancellation, error) ||
      !impl->BuildModulations(reuse, cancellation, error) ||
      !impl->BuildBlocks(reuse, cancellation, error) ||
      !impl->LoadHeads(cancellation, error) || !impl->AllocateIo(error) ||
      !impl->UploadConstants(conditioning, error)) {
    return nullptr;
  }
  // Text refinement and modulation precomputation are complete. Inference
  // uses the blocks' shared handle and the FP32 projection handle.
  impl->gemm.Reset();
  impl->loader.reset();
  impl->base_telemetry.setup_ms = Milliseconds(setup_begin, Clock::now());
  const Faults faults_after = ReadFaults();
  impl->base_telemetry.minor_page_faults =
      faults_after.minor - faults_before.minor;
  impl->base_telemetry.major_page_faults =
      faults_after.major - faults_before.major;
  impl->base_telemetry.swap_bytes = ReadSwapBytes();
  impl->PublishTelemetry(telemetry);
  return std::unique_ptr<DenoiserSession>(new DenoiserSession(std::move(impl)));
}

bool DenoiserSession::Forward(int step, std::span<const float> video_latent,
                              std::span<const float> audio_latent,
                              const CancellationToken* cancellation,
                              DenoiserVelocity* velocity,
                              DenoiserTelemetry* telemetry,
                              std::string* error) {
  const Faults faults_before = ReadFaults();
  if (impl_ == nullptr || velocity == nullptr) {
    SetError(error, "invalid MiniMax H3 forward output");
    return false;
  }
  velocity->video.resize(impl_->video_velocity_f32.bytes() / sizeof(float));
  velocity->audio.resize(impl_->audio_velocity_f32.bytes() / sizeof(float));
  if (!impl_->UploadLatents(video_latent, audio_latent, error) ||
      !impl_->ForwardDevice(step, cancellation, true, velocity, error)) {
    return false;
  }
  std::swap(velocity->video, impl_->video_rows_host);
  std::swap(velocity->audio, impl_->audio_rows_host);
  if (!UnpatchifyVideo(impl_->video_rows_host, kH3VideoLatentChannels,
                       impl_->geometry.temporal.video_latent_frames,
                       impl_->geometry.latent_height,
                       impl_->geometry.latent_width, velocity->video, error) ||
      !UnpackAudio(impl_->audio_rows_host, kH3AudioLatentChannels,
                   impl_->geometry.temporal.audio_latent_frames,
                   velocity->audio, error)) {
    return false;
  }
  const Faults faults_after = ReadFaults();
  impl_->base_telemetry.minor_page_faults +=
      faults_after.minor - faults_before.minor;
  impl_->base_telemetry.major_page_faults +=
      faults_after.major - faults_before.major;
  impl_->base_telemetry.swap_bytes =
      std::max(impl_->base_telemetry.swap_bytes, ReadSwapBytes());
  impl_->PublishTelemetry(telemetry);
  return true;
}

bool DenoiserSession::Denoise(std::span<float> video_latent,
                              std::span<float> audio_latent,
                              const CancellationToken* cancellation,
                              DenoiserTelemetry* telemetry,
                              std::string* error) {
  return DenoiseWithProgress(video_latent, audio_latent, cancellation, nullptr,
                             nullptr, telemetry, error);
}

bool DenoiserSession::DenoiseWithProgress(
    std::span<float> video_latent, std::span<float> audio_latent,
    const CancellationToken* cancellation, DenoiserProgress progress,
    void* progress_opaque, DenoiserTelemetry* telemetry, std::string* error) {
  const Faults faults_before = ReadFaults();
  if (impl_ == nullptr ||
      !impl_->UploadLatents(video_latent, audio_latent, error)) {
    return false;
  }
  double sampler_ms = 0.0;
  bool have_velocity = false;
  for (int step = 0; step < impl_->schedule.evaluations(); ++step) {
    const EulerStepPlan& plan =
        impl_->euler_plan[static_cast<std::size_t>(step)];
    if (plan.evaluate) {
      if (have_velocity && impl_->reuse_interval > 1 &&
          (!impl_->CopyAsync(impl_->previous_video_velocity_f32.data(),
                             impl_->video_velocity_f32.data(),
                             impl_->video_velocity_f32.bytes(),
                             hipMemcpyDeviceToDevice,
                             "retain H3 previous video velocity", error) ||
           !impl_->CopyAsync(impl_->previous_audio_velocity_f32.data(),
                             impl_->audio_velocity_f32.data(),
                             impl_->audio_velocity_f32.bytes(),
                             hipMemcpyDeviceToDevice,
                             "retain H3 previous audio velocity", error))) {
        return false;
      }
      if (!impl_->ForwardDevice(step, cancellation, false, nullptr, error)) {
        return false;
      }
      if (!have_velocity && impl_->reuse_interval > 1 &&
          (!impl_->CopyAsync(impl_->previous_video_velocity_f32.data(),
                             impl_->video_velocity_f32.data(),
                             impl_->video_velocity_f32.bytes(),
                             hipMemcpyDeviceToDevice,
                             "initialize H3 previous video velocity", error) ||
           !impl_->CopyAsync(impl_->previous_audio_velocity_f32.data(),
                             impl_->audio_velocity_f32.data(),
                             impl_->audio_velocity_f32.bytes(),
                             hipMemcpyDeviceToDevice,
                             "initialize H3 previous audio velocity", error))) {
        return false;
      }
      have_velocity = true;
    }
    const void* previous_video = impl_->reuse_interval > 1
                                     ? impl_->previous_video_velocity_f32.data()
                                     : impl_->video_velocity_f32.data();
    const void* previous_audio = impl_->reuse_interval > 1
                                     ? impl_->previous_audio_velocity_f32.data()
                                     : impl_->audio_velocity_f32.data();
    const auto sampler_begin = Clock::now();
    if (!HipEulerUpdate(impl_->video_sample.data(),
                        impl_->video_sample.bytes() / sizeof(float), 0,
                        impl_->video_velocity_f32.data(), previous_video,
                        impl_->video_velocity_f32.bytes() / sizeof(float),
                        plan.video_sigma_from_timestep, plan.video_ratio,
                        plan.video_extrapolation, impl_->stream, error) ||
        !HipEulerUpdate(impl_->audio_sample.data(),
                        impl_->audio_sample.bytes() / sizeof(float), 0,
                        impl_->audio_velocity_f32.data(), previous_audio,
                        impl_->audio_velocity_f32.bytes() / sizeof(float),
                        plan.audio_sigma_from_timestep, plan.audio_ratio,
                        plan.audio_extrapolation, impl_->stream, error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(impl_->stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 Euler step", status));
      return false;
    }
    sampler_ms += Milliseconds(sampler_begin, Clock::now());
    impl_->base_telemetry.dispatches += 2;
    if (progress != nullptr) {
      progress(step + 1, impl_->schedule.evaluations(), progress_opaque);
    }
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 denoiser cancelled after step " +
                          std::to_string(step + 1));
      return false;
    }
  }
  if (!impl_->CopyAsync(impl_->video_rows_host.data(),
                        impl_->video_sample.data(), impl_->video_sample.bytes(),
                        hipMemcpyDeviceToHost, "read H3 final video latent",
                        error) ||
      !impl_->CopyAsync(impl_->audio_rows_host.data(),
                        impl_->audio_sample.data(), impl_->audio_sample.bytes(),
                        hipMemcpyDeviceToHost, "read H3 final audio latent",
                        error)) {
    return false;
  }
  const hipError_t status = hipStreamSynchronize(impl_->stream);
  if (status != hipSuccess) {
    SetError(error, HipError("synchronize H3 final latent read", status));
    return false;
  }
  if (!UnpatchifyVideo(impl_->video_rows_host, kH3VideoLatentChannels,
                       impl_->geometry.temporal.video_latent_frames,
                       impl_->geometry.latent_height,
                       impl_->geometry.latent_width, video_latent, error) ||
      !UnpackAudio(impl_->audio_rows_host, kH3AudioLatentChannels,
                   impl_->geometry.temporal.audio_latent_frames, audio_latent,
                   error)) {
    return false;
  }
  if (!IsFinite(video_latent, "video_latent",
                &impl_->base_telemetry.first_non_finite) ||
      !IsFinite(audio_latent, "audio_latent",
                &impl_->base_telemetry.first_non_finite)) {
    SetError(error, "MiniMax H3 denoiser produced non-finite latent");
    return false;
  }
  impl_->base_telemetry.sampler_ms = sampler_ms;
  const Faults faults_after = ReadFaults();
  impl_->base_telemetry.minor_page_faults +=
      faults_after.minor - faults_before.minor;
  impl_->base_telemetry.major_page_faults +=
      faults_after.major - faults_before.major;
  impl_->base_telemetry.swap_bytes =
      std::max(impl_->base_telemetry.swap_bytes, ReadSwapBytes());
  impl_->PublishTelemetry(telemetry);
  return true;
}

const GenerationGeometry& DenoiserSession::geometry() const noexcept {
  static const GenerationGeometry empty;
  return impl_ == nullptr ? empty : impl_->geometry;
}

const PackedLayout& DenoiserSession::layout() const noexcept {
  static const PackedLayout empty;
  return impl_ == nullptr ? empty : impl_->layout;
}

const SigmaSchedule& DenoiserSession::schedule() const noexcept {
  static const SigmaSchedule empty;
  return impl_ == nullptr ? empty : impl_->schedule;
}

std::span<const std::uint16_t> DenoiserSession::block0_modulation()
    const noexcept {
  return impl_ == nullptr
             ? std::span<const std::uint16_t>{}
             : std::span<const std::uint16_t>(impl_->modulations->block0);
}

std::span<const std::uint16_t> DenoiserSession::refined_text() const noexcept {
  return impl_ == nullptr
             ? std::span<const std::uint16_t>{}
             : std::span<const std::uint16_t>(impl_->refined_text_host);
}

}  // namespace gufo::minimax_h3

#endif  // ENGINE_ENABLE_HIP
