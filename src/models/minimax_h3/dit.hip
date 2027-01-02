#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/arch.hpp>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "src/models/minimax_h3/attention.hip.hpp"
#include "src/models/minimax_h3/dense.hip.hpp"
#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/dit_ops.hip.hpp"
#include "src/models/minimax_h3/h3_lora_fold.hpp"
#include "src/models/minimax_h3/sampling.hpp"
#include "src/models/minimax_h3/weight_loader.hpp"

namespace gufo::minimax_h3 {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kMaximumScalarAttentionRows = 16'384;
// Pinned by byte-repeat validation on gfx1151 with ROCm 7.2.3. If a newer
// rocBLAS database removes an index, validate its default before using it.
constexpr rocblas_int kGfx1151RocblasBf16Solution = -1162085109;

rocblas_int PinnedBf16Solution(std::size_t batch, std::size_t rows,
                               std::size_t columns) {
  if (batch == 1872) {
    if (rows == 21504 && columns == 5376) {
      return -1162085131;
    }
    if (rows == 5376 && columns == 7168) {
      return -1162085139;
    }
    if (rows == 28672 && columns == 5376) {
      return -1162085137;
    }
    if (rows == 5376 && columns == 14336) {
      return -1162085127;
    }
  }
  return kGfx1151RocblasBf16Solution;
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

std::string HipError(std::string_view operation, hipError_t status) {
  return std::string(operation) + ": " + hipGetErrorString(status);
}

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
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
             "MiniMax H3 DiT supports only integrated RDNA 3/3.5 APUs "
             "(gfx1151 Strix Halo, gfx1150 Strix Point, gfx1103 "
             "Phoenix/Hawk Point); detected " +
                 std::string(properties.gcnArchName));
    return false;
  }
  if (properties.sharedMemPerBlock <
      kMaximumScalarAttentionRows * sizeof(float)) {
    SetError(error,
             "RDNA 3.5 APU reports insufficient shared memory for H3 SDPA");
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
        bytes_(std::exchange(other.bytes_, 0)),
        owned_(std::exchange(other.owned_, false)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      data_ = std::exchange(other.data_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0);
      owned_ = std::exchange(other.owned_, false);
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
    owned_ = true;
    return true;
  }

  void Alias(void* data, std::size_t bytes) noexcept {
    Reset();
    data_ = data;
    bytes_ = bytes;
    owned_ = false;
  }

  void Reset() noexcept {
    if (data_ != nullptr && owned_) {
      (void)hipFree(data_);
    }
    data_ = nullptr;
    bytes_ = 0;
    owned_ = false;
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
  [[nodiscard]] bool owned() const noexcept { return owned_; }

private:
  void* data_{nullptr};
  std::size_t bytes_{0};
  bool owned_{false};
};

struct WorkspaceRegion {
  std::size_t offset{0};
  std::size_t bytes{0};
};

struct SharedWorkspaceLayout {
  WorkspaceRegion row_map;
  WorkspaceRegion qkv_fc1;
  WorkspaceRegion activated;
  WorkspaceRegion query_modulation_mlp;
  WorkspaceRegion key_modulation_attention;
  WorkspaceRegion normalization;
  std::size_t bytes{0};
};

SharedWorkspaceLayout MakeSharedWorkspaceLayout(std::size_t rows,
                                                bool native_projections,
                                                std::string* error) {
  constexpr unsigned __int128 kAlignment = 256;
  unsigned __int128 total = 0;
  bool overflow = false;
  const auto add = [&](unsigned __int128 bytes) {
    total = (total + kAlignment - 1U) & ~(kAlignment - 1U);
    const unsigned __int128 offset = total;
    total += bytes;
    if (offset > std::numeric_limits<std::size_t>::max() ||
        bytes > std::numeric_limits<std::size_t>::max() ||
        total > std::numeric_limits<std::size_t>::max()) {
      overflow = true;
      return WorkspaceRegion{};
    }
    return WorkspaceRegion{.offset = static_cast<std::size_t>(offset),
                           .bytes = static_cast<std::size_t>(bytes)};
  };
  const unsigned __int128 row_count = rows;
  const unsigned __int128 padded_rows =
      native_projections ? dit_ops::PaddedRows(rows) : rows;
  const unsigned __int128 bf16 = sizeof(std::uint16_t);
  const unsigned __int128 f32 = sizeof(float);
  const unsigned __int128 attention = padded_rows * kDitAttentionWidth;
  const unsigned __int128 activated = padded_rows * kDitFeedForwardSize;

  SharedWorkspaceLayout layout;
  layout.row_map = add(row_count * sizeof(std::uint32_t));
  layout.qkv_fc1 =
      add((native_projections ? attention
                              : std::max(attention * 3U, activated * 2U)) *
          bf16);
  layout.activated = add(activated * bf16);
  layout.query_modulation_mlp = add(attention * bf16);
  layout.key_modulation_attention = add(attention * bf16);
  layout.normalization = add(row_count * f32);
  if (overflow) {
    SetError(error, "MiniMax H3 shared DiT workspace size overflows");
    return {};
  }
  layout.bytes = static_cast<std::size_t>(total);
  return layout;
}

bool HasShape(const TensorDescriptor& descriptor,
              std::initializer_list<std::uint64_t> shape) {
  return descriptor.dtype == DType::kBFloat16 &&
         descriptor.shape ==
             std::vector<std::uint64_t>(shape.begin(), shape.end());
}

const TensorDescriptor* RequireTensor(
    const ModelInventory& inventory, std::string_view name,
    std::initializer_list<std::uint64_t> shape, std::string* error) {
  const TensorDescriptor* descriptor = inventory.FindTensor(name);
  if (descriptor == nullptr) {
    SetError(error, "MiniMax H3 DiT tensor is missing: " + std::string(name));
    return nullptr;
  }
  if (descriptor->phase != Phase::kDitCore || !HasShape(*descriptor, shape)) {
    SetError(error,
             "MiniMax H3 DiT tensor contract differs: " + std::string(name));
    return nullptr;
  }
  return descriptor;
}

class Bf16Gemm {
private:
  struct Plan {
    std::size_t batch;
    std::size_t rows;
    std::size_t columns;
    rocblas_int solution_index;
    bool selected;
  };

public:
  Bf16Gemm() {
    if (rocblas_create_handle(&handle_) != rocblas_status_success) {
      handle_ = nullptr;
      return;
    }
    (void)rocblas_set_atomics_mode(handle_, rocblas_atomics_not_allowed);
    plans_.reserve(4);
  }
  ~Bf16Gemm() {
    if (handle_ != nullptr) {
      (void)rocblas_destroy_handle(handle_);
    }
  }
  Bf16Gemm(const Bf16Gemm&) = delete;
  Bf16Gemm& operator=(const Bf16Gemm&) = delete;

  [[nodiscard]] std::size_t workspace_bytes() const noexcept {
    std::size_t bytes = 0;
    if (handle_ != nullptr)
      (void)rocblas_get_device_memory_size(handle_, &bytes);
    return bytes;
  }

  bool Prepare(std::size_t batch, std::size_t rows, std::size_t columns,
               std::string* error) {
    if (handle_ == nullptr || batch == 0 || rows == 0 || columns == 0 ||
        batch >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        rows >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        columns >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max())) {
      SetError(error, "invalid rocBLAS BF16 DiT matmul dimensions");
      return false;
    }
    if (FindPlan(batch, rows, columns) == nullptr) {
      plans_.push_back({batch, rows, columns,
                        PinnedBf16Solution(batch, rows, columns), false});
    }
    return true;
  }

  bool TrustPinnedSolution(std::size_t batch, std::size_t rows,
                           std::size_t columns, std::string* error) {
    if (!Prepare(batch, rows, columns, error)) {
      return false;
    }
    Plan* plan = FindPlan(batch, rows, columns);
    if (plan == nullptr) {
      SetError(error, "rocBLAS BF16 DiT plan lookup failed");
      return false;
    }
    plan->selected = true;
    return true;
  }

  bool SelectDeterministic(const std::uint16_t* weight,
                           const std::uint16_t* input, std::uint16_t* output,
                           std::uint16_t* reference,
                           unsigned long long* first_mismatch,
                           std::size_t batch, std::size_t rows,
                           std::size_t columns, hipStream_t stream,
                           std::string* error) {
    if (!Prepare(batch, rows, columns, error) ||
        rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "cannot prepare deterministic rocBLAS DiT solution");
      return false;
    }
    Plan* plan = FindPlan(batch, rows, columns);
    if (plan == nullptr) {
      SetError(error, "rocBLAS BF16 DiT plan lookup failed");
      return false;
    }
    const std::size_t output_elements = batch * rows;
    auto status = Execute(weight, input, output, batch, rows, columns,
                          plan->solution_index);
    if (status != rocblas_status_success) {
      // Solution indices belong to a rocBLAS database, not to a matrix
      // shape. Validate the current library's default when that database
      // no longer contains the previously qualified index.
      plan->solution_index = 0;
      status = Execute(weight, input, output, batch, rows, columns,
                       plan->solution_index);
      if (status != rocblas_status_success) {
        SetError(error, "rocBLAS BF16 DiT solution is unavailable: " +
                            std::to_string(static_cast<int>(status)));
        return false;
      }
    }
    hipError_t hip_status = hipMemcpyAsync(
        reference, output, output_elements * sizeof(std::uint16_t),
        hipMemcpyDeviceToDevice, stream);
    if (hip_status == hipSuccess &&
        Execute(weight, input, output, batch, rows, columns,
                plan->solution_index) != rocblas_status_success) {
      hip_status = hipErrorUnknown;
    }
    if (hip_status == hipSuccess) {
      hip_status = hipMemsetAsync(first_mismatch, 0xFF,
                                  sizeof(unsigned long long), stream);
    }
    if (hip_status == hipSuccess) {
      dit_ops::LaunchFirstMismatch(reference, output, output_elements,
                                   first_mismatch, stream);
      hip_status = hipPeekAtLastError();
    }
    unsigned long long host_mismatch = 0;
    if (hip_status == hipSuccess) {
      hip_status =
          hipMemcpyAsync(&host_mismatch, first_mismatch, sizeof(host_mismatch),
                         hipMemcpyDeviceToHost, stream);
    }
    if (hip_status == hipSuccess) {
      hip_status = hipStreamSynchronize(stream);
    }
    if (hip_status != hipSuccess) {
      SetError(error,
               HipError("validate pinned rocBLAS DiT solution", hip_status));
      return false;
    }
    if (host_mismatch != std::numeric_limits<unsigned long long>::max()) {
      SetError(error,
               "pinned gfx1151 rocBLAS BF16 DiT solution is not deterministic");
      return false;
    }
    plan->selected = true;
    return true;
  }

  bool Run(const std::uint16_t* weight, const std::uint16_t* input,
           std::uint16_t* output, std::size_t batch, std::size_t rows,
           std::size_t columns, hipStream_t stream, std::string* error) {
    Plan* plan = FindPlan(batch, rows, columns);
    if (plan == nullptr || !plan->selected) {
      SetError(error, "rocBLAS BF16 DiT solution was not pinned");
      return false;
    }
    if (rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "cannot set rocBLAS DiT stream");
      return false;
    }
    const rocblas_status status = Execute(weight, input, output, batch, rows,
                                          columns, plan->solution_index);
    if (status != rocblas_status_success) {
      SetError(error, "rocBLAS BF16 DiT matmul dispatch failed: " +
                          std::to_string(static_cast<int>(status)));
      return false;
    }
    return true;
  }

private:
  Plan* FindPlan(std::size_t batch, std::size_t rows, std::size_t columns) {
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
                         std::size_t columns,
                         rocblas_int solution_index) const {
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
        solution_index, 0);
  }

  rocblas_handle handle_{nullptr};
  std::vector<Plan> plans_;
};

bool CheckLaunch(std::string_view label, std::string* error) {
  const hipError_t status = hipPeekAtLastError();
  if (status == hipSuccess) {
    return true;
  }
  SetError(error, HipError(label, status));
  return false;
}

std::string FindFirstNonFinite(std::string_view name,
                               std::span<const std::uint16_t> values) {
  for (std::size_t index = 0; index < values.size(); ++index) {
    const std::uint32_t bits = static_cast<std::uint32_t>(values[index]) << 16U;
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    if (!std::isfinite(value)) {
      return std::string(name) + "[" + std::to_string(index) +
             "]=" + std::to_string(value);
    }
  }
  return {};
}

}  // namespace

struct DitBlockWorkspace::Impl {
  std::size_t rows{0};
  bool row_parallel_attention{true};
  SharedWorkspaceLayout layout;
  DeviceBuffer storage;
  DeviceBuffer rope_cos;
  DeviceBuffer rope_sin;
  DeviceBuffer silu_lookup;
  // For runs from host memory; device runs pass their own stream.
  hipStream_t stream{nullptr};
  hipEvent_t start_event{nullptr};
  hipEvent_t stop_event{nullptr};
  std::unique_ptr<Bf16Gemm> gemm;
  std::mutex gemm_setup_mutex;
  std::mutex rope_mutex;
  std::vector<std::uint16_t> rope_cos_host;
  std::vector<std::uint16_t> rope_sin_host;
  bool rope_prepared{false};
  std::atomic_bool accounting_claimed{false};

  ~Impl() {
    if (start_event != nullptr) {
      (void)hipEventDestroy(start_event);
    }
    if (stop_event != nullptr) {
      (void)hipEventDestroy(stop_event);
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }
};

DitBlockWorkspace::DitBlockWorkspace(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
DitBlockWorkspace::~DitBlockWorkspace() = default;

std::shared_ptr<DitBlockWorkspace> DitBlockWorkspace::Create(
    const DitBlockWorkspaceOptions& options, std::string* error) {
  if (options.rows == 0 || options.rows > kH3MaximumSequenceRows ||
      options.rows > std::numeric_limits<std::uint32_t>::max()) {
    SetError(error, "invalid MiniMax H3 shared DiT workspace options");
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->rows = options.rows;
  impl->row_parallel_attention = options.row_parallel_attention;
  if (!options.row_parallel_attention)
    impl->gemm = std::make_unique<Bf16Gemm>();
  int device = 0;
  if (!ValidateTarget(&device, error)) {
    return nullptr;
  }
  if (!options.row_parallel_attention &&
      options.rows > kMaximumScalarAttentionRows) {
    SetError(error, "MiniMax H3 scalar attention row limit exceeded");
    return nullptr;
  }
  impl->layout = MakeSharedWorkspaceLayout(
      options.rows, options.row_parallel_attention, error);
  const std::size_t rope_bytes =
      options.rows * kDitRopeHalf * sizeof(std::uint16_t);
  constexpr std::size_t kBf16SiluLookupBytes = (1ULL << 16U) * sizeof(float);
  if (impl->layout.bytes == 0 ||
      !impl->storage.Allocate(impl->layout.bytes, error) ||
      !impl->rope_cos.Allocate(rope_bytes, error) ||
      !impl->rope_sin.Allocate(rope_bytes, error) ||
      (options.row_parallel_attention &&
       !impl->silu_lookup.Allocate(kBf16SiluLookupBytes, error))) {
    return nullptr;
  }
  hipError_t status =
      hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking);
  if (status == hipSuccess) {
    status = hipEventCreate(&impl->start_event);
  }
  if (status == hipSuccess) {
    status = hipEventCreate(&impl->stop_event);
  }
  if (status != hipSuccess) {
    SetError(error, HipError("create MiniMax H3 DiT resources", status));
    return nullptr;
  }
  if (impl->silu_lookup.data() != nullptr) {
    dit_ops::LaunchBf16SiluLookup(impl->silu_lookup.As<float>(), impl->stream);
    status = hipPeekAtLastError();
    if (status == hipSuccess) {
      status = hipStreamSynchronize(impl->stream);
    }
    if (status != hipSuccess) {
      SetError(error, HipError("initialize H3 BF16 SiLU lookup", status));
      return nullptr;
    }
  }
  return std::shared_ptr<DitBlockWorkspace>(
      new DitBlockWorkspace(std::move(impl)));
}

std::size_t DitBlockWorkspace::rows() const noexcept {
  return impl_ == nullptr ? 0 : impl_->rows;
}

std::uint64_t DitBlockWorkspace::bytes() const noexcept {
  return impl_ == nullptr
             ? 0
             : impl_->storage.bytes() + impl_->rope_cos.bytes() +
                   impl_->rope_sin.bytes() + impl_->silu_lookup.bytes() +
                   (impl_->gemm ? impl_->gemm->workspace_bytes() : 0);
}

bool DitBlockWorkspace::PrepareRope(std::span<const std::uint16_t> rope_cos,
                                    std::span<const std::uint16_t> rope_sin,
                                    std::string* error) {
  if (impl_ == nullptr || rope_cos.size() != impl_->rows * kDitRopeHalf ||
      rope_sin.size() != rope_cos.size()) {
    SetError(error, "MiniMax H3 shared RoPE size differs from workspace");
    return false;
  }
  std::scoped_lock rope_lock(impl_->rope_mutex);
  if (impl_->rope_prepared) {
    if (!std::ranges::equal(impl_->rope_cos_host, rope_cos) ||
        !std::ranges::equal(impl_->rope_sin_host, rope_sin)) {
      SetError(error, "MiniMax H3 shared RoPE constants differ");
      return false;
    }
    return true;
  }
  impl_->rope_cos_host.assign(rope_cos.begin(), rope_cos.end());
  impl_->rope_sin_host.assign(rope_sin.begin(), rope_sin.end());
  hipError_t status = hipMemcpyAsync(impl_->rope_cos.data(), rope_cos.data(),
                                     rope_cos.size_bytes(),
                                     hipMemcpyHostToDevice, impl_->stream);
  if (status == hipSuccess) {
    status = hipMemcpyAsync(impl_->rope_sin.data(), rope_sin.data(),
                            rope_sin.size_bytes(), hipMemcpyHostToDevice,
                            impl_->stream);
  }
  const hipError_t synchronize = hipStreamSynchronize(impl_->stream);
  if (status == hipSuccess) {
    status = synchronize;
  }
  if (status != hipSuccess) {
    SetError(error, HipError("copy H3 DiT RoPE constants", status));
    return false;
  }
  impl_->rope_prepared = true;
  return true;
}

struct DitWeights::Impl {
  struct Block {
    std::size_t index{0};
    std::uint64_t bytes{0};
    DeviceBuffer norm1;
    DeviceBuffer norm2;
    DeviceBuffer qkv;
    DeviceBuffer query_norm;
    DeviceBuffer key_norm;
    DeviceBuffer output;
    DeviceBuffer fc1;
    DeviceBuffer fc2;
  };

  bool packed{true};
  std::vector<Block> blocks;
  std::uint64_t bytes{0};

  const Block* Find(std::size_t index) const {
    const auto found = std::ranges::find(blocks, index, &Block::index);
    return found == blocks.end() ? nullptr : &*found;
  }

  bool Load(const ModelInventory& inventory, WeightLoader& loader, Block* block,
            const CancellationToken* cancellation, std::string* error) {
    const std::string prefix = "blocks." + std::to_string(block->index) + ".";
    const auto load = [&](std::string_view name,
                          std::initializer_list<std::uint64_t> shape,
                          DeviceBuffer* buffer) {
      const TensorDescriptor* descriptor =
          RequireTensor(inventory, prefix + std::string(name), shape, error);
      if (descriptor == nullptr ||
          !buffer->Allocate(static_cast<std::size_t>(descriptor->payload_bytes),
                            error) ||
          !loader.Load(*descriptor, buffer->data(), cancellation, error)) {
        return false;
      }
      block->bytes += descriptor->payload_bytes;
      return true;
    };
    return load("norm1.weight", {kDitHiddenSize}, &block->norm1) &&
           load("norm2.weight", {kDitHiddenSize}, &block->norm2) &&
           load("attn.qkv_proj.weight",
                {kDitAttentionWidth * 3U, kDitHiddenSize}, &block->qkv) &&
           load("attn.q_norm.weight", {kDitHeadDimension},
                &block->query_norm) &&
           load("attn.k_norm.weight", {kDitHeadDimension}, &block->key_norm) &&
           load("attn.out_proj.weight", {kDitHiddenSize, kDitAttentionWidth},
                &block->output) &&
           load("mlp.fc1.weight", {kDitFeedForwardSize * 2U, kDitHiddenSize},
                &block->fc1) &&
           load("mlp.fc2.weight", {kDitHiddenSize, kDitFeedForwardSize},
                &block->fc2);
  }

  // Adds LoRA updates to a loaded block that is not packed yet.
  static bool Fold(LoraFold& fold, Block* block, std::string* error) {
    const std::string prefix = "blocks." + std::to_string(block->index) + ".";
    const auto apply = [&](const char* name, DeviceBuffer& weight) {
      return fold.Apply(prefix + name, weight.As<std::uint16_t>(), error);
    };
    return apply("attn.qkv_proj.weight", block->qkv) &&
           apply("attn.out_proj.weight", block->output) &&
           apply("mlp.fc1.weight", block->fc1) &&
           apply("mlp.fc2.weight", block->fc2);
  }

  // Packs the projections of one block after another. Every weight goes into
  // the previous allocation of its size, so one spare per size suffices.
  class Packer {
  public:
    ~Packer() {
      if (stream_ != nullptr) {
        (void)hipStreamSynchronize(stream_);
        (void)hipStreamDestroy(stream_);
      }
    }

    bool Pack(Block* block, std::string* error) {
      if (stream_ == nullptr) {
        const hipError_t status =
            hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking);
        if (status != hipSuccess) {
          SetError(error, HipError("create H3 weight packing stream", status));
          return false;
        }
      }
      return Launch(
                 &block->qkv,
                 [&](const std::uint16_t* source, std::uint16_t* target) {
                   dit_ops::LaunchPackQkvWeights(source, target, stream_);
                 },
                 error) &&
             LaunchDense(&block->output, kDitHiddenSize, kDitAttentionWidth,
                         error) &&
             Launch(
                 &block->fc1,
                 [&](const std::uint16_t* source, std::uint16_t* target) {
                   dit_ops::LaunchPackFfnUpWeights(source, target, stream_);
                 },
                 error) &&
             LaunchDense(&block->fc2, kDitHiddenSize, kDitFeedForwardSize,
                         error);
    }

    bool Finish(std::string* error) {
      const hipError_t status =
          stream_ == nullptr ? hipSuccess : hipStreamSynchronize(stream_);
      if (status != hipSuccess) {
        SetError(error, HipError("pack H3 projection weights", status));
        return false;
      }
      return true;
    }

  private:
    template<typename Launcher>
    bool Launch(DeviceBuffer* weight, const Launcher& launch,
                std::string* error) {
      DeviceBuffer& spare = spares_[weight->bytes()];
      if (spare.bytes() == 0 && !spare.Allocate(weight->bytes(), error)) {
        return false;
      }
      launch(weight->As<std::uint16_t>(), spare.As<std::uint16_t>());
      std::swap(*weight, spare);
      const hipError_t status = hipPeekAtLastError();
      if (status != hipSuccess) {
        SetError(error, HipError("pack H3 projection weights", status));
        return false;
      }
      return true;
    }

    bool LaunchDense(DeviceBuffer* weight, std::size_t columns,
                     std::size_t channels, std::string* error) {
      return Launch(
          weight,
          [&](const std::uint16_t* source, std::uint16_t* target) {
            dit_ops::LaunchPackDense(source, target, columns, channels,
                                     stream_);
          },
          error);
    }

    std::map<std::size_t, DeviceBuffer> spares_;
    hipStream_t stream_{nullptr};
  };
};

DitWeights::DitWeights(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
DitWeights::~DitWeights() = default;

bool DitWeights::Holds(std::span<const std::size_t> blocks,
                       bool row_parallel_attention) const noexcept {
  return impl_->packed == row_parallel_attention &&
         std::ranges::all_of(blocks, [this](std::size_t block) {
           return impl_->Find(block) != nullptr;
         });
}

std::uint64_t DitWeights::bytes() const noexcept {
  return impl_->bytes;
}

std::shared_ptr<const DitWeights> DitWeights::Load(
    const ModelInventory& inventory, WeightLoader& loader,
    std::span<const std::size_t> blocks, bool row_parallel_attention,
    const CancellationToken* cancellation, std::string* error, LoraFold* fold) {
  auto impl = std::make_unique<Impl>();
  impl->packed = row_parallel_attention;
  impl->blocks.resize(blocks.size());
  Impl::Packer packer;
  const auto prepare = [&](Impl::Block* block) {
    return (fold == nullptr || Impl::Fold(*fold, block, error)) &&
           (!impl->packed || packer.Pack(block, error));
  };
  const WeightLoader::Drain drain(loader);
  // Prepares every block but the newest, which the disk is still reading.
  std::uint64_t loaded = loader.Position();
  for (std::size_t index = 0; index < blocks.size(); ++index) {
    Impl::Block& block = impl->blocks[index];
    block.index = blocks[index];
    if (!impl->Load(inventory, loader, &block, cancellation, error)) {
      return nullptr;
    }
    impl->bytes += block.bytes;
    const std::uint64_t queued = loader.Position();
    if (index != 0 &&
        (!loader.Wait(loaded, error) || !prepare(&impl->blocks[index - 1U]))) {
      return nullptr;
    }
    loaded = queued;
  }
  if (!loader.Finish(error) ||
      (!blocks.empty() && !prepare(&impl->blocks.back())) ||
      !packer.Finish(error)) {
    return nullptr;
  }
  return std::shared_ptr<const DitWeights>(new DitWeights(std::move(impl)));
}

struct DitBlockSession::Impl {
  std::size_t block_index{0};
  std::size_t rows{0};
  std::size_t modulation_rows{0};
  // Fused WMMA projections. The scalar reference attention keeps rocBLAS.
  bool native_projections{true};
  int device{0};
  // The workspace's.
  hipStream_t stream{nullptr};
  hipEvent_t start_event{nullptr};
  hipEvent_t stop_event{nullptr};
  Bf16Gemm* gemm{nullptr};
  std::shared_ptr<DitBlockWorkspace> workspace;

  std::shared_ptr<const DitWeights> weights_owner;
  const DitWeights::Impl::Block* weights{nullptr};

  DeviceBuffer hidden;
  DeviceBuffer modulation;
  DeviceBuffer row_map;
  DeviceBuffer rope_cos;
  DeviceBuffer rope_sin;
  DeviceBuffer modulation_attention;
  DeviceBuffer qkv;
  DeviceBuffer query;
  DeviceBuffer key;
  DeviceBuffer value;
  DeviceBuffer normalization_factors;
  DeviceBuffer attention_heads;
  DeviceBuffer attention_output;
  DeviceBuffer gated_attention;
  DeviceBuffer modulation_mlp;
  DeviceBuffer fc1;
  DeviceBuffer activated;
  DeviceBuffer mlp_output;
  DeviceBuffer block_output;
  DeviceBuffer gemm_reference;
  DeviceBuffer gemm_first_mismatch;
  const float* silu_lookup{nullptr};

  std::uint64_t activation_bytes{0};
  std::uint64_t gemm_plan_validations{0};
  double load_ms{0.0};
  bool modulation_prepared{false};
};

DitBlockSession::DitBlockSession(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
DitBlockSession::~DitBlockSession() = default;
DitBlockSession::DitBlockSession(DitBlockSession&&) noexcept = default;
DitBlockSession& DitBlockSession::operator=(DitBlockSession&&) noexcept =
    default;

std::unique_ptr<DitBlockSession> DitBlockSession::Create(
    const ModelInventory& inventory, const DitBlockOptions& options,
    const CancellationToken* cancellation, std::string* error) {
  const auto load_begin = Clock::now();
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 DiT session creation cancelled");
    return nullptr;
  }
  const auto loader = WeightLoader::Create(inventory, error);
  if (loader == nullptr) {
    return nullptr;
  }
  auto weights =
      DitWeights::Load(inventory, *loader, {&options.block_index, 1},
                       options.row_parallel_attention, cancellation, error);
  if (weights == nullptr) {
    return nullptr;
  }
  const double load_ms = Milliseconds(load_begin, Clock::now());
  auto session = Create(options, nullptr, std::move(weights), error);
  if (session != nullptr) {
    session->impl_->load_ms = load_ms;
  }
  return session;
}

std::unique_ptr<DitBlockSession> DitBlockSession::Create(
    const DitBlockOptions& options,
    std::shared_ptr<DitBlockWorkspace> workspace,
    std::shared_ptr<const DitWeights> weights, std::string* error) {
  if (options.block_index >= kDitBlocks || options.rows == 0 ||
      options.rows > kH3MaximumSequenceRows ||
      options.rows > std::numeric_limits<std::uint32_t>::max() ||
      options.modulation_rows == 0 ||
      options.modulation_rows > std::numeric_limits<std::uint32_t>::max()) {
    SetError(error, "invalid MiniMax H3 DiT block options");
    return nullptr;
  }

  auto impl = std::make_unique<Impl>();
  impl->block_index = options.block_index;
  impl->rows = options.rows;
  impl->modulation_rows = options.modulation_rows;
  impl->native_projections = options.row_parallel_attention;
  impl->weights =
      weights == nullptr || weights->impl_->packed != impl->native_projections
          ? nullptr
          : weights->impl_->Find(options.block_index);
  if (impl->weights == nullptr) {
    SetError(error, "MiniMax H3 DiT block weights are not loaded");
    return nullptr;
  }
  impl->weights_owner = std::move(weights);
  if (!ValidateTarget(&impl->device, error)) {
    return nullptr;
  }
  if (!options.row_parallel_attention &&
      options.rows > kMaximumScalarAttentionRows) {
    SetError(error, "MiniMax H3 scalar attention row limit exceeded");
    return nullptr;
  }
  if (workspace != nullptr) {
    const DitBlockWorkspace::Impl* workspace_impl = workspace->impl_.get();
    if (workspace_impl == nullptr || workspace_impl->rows != options.rows ||
        workspace_impl->row_parallel_attention !=
            options.row_parallel_attention) {
      SetError(error, "MiniMax H3 shared DiT workspace contract differs");
      return nullptr;
    }
    impl->workspace = std::move(workspace);
  } else {
    impl->workspace = DitBlockWorkspace::Create(
        {.rows = options.rows,
         .row_parallel_attention = options.row_parallel_attention},
        error);
    if (impl->workspace == nullptr) {
      return nullptr;
    }
  }

  const auto bf16_bytes = [](std::size_t elements) {
    return elements * sizeof(std::uint16_t);
  };
  // Projection operands are padded to whole tiles.
  const std::size_t padded_rows = impl->native_projections
                                      ? dit_ops::PaddedRows(options.rows)
                                      : options.rows;
  const std::size_t hidden_elements = options.rows * kDitHiddenSize;
  const std::size_t modulated_elements = padded_rows * kDitHiddenSize;
  const std::size_t attention_elements = padded_rows * kDitAttentionWidth;
  const std::size_t qkv_elements =
      impl->native_projections ? attention_elements : attention_elements * 3U;
  const std::size_t normalization_factor_elements = options.rows;
  const std::size_t fc1_elements =
      impl->native_projections ? hidden_elements
                               : options.rows * kDitFeedForwardSize * 2U;
  const std::size_t activated_elements = padded_rows * kDitFeedForwardSize;
  const std::size_t modulation_elements =
      options.modulation_rows * kDitModulationSlots * kDitHiddenSize;
  const std::size_t rope_elements = options.rows * kDitRopeHalf;
  const auto allocate_private = [&](DeviceBuffer* buffer, std::size_t bytes) {
    if (!buffer->Allocate(bytes, error)) {
      return false;
    }
    impl->activation_bytes += bytes;
    return true;
  };
  DitBlockWorkspace::Impl* workspace_impl = impl->workspace->impl_.get();
  impl->stream = workspace_impl->stream;
  impl->start_event = workspace_impl->start_event;
  impl->stop_event = workspace_impl->stop_event;
  impl->gemm = workspace_impl->gemm.get();
  impl->silu_lookup = workspace_impl->silu_lookup.As<float>();
  const auto alias_region = [&](DeviceBuffer* buffer,
                                const WorkspaceRegion& region,
                                std::size_t bytes, std::size_t offset = 0) {
    if (workspace_impl == nullptr ||
        region.offset > workspace_impl->storage.bytes() ||
        region.bytes > workspace_impl->storage.bytes() - region.offset ||
        offset > region.bytes || bytes > region.bytes - offset) {
      SetError(error, "MiniMax H3 shared DiT workspace is undersized");
      return false;
    }
    buffer->Alias(static_cast<std::byte*>(workspace_impl->storage.data()) +
                      region.offset + offset,
                  bytes);
    return true;
  };
  const SharedWorkspaceLayout& layout = workspace_impl->layout;
  // Before the MLP, its activation allocation holds the input residual and V
  // in disjoint regions (H + attention_width <= feed_forward_width). After
  // attention, K becomes the gated residual. Native projections add their
  // output to the residual; only a diagnostic copy of the attention output
  // takes the place of Q. Dead QKV storage holds the branch outputs otherwise.
  // No extra full-sequence state or value/output allocation is needed.
  static_assert(kDitHiddenSize + kDitAttentionWidth <= kDitFeedForwardSize);
  if (!alias_region(&impl->hidden, layout.activated,
                    bf16_bytes(hidden_elements)) ||
      (options.modulation == nullptr &&
       !allocate_private(&impl->modulation, bf16_bytes(modulation_elements))) ||
      !alias_region(&impl->row_map, layout.row_map,
                    options.rows * sizeof(std::uint32_t)) ||
      !alias_region(&impl->modulation_attention,
                    impl->native_projections ? layout.qkv_fc1
                                             : layout.key_modulation_attention,
                    bf16_bytes(modulated_elements)) ||
      !alias_region(&impl->qkv, layout.qkv_fc1, bf16_bytes(qkv_elements)) ||
      !alias_region(&impl->query, layout.query_modulation_mlp,
                    bf16_bytes(attention_elements)) ||
      !alias_region(&impl->key, layout.key_modulation_attention,
                    bf16_bytes(attention_elements)) ||
      !alias_region(&impl->value, layout.activated,
                    bf16_bytes(attention_elements),
                    bf16_bytes(hidden_elements)) ||
      !alias_region(&impl->normalization_factors, layout.normalization,
                    normalization_factor_elements * sizeof(float)) ||
      !alias_region(&impl->attention_heads, layout.qkv_fc1,
                    bf16_bytes(attention_elements)) ||
      !alias_region(
          &impl->attention_output,
          impl->native_projections ? layout.query_modulation_mlp
                                   : layout.qkv_fc1,
          bf16_bytes(hidden_elements),
          impl->native_projections ? 0 : bf16_bytes(attention_elements)) ||
      !alias_region(&impl->gated_attention, layout.key_modulation_attention,
                    bf16_bytes(hidden_elements)) ||
      !alias_region(&impl->modulation_mlp, layout.query_modulation_mlp,
                    bf16_bytes(modulated_elements)) ||
      !alias_region(&impl->fc1, layout.qkv_fc1, bf16_bytes(fc1_elements)) ||
      !alias_region(&impl->activated, layout.activated,
                    bf16_bytes(activated_elements)) ||
      !alias_region(&impl->mlp_output, layout.qkv_fc1,
                    bf16_bytes(hidden_elements)) ||
      !alias_region(&impl->block_output, layout.key_modulation_attention,
                    bf16_bytes(hidden_elements))) {
    return nullptr;
  }
  if (options.modulation != nullptr) {
    impl->modulation.Alias(const_cast<std::uint16_t*>(options.modulation),
                           bf16_bytes(modulation_elements));
    impl->modulation_prepared = true;
  }
  impl->rope_cos.Alias(workspace_impl->rope_cos.data(),
                       bf16_bytes(rope_elements));
  impl->rope_sin.Alias(workspace_impl->rope_sin.data(),
                       bf16_bytes(rope_elements));
  if (!impl->native_projections && options.validate_gemm_plans &&
      (!allocate_private(&impl->gemm_reference,
                         bf16_bytes(std::max(fc1_elements, qkv_elements))) ||
       !allocate_private(&impl->gemm_first_mismatch,
                         sizeof(unsigned long long)))) {
    return nullptr;
  }
  // Weight uploads remain parallel; the shared handle's plan setup,
  // accounting and first-block validation are serialized.
  std::scoped_lock gemm_setup_lock(workspace_impl->gemm_setup_mutex);
  if (!workspace_impl->accounting_claimed.exchange(true,
                                                   std::memory_order_acq_rel)) {
    impl->activation_bytes += impl->workspace->bytes();
  }
  if (impl->native_projections) {
    return std::unique_ptr<DitBlockSession>(
        new DitBlockSession(std::move(impl)));
  }
  if (!impl->gemm->Prepare(options.rows, kDitAttentionWidth * 3U,
                           kDitHiddenSize, error) ||
      !impl->gemm->Prepare(options.rows, kDitHiddenSize, kDitAttentionWidth,
                           error) ||
      !impl->gemm->Prepare(options.rows, kDitFeedForwardSize * 2U,
                           kDitHiddenSize, error) ||
      !impl->gemm->Prepare(options.rows, kDitHiddenSize, kDitFeedForwardSize,
                           error)) {
    return nullptr;
  }
  if (options.validate_gemm_plans) {
    // Validate each fixed orientation once, on the first selected block.
    const auto fill = [&](DeviceBuffer* buffer, std::uint32_t seed) {
      dit_ops::LaunchFillBf16Pattern(buffer->As<std::uint16_t>(),
                                     buffer->bytes() / sizeof(std::uint16_t),
                                     seed, impl->stream);
      return hipPeekAtLastError() == hipSuccess;
    };
    if (!fill(&impl->hidden, 0x169001U) ||
        !fill(&impl->attention_heads, 0x169002U) ||
        !fill(&impl->modulation_mlp, 0x169003U) ||
        !fill(&impl->activated, 0x169004U) ||
        !impl->gemm->SelectDeterministic(
            impl->weights->qkv.As<std::uint16_t>(),
            impl->hidden.As<std::uint16_t>(), impl->qkv.As<std::uint16_t>(),
            impl->gemm_reference.As<std::uint16_t>(),
            impl->gemm_first_mismatch.As<unsigned long long>(), options.rows,
            kDitAttentionWidth * 3U, kDitHiddenSize, impl->stream, error) ||
        !impl->gemm->SelectDeterministic(
            impl->weights->output.As<std::uint16_t>(),
            impl->attention_heads.As<std::uint16_t>(),
            impl->attention_output.As<std::uint16_t>(),
            impl->gemm_reference.As<std::uint16_t>(),
            impl->gemm_first_mismatch.As<unsigned long long>(), options.rows,
            kDitHiddenSize, kDitAttentionWidth, impl->stream, error) ||
        !impl->gemm->SelectDeterministic(
            impl->weights->fc1.As<std::uint16_t>(),
            impl->modulation_mlp.As<std::uint16_t>(),
            impl->fc1.As<std::uint16_t>(),
            impl->gemm_reference.As<std::uint16_t>(),
            impl->gemm_first_mismatch.As<unsigned long long>(), options.rows,
            kDitFeedForwardSize * 2U, kDitHiddenSize, impl->stream, error) ||
        !impl->gemm->SelectDeterministic(
            impl->weights->fc2.As<std::uint16_t>(),
            impl->activated.As<std::uint16_t>(),
            impl->mlp_output.As<std::uint16_t>(),
            impl->gemm_reference.As<std::uint16_t>(),
            impl->gemm_first_mismatch.As<unsigned long long>(), options.rows,
            kDitHiddenSize, kDitFeedForwardSize, impl->stream, error)) {
      return nullptr;
    }
    const hipError_t status = hipStreamSynchronize(impl->stream);
    if (status != hipSuccess) {
      SetError(error, HipError("validate MiniMax H3 DiT GEMMs", status));
      return nullptr;
    }
    impl->gemm_plan_validations = 4;
    impl->activation_bytes -=
        impl->gemm_reference.bytes() + impl->gemm_first_mismatch.bytes();
    impl->gemm_reference.Reset();
    impl->gemm_first_mismatch.Reset();
  } else if (!impl->gemm->TrustPinnedSolution(options.rows,
                                              kDitAttentionWidth * 3U,
                                              kDitHiddenSize, error) ||
             !impl->gemm->TrustPinnedSolution(options.rows, kDitHiddenSize,
                                              kDitAttentionWidth, error) ||
             !impl->gemm->TrustPinnedSolution(options.rows,
                                              kDitFeedForwardSize * 2U,
                                              kDitHiddenSize, error) ||
             !impl->gemm->TrustPinnedSolution(options.rows, kDitHiddenSize,
                                              kDitFeedForwardSize, error)) {
    return nullptr;
  }
  return std::unique_ptr<DitBlockSession>(new DitBlockSession(std::move(impl)));
}

bool DitBlockSession::PrepareConstants(
    std::span<const std::uint16_t> modulation,
    std::span<const std::uint16_t> rope_cos,
    std::span<const std::uint16_t> rope_sin,
    const CancellationToken* cancellation, std::string* error) {
  if (impl_ == nullptr || !impl_->modulation.owned()) {
    SetError(error, "invalid MiniMax H3 DiT constant preparation");
    return false;
  }
  const std::size_t modulation_elements =
      impl_->modulation_rows * kDitModulationSlots * kDitHiddenSize;
  const std::size_t rope_elements = impl_->rows * kDitRopeHalf;
  if (modulation.size() != modulation_elements ||
      rope_cos.size() != rope_elements || rope_sin.size() != rope_elements) {
    SetError(error, "MiniMax H3 DiT constant tensor size differs from session");
    return false;
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 DiT constant preparation cancelled");
    return false;
  }
  hipError_t status = hipMemcpyAsync(impl_->modulation.data(),
                                     modulation.data(), modulation.size_bytes(),
                                     hipMemcpyHostToDevice, impl_->stream);
  const hipError_t synchronize = hipStreamSynchronize(impl_->stream);
  if (status == hipSuccess) {
    status = synchronize;
  }
  if (status != hipSuccess) {
    SetError(error, HipError("copy H3 DiT modulation constant", status));
    return false;
  }
  impl_->modulation_prepared = true;
  return impl_->workspace->PrepareRope(rope_cos, rope_sin, error);
}

bool DitBlockSession::RunPrepared(const DitPreparedInput& input,
                                  const CancellationToken* cancellation,
                                  std::span<std::uint16_t> output,
                                  DitBlockTelemetry* telemetry,
                                  std::string* error) {
  return RunInternal(input, cancellation, {}, {}, {}, output, telemetry, error);
}

bool DitBlockSession::RunPreparedDevice(
    const std::uint16_t* hidden_device, const std::uint32_t* row_map_device,
    std::uint16_t* output_device, void* stream, bool input_rms_prepared,
    bool output_rms_required, const CancellationToken* cancellation,
    DitBlockTelemetry* telemetry, std::string* error) {
  if (hidden_device == nullptr || row_map_device == nullptr ||
      output_device == nullptr || stream == nullptr) {
    SetError(error, "invalid MiniMax H3 DiT device run arguments");
    return false;
  }
  return RunInternal({}, cancellation, {}, {}, {}, {}, telemetry, error,
                     hidden_device, row_map_device, output_device, stream,
                     input_rms_prepared, output_rms_required);
}

bool DitBlockSession::Run(const DitBlockInput& input,
                          const CancellationToken* cancellation,
                          DitBlockRetained* retained,
                          DitBlockTelemetry* telemetry, std::string* error) {
  if (impl_ == nullptr || retained == nullptr || telemetry == nullptr) {
    SetError(error, "invalid MiniMax H3 DiT run arguments");
    return false;
  }
  const std::size_t hidden_elements = impl_->rows * kDitHiddenSize;
  if (input.hidden.size() != hidden_elements ||
      input.row_map.size() != impl_->rows ||
      !PrepareConstants(input.modulation, input.rope_cos, input.rope_sin,
                        cancellation, error)) {
    if (error != nullptr && error->empty()) {
      *error = "MiniMax H3 DiT input tensor size differs from session";
    }
    return false;
  }
  retained->rows = impl_->rows;
  retained->width = kDitHiddenSize;
  retained->modulation_attention.resize(hidden_elements);
  retained->attention_output.resize(hidden_elements);
  retained->modulation_mlp.resize(hidden_elements);
  retained->block_output.resize(hidden_elements);
  return RunInternal({input.hidden, input.row_map}, cancellation,
                     retained->modulation_attention, retained->attention_output,
                     retained->modulation_mlp, retained->block_output,
                     telemetry, error);
}

bool DitBlockSession::RunInternal(
    const DitPreparedInput& input, const CancellationToken* cancellation,
    std::span<std::uint16_t> modulation_attention,
    std::span<std::uint16_t> attention_output,
    std::span<std::uint16_t> modulation_mlp,
    std::span<std::uint16_t> block_output, DitBlockTelemetry* telemetry,
    std::string* error, const std::uint16_t* hidden_device,
    const std::uint32_t* row_map_device, std::uint16_t* output_device,
    void* external_stream, bool input_rms_prepared, bool output_rms_required) {
  if (impl_ == nullptr || telemetry == nullptr || !impl_->modulation_prepared ||
      !impl_->workspace->impl_->rope_prepared) {
    SetError(error, "MiniMax H3 DiT constants are not prepared");
    return false;
  }
  const bool device_run = external_stream != nullptr;
  const std::size_t hidden_elements = impl_->rows * kDitHiddenSize;
  const auto valid_optional = [&](std::span<std::uint16_t> values) {
    return values.empty() || values.size() == hidden_elements;
  };
  if ((!device_run && (input.hidden.size() != hidden_elements ||
                       input.row_map.size() != impl_->rows ||
                       block_output.size() != hidden_elements)) ||
      (device_run && (hidden_device == nullptr || row_map_device == nullptr ||
                      output_device == nullptr)) ||
      !valid_optional(modulation_attention) ||
      !valid_optional(attention_output) || !valid_optional(modulation_mlp) ||
      (device_run &&
       (!modulation_attention.empty() || !attention_output.empty() ||
        !modulation_mlp.empty() || !block_output.empty()))) {
    SetError(error, "MiniMax H3 DiT prepared input size differs from session");
    return false;
  }
  if (!device_run) {
    for (const std::uint32_t row : input.row_map) {
      if (row >= impl_->modulation_rows) {
        SetError(error, "MiniMax H3 DiT row map exceeds modulation rows");
        return false;
      }
    }
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 DiT block cancelled before submission");
    return false;
  }

  *telemetry = {};
  telemetry->weight_bytes = impl_->weights->bytes;
  telemetry->activation_bytes = impl_->activation_bytes;
  telemetry->gemm_workspace_bytes =
      impl_->gemm ? impl_->gemm->workspace_bytes() : 0;
  telemetry->load_ms = impl_->load_ms;
  telemetry->scratch_address =
      reinterpret_cast<std::uintptr_t>(impl_->qkv.data());

  const auto copy = [&](void* target, const void* source, std::size_t bytes,
                        hipMemcpyKind kind, std::string_view label) {
    const hipError_t status =
        hipMemcpyAsync(target, source, bytes, kind, impl_->stream);
    if (status != hipSuccess) {
      SetError(error, HipError(label, status));
      return false;
    }
    return true;
  };
  if (!device_run) {
    if (!copy(impl_->hidden.data(), input.hidden.data(),
              input.hidden.size_bytes(), hipMemcpyHostToDevice,
              "copy H3 DiT hidden") ||
        !copy(impl_->row_map.data(), input.row_map.data(),
              input.row_map.size_bytes(), hipMemcpyHostToDevice,
              "copy H3 DiT row map")) {
      return false;
    }
  }

  const auto rows = static_cast<std::uint32_t>(impl_->rows);
  const hipStream_t run_stream =
      device_run ? static_cast<hipStream_t>(external_stream) : impl_->stream;
  const auto snapshot = [&](std::span<std::uint16_t> target,
                            const DeviceBuffer& source,
                            std::string_view label) {
    if (target.empty()) {
      return true;
    }
    const hipError_t status =
        hipMemcpyAsync(target.data(), source.data(), target.size_bytes(),
                       hipMemcpyDeviceToHost, run_stream);
    if (status != hipSuccess) {
      SetError(error, HipError(label, status));
      return false;
    }
    return true;
  };
  const std::uint16_t* hidden =
      device_run ? hidden_device : impl_->hidden.As<std::uint16_t>();
  const std::uint32_t* row_map =
      device_run ? row_map_device : impl_->row_map.As<std::uint32_t>();
  std::uint16_t* block_target =
      device_run ? output_device : impl_->block_output.As<std::uint16_t>();
  if (!device_run &&
      hipEventRecord(impl_->start_event, run_stream) != hipSuccess) {
    SetError(error, "cannot record MiniMax H3 DiT start event");
    return false;
  }
  if (impl_->native_projections) {
    dit_ops::LaunchPackedAttentionAdaLn(
        hidden, impl_->weights->norm1.As<std::uint16_t>(),
        impl_->modulation.As<std::uint16_t>(), row_map,
        impl_->modulation_attention.As<std::uint16_t>(), rows, run_stream);
    if (!modulation_attention.empty()) {
      dit_ops::LaunchUnpackDense(
          impl_->modulation_attention.As<std::uint16_t>(),
          impl_->query.As<std::uint16_t>(), rows, kDitHiddenSize, run_stream);
      if (!snapshot(modulation_attention, impl_->query,
                    "snapshot H3 packed attention modulation"))
        return false;
    }
    dit_ops::LaunchQkv(impl_->weights->qkv.As<std::uint16_t>(),
                       impl_->modulation_attention.As<std::uint16_t>(),
                       impl_->weights->query_norm.As<std::uint16_t>(),
                       impl_->weights->key_norm.As<std::uint16_t>(),
                       impl_->rope_cos.As<std::uint16_t>(),
                       impl_->rope_sin.As<std::uint16_t>(),
                       impl_->query.As<std::uint16_t>(),
                       impl_->key.As<std::uint16_t>(),
                       impl_->value.As<std::uint16_t>(), rows, run_stream);
    if (!CheckLaunch("H3 fused QKV projection/norm/RoPE", error))
      return false;
  } else {
    if (input_rms_prepared) {
      dit_ops::LaunchAdaLnApplyPrepared(
          hidden, impl_->weights->norm1.As<std::uint16_t>(),
          impl_->modulation.As<std::uint16_t>(), row_map,
          impl_->normalization_factors.As<float>(),
          impl_->modulation_attention.As<std::uint16_t>(), rows, kDitHiddenSize,
          kDitModulationSlots, 0, 1, run_stream);
    } else {
      dit_ops::LaunchAdaLnSplit(
          hidden, impl_->weights->norm1.As<std::uint16_t>(),
          impl_->modulation.As<std::uint16_t>(), row_map,
          impl_->normalization_factors.As<float>(),
          impl_->modulation_attention.As<std::uint16_t>(), rows, kDitHiddenSize,
          kDitModulationSlots, 0, 1, kDitNormEpsilon, run_stream);
    }
    if (!CheckLaunch("H3 DiT attention AdaLN", error) ||
        !snapshot(modulation_attention, impl_->modulation_attention,
                  "snapshot H3 DiT attention modulation") ||
        !impl_->gemm->Run(impl_->weights->qkv.As<std::uint16_t>(),
                          impl_->modulation_attention.As<std::uint16_t>(),
                          impl_->qkv.As<std::uint16_t>(), impl_->rows,
                          kDitAttentionWidth * 3U, kDitHiddenSize, run_stream,
                          error)) {
      return false;
    }
    dit_ops::LaunchGroupedQkvNormRope(
        impl_->qkv.As<std::uint16_t>(),
        impl_->weights->query_norm.As<std::uint16_t>(),
        impl_->weights->key_norm.As<std::uint16_t>(),
        impl_->rope_cos.As<std::uint16_t>(),
        impl_->rope_sin.As<std::uint16_t>(), impl_->query.As<std::uint16_t>(),
        impl_->key.As<std::uint16_t>(), impl_->value.As<std::uint16_t>(), rows,
        kDitAttentionHeads, kDitHeadDimension, kDitRopeHalf, kDitNormEpsilon,
        run_stream);
    if (!CheckLaunch("H3 DiT grouped QKV norm/RoPE", error)) {
      return false;
    }
  }
  if (impl_->native_projections) {
    dit_ops::LaunchWmmaAttention(impl_->query.As<std::uint16_t>(),
                                 impl_->key.As<std::uint16_t>(),
                                 impl_->value.As<std::uint16_t>(),
                                 impl_->attention_heads.As<std::uint16_t>(),
                                 rows, kDitAttentionHeads, run_stream);
  } else {
    dit_ops::LaunchFullAttention(
        impl_->query.As<std::uint16_t>(), impl_->key.As<std::uint16_t>(),
        impl_->value.As<std::uint16_t>(),
        impl_->attention_heads.As<std::uint16_t>(), rows, kDitAttentionHeads,
        kDitHeadDimension,
        1.0F / std::sqrt(static_cast<float>(kDitHeadDimension)), run_stream,
        false);
  }
  if (!CheckLaunch("H3 DiT full SDPA", error))
    return false;
  if (impl_->native_projections) {
    if (!attention_output.empty()) {
      dit_ops::LaunchAttentionBranch(
          impl_->weights->output.As<std::uint16_t>(),
          impl_->attention_heads.As<std::uint16_t>(),
          impl_->attention_output.As<std::uint16_t>(), rows, run_stream);
      if (!CheckLaunch("H3 DiT attention output diagnostic", error) ||
          !snapshot(attention_output, impl_->attention_output,
                    "snapshot H3 DiT attention output"))
        return false;
    }
    dit_ops::LaunchAttentionOutput(
        impl_->weights->output.As<std::uint16_t>(),
        impl_->attention_heads.As<std::uint16_t>(), hidden,
        impl_->modulation.As<std::uint16_t>(), row_map,
        impl_->gated_attention.As<std::uint16_t>(), rows, run_stream);
    dit_ops::LaunchPackedMlpAdaLn(
        impl_->gated_attention.As<std::uint16_t>(),
        impl_->weights->norm2.As<std::uint16_t>(),
        impl_->modulation.As<std::uint16_t>(), row_map,
        impl_->modulation_mlp.As<std::uint16_t>(), rows, run_stream);
    if (!CheckLaunch("H3 DiT attention residual and MLP AdaLN", error))
      return false;
    // AdaLN and SwiGLU write directly in the native projection layout.
    // No full gate/up activation tensor or packing copy is retained.
    dit_ops::LaunchFfnUp(impl_->weights->fc1.As<std::uint16_t>(),
                         impl_->modulation_mlp.As<std::uint16_t>(),
                         impl_->activated.As<std::uint16_t>(),
                         impl_->silu_lookup, rows, run_stream);
  } else {
    if (!impl_->gemm->Run(impl_->weights->output.As<std::uint16_t>(),
                          impl_->attention_heads.As<std::uint16_t>(),
                          impl_->attention_output.As<std::uint16_t>(),
                          impl_->rows, kDitHiddenSize, kDitAttentionWidth,
                          run_stream, error) ||
        !snapshot(attention_output, impl_->attention_output,
                  "snapshot H3 DiT attention output"))
      return false;
    dit_ops::LaunchGateRmsInverse(
        hidden, impl_->attention_output.As<std::uint16_t>(),
        impl_->modulation.As<std::uint16_t>(), row_map,
        impl_->gated_attention.As<std::uint16_t>(),
        impl_->normalization_factors.As<float>(), rows, kDitHiddenSize,
        kDitModulationSlots, 2, kDitNormEpsilon, run_stream);
    if (!CheckLaunch("H3 DiT attention gated residual", error))
      return false;
    dit_ops::LaunchAdaLnApplyPrepared(
        impl_->gated_attention.As<std::uint16_t>(),
        impl_->weights->norm2.As<std::uint16_t>(),
        impl_->modulation.As<std::uint16_t>(), row_map,
        impl_->normalization_factors.As<float>(),
        impl_->modulation_mlp.As<std::uint16_t>(), rows, kDitHiddenSize,
        kDitModulationSlots, 3, 4, run_stream);
    if (!CheckLaunch("H3 DiT MLP AdaLN", error) ||
        !impl_->gemm->Run(impl_->weights->fc1.As<std::uint16_t>(),
                          impl_->modulation_mlp.As<std::uint16_t>(),
                          impl_->fc1.As<std::uint16_t>(), impl_->rows,
                          kDitFeedForwardSize * 2U, kDitHiddenSize, run_stream,
                          error))
      return false;
    dit_ops::LaunchSwiGlu(impl_->fc1.As<std::uint16_t>(),
                          impl_->activated.As<std::uint16_t>(), rows,
                          kDitFeedForwardSize, run_stream);
  }
  if (!CheckLaunch("H3 DiT SwiGLU", error))
    return false;
  if (impl_->native_projections) {
    dit_ops::LaunchFfnDown(impl_->weights->fc2.As<std::uint16_t>(),
                           impl_->activated.As<std::uint16_t>(),
                           impl_->gated_attention.As<std::uint16_t>(),
                           impl_->modulation.As<std::uint16_t>(), row_map,
                           block_target, rows, run_stream);
  } else {
    if (!impl_->gemm->Run(impl_->weights->fc2.As<std::uint16_t>(),
                          impl_->activated.As<std::uint16_t>(),
                          impl_->mlp_output.As<std::uint16_t>(), impl_->rows,
                          kDitHiddenSize, kDitFeedForwardSize, run_stream,
                          error))
      return false;
    if (output_rms_required) {
      dit_ops::LaunchGateRmsInverse(
          impl_->gated_attention.As<std::uint16_t>(),
          impl_->mlp_output.As<std::uint16_t>(),
          impl_->modulation.As<std::uint16_t>(), row_map, block_target,
          impl_->normalization_factors.As<float>(), rows, kDitHiddenSize,
          kDitModulationSlots, 5, kDitNormEpsilon, run_stream);
    } else {
      dit_ops::LaunchGate(impl_->gated_attention.As<std::uint16_t>(),
                          impl_->mlp_output.As<std::uint16_t>(),
                          impl_->modulation.As<std::uint16_t>(), row_map,
                          block_target, rows, kDitHiddenSize,
                          kDitModulationSlots, 5, run_stream);
    }
  }
  if (!CheckLaunch("H3 DiT feed-forward residual", error))
    return false;
  // Native: two AdaLNs, attention and five projections.
  telemetry->dispatches = impl_->native_projections ? 8U
                          : input_rms_prepared      ? 11U
                                                    : 12U;
  telemetry->attention_backend =
      impl_->native_projections ? "hip_bf16_wmma_flash" : "scalar";
  if (device_run) {
    return true;
  }
  if (hipEventRecord(impl_->stop_event, run_stream) != hipSuccess) {
    if (error != nullptr && error->empty()) {
      *error = "cannot record MiniMax H3 DiT stop event";
    }
    return false;
  }

  const auto read_optional = [&](std::span<std::uint16_t> target,
                                 const DeviceBuffer& source,
                                 std::string_view label) {
    return target.empty() ||
           copy(target.data(), source.data(), target.size_bytes(),
                hipMemcpyDeviceToHost, label);
  };
  // Run() exposes row-major diagnostic tensors. Reuse dead QKV storage to
  // unpack only when that optional intermediate is requested.
  const DeviceBuffer* retained_mlp = &impl_->modulation_mlp;
  if (impl_->native_projections && !modulation_mlp.empty()) {
    dit_ops::LaunchUnpackDense(impl_->modulation_mlp.As<std::uint16_t>(),
                               impl_->fc1.As<std::uint16_t>(), rows,
                               kDitHiddenSize, impl_->stream);
    if (!CheckLaunch("unpack H3 DiT MLP diagnostic", error))
      return false;
    retained_mlp = &impl_->fc1;
  }
  if (!read_optional(modulation_mlp, *retained_mlp,
                     "read H3 DiT MLP modulation") ||
      !copy(block_output.data(), impl_->block_output.data(),
            block_output.size_bytes(), hipMemcpyDeviceToHost,
            "read H3 DiT block output")) {
    return false;
  }
  const hipError_t synchronize = hipStreamSynchronize(impl_->stream);
  if (synchronize != hipSuccess) {
    SetError(error, HipError("synchronize MiniMax H3 DiT block", synchronize));
    return false;
  }
  float elapsed = 0.0F;
  if (hipEventElapsedTime(&elapsed, impl_->start_event, impl_->stop_event) !=
      hipSuccess) {
    SetError(error, "cannot read MiniMax H3 DiT elapsed time");
    return false;
  }
  telemetry->gpu_ms = elapsed;
  const std::array<std::pair<std::string_view, std::span<std::uint16_t>>, 4>
      retained_tensors = {{
          {"modulation_attention", modulation_attention},
          {"attention_output", attention_output},
          {"modulation_mlp", modulation_mlp},
          {"block_output", block_output},
      }};
  for (const auto& [name, values] : retained_tensors) {
    if (values.empty()) {
      continue;
    }
    telemetry->first_non_finite = FindFirstNonFinite(name, values);
    if (!telemetry->first_non_finite.empty()) {
      SetError(error, "MiniMax H3 DiT produced non-finite value at " +
                          telemetry->first_non_finite);
      return false;
    }
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 DiT block cancelled after completion");
    return false;
  }
  return true;
}

std::size_t DitBlockSession::rows() const noexcept {
  return impl_ == nullptr ? 0 : impl_->rows;
}

std::size_t DitBlockSession::block_index() const noexcept {
  return impl_ == nullptr ? 0 : impl_->block_index;
}

std::uintptr_t DitBlockSession::scratch_address() const noexcept {
  return impl_ == nullptr ? 0
                          : reinterpret_cast<std::uintptr_t>(impl_->qkv.data());
}

std::uint64_t DitBlockSession::weight_bytes() const noexcept {
  return impl_ == nullptr ? 0 : impl_->weights->bytes;
}

std::uint64_t DitBlockSession::activation_bytes() const noexcept {
  return impl_ == nullptr ? 0 : impl_->activation_bytes;
}

std::uint64_t DitBlockSession::gemm_plan_validations() const noexcept {
  return impl_ == nullptr ? 0 : impl_->gemm_plan_validations;
}

double DitBlockSession::load_ms() const noexcept {
  return impl_ == nullptr ? 0.0 : impl_->load_ms;
}

}  // namespace gufo::minimax_h3

#endif
