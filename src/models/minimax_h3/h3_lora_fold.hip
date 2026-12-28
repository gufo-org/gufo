#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <span>
#include <string>
#include <utility>

#include "src/models/minimax_h3/dit_ops.hip.hpp"
#include "src/models/minimax_h3/h3_lora.hpp"
#include "src/models/minimax_h3/h3_lora_fold.hpp"

namespace gufo::minimax_h3 {
namespace {

constexpr std::size_t kThreads = 256;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

// Row of the checkpoint tensor that LoRA row `row` changes.
__device__ __forceinline__ std::size_t CheckpointRow(std::size_t row,
                                                     bool qkv) {
  return qkv ? QkvCheckpointRow(row) : row;
}

static __global__ void WidenRowsKernel(const std::uint16_t* weight, float* sum,
                                       std::size_t rows, std::size_t columns,
                                       bool qkv) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < rows * columns) {
    const std::size_t row = CheckpointRow(index / columns, qkv);
    sum[index] = dit_ops::Bf16ToFloat(weight[row * columns + index % columns]);
  }
}

static __global__ void RoundRowsKernel(const float* sum, std::uint16_t* weight,
                                       std::size_t rows, std::size_t columns,
                                       bool qkv) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < rows * columns) {
    const std::size_t row = CheckpointRow(index / columns, qkv);
    weight[row * columns + index % columns] = dit_ops::FloatToBf16(sum[index]);
  }
}

// Device memory that only grows.
class FloatBuffer {
public:
  FloatBuffer() = default;
  ~FloatBuffer() { Reset(); }
  FloatBuffer(const FloatBuffer&) = delete;
  FloatBuffer& operator=(const FloatBuffer&) = delete;

  hipError_t Reserve(std::size_t elements) {
    if (elements <= elements_) {
      return hipSuccess;
    }
    Reset();
    const hipError_t status = hipMalloc(&data_, elements * sizeof(float));
    if (status == hipSuccess) {
      elements_ = elements;
    }
    return status;
  }

  // Waits until the values are on the device.
  hipError_t Assign(std::span<const float> values) {
    const hipError_t status = Reserve(values.size());
    return status != hipSuccess
               ? status
               : hipMemcpy(data_, values.data(), values.size_bytes(),
                           hipMemcpyHostToDevice);
  }

  float* data() const { return data_; }

private:
  void Reset() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
    data_ = nullptr;
    elements_ = 0;
  }

  float* data_{nullptr};
  std::size_t elements_{0};
};

}  // namespace

struct LoraFold::Impl {
  const LoraSet* loras{nullptr};
  hipStream_t stream{nullptr};
  rocblas_handle handle{nullptr};
  FloatBuffer sum;
  FloatBuffer up;
  FloatBuffer down;

  ~Impl() {
    if (stream != nullptr) {
      (void)hipStreamSynchronize(stream);
    }
    if (handle != nullptr) {
      (void)rocblas_destroy_handle(handle);
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  // sum += strength * scale * up @ down. The matrices are row-major, so
  // rocBLAS computes the transposed product.
  bool Add(const lora::Term& term, std::string* error) {
    const lora::Patch& patch = *term.patch;
    const auto rows = static_cast<std::size_t>(patch.rows);
    const auto columns = static_cast<std::size_t>(patch.cols);
    const auto rank = static_cast<std::size_t>(patch.rank);
    // The previous product may still read the buffers.
    hipError_t status = hipStreamSynchronize(stream);
    if (status == hipSuccess) {
      status = up.Assign(lora::Floats(patch.up, 0, rows * rank));
    }
    if (status == hipSuccess) {
      status = down.Assign(lora::Floats(patch.down, 0, rank * columns));
    }
    if (status != hipSuccess) {
      SetError(error, "upload H3 LoRA for " + patch.target + ": " +
                          hipGetErrorString(status));
      return false;
    }
    const float scale = term.strength * patch.scale;
    const float one = 1.0F;
    const rocblas_status product = rocblas_sgemm(
        handle, rocblas_operation_none, rocblas_operation_none, patch.cols,
        patch.rows, patch.rank, &scale, down.data(), patch.cols, up.data(),
        patch.rank, &one, sum.data(), patch.cols);
    if (product != rocblas_status_success) {
      SetError(error, "add H3 LoRA to " + patch.target + ": " +
                          rocblas_status_to_string(product));
      return false;
    }
    return true;
  }
};

LoraFold::LoraFold(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LoraFold::~LoraFold() = default;

std::unique_ptr<LoraFold> LoraFold::Create(const LoraSet& loras,
                                           std::string* error) {
  auto impl = std::make_unique<Impl>();
  impl->loras = &loras;
  const hipError_t status =
      hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking);
  if (status != hipSuccess) {
    SetError(error, std::string("create H3 LoRA stream: ") +
                        hipGetErrorString(status));
    return nullptr;
  }
  rocblas_status blas = rocblas_create_handle(&impl->handle);
  if (blas == rocblas_status_success) {
    blas = rocblas_set_stream(impl->handle, impl->stream);
  }
  if (blas == rocblas_status_success) {
    blas = rocblas_set_atomics_mode(impl->handle, rocblas_atomics_not_allowed);
  }
  if (blas != rocblas_status_success) {
    SetError(error, std::string("create H3 LoRA rocBLAS handle: ") +
                        rocblas_status_to_string(blas));
    return nullptr;
  }
  return std::unique_ptr<LoraFold>(new LoraFold(std::move(impl)));
}

bool LoraFold::Apply(std::string_view tensor, std::uint16_t* weight,
                     std::string* error) {
  const std::span<const lora::Term> terms = impl_->loras->TermsFor(tensor);
  if (terms.empty()) {
    return true;
  }
  const auto rows = static_cast<std::size_t>(terms.front().patch->rows);
  const auto columns = static_cast<std::size_t>(terms.front().patch->cols);
  const bool qkv = tensor.ends_with("attn.qkv_proj.weight");
  const dim3 blocks((rows * columns + kThreads - 1U) / kThreads);
  const auto check = [&](hipError_t status) {
    if (status != hipSuccess) {
      SetError(error, "add H3 LoRA to " + std::string(tensor) + ": " +
                          hipGetErrorString(status));
    }
    return status == hipSuccess;
  };
  if (!check(impl_->sum.Reserve(rows * columns))) {
    return false;
  }
  hipLaunchKernelGGL(WidenRowsKernel, blocks, dim3(kThreads), 0, impl_->stream,
                     weight, impl_->sum.data(), rows, columns, qkv);
  if (!check(hipPeekAtLastError())) {
    return false;
  }
  for (const lora::Term& term : terms) {
    if (!impl_->Add(term, error)) {
      return false;
    }
  }
  // All updates share one rounding.
  hipLaunchKernelGGL(RoundRowsKernel, blocks, dim3(kThreads), 0, impl_->stream,
                     impl_->sum.data(), weight, rows, columns, qkv);
  return check(hipPeekAtLastError()) &&
         check(hipStreamSynchronize(impl_->stream));
}

}  // namespace gufo::minimax_h3

#endif  // defined(ENGINE_ENABLE_HIP)
