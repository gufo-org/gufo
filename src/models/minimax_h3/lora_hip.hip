#if defined(ENGINE_ENABLE_HIP)

#include "src/models/minimax_h3/lora_hip.hpp"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <bit>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace gufo::minimax_h3 {
namespace {

std::uint16_t FloatToBf16(float value) noexcept {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7F800000U) == 0x7F800000U && (bits & 0x007FFFFFU) != 0U) {
    return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
  }
  bits += 0x7FFFU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}

__global__ void AddBf16ScaledKernel(std::uint16_t* dst,
                                    const std::uint16_t* delta, float alpha,
                                    std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const std::uint32_t dst_bits = static_cast<std::uint32_t>(dst[idx]) << 16;
  const std::uint32_t del_bits = static_cast<std::uint32_t>(delta[idx]) << 16;
  const float sum =
      __uint_as_float(dst_bits) + alpha * __uint_as_float(del_bits);
  std::uint32_t out_bits = __float_as_uint(sum);
  out_bits += 0x7FFFU + ((out_bits >> 16) & 1U);
  dst[idx] = static_cast<std::uint16_t>(out_bits >> 16);
}

bool UploadSliceAsBf16(const lora::Tensor& tensor, std::size_t first_elem,
                       std::size_t count, void** device_out, hipStream_t stream,
                       std::string* error) {
  const std::size_t bytes = count * sizeof(std::uint16_t);
  hipError_t status = hipMalloc(device_out, bytes);
  if (status != hipSuccess) {
    if (error != nullptr) {
      *error = std::string("hipMalloc for MiniMax H3 LoRA factor failed: ") +
               hipGetErrorString(status);
    }
    return false;
  }
  if (tensor.dtype == lora::Dtype::kBf16) {
    const auto* src =
        static_cast<const std::uint16_t*>(tensor.data) + first_elem;
    status =
        hipMemcpyAsync(*device_out, src, bytes, hipMemcpyHostToDevice, stream);
  } else {
    const std::vector<float> floats = lora::Floats(tensor, first_elem, count);
    std::vector<std::uint16_t> bf16(count);
    for (std::size_t i = 0; i < count; ++i) {
      bf16[i] = FloatToBf16(floats[i]);
    }
    status = hipMemcpyAsync(*device_out, bf16.data(), bytes,
                            hipMemcpyHostToDevice, stream);
    if (status == hipSuccess) {
      status = hipStreamSynchronize(stream);
    }
  }
  if (status != hipSuccess) {
    (void)hipFree(*device_out);
    *device_out = nullptr;
    if (error != nullptr) {
      *error = std::string("hipMemcpy for MiniMax H3 LoRA factor failed: ") +
               hipGetErrorString(status);
    }
    return false;
  }
  return true;
}

}  // namespace

bool ApplyLoraToBf16Weight(const LoraSet* loras, std::string_view tensor_name,
                           void* d_weight_bf16, std::size_t rows,
                           std::size_t cols, int device, hipStream_t stream,
                           std::string* error) {
  if (loras == nullptr || loras->empty() || d_weight_bf16 == nullptr) {
    return true;
  }
  const std::vector<lora::Term>* terms = loras->TermsFor(tensor_name);
  if (terms == nullptr || terms->empty()) {
    return true;
  }

  hipError_t status = hipSetDevice(device);
  if (status != hipSuccess) {
    if (error != nullptr) {
      *error = std::string("hipSetDevice for MiniMax H3 LoRA failed: ") +
               hipGetErrorString(status);
    }
    return false;
  }

  // Serialize rocBLAS handle usage because DitBlockSession can load blocks
  // concurrently across worker threads. Cache the handle to avoid per-tensor
  // rocBLAS initialization overhead across 250+ DiT tensors.
  static std::mutex rocblas_mutex;
  std::lock_guard<std::mutex> lock(rocblas_mutex);

  static rocblas_handle cached_handle = nullptr;
  rocblas_status rstatus = rocblas_status_success;
  if (cached_handle == nullptr) {
    rstatus = rocblas_create_handle(&cached_handle);
    if (rstatus != rocblas_status_success) {
      cached_handle = nullptr;
      if (error != nullptr) {
        *error = "rocblas_create_handle failed during MiniMax H3 LoRA fold";
      }
      return false;
    }
    (void)rocblas_set_atomics_mode(cached_handle, rocblas_atomics_not_allowed);
  }
  rocblas_handle handle = cached_handle;
  (void)rocblas_set_stream(handle, stream);

  bool ok = true;
  for (const lora::Term& term : *terms) {
    const lora::Patch* patch = term.patch;
    if (patch == nullptr) {
      continue;
    }
    const float alpha = term.strength * patch->scale;
    if (alpha == 0.0F) {
      continue;
    }
    if (patch->base_row < 0 || patch->rows <= 0 || patch->cols <= 0 ||
        static_cast<std::size_t>(patch->base_row + patch->rows) > rows ||
        static_cast<std::size_t>(patch->cols) != cols) {
      if (error != nullptr) {
        *error = "MiniMax H3 LoRA patch shape mismatch for " +
                 std::string(tensor_name);
      }
      ok = false;
      break;
    }

    auto* d_w_slice = static_cast<std::uint16_t*>(d_weight_bf16) +
                      static_cast<std::size_t>(patch->base_row) * cols;

    if (patch->rank == 0 && patch->diff.data != nullptr) {
      void* d_diff = nullptr;
      const std::size_t count =
          static_cast<std::size_t>(patch->rows) * static_cast<std::size_t>(patch->cols);
      const std::size_t first =
          static_cast<std::size_t>(patch->first_row) * static_cast<std::size_t>(patch->cols);
      if (!UploadSliceAsBf16(patch->diff, first, count, &d_diff, stream,
                             error)) {
        ok = false;
        break;
      }
      constexpr unsigned int kThreads = 256;
      const unsigned int blocks =
          static_cast<unsigned int>((count + kThreads - 1U) / kThreads);
      hipLaunchKernelGGL(AddBf16ScaledKernel, dim3(blocks), dim3(kThreads), 0,
                         stream, d_w_slice,
                         static_cast<const std::uint16_t*>(d_diff), alpha,
                         count);
      status = hipStreamSynchronize(stream);
      (void)hipFree(d_diff);
      if (status != hipSuccess) {
        if (error != nullptr) {
          *error = std::string("MiniMax H3 LoRA diff kernel failed: ") +
                   hipGetErrorString(status);
        }
        ok = false;
        break;
      }
      continue;
    }

    if (patch->down.data == nullptr || patch->up.data == nullptr ||
        patch->rank <= 0) {
      continue;
    }

    const std::size_t m = static_cast<std::size_t>(patch->rows);
    const std::size_t n = static_cast<std::size_t>(patch->cols);
    const std::size_t r = static_cast<std::size_t>(patch->rank);

    void* d_a = nullptr;
    void* d_b = nullptr;
    if (!UploadSliceAsBf16(patch->down, 0, r * n, &d_a, stream, error)) {
      ok = false;
      break;
    }
    const std::size_t b_first = static_cast<std::size_t>(patch->first_row) * r;
    if (!UploadSliceAsBf16(patch->up, b_first, m * r, &d_b, stream, error)) {
      (void)hipFree(d_a);
      ok = false;
      break;
    }

    const float beta = 1.0F;
    // Row-major W[m, n] += alpha * B[m, r] @ A[r, n]
    // == Col-major W^T[n, m] += alpha * A^T[n, r] @ B^T[r, m].
    rstatus = rocblas_gemm_ex(
        handle, rocblas_operation_none, rocblas_operation_none,
        static_cast<rocblas_int>(n), static_cast<rocblas_int>(m),
        static_cast<rocblas_int>(r), &alpha, d_a, rocblas_datatype_bf16_r,
        static_cast<rocblas_int>(n), d_b, rocblas_datatype_bf16_r,
        static_cast<rocblas_int>(r), &beta, d_w_slice, rocblas_datatype_bf16_r,
        static_cast<rocblas_int>(n), d_w_slice, rocblas_datatype_bf16_r,
        static_cast<rocblas_int>(n), rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0);
    status = hipStreamSynchronize(stream);
    (void)hipFree(d_b);
    (void)hipFree(d_a);
    if (rstatus != rocblas_status_success || status != hipSuccess) {
      if (error != nullptr) {
        *error = "rocblas_gemm_ex failed folding MiniMax H3 LoRA into " +
                 std::string(tensor_name);
      }
      ok = false;
      break;
    }
  }

  return ok;
}

}  // namespace gufo::minimax_h3

#endif  // defined(ENGINE_ENABLE_HIP)
