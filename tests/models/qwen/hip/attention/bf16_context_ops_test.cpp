#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/families/qwen/kernels/ops/attention.hpp"
#include "src/runtime/hip/hip_utils.hpp"
#include "tests/models/qwen/hip/support/bfloat16.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

// The rerank forward consumes the attention context as BF16 only, so the
// scalar kernel must be able to write nothing but the BF16 row: a null FP32
// output has to be honoured, not dereferenced, and the BF16 values must be the
// same context the FP32 route produced.
void TestBatchedAttentionBf16OnlyOutput() {
  constexpr std::size_t batch = 16;
  constexpr std::uint32_t num_heads = 4;
  constexpr std::uint32_t num_kv_heads = 2;
  constexpr std::uint32_t head_dim = 32;
  constexpr std::uint32_t max_context = 64;
  constexpr std::size_t rows = batch * num_heads * head_dim;
  constexpr std::size_t kv_rows = batch * num_kv_heads * head_dim;
  // The cache strides as (layer * max_context + key) * kv_width, so one layer
  // needs max_context * num_kv_heads * head_dim per tensor, K then V.
  constexpr std::size_t cache_rows = max_context * num_kv_heads * head_dim;

  std::vector<float> h_q(rows);
  std::vector<float> h_k(kv_rows);
  std::vector<float> h_v(kv_rows);
  for (std::size_t index = 0; index < rows; ++index) {
    h_q[index] = 0.08F * std::sin(static_cast<float>(index % 257) * 0.07F);
  }
  for (std::size_t index = 0; index < kv_rows; ++index) {
    h_k[index] = 0.07F * std::cos(static_cast<float>(index % 251) * 0.06F);
    h_v[index] = 0.2F * std::sin(static_cast<float>(index % 239) * 0.04F);
  }

  float* d_q = nullptr;
  float* d_k = nullptr;
  float* d_v = nullptr;
  float* d_cache = nullptr;
  float* d_reference = nullptr;
  std::uint16_t* d_bf16 = nullptr;
  HIP_CHECK(hipMalloc(&d_q, rows * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_k, kv_rows * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_v, kv_rows * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_cache, 2 * cache_rows * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_reference, rows * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_bf16, rows * sizeof(std::uint16_t)));
  HIP_CHECK(
      hipMemcpy(d_q, h_q.data(), rows * sizeof(float), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_k, h_k.data(), kv_rows * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_v, h_v.data(), kv_rows * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d_cache, 0, 2 * cache_rows * sizeof(float)));

  gufo::hip::LaunchBatchedAttention(
      d_q, d_k, d_v, nullptr, d_cache, d_cache + cache_rows, nullptr, nullptr,
      d_reference, 0, 0, batch, max_context, num_heads, num_kv_heads, head_dim);
  HIP_CHECK(hipDeviceSynchronize());
  std::cout << "fp32-route launch clean\n";
  HIP_CHECK(hipMemset(d_bf16, 0xFF, rows * sizeof(std::uint16_t)));
  gufo::hip::LaunchBatchedAttention(
      d_q, d_k, d_v, nullptr, d_cache, d_cache + cache_rows, nullptr, nullptr,
      nullptr, 0, 0, batch, max_context, num_heads, num_kv_heads, head_dim,
      nullptr, false, d_bf16);
  HIP_CHECK(hipDeviceSynchronize());
  std::cout << "bf16-only launch clean\n";

  std::vector<float> h_reference(rows);
  std::vector<std::uint16_t> h_bf16(rows);
  HIP_CHECK(hipMemcpy(h_reference.data(), d_reference, rows * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(h_bf16.data(), d_bf16, rows * sizeof(std::uint16_t),
                      hipMemcpyDeviceToHost));
  for (std::size_t index = 0; index < rows; ++index) {
    const float expected = h_reference[index];
    const float actual = gufo::test::Bf16BitsToFloat(h_bf16[index]);
    const float tolerance = 0.008F * std::fabs(expected) + 1e-5F;
    if (std::fabs(actual - expected) > tolerance) {
      std::cerr << "BF16-only attention context disagrees at " << index << ": "
                << actual << " vs " << expected << '\n';
      std::abort();
    }
  }

  HIP_CHECK(hipFree(d_q));
  HIP_CHECK(hipFree(d_k));
  HIP_CHECK(hipFree(d_v));
  HIP_CHECK(hipFree(d_cache));
  HIP_CHECK(hipFree(d_reference));
  HIP_CHECK(hipFree(d_bf16));
  std::cout << "BF16-only batched attention context matches the FP32 route.\n";
}

#endif  // defined(ENGINE_ENABLE_HIP)

int main() {
#if defined(ENGINE_ENABLE_HIP)
  const int device_status =
      gufo::test::GateHipDevice(gufo::test::HipDeviceRequirement::kOptional,
                                "Qwen BF16 attention context test");
  if (device_status != gufo::test::kHipTestSuccess) {
    return device_status;
  }
  TestBatchedAttentionBf16OnlyOutput();
  return 0;
#else
  std::cout << "HIP disabled, skipping Qwen BF16 attention context test.\n";
  return 77;
#endif
}
