#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/families/qwen/kernels/ops.hpp"
#include "src/models/qwen/tests/hip/support/comparisons.hpp"
#include "src/models/qwen/tests/hip/support/device.hpp"
#include "src/runtime/hip/hip_utils.hpp"
#include "src/runtime/hip/managed_alloc.hpp"

namespace {

// Round-to-nearest-even FP32 to BF16 bits, the conversion hip_bfloat16 applies.
[[nodiscard]] std::uint16_t RoundedBf16Bits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t rounded = bits + 0x7fffU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(rounded >> 16);
}

// Both attention routes accumulate the context in FP32, so the FP32 context is
// required and BF16 is an optional extra output. With both requested, the FP32
// rows must match an FP64 oracle and the BF16 rows must be their rounding. A
// null FP32 context must be rejected before any launch, BF16 requested or not.
void TestBf16ContextOutput(bool online, bool fp16_cache) {
  constexpr std::uint32_t heads = 2, kv_heads = 1, dim = 256;
  constexpr std::size_t rows = 3, width = heads * dim;
  // Score rows past the LDS budget select the online route; the rest stay on
  // the shared-memory route.
  const std::uint32_t start_pos = online ? 16128U : 16U;
  const std::uint32_t capacity = online ? 16384U : 64U;
  const std::size_t cache_elements = std::size_t{capacity} * dim;

  std::vector<float> keys(cache_elements), values(cache_elements);
  std::vector<float> query(rows * width), gate(rows * width);
  for (std::size_t i = 0; i < cache_elements; ++i) {
    keys[i] = 0.07F * std::sin(float(i % 751) * 0.013F);
    values[i] = 0.2F * std::cos(float(i % 509) * 0.017F);
  }
  for (std::size_t i = 0; i < query.size(); ++i) {
    query[i] = 0.1F * std::sin(float(i % 257) * 0.023F);
    gate[i] = 0.4F * std::cos(float(i % 193) * 0.019F);
  }
  std::vector<__half> half_keys, half_values;
  if (fp16_cache) {
    half_keys.reserve(cache_elements);
    half_values.reserve(cache_elements);
    for (float& value : keys) {
      half_keys.push_back(__float2half_rn(value));
      value = __half2float(half_keys.back());
    }
    for (float& value : values) {
      half_values.push_back(__float2half_rn(value));
      value = __half2float(half_values.back());
    }
  }

  const auto cache_bytes =
      cache_elements * (fp16_cache ? sizeof(__half) : sizeof(float));
  float *d_q = nullptr, *d_gate = nullptr, *d_fp32 = nullptr;
  void *d_k = nullptr, *d_v = nullptr;
  hip_bfloat16 *d_bf16 = nullptr, *d_bf16_sentinel = nullptr;
  HIP_CHECK(gufo::hip::AllocateDevice(&d_q, query.size() * sizeof(float)));
  HIP_CHECK(gufo::hip::AllocateDevice(&d_gate, gate.size() * sizeof(float)));
  HIP_CHECK(gufo::hip::AllocateDevice(&d_fp32, query.size() * sizeof(float)));
  HIP_CHECK(gufo::hip::AllocateDevice(&d_k, cache_bytes));
  HIP_CHECK(gufo::hip::AllocateDevice(&d_v, cache_bytes));
  HIP_CHECK(
      gufo::hip::AllocateDevice(&d_bf16, query.size() * sizeof(hip_bfloat16)));
  HIP_CHECK(gufo::hip::AllocateDevice(&d_bf16_sentinel,
                                      query.size() * sizeof(hip_bfloat16)));
  HIP_CHECK(hipMemcpy(d_q, query.data(), query.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_gate, gate.data(), gate.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(
      d_k,
      fp16_cache ? static_cast<const void*>(half_keys.data()) : keys.data(),
      cache_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(
      d_v,
      fp16_cache ? static_cast<const void*>(half_values.data()) : values.data(),
      cache_bytes, hipMemcpyHostToDevice));

  float* const key_cache = fp16_cache ? nullptr : static_cast<float*>(d_k);
  float* const value_cache = fp16_cache ? nullptr : static_cast<float*>(d_v);
  void* const key_cache_f16 = fp16_cache ? d_k : nullptr;
  void* const value_cache_f16 = fp16_cache ? d_v : nullptr;

  // A null FP32 context is rejected before any launch, so the BF16 buffer
  // keeps its sentinel bytes.
  HIP_CHECK(
      hipMemset(d_bf16_sentinel, 0x5a, query.size() * sizeof(hip_bfloat16)));
  const auto rejects = [&](hip_bfloat16* bf16_output) {
    try {
      gufo::hip::LaunchBatchedAttention(
          d_q, nullptr, nullptr, d_gate, key_cache, value_cache, key_cache_f16,
          value_cache_f16, nullptr, 0, start_pos, rows, capacity, heads,
          kv_heads, dim, nullptr, /*skip_kv_write=*/true, bf16_output);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  gufo::test::Expect(rejects(d_bf16_sentinel),
                     "null FP32 context with a BF16 output was not rejected");
  gufo::test::Expect(
      rejects(nullptr),
      "null FP32 context without a BF16 output was not rejected");

  // FP32 and BF16 contexts requested together.
  gufo::hip::LaunchBatchedAttention(
      d_q, nullptr, nullptr, d_gate, key_cache, value_cache, key_cache_f16,
      value_cache_f16, d_fp32, 0, start_pos, rows, capacity, heads, kv_heads,
      dim, nullptr, /*skip_kv_write=*/true, d_bf16);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> fp32(query.size());
  std::vector<hip_bfloat16> bf16(query.size());
  std::vector<std::uint8_t> sentinel(query.size() * sizeof(hip_bfloat16));
  HIP_CHECK(hipMemcpy(fp32.data(), d_fp32, fp32.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(bf16.data(), d_bf16, bf16.size() * sizeof(hip_bfloat16),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(sentinel.data(), d_bf16_sentinel, sentinel.size(),
                      hipMemcpyDeviceToHost));
  gufo::test::Expect(
      std::all_of(sentinel.begin(), sentinel.end(),
                  [](std::uint8_t byte) { return byte == 0x5a; }),
      "rejected call wrote the BF16 context");

  float max_error = 0;
  for (std::size_t row = 0; row < rows; ++row) {
    const auto visible = std::size_t{start_pos} + row + 1;
    std::vector<double> scores(visible);
    for (std::uint32_t head = 0; head < heads; ++head) {
      const auto offset = row * width + head * dim;
      double maximum = -std::numeric_limits<double>::infinity();
      for (std::size_t token = 0; token < visible; ++token) {
        double dot = 0;
        for (std::uint32_t d = 0; d < dim; ++d)
          dot += double(query[offset + d]) * keys[token * dim + d];
        scores[token] = dot / std::sqrt(double(dim));
        maximum = std::max(maximum, scores[token]);
      }
      double sum = 0;
      for (auto& score : scores) {
        score = std::exp(score - maximum);
        sum += score;
      }
      for (std::uint32_t d = 0; d < dim; ++d) {
        double weighted = 0;
        for (std::size_t token = 0; token < visible; ++token)
          weighted += scores[token] * values[token * dim + d];
        const auto expected =
            float(weighted / sum / (1 + std::exp(-double(gate[offset + d]))));
        gufo::test::ExpectNear(expected, fp32[offset + d], 1e-5F,
                               "batched context differs from FP64 oracle");
        std::uint16_t actual_bits = 0;
        std::memcpy(&actual_bits, &bf16[offset + d], sizeof(actual_bits));
        gufo::test::Expect(actual_bits == RoundedBf16Bits(fp32[offset + d]),
                           "BF16 context differs from the FP32 context");
        max_error = std::max(max_error, std::abs(expected - fp32[offset + d]));
      }
    }
  }

  std::cout << (online ? "Online" : "Shared-memory") << ' '
            << (fp16_cache ? "FP16" : "FP32")
            << " FP32+BF16 context end=" << start_pos + rows
            << " max_FP64_error=" << max_error << '\n';

  HIP_CHECK(hipFree(d_q));
  HIP_CHECK(hipFree(d_gate));
  HIP_CHECK(hipFree(d_fp32));
  HIP_CHECK(hipFree(d_k));
  HIP_CHECK(hipFree(d_v));
  HIP_CHECK(hipFree(d_bf16));
  HIP_CHECK(hipFree(d_bf16_sentinel));
}

}  // namespace

#endif  // defined(ENGINE_ENABLE_HIP)

int main() {
#if defined(ENGINE_ENABLE_HIP)
  const int device_status =
      gufo::test::GateHipDevice(gufo::test::HipDeviceRequirement::kOptional,
                                "Qwen BF16 attention context ops test");
  if (device_status != gufo::test::kHipTestSuccess) {
    return device_status;
  }

  TestBf16ContextOutput(/*online=*/false, /*fp16_cache=*/false);
  TestBf16ContextOutput(/*online=*/true, /*fp16_cache=*/false);
  TestBf16ContextOutput(/*online=*/true, /*fp16_cache=*/true);
  std::cout << "Qwen BF16 attention context ops test passed on gfx1151.\n";
  return 0;
#else
  std::cout << "HIP disabled, skipping Qwen BF16 attention context ops test.\n";
  return 77;
#endif
}
