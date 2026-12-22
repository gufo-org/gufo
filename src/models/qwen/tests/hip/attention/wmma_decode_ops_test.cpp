// Oracle test for the matrix-core decode and verification attention
// (LaunchQwenWmmaDecodeAttention) on both head shapes it takes: six query heads
// per 256-wide KV head (Qwen3.8 27B: 24 over four) and eight (16 over two).
//
// Queries and probabilities are FP16 operands, so the result agrees with a
// double-precision reference to FP16 precision, not exactly. What must hold
// exactly is that a row does not depend on the rows verified with it: every
// case also computes each row alone, with different values in the cache past
// that row's position, as single-token decoding would see, and requires the
// outputs to be byte-identical. Covered: one partition, many partitions,
// one to eleven rows (blocks of two, five or eight positions with six heads,
// four with eight), rows on both sides of a partition-size step, and peaked
// attention: an attention-sink key at position 0 and a retrieved key deep in
// the context that together take almost all of every head's weight. The
// reference tolerance applies to each head on its own, so a head whose output
// is small cannot hide behind a large one.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/families/qwen/hip_common/attention_policy.hpp"
#include "src/families/qwen/kernels/ops.hpp"
#include "src/models/qwen/tests/hip/support/device.hpp"
#include "src/runtime/hip/hip_utils.hpp"
#include "tests/support/hip_device_buffer.hpp"

namespace {

constexpr std::uint32_t kHeadDim = 256;
// Largest error of a head relative to its largest output magnitude: FP16
// queries and probabilities with FP32 accumulation.
constexpr double kTolerance = 4e-3;

struct Shape {
  std::uint32_t heads;
  std::uint32_t kv_heads;
};

class Rng {
public:
  explicit Rng(std::uint32_t seed) : state_(seed) {}
  float Uniform(float lo, float hi) {
    state_ = (state_ * 1664525U) + 1013904223U;
    const float u = static_cast<float>((state_ >> 8) & 0xFFFFU) / 65535.0F;
    return lo + (u * (hi - lo));
  }

private:
  std::uint32_t state_;
};

void Fail(const char* message) {
  std::cerr << "FAIL: " << message << '\n';
  std::exit(1);
}

// Runs `positions` rows starting at `start_pos` over a cache whose rows at or
// past `valid_end` hold `filler` instead of their values.
std::vector<float> Run(const Shape& shape, const std::vector<float>& q,
                       const std::vector<float>& gate,
                       const std::vector<__half>& keys,
                       const std::vector<__half>& values, std::uint32_t context,
                       std::uint32_t start_pos, std::uint32_t positions,
                       std::uint32_t valid_end) {
  const std::size_t kv_width = std::size_t{shape.kv_heads} * kHeadDim;
  const std::size_t attn_width = std::size_t{shape.heads} * kHeadDim;
  auto k = keys;
  auto v = values;
  for (std::size_t i = std::size_t{valid_end} * kv_width; i < k.size(); ++i) {
    k[i] = __float2half(50.0F);
    v[i] = __float2half(-9.0F);
  }
  const std::size_t row_scratch =
      gufo::hip::detail::DecodeAttentionScratchElements(shape.heads, kHeadDim);
  gufo::test::DeviceBuffer<__half> d_k(k.size()), d_v(v.size());
  gufo::test::DeviceBuffer<float> d_q(positions * attn_width),
      d_gate(positions * attn_width), d_out(positions * attn_width),
      d_scratch(positions * row_scratch);
  HIP_CHECK(hipMemcpy(d_k.data(), k.data(), k.size() * sizeof(__half),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_v.data(), v.data(), v.size() * sizeof(__half),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_q.data(), q.data(),
                      positions * attn_width * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_gate.data(), gate.data(),
                      positions * attn_width * sizeof(float),
                      hipMemcpyHostToDevice));
  if (!gufo::hip::LaunchQwenWmmaDecodeAttention(
          d_q.data(), d_gate.data(), d_k.data(), d_v.data(), d_out.data(), 0,
          start_pos, positions, context, shape.heads, shape.kv_heads, kHeadDim,
          nullptr, {d_scratch.data(), positions * row_scratch}))
    Fail("the matrix-core decode attention rejected a supported shape");
  std::vector<float> out(positions * attn_width);
  HIP_CHECK(hipMemcpy(out.data(), d_out.data(), out.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  return out;
}

// Peaked cases scale the queries up and plant, per KV head, a sink key at
// position 0 and a retrieved key in the middle of the context, both aligned
// with the sign of the group's mean query.
void RunCase(const Shape& shape, std::uint32_t start_pos,
             std::uint32_t positions, bool peaked = false) {
  const std::uint32_t heads = shape.heads;
  const std::uint32_t kv_heads = shape.kv_heads;
  const std::size_t kv_width = std::size_t{kv_heads} * kHeadDim;
  const std::size_t attn_width = std::size_t{heads} * kHeadDim;
  const std::uint32_t context = start_pos + positions + 32;
  Rng rng(start_pos * 31U + positions);
  std::vector<__half> keys(std::size_t{context} * kv_width),
      values(std::size_t{context} * kv_width);
  for (auto& x : keys)
    x = __float2half(rng.Uniform(-1.0F, 1.0F));
  for (auto& x : values)
    x = __float2half(rng.Uniform(-1.0F, 1.0F));
  std::vector<float> q(positions * attn_width), gate(positions * attn_width);
  for (auto& x : q)
    x = rng.Uniform(-3.0F, 3.0F) * (peaked ? 4.0F : 1.0F);
  for (auto& x : gate)
    x = rng.Uniform(-2.0F, 2.0F);
  if (peaked) {
    const std::uint32_t group = heads / kv_heads;
    const std::uint32_t retrieved = start_pos / 2;
    for (std::uint32_t kv_head = 0; kv_head < kv_heads; ++kv_head) {
      for (std::uint32_t d = 0; d < kHeadDim; ++d) {
        double mean = 0.0;
        for (std::uint32_t row = 0; row < positions; ++row)
          for (std::uint32_t h = 0; h < group; ++h)
            mean += q[row * attn_width + (kv_head * group + h) * kHeadDim + d];
        const float sign = mean < 0.0 ? -1.0F : 1.0F;
        keys[kv_head * kHeadDim + d] = __float2half(sign);
        keys[retrieved * kv_width + kv_head * kHeadDim + d] =
            __float2half(0.9F * sign);
      }
    }
  }

  const auto batched = Run(shape, q, gate, keys, values, context, start_pos,
                           positions, start_pos + positions);

  // Worst ratio of a head's largest error to its largest output magnitude.
  double worst_ratio = 0.0;
  double worst_error = 0.0;
  double worst_magnitude = 0.0;
  for (std::uint32_t row = 0; row < positions; ++row) {
    const std::uint32_t pos = start_pos + row;
    for (std::uint32_t head = 0; head < heads; ++head) {
      double max_error = 0.0;
      double magnitude = 0.0;
      const std::uint32_t kv_head = head / (heads / kv_heads);
      const float* qh = &q[row * attn_width + head * kHeadDim];
      std::vector<double> scores(pos + 1);
      double max_score = -INFINITY;
      for (std::uint32_t key = 0; key <= pos; ++key) {
        double dot = 0.0;
        for (std::uint32_t d = 0; d < kHeadDim; ++d)
          dot += static_cast<double>(qh[d]) *
                 __half2float(keys[key * kv_width + kv_head * kHeadDim + d]);
        scores[key] = dot / 16.0;
        max_score = std::max(max_score, scores[key]);
      }
      double sum = 0.0;
      for (auto& s : scores)
        sum += (s = std::exp(s - max_score));
      for (std::uint32_t d = 0; d < kHeadDim; ++d) {
        double acc = 0.0;
        for (std::uint32_t key = 0; key <= pos; ++key)
          acc += scores[key] *
                 __half2float(values[key * kv_width + kv_head * kHeadDim + d]);
        const std::size_t at = row * attn_width + head * kHeadDim + d;
        const double want = acc / sum / (1.0 + std::exp(-gate[at]));
        max_error = std::max(max_error, std::fabs(want - batched[at]));
        magnitude = std::max(magnitude, std::fabs(want));
      }
      const double ratio = max_error / std::max(magnitude, 1e-3);
      if (!(ratio <= kTolerance))
        Fail(
            "a head of the matrix-core decode attention is far from the "
            "reference");
      if (ratio >= worst_ratio) {
        worst_ratio = ratio;
        worst_error = max_error;
        worst_magnitude = magnitude;
      }
    }
  }

  for (std::uint32_t row = 0; row < positions; ++row) {
    const std::vector<float> q_row(q.begin() + row * attn_width,
                                   q.begin() + (row + 1) * attn_width);
    const std::vector<float> gate_row(gate.begin() + row * attn_width,
                                      gate.begin() + (row + 1) * attn_width);
    const auto alone = Run(shape, q_row, gate_row, keys, values, context,
                           start_pos + row, 1, start_pos + row + 1);
    if (std::memcmp(alone.data(), &batched[row * attn_width],
                    attn_width * sizeof(float)) != 0)
      Fail("a verification row differs from the same position decoded alone");
  }
  std::cout << "WMMA decode attention " << heads << "/" << kv_heads
            << " heads, start " << start_pos << " rows " << positions
            << (peaked ? " peaked" : "") << ": worst head error " << worst_error
            << " of " << worst_magnitude << ", rows identical alone\n";
}

}  // namespace
#endif

int main() {
#if defined(ENGINE_ENABLE_HIP)
  const int device_status =
      gufo::test::GateHipDevice(gufo::test::HipDeviceRequirement::kOptional,
                                "Qwen WMMA decode attention ops test");
  if (device_status != gufo::test::kHipTestSuccess) {
    return device_status;
  }
  for (const Shape shape : {Shape{24, 4}, Shape{16, 2}}) {
    // One partition; the second case's rows cross a 16-key tile boundary.
    RunCase(shape, 140, 1);
    RunCase(shape, 158, 3);
    // Many partitions. Six heads take blocks of two, five and eight
    // positions (eleven rows: eight, then three); eight heads take four.
    RunCase(shape, 5000, 1);
    RunCase(shape, 5000, 2);
    RunCase(shape, 5000, 5);
    RunCase(shape, 5000, 7);
    RunCase(shape, 5000, 8);
    RunCase(shape, 5000, 11);
    RunCase(shape, 20000, 3);
    // Rows on both sides of the 256-to-512 partition step: at 4096 positions
    // with four KV heads, at 8192 with two.
    RunCase(shape, 4094, 4);
    RunCase(shape, 8190, 4);
    // Peaked attention, decoding and verification, one and many partitions.
    RunCase(shape, 300, 1, true);
    RunCase(shape, 5000, 1, true);
    RunCase(shape, 5000, 8, true);
    RunCase(shape, 20000, 3, true);
  }
  std::cout << "Qwen WMMA decode attention ops test passed.\n";
#endif
  return 0;
}
