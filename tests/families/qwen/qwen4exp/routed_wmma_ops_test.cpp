#include <gufo/ext/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/runtime/hip/arch.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"
#include "tests/support/parallel_for.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace {

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

float Uniform(std::uint32_t* state, float scale) {
  return scale *
         static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                            32768) /
         32768.0F;
}

template<typename T>
T* Upload(const std::vector<T>& host, std::size_t extra_bytes = 0) {
  T* device = nullptr;
  CheckHip(hipMalloc(&device, host.size() * sizeof(T) + extra_bytes + 4096),
           "hipMalloc");
  CheckHip(hipMemcpy(device, host.data(), host.size() * sizeof(T),
                     hipMemcpyHostToDevice),
           "upload");
  return device;
}

template<typename T>
std::vector<T> Download(const T* device, std::size_t count) {
  std::vector<T> host(count);
  CheckHip(
      hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost),
      "download");
  return host;
}

/// Packed expert weights plus their dequantized values [e][m][k].
struct Experts {
  std::vector<std::uint8_t> packed;
  std::vector<float> values;
};

/// Random Q4_K blocks with the real 6-bit scale/min packing.
Experts MakeQ4K(std::size_t e, std::size_t m, std::size_t k,
                std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 256);
  w.packed.resize(blocks * 144);
  w.values.resize(e * m * k);
  gufo::test::ParallelXorShift32Blocks(
      blocks, seed, 146, [&](std::size_t b, std::uint32_t* state) {
        std::uint8_t* blk = w.packed.data() + b * 144;
        const __half d = __float2half(Uniform(state, 0.02F) + 0.03F);
        const __half dmin = __float2half(Uniform(state, 0.01F) + 0.015F);
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &dmin, 2);
        std::uint8_t sc[8];
        std::uint8_t mn[8];
        for (int i = 0; i < 8; ++i) {
          sc[i] = static_cast<std::uint8_t>(NextRandom(state) % 64);
          mn[i] = static_cast<std::uint8_t>(NextRandom(state) % 64);
        }
        std::uint8_t* scales = blk + 4;
        for (int i = 0; i < 4; ++i) {
          scales[i] =
              static_cast<std::uint8_t>(sc[i] | ((sc[i + 4] >> 4) << 6));
          scales[i + 4] =
              static_cast<std::uint8_t>(mn[i] | ((mn[i + 4] >> 4) << 6));
          scales[i + 8] = static_cast<std::uint8_t>((sc[i + 4] & 0xF) |
                                                    ((mn[i + 4] & 0xF) << 4));
        }
        std::uint8_t* qs = blk + 16;
        for (int i = 0; i < 128; ++i) {
          qs[i] = static_cast<std::uint8_t>(NextRandom(state) & 0xFF);
        }
        const float df = __half2float(d);
        const float mf = __half2float(dmin);
        for (int j = 0; j < 256; ++j) {
          const int sb32 = j / 32;
          const int base = (sb32 / 2) * 32 + (j % 32);
          const int shift = 4 * (sb32 & 1);
          const int code = (qs[base] >> shift) & 0xF;
          w.values[b * 256 + j] =
              df * static_cast<float>(sc[sb32]) * static_cast<float>(code) -
              mf * static_cast<float>(mn[sb32]);
        }
      });
  return w;
}

/// Random Q5_K blocks: the Q4_K header, 32 high-bit bytes, 128 nibble bytes.
Experts MakeQ5K(std::size_t e, std::size_t m, std::size_t k,
                std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 256);
  w.packed.resize(blocks * 176);
  w.values.resize(e * m * k);
  gufo::test::ParallelXorShift32Blocks(
      blocks, seed, 178, [&](std::size_t b, std::uint32_t* state) {
        std::uint8_t* blk = w.packed.data() + b * 176;
        const __half d = __float2half(Uniform(state, 0.02F) + 0.03F);
        const __half dmin = __float2half(Uniform(state, 0.01F) + 0.015F);
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &dmin, 2);
        std::uint8_t sc[8];
        std::uint8_t mn[8];
        for (int i = 0; i < 8; ++i) {
          sc[i] = static_cast<std::uint8_t>(NextRandom(state) % 64);
          mn[i] = static_cast<std::uint8_t>(NextRandom(state) % 64);
        }
        std::uint8_t* scales = blk + 4;
        for (int i = 0; i < 4; ++i) {
          scales[i] =
              static_cast<std::uint8_t>(sc[i] | ((sc[i + 4] >> 4) << 6));
          scales[i + 4] =
              static_cast<std::uint8_t>(mn[i] | ((mn[i + 4] >> 4) << 6));
          scales[i + 8] = static_cast<std::uint8_t>((sc[i + 4] & 0xF) |
                                                    ((mn[i + 4] & 0xF) << 4));
        }
        std::uint8_t* qh = blk + 16;
        for (int i = 0; i < 32; ++i) {
          qh[i] = static_cast<std::uint8_t>(NextRandom(state) & 0xFF);
        }
        std::uint8_t* qs = blk + 48;
        for (int i = 0; i < 128; ++i) {
          qs[i] = static_cast<std::uint8_t>(NextRandom(state) & 0xFF);
        }
        const float df = __half2float(d);
        const float mf = __half2float(dmin);
        for (int j = 0; j < 256; ++j) {
          const int sb32 = j / 32;
          const int base = (sb32 / 2) * 32 + (j % 32);
          const int shift = 4 * (sb32 & 1);
          const int code =
              ((qs[base] >> shift) & 0xF) | (((qh[j % 32] >> sb32) & 1) << 4);
          w.values[b * 256 + j] =
              df * static_cast<float>(sc[sb32]) * static_cast<float>(code) -
              mf * static_cast<float>(mn[sb32]);
        }
      });
  return w;
}

/// Random Q6_K blocks: 128 low-nibble bytes, 64 high-bit bytes, 16 int8
/// scales, d (ggml's block_q6_K and dequantize_row_q6_K).
Experts MakeQ6K(std::size_t e, std::size_t m, std::size_t k,
                std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 256);
  w.packed.resize(blocks * 210);
  w.values.resize(e * m * k);
  gufo::test::ParallelXorShift32Blocks(
      blocks, seed, 209, [&](std::size_t b, std::uint32_t* state) {
        std::uint8_t* blk = w.packed.data() + b * 210;
        for (int i = 0; i < 192; ++i)
          blk[i] = static_cast<std::uint8_t>(NextRandom(state) & 0xFF);
        auto* sc = reinterpret_cast<std::int8_t*>(blk + 192);
        for (int i = 0; i < 16; ++i)
          sc[i] = static_cast<std::int8_t>(
              static_cast<int>(NextRandom(state) % 97) - 48);
        const __half d = __float2half(Uniform(state, 0.0005F) + 0.001F);
        std::memcpy(blk + 208, &d, 2);
        const float df = __half2float(d);
        const std::uint8_t* ql = blk;
        const std::uint8_t* qh = blk + 128;
        float* y = w.values.data() + b * 256;
        for (int n = 0; n < 2; ++n) {
          for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 =
                ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] =
                df * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            y[l + 32] =
                df * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            y[l + 64] =
                df * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            y[l + 96] =
                df * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
          }
          y += 128;
          ql += 64;
          qh += 32;
          sc += 8;
        }
      });
  return w;
}

/// Random Q5_1 blocks: d, m, 32 high bits, 16 packed low nibbles.
Experts MakeQ5_1(std::size_t e, std::size_t m, std::size_t k,
                 std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 32);
  w.packed.resize(blocks * 24);
  w.values.resize(e * m * k);
  gufo::test::ParallelXorShift32Blocks(
      blocks, seed, 19, [&](std::size_t b, std::uint32_t* state) {
        std::uint8_t* blk = w.packed.data() + b * 24;
        const __half d = __float2half(Uniform(state, 0.02F) + 0.03F);
        const __half mn = __float2half(Uniform(state, 0.5F));
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &mn, 2);
        const std::uint32_t qh = NextRandom(state);
        std::memcpy(blk + 4, &qh, 4);
        std::uint8_t* qs = blk + 8;
        for (int i = 0; i < 16; ++i) {
          qs[i] = static_cast<std::uint8_t>(NextRandom(state) & 0xFF);
        }
        const float df = __half2float(d);
        const float mf = __half2float(mn);
        for (int j = 0; j < 32; ++j) {
          const int low = j < 16 ? (qs[j] & 0xF) : (qs[j - 16] >> 4);
          const int code = low | (static_cast<int>((qh >> j) & 1U) << 4);
          w.values[b * 32 + j] = df * static_cast<float>(code) + mf;
        }
      });
  return w;
}

/// Q5_1 blocks quantized from Gaussian weights as llama.cpp's
/// quantize_row_q5_1 does (m = block minimum, d = (max - min) / 31), so the
/// dequantized values centre on zero like a model's weights.
Experts MakeQuantizedQ5_1(std::size_t e, std::size_t m, std::size_t k,
                          std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 32);
  w.packed.resize(blocks * 24);
  w.values.resize(e * m * k);
  constexpr float kTwoPi = 6.28318530717958647692F;
  gufo::test::ParallelXorShift32Blocks(
      blocks, seed, 64, [&](std::size_t b, std::uint32_t* state) {
        float x[32];
        for (float& v : x) {
          const float u1 =
              (static_cast<float>(NextRandom(state) >> 8) + 1.0F) / 16777217.0F;
          const float u2 =
              static_cast<float>(NextRandom(state) >> 8) / 16777216.0F;
          v = 0.02F * std::sqrt(-2.0F * std::log(u1)) * std::cos(kTwoPi * u2);
        }
        const float lo = *std::min_element(x, x + 32);
        const float hi = *std::max_element(x, x + 32);
        const float scale = (hi - lo) / 31.0F;
        const float inverse = scale != 0.0F ? 1.0F / scale : 0.0F;
        std::uint8_t* blk = w.packed.data() + b * 24;
        const __half d = __float2half(scale);
        const __half mn = __float2half(lo);
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &mn, 2);
        std::uint32_t qh = 0;
        std::uint8_t* qs = blk + 8;
        int codes[32];
        for (int j = 0; j < 32; ++j) {
          codes[j] =
              std::min(31, static_cast<int>((x[j] - lo) * inverse + 0.5F));
          qh |= static_cast<std::uint32_t>(codes[j] >> 4) << j;
        }
        for (int j = 0; j < 16; ++j) {
          qs[j] = static_cast<std::uint8_t>((codes[j] & 0xF) |
                                            ((codes[j + 16] & 0xF) << 4));
        }
        std::memcpy(blk + 4, &qh, 4);
        const float df = __half2float(d);
        const float mf = __half2float(mn);
        for (int j = 0; j < 32; ++j) {
          w.values[b * 32 + j] = df * static_cast<float>(codes[j]) + mf;
        }
      });
  return w;
}

/// Random Q8_0 blocks: d and 32 signed codes.
Experts MakeQ8_0(std::size_t e, std::size_t m, std::size_t k,
                 std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 32);
  w.packed.resize(blocks * 34);
  w.values.resize(e * m * k);
  gufo::test::ParallelXorShift32Blocks(
      blocks, seed, 33, [&](std::size_t b, std::uint32_t* state) {
        std::uint8_t* blk = w.packed.data() + b * 34;
        const __half d = __float2half(Uniform(state, 0.02F) + 0.03F);
        std::memcpy(blk, &d, 2);
        const float df = __half2float(d);
        for (int j = 0; j < 32; ++j) {
          const auto q = static_cast<std::int8_t>(NextRandom(state) & 0xFF);
          blk[2 + j] = static_cast<std::uint8_t>(q);
          w.values[b * 32 + j] = df * static_cast<float>(q);
        }
      });
  return w;
}

struct Result {
  double vs_mmq;
  double vs_ref;
  double mmq_vs_ref;
  double scale;
  double mmq_sq_error = 0.0;
  double ref_sq = 0.0;
};

const char* TypeName(q::WeightType type) {
  return type == q::WeightType::kQ4_K   ? "Q4_K"
         : type == q::WeightType::kQ5_K ? "Q5_K"
         : type == q::WeightType::kQ5_1 ? "Q5_1"
         : type == q::WeightType::kQ6_K ? "Q6_K"
                                        : "Q8_0";
}

/// Runs the MMQ tier and the F16 route over the same routing and reports
/// the worst absolute errors of the F16 route against the tier and against
/// an F64 reference over the dequantized weights (the tier's own F64 gap is
/// its activation quantization).
Result Run(q::WeightType type, std::size_t n_tokens, std::size_t used,
           std::size_t experts, std::size_t m, std::size_t k,
           std::uint32_t seed, std::uint32_t tile_rows = 48,
           float input_scale = 2.0F) {
  const Experts w =
      type == q::WeightType::kQ4_K   ? MakeQ4K(experts, m, k, seed)
      : type == q::WeightType::kQ5_K ? MakeQ5K(experts, m, k, seed)
      : type == q::WeightType::kQ5_1 ? MakeQ5_1(experts, m, k, seed)
                                     : MakeQ8_0(experts, m, k, seed);
  const std::size_t slots = n_tokens * used;
  // Skewed top-k without replacement: the low experts see most rows.
  std::vector<std::int32_t> ids(slots);
  std::uint32_t state = seed ^ 0x5A5A5A5AU;
  for (std::size_t t = 0; t < n_tokens; ++t) {
    std::vector<std::int32_t> chosen;
    while (chosen.size() < used) {
      const std::uint32_t r = NextRandom(&state);
      const auto e =
          static_cast<std::int32_t>((r % 3 == 0 ? r / 3 % 4 : r / 3) % experts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
        chosen.push_back(e);
      }
    }
    std::copy(chosen.begin(), chosen.end(), ids.begin() + t * used);
  }
  std::vector<float> x(n_tokens * k);
  for (float& v : x) {
    v = Uniform(&state, input_scale);
  }
  std::vector<std::uint32_t> counts(experts, 0);
  for (std::int32_t e : ids) {
    ++counts[e];
  }
  std::uint32_t max_bucket = 0;
  for (std::uint32_t c : counts) {
    max_bucket = std::max(max_bucket, (c + 15u) / 16u * 16u);
  }

  std::uint8_t* d_w = Upload(w.packed);
  float* d_x = Upload(x);
  std::int32_t* d_ids = Upload(ids);
  std::uint32_t* d_counts = Upload(counts);
  const std::size_t compact = q::RoutedCompactRows(slots, experts);
  std::vector<std::int32_t> zeros(compact + experts + 1, 0);
  std::int32_t* d_bounds = Upload(std::vector<std::int32_t>(experts + 1, 0));
  std::int32_t* d_cursors = Upload(std::vector<std::int32_t>(experts, 0));
  std::int32_t* d_rows_token = Upload(zeros);
  std::int32_t* d_rows_slot = Upload(zeros);
  std::vector<float> zero_out(slots * m, 0.0F);
  float* d_mmq = Upload(zero_out);

  const auto mmq_raw =
      type == q::WeightType::kQ4_K   ? qwen4exp_mmq_q4_K_moe_raw
      : type == q::WeightType::kQ5_K ? qwen4exp_mmq_q5_K_moe_raw
      : type == q::WeightType::kQ5_1 ? qwen4exp_mmq_q5_1_moe_raw
                                     : qwen4exp_mmq_q8_0_moe_raw;
  const int rc =
      mmq_raw(d_w, d_x, d_ids, d_mmq, static_cast<int>(m), static_cast<int>(k),
              static_cast<int>(n_tokens), static_cast<int>(experts),
              static_cast<int>(used), nullptr);
  if (rc != 0) {
    throw std::runtime_error("MMQ routed GEMM failed");
  }
  // The F16 route over the same assignments: F16 activation rows and the
  // host-built tile map. `used == 1` (the down projection's view) gathers
  // slot rows; the gate/up view gathers tokens.
  q::RoutedCompact(d_ids, d_counts, d_bounds, d_cursors, d_rows_token,
                   d_rows_slot, static_cast<std::uint32_t>(n_tokens),
                   static_cast<std::uint32_t>(used),
                   static_cast<std::uint32_t>(experts), nullptr);
  const auto bounds = Download(d_bounds, experts + 1);
  const auto token_rows = Download(d_rows_token, compact);
  const auto slot_rows = Download(d_rows_slot, compact);
  std::vector<bool> seen(slots, false);
  for (std::size_t e = 0; e < experts; ++e) {
    for (auto row = bounds[e]; row < bounds[e + 1]; ++row) {
      const auto slot = slot_rows[row];
      if (static_cast<std::uint32_t>(row - bounds[e]) >= counts[e]) {
        if (slot != -1 || token_rows[row] != -1)
          throw std::runtime_error(
              "routed padding retained a stale assignment");
      } else {
        if (slot < 0 || static_cast<std::size_t>(slot) >= slots || seen[slot] ||
            ids[slot] != static_cast<std::int32_t>(e) ||
            token_rows[row] != slot / static_cast<std::int32_t>(used))
          throw std::runtime_error("routed compaction lost an assignment");
        seen[slot] = true;
      }
    }
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end())
    throw std::runtime_error("routed compaction omitted a slot");
  std::vector<__half> x_half(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    x_half[i] = __float2half(x[i]);
  }
  // The 128-row tile is the wide down projection (F16 output only): the F32
  // output comes from 48-row tiles, so the F16 check below compares the two
  // tile heights bit for bit.
  const std::uint32_t f32_rows = tile_rows == 128 ? 48 : tile_rows;
  const auto tile_map = [&](std::uint32_t rows) {
    std::vector<std::int32_t> map;
    for (std::size_t e = 0; e < experts; ++e) {
      const std::uint32_t padded = (counts[e] + 15u) / 16u * 16u;
      for (std::uint32_t j = 0; j < (padded + rows - 1) / rows; ++j)
        map.push_back(static_cast<std::int32_t>(e | (j << 16)));
    }
    return map;
  };
  const std::vector<std::int32_t> tiles = tile_map(f32_rows);
  const std::vector<std::int32_t> half_tiles = tile_map(tile_rows);
  __half* d_x_half = nullptr;
  CheckHip(hipMalloc(&d_x_half, x_half.size() * sizeof(__half)),
           "exact F16 input allocation");
  CheckHip(hipMemcpy(d_x_half, x_half.data(), x_half.size() * sizeof(__half),
                     hipMemcpyHostToDevice),
           "F16 input upload");
  std::int32_t* d_tiles = Upload(tiles);
  std::int32_t* d_half_tiles = Upload(half_tiles);
  float* d_f16 = Upload(zero_out);
  if (!q::RoutedF16Gemm(d_w, type, d_x_half, d_tiles,
                        static_cast<std::uint32_t>(tiles.size()), f32_rows,
                        d_bounds, d_rows_token, d_rows_slot, nullptr, d_f16,
                        nullptr, m, k, nullptr)) {
    throw std::runtime_error("routed F16 GEMM rejected the shape");
  }
  // The F16-output route (the up and down projections' rows) must match
  // the F32 output to F16 rounding.
  constexpr std::size_t kHalfGuard = 16;
  const __half half_guard = __float2half(123.0F);
  __half* d_f16_half =
      Upload(std::vector<__half>(slots * m + kHalfGuard, half_guard));
  if (!q::RoutedF16Gemm(d_w, type, d_x_half, d_half_tiles,
                        static_cast<std::uint32_t>(half_tiles.size()),
                        tile_rows, d_bounds, d_rows_token, d_rows_slot, nullptr,
                        nullptr, d_f16_half, m, k, nullptr)) {
    throw std::runtime_error("routed F16 GEMM (F16 out) rejected the shape");
  }
  CheckHip(hipDeviceSynchronize(), "routed GEMMs");
  const auto mmq = Download(d_mmq, slots * m);
  const auto f16 = Download(d_f16, slots * m);
  const auto f16_half = Download(d_f16_half, slots * m);
  for (std::size_t i = 0; i < slots * m; ++i) {
    const __half expected = __float2half(f16[i]);
    if (std::memcmp(&expected, &f16_half[i], sizeof(__half)) != 0) {
      throw std::runtime_error("routed F16 output changed rounding");
    }
  }
  const auto half_tail = Download(d_f16_half + slots * m, kHalfGuard);
  for (__half value : half_tail) {
    if (std::memcmp(&value, &half_guard, sizeof(__half)) != 0)
      throw std::runtime_error("routed F16 output overwrote its guard");
  }

  // Prefill pairs gate/up for buckets the separate 16- and 48-row tiles take.
  if ((tile_rows == 16 || tile_rows == 48) &&
      (type == q::WeightType::kQ4_K || type == q::WeightType::kQ5_K ||
       type == q::WeightType::kQ8_0)) {
    // Different gate/up weights, with the up scale small enough that these
    // deliberately large synthetic weights do not overflow the F16 output.
    auto up = w.packed;
    // Q4_K and Q5_K carry a scale and a minimum per superblock; Q8_0 one
    // FP16 scale per 32-element block.
    const std::size_t block_bytes = type == q::WeightType::kQ4_K   ? 144
                                    : type == q::WeightType::kQ5_K ? 176
                                                                   : 34;
    const std::vector<std::uint32_t> scale_offsets =
        type == q::WeightType::kQ8_0 ? std::vector<std::uint32_t>{0U}
                                     : std::vector<std::uint32_t>{0U, 2U};
    for (std::size_t b = 0; b < up.size(); b += block_bytes) {
      for (std::size_t offset : scale_offsets) {
        __half scale;
        std::memcpy(&scale, up.data() + b + offset, sizeof(scale));
        scale = __float2half(__half2float(scale) / 1024.0F);
        std::memcpy(up.data() + b + offset, &scale, sizeof(scale));
      }
    }
    auto* d_up = Upload(up);
    __half* d_pair = nullptr;
    CheckHip(hipMalloc(&d_pair, (slots * m + kHalfGuard) * sizeof(__half)),
             "paired output allocation");
    const std::vector<__half> pair_initial(slots * m + kHalfGuard, half_guard);
    CheckHip(
        hipMemcpy(d_pair, pair_initial.data(),
                  pair_initial.size() * sizeof(__half), hipMemcpyHostToDevice),
        "paired output upload");
    if (!q::RoutedF16Gemm(d_up, type, d_x_half, d_tiles,
                          static_cast<std::uint32_t>(tiles.size()), tile_rows,
                          d_bounds, d_rows_token, d_rows_slot, d_f16, nullptr,
                          d_f16_half, m, k, nullptr)) {
      throw std::runtime_error("separate routed SwiGLU launch failed");
    }
    const auto separate = Download(d_f16_half, slots * m);
    {
      constexpr std::uint32_t pair_rows = 128;
      std::vector<std::int32_t> gate_tiles;
      for (std::size_t e = 0; e < experts; ++e) {
        for (std::uint32_t j = 0; j < (counts[e] + pair_rows - 1) / pair_rows;
             ++j) {
          gate_tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
        }
      }
      auto* d_gate_tiles = Upload(gate_tiles);
      auto launch_pair = [&] {
        if (!q::RoutedGatedF16Gemm(
                d_w, d_up, type, d_x_half, d_gate_tiles,
                static_cast<std::uint32_t>(gate_tiles.size()), d_bounds,
                d_rows_token, d_rows_slot, d_pair, m, k, nullptr)) {
          throw std::runtime_error("paired routed SwiGLU launch failed");
        }
      };
      // The paired launch must write the whole output itself; stale results
      // can hide an incomplete launch grid.
      CheckHip(hipMemcpy(d_pair, pair_initial.data(),
                         pair_initial.size() * sizeof(__half),
                         hipMemcpyHostToDevice),
               "paired output reset");
      launch_pair();
      const auto paired = Download(d_pair, slots * m);
      for (std::size_t i = 0; i < paired.size(); ++i) {
        const float a = __half2float(separate[i]);
        const float b = __half2float(paired[i]);
        // The independent epilogue permits either sign of zero; every
        // numerical value must match, including subnormal F16 values.
        if (!std::isfinite(a) || !std::isfinite(b) || a != b) {
          throw std::runtime_error(
              "paired routed SwiGLU differs at " + std::to_string(i) + ": " +
              std::to_string(a) + " vs " + std::to_string(b));
        }
      }
      const auto guard = Download(d_pair + slots * m, kHalfGuard);
      if (std::memcmp(guard.data(), pair_initial.data() + slots * m,
                      kHalfGuard * sizeof(__half)) != 0)
        throw std::runtime_error("paired output overwrote its guard");
      launch_pair();
      const auto replay = Download(d_pair, slots * m);
      if (std::memcmp(paired.data(), replay.data(),
                      paired.size() * sizeof(__half)) != 0) {
        throw std::runtime_error("paired routed SwiGLU replay changed bits");
      }
      CheckHip(hipFree(d_gate_tiles), "paired tile map free");
    }
    CheckHip(hipFree(d_up), "paired up free");
    CheckHip(hipFree(d_pair), "paired output free");
  }

  Result r{0.0, 0.0, 0.0, 0.0};
  // The F64 dots run on worker threads a block of slots at a time, each in
  // its serial order; the comparisons below then fold them in slot order, so
  // every result and the NMSE sum keep their serial bits.
  constexpr std::size_t kRefSlots = 256;
  std::vector<double> refs(std::min(slots, kRefSlots) * m);
  for (std::size_t s = 0; s < slots; ++s) {
    if (s % kRefSlots == 0) {
      const std::size_t first = s;
      const std::size_t count = std::min(kRefSlots, slots - first) * m;
      gufo::test::ParallelFor(count, [&](std::size_t j) {
        const std::size_t slot = first + j / m;
        const std::size_t row = j % m;
        const float* wr = w.values.data() +
                          (static_cast<std::size_t>(ids[slot]) * m + row) * k;
        const float* xr = x.data() + slot / used * k;
        double ref = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
          ref += static_cast<double>(wr[i]) * xr[i];
        }
        refs[j] = ref;
      });
    }
    for (std::size_t row = 0; row < m; ++row) {
      const double ref = refs[(s % kRefSlots) * m + row];
      const float f = f16[s * m + row];
      if (!std::isfinite(f)) {
        throw std::runtime_error("routed F16 output is not finite");
      }
      const float v = mmq[s * m + row];
      r.vs_mmq = std::max(r.vs_mmq, std::abs(static_cast<double>(v - f)));
      r.vs_ref = std::max(r.vs_ref, std::abs(ref - f));
      r.mmq_vs_ref = std::max(r.mmq_vs_ref, std::abs(ref - v));
      r.scale = std::max(r.scale, std::abs(ref));
      r.mmq_sq_error += (ref - v) * (ref - v);
      r.ref_sq += ref * ref;
    }
  }
  std::cout << TypeName(type) << " routed n=" << n_tokens << " used=" << used
            << " E=" << experts << " m=" << m << " k=" << k
            << ": worst |F16 - MMQ| " << r.vs_mmq << ", worst |F16 - F64| "
            << r.vs_ref << ", worst |MMQ - F64| " << r.mmq_vs_ref
            << ", MMQ NMSE " << r.mmq_sq_error / r.ref_sq << " (scale "
            << r.scale << ", widest bucket " << max_bucket << ")\n";
  for (void* p :
       {static_cast<void*>(d_w), static_cast<void*>(d_x),
        static_cast<void*>(d_ids), static_cast<void*>(d_counts),
        static_cast<void*>(d_bounds), static_cast<void*>(d_cursors),
        static_cast<void*>(d_rows_token), static_cast<void*>(d_rows_slot),
        static_cast<void*>(d_mmq), static_cast<void*>(d_x_half),
        static_cast<void*>(d_tiles), static_cast<void*>(d_half_tiles),
        static_cast<void*>(d_f16), static_cast<void*>(d_f16_half)}) {
    (void)hipFree(p);
  }
  return r;
}

bool Ok(const Result& r) {
  // The tier quantizes the activations to 8 bits per 32-wide block, the F16
  // route rounds them (and the dequantized weights) to F16, so the two
  // agree to the tier's quantization; the F16 route sits well inside it.
  return r.vs_mmq < 1e-2 * r.scale && r.vs_ref < 2e-3 * r.scale &&
         r.mmq_vs_ref < 1e-2 * r.scale;
}

/// The activations as quantize_q8_1 hands them to the dot products: each
/// 32-wide block becomes its F16 scale times the rounded codes.
std::vector<float> Q8_1Activations(const std::vector<float>& x) {
  std::vector<float> out(x.size());
  for (std::size_t b = 0; b < x.size(); b += 32) {
    float amax = 0.0F;
    for (std::size_t i = b; i < b + 32; ++i)
      amax = std::max(amax, std::abs(x[i]));
    const float d = amax / 127.0F;
    const float dh = __half2float(__float2half(d));
    for (std::size_t i = b; i < b + 32; ++i)
      out[i] = amax == 0.0F ? 0.0F : dh * std::round(x[i] / d);
  }
  return out;
}

/// Reports the vector tier (decode and verify widths) against F64 dots over
/// the dequantized weights, for the gate/up (640 x 2560) and down
/// (2560 x 640) shapes: with the exact activations (the tier's error is its
/// activation quantization, so this reports rather than gates) and with the
/// q8_1 activations it consumes (ggml's q8_1 contract; only F16 scale and sum
/// rounding remain). "Q5_1 quantized" blocks centre like a model's weights.
void ReportVectorAccuracy() {
  constexpr int experts = 8;
  struct Case {
    q::WeightType type;
    bool quantized;
  };
  for (const bool down : {false, true}) {
    const int rows = down ? 2560 : 640;
    const int cols = down ? 640 : 2560;
    const int used = down ? 1 : 2;
    const std::vector<Case> cases =
        down ? std::vector<Case>{{q::WeightType::kQ5_1, false},
                                 {q::WeightType::kQ5_1, true},
                                 {q::WeightType::kQ8_0, false}}
             : std::vector<Case>{{q::WeightType::kQ4_K, false},
                                 {q::WeightType::kQ5_K, false},
                                 {q::WeightType::kQ5_1, false},
                                 {q::WeightType::kQ5_1, true},
                                 {q::WeightType::kQ8_0, false}};
    for (const auto [type, quantized] : cases) {
      for (const int n : {1, 4, 8}) {
        const std::uint32_t seed =
            0x7EC70000U + 256U * static_cast<int>(type) + (down ? 64U : 0U) + n;
        const Experts w =
            quantized ? MakeQuantizedQ5_1(experts, rows, cols, seed)
            : type == q::WeightType::kQ4_K ? MakeQ4K(experts, rows, cols, seed)
            : type == q::WeightType::kQ5_K ? MakeQ5K(experts, rows, cols, seed)
            : type == q::WeightType::kQ5_1
                ? MakeQ5_1(experts, rows, cols, seed)
                : MakeQ8_0(experts, rows, cols, seed);
        std::uint32_t state = seed ^ 0xA5A5A5A5U;
        std::vector<float> x(static_cast<std::size_t>(n) * cols);
        for (float& v : x)
          v = Uniform(&state, 2.0F);
        std::vector<std::int32_t> ids(static_cast<std::size_t>(n) * used);
        for (std::size_t i = 0; i < ids.size(); ++i)
          ids[i] = static_cast<std::int32_t>((3 * i + 1) % experts);
        auto* dw = Upload(w.packed);
        auto* dx = Upload(x);
        auto* di = Upload(ids);
        auto* dout = Upload(std::vector<float>(ids.size() * rows, 0.0F));
        if (qwen4exp_mmq_moe_vec(static_cast<int>(type), dw, dx, di, dout, rows,
                                 cols, n, experts, used, nullptr))
          throw std::runtime_error("vector accuracy launch failed");
        const auto out = Download(dout, ids.size() * rows);
        const auto xq = Q8_1Activations(x);
        double worst = 0.0, error = 0.0, norm = 0.0;
        double worst_q = 0.0, error_q = 0.0;
        for (std::size_t s = 0; s < ids.size(); ++s) {
          const float* xr = x.data() + (s / used) * cols;
          const float* xqr = xq.data() + (s / used) * cols;
          for (int row = 0; row < rows; ++row) {
            const float* wr =
                w.values.data() +
                (static_cast<std::size_t>(ids[s]) * rows + row) * cols;
            double ref = 0.0, ref_q = 0.0;
            for (int i = 0; i < cols; ++i) {
              ref += static_cast<double>(wr[i]) * xr[i];
              ref_q += static_cast<double>(wr[i]) * xqr[i];
            }
            const double e = ref - out[s * rows + row];
            const double eq = ref_q - out[s * rows + row];
            worst = std::max(worst, std::abs(e));
            worst_q = std::max(worst_q, std::abs(eq));
            error += e * e;
            error_q += eq * eq;
            norm += ref * ref;
          }
        }
        std::cout << TypeName(type) << (quantized ? " quantized" : "")
                  << " vector n=" << n << " m=" << rows << " k=" << cols
                  << ": worst |vector - F64| " << worst << ", NMSE "
                  << error / norm << "; against the q8_1 activations: worst "
                  << worst_q << ", NMSE " << error_q / norm << '\n';
        for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx),
                        static_cast<void*>(di), static_cast<void*>(dout)})
          (void)hipFree(p);
      }
    }
  }
}

enum class VectorShape { kGate, kDown, kNarrowGate };

void CheckVectorGrouping(VectorShape shape) {
  constexpr int experts = 8;
  const bool down = shape == VectorShape::kDown;
  const bool narrow = shape == VectorShape::kNarrowGate;
  const int cols = down ? 640 : narrow ? 2048 : 2560;
  const int tokens = down ? 640 : narrow ? 8 : 64;
  const int used = down ? 1 : narrow ? 8 : 3;
  constexpr std::size_t guard = 16;
  constexpr float poison = -1234567.0F;
  const std::vector<q::WeightType> formats =
      down     ? std::vector{q::WeightType::kQ5_1, q::WeightType::kQ8_0}
      : narrow ? std::vector{q::WeightType::kQ4_K, q::WeightType::kQ5_K}
               : std::vector{q::WeightType::kQ4_K, q::WeightType::kQ5_K,
                             q::WeightType::kQ5_1, q::WeightType::kQ8_0};
  std::vector<float> x(tokens * cols);
  std::uint32_t seed = 37;
  // Mix ordinary and small activations: saturated SwiGLU alone misses
  // rounding changes that appear in real predictor inputs.
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = Uniform(&seed, !down && (i / cols) % 2 ? 1.0F / 128.0F : 2.0F);
  std::vector<std::int32_t> ids(tokens * used);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < used; ++j)
      ids[t * used + j] =
          j == 1 || (down && t % 11 == 1) ? -1 : (t + j) % experts;
  if (!down) {
    // Exercise both repeated experts across tokens and duplicate slots
    // within one token; each output must retain its original slot.
    ids[2] = ids[0];
    ids[6 * used + 2] = ids[6 * used];
  }
  auto* dx = Upload(x);
  auto* di = Upload(ids);
  const int first_rows = down ? 2560 : narrow ? 512 : 64;
  const int last_rows = narrow ? first_rows : first_rows + 1;
  for (int rows = first_rows; rows <= last_rows; ++rows) {
    std::vector<Experts> weights, paired_weights;
    if (down) {
      weights = {MakeQ5_1(experts, rows, cols, 17),
                 MakeQ8_0(experts, rows, cols, 23)};
      paired_weights = {MakeQ5_1(experts, rows, cols, 79),
                        MakeQ8_0(experts, rows, cols, 83)};
    } else {
      weights = {MakeQ4K(experts, rows, cols, 11),
                 MakeQ5K(experts, rows, cols, 13)};
      paired_weights = {MakeQ4K(experts, rows, cols, 71),
                        MakeQ5K(experts, rows, cols, 73)};
      if (!narrow) {
        weights.push_back(MakeQ5_1(experts, rows, cols, 17));
        weights.push_back(MakeQ8_0(experts, rows, cols, 23));
        paired_weights.push_back(MakeQ5_1(experts, rows, cols, 79));
        paired_weights.push_back(MakeQ8_0(experts, rows, cols, 83));
      }
    }
    const std::size_t count = tokens * used * rows;
    const std::vector<float> dirty(count + 2 * guard, poison);
    auto* scalar = Upload(dirty);
    auto* batch = Upload(dirty);
    auto* paired_scalar = Upload(dirty);
    auto* paired_batch = Upload(dirty);
    const auto check_output = [&](const float* device, int n) {
      const auto output = Download(device, dirty.size());
      for (std::size_t i = 0; i < output.size(); ++i) {
        if (i < guard || i >= guard + n * used * rows) {
          if (output[i] != poison)
            throw std::runtime_error("routed vector output guard changed");
          continue;
        }
        const std::size_t slot = (i - guard) / rows;
        const bool zero =
            ids[slot] < 0 || (ids[slot] == 0 && (i - guard) % rows == 0);
        if (!std::isfinite(output[i]) || output[i] == poison ||
            (zero && output[i] != 0.0F))
          throw std::runtime_error("routed vector did not write a valid row");
      }
      return output;
    };
    for (std::size_t f = 0; f < weights.size(); ++f) {
      // Every format starts with an F16 scale. A nonfinite projection must
      // still produce zero, just as an inactive expert does.
      const __half infinite_scale = __float2half(INFINITY);
      std::memcpy(weights[f].packed.data(), &infinite_scale,
                  sizeof(infinite_scale));
      std::memcpy(paired_weights[f].packed.data(), &infinite_scale,
                  sizeof(infinite_scale));
      auto* wb = Upload(paired_weights[f].packed);
      auto* w = Upload(weights[f].packed);
      CheckHip(hipMemcpy(scalar, dirty.data(), dirty.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "poison scalar output");
      for (int t = 0; t < tokens; ++t)
        if (qwen4exp_mmq_moe_vec(static_cast<int>(formats[f]), w, dx + t * cols,
                                 di + t * used,
                                 scalar + guard + t * used * rows, rows, cols,
                                 1, experts, used, nullptr))
          throw std::runtime_error("scalar routed vector launch failed");
      const auto reference = check_output(scalar, tokens);
      CheckHip(hipMemcpy(paired_scalar, dirty.data(),
                         dirty.size() * sizeof(float), hipMemcpyHostToDevice),
               "poison paired reference");
      if (qwen4exp_mmq_moe_vec(static_cast<int>(formats[f]), wb, dx, di,
                               paired_scalar + guard, rows, cols, tokens,
                               experts, used, nullptr))
        throw std::runtime_error("paired reference projection failed");
      const auto reference_b = check_output(paired_scalar, tokens);
      const auto widths =
          down ? std::vector{2,  3,  4,  7,  8,   10,  20, 21,
                             30, 40, 79, 80, 160, 319, 640}
               : std::vector{2, 3, 4, 7, 8, 9, 16, 31, 32, 33, 64};
      for (int n : widths) {
        if (n > tokens)
          break;
        CheckHip(hipMemcpy(batch, dirty.data(), dirty.size() * sizeof(float),
                           hipMemcpyHostToDevice),
                 "poison batched output");
        if (qwen4exp_mmq_moe_vec(static_cast<int>(formats[f]), w, dx, di,
                                 batch + guard, rows, cols, n, experts, used,
                                 nullptr))
          throw std::runtime_error("batched routed vector launch failed");
        const auto output = check_output(batch, n);
        if (std::memcmp(reference.data() + guard, output.data() + guard,
                        n * used * rows * sizeof(float)) != 0)
          throw std::runtime_error("routed vector grouping changed format " +
                                   std::to_string(f) + " width " +
                                   std::to_string(n));
      }
      for (int n : {1, 4, 7}) {
        CheckHip(hipMemcpy(batch, dirty.data(), dirty.size() * sizeof(float),
                           hipMemcpyHostToDevice),
                 "poison paired gate");
        CheckHip(hipMemcpy(paired_batch, dirty.data(),
                           dirty.size() * sizeof(float), hipMemcpyHostToDevice),
                 "poison paired up");
        if (qwen4exp_mmq_moe_vec(static_cast<int>(formats[f]), w, dx, di,
                                 batch + guard, rows, cols, n, experts, used,
                                 nullptr, wb, paired_batch + guard))
          throw std::runtime_error("paired vector projection failed");
        const auto gate = check_output(batch, n);
        const auto up = check_output(paired_batch, n);
        const std::size_t bytes = n * used * rows * sizeof(float);
        if (std::memcmp(reference.data() + guard, gate.data() + guard, bytes) ||
            std::memcmp(reference_b.data() + guard, up.data() + guard, bytes))
          throw std::runtime_error(
              "paired vector differs from separate projections");
      }
      if (formats[f] == q::WeightType::kQ4_K ||
          formats[f] == q::WeightType::kQ5_K ||
          formats[f] == q::WeightType::kQ8_0) {
        // Compare the fused vector path with the original GPU SwiGLU too:
        // inactive experts, nonfinite scales and a ragged last row must
        // retain their exact values and output guards.
        q::Swiglu(scalar + guard, paired_scalar + guard, count, nullptr);
        const auto gated_reference = Download(scalar, dirty.size());
        const auto gated_widths =
            !down && !narrow && formats[f] == q::WeightType::kQ4_K
                ? std::vector{1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 31, 32, 33, 64}
                : std::vector{1, 2, 3, 4, 5, 6, 7, 8};
        for (int n : gated_widths) {
          CheckHip(hipMemcpy(batch, dirty.data(), dirty.size() * sizeof(float),
                             hipMemcpyHostToDevice),
                   "poison gated output");
          if (qwen4exp_mmq_moe_gated_vec(static_cast<int>(formats[f]), w, wb,
                                         dx, di, batch + guard, rows, cols, n,
                                         experts, used, nullptr))
            throw std::runtime_error("gated vector launch failed");
          const auto gated = check_output(batch, n);
          if (std::memcmp(gated_reference.data() + guard, gated.data() + guard,
                          n * used * rows * sizeof(float)) != 0) {
            for (int i = 0; i < n * used * rows; ++i) {
              if (std::memcmp(&gated_reference[guard + i], &gated[guard + i],
                              sizeof(float)) != 0) {
                std::cerr << "first changed slot/row=" << i
                          << " expected=" << std::hexfloat
                          << gated_reference[guard + i]
                          << " actual=" << gated[guard + i] << std::defaultfloat
                          << '\n';
                break;
              }
            }
            throw std::runtime_error(
                "gated vector changed SwiGLU output for format " +
                std::to_string(f) + " width " + std::to_string(n) +
                (down ? " down rows" : " gate rows"));
          }
        }
      }
      CheckHip(hipFree(wb), "paired weight free");
      CheckHip(hipFree(w), "grouping weight free");
    }
    CheckHip(hipFree(scalar), "scalar output free");
    CheckHip(hipFree(batch), "batch output free");
    CheckHip(hipFree(paired_scalar), "paired reference free");
    CheckHip(hipFree(paired_batch), "paired output free");
  }
  CheckHip(hipFree(dx), "grouping input free");
  CheckHip(hipFree(di), "grouping IDs free");
}

void CheckPairedMmq() {
  constexpr int experts = 8, rows = 64, cols = 512, tokens = 65, used = 3;
  const auto a = MakeQ4K(experts, rows, cols, 11);
  const auto b = MakeQ4K(experts, rows, cols, 23);
  std::vector<float> x(tokens * cols);
  std::uint32_t seed = 37;
  for (auto& v : x)
    v = Uniform(&seed, 2.0F);
  std::vector<std::int32_t> ids(tokens * used);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < used; ++j)
      ids[t * used + j] = (t + j) % experts;
  auto* wa = Upload(a.packed);
  auto* wb = Upload(b.packed);
  auto* dx = Upload(x);
  auto* di = Upload(ids);
  const std::vector<float> zeros(tokens * used * rows);
  auto* ra = Upload(zeros);
  auto* rb = Upload(zeros);
  auto* pa = Upload(zeros);
  auto* pb = Upload(zeros);
  if (qwen4exp_mmq_q4_K_moe_raw(wa, dx, di, ra, rows, cols, tokens, experts,
                                used, nullptr) ||
      qwen4exp_mmq_q4_K_moe_raw(wb, dx, di, rb, rows, cols, tokens, experts,
                                used, nullptr) ||
      qwen4exp_mmq_q4_K_moe_pair_unique(wa, wb, dx, di, pa, pb, rows, cols,
                                        tokens, experts, used, nullptr)) {
    throw std::runtime_error("paired MMQ launch failed");
  }
  const bool equal = Download(ra, zeros.size()) == Download(pa, zeros.size()) &&
                     Download(rb, zeros.size()) == Download(pb, zeros.size());
  for (void* ptr :
       {static_cast<void*>(wa), static_cast<void*>(wb), static_cast<void*>(dx),
        static_cast<void*>(di), static_cast<void*>(ra), static_cast<void*>(rb),
        static_cast<void*>(pa), static_cast<void*>(pb)})
    CheckHip(hipFree(ptr), "paired MMQ free");
  if (!equal)
    throw std::runtime_error("paired MMQ differs from separate projections");
}

/// The Q4_K experts of a prompt pass (RoutedInt8Q4K) against the mmq tiles and
/// SwigluKernel, bit for bit: buckets of 0, 1, 15 to 17, 128, 129 and more
/// rows, a zero row, and activations from tiny to large, for an mmq tile width.
void CheckInt8Experts(std::uint32_t mmq_cols) {
  constexpr std::uint32_t experts = 12, ff = 512, hidden = 1024, used = 2;
  constexpr std::array<std::uint32_t, experts> sizes{0,  1,   15,  16, 17, 31,
                                                     47, 128, 129, 2,  0,  270};
  std::vector<std::int32_t> ids;
  for (std::uint32_t e = 0; e < experts; ++e)
    ids.insert(ids.end(), sizes[e], static_cast<std::int32_t>(e));
  const auto slots = static_cast<std::uint32_t>(ids.size());
  const std::uint32_t tokens = slots / used;
  if (tokens * used != slots)
    throw std::runtime_error("the bucket sizes must fill every slot");
  // Slot s of the expert order goes to slot 263 s: a bucket's tokens lie apart.
  std::vector<std::int32_t> mixed(slots);
  for (std::uint32_t s = 0; s < slots; ++s)
    mixed[s * std::uint64_t{263} % slots] = ids[s];
  const auto gate = MakeQ4K(experts, ff, hidden, 11);
  const auto up = MakeQ4K(experts, ff, hidden, 23);
  const auto down = MakeQ4K(experts, hidden, ff, 31);
  std::vector<float> x(std::size_t{tokens} * hidden);
  std::uint32_t seed = 37;
  for (std::uint32_t t = 0; t < tokens; ++t)
    for (std::uint32_t i = 0; i < hidden; ++i)
      x[t * hidden + i] = Uniform(&seed, t % 3 == 0   ? 0.01F
                                         : t % 3 == 1 ? 2.0F
                                                      : 60.0F);
  std::fill_n(x.begin() + 5 * hidden, hidden, 0.0F);
  std::vector<std::int32_t> tiles;
  for (std::uint32_t e = 0; e < experts; ++e)
    for (std::uint32_t j = 0; j * q::RoutedInt8TileRows(mmq_cols) < sizes[e];
         ++j)
      tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
  auto* wg = Upload(gate.packed);
  auto* wu = Upload(up.packed);
  auto* wd = Upload(down.packed);
  auto* dx = Upload(x);
  auto* di = Upload(mixed);
  auto* dt = Upload(tiles);
  auto* bounds = Upload(std::vector<std::int32_t>(experts + 1));
  auto* by_token = Upload(std::vector<std::int32_t>(slots));
  auto* by_slot = Upload(std::vector<std::int32_t>(slots));
  const std::vector<float> mid(std::size_t{slots} * ff, 7.0F);
  const std::vector<float> wide(std::size_t{slots} * hidden, 7.0F);
  auto* ref_mid = Upload(mid);
  auto* ref_up = Upload(mid);
  auto* ref_down = Upload(wide);
  auto* got_mid = Upload(mid);
  auto* got_down = Upload(wide);
  auto* quantized = Upload(std::vector<std::uint8_t>(
      std::max(std::size_t{tokens} * hidden, std::size_t{slots} * ff) / 128 *
      144));
  qwen4exp_mmq_set_routed_max_expert_rows(270);
  qwen4exp_mmq_set_routed_tile_cols(static_cast<int>(mmq_cols));
  if (qwen4exp_mmq_q4_K_moe_pair_unique(wg, wu, dx, di, ref_mid, ref_up, ff,
                                        hidden, tokens, experts, used,
                                        nullptr) != 0)
    throw std::runtime_error("reference gate/up failed");
  q::Swiglu(ref_mid, ref_up, mid.size(), nullptr);
  if (qwen4exp_mmq_q4_K_moe_raw(wd, ref_mid, di, ref_down, hidden, ff, slots,
                                experts, 1, nullptr) != 0)
    throw std::runtime_error("reference down failed");
  qwen4exp_mmq_set_routed_max_expert_rows(0);
  qwen4exp_mmq_set_routed_tile_cols(0);
  if (qwen4exp_mmq_routed_rows(di, bounds, by_token, by_slot, tokens, experts,
                               used, nullptr) != 0)
    throw std::runtime_error("routed rows failed");
  const auto n_tiles = static_cast<std::uint32_t>(tiles.size());
  if (qwen4exp_mmq_quantize_rows(dx, quantized, hidden, tokens, nullptr) != 0 ||
      !q::RoutedInt8Q4K(wg, wu, quantized, dt, n_tiles, bounds, by_token,
                        by_slot, got_mid, ff, hidden, mmq_cols, nullptr) ||
      qwen4exp_mmq_quantize_rows(ref_mid, quantized, ff, slots, nullptr) != 0 ||
      !q::RoutedInt8Q4K(wd, nullptr, quantized, dt, n_tiles, bounds, by_slot,
                        by_slot, got_down, hidden, ff, mmq_cols, nullptr))
    throw std::runtime_error("integer routed GEMM rejected the shape");
  const auto same = [&](const std::vector<float>& a,
                        const std::vector<float>& b, const char* what) {
    std::size_t different = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
      different += std::bit_cast<std::uint32_t>(a[i]) !=
                   std::bit_cast<std::uint32_t>(b[i]);
    if (different != 0)
      throw std::runtime_error(std::string("integer routed ") + what +
                               " differs from the mmq tiles in " +
                               std::to_string(different) + " of " +
                               std::to_string(a.size()) + " values, width " +
                               std::to_string(mmq_cols));
  };
  same(Download(ref_mid, mid.size()), Download(got_mid, mid.size()), "SwiGLU");
  same(Download(ref_down, wide.size()), Download(got_down, wide.size()),
       "down");
  for (void* pointer : std::initializer_list<void*>{
           wg, wu, wd, dx, di, dt, bounds, by_token, by_slot, ref_mid, ref_up,
           ref_down, got_mid, got_down, quantized})
    CheckHip(hipFree(pointer), "integer experts free");
}

/// The Q8_0 experts of a prompt pass give a token the same bytes wherever it
/// lies in its expert's bucket: in token order, reversed and shifted.
void CheckQ8BucketPlace() {
  constexpr std::uint32_t experts = 2, ff = 512, hidden = 2048;
  constexpr std::uint32_t tokens = 301, padded = 304;
  const auto gate = MakeQ8_0(experts, ff, hidden, 41);
  const auto up = MakeQ8_0(experts, ff, hidden, 43);
  const auto down = MakeQ8_0(experts, hidden, ff, 47);
  std::vector<__half> x(std::size_t{tokens} * hidden);
  std::uint32_t seed = 53;
  for (std::uint32_t t = 0; t < tokens; ++t)
    for (std::uint32_t i = 0; i < hidden; ++i)
      x[t * hidden + i] = __float2half(Uniform(&seed, t % 3 == 0   ? 0.01F
                                                      : t % 3 == 1 ? 2.0F
                                                                   : 60.0F));
  std::vector<std::int32_t> tiles;
  for (std::int32_t e = 0; e < std::int32_t{experts}; ++e)
    for (std::int32_t j = 0; j * 128 < std::int32_t{tokens}; ++j)
      tiles.push_back(e | (j << 16));
  const auto n_tiles = static_cast<std::uint32_t>(tiles.size());
  auto* wg = Upload(gate.packed);
  auto* wu = Upload(up.packed);
  auto* wd = Upload(down.packed);
  auto* dx = Upload(x);
  auto* dt = Upload(tiles);
  auto* bounds =
      Upload(std::vector<std::int32_t>{0, padded, std::int32_t{2 * padded}});
  std::vector<__half> first_mid;
  std::vector<__half> first_down;
  for (const int order : {0, 1, 2}) {
    std::vector<std::int32_t> by_token(2 * padded, -1);
    std::vector<std::int32_t> by_slot(2 * padded, -1);
    for (std::uint32_t e = 0; e < experts; ++e)
      for (std::uint32_t t = 0; t < tokens; ++t) {
        const auto at = order == 0   ? t
                        : order == 1 ? tokens - 1 - t
                                     : (t + 37) % tokens;
        by_token[e * padded + at] = static_cast<std::int32_t>(t);
        by_slot[e * padded + at] = static_cast<std::int32_t>(2 * t + e);
      }
    auto* rows_token = Upload(by_token);
    auto* rows_slot = Upload(by_slot);
    auto* in_place = Upload(std::vector<__half>(std::size_t{2} * padded * ff));
    auto* mid = Upload(std::vector<__half>(std::size_t{2} * tokens * ff));
    auto* out = Upload(std::vector<__half>(std::size_t{2} * tokens * hidden));
    const auto type = q::WeightType::kQ8_0;
    if (!q::RoutedGatedF16Gemm(wg, wu, type, dx, dt, n_tiles, bounds,
                               rows_token, rows_slot, mid, ff, hidden,
                               nullptr) ||
        !q::RoutedGatedF16Gemm(wg, wu, type, dx, dt, n_tiles, bounds,
                               rows_token, nullptr, in_place, ff, hidden,
                               nullptr) ||
        !q::RoutedF16Gemm(wd, type, in_place, dt, n_tiles, 128, bounds, nullptr,
                          rows_slot, nullptr, nullptr, out, hidden, ff,
                          nullptr))
      throw std::runtime_error("Q8_0 bucket place launch rejected the shape");
    const auto got_mid = Download(mid, std::size_t{2} * tokens * ff);
    const auto got_down = Download(out, std::size_t{2} * tokens * hidden);
    if (order == 0) {
      first_mid = got_mid;
      first_down = got_down;
      if (std::all_of(got_down.begin(), got_down.end(),
                      [](__half v) { return __half2float(v) == 0.0F; }))
        throw std::runtime_error("Q8_0 bucket place wrote no rows");
    } else if (std::memcmp(first_mid.data(), got_mid.data(),
                           got_mid.size() * sizeof(__half)) != 0 ||
               std::memcmp(first_down.data(), got_down.data(),
                           got_down.size() * sizeof(__half)) != 0) {
      throw std::runtime_error("a Q8_0 expert row depends on its bucket place");
    }
    for (void* pointer : std::initializer_list<void*>{rows_token, rows_slot,
                                                      in_place, mid, out})
      CheckHip(hipFree(pointer), "Q8_0 bucket place free");
  }
  std::cout << "Q8_0 experts: same bytes in three bucket orders\n";
  for (void* pointer : std::initializer_list<void*>{wg, wu, wd, dx, dt, bounds})
    CheckHip(hipFree(pointer), "Q8_0 bucket place free");
}

/// Decode-shaped gated experts (640 x 2560, top-10 of 32): a multi-token
/// launch must equal one launch per token bit for bit, with and without
/// caller-quantized rows, because a batched decode cycle and an isolated
/// one must produce the same tokens.
void CheckGatedDecodeShape() {
  constexpr int experts = 32, rows = 640, cols = 2560, used = 10, tokens = 8;
  for (const auto type :
       {q::WeightType::kQ4_K, q::WeightType::kQ5_K, q::WeightType::kQ8_0}) {
    const auto make = [&](std::uint32_t seed) {
      return type == q::WeightType::kQ4_K ? MakeQ4K(experts, rows, cols, seed)
             : type == q::WeightType::kQ5_K
                 ? MakeQ5K(experts, rows, cols, seed)
                 : MakeQ8_0(experts, rows, cols, seed);
    };
    const auto a = make(101), b = make(202);
    std::vector<float> x(tokens * cols);
    std::uint32_t seed = 99;
    for (auto& v : x)
      v = Uniform(&seed, 0.05F);
    std::vector<std::int32_t> ids(tokens * used);
    for (int t = 0; t < tokens; ++t)
      for (int j = 0; j < used; ++j)
        ids[t * used + j] = (t * 3 + j * 7) % experts;
    ids[1] = -1;
    ids[2] = ids[0];
    auto* wa = Upload(a.packed);
    auto* wb = Upload(b.packed);
    auto* dx = Upload(x);
    auto* di = Upload(ids);
    const std::size_t count = std::size_t{tokens} * used * rows;
    auto* single = Upload(std::vector<float>(count, 0.0F));
    auto* batch = Upload(std::vector<float>(count, 0.0F));
    for (int t = 0; t < tokens; ++t)
      if (qwen4exp_mmq_moe_gated_vec(
              static_cast<int>(type), wa, wb, dx + t * cols, di + t * used,
              single + static_cast<std::size_t>(t) * used * rows, rows, cols, 1,
              experts, used, nullptr))
        throw std::runtime_error("single-token gated launch failed");
    const auto reference = Download(single, count);
    for (int n = 2; n <= tokens; ++n) {
      CheckHip(hipMemset(batch, 0xff, count * sizeof(float)), "hipMemset");
      if (qwen4exp_mmq_moe_gated_vec(static_cast<int>(type), wa, wb, dx, di,
                                     batch, rows, cols, n, experts, used,
                                     nullptr))
        throw std::runtime_error("multi-token gated launch failed");
      const auto out = Download(batch, count);
      if (std::memcmp(
              reference.data(), out.data(),
              static_cast<std::size_t>(n) * used * rows * sizeof(float)) != 0) {
        std::size_t i = 0;
        while (std::memcmp(&reference[i], &out[i], sizeof(float)) == 0)
          ++i;
        throw std::runtime_error(
            std::string(
                "gated decode shape differs from single-token launches: ") +
            TypeName(type) + " n=" + std::to_string(n) + " first index " +
            std::to_string(i));
      }
    }
    std::cout << TypeName(type) << " gated 640x2560 top-10: 2..8 tokens equal "
              << "per-token launches\n";
    for (void* p : {static_cast<void*>(wa), static_cast<void*>(wb),
                    static_cast<void*>(dx), static_cast<void*>(di),
                    static_cast<void*>(single), static_cast<void*>(batch)})
      (void)hipFree(p);
  }
}

// Wide Q8_0 uses per-slot masks, even when RouterBatch has already written
// split groups for the same ids. Check both ends of its 9..16-row range.
void CheckWideQ8Routing() {
  constexpr int used = 8, rows = 64, cols = 512, tokens = 16;
  constexpr int slots = tokens * used;
  constexpr int type = static_cast<int>(q::WeightType::kQ8_0);
  auto* gate = Upload(MakeQ8_0(used, rows, cols, 101).packed);
  auto* up = Upload(MakeQ8_0(used, rows, cols, 202).packed);
  std::vector<float> x(tokens * cols);
  std::uint32_t seed = 77;
  for (auto& v : x)
    v = Uniform(&seed, 0.05F);
  auto* dx = Upload(x);
  // Every token uses all eight experts. The split records occupy only the
  // start of each list, not the grouped kernel's anchor count.
  auto* router = Upload(std::vector<float>(used * cols));
  auto* logits = Upload(std::vector<float>(slots));
  auto* weights = Upload(std::vector<float>(slots));
  auto* ids = Upload(std::vector<std::int32_t>(slots));
  auto* groups = Upload(std::vector<std::int32_t>(2 + 2 * slots * 18));
  auto* order = Upload(std::vector<std::int32_t>(3 * slots + 1));
  auto* state = Upload(std::vector<std::uint8_t>(q::RouterBatchStateBytes()));
  auto* reference = Upload(std::vector<float>(slots * rows));
  auto* routed = Upload(std::vector<float>(slots * rows));
  for (int n : {9, tokens}) {
    const auto count = n * used * rows;
    CheckHip(hipMemset(routed, 0xff, count * sizeof(float)), "clear routed");
    if (!q::RouterBatch(router, q::WeightType::kF32, dx, logits, ids, weights,
                        n, used, cols, used, used, state, groups, order,
                        nullptr) ||
        qwen4exp_mmq_moe_gated_vec(type, gate, up, dx, ids, reference, rows,
                                   cols, n, used, used, nullptr) ||
        qwen4exp_mmq_moe_gated_vec_routed(type, gate, up, dx, nullptr, ids,
                                          groups, routed, rows, cols, n, used,
                                          used, nullptr))
      throw std::runtime_error("wide routed Q8_0 launch failed");
    if (std::memcmp(Download(reference, count).data(),
                    Download(routed, count).data(), count * sizeof(float)))
      throw std::runtime_error("wide routed Q8_0 changed the gated output");
  }
  for (void* p :
       std::array<void*, 12>{gate, up, dx, router, logits, weights, ids, groups,
                             order, state, reference, routed})
    CheckHip(hipFree(p), "wide Q8_0 free");
}

/// Check both sides of the grouped and split-route dispatch boundaries.
/// A row's gate/up output must equal its single-token
/// launch bit for bit, whatever batch it shares, or the text of a request
/// would depend on its neighbours and on its own draft lengths.
void CheckGatedWideShape() {
  constexpr int experts = 64, rows = 512, cols = 2048, used = 8, tokens = 128;
  for (const auto type : {q::WeightType::kQ4_K, q::WeightType::kQ5_K}) {
    const auto a = type == q::WeightType::kQ4_K
                       ? MakeQ4K(experts, rows, cols, 303)
                       : MakeQ5K(experts, rows, cols, 303);
    const auto b = type == q::WeightType::kQ4_K
                       ? MakeQ4K(experts, rows, cols, 404)
                       : MakeQ5K(experts, rows, cols, 404);
    std::vector<float> x(tokens * cols);
    std::uint32_t seed = 77;
    for (auto& v : x)
      v = Uniform(&seed, 0.05F);
    // Every fourth row shares one expert set (multi-token groups); the rest
    // spread over the experts (single-token groups and partial overlaps).
    std::vector<std::int32_t> ids(tokens * used);
    for (int t = 0; t < tokens; ++t)
      for (int j = 0; j < used; ++j)
        ids[t * used + j] = (t % 4 == 0 ? j * 3 : t * 5 + j * 11) % experts;
    ids[1] = -1;
    ids[2] = ids[0];
    auto* wa = Upload(a.packed);
    auto* wb = Upload(b.packed);
    auto* dx = Upload(x);
    auto* di = Upload(ids);
    const std::size_t count = std::size_t{tokens} * used * rows;
    auto* single = Upload(std::vector<float>(count, 0.0F));
    auto* batch = Upload(std::vector<float>(count, 0.0F));
    for (int t = 0; t < tokens; ++t)
      if (qwen4exp_mmq_moe_gated_vec(
              static_cast<int>(type), wa, wb, dx + t * cols, di + t * used,
              single + static_cast<std::size_t>(t) * used * rows, rows, cols, 1,
              experts, used, nullptr))
        throw std::runtime_error("single-token gated launch failed");
    const auto reference = Download(single, count);
    for (const int n : {2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32, 64, 65, 128}) {
      CheckHip(hipMemset(batch, 0xff, count * sizeof(float)), "hipMemset");
      if (qwen4exp_mmq_moe_gated_vec(static_cast<int>(type), wa, wb, dx, di,
                                     batch, rows, cols, n, experts, used,
                                     nullptr))
        throw std::runtime_error("wide gated launch failed");
      const auto out = Download(batch, count);
      if (std::memcmp(
              reference.data(), out.data(),
              static_cast<std::size_t>(n) * used * rows * sizeof(float)) != 0) {
        std::size_t i = 0;
        while (std::memcmp(&reference[i], &out[i], sizeof(float)) == 0)
          ++i;
        throw std::runtime_error(
            std::string("wide gated batch differs from single-token "
                        "launches: ") +
            TypeName(type) + " n=" + std::to_string(n) + " first index " +
            std::to_string(i));
      }
    }
    std::cout << TypeName(type)
              << " gated 512x2048 top-8: 2..128 tokens equal per-token "
                 "launches\n";
    for (void* p : {static_cast<void*>(wa), static_cast<void*>(wb),
                    static_cast<void*>(dx), static_cast<void*>(di),
                    static_cast<void*>(single), static_cast<void*>(batch)})
      (void)hipFree(p);
  }
}

/// The Q6_K output head over 2..8 caller-quantized inputs must give every
/// input the logits of its one-input launch bit for bit.
void CheckQ6KHeadWidths() {
  constexpr int rows = 1027, cols = 2048, tokens = 8;
  constexpr std::size_t kBlockBytes = 128 + 64 + 16 + 2;  // block_q6_K
  const std::size_t blocks = std::size_t{rows} * (cols / 256);
  std::vector<std::uint8_t> w(blocks * kBlockBytes);
  std::uint32_t seed = 4242;
  for (std::size_t b = 0; b < blocks; ++b) {
    auto* blk = w.data() + b * kBlockBytes;
    for (int i = 0; i < 128 + 64; ++i)
      blk[i] = static_cast<std::uint8_t>(NextRandom(&seed));
    for (int i = 0; i < 16; ++i)
      blk[192 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(
          static_cast<int>(NextRandom(&seed) % 63) - 31));
    const __half d = __float2half(0.0005F + 0.001F * (b % 7));
    std::memcpy(blk + 208, &d, sizeof(d));
  }
  std::vector<float> x(tokens * cols);
  for (auto& v : x)
    v = Uniform(&seed, 1.0F);
  auto* dw = Upload(w);
  auto* dx = Upload(x);
  void* dq = nullptr;
  CheckHip(hipMalloc(&dq, qwen4exp_mmq_q8_1_bytes(tokens, cols)), "hipMalloc");
  if (qwen4exp_mmq_quantize_q8_1(dx, dq, tokens, cols, nullptr))
    throw std::runtime_error("head input quantization failed");
  const std::size_t count = std::size_t{tokens} * rows;
  auto* single = Upload(std::vector<float>(count, 0.0F));
  auto* batch = Upload(std::vector<float>(count, 0.0F));
  for (int t = 0; t < tokens; ++t)
    if (qwen4exp_mmq_q6_K_dense_vec_preq(
            dw,
            static_cast<const std::uint8_t*>(dq) +
                qwen4exp_mmq_q8_1_bytes(t, cols),
            single + static_cast<std::size_t>(t) * rows, rows, 1, cols,
            nullptr))
      throw std::runtime_error("one-input head launch failed");
  const auto reference = Download(single, count);
  for (int n = 2; n <= tokens; ++n) {
    if (qwen4exp_mmq_q6_K_dense_vec_preq(dw, dq, batch, rows, n, cols, nullptr))
      throw std::runtime_error("multi-input head launch failed");
    const auto out = Download(batch, count);
    if (std::memcmp(reference.data(), out.data(),
                    static_cast<std::size_t>(n) * rows * sizeof(float)) != 0) {
      std::size_t i = 0;
      while (std::memcmp(&reference[i], &out[i], sizeof(float)) == 0)
        ++i;
      throw std::runtime_error(
          "Q6_K head differs from one-input launches: n=" + std::to_string(n) +
          " first index " + std::to_string(i));
    }
  }
  std::cout << "Q6_K head 1027x2048: 2..8 inputs equal one-input launches\n";
  for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx), dq,
                  static_cast<void*>(single), static_cast<void*>(batch)})
    (void)hipFree(p);
}

/// The WMMA Q6_K output head over 1..32 caller-quantized inputs: every
/// width gives each input its one-input logits bit for bit, and the logits
/// stay within float rounding of the dp4a head.
void CheckQ6KHeadWmma() {
  constexpr int rows = 1027, cols = 2048, tokens = 32;
  constexpr std::size_t kBlockBytes = 128 + 64 + 16 + 2;  // block_q6_K
  const std::size_t blocks = std::size_t{rows} * (cols / 256);
  std::vector<std::uint8_t> w(blocks * kBlockBytes);
  std::uint32_t seed = 9191;
  for (std::size_t b = 0; b < blocks; ++b) {
    auto* blk = w.data() + b * kBlockBytes;
    for (int i = 0; i < 128 + 64; ++i)
      blk[i] = static_cast<std::uint8_t>(NextRandom(&seed));
    for (int i = 0; i < 16; ++i)
      blk[192 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(
          static_cast<int>(NextRandom(&seed) % 255) - 127));
    const __half d = __float2half(0.0005F + 0.001F * (b % 7));
    std::memcpy(blk + 208, &d, sizeof(d));
  }
  std::vector<float> x(std::size_t{tokens} * cols);
  for (auto& v : x)
    v = Uniform(&seed, 1.0F);
  auto* dw = Upload(w);
  auto* dx = Upload(x);
  void* dq = nullptr;
  CheckHip(hipMalloc(&dq, qwen4exp_mmq_q8_1_bytes(tokens, cols)), "hipMalloc");
  if (qwen4exp_mmq_quantize_q8_1(dx, dq, tokens, cols, nullptr))
    throw std::runtime_error("head input quantization failed");
  const std::size_t count = std::size_t{tokens} * rows;
  auto* single = Upload(std::vector<float>(count, 0.0F));
  auto* batch = Upload(std::vector<float>(count, 0.0F));
  auto* dp4a = Upload(std::vector<float>(count, 0.0F));
  const auto* q8 = static_cast<const std::uint8_t*>(dq);
  for (int t = 0; t < tokens; ++t) {
    const void* xt = q8 + qwen4exp_mmq_q8_1_bytes(t, cols);
    if (qwen4exp_mmq_q6_K_head_wmma_preq(
            dw, xt, single + static_cast<std::size_t>(t) * rows, rows, 1, cols,
            nullptr) ||
        qwen4exp_mmq_q6_K_dense_vec_preq(
            dw, xt, dp4a + static_cast<std::size_t>(t) * rows, rows, 1, cols,
            nullptr))
      throw std::runtime_error("one-input head launch failed");
  }
  const auto reference = Download(single, count);
  const auto old = Download(dp4a, count);
  double worst = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double diff = std::fabs(double{reference[i]} - double{old[i]});
    const double bound = 2e-3 + 1e-5 * std::fabs(double{old[i]});
    if (!(diff <= bound))
      throw std::runtime_error("WMMA Q6_K head drifts from the dp4a head at " +
                               std::to_string(i) + ": " +
                               std::to_string(reference[i]) + " vs " +
                               std::to_string(old[i]));
    worst = std::max(worst, diff);
  }
  for (const int n : {2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                      12, 13, 14, 15, 16, 17, 20, 24, 31, 32}) {
    CheckHip(hipMemset(batch, 0xff, count * sizeof(float)), "hipMemset");
    if (qwen4exp_mmq_q6_K_head_wmma_preq(dw, dq, batch, rows, n, cols, nullptr))
      throw std::runtime_error("multi-input WMMA head launch failed");
    const auto out = Download(batch, count);
    if (std::memcmp(reference.data(), out.data(),
                    static_cast<std::size_t>(n) * rows * sizeof(float)) != 0) {
      std::size_t i = 0;
      while (std::memcmp(&reference[i], &out[i], sizeof(float)) == 0)
        ++i;
      throw std::runtime_error(
          "WMMA Q6_K head differs from one-input launches: n=" +
          std::to_string(n) + " first index " + std::to_string(i));
    }
  }
  std::cout << "WMMA Q6_K head 1027x2048: 2..32 inputs equal one-input "
               "launches; largest difference from the dp4a head "
            << worst << "\n";
  for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx), dq,
                  static_cast<void*>(single), static_cast<void*>(batch),
                  static_cast<void*>(dp4a)})
    (void)hipFree(p);
}

/// Routing over `experts` with host-built tile maps for one token range.
struct Routing {
  std::vector<std::int32_t> ids;
  std::vector<std::uint32_t> counts;
  std::int32_t* d_bounds = nullptr;
  std::int32_t* d_rows_token = nullptr;
  std::int32_t* d_rows_slot = nullptr;
  std::size_t slots = 0;

  Routing(const std::vector<std::int32_t>& all_ids, std::size_t first,
          std::size_t n_tokens, std::size_t used, std::size_t experts)
      : ids(all_ids.begin() + first * used,
            all_ids.begin() + (first + n_tokens) * used),
        counts(experts, 0),
        slots(n_tokens * used) {
    for (const auto e : ids)
      ++counts[e];
    auto* d_ids = Upload(ids);
    auto* d_counts = Upload(counts);
    auto* d_cursors = Upload(std::vector<std::int32_t>(experts, 0));
    const std::size_t compact = q::RoutedCompactRows(slots, experts);
    d_bounds = Upload(std::vector<std::int32_t>(experts + 1, 0));
    d_rows_token = Upload(std::vector<std::int32_t>(compact, 0));
    d_rows_slot = Upload(std::vector<std::int32_t>(compact, 0));
    q::RoutedCompact(d_ids, d_counts, d_bounds, d_cursors, d_rows_token,
                     d_rows_slot, static_cast<std::uint32_t>(n_tokens),
                     static_cast<std::uint32_t>(used),
                     static_cast<std::uint32_t>(experts), nullptr);
    CheckHip(hipDeviceSynchronize(), "routing compaction");
    for (void* p : {static_cast<void*>(d_ids), static_cast<void*>(d_counts),
                    static_cast<void*>(d_cursors)})
      (void)hipFree(p);
  }
  ~Routing() {
    for (void* p :
         {static_cast<void*>(d_bounds), static_cast<void*>(d_rows_token),
          static_cast<void*>(d_rows_slot)})
      (void)hipFree(p);
  }
  std::int32_t* Tiles(std::uint32_t tile_rows, std::uint32_t* n) const {
    std::vector<std::int32_t> tiles;
    for (std::size_t e = 0; e < counts.size(); ++e)
      for (std::uint32_t j = 0; j < (counts[e] + tile_rows - 1) / tile_rows;
           ++j)
        tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
    *n = static_cast<std::uint32_t>(tiles.size());
    return tiles.empty() ? nullptr : Upload(tiles);
  }
};

/// Paired 128-row gate/up launch (the wide prefill route): F16 SwiGLU rows.
std::vector<__half> PairedSwiglu(const Routing& r, const void* gate,
                                 const void* up, q::WeightType type,
                                 const __half* x, std::size_t m,
                                 std::size_t k) {
  std::uint32_t n = 0;
  auto* tiles = r.Tiles(128, &n);
  auto* out = Upload(std::vector<__half>(r.slots * m, __float2half(-7.0F)));
  if (!q::RoutedGatedF16Gemm(gate, up, type, x, tiles, n, r.d_bounds,
                             r.d_rows_token, r.d_rows_slot, out, m, k, nullptr))
    throw std::runtime_error("paired routed launch rejected");
  CheckHip(hipDeviceSynchronize(), "paired routed launch");
  auto host = Download(out, r.slots * m);
  (void)hipFree(tiles);
  (void)hipFree(out);
  return host;
}

/// Separate gate (F32) and up (SwiGLU, F16) launches at one tile height (the
/// short-pass and decode-batch route). `gate_out` receives the F32 gate.
std::vector<__half> SeparateSwiglu(const Routing& r, const void* gate,
                                   const void* up, q::WeightType type,
                                   const __half* x, std::size_t m,
                                   std::size_t k, std::uint32_t tile_rows,
                                   std::vector<float>* gate_out = nullptr) {
  std::uint32_t n = 0;
  auto* tiles = r.Tiles(tile_rows, &n);
  auto* g = Upload(std::vector<float>(r.slots * m, -7.0F));
  auto* out = Upload(std::vector<__half>(r.slots * m, __float2half(-7.0F)));
  if (!q::RoutedF16Gemm(gate, type, x, tiles, n, tile_rows, r.d_bounds,
                        r.d_rows_token, r.d_rows_slot, nullptr, g, nullptr, m,
                        k, nullptr) ||
      !q::RoutedF16Gemm(up, type, x, tiles, n, tile_rows, r.d_bounds,
                        r.d_rows_token, r.d_rows_slot, g, nullptr, out, m, k,
                        nullptr))
    throw std::runtime_error("separate routed launch rejected");
  CheckHip(hipDeviceSynchronize(), "separate routed launch");
  auto host = Download(out, r.slots * m);
  if (gate_out != nullptr)
    *gate_out = Download(g, r.slots * m);
  (void)hipFree(tiles);
  (void)hipFree(g);
  (void)hipFree(out);
  return host;
}

/// Counts differing F16 bit patterns between `a` rows and `b` rows, where
/// b's slot s corresponds to a's slot s + a_offset; reports the first.
std::size_t CountDiffs(const std::vector<__half>& a, std::size_t a_offset,
                       const std::vector<__half>& b, std::size_t m,
                       const std::string& what) {
  std::size_t diffs = 0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    std::uint16_t x, y;
    std::memcpy(&x, &a[a_offset * m + i], 2);
    std::memcpy(&y, &b[i], 2);
    if (x != y) {
      if (diffs == 0)
        std::cout << "  " << what << ": first diff slot " << i / m << " row "
                  << i % m << ": " << __half2float(a[a_offset * m + i])
                  << " vs " << __half2float(b[i]) << '\n';
      ++diffs;
    }
  }
  std::cout << "  " << what << ": " << diffs << " of " << b.size()
            << " values differ\n";
  return diffs;
}

/// Packed random blocks without the dequantized copy (model-sized shapes):
/// every byte random, then sane F16 scales (Q4_K/Q5_K d and dmin; Q5_1 d and
/// m; Q8_0 d).
std::vector<std::uint8_t> MakePacked(q::WeightType type, std::size_t e,
                                     std::size_t m, std::size_t k,
                                     std::uint32_t seed) {
  const bool k_quant = type == q::WeightType::kQ4_K ||
                       type == q::WeightType::kQ5_K ||
                       type == q::WeightType::kQ6_K;
  const std::size_t block = k_quant ? 256 : 32;
  const std::size_t bytes = type == q::WeightType::kQ4_K   ? 144
                            : type == q::WeightType::kQ5_K ? 176
                            : type == q::WeightType::kQ6_K ? 210
                            : type == q::WeightType::kQ5_1 ? 24
                                                           : 34;
  std::vector<std::uint8_t> packed(e * m * (k / block) * bytes);
  // One draw per byte, then one per block, as the serial fill drew them.
  seed = gufo::test::ParallelXorShift32Blocks(
      packed.size(), seed, 1, [&](std::size_t i, std::uint32_t* state) {
        packed[i] = static_cast<std::uint8_t>(NextRandom(state) >> 24);
      });
  gufo::test::ParallelXorShift32Blocks(
      packed.size() / bytes, seed, 1,
      [&](std::size_t block_index, std::uint32_t* state) {
        const std::size_t b = block_index * bytes;
        // Model-like magnitudes: weights near 0.02 against unit activations.
        const float d = k_quant ? 4e-4F * (1.0F + Uniform(state, 0.5F))
                                : 1.5e-3F * (1.0F + Uniform(state, 0.5F));
        const __half dh = __float2half(d);
        if (type == q::WeightType::kQ6_K) {
          // Q6_K keeps d last, after int8 scales near the model's magnitudes.
          const __half d6 = __float2half(d / 24.0F);
          std::memcpy(packed.data() + b + 208, &d6, 2);
          return;
        }
        std::memcpy(packed.data() + b, &dh, 2);
        if (type != q::WeightType::kQ8_0) {
          const __half mh = __float2half(
              type == q::WeightType::kQ5_1 ? -16.0F * d : 0.5F * d);
          std::memcpy(packed.data() + b + 2, &mh, 2);
        }
      });
  return packed;
}

/// Routed F16 down projection (slot rows in and out) at one tile height.
std::vector<__half> RoutedDown(const Routing& r, const void* w,
                               q::WeightType type, const __half* x,
                               std::size_t m, std::size_t k,
                               std::uint32_t tile_rows) {
  std::uint32_t n = 0;
  auto* tiles = r.Tiles(tile_rows, &n);
  auto* out = Upload(std::vector<__half>(r.slots * m, __float2half(-7.0F)));
  if (!q::RoutedF16Gemm(w, type, x, tiles, n, tile_rows, r.d_bounds,
                        r.d_rows_slot, r.d_rows_slot, nullptr, nullptr, out, m,
                        k, nullptr))
    throw std::runtime_error("routed down launch rejected");
  CheckHip(hipDeviceSynchronize(), "routed down launch");
  auto host = Download(out, r.slots * m);
  (void)hipFree(tiles);
  (void)hipFree(out);
  return host;
}

/// The prefill executor's route: activation rows and down outputs apart by
/// more than their width, and gate/up rows left in the buckets' order as
/// panels, which the down projection reads in place. Returns the down rows
/// by slot; throws if a launch writes between them.
std::vector<__half> PanelDown(const Routing& r, const void* gate,
                              const void* up, q::WeightType gate_type,
                              const void* down, q::WeightType down_type,
                              const std::vector<__half>& x, std::size_t first,
                              std::size_t m, std::size_t k, std::size_t used) {
  constexpr std::size_t kPad = 64;
  const __half poison = __float2half(-7.0F);
  const std::size_t n_tokens = r.slots / used;
  std::vector<__half> padded(n_tokens * (k + kPad), poison);
  for (std::size_t t = 0; t < n_tokens; ++t)
    std::copy_n(x.begin() + static_cast<std::ptrdiff_t>((first + t) * k), k,
                padded.begin() + static_cast<std::ptrdiff_t>(t * (k + kPad)));
  std::uint32_t n = 0;
  auto* tiles = r.Tiles(128, &n);
  auto* d_x = Upload(padded);
  auto* panels = Upload(std::vector<__half>(
      q::RoutedCompactRows(r.slots, r.counts.size()) * m, poison));
  auto* out = Upload(std::vector<__half>(r.slots * (k + kPad), poison));
  if (!q::RoutedGatedF16Gemm(gate, up, gate_type, d_x, tiles, n, r.d_bounds,
                             r.d_rows_token, nullptr, panels, m, k, nullptr,
                             k + kPad) ||
      !q::RoutedF16Gemm(down, down_type, panels, tiles, n, 128, r.d_bounds,
                        nullptr, r.d_rows_slot, nullptr, nullptr, out, k, m,
                        nullptr, 0, k + kPad))
    throw std::runtime_error("panel route rejected");
  CheckHip(hipDeviceSynchronize(), "panel route");
  const auto host = Download(out, r.slots * (k + kPad));
  std::vector<__half> rows(r.slots * k);
  for (std::size_t s = 0; s < r.slots; ++s) {
    const auto row = host.begin() + static_cast<std::ptrdiff_t>(s * (k + kPad));
    std::copy_n(row, k, rows.begin() + static_cast<std::ptrdiff_t>(s * k));
    for (std::size_t i = k; i < k + kPad; ++i)
      if (std::memcmp(&row[static_cast<std::ptrdiff_t>(i)], &poison, 2) != 0)
        throw std::runtime_error("panel route wrote between output rows");
  }
  for (void* p : {static_cast<void*>(tiles), static_cast<void*>(d_x),
                  static_cast<void*>(panels), static_cast<void*>(out)})
    (void)hipFree(p);
  return rows;
}

/// A prompt row's expert outputs must not depend on the pass that computes
/// it: the wide prefill pass (paired gate/up and down, 128-row tiles over
/// every token) against short passes over some tokens alone (up to eight
/// rows: separate 16-row tiles; more: the wide routes again, and the 48-row
/// separate tiles), and every separate tile height against the paired route,
/// bit for bit. Model shapes (640 x 2560 gate/up, top-10, ragged buckets
/// over many experts; 2560 x 640 down), or Qwen4-35B-A3B's (512 x 2048,
/// top-8; its Q5_K down needs whole 256-element superblocks).
struct PassShape {
  std::size_t m{640}, k{2560}, used{10};
};

bool CheckPassRoutes(q::WeightType gate_type, q::WeightType down_type,
                     const std::vector<std::uint8_t>* gate_bytes = nullptr,
                     const std::vector<std::uint8_t>* up_bytes = nullptr,
                     std::size_t experts = 128, PassShape shape = {}) {
  const std::size_t m = shape.m, k = shape.k, used = shape.used;
  constexpr std::size_t n_tokens = 1619;
  const auto gate =
      gate_bytes ? *gate_bytes : MakePacked(gate_type, experts, m, k, 0xA11CE);
  const auto up =
      up_bytes ? *up_bytes : MakePacked(gate_type, experts, m, k, 0xB0B0);
  const auto down = MakePacked(down_type, experts, k, m, 0xD0D0);
  auto* d_gate = Upload(gate);
  auto* d_up = Upload(up);
  auto* d_down = Upload(down);
  std::uint32_t state = 0xC2C0C2C0U ^ static_cast<std::uint32_t>(gate_type);
  std::vector<std::int32_t> ids(n_tokens * used);
  for (std::size_t t = 0; t < n_tokens; ++t) {
    std::vector<std::int32_t> chosen;
    while (chosen.size() < used) {
      const std::uint32_t r = NextRandom(&state);
      const auto e = static_cast<std::int32_t>(
          (r % 3 == 0 ? r / 3 % 16 : r / 3) % experts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end())
        chosen.push_back(e);
    }
    std::copy(chosen.begin(), chosen.end(), ids.begin() + t * used);
  }
  std::vector<__half> x(n_tokens * k);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = __float2half(Uniform(&state, (i / k) % 3 == 0 ? 0.05F : 3.0F));
  auto* d_x = Upload(x);
  const std::string name =
      std::string(TypeName(gate_type)) + "/" + TypeName(down_type);
  bool ok = true;
  const Routing all(ids, 0, n_tokens, used, experts);
  const auto paired = PairedSwiglu(all, d_gate, d_up, gate_type, d_x, m, k);
  for (std::uint32_t tile : {16U, 48U}) {
    ok = CountDiffs(
             paired, 0,
             SeparateSwiglu(all, d_gate, d_up, gate_type, d_x, m, k, tile), m,
             name + " gate/up paired vs separate " + std::to_string(tile)) ==
             0 &&
         ok;
  }
  auto* d_act = Upload(paired);
  // The executor sends Q6_K down rows to the 128-row tiles at every width.
  const bool q6k = down_type == q::WeightType::kQ6_K;
  const auto down_tile = [&](std::uint32_t tile) { return q6k ? 128U : tile; };
  const auto wide_down = RoutedDown(all, d_down, down_type, d_act, k, m, 128);
  ok = CountDiffs(wide_down, 0,
                  PanelDown(all, d_gate, d_up, gate_type, d_down, down_type, x,
                            0, m, k, used),
                  k, name + " slot rows vs panels") == 0 &&
       ok;
  for (std::uint32_t tile : {16U, 48U}) {
    if (q6k) {
      if (q::RoutedF16Gemm(d_down, down_type, d_act, nullptr, 1, tile,
                           all.d_bounds, all.d_rows_slot, all.d_rows_slot,
                           nullptr, nullptr, reinterpret_cast<__half*>(d_act),
                           k, m, nullptr)) {
        std::cerr << name << " down accepted " << tile << "-row tiles\n";
        ok = false;
      }
      continue;
    }
    ok = CountDiffs(wide_down, 0,
                    RoutedDown(all, d_down, down_type, d_act, k, m, tile), k,
                    name + " down 128 vs " + std::to_string(tile)) == 0 &&
         ok;
  }
  // Short passes: a restored prompt's tail, ragged middle chunks, and the
  // smallest wide passes.
  for (const auto [first, count] : {std::array<std::size_t, 2>{n_tokens - 7, 7},
                                    std::array<std::size_t, 2>{n_tokens - 1, 1},
                                    std::array<std::size_t, 2>{n_tokens - 9, 9},
                                    std::array<std::size_t, 2>{300, 33},
                                    std::array<std::size_t, 2>{701, 95},
                                    std::array<std::size_t, 2>{1000, 96}}) {
    const Routing part(ids, first, count, used, experts);
    const std::string what = name + " " + std::to_string(count) +
                             "-token pass at " + std::to_string(first);
    const std::uint32_t tile = count <= 8 ? 16 : 48;
    const auto gated = SeparateSwiglu(part, d_gate, d_up, gate_type,
                                      d_x + first * k, m, k, tile);
    ok = CountDiffs(paired, first * used, gated, m, what + " gate/up") == 0 &&
         ok;
    const auto short_down =
        RoutedDown(part, d_down, down_type, d_act + first * used * m, k, m,
                   down_tile(tile));
    ok = CountDiffs(wide_down, first * used, short_down, k, what + " down") ==
             0 &&
         ok;
    if (count > 8) {
      ok = CountDiffs(paired, first * used,
                      PairedSwiglu(part, d_gate, d_up, gate_type,
                                   d_x + first * k, m, k),
                      m, what + " paired gate/up") == 0 &&
           ok;
      ok = CountDiffs(wide_down, first * used,
                      RoutedDown(part, d_down, down_type,
                                 d_act + first * used * m, k, m, 128),
                      k, what + " wide down") == 0 &&
           ok;
      ok = CountDiffs(wide_down, first * used,
                      PanelDown(part, d_gate, d_up, gate_type, d_down,
                                down_type, x, first, m, k, used),
                      k, what + " panels") == 0 &&
           ok;
    }
  }
  for (void* p : {static_cast<void*>(d_gate), static_cast<void*>(d_up),
                  static_cast<void*>(d_down), static_cast<void*>(d_x),
                  static_cast<void*>(d_act)})
    (void)hipFree(p);
  return ok;
}

/// Qwen4-35B-A3B's Q6_K down view (2048 x 512) through the vector tier,
/// one token's eight slots and verification widths, against F64 dots over
/// the dequantized weights and the q8_1 activations the tier consumes.
bool CheckQ6KVector() {
  constexpr int experts = 16, rows = 2048, cols = 512;
  bool ok = true;
  for (const int slots : {8, 16, 24, 32}) {
    const std::uint32_t seed = 0x6C6B0000U + slots;
    const Experts w = MakeQ6K(experts, rows, cols, seed);
    std::uint32_t state = seed ^ 0xA5A5A5A5U;
    std::vector<float> x(static_cast<std::size_t>(slots) * cols);
    for (float& v : x)
      v = Uniform(&state, 2.0F);
    std::vector<std::int32_t> ids(slots);
    for (int i = 0; i < slots; ++i)
      ids[i] = static_cast<std::int32_t>((5 * i + 3) % experts);
    auto* dw = Upload(w.packed);
    auto* dx = Upload(x);
    auto* di = Upload(ids);
    auto* dout = Upload(std::vector<float>(ids.size() * rows, 0.0F));
    if (qwen4exp_mmq_moe_vec(static_cast<int>(q::WeightType::kQ6_K), dw, dx, di,
                             dout, rows, cols, slots, experts, 1, nullptr))
      throw std::runtime_error("Q6_K vector launch failed");
    const auto out = Download(dout, ids.size() * rows);
    const auto xq = Q8_1Activations(x);
    double error = 0.0, norm = 0.0;
    for (int s = 0; s < slots; ++s) {
      for (int row = 0; row < rows; ++row) {
        const float* wr =
            w.values.data() +
            (static_cast<std::size_t>(ids[s]) * rows + row) * cols;
        double ref = 0.0;
        for (int i = 0; i < cols; ++i)
          ref += static_cast<double>(wr[i]) * xq[s * cols + i];
        const double e = ref - out[s * rows + row];
        error += e * e;
        norm += ref * ref;
      }
    }
    std::cout << "Q6_K vector slots=" << slots << ": NMSE against the q8_1 "
              << "activations " << error / norm << '\n';
    // F32 accumulation remains, and the device quantizer's fast-math division
    // can round a near-tie code differently from the host (one code in one
    // block moves a slot's rows by ~1e-3 relative).
    ok = error / norm < 1e-6 && ok;
    for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx),
                    static_cast<void*>(di), static_cast<void*>(dout)})
      (void)hipFree(p);
  }
  return ok;
}

/// The 128-row F16 route over Q6_K down rows (Qwen4-35B-A3B's 2048 x 512)
/// against F64 dots over the dequantized weights and the F16 activations.
bool CheckQ6KWide() {
  constexpr std::size_t experts = 16, m = 2048, k = 512, slots = 600;
  const Experts w = MakeQ6K(experts, m, k, 0x6C6B1000U);
  std::uint32_t state = 0x51A7E;
  std::vector<std::int32_t> ids(slots);
  for (std::size_t i = 0; i < slots; ++i)
    ids[i] = static_cast<std::int32_t>((NextRandom(&state) >> 8) % experts);
  std::vector<__half> x(slots * k);
  for (auto& v : x)
    v = __float2half(Uniform(&state, 2.0F));
  auto* d_w = Upload(w.packed);
  auto* d_x = Upload(x);
  const Routing all(ids, 0, slots, 1, experts);
  const auto out = RoutedDown(all, d_w, q::WeightType::kQ6_K, d_x, m, k, 128);
  double worst = 0.0, scale = 0.0;
  for (std::size_t s = 0; s < slots; ++s) {
    for (std::size_t row = 0; row < m; ++row) {
      const float* wr =
          w.values.data() + (static_cast<std::size_t>(ids[s]) * m + row) * k;
      double ref = 0.0;
      for (std::size_t i = 0; i < k; ++i)
        ref += static_cast<double>(wr[i]) * __half2float(x[s * k + i]);
      worst = std::max(worst, std::abs(ref - __half2float(out[s * m + row])));
      scale = std::max(scale, std::abs(ref));
    }
  }
  std::cout << "Q6_K routed F16 down: worst |F16 route - F64| " << worst
            << " of max " << scale << '\n';
  // The MMQ tier over the same rows (its activations are q8_1).
  std::vector<float> xf(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    xf[i] = __half2float(x[i]);
  auto* d_xf = Upload(xf);
  auto* d_ids = Upload(ids);
  auto* d_mmq = Upload(std::vector<float>(slots * m, 0.0F));
  if (qwen4exp_mmq_q6_K_moe_raw(d_w, d_xf, d_ids, d_mmq, static_cast<int>(m),
                                static_cast<int>(k), static_cast<int>(slots),
                                static_cast<int>(experts), 1, nullptr) != 0)
    throw std::runtime_error("Q6_K MMQ routed GEMM failed");
  const auto mmq = Download(d_mmq, slots * m);
  double worst_mmq = 0.0;
  for (std::size_t s = 0; s < slots; ++s) {
    for (std::size_t row = 0; row < m; ++row) {
      worst_mmq =
          std::max(worst_mmq, std::abs(static_cast<double>(mmq[s * m + row]) -
                                       __half2float(out[s * m + row])));
    }
  }
  std::cout << "Q6_K routed MMQ down: worst |MMQ - F16 route| " << worst_mmq
            << '\n';
  for (void* p : {static_cast<void*>(d_w), static_cast<void*>(d_x),
                  static_cast<void*>(d_xf), static_cast<void*>(d_ids),
                  static_cast<void*>(d_mmq)})
    (void)hipFree(p);
  // F16 weights, activations and output rounding; the tier also quantizes
  // its activations to 8 bits.
  return worst < 2e-3 * scale && worst_mmq < 1e-2 * scale;
}

/// Qwen4-35B-A3B's Q6_K gate/up view (512 x 2048, top-8) across the paired
/// vector path (W_b != nullptr, 1..12 tokens) and the fused gated path
/// (1..8 tokens), checked against separate single-tensor Q6_K vector launches.
bool CheckQ6KGateUp() {
  constexpr int experts = 16, ff = 512, hidden = 2048, used = 8;
  const Experts gate = MakeQ6K(experts, ff, hidden, 0x6C6B2001U);
  const Experts up = MakeQ6K(experts, ff, hidden, 0x6C6B2002U);
  auto* dg = Upload(gate.packed);
  auto* du = Upload(up.packed);
  bool ok = true;
  for (const int tokens : {1, 2, 4, 8, 12}) {
    std::uint32_t state = 0x6C6B3000U + static_cast<std::uint32_t>(tokens);
    std::vector<float> x(static_cast<std::size_t>(tokens) * hidden);
    for (float& v : x)
      v = Uniform(&state, 2.0F);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) * used);
    for (int i = 0; i < tokens * used; ++i)
      ids[i] = static_cast<std::int32_t>((5 * i + 3) % experts);
    const std::size_t out_n = static_cast<std::size_t>(tokens) * used * ff;
    auto* dx = Upload(x);
    auto* di = Upload(ids);
    auto* g_sep = Upload(std::vector<float>(out_n, 0.0F));
    auto* u_sep = Upload(std::vector<float>(out_n, 0.0F));
    auto* g_pair = Upload(std::vector<float>(out_n, -3.0F));
    auto* u_pair = Upload(std::vector<float>(out_n, -3.0F));
    if (qwen4exp_mmq_moe_vec(static_cast<int>(q::WeightType::kQ6_K), dg, dx, di,
                             g_sep, ff, hidden, tokens, experts, used,
                             nullptr) != 0 ||
        qwen4exp_mmq_moe_vec(static_cast<int>(q::WeightType::kQ6_K), du, dx, di,
                             u_sep, ff, hidden, tokens, experts, used,
                             nullptr) != 0 ||
        qwen4exp_mmq_moe_vec(static_cast<int>(q::WeightType::kQ6_K), dg, dx, di,
                             g_pair, ff, hidden, tokens, experts, used, nullptr,
                             du, u_pair) != 0)
      throw std::runtime_error("Q6_K pair vector launch failed");
    const auto g_ref = Download(g_sep, out_n);
    const auto u_ref = Download(u_sep, out_n);
    const bool pair_exact =
        g_ref == Download(g_pair, out_n) && u_ref == Download(u_pair, out_n);
    if (!pair_exact)
      std::cerr << "Q6_K pair tokens=" << tokens
                << " differs from separate single-tensor launches\n";
    ok = pair_exact && ok;
    if (tokens <= 8) {
      auto* g_gated = Upload(std::vector<float>(out_n, -3.0F));
      auto* g_preq = Upload(std::vector<float>(out_n, -3.0F));
      void* xq = nullptr;
      CheckHip(hipMalloc(&xq, qwen4exp_mmq_q8_1_bytes(tokens, hidden)),
               "Q6_K gated input allocation");
      if (qwen4exp_mmq_quantize_q8_1(dx, xq, tokens, hidden, nullptr) != 0 ||
          qwen4exp_mmq_moe_gated_vec(static_cast<int>(q::WeightType::kQ6_K), dg,
                                     du, dx, di, g_gated, ff, hidden, tokens,
                                     experts, used, nullptr) != 0 ||
          qwen4exp_mmq_moe_gated_vec_preq(
              static_cast<int>(q::WeightType::kQ6_K), dg, du, xq, di, g_preq,
              ff, hidden, tokens, experts, used, nullptr) != 0)
        throw std::runtime_error("Q6_K gated vector launch failed");
      const auto gated = Download(g_gated, out_n);
      const auto preq = Download(g_preq, out_n);
      const bool preq_exact = gated == preq;
      double worst = 0.0, scale = 0.0;
      for (std::size_t i = 0; i < out_n; ++i) {
        const float g = std::isfinite(g_ref[i]) ? g_ref[i] : 0.0F;
        const float u = std::isfinite(u_ref[i]) ? u_ref[i] : 0.0F;
        const double ref = (static_cast<double>(g) /
                            (1.0 + std::exp(-static_cast<double>(g)))) *
                           static_cast<double>(u);
        worst = std::max(worst, std::abs(ref - static_cast<double>(gated[i])));
        scale = std::max(scale, std::abs(ref));
      }
      if (!preq_exact || worst >= 1e-4 * std::max(scale, 1.0))
        std::cerr << "Q6_K gated tokens=" << tokens
                  << " preq=" << (preq_exact ? "exact" : "differs")
                  << " worst=" << worst << " scale=" << scale << '\n';
      ok = preq_exact && worst < 1e-4 * std::max(scale, 1.0) && ok;
      for (void* p :
           {static_cast<void*>(g_gated), static_cast<void*>(g_preq), xq})
        (void)hipFree(p);
    }
    for (void* p : {static_cast<void*>(dx), static_cast<void*>(di),
                    static_cast<void*>(g_sep), static_cast<void*>(u_sep),
                    static_cast<void*>(g_pair), static_cast<void*>(u_pair)})
      (void)hipFree(p);
  }
  (void)hipFree(dg);
  (void)hipFree(du);
  return ok;
}

/// Compare the slot masks with the per-slot kernel, including a run across
/// bit 31, an expert only in the upper half, and a dropped slot.
void CheckMaskedDown() {
  hipDeviceProp_t prop;
  int device;
  CheckHip(hipGetDevice(&device), "device");
  CheckHip(hipGetDeviceProperties(&prop, device), "device properties");
  if (!gufo::hip::IsStrixHalo(prop.gcnArchName) || prop.warpSize != 32)
    return;
  constexpr int slots = 64, rows = 2048, cols = 512, experts = 3;
  std::vector<std::int32_t> ids(slots, 0);
  ids[2] = -1;
  ids[31] = ids[32] = 1;
  ids[40] = ids[63] = 2;
  std::vector<std::int32_t> groups{4, 0, 0, 0};
  for (int first : {0, 2, 31, 40}) {
    const int id = ids[first];
    std::uint64_t mask = 0;
    for (int j = 0; j < slots; ++j)
      if (id >= 0 && ids[j] == id)
        mask |= std::uint64_t{1} << j;
    groups.insert(groups.end(), {id, first, static_cast<std::int32_t>(mask),
                                 static_cast<std::int32_t>(mask >> 32)});
  }
  std::uint32_t seed = 0xD04510U;
  std::vector<float> x(slots * cols);
  for (auto& v : x)
    v = Uniform(&seed, 2.0F);
  auto* di = Upload(ids);
  auto* dg = Upload(groups);
  auto* dx = Upload(x);
  auto* dq =
      Upload(std::vector<std::uint8_t>(qwen4exp_mmq_q8_1_bytes(slots, cols)));
  for (auto type : {q::WeightType::kQ5_K, q::WeightType::kQ6_K}) {
    const int t = static_cast<int>(type);
    auto* dw = Upload(MakePacked(type, experts, rows, cols, seed));
    auto* ref = Upload(std::vector<float>(slots * rows, -1.0F));
    auto* out = Upload(std::vector<float>(slots * rows, 1.0F));
    if (qwen4exp_mmq_moe_down_vec_route(t, dw, dx, di, ref, rows, cols, slots,
                                        experts, 0, nullptr) != 0 ||
        qwen4exp_mmq_moe_down_vec_masks(t, dw, dx, dq, dg, out, slots,
                                        nullptr) != 0)
      throw std::runtime_error("masked down launch failed");
    const auto expected = Download(ref, slots * rows);
    const auto actual = Download(out, slots * rows);
    if (std::memcmp(expected.data(), actual.data(),
                    actual.size() * sizeof(float)))
      throw std::runtime_error("masked down differs from per-slot projection");
    (void)hipFree(dw);
    (void)hipFree(ref);
    (void)hipFree(out);
  }
  (void)hipFree(dq);
  (void)hipFree(dx);
  (void)hipFree(dg);
  (void)hipFree(di);
}

/// One token's gate/up launch that also quantizes the down input
/// (qwen4exp_mmq_moe_gated_down_vec) against the separate gate/up and down
/// launches, bit for bit, at Qwen4-35B-A3B's shapes for every down format; all
/// Q8_0 takes the one-launch route. `unused`: a slot without an expert.
bool CheckFusedDownInput(bool unused) {
  constexpr int experts = 32, used = 8, ff = 512, hidden = 2048;
  bool ok = true;
  for (const auto gate_type : {q::WeightType::kQ4_K, q::WeightType::kQ5_K,
                               q::WeightType::kQ6_K, q::WeightType::kQ8_0}) {
    for (const auto down_type :
         {q::WeightType::kQ5_K, q::WeightType::kQ6_K, q::WeightType::kQ8_0}) {
      const auto gate = MakePacked(gate_type, experts, ff, hidden, 0x6A7E);
      const auto up = MakePacked(gate_type, experts, ff, hidden, 0x0B0B);
      const auto down = MakePacked(down_type, experts, hidden, ff, 0xD0E1);
      std::uint32_t state = 0xF05EDU + static_cast<int>(down_type);
      std::vector<float> x(hidden);
      for (float& v : x)
        v = Uniform(&state, 2.0F);
      std::vector<std::int32_t> ids(used);
      for (int i = 0; i < used; ++i)
        ids[i] = static_cast<std::int32_t>((7 * i + 5) % experts);
      if (unused)
        ids[3] = -1;
      auto* dg = Upload(gate);
      auto* du = Upload(up);
      auto* dd = Upload(down);
      auto* dx = Upload(x);
      auto* di = Upload(ids);
      void* xq = nullptr;
      CheckHip(hipMalloc(&xq, qwen4exp_mmq_q8_1_bytes(1, hidden)),
               "fused input allocation");
      if (qwen4exp_mmq_quantize_q8_1(dx, xq, 1, hidden, nullptr) != 0)
        throw std::runtime_error("activation quantization failed");
      auto* counters = Upload(std::vector<std::uint32_t>(used * ff / 32, 0));
      std::vector<float> poison_g(used * ff, -3.0F),
          poison_d(used * hidden, -3.0F);
      auto* g_ref = Upload(poison_g);
      auto* d_ref = Upload(poison_d);
      auto* g_fused = Upload(poison_g);
      auto* d_fused = Upload(poison_d);
      if (qwen4exp_mmq_moe_gated_vec_preq(static_cast<int>(gate_type), dg, du,
                                          xq, di, g_ref, ff, hidden, 1, experts,
                                          used, nullptr) != 0 ||
          qwen4exp_mmq_moe_vec(static_cast<int>(down_type), dd, g_ref, di,
                               d_ref, hidden, ff, used, experts, 1,
                               nullptr) != 0)
        throw std::runtime_error("separate routed launches failed");
      for (int round = 0; round < 2; ++round) {
        // Twice: the first launch must leave its counters zero again.
        if (qwen4exp_mmq_moe_gated_down_vec(
                static_cast<int>(gate_type), dg, du, xq, di, g_fused,
                static_cast<int>(down_type), dd, d_fused, ff, hidden, experts,
                used, 1, counters, nullptr) != 0)
          throw std::runtime_error("fused routed launch failed");
      }
      CheckHip(hipDeviceSynchronize(), "fused routed launches");
      const std::string name =
          std::string(TypeName(gate_type)) + "/" + TypeName(down_type);
      const bool same_g =
          Download(g_ref, used * ff) == Download(g_fused, used * ff);
      const bool same_d =
          Download(d_ref, used * hidden) == Download(d_fused, used * hidden);
      const auto left = Download(counters, used * ff / 32);
      const bool cleared =
          std::all_of(left.begin(), left.end(), [](auto c) { return c == 0; });
      if (!same_g || !same_d || !cleared)
        std::cerr << name << " fused down input: gate/up "
                  << (same_g ? "same" : "differs") << ", down "
                  << (same_d ? "same" : "differs") << ", counters "
                  << (cleared ? "zero" : "left set") << '\n';
      ok = same_g && same_d && cleared && ok;
      // Catch-up keeps the second of two rows. Its Q5_K experts must also
      // match the grouped route, whether the other row shares them or not.
      if (gate_type == q::WeightType::kQ5_K &&
          down_type == q::WeightType::kQ5_K && !unused) {
        auto pair = x;
        pair.insert(pair.begin(), hidden, 0.0F);
        auto* inputs = Upload(pair);
        auto* gates = Upload(std::vector<float>(2 * used * ff));
        auto* outputs = Upload(std::vector<float>(2 * used * hidden));
        for (const int offset : {0, 1, 16}) {
          auto slots = ids;
          for (auto& id : slots)
            id = (id + offset) % experts;
          slots.insert(slots.end(), ids.begin(), ids.end());
          auto* routes = Upload(slots);
          if (qwen4exp_mmq_moe_gated_vec(static_cast<int>(gate_type), dg, du,
                                         inputs, routes, gates, ff, hidden, 2,
                                         experts, used, nullptr) ||
              qwen4exp_mmq_moe_vec(static_cast<int>(down_type), dd, gates,
                                   routes, outputs, hidden, ff, 2 * used,
                                   experts, 1, nullptr))
            throw std::runtime_error("two-row routed launch failed");
          const auto g = Download(gates + used * ff, used * ff);
          const auto d = Download(outputs + used * hidden, used * hidden);
          if (std::memcmp(g.data(), Download(g_fused, g.size()).data(),
                          g.size() * sizeof(float)) ||
              std::memcmp(d.data(), Download(d_fused, d.size()).data(),
                          d.size() * sizeof(float)))
            throw std::runtime_error(
                "catch-up changed the retained expert row");
          CheckHip(hipFree(routes), "pair routes free");
        }
        CheckHip(hipFree(inputs), "pair inputs free");
        CheckHip(hipFree(gates), "pair gates free");
        CheckHip(hipFree(outputs), "pair outputs free");
      }
      for (void* p : {static_cast<void*>(dg), static_cast<void*>(du),
                      static_cast<void*>(dd), static_cast<void*>(dx),
                      static_cast<void*>(di), xq, static_cast<void*>(counters),
                      static_cast<void*>(g_ref), static_cast<void*>(d_ref),
                      static_cast<void*>(g_fused), static_cast<void*>(d_fused)})
        (void)hipFree(p);
    }
  }
  return ok;
}

/// Several tokens' experts in one launch (qwen4exp_mmq_moe_gated_down_vec at
/// 1-8 rows) against the separate gate/up and down launches, bit for bit:
/// with experts all different, some shared, all shared, one named twice by a
/// token, and slots without an expert.
bool CheckOneLaunchExperts(q::WeightType gate_type, q::WeightType down_type,
                           int used, int hidden, int ff) {
  constexpr int experts = 96;
  const int widest = down_type == q::WeightType::kQ8_0 ? 8 : 5;
  const int type = static_cast<int>(gate_type);
  const int down = static_cast<int>(down_type);
  const auto name =
      std::string(TypeName(gate_type)) + "/" + TypeName(down_type);
  if (!qwen4exp_mmq_moe_one_launch(static_cast<int>(q::WeightType::kQ8_0),
                                   static_cast<int>(q::WeightType::kQ8_0), 512,
                                   2048, 8, 1))
    return true;  // not Strix Halo
  for (int tokens = 1; tokens <= widest + 1; ++tokens)
    if (qwen4exp_mmq_moe_one_launch(type, down, ff, hidden, used, tokens) !=
        (tokens <= widest))
      throw std::runtime_error(name + " one-launch experts at wrong widths");
  auto* dg = Upload(MakePacked(gate_type, experts, ff, hidden, 0x6A7F));
  auto* du = Upload(MakePacked(gate_type, experts, ff, hidden, 0x0B0C));
  auto* dd = Upload(MakePacked(down_type, experts, hidden, ff, 0xD0E2));
  std::uint32_t state = 0xF05EEU;
  std::vector<float> x(widest * hidden);
  for (float& v : x)
    v = Uniform(&state, 2.0F);
  auto* dx = Upload(x);
  const int counter_words = used * ff / 32;
  auto* counters = Upload(std::vector<std::uint32_t>(counter_words, 0));
  bool ok = true;
  enum class Mix { kDistinct, kShared, kSame, kRepeated, kMissing };
  for (int tokens = 1; tokens <= widest; ++tokens)
    for (const Mix mix : {Mix::kDistinct, Mix::kShared, Mix::kSame,
                          Mix::kRepeated, Mix::kMissing}) {
      const int slots = tokens * used;
      std::vector<std::int32_t> ids(slots);
      for (int s = 0; s < slots; ++s) {
        const int t = s / used, e = s % used;
        // 5 is prime to 96: distinct over 80 slots.
        const int distinct = (5 * s + 3) % experts;
        ids[s] = mix == Mix::kSame || (mix == Mix::kShared && (e + t) % 3 == 0)
                     ? (5 * e + 3) % experts
                     : distinct;
      }
      if (mix == Mix::kRepeated)
        ids[slots - 1] = ids[slots - 5];
      if (mix == Mix::kMissing) {
        ids[2] = -1;
        ids[slots - 1] = -1;
        for (int e = 0; tokens > 2 && e < used; ++e)
          ids[used + e] = -1;
      }
      auto* di = Upload(ids);
      void* xq = nullptr;
      CheckHip(hipMalloc(&xq, qwen4exp_mmq_q8_1_bytes(tokens, hidden)),
               "one-launch input allocation");
      if (qwen4exp_mmq_quantize_q8_1(dx, xq, tokens, hidden, nullptr) != 0)
        throw std::runtime_error("activation quantization failed");
      const std::vector<float> poison_g(slots * ff, -3.0F),
          poison_d(slots * hidden, -3.0F);
      auto* g_ref = Upload(poison_g);
      auto* d_ref = Upload(poison_d);
      auto* g_one = Upload(poison_g);
      auto* d_one = Upload(poison_d);
      if (qwen4exp_mmq_moe_gated_vec_preq(type, dg, du, xq, di, g_ref, ff,
                                          hidden, tokens, experts, used,
                                          nullptr) != 0 ||
          qwen4exp_mmq_moe_vec(down, dd, g_ref, di, d_ref, hidden, ff, slots,
                               experts, 1, nullptr) != 0)
        throw std::runtime_error("separate routed launches failed");
      // Twice: the first launch must leave its counters zero again.
      for (int round = 0; round < 2; ++round)
        if (qwen4exp_mmq_moe_gated_down_vec(
                type, dg, du, xq, di, g_one, down, dd, d_one, ff, hidden,
                experts, used, tokens, counters, nullptr) != 0)
          throw std::runtime_error("one-launch experts failed");
      CheckHip(hipDeviceSynchronize(), "one-launch experts");
      const auto same = [](float* a, float* b, int n) {
        const auto l = Download(a, n), r = Download(b, n);
        return std::memcmp(l.data(), r.data(), l.size() * sizeof(float)) == 0;
      };
      const bool same_g = same(g_ref, g_one, slots * ff);
      const bool same_d = same(d_ref, d_one, slots * hidden);
      const auto left = Download(counters, counter_words);
      const bool cleared =
          std::all_of(left.begin(), left.end(), [](auto c) { return c == 0; });
      if (!same_g || !same_d || !cleared)
        std::cerr << name << " one-launch experts, " << tokens
                  << " tokens, mix " << static_cast<int>(mix) << ": gate/up "
                  << (same_g ? "same" : "differs") << ", down "
                  << (same_d ? "same" : "differs") << ", counters "
                  << (cleared ? "zero" : "left set") << '\n';
      ok = same_g && same_d && cleared && ok;
      for (void* p : {static_cast<void*>(di), xq, static_cast<void*>(g_ref),
                      static_cast<void*>(d_ref), static_cast<void*>(g_one),
                      static_cast<void*>(d_one)})
        CheckHip(hipFree(p), "one-launch case free");
    }
  for (void* p :
       {static_cast<void*>(dg), static_cast<void*>(du), static_cast<void*>(dd),
        static_cast<void*>(dx), static_cast<void*>(counters)})
    CheckHip(hipFree(p), "one-launch experts free");
  return ok;
}

/// Every pair of formats in the supported artifacts, at the shapes they come
/// in: Qwen4-35B-A3B's UD-Q4_K_XL, draft block and UD-Q8_K_XL, then
/// Qwen3.8-Flash-Next's UD-Q4_K_XL and draft block.
bool CheckOneLaunchExperts() {
  using enum q::WeightType;
  bool ok = true;
  for (const auto [gate, down] : {std::pair{kQ4_K, kQ5_K},
                                  {kQ4_K, kQ6_K},
                                  {kQ5_K, kQ6_K},
                                  {kQ5_K, kQ5_K},
                                  {kQ8_0, kQ8_0}})
    ok = CheckOneLaunchExperts(gate, down, 8, 2048, 512) && ok;
  for (const auto [gate, down] : {std::pair{kQ4_K, kQ5_1},
                                  {kQ4_K, kQ8_0},
                                  {kQ5_K, kQ8_0},
                                  {kQ8_0, kQ8_0}})
    ok = CheckOneLaunchExperts(gate, down, 10, 2560, 640) && ok;
  return ok;
}

/// One token's shared expert in one launch against the gated projection, the
/// quantization and the down projection.
bool CheckSharedExpert(int hidden, int ff) {
  if (!qwen4exp_mmq_shared_one_launch(ff, hidden))
    return true;  // not Strix Halo
  const auto q8 = q::WeightType::kQ8_0;
  auto* gate = Upload(MakePacked(q8, 1, ff, hidden, 0x5A1));
  auto* up = Upload(MakePacked(q8, 1, ff, hidden, 0x5A2));
  auto* down = Upload(MakePacked(q8, 1, hidden, ff, 0x5A3));
  auto* counters = Upload(std::vector<std::uint32_t>(512, 0));
  auto* g_ref = Upload(std::vector<float>(ff, -3.0F));
  auto* g_one = Upload(std::vector<float>(ff, -3.0F));
  auto* d_ref = Upload(std::vector<float>(hidden, -3.0F));
  auto* d_one = Upload(std::vector<float>(hidden, -3.0F));
  void *xq = nullptr, *yq = nullptr;
  CheckHip(hipMalloc(&xq, qwen4exp_mmq_q8_1_bytes(1, hidden)), "input");
  CheckHip(hipMalloc(&yq, qwen4exp_mmq_q8_1_bytes(1, ff)), "down input");
  std::uint32_t state = 0x5A4EU + hidden;
  bool ok = true;
  // The counters must be zero again for the next of these.
  for (int round = 0; round < 4; ++round) {
    std::vector<float> x(hidden);
    for (float& v : x)
      v = Uniform(&state, 2.0F);
    auto* dx = Upload(x);
    if (qwen4exp_mmq_quantize_q8_1(dx, xq, 1, hidden, nullptr) != 0 ||
        qwen4exp_mmq_q8_0_dense_vec_preq(up, gate, xq, g_ref, ff, 1, hidden,
                                         nullptr) != 0 ||
        qwen4exp_mmq_quantize_q8_1(g_ref, yq, 1, ff, nullptr) != 0 ||
        qwen4exp_mmq_q8_0_dense_vec_preq(down, nullptr, yq, d_ref, hidden, 1,
                                         ff, nullptr) != 0 ||
        qwen4exp_mmq_shared_expert_vec(gate, up, down, xq, g_one, d_one, ff,
                                       hidden, counters, nullptr) != 0)
      throw std::runtime_error("shared expert launch failed");
    const auto same = [](float* a, float* b, int n) {
      const auto l = Download(a, n), r = Download(b, n);
      return std::memcmp(l.data(), r.data(), l.size() * sizeof(float)) == 0;
    };
    if (!same(g_ref, g_one, ff) || !same(d_ref, d_one, hidden)) {
      std::fprintf(stderr,
                   "shared expert %dx%d, round %d: SwiGLU %s, down %s\n", ff,
                   hidden, round, same(g_ref, g_one, ff) ? "same" : "differ",
                   same(d_ref, d_one, hidden) ? "same" : "differ");
      ok = false;
    }
    CheckHip(hipFree(dx), "free");
  }
  for (void* p : {static_cast<void*>(gate), static_cast<void*>(up),
                  static_cast<void*>(down), static_cast<void*>(counters),
                  static_cast<void*>(g_ref), static_cast<void*>(g_one),
                  static_cast<void*>(d_ref), static_cast<void*>(d_one), xq, yq})
    CheckHip(hipFree(p), "free");
  return ok;
}

/// The one-launch experts while another launch holds most of the GPU, as a
/// second process does. Most of their workgroups can only start once others
/// have ended, so none may wait for one that has not started.
bool CheckExpertsBesideWork(q::WeightType gate_type, q::WeightType down_type,
                            int used, int hidden, int ff, int tokens) {
  constexpr int experts = 96;
  const int type = static_cast<int>(gate_type);
  const int down = static_cast<int>(down_type);
  const bool shared = used == 1;
  if (!(shared ? qwen4exp_mmq_shared_one_launch(ff, hidden)
               : qwen4exp_mmq_moe_one_launch(type, down, ff, hidden, used,
                                             tokens)))
    return true;  // not Strix Halo
  auto* dg = Upload(MakePacked(gate_type, experts, ff, hidden, 0x6A7F));
  auto* du = Upload(MakePacked(gate_type, experts, ff, hidden, 0x0B0C));
  auto* dd = Upload(MakePacked(down_type, experts, hidden, ff, 0xD0E2));
  std::uint32_t state = 0xF05EEU;
  std::vector<float> x(tokens * hidden);
  for (float& v : x)
    v = Uniform(&state, 2.0F);
  auto* dx = Upload(x);
  const int slots = tokens * used;
  std::vector<std::int32_t> ids(slots);
  for (int s = 0; s < slots; ++s)
    ids[s] = shared ? 0 : (5 * s + 3) % experts;
  auto* di = Upload(ids);
  auto* counters =
      Upload(std::vector<std::uint32_t>(std::max(512, used * ff / 32), 0));
  void* xq = nullptr;
  CheckHip(hipMalloc(&xq, qwen4exp_mmq_q8_1_bytes(tokens, hidden)), "input");
  if (qwen4exp_mmq_quantize_q8_1(dx, xq, tokens, hidden, nullptr) != 0)
    throw std::runtime_error("activation quantization failed");
  auto* g = Upload(std::vector<float>(slots * ff, -3.0F));
  auto* alone = Upload(std::vector<float>(slots * hidden, -3.0F));
  auto* beside = Upload(std::vector<float>(slots * hidden, -5.0F));
  hipStream_t main = nullptr, other = nullptr;
  CheckHip(hipStreamCreate(&main), "stream");
  CheckHip(hipStreamCreate(&other), "stream");
  const auto launch = [&](float* out) {
    if ((shared ? qwen4exp_mmq_shared_expert_vec(dg, du, dd, xq, g, out, ff,
                                                 hidden, counters, main)
                : qwen4exp_mmq_moe_gated_down_vec(
                      type, dg, du, xq, di, g, down, dd, out, ff, hidden,
                      experts, used, tokens, counters, main)) != 0)
      throw std::runtime_error("one-launch experts failed");
  };
  launch(alone);
  CheckHip(hipDeviceSynchronize(), "one-launch experts");
  std::uint32_t* words = nullptr;
  CheckHip(hipHostMalloc(&words, 2 * sizeof(*words), hipHostMallocCoherent),
           "words");
  words[0] = 1;
  words[1] = 0;
  // Two of these fill a workgroup processor: two of 20 stay free.
  constexpr std::uint32_t kBlocks = 36;
  q::testing::OccupyGpu(kBlocks, &words[0], &words[1], 200'000'000, other);
  const auto now = [] { return std::chrono::steady_clock::now(); };
  const auto begin = now();
  while (__atomic_load_n(&words[1], __ATOMIC_ACQUIRE) < kBlocks &&
         now() - begin < std::chrono::seconds(1)) {
  }
  const bool occupied = __atomic_load_n(&words[1], __ATOMIC_ACQUIRE) == kBlocks;
  launch(beside);
  const auto queued = now();
  while (hipStreamQuery(main) == hipErrorNotReady &&
         now() - queued < std::chrono::milliseconds(500)) {
  }
  const bool ended = hipStreamQuery(main) == hipSuccess;
  __atomic_store_n(&words[0], 0U, __ATOMIC_RELEASE);
  CheckHip(hipDeviceSynchronize(), "experts beside other work");
  const auto l = Download(alone, slots * hidden),
             r = Download(beside, slots * hidden);
  const bool same =
      std::memcmp(l.data(), r.data(), l.size() * sizeof(float)) == 0;
  if (!occupied || !ended || !same)
    std::cerr << TypeName(gate_type) << "/" << TypeName(down_type) << ", "
              << used << " experts of " << tokens << " tokens beside other work"
              << (occupied ? "" : ": the GPU was not occupied")
              << (ended ? "" : ": waits for workgroups that cannot start")
              << (same ? "" : ": the outputs differ") << '\n';
  CheckHip(hipStreamDestroy(main), "stream");
  CheckHip(hipStreamDestroy(other), "stream");
  CheckHip(hipHostFree(words), "words");
  for (void* p :
       {static_cast<void*>(dg), static_cast<void*>(du), static_cast<void*>(dd),
        static_cast<void*>(dx), static_cast<void*>(di),
        static_cast<void*>(counters), xq, static_cast<void*>(g),
        static_cast<void*>(alone), static_cast<void*>(beside)})
    CheckHip(hipFree(p), "free");
  return occupied && ended && same;
}

bool CheckExpertsBesideWork() {
  using enum q::WeightType;
  bool ok = true;
  for (const int tokens : {1, 5}) {
    ok = CheckExpertsBesideWork(kQ4_K, kQ5_K, 8, 2048, 512, tokens) && ok;
    ok = CheckExpertsBesideWork(kQ8_0, kQ8_0, 8, 2048, 512, tokens) && ok;
    ok = CheckExpertsBesideWork(kQ4_K, kQ5_1, 10, 2560, 640, tokens) && ok;
    ok = CheckExpertsBesideWork(kQ4_K, kQ8_0, 10, 2560, 640, tokens) && ok;
  }
  ok = CheckExpertsBesideWork(kQ8_0, kQ8_0, 1, 2048, 512, 1) && ok;
  return CheckExpertsBesideWork(kQ8_0, kQ8_0, 1, 2560, 640, 1) && ok;
}

/// Whole Q8_0 projections of one to eight token rows, whose waves stay for the
/// launch where that is faster, against slices of 128 rows, which take a wave
/// per row: every row's bits, with and without a progress counter.
bool CheckStayingDense(int rows, int columns) {
  constexpr int widest = 8, slice = 128;
  const std::size_t row_bytes = std::size_t(columns) / 32 * 34;
  std::uint32_t state = 0x57A7U + rows + columns;
  std::vector<std::uint8_t> weights(rows * row_bytes);
  for (std::size_t block = 0; block < weights.size(); block += 34) {
    const __half scale = __float2half(Uniform(&state, 0.01F));
    std::memcpy(&weights[block], &scale, 2);
    for (int i = 0; i < 32; ++i)
      weights[block + 2 + i] =
          static_cast<std::uint8_t>(static_cast<int>(Uniform(&state, 127.0F)));
  }
  std::vector<float> x(widest * columns);
  for (float& v : x)
    v = Uniform(&state, 2.0F);
  auto* dw = Upload(weights);
  auto* dx = Upload(x);
  auto* words = Upload(std::vector<std::uint32_t>(2, 0));
  void* xq = nullptr;
  CheckHip(hipMalloc(&xq, qwen4exp_mmq_q8_1_bytes(widest, columns)), "input");
  bool ok = true;
  for (int tokens = 1; tokens <= widest; ++tokens) {
    if (qwen4exp_mmq_quantize_q8_1(dx, xq, tokens, columns, nullptr) != 0)
      throw std::runtime_error("activation quantization failed");
    std::vector<float> expected(tokens * rows);
    auto* part = Upload(std::vector<float>(tokens * slice, -3.0F));
    for (int first = 0; first < rows; first += slice) {
      if (qwen4exp_mmq_q8_0_dense_vec_preq(dw + first * row_bytes, nullptr, xq,
                                           part, slice, tokens, columns,
                                           nullptr) != 0)
        throw std::runtime_error("sliced projection failed");
      const auto values = Download(part, tokens * slice);
      for (int t = 0; t < tokens; ++t)
        std::copy_n(values.begin() + t * slice, slice,
                    expected.begin() + t * rows + first);
    }
    auto* whole = Upload(std::vector<float>(tokens * rows, -3.0F));
    // A counter starts at zero, as every step resets it.
    for (const bool counted : {false, true}) {
      CheckHip(hipMemset(whole, 0xFF, sizeof(float) * tokens * rows), "clear");
      qwen4exp_mmq_progress progress{words, 1, words + 1, 0};
      if (qwen4exp_mmq_q8_0_dense_vec_preq(dw, nullptr, xq, whole, rows, tokens,
                                           columns, nullptr,
                                           counted ? &progress : nullptr) != 0)
        throw std::runtime_error("whole projection failed");
      const auto actual = Download(whole, tokens * rows);
      if (std::memcmp(actual.data(), expected.data(),
                      actual.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "Q8_0 %dx%d, %d tokens%s: rows differ\n", rows,
                     columns, tokens, counted ? ", counted" : "");
        ok = false;
      }
      if (counted)
        CheckHip(hipMemset(words, 0, 2 * sizeof(std::uint32_t)), "words");
    }
    CheckHip(hipFree(part), "free");
    CheckHip(hipFree(whole), "free");
  }
  for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx),
                  static_cast<void*>(words), xq})
    CheckHip(hipFree(p), "free");
  return ok;
}

}  // namespace

int main() {
  try {
    CheckGatedDecodeShape();
    CheckQ6KHeadWidths();
    CheckQ6KHeadWmma();
    CheckGatedWideShape();
    CheckWideQ8Routing();
    bool routes = true;
    for (const auto gate : {q::WeightType::kQ4_K, q::WeightType::kQ5_K})
      for (const auto down : {q::WeightType::kQ5_1, q::WeightType::kQ8_0})
        routes = CheckPassRoutes(gate, down) && routes;
    for (const auto gate : {q::WeightType::kQ4_K, q::WeightType::kQ5_K})
      for (const auto down :
           {q::WeightType::kQ5_K, q::WeightType::kQ6_K, q::WeightType::kQ8_0})
        routes = CheckPassRoutes(gate, down, nullptr, nullptr, 128,
                                 {.m = 512, .k = 2048, .used = 8}) &&
                 routes;
    if (!routes)
      throw std::runtime_error("routed expert rows depend on the pass route");
    if (!CheckQ6KWide())
      throw std::runtime_error(
          "Q6_K routed F16 rows drifted from the reference");
    if (!CheckQ6KVector())
      throw std::runtime_error("Q6_K vector rows drifted from the reference");
    if (!CheckQ6KGateUp())
      throw std::runtime_error("Q6_K gate/up vector routes failed");
    CheckMaskedDown();
    if (!CheckFusedDownInput(false) || !CheckFusedDownInput(true) ||
        !CheckOneLaunchExperts())
      throw std::runtime_error(
          "fused down input differs from separate launches");
    bool dense = true;
    for (const auto [rows, columns] : {std::pair{12288, 2048},
                                       {9216, 2048},
                                       {2048, 4096},
                                       {16384, 2560},
                                       {2560, 6144}})
      dense = CheckStayingDense(rows, columns) && dense;
    if (!dense)
      throw std::runtime_error("whole Q8_0 projections differ from slices");
    if (!CheckSharedExpert(2048, 512) || !CheckSharedExpert(2560, 640))
      throw std::runtime_error("the one-launch shared expert differs");
    if (!CheckExpertsBesideWork())
      throw std::runtime_error("one-launch experts beside other work");
    ReportVectorAccuracy();
    CheckVectorGrouping(VectorShape::kGate);
    CheckVectorGrouping(VectorShape::kNarrowGate);
    CheckVectorGrouping(VectorShape::kDown);
    CheckPairedMmq();
    for (const std::uint32_t mmq_cols : {16U, 32U, 48U, 64U, 80U})
      CheckInt8Experts(mmq_cols);
    CheckQ8BucketPlace();
    bool ok = true;
    // Gate/up view: 64 experts, top-10, 640 x 2560 Q4_K.
    ok = Ok(Run(q::WeightType::kQ4_K, 300, 10, 64, 640, 2560, 0x1234ABCDU)) &&
         ok;
    // Down view: single-expert slot rows, 2560 x 640 Q5_1.
    ok = Ok(Run(q::WeightType::kQ5_1, 3000, 1, 64, 2560, 640, 0x0BADF00DU,
                128)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ5_1, 97, 1, 8, 129, 640, 0x51516464U, 128)) &&
         ok;
    // Q5_K gate/up view (one layer).
    ok = Ok(Run(q::WeightType::kQ5_K, 300, 10, 64, 640, 2560, 0x5A5A0001U)) &&
         ok;
    // Q8_0 down view (five layers keep Q8_0 down projections).
    ok = Ok(Run(q::WeightType::kQ8_0, 3000, 1, 64, 2560, 640, 0x0C0FFEE0U,
                128)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ8_0, 97, 1, 8, 129, 640, 0x0C0FFEE1U, 128)) &&
         ok;
    // Q8_0 gate/up view on the 128-row tile (UD-Q8_K_XL routed experts:
    // token rows gathered, F16 out, SwiGLU applied separately).
    ok = Ok(Run(q::WeightType::kQ8_0, 300, 8, 64, 512, 2048, 0x0C0FFEE2U,
                128)) &&
         ok;
    // Ragged rows against the 128-row tile and a tiny batch.
    ok = Ok(Run(q::WeightType::kQ4_K, 40, 4, 8, 201, 512, 0xDEADBEEFU)) && ok;
    // Paired waves must retain unsaturated SiLU arithmetic and protect the
    // last odd output row in short and partial token groups.
    for (auto type :
         {q::WeightType::kQ4_K, q::WeightType::kQ5_K, q::WeightType::kQ8_0}) {
      for (std::size_t rows : {1U, 8U, 9U, 32U, 33U, 65U, 129U}) {
        ok = Ok(Run(type, rows, 1, 1, 65, 256, 0x5A1711U, 48, 0.002F)) && ok;
      }
    }
    // The 16-row tile (small buckets) on every type.
    ok = Ok(Run(q::WeightType::kQ8_0, 300, 10, 64, 640, 2560, 0x16160005U)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ4_K, 300, 10, 64, 640, 2560, 0x16161616U,
                16)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ5_K, 300, 10, 64, 640, 2560, 0x16160002U,
                16)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ5_1, 3000, 1, 64, 2560, 640, 0x16160003U,
                16)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ8_0, 3000, 1, 64, 2560, 640, 0x16160004U,
                16)) &&
         ok;
    // Q8_0 gate/up view (the Q8 model): separate projections on both tiles.
    for (const std::uint32_t tile : {48U, 16U}) {
      ok = Ok(Run(q::WeightType::kQ8_0, 300, 10, 64, 640, 2560, 0x08080001U,
                  tile)) &&
           ok;
    }
    // A TP2 rank's share of every expert: gate/up keep 320 of 640 output rows
    // (a half-filled final 128-row tile), down keeps 320 of 640 inputs.
    for (const std::uint32_t tile : {48U, 16U}) {
      ok = Ok(Run(q::WeightType::kQ4_K, 300, 10, 64, 320, 2560, 0x32000001U,
                  tile)) &&
           ok;
      ok = Ok(Run(q::WeightType::kQ5_K, 300, 10, 64, 320, 2560, 0x32000002U,
                  tile)) &&
           ok;
      ok = Ok(Run(q::WeightType::kQ8_0, 300, 10, 64, 320, 2560, 0x32000005U,
                  tile)) &&
           ok;
    }
    for (const std::uint32_t tile : {128U, 16U}) {
      ok = Ok(Run(q::WeightType::kQ5_1, 3000, 1, 64, 2560, 320, 0x32000003U,
                  tile)) &&
           ok;
      ok = Ok(Run(q::WeightType::kQ8_0, 3000, 1, 64, 2560, 320, 0x32000004U,
                  tile)) &&
           ok;
    }
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
