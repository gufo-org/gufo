/* The drafter's output head: scores of the whole vocabulary from one bit a
 * weight. The drafter reranks its best candidates with the exact rows
 * (ds41_v41_markov_q4_finish), so the sketch only has to keep the proposal
 * among them.
 *
 * A weight w stands as sign(w) s, with s the mean magnitude of its 256
 * neighbours in the row, and an input as x = d q, q a 4-bit integer and
 * d = max |x| / 7 over the same 256 columns. A row's score is then
 *   sum_b s_b d_b (2 sum{q_j : w_j >= 0} - sum q_j). */
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>

#include "ds41_gemv_formats.hpp"
#include "ds41_launch.hpp"
#include "ds41_v41.h"
#include "ds41_wave.hpp"

namespace {

constexpr uint32_t kSuper = 256;  // weights per scale
constexpr uint32_t kUnit = 128;   // weights per 16 bytes of signs
constexpr uint32_t kGroup = 32;   // head rows of one wave, a lane each
constexpr uint32_t kThreads = 256;
constexpr uint32_t kSlices = 4;  // waves that share a group's columns
constexpr uint32_t kGroups = kThreads / 32 / kSlices;  // per workgroup
constexpr uint32_t kMaxCols = DS41_V41_DRAFT_HEAD_INPUTS;

/* The signs, then the scales, both by groups of rows and unit by unit (scale by
 * scale), so that a wave reads a unit with one load. Bit j of word w of a unit
 * is weight 32 w + j. */
struct Sketch {
  uint4* signs;
  uint16_t* scales;
  __host__ __device__ Sketch(void* p, uint32_t m, uint32_t k)
      : signs(static_cast<uint4*>(p)),
        scales(reinterpret_cast<uint16_t*>(signs + (uint64_t)m * (k / kUnit))) {
  }
};

/* Half an input block: nibble i of word 4 w + p is value 32 w + 4 i + p, whose
 * sign is at bit 4 i + p of sign word w. */
struct Unit {
  uint32_t q[16];
};
/* A block's 2 d and -sum q / 2. */
struct Inputs {
  Unit units[kMaxCols][64];
  float2 scale[kMaxCols][32];
};

template<int kType>
__global__ void __launch_bounds__(kThreads)
    draft_head_encode_kernel(const uint8_t* w, void* sketch, uint32_t m,
                             uint32_t k) {
  using F = Format<kType>;
  __shared__ float vals[kSuper];
  __shared__ float sums[8];
  __shared__ uint32_t words[8];
  const Sketch out(sketch, m, k);
  const uint32_t row = blockIdx.x, blocks = k / kSuper;
  const int t = threadIdx.x;
  for (uint32_t blk = 0; blk < blocks; ++blk) {
    if (t < 8) {
      words[t] = 0;
      float wv[32];
      F::Decode(w + ((uint64_t)row * blocks + blk) * F::kBlockBytes, t, wv);
      if constexpr (kType == 14 || kType == 13 || kType == 12) {
        const int base = kType == 14 ? OffsetQ6K32(t) : OffsetQ45K(t);
        for (int i = 0; i < 16; ++i) {
          vals[base + i] = wv[i];
          vals[base + 32 + i] = wv[16 + i];
        }
      } else {
        for (int i = 0; i < 32; ++i)
          vals[32 * t + i] = wv[i];
      }
    }
    __syncthreads();
    const float v = vals[t];
    float sum = fabsf(v);
    sum = ds41_wave_sum(sum);
    if (t % 32 == 0)
      sums[t / 32] = sum;
    if (v >= 0.0f)
      atomicOr(&words[t / 32], 1u << (t % 32));
    __syncthreads();
    const uint64_t group = row / kGroup, lane = row % kGroup;
    if (t < 8)
      reinterpret_cast<uint32_t*>(
          out.signs + ((group * (blocks * 2) + blk * 2 + t / 4) * kGroup +
                       lane))[t % 4] = words[t];
    if (t == 0) {
      float total = 0.0f;
      for (float s : sums)
        total += s;
      const __half h = __float2half(total / (float)kSuper);
      __builtin_memcpy(out.scales + ((group * blocks + blk) * kGroup + lane),
                       &h, 2);
    }
    __syncthreads();
  }
}

/* Thread per 32 values. */
__global__ void __launch_bounds__(kThreads)
    draft_head_inputs_kernel(const float* x, Inputs* in, uint32_t k,
                             uint32_t n) {
  const uint32_t blocks = k / kSuper;
  const uint32_t i = blockIdx.x * 32 + threadIdx.x / 8, part = threadIdx.x % 8;
  if (i >= blocks * n)
    return;
  const uint32_t token = i / blocks, blk = i % blocks;
  const float* v = x + (uint64_t)i * kSuper + part * 32;
  float top = 0.0f;
  for (int j = 0; j < 32; ++j)
    top = fmaxf(top, fabsf(v[j]));
#pragma unroll
  for (int off = 4; off > 0; off >>= 1)
    top = fmaxf(top, ds41_xor_lane(top, off));
  const float d = top > 0.0f ? top / 7.0f : 1.0f;
  int sum = 0;
  uint32_t words[4] = {};
  for (int j = 0; j < 32; ++j) {
    const int q = (int)rintf(v[j] / d);
    sum += q;
    words[j % 4] |= ((uint32_t)q & 0xFu) << (4 * (j / 4));
  }
#pragma unroll
  for (int off = 4; off > 0; off >>= 1)
    sum += ds41_xor_lane(sum, off);
  Unit& u = in->units[token][blk * 2 + part / 4];
  for (int p = 0; p < 4; ++p)
    u.q[4 * (part % 4) + p] = words[p];
  if (part == 0)
    in->scale[token][blk] = make_float2(2.0f * d, -0.5f * (float)sum);
}

/* A slice's wave takes every kSlices-th block of its group's rows. */
template<uint32_t kCols>
__global__ void __launch_bounds__(kThreads)
    draft_head_kernel(const void* sketch, const Unit* __restrict__ units,
                      const float2* __restrict__ scale, float* __restrict__ y,
                      uint32_t m, uint32_t k, uint32_t n,
                      ds41_read_meter meter) {
  ds41_meter_add(meter);
  __shared__ float part[kSlices][kGroups][kCols][kGroup];
  const Sketch in(const_cast<void*>(sketch), m, k);
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const uint32_t slice = wave % kSlices, local = wave / kSlices;
  const uint64_t group = blockIdx.x * kGroups + local;
  const uint32_t blocks = k / kSuper;
  float acc[kCols] = {};
  if (group * kGroup < m) {
    for (uint32_t blk = slice; blk < blocks; blk += kSlices) {
      const uint4* s =
          in.signs + (group * blocks * 2 + blk * 2) * kGroup + lane;
      const uint4 a = s[0], b = s[kGroup];
      const float ws =
          HalfBits(in.scales[(group * blocks + blk) * kGroup + lane]);
      const uint32_t words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      int dot[kCols] = {};
#pragma unroll
      for (uint32_t w = 0; w < 8; ++w)
#pragma unroll
        for (uint32_t p = 0; p < 4; ++p) {
          const uint32_t bits = (words[w] >> p) & 0x11111111u;
#pragma unroll
          for (uint32_t c = 0; c < kCols; ++c)
            dot[c] = __builtin_amdgcn_sudot8(
                false, bits, true,
                units[c * 64 + blk * 2 + w / 4].q[w % 4 * 4 + p], dot[c],
                false);
        }
#pragma unroll
      for (uint32_t c = 0; c < kCols; ++c) {
        const float2 sc = scale[c * 32 + blk];
        acc[c] = fmaf(ws * sc.x, (float)dot[c] + sc.y, acc[c]);
      }
    }
  }
#pragma unroll
  for (uint32_t c = 0; c < kCols; ++c)
    part[slice][local][c][lane] = acc[c];
  __syncthreads();
  const uint64_t row = group * kGroup + lane;
  if (slice != 0 || row >= m)
    return;
#pragma unroll
  for (uint32_t c = 0; c < kCols; ++c) {
    if (c >= n)
      break;
    float sum = acc[c];
#pragma unroll
    for (uint32_t s = 1; s < kSlices; ++s)
      sum += part[s][local][c][lane];
    y[(uint64_t)c * m + row] = sum;
  }
}

Inputs* inputs_scratch() {
  static Inputs* const scratch = [] {
    Inputs* p = nullptr;
    if (hipMalloc(&p, sizeof(*p)) != hipSuccess) {
      (void)hipGetLastError();
      p = nullptr;
    }
    return p;
  }();
  return scratch;
}

int launched(const char* what) {
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess)
    return 0;
  fprintf(stderr, "ds41: %s launch failed: %s\n", what, hipGetErrorString(err));
  return 1;
}

bool shape_ok(uint32_t m, uint32_t k) {
  return m > 0 && m % kGroup == 0 && k > 0 && k % kSuper == 0 &&
         k / kUnit <= 64;
}

}  // namespace

extern "C" uint64_t ds41_v41_draft_head_bytes(uint32_t m, uint32_t k) {
  return (uint64_t)m * (k / 8 + k / kSuper * sizeof(uint16_t));
}

extern "C" int ds41_v41_draft_head_encode(int type, const void* w, void* sketch,
                                          uint32_t m, uint32_t k) {
  if (!w || !sketch || !shape_ok(m, k))
    return 1;
  const auto* p = static_cast<const uint8_t*>(w);
  const auto encode = [&](auto kernel) {
    kernel<<<m, kThreads>>>(p, sketch, m, k);
    return launched("draft head encode");
  };
  switch (type) {
    case 8:
      return encode(draft_head_encode_kernel<8>);
    case 12:
      return encode(draft_head_encode_kernel<12>);
    case 13:
      return encode(draft_head_encode_kernel<13>);
    case 14:
      return encode(draft_head_encode_kernel<14>);
    default:
      return 1;
  }
}

extern "C" int ds41_v41_draft_head(const void* sketch, const float* x, float* y,
                                   uint32_t m, uint32_t k, uint32_t n) {
  if (!sketch || !x || !y || !shape_ok(m, k) || n == 0 || n > kMaxCols)
    return 1;
  Inputs* const in = inputs_scratch();
  if (!in)
    return 1;
  draft_head_inputs_kernel<<<(n * (k / kSuper) + 31) / 32, kThreads>>>(x, in, k,
                                                                       n);
  const uint32_t groups = (m / kGroup + kGroups - 1) / kGroups;
  const ds41_read_meter meter =
      ds41_meter_launch(groups, ds41_v41_draft_head_bytes(m, k) / groups);
  const auto run = [&](auto kernel) {
    kernel<<<groups, kThreads>>>(sketch, &in->units[0][0], &in->scale[0][0], y,
                                 m, k, n, meter);
  };
  if (n <= 1)
    run(draft_head_kernel<1>);
  else if (n <= 5)
    run(draft_head_kernel<5>);
  else if (n <= 10)
    run(draft_head_kernel<10>);
  else
    run(draft_head_kernel<20>);
  return launched("draft head");
}
