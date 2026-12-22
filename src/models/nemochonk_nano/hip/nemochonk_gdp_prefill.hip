// The GDP recurrence of prompt passes (GdpRecurPrefill, nemochonk_kernels.hpp):
// GdpRecurBlock's products and sums in its order, so its values bit for bit,
// arranged for many rows.
//
// GdpRecurBlock (nemochonk_kernels_common.hpp) keeps a wave per four value rows
// and three tokens of inputs in registers. In a prompt pass every wave of a
// head then reads the same keys from the cache in quarter lines, and three
// tokens of lead do not cover the memory latency of a wide pass's 2 GiB of
// conv rows. Here half a head is one block: it loads each token's inputs once,
// in whole lines, a stage of kStage tokens ahead of the LDS copy the
// recurrence reads, and a lane carries two value rows, whose dependent chains
// hide each other's latency.
#include <hip/hip_runtime.h>

#include <cmath>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_kernels_common.hpp"

#pragma clang fp contract(off)

namespace gufo::models::nemochonk::hipk {

namespace {

using f4 = float __attribute__((ext_vector_type(4)));

constexpr int kStage = 8;             // tokens a block stages in LDS at a time
constexpr int kVecs = kGdpSteps + 1;  // the steps' keys, then the query
constexpr int kBlockValues = 32;      // value rows a block (half a head)
constexpr int kLaneRows = 2;          // value rows a lane holds
constexpr int kSubs = 8;              // lanes a value row's keys spread over
constexpr int kSubKeys = kGdpKey / kSubs;
constexpr int kBlockThreads = kBlockValues / kLaneRows * kSubs;
constexpr int kWaves = kBlockThreads / 32;
constexpr int kOwn = kStage / kWaves;  // tokens a wave loads a stage
static_assert(kGdpKey == 128 && kGdpValue == 64 && kGdpSteps == 3 &&
                  kOwn * kWaves == kStage,
              "the recurrence's stage layout");

/// Workgroup barrier for LDS hand-offs only (nemochonk_prefill.hip's).
__device__ __forceinline__ void LdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

/// x + x of lane l ^ N (N < 16), x computed kLaneRows VALU instructions back.
/// Spelled out: clang makes a move and an add of the DPP builtin, and without
/// the delay hint the add issues early and holds the ALU for every wave of
/// its SIMD.
template<int N>
__device__ __forceinline__ float AddXorLane(float x) {
  float y;
  asm("s_delay_alu instid0(VALU_DEP_%3)\n\t"
      "v_add_f32_dpp %0, %1, %1 row_xmask:%2"
      : "=v"(y)
      : "v"(x), "i"(N), "i"(kLaneRows));
  return y;
}

struct Stage {
  // Float4 f of vector a (keys 4 f ..) at [f % 4][a * 8 + f / 4]: the eight
  // lanes of a value row, 16 keys apart, read neighbouring slots (all 32
  // banks), and a lane reads its keys in the order its dots use them.
  f4 kq[kStage][kSubKeys / 4][kVecs * kSubs];
  float v[kStage][kGdpSteps][kBlockValues];
  float coef[kStage][4];  // the steps' beta, the decay
};

/// Block: half a head's 32 value rows, eight a wave; a lane holds two rows'
/// 16 keys of one of the eight subs. grid (heads, 2).
__global__ __launch_bounds__(kBlockThreads) void GdpRecurPrefillKernel(
    float* __restrict__ state, const float* __restrict__ conv,
    const float* __restrict__ beta, const float* __restrict__ g,
    float* __restrict__ out, int ldo, int rows) {
  constexpr int R = kLaneRows;
  __shared__ __attribute__((aligned(16))) Stage lds[2];
  const int h = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32, wave = tid / 32;
  const int sub = lane % kSubs;
  const int jb = (wave * 4 + lane / kSubs) * R;  // first value row, in block
  const int j0 = static_cast<int>(blockIdx.y) * kBlockValues;
  const float qscale = 1.0f / sqrtf(static_cast<float>(kGdpKey));

  // ---- a stage's inputs, loaded one stage ahead of their LDS copy ----
  // A wave loads kOwn tokens' keys and queries, a float4 a lane; v's float4 i
  // is number i % 8 of the block's rows, step i / 8 % 3, token i / 24; thread
  // d loads token d's coefficients.
  constexpr int kV4 = kStage * kGdpSteps * kBlockValues / 4;
  constexpr int kPv = (kV4 + kBlockThreads - 1) / kBlockThreads;
  f4 lk[kOwn][kVecs], lv[kPv];
  float lc[4] = {};
  const auto load = [&](int t0) __attribute__((always_inline)) {
#pragma unroll
    for (int d = 0; d < kOwn; ++d) {
      const int t = min(t0 + wave * kOwn + d, rows - 1);
      const float* c = conv + static_cast<std::size_t>(t) * kGdpChannels;
#pragma unroll
      for (int a = 0; a < kVecs; ++a) {
        const int off =
            a < kGdpSteps ? kGdpQ + (a * kGdpHeads + h) * kGdpKey : h * kGdpKey;
        lk[d][a] = *reinterpret_cast<const f4*>(c + off + lane * 4);
      }
    }
#pragma unroll
    for (int p = 0; p < kPv; ++p) {
      const int i = min(tid + p * kBlockThreads, kV4 - 1);
      const int d = i / (kGdpSteps * 8), a = i / 8 % kGdpSteps, f = i % 8;
      const int t = min(t0 + d, rows - 1);
      lv[p] = *reinterpret_cast<const f4*>(
          conv + static_cast<std::size_t>(t) * kGdpChannels + kGdpVOff +
          (a * kGdpHeads + h) * kGdpValue + j0 + f * 4);
    }
    if (tid < kStage) {
      const std::size_t t = min(t0 + tid, rows - 1);
#pragma unroll
      for (int a = 0; a < kGdpSteps; ++a)
        lc[a] = beta[(t * kGdpSteps + a) * kGdpHeads + h];
      lc[3] = g[t * kGdpHeads + h];
    }
  };
  const auto stage = [&](Stage& to) __attribute__((always_inline)) {
#pragma unroll
    for (int d = 0; d < kOwn; ++d)
#pragma unroll
      for (int a = 0; a < kVecs; ++a)
        to.kq[wave * kOwn + d][lane % 4][a * 8 + lane / 4] = lk[d][a];
#pragma unroll
    for (int p = 0; p < kPv; ++p) {
      const int i = tid + p * kBlockThreads;
      if (i < kV4)
        *reinterpret_cast<f4*>(
            &to.v[i / (kGdpSteps * 8)][i / 8 % kGdpSteps][i % 8 * 4]) = lv[p];
    }
    if (tid < kStage)
      *reinterpret_cast<f4*>(to.coef[tid]) =
          f4{lc[0], lc[1], lc[2], expf(lc[3])};
  };

  float s[R][kSubKeys];
  float* st = state +
              (static_cast<std::size_t>(h) * kGdpValue + j0 + jb) * kGdpKey +
              sub * kSubKeys;
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int i = 0; i < kSubKeys; ++i)
      s[r][i] = st[r * kGdpKey + i];

  load(0);
  stage(lds[0]);
  load(kStage);
  LdsBarrier();
#pragma unroll 1
  for (int t0 = 0, buf = 0; t0 < rows; t0 += kStage, buf ^= 1) {
    stage(lds[buf ^ 1]);
    load(t0 + 2 * kStage);
    const Stage& in = lds[buf];
#pragma unroll 1
    for (int d = 0; d < kStage; ++d) {
      const int t = t0 + d;
      if (t >= rows)
        break;
      f4 k[kVecs][kSubKeys / 4];
#pragma unroll
      for (int i = 0; i < kSubKeys / 4; ++i)
#pragma unroll
        for (int a = 0; a < kVecs; ++a)
          k[a][i] = in.kq[d][i][a * 8 + sub];
      const f4 cf = *reinterpret_cast<const f4*>(in.coef[d]);
      float v[kGdpSteps][R];
#pragma unroll
      for (int a = 0; a < kGdpSteps; ++a)
#pragma unroll
        for (int r = 0; r < R; ++r)
          v[a][r] = in.v[d][a][jb + r];
      // As GdpRecurBlock: the decay, then per step the dot of the state with
      // the step's keys (a chain a lane, then lanes xor 4, 2, 1) and the
      // update, and last the query's dot.
#pragma unroll
      for (int i = 0; i < kSubKeys; ++i)
#pragma unroll
        for (int r = 0; r < R; ++r)
          s[r][i] *= cf.w;
      const float b[kVecs] = {cf.x, cf.y, cf.z, 0.0f};
      float x[R];
#pragma unroll
      for (int a = 0; a < kVecs; ++a) {
#pragma unroll
        for (int r = 0; r < R; ++r)
          x[r] = 0.0f;
#pragma unroll
        for (int i = 0; i < kSubKeys; ++i)
#pragma unroll
          for (int r = 0; r < R; ++r)
            x[r] = fmaf(s[r][i], k[a][i / 4][i % 4], x[r]);
#pragma unroll
        for (int r = 0; r < R; ++r)
          x[r] = AddXorLane<4>(x[r]);
#pragma unroll
        for (int r = 0; r < R; ++r)
          x[r] = AddXorLane<2>(x[r]);
#pragma unroll
        for (int r = 0; r < R; ++r)
          x[r] = AddXorLane<1>(x[r]);
        if (a == kGdpSteps)
          break;
#pragma unroll
        for (int r = 0; r < R; ++r)
          x[r] = (v[a][r] - x[r]) * b[a];
#pragma unroll
        for (int i = 0; i < kSubKeys; ++i)
#pragma unroll
          for (int r = 0; r < R; ++r)
            s[r][i] = fmaf(k[a][i / 4][i % 4], x[r], s[r][i]);
      }
      if (sub == 0) {
        float* to =
            out + static_cast<std::size_t>(t) * ldo + h * kGdpValue + j0 + jb;
#pragma unroll
        for (int r = 0; r < R; ++r)
          to[r] = x[r] * qscale;
      }
    }
    LdsBarrier();
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int i = 0; i < kSubKeys; ++i)
      st[r * kGdpKey + i] = s[r][i];
}

}  // namespace

void GdpRecurPrefill(hipStream_t s, float* state, const float* conv_out,
                     const float* beta, const float* g, float* out, int rows,
                     int ldo, const RowCaptures* cap) {
  if (rows <= 0)
    return;
  // Captures split the rows into runs; each run carries the state on in
  // memory, which changes no value, and a capture copies it.
  constexpr std::size_t kStateBytes =
      sizeof(float) * kGdpHeads * kGdpValue * kGdpKey;
  const int n = cap != nullptr ? cap->n : 0;
  int r0 = 0;
  for (int c = 0; c <= n; ++c) {
    const int r1 = c < n ? cap->rows[c] + 1 : rows;
    if (r1 > r0) {
      const std::size_t t = static_cast<std::size_t>(r0);
      GdpRecurPrefillKernel<<<dim3(kGdpHeads, kGdpValue / kBlockValues),
                              kBlockThreads, 0, s>>>(
          state, conv_out + t * kGdpChannels, beta + t * kGdpSteps * kGdpHeads,
          g + t * kGdpHeads, out + t * ldo, ldo, r1 - r0);
      r0 = r1;
    }
    if (c < n)
      (void)hipMemcpyAsync(cap->dst[c], state, kStateBytes,
                           hipMemcpyDeviceToDevice, s);
  }
}

}  // namespace gufo::models::nemochonk::hipk
