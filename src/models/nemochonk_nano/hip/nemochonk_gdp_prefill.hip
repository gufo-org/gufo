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
// hide each other's latency. The arithmetic is in assembly, for the registers
// it gets (RecurStage).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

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

struct Stage {
  // Float4 f of vector a (keys 4 f ..) at [f % 4][a * 8 + f / 4]: the eight
  // lanes of a value row, 16 keys apart, read neighbouring slots (all 32
  // banks), and a lane reads its keys in the order its dots use them.
  f4 kq[kStage][kSubKeys / 4][kVecs * kSubs];
  float v[kStage][kGdpSteps][kBlockValues];
  float coef[kStage][4];  // the steps' beta, the decay
};


using v16f = float __attribute__((ext_vector_type(16)));
using v32f = float __attribute__((ext_vector_type(32)));

// ---- a stage's arithmetic -------------------------------------------------
//
// A multiply-add reads three registers and a pair issued together six, but the
// register file has four banks (the register's number mod 4). Measured with
// three waves a SIMD, a pair of an update and a dot takes 3.1 clocks when each
// state value shares its key's bank and 1.9 when they are two banks apart.
// clang places them alike and pairs half of them, so the registers are chosen
// here:
//   v40..43    x (a dot of each row) and t (the step's factors), by turns
//   v44..47    the steps' beta, the decay
//   v48..53    v of the steps, two rows each
//   v64..95    the state: row 0's 16 keys, row 1's
//   v98..161   the steps' keys and the query, 16 each (vector a from 98 + 16 a)
// A pair takes one product of each row, of keys an odd distance apart (other
// banks): i and i ^ 1 in the decay and the updates, i and i - 1 in the dots,
// whose order is fixed. An update's pairs alternate with the next dot's, which
// needs only the values already updated. The next token's inputs are loaded
// into registers as soon as this one is done with them.
//
// Arguments are register numbers and vector indices; `i` is a string, a number
// or an .irp symbol.
// clang-format off
#define GDP_PAIRS ".irp i,2,3,4,5,6,7,8,9,10,11,12,13,14,15\n"
#define GDP_LOAD_KEYS(a, token) \
  ".irp i,0,1,2,3\n" \
  "ds_load_b128 v[98+16*" #a "+4*\\i:101+16*" #a "+4*\\i], %[keys] " \
  "offset:" token "*2048+512*\\i+128*" #a "\n" \
  ".endr\n"
#define GDP_LOAD_V(a, token) \
  "ds_load_b64 v[48+2*" #a ":49+2*" #a "], %[v] " \
  "offset:" token "*384+128*" #a "\n"
#define GDP_LOAD_COEF(token) \
  "ds_load_b128 v[44:47], %[coef] offset:" token "*16\n"
#define GDP_ZERO(x) \
  "v_dual_mov_b32 v[" #x "], 0 :: v_dual_mov_b32 v[" #x "+1], 0\n"
// x += state . vector a: row 0's product i, row 1's i - 1 (its last one after).
#define GDP_DOT_FIRST(a, x) \
  "s_delay_alu instid0(VALU_DEP_2)\n" \
  "v_fmac_f32_e32 v[" #x "], v[64], v[98+16*" #a "]\n"
#define GDP_DOT(i, a, x) \
  "v_dual_fmac_f32 v[" #x "], v[64+" i "], v[98+16*" #a "+" i "] :: " \
  "v_dual_fmac_f32 v[" #x "+1], v[79+" i "], v[97+16*" #a "+" i "]\n"
#define GDP_DOT_LAST(a, x) \
  "s_delay_alu instid0(VALU_DEP_1)\n" GDP_DOT("15", a, x) \
  "s_delay_alu instid0(VALU_DEP_1)\n" \
  "v_fmac_f32_e32 v[" #x "+1], v[95], v[113+16*" #a "]\n"
// x summed over the eight lanes of a row: lanes xor 4, 2, 1. clang
// makes a move and an add of the DPP builtin, and without the delay hint the add
// issues early and holds the ALU for every wave of its SIMD.
#define GDP_SUM(x) \
  ".irp n,4,2,1\n" \
  "s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)\n" \
  "v_add_f32_dpp v[" #x "], v[" #x "], v[" #x "] row_xmask:\\n\n" \
  "v_add_f32_dpp v[" #x "+1], v[" #x "+1], v[" #x "+1] row_xmask:\\n\n" \
  ".endr\n"
// t = (v of step a - x) * beta a. (beta a is not in a bank of t.)
#define GDP_FACTOR(a, x, t) \
  "s_delay_alu instid0(VALU_DEP_1)\n" \
  "v_dual_sub_f32 v[" #t "], v[48+2*" #a "], v[" #x "] :: " \
  "v_dual_sub_f32 v[" #t "+1], v[49+2*" #a "], v[" #x "+1]\n" \
  "s_delay_alu instid0(VALU_DEP_1)\n" \
  "v_dual_mul_f32 v[" #t "], v[44+" #a "], v[" #t "] :: " \
  "v_dual_mul_f32 v[" #t "+1], v[" #t "+1], v[44+" #a "]\n"
// state *= the decay (v47, copied to v40: the one in neither value's bank).
#define GDP_DECAY(i) \
  ".if (" i "&2)\n" \
  "v_dual_mul_f32 v[64+" i "], v40, v[64+" i "] :: " \
  "v_dual_mul_f32 v[80+(" i "^1)], v[80+(" i "^1)], v40\n" \
  ".else\n" \
  "v_dual_mul_f32 v[64+" i "], v47, v[64+" i "] :: " \
  "v_dual_mul_f32 v[80+(" i "^1)], v[80+(" i "^1)], v47\n" \
  ".endif\n"
#define GDP_DECAY_DOT(x) \
  "v_mov_b32_e32 v40, v47\n" GDP_ZERO(x) \
  GDP_DECAY("0") GDP_DECAY("1") GDP_DOT_FIRST(0, x) \
  GDP_PAIRS GDP_DECAY("\\i") \
  "s_delay_alu instid0(VALU_DEP_2)\n" GDP_DOT("(\\i-1)", 0, x) ".endr\n" \
  GDP_DOT_LAST(0, x) GDP_SUM(x)
// state += t * vector a, then x = state . vector b.
#define GDP_UPDATE(i, a, t) \
  "v_dual_fmac_f32 v[64+" i "], v[98+16*" #a "+" i "], v[" #t "] :: " \
  "v_dual_fmac_f32 v[80+(" i "^1)], v[98+16*" #a "+(" i "^1)], v[" #t "+1]\n"
#define GDP_UPDATE_DOT(a, t, b, x) \
  GDP_ZERO(x) GDP_UPDATE("0", a, t) GDP_UPDATE("1", a, t) GDP_DOT_FIRST(b, x) \
  GDP_PAIRS GDP_UPDATE("\\i", a, t) \
  "s_delay_alu instid0(VALU_DEP_2)\n" GDP_DOT("(\\i-1)", b, x) ".endr\n" \
  GDP_DOT_LAST(b, x)
// One token, its inputs loaded or in flight; next0..3: the loads of the next
// one's. wait0, 2, 3: the LDS loads that may still be out when the decay, the
// third step's and the query's dots start (loads return in order).
#define GDP_TOKEN(wait0, wait2, wait3, next0, next1, next2, next3) \
  "s_waitcnt lgkmcnt(" wait0 ")\n" \
  GDP_DECAY_DOT(42) GDP_FACTOR(0, 42, 42) next0 \
  GDP_UPDATE_DOT(0, 42, 1, 40) GDP_SUM(40) GDP_FACTOR(1, 40, 42) next1 \
  "s_waitcnt lgkmcnt(" wait2 ")\n" \
  GDP_UPDATE_DOT(1, 42, 2, 40) GDP_SUM(40) GDP_FACTOR(2, 40, 40) next2 \
  "s_waitcnt lgkmcnt(" wait3 ")\n" \
  GDP_UPDATE_DOT(2, 40, 3, 42) next3 GDP_SUM(42) \
  "s_delay_alu instid0(VALU_DEP_1)\n" \
  "v_dual_mul_f32 v42, %[scale], v42 :: v_dual_mul_f32 v43, %[scale], v43\n" \
  "s_mov_b32 exec_lo, %[writers]\n" \
  "global_store_b64 %[column], v[42:43], s[40:41]\n" \
  "s_mov_b32 exec_lo, -1\n" \
  "s_add_u32 s40, s40, %[stride]\n" \
  "s_addc_u32 s41, s41, 0\n"
// clang-format on

/// LDS byte address of `p`.
__device__ __forceinline__ unsigned LdsAddr(const void* p) {
  return static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(
      (const __attribute__((address_space(3))) void*)p));
}

/// The recurrence over the first n >= 1 tokens of a stage, a wave of a block:
/// the lane's state s (its two rows' 16 keys) moves on, and each token's two
/// outputs go to out + column bytes, rows of ldo floats. All lanes active.
__device__ __forceinline__ void RecurStage(v32f& s, int n, const Stage& in,
                                           int sub, int row, float* out,
                                           unsigned column, int ldo,
                                           float scale) {
  static_assert(sizeof(in.kq[0]) == 2048 && sizeof(in.kq[0][0]) == 512 &&
                    sizeof(in.v[0]) == 384 && sizeof(in.v[0][0]) == 128 &&
                    sizeof(in.coef[0]) == 16,
                "the assembly's LDS offsets");
  unsigned keys = LdsAddr(&in.kq[0][0][sub]), v = LdsAddr(&in.v[0][0][row]),
           coef = LdsAddr(&in.coef[0][0]);
  v16f small;       // v40..55
  v32f k01, k23;    // v98..161
  asm volatile(
      GDP_LOAD_V(0, "0") GDP_LOAD_KEYS(0, "0")  //
      GDP_LOAD_V(1, "0") GDP_LOAD_KEYS(1, "0")  //
      GDP_LOAD_V(2, "0") GDP_LOAD_COEF("0")     //
      GDP_LOAD_KEYS(2, "0") GDP_LOAD_KEYS(3, "0")
      "s_cmp_eq_u32 %[n], 1\n"
      "s_cbranch_scc1 .Lgdp_last%=\n"
      ".Lgdp_token%=:\n"
      GDP_TOKEN("8", "10", "12",  //
                GDP_LOAD_V(0, "1"),
                GDP_LOAD_KEYS(0, "1") GDP_LOAD_V(1, "1"),
                GDP_LOAD_KEYS(1, "1") GDP_LOAD_V(2, "1") GDP_LOAD_COEF("1"),
                GDP_LOAD_KEYS(2, "1") GDP_LOAD_KEYS(3, "1"))
      "v_add_nc_u32_e32 %[keys], 2048, %[keys]\n"
      "v_add_nc_u32_e32 %[v], 384, %[v]\n"
      "v_add_nc_u32_e32 %[coef], 16, %[coef]\n"
      "s_add_i32 %[n], %[n], -1\n"
      "s_cmp_gt_i32 %[n], 1\n"
      "s_cbranch_scc1 .Lgdp_token%=\n"
      ".Lgdp_last%=:\n"
      GDP_TOKEN("8", "4", "0", "", "", "", "")
      : "+{v[64:95]}"(s), "=&{v[40:55]}"(small), "=&{v[98:129]}"(k01),
        "=&{v[130:161]}"(k23), "+{s[40:41]}"(out), [n] "+s"(n),
        [keys] "+v"(keys), [v] "+v"(v), [coef] "+v"(coef)
      : [column] "v"(column),
        [stride] "s"(static_cast<unsigned>(ldo * sizeof(float))),
        [writers] "s"(0x01010101u),  // a row's first lane
        [scale] "s"(scale)
      : "memory", "scc");
}

/// Block: half a head's 32 value rows, eight a wave; a lane holds two rows'
/// 16 keys of one of the eight subs. grid (2, heads): a head's two blocks read
/// the same keys, and started together they stay close enough to share them in
/// the caches.
__global__ __launch_bounds__(kBlockThreads) void GdpRecurPrefillKernel(
    float* __restrict__ state, const float* __restrict__ conv,
    const float* __restrict__ beta, const float* __restrict__ g,
    float* __restrict__ out, int ldo, int rows) {
  constexpr int R = kLaneRows;
  __shared__ __attribute__((aligned(16))) Stage lds[2];
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32, wave = tid / 32;
  const int sub = lane % kSubs;
  const int jb = (wave * 4 + lane / kSubs) * R;  // first value row, in block
  const int j0 = static_cast<int>(blockIdx.x) * kBlockValues;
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

  v32f s;
  float* st = state +
              (static_cast<std::size_t>(h) * kGdpValue + j0 + jb) * kGdpKey +
              sub * kSubKeys;
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int i = 0; i < kSubKeys; ++i)
      s[r * kSubKeys + i] = st[r * kGdpKey + i];

  load(0);
  stage(lds[0]);
  load(kStage);
  LdsBarrier();
  const unsigned column = (h * kGdpValue + j0 + jb) * sizeof(float);
#pragma unroll 1
  for (int t0 = 0, buf = 0; t0 < rows; t0 += kStage, buf ^= 1) {
    stage(lds[buf ^ 1]);
    load(t0 + 2 * kStage);
    RecurStage(s, min(rows - t0, kStage), lds[buf], sub, jb,
               out + static_cast<std::size_t>(t0) * ldo, column, ldo, qscale);
    LdsBarrier();
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int i = 0; i < kSubKeys; ++i)
      st[r * kGdpKey + i] = s[r * kSubKeys + i];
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
      GdpRecurPrefillKernel<<<dim3(kGdpValue / kBlockValues, kGdpHeads),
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
