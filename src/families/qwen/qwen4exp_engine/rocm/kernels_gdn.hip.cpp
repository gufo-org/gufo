#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

// qwen4exp kernels: PLE, gated DeltaNet decode and prefill, recurrent-state
// rollback and the fused GDN decode step. They follow the layouts and operator
// formulas in reference.cpp.

namespace gufo::models::qwen4exp::rocm {

namespace {

__device__ __forceinline__ float SoftplusF(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

__global__ void PleGateKernel(const float* key_n, const float* query_n,
                              const float* value, float* gated,
                              std::uint32_t hidden, std::uint32_t streams) {
  __shared__ float shared[32];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  const std::size_t base = (static_cast<std::size_t>(t) * streams + s) * hidden;
  float dot = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    dot += key_n[base + i] * query_n[base + i];
  }
  dot = BlockSum<true>(dot, shared);
  const float sc = dot * rsqrtf(static_cast<float>(hidden));
  const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
  const float sign = sc < 0.0f ? -1.0f : (sc > 0.0f ? 1.0f : 0.0f);
  const float gate = SigmoidF(sign * mag);
  const float* v = value + static_cast<std::size_t>(t) * hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    gated[base + i] = v[i] * gate;
  }
}

__global__ void PleConvKernel(const float* in, const float* w,
                              const float* history, float* out,
                              std::uint32_t n_tokens, std::uint32_t channels,
                              std::uint32_t kernel, std::uint32_t dilation,
                              std::uint32_t hist) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tokens) * channels) {
    return;
  }
  const std::uint32_t t = idx / channels;
  const std::uint32_t c = idx % channels;
  float acc = 0.0f;
  for (std::uint32_t k = 0; k < kernel; ++k) {
    const std::int32_t src_t =
        static_cast<std::int32_t>(t) -
        static_cast<std::int32_t>((kernel - 1 - k) * dilation);
    const float v =
        src_t >= 0
            ? in[static_cast<std::size_t>(src_t) * channels + c]
            : history[static_cast<std::size_t>(hist + src_t) * channels + c];
    acc += w[static_cast<std::size_t>(c) * kernel + k] * v;
  }
  out[idx] = SiluF(acc);
}

/// New history row j is row (n_tokens + j) of [history ; in].
__global__ void HistoryShiftKernel(const float* in, std::uint32_t in_stride,
                                   const float* history, float* scratch,
                                   std::uint32_t n_tokens,
                                   std::uint32_t channels, std::uint32_t hist) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<std::size_t>(hist) * channels) {
    return;
  }
  const std::uint32_t j = idx / channels;
  const std::uint32_t c = idx % channels;
  const std::uint32_t src = n_tokens + j;
  scratch[idx] = src < hist
                     ? history[static_cast<std::size_t>(src) * channels + c]
                     : in[static_cast<std::size_t>(src - hist) * in_stride + c];
}

__global__ void PleInjectKernel(float* res, const float* gated,
                                const float* conv, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    res[i] += gated[i] + conv[i];
  }
}

/// L2-normalizes the convolved q and k of one (token, key head) into the
/// packed [t][kh][d] buffers the recurrence streams from, so the serial loop
/// carries no block-wide reductions. One wave per (token, head) row.
constexpr unsigned kGdnDim = 128;

template<bool kBatch>
__global__ void GdnPrepKernel(const float* conv_out, float* qn, float* kn,
                              std::uint32_t n_rows, std::uint32_t k_heads,
                              std::uint32_t channels, float eps,
                              const GdnBatchItem* batch, std::uint32_t active) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    conv_out = item.conv_scratch;
    qn = item.qn;
    kn = item.kn;
    n_rows = item.n_tokens * k_heads;
  }
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= n_rows) {
    return;
  }
  const std::uint32_t t = row / k_heads;
  const std::uint32_t kh = row % k_heads;
  const float* conv = conv_out + static_cast<std::size_t>(t) * channels;
  const std::uint32_t per_lane = d / warpSize;
  float qv[d / 32];
  float kv[d / 32];
  float qs = 0.0f;
  float ks = 0.0f;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    qv[r] = conv[kh * d + i];
    kv[r] = conv[k_heads * d + kh * d + i];
    qs += qv[r] * qv[r];
    ks += kv[r] * kv[r];
  }
  qs = rsqrtf(WaveSum(qs) + eps);
  ks = rsqrtf(WaveSum(ks) + eps);
  float* q_out = qn + static_cast<std::size_t>(row) * d;
  float* k_out = kn + static_cast<std::size_t>(row) * d;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    q_out[i] = qv[r] * qs;
    k_out[i] = kv[r] * ks;
  }
}

template<int kMask>
__device__ __forceinline__ float GdnXorAddDpp(float x) {
  const int y = __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x),
                                            0x160 | kMask, 0xF, 0xF, false);
  return x + __builtin_bit_cast(float, y);
}

__device__ __forceinline__ void GdnRowReduce(float& u, float& p) {
  u = GdnXorAddDpp<1>(u);
  p = GdnXorAddDpp<1>(p);
  u = GdnXorAddDpp<2>(u);
  p = GdnXorAddDpp<2>(p);
}

/// Window geometry of GdnPrefillKernel: four tokens staged per LDS slot, two
/// windows of loads in flight.
constexpr int kGdnWindow = 4;
constexpr int kGdnWindowsAhead = 2;

constexpr int kGdnRows = 2;  // state rows per lane

/// Half of a lane's 32 keys: one row of state, or q or k.
using GdnKeys = __attribute__((__vector_size__(64))) float;

// The compiler pairs only a third of the recurrence's FMAs: a dual issue needs
// its operands in different register banks (number mod 4), which register
// allocation ignores. These blocks fix the registers instead, with the four
// operands of a pair in four banks (two in one bank cost 4%). They are
// volatile so that the loads of the next token's registers stay behind their
// last use. Key j of the lane's 32 is v[.Ls0+j] and v[.Ls1+j] in the two rows
// of s, v[.Lk+j] in k and v[.Lq+j] in q; u and p, then the updates, take
// v60-v63.
#define GDN_REGISTERS \
  ".set .Ls0, 100\n"  \
  ".set .Ls1, 133\n"  \
  ".set .Lk, 66\n"    \
  ".set .Lq, 167\n"

// Per key and row: s *= decay, then u += s * k and p += s * q, one fused
// chain per sum in key order from a plain product. The decays run one key
// ahead of the sums.
#define GDN_DOT(FIRST)                                    \
  GDN_REGISTERS                                           \
  ".set .Lj, " FIRST                                      \
  "\n"                                                    \
  "v_dual_mul_f32 v[.Ls0+.Lj], %[d], v[.Ls0+.Lj] :: "     \
  "v_dual_mul_f32 v[.Ls1+.Lj], %[d], v[.Ls1+.Lj]\n"       \
  ".rept 16\n"                                            \
  ".if (.Lj & 15) != 15\n"                                \
  "v_dual_mul_f32 v[.Ls0+1+.Lj], %[d], v[.Ls0+1+.Lj] :: " \
  "v_dual_mul_f32 v[.Ls1+1+.Lj], %[d], v[.Ls1+1+.Lj]\n"   \
  ".endif\n"                                              \
  ".if .Lj == 0\n"                                        \
  "v_dual_mul_f32 v60, v[.Ls0+.Lj], v[.Lk+.Lj] :: "       \
  "v_dual_mul_f32 v61, v[.Ls1+.Lj], v[.Lq+.Lj]\n"         \
  "v_dual_mul_f32 v62, v[.Ls1+.Lj], v[.Lk+.Lj] :: "       \
  "v_dual_mul_f32 v63, v[.Ls0+.Lj], v[.Lq+.Lj]\n"         \
  ".else\n"                                               \
  "v_dual_fmac_f32 v60, v[.Ls0+.Lj], v[.Lk+.Lj] :: "      \
  "v_dual_fmac_f32 v61, v[.Ls1+.Lj], v[.Lq+.Lj]\n"        \
  "v_dual_fmac_f32 v62, v[.Ls1+.Lj], v[.Lk+.Lj] :: "      \
  "v_dual_fmac_f32 v63, v[.Ls0+.Lj], v[.Lq+.Lj]\n"        \
  ".endif\n"                                              \
  ".set .Lj, .Lj+1\n"                                     \
  ".endr\n"

// s[rr] += update[rr] * k. The second row runs two keys apart from the first
// so that their registers differ in bank and parity.
#define GDN_UPDATE(FIRST)                                  \
  GDN_REGISTERS                                            \
  ".set .Lj, " FIRST                                       \
  "\n"                                                     \
  ".rept 16\n"                                             \
  "v_dual_fmac_f32 v[.Ls0+.Lj], v60, v[.Lk+.Lj] :: "       \
  "v_dual_fmac_f32 v[.Ls1+(.Lj^2)], v61, v[.Lk+(.Lj^2)]\n" \
  ".set .Lj, .Lj+1\n"                                      \
  ".endr\n"

/// Keys 0-15 (kHalf 0) start u and p, keys 16-31 continue them.
template<int kHalf>
__device__ __forceinline__ void GdnDecayAndDot(GdnKeys (&s)[2][2],
                                               const GdnKeys& k,
                                               const GdnKeys& q, float decay,
                                               float (&u)[2], float (&p)[2]) {
  if constexpr (kHalf == 0)
    asm volatile(GDN_DOT("0")
                 : "+{v[100:115]}"(s[0][0]), "+{v[133:148]}"(s[1][0]),
                   "=&{v60}"(u[0]), "=&{v61}"(p[1]), "=&{v62}"(u[1]),
                   "=&{v63}"(p[0])
                 : "{v[66:81]}"(k), "{v[167:182]}"(q), [d] "s"(decay));
  else
    asm volatile(GDN_DOT("16")
                 : "+{v[116:131]}"(s[0][1]), "+{v[149:164]}"(s[1][1]),
                   "+{v60}"(u[0]), "+{v61}"(p[1]), "+{v62}"(u[1]),
                   "+{v63}"(p[0])
                 : "{v[82:97]}"(k), "{v[183:198]}"(q), [d] "s"(decay));
}

template<int kHalf>
__device__ __forceinline__ void GdnUpdate(GdnKeys (&s)[2][2], const GdnKeys& k,
                                          const float (&update)[2]) {
  if constexpr (kHalf == 0)
    asm volatile(GDN_UPDATE("0")
                 : "+{v[100:115]}"(s[0][0]), "+{v[133:148]}"(s[1][0])
                 : "{v[66:81]}"(k), "{v60}"(update[0]), "{v61}"(update[1]));
  else
    asm volatile(GDN_UPDATE("16")
                 : "+{v[116:131]}"(s[0][1]), "+{v[149:164]}"(s[1][1])
                 : "{v[82:97]}"(k), "{v60}"(update[0]), "{v61}"(update[1]));
}
#undef GDN_DOT
#undef GDN_UPDATE
#undef GDN_REGISTERS

/// Four floats at a time between memory and a lane's keys.
__device__ __forceinline__ void GdnLoadKeys(const float4* src, int stride,
                                            GdnKeys& keys) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 v = src[i * stride];
    keys[4 * i] = v.x;
    keys[4 * i + 1] = v.y;
    keys[4 * i + 2] = v.z;
    keys[4 * i + 3] = v.w;
  }
}
__device__ __forceinline__ void GdnStoreKeys(const GdnKeys& keys, float4* dst) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
    dst[i] = make_float4(keys[4 * i], keys[4 * i + 1], keys[4 * i + 2],
                         keys[4 * i + 3]);
}

/// The recurrent state an in-pass checkpoint ending after `rows` rows of
/// the pass receives, or null.
__device__ __forceinline__ float* CheckpointState(const GdnCheckpoint& c,
                                                  std::uint32_t rows) {
  for (std::uint32_t i = 0; i < c.count; ++i)
    if (c.tokens[i] == rows)
      return c.state[i];
  return nullptr;
}

/// The first checkpoint row count past `rows` (~0U when none): a token loop
/// compares one value per token instead of scanning every checkpoint.
__device__ __forceinline__ std::uint32_t NextCheckpoint(const GdnCheckpoint& c,
                                                        std::uint32_t rows) {
  std::uint32_t next = ~0U;
  for (std::uint32_t i = 0; i < c.count; ++i)
    if (c.tokens[i] > rows)
      next = min(next, c.tokens[i]);
  return next;
}

/// grid (value heads, row groups): each block owns kGdnRowsPerBlock state
/// rows of one head, kGdnLanes threads per row, each lane a contiguous
/// slice of the key dimension. Rows of the delta rule are independent, so
/// splitting a head over blocks only re-reads its q/k. The token loop is
/// serial; every reduction stays inside a lane group, so the loop runs
/// barrier-free. The raw attention rows go out unnormalized;
/// GdnEpilogueKernel finishes them.
constexpr unsigned kGdnLanes = 4;

constexpr unsigned kGdnRowsPerBlock = 32;

// The original vector kernel rounds error*key and then beta*correction for
// the last element of each lane, fusing the state decay into that result.
// HIP's FP intrinsics alone still permit reassociation of this three-product
// expression under fast-math. Keep its actual instruction sequence explicit.
__device__ __forceinline__ float GdnLastUpdate(float state, float decay,
                                               float error, float key,
                                               float beta) {
  float value;
  asm volatile(
      "v_mul_f32 %0, %1, %2\n\t"
      "v_mul_f32 %0, %0, %3\n\t"
      "v_fma_f32 %0, %4, %5, %0"
      : "=&v"(value)
      : "v"(error), "v"(key), "v"(beta), "v"(state), "v"(decay));
  return value;
}

template<bool kBatch>
__global__ void GdnKernel(const float* conv_out, const float* qn,
                          const float* kn, const float* alpha_beta,
                          const float* a, const float* dt, float* state,
                          float* raw, RollbackRows snapshots,
                          std::uint32_t n_tokens, std::uint32_t k_heads,
                          std::uint32_t v_heads, const GdnBatchItem* batch,
                          std::uint32_t active, GdnCheckpoint checkpoint) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    conv_out = item.conv_scratch;
    qn = item.qn;
    kn = item.kn;
    alpha_beta = item.alpha_beta;
    state = item.state;
    raw = item.raw;
    n_tokens = item.n_tokens;
  }
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t slice = d / kGdnLanes;
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t kh = h % k_heads;
  const std::uint32_t j =
      blockIdx.y * kGdnRowsPerBlock + threadIdx.x / kGdnLanes;
  const std::uint32_t lane = threadIdx.x % kGdnLanes;
  const std::uint32_t i0 = lane * slice;
  const std::uint32_t channels = 2 * k_heads * d + v_heads * d;
  const float a_h = a[h];
  const float dt_h = dt[h];
  float* S = state + static_cast<std::size_t>(h) * d * d + j * d + i0;
  float row[slice];
#pragma unroll
  for (std::uint32_t i = 0; i < slice; ++i) {
    row[i] = S[i];
  }
  // A chained request (GdnBatchItem::ring): GdnDecodeFusedKernel's replay.
  float* ring = nullptr;
  std::uint32_t chain_slot = 0;
  if constexpr (kBatch) {
    ring = batch[blockIdx.z].ring;
    if (ring != nullptr) {
      const GdnChainWords chain = batch[blockIdx.z].chain;
      const std::size_t row_floats =
          std::size_t{k_heads} * d + v_heads * (d + 2);
      for (std::uint32_t t = 0; t < chain.rows; ++t) {
        const float* update =
            ring + (chain.start + t) % kGdnChainSlots * row_floats;
        const float decay = update[k_heads * d + h];
        const float beta = update[k_heads * d + v_heads + h];
        const float error = update[k_heads * d + 2 * v_heads + h * d + j];
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i) {
          const float key = update[kh * d + i0 + i];
          const float correction = __fmul_rn(error, key);
          row[i] = i + 1 == slice
                       ? GdnLastUpdate(row[i], decay, error, key, beta)
                       : __fmaf_rn(beta, correction, __fmul_rn(row[i], decay));
        }
      }
      if (chain.flush != 0) {
        // Plain stores: nontemporal ones make a flushing launch of its own
        // (not the fused one) 1.8 times as long.
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          S[i] = row[i];
      }
      chain_slot = chain.start + chain.rows;
    }
  }
  const float q_scale = rsqrtf(static_cast<float>(d));
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const float* q = qn + (static_cast<std::size_t>(t) * k_heads + kh) * d + i0;
    const float* k = kn + (static_cast<std::size_t>(t) * k_heads + kh) * d + i0;
    const float vv = conv_out[static_cast<std::size_t>(t) * channels +
                              2 * k_heads * d + h * d + j];
    const float alpha = alpha_beta[t * 2 * v_heads + h];
    const float beta = alpha_beta[t * 2 * v_heads + v_heads + h];
    const float decay = __expf(a_h * SoftplusF(alpha + dt_h));
    const float b = SigmoidF(beta);
    float kr[slice];
    float u = 0.0f;
    const float last = row[slice - 1];
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      kr[i] = k[i];
      row[i] *= decay;
      u += row[i] * kr[i];
    }
#pragma unroll
    for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1) {
      u += XorLane(u, off);
    }
    const float error = vv - u;
    float acc = 0.0f;
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      // Preserve the original kernel's contraction: round error*key, then
      // fuse beta*correction into the decayed state. Materializing error*beta
      // for rollback would change this order under fast-math.
      const float correction = __fmul_rn(error, kr[i]);
      row[i] = i + 1 == slice ? GdnLastUpdate(last, decay, error, kr[i], b)
                              : __fmaf_rn(b, correction, row[i]);
      acc += row[i] * q[i];
    }
#pragma unroll
    for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1) {
      acc += XorLane(acc, off);
    }
    if (lane == 0) {
      raw[static_cast<std::size_t>(t) * v_heads * d + h * d + j] =
          acc * q_scale;
    }
    if constexpr (!kBatch) {
      if (float* const captured = CheckpointState(checkpoint, t + 1)) {
        float* target =
            captured + static_cast<std::size_t>(h) * d * d + j * d + i0;
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          target[i] = row[i];
      }
    }
    if (ring != nullptr) {
      // GdnKernel's rollback row layout, in the next ring slot.
      float* update = ring + (chain_slot + t) % kGdnChainSlots *
                                 (std::size_t{k_heads} * d + v_heads * (d + 2));
      if (j == 0 && h < k_heads) {
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          update[h * d + i0 + i] = kr[i];
      }
      if (lane == 0) {
        if (j == 0) {
          update[k_heads * d + h] = decay;
          update[k_heads * d + v_heads + h] = b;
        }
        update[k_heads * d + 2 * v_heads + h * d + j] = error;
      }
    } else if ((kBatch ? batch[blockIdx.z].state_snapshots.rows[0]
                       : snapshots.rows[0]) != nullptr &&
               t + 1 < n_tokens) {
      float* snap = kBatch ? batch[blockIdx.z].state_snapshots.rows[t]
                           : snapshots.rows[t];
      if (t == 0) {
        snap += static_cast<std::size_t>(h) * d * d + j * d + i0;
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          snap[i] = row[i];
      } else {
        if (j == 0 && h < k_heads) {
#pragma unroll
          for (std::uint32_t i = 0; i < slice; ++i)
            snap[h * d + i0 + i] = kr[i];
        }
        if (lane == 0) {
          if (j == 0) {
            snap[k_heads * d + h] = decay;
            snap[k_heads * d + v_heads + h] = b;
          }
          snap[k_heads * d + 2 * v_heads + h * d + j] = error;
        }
      }
    }
  }
  if (ring != nullptr)
    return;  // the chain keeps this pass's state as update rows
#pragma unroll
  for (std::uint32_t i = 0; i < slice; ++i) {
    S[i] = row[i];
  }
}

/// RestoreGdnStateKernel's arithmetic for the four consecutive state
/// elements from `i` (a multiple of four); the loads and stores are 16 bytes.
__device__ __forceinline__ void RestoreGdnState4(
    float* state, const RollbackRows& snapshots, std::uint32_t keep,
    std::uint32_t k_heads, std::uint32_t v_heads, std::size_t i) {
  constexpr std::uint32_t d = kGdnDim;
  const auto h = i / (d * d);
  const auto j = (i / d) % d;
  const auto k0 = i % d;
  const float4 base = *reinterpret_cast<const float4*>(snapshots.rows[0] + i);
  float value[4] = {base.x, base.y, base.z, base.w};
  for (std::uint32_t t = 1; t < keep; ++t) {
    const auto* update = snapshots.rows[t];
    const float decay = update[k_heads * d + h];
    const float beta = update[k_heads * d + v_heads + h];
    const float error = update[k_heads * d + 2 * v_heads + h * d + j];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const auto k = k0 + e;
      const float key = update[(h % k_heads) * d + k];
      const float correction = __fmul_rn(error, key);
      value[e] = (k + 1) % (d / kGdnLanes) == 0
                     ? GdnLastUpdate(value[e], decay, error, key, beta)
                     : __fmaf_rn(beta, correction, __fmul_rn(value[e], decay));
    }
  }
  using Native4 = float __attribute__((ext_vector_type(4)));
  __builtin_nontemporal_store(Native4{value[0], value[1], value[2], value[3]},
                              reinterpret_cast<Native4*>(state + i));
}

/// Every layer's RestoreGdnState and convolution history copy in one launch:
/// grid row y is layer y; its threads cover the state, then the history, four
/// floats each.
__global__ void RestoreGdnLayersKernel(GdnRestoreLayers layers,
                                       std::uint32_t keep,
                                       std::uint32_t k_heads,
                                       std::uint32_t v_heads,
                                       std::uint32_t conv_elems) {
  const std::size_t state4 = std::size_t{v_heads} * kGdnDim * kGdnDim / 4;
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::uint32_t l = blockIdx.y;
  if (i < state4) {
    RestoreGdnState4(layers.state[l], layers.rows[l], keep, k_heads, v_heads,
                     i * 4);
    return;
  }
  const std::size_t c = i - state4;
  if (c < conv_elems / 4) {
    reinterpret_cast<float4*>(layers.conv[l])[c] =
        reinterpret_cast<const float4*>(layers.conv_src[l])[c];
  }
}

/// A pending rollback (GdnPending) applied in place, for the routes that do
/// not rebuild it themselves: RestoreGdnLayersKernel for one layer, when
/// `*pending.keep` is nonzero.
__global__ void ApplyGdnPendingKernel(float* state, float* conv,
                                      GdnPending pending, std::uint32_t k_heads,
                                      std::uint32_t v_heads,
                                      std::uint32_t conv_elems) {
  const std::uint32_t keep = *pending.keep;
  if (keep == 0)
    return;
  const std::size_t state4 = std::size_t{v_heads} * kGdnDim * kGdnDim / 4;
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < state4) {
    RestoreGdnState4(state, *pending.state_rows, keep, k_heads, v_heads, i * 4);
    return;
  }
  const std::size_t c = i - state4;
  if (c < conv_elems / 4) {
    reinterpret_cast<float4*>(conv)[c] =
        reinterpret_cast<const float4*>(pending.conv_rows->rows[keep - 1])[c];
  }
}

/// ApplyGdnChains: grid row y is layer y, four state floats per thread.
__global__ void ApplyGdnChainsKernel(GdnChainLayers layers, std::uint32_t start,
                                     std::uint32_t rows, std::uint32_t k_heads,
                                     std::uint32_t v_heads) {
  constexpr std::uint32_t d = kGdnDim;
  const std::size_t i =
      (std::size_t{blockIdx.x} * blockDim.x + threadIdx.x) * 4;
  if (i >= std::size_t{v_heads} * d * d)
    return;
  float* state = layers.state[blockIdx.y];
  const float* ring = layers.ring[blockIdx.y];
  const std::size_t row_floats = std::size_t{k_heads} * d + v_heads * (d + 2);
  const auto h = i / (d * d);
  const auto j = (i / d) % d;
  const auto k0 = i % d;
  const float4 base = *reinterpret_cast<const float4*>(state + i);
  float value[4] = {base.x, base.y, base.z, base.w};
  for (std::uint32_t t = 0; t < rows; ++t) {
    const float* update = ring + (start + t) % kGdnChainSlots * row_floats;
    const float decay = update[k_heads * d + h];
    const float beta = update[k_heads * d + v_heads + h];
    const float error = update[k_heads * d + 2 * v_heads + h * d + j];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const auto k = k0 + e;
      const float key = update[(h % k_heads) * d + k];
      const float correction = __fmul_rn(error, key);
      value[e] = (k + 1) % (d / kGdnLanes) == 0
                     ? GdnLastUpdate(value[e], decay, error, key, beta)
                     : __fmaf_rn(beta, correction, __fmul_rn(value[e], decay));
    }
  }
  *reinterpret_cast<float4*>(state + i) =
      float4{value[0], value[1], value[2], value[3]};
}

__global__ void RestoreGdnStateKernel(float* state, RollbackRows snapshots,
                                      std::uint32_t keep, std::uint32_t k_heads,
                                      std::uint32_t v_heads) {
  constexpr std::uint32_t d = kGdnDim;
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{v_heads} * d * d)
    return;
  const auto h = i / (d * d);
  const auto j = (i / d) % d;
  const auto k = i % d;
  float value = snapshots.rows[0][i];
  for (std::uint32_t t = 1; t < keep; ++t) {
    const auto* update = snapshots.rows[t];
    const float key = update[(h % k_heads) * d + k];
    const float decay = update[k_heads * d + h];
    const float beta = update[k_heads * d + v_heads + h];
    const float error = update[k_heads * d + 2 * v_heads + h * d + j];
    const float correction = __fmul_rn(error, key);
    value = (k + 1) % (d / kGdnLanes) == 0
                ? GdnLastUpdate(value, decay, error, key, beta)
                : __fmaf_rn(beta, correction, __fmul_rn(value, decay));
  }
  state[i] = value;
}

/// Per-head RMSNorm and sigmoid output gate of one (token, head) row of the
/// raw attention, `row` = token * v_heads + head, by one wave: lane `lane`
/// holds elements r * 32 + lane of the row in v[r], of z in zv[r] and of the
/// norm weights in nw[r]. Writes the layouts GdnEpilogueKernel documents,
/// with its arithmetic: the products, sums and FMA that kernel compiles to are
/// spelled out, since inlined elsewhere fast-math reorders them.
__device__ __forceinline__ void GdnEpilogueRow(
    const float (&v)[kGdnDim / 32], const float (&zv)[kGdnDim / 32],
    const float (&nw)[kGdnDim / 32], std::size_t row, std::uint32_t lane,
    std::uint32_t v_heads, float eps, float* out, void* out_q8,
    __half* out_half, void* out_q8_1, std::uint32_t out_half_stride) {
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t per_lane = d / warpSize;
  float ss = v[0] * v[0];
#pragma unroll
  for (std::uint32_t r = 1; r < per_lane; ++r) {
    ss = __builtin_fmaf(v[r], v[r], ss);
  }
  const float total = Materialize(WaveSum(ss));
  const float scale =
      rsqrtf(__builtin_fmaf(total, 1.0F / static_cast<float>(d), eps));
  const auto normed = [&](std::uint32_t r) {
    return Materialize(Materialize(v[r] * scale) * nw[r]) * SigmoidF(zv[r]);
  };
  if (out_q8 == nullptr) {
#pragma unroll
    for (std::uint32_t r = 0; r < per_lane; ++r) {
      const std::uint32_t i = r * warpSize + lane;
      const float value = normed(r);
      if (out_half != nullptr) {
        const auto offset =
            out_half_stride != 0
                ? (row / v_heads) * out_half_stride + (row % v_heads) * d
                : row * d;
        out_half[offset + i] = __float2half_rn(value);
      } else {
        out[row * d + i] = value;
        if (out_q8_1 != nullptr)
          QuantizeQ8_1Lane(value, out_q8_1, row * d + i);
      }
    }
    return;
  }
  const std::size_t tok = row / v_heads;
  const std::size_t head = row % v_heads;
  const std::size_t num_blocks = (static_cast<std::size_t>(v_heads) * d) / 32;
  const std::size_t tl = tok % kQ8ActTileTokens;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const float n = normed(r);
    float max_abs = fabsf(n);
    for (int off = 16; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    const float dq = max_abs / 127.0F;
    const float id = (dq != 0.0F) ? (1.0F / dq) : 0.0F;
    const auto q = static_cast<std::int8_t>(roundf(n * id));
    const std::size_t kb = ((head * d) + (r * warpSize)) / 32;
    std::int8_t* tile =
        Q8ActTile(out_q8, num_blocks, tok / kQ8ActTileTokens, kb);
    tile[((lane >> 4u) * 256) + (tl * 16) + (lane & 15u)] = q;
    if (lane == 0) {
      *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                (tl * sizeof(float))) = dq;
    }
  }
}

/// Per-head RMSNorm of the raw attention rows and the sigmoid output gate,
/// one wave per (token, head) row.
/// A non-null `out_q8` receives the row quantized into the tiled Q8 layout
/// of the ssm_out projection (K = v_heads * d) in place of the F32 row:
/// each wave-wide slice of 32 lanes is one K block. Otherwise a non-null
/// `out_q8_1` also receives the F32 rows' unpadded Q8_1 rows.
template<bool kBatch>
__global__ void GdnEpilogueKernel(const float* raw, const float* z,
                                  std::uint32_t z_stride, const float* norm_w,
                                  float* out, void* out_q8, __half* out_half,
                                  std::uint32_t n_rows, std::uint32_t v_heads,
                                  float eps, const GdnBatchItem* batch,
                                  std::uint32_t active, void* out_q8_1,
                                  std::uint32_t out_half_stride = 0) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    raw = item.raw;
    z = item.z;
    // `out` is the batch's first output row: the Q8_1 rows sit at the
    // same element offsets.
    if (out_q8_1 != nullptr)
      out_q8_1 = static_cast<Q8_1Block*>(out_q8_1) + (item.out - out) / 32;
    out = item.out;
    n_rows = item.n_tokens * v_heads;
  }
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::size_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= n_rows) {
    return;
  }
  // z rows are [t][v_heads*d] with a caller-side row stride.
  const float* zrow = z + (row / v_heads) * z_stride + (row % v_heads) * d;
  const std::uint32_t per_lane = d / warpSize;
  const float* src = raw + row * d;
  float v[d / 32];
  float ss = 0.0f;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    v[r] = src[r * warpSize + lane];
    ss += v[r] * v[r];
  }
  const float scale = rsqrtf(WaveSum(ss) / static_cast<float>(d) + eps);
  if (out_q8 == nullptr) {
#pragma unroll
    for (std::uint32_t r = 0; r < per_lane; ++r) {
      const std::uint32_t i = r * warpSize + lane;
      const float value = v[r] * scale * norm_w[i] * SigmoidF(zrow[i]);
      if (out_half != nullptr) {
        const auto offset =
            out_half_stride != 0
                ? (row / v_heads) * out_half_stride + (row % v_heads) * d
                : row * d;
        out_half[offset + i] = __float2half_rn(value);
      } else {
        out[row * d + i] = value;
        if (out_q8_1 != nullptr)
          QuantizeQ8_1Lane(value, out_q8_1, row * d + i);
      }
    }
    return;
  }
  const std::size_t tok = row / v_heads;
  const std::size_t head = row % v_heads;
  const std::size_t num_blocks = (static_cast<std::size_t>(v_heads) * d) / 32;
  const std::size_t tl = tok % kQ8ActTileTokens;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    const float n = v[r] * scale * norm_w[i] * SigmoidF(zrow[i]);
    float max_abs = fabsf(n);
    for (int off = 16; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    const float dq = max_abs / 127.0F;
    const float id = (dq != 0.0F) ? (1.0F / dq) : 0.0F;
    const auto q = static_cast<std::int8_t>(roundf(n * id));
    const std::size_t kb = ((head * d) + (r * warpSize)) / 32;
    std::int8_t* tile =
        Q8ActTile(out_q8, num_blocks, tok / kQ8ActTileTokens, kb);
    tile[((lane >> 4u) * 256) + (tl * 16) + (lane & 15u)] = q;
    if (lane == 0) {
      *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                (tl * sizeof(float))) = dq;
    }
  }
}

// Two-row LDS reuse adapted from mikealanni/gufo f450218743bc (MIT).
/// Prefill Gated DeltaNet of one value head per block over convolved rows:
/// the q/k norms and gates, the row-split recurrence and the epilogue in one
/// launch, each value by the expressions the separate kernels used, so the
/// recurrent state and every row still depend only on the rows before them
/// (any split of a prompt into passes gives the same bytes).
///
/// Recurrence: four lanes own the 32-key slices of a row, eight row groups
/// share a wave and each lane carries kGdnRows state rows; eight waves cover
/// the head's 128 rows. A token's q/k slices are read from LDS once per lane
/// and applied to both rows, in the register blocks of GdnDecayAndDot and
/// GdnUpdate. Every row keeps its per-lane summation order and DPP reduction.
///
/// Windows of four tokens pass through LDS slots; loads run two windows
/// ahead (the conv output is far larger than the caches). Every thread issues
/// the same loads per window, so the compiler's in-order wait for a window's
/// registers does not also drain the later windows' loads: waves 0-3 load one
/// token's q and k (lane l: float4 l), whose norms and q.k they reduce at
/// commit; waves 4-7 one token's v rows and z. The finished rows of a window
/// wait in LDS for the epilogue, which waves 0-3 run after even windows and
/// 4-7 after odd ones (wave w takes token w % 4). Each instance writes one
/// GdnOutput layout; kRaw writes the unnormalized rows to `out` and reads no
/// z, so the recurrence need not wait for the Z rows (GdnRawEpilogueKernel
/// finishes them with the same arithmetic).
constexpr int kGdnPrefillWaves = 8;
/// Passes from this many tokens split the recurrence from its epilogue when
/// the Z rows arrive on a side stream (GatedDeltaNet).
constexpr std::uint32_t kGdnRawMinTokens = 2048;

enum class GdnOutput { kF32, kF32Q8_1, kHalf, kQ8, kRaw };

template<GdnOutput kOutput>
__launch_bounds__(kGdnPrefillWaves * 32) __global__
    void GdnPrefillKernel(const float* conv_out, const float* alpha_beta,
                          const float* a, const float* dt, const float* z,
                          std::uint32_t z_stride, const float* norm_w,
                          float* state, float* out, void* out_q8,
                          __half* out_half, void* out_q8_1,
                          std::uint32_t out_half_stride, std::uint32_t n_tokens,
                          std::uint32_t k_heads, std::uint32_t v_heads,
                          float eps, GdnCheckpoint checkpoint) {
  constexpr int kRows = kGdnRows;
  constexpr int kWaves = kGdnPrefillWaves;
  constexpr int d = kGdnDim;
  constexpr int kKeysPerLane = 32;
  constexpr int kVec = kKeysPerLane / 4;
  constexpr int kLanesPerRow = d / kKeysPerLane;
  constexpr int kRowsPerWave = (32 / kLanesPerRow) * kRows;
  constexpr int kW = kGdnWindow;
  constexpr int kAhead = kGdnWindowsAhead;
  constexpr int kPerLane = d / 32;
  static_assert(kRows >= 1 && kRowsPerWave * kWaves == d,
                "the waves cover the head's rows");
  static_assert(2 * kW == kWaves, "one load wave per token for q/k and v");
  static_assert(d == 32 * 4, "one float4 of q, k, v or z per lane and token");
  // kRaw runs beside the side stream's Z projection: raising the wave
  // priority keeps the serial recurrence from queuing behind its WMMA waves.
  if constexpr (kOutput == GdnOutput::kRaw)
    __builtin_amdgcn_s_setprio(3);
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int segment = lane % kLanesPerRow;
  const int row_group = lane / kLanesPerRow;
  const int kh = h % k_heads;
  const int vec0 = segment * kVec;
  const int channels = 2 * k_heads * d + v_heads * d;
  const int last = static_cast<int>(n_tokens) - 1;
  const int n_windows = (static_cast<int>(n_tokens) + kW - 1) / kW;

  // Row rr of this lane.
  const auto row_local = [&](int rr) {
    return wave * kRowsPerWave + rr * (32 / kLanesPerRow) + row_group;
  };

  // q, k and v rows and the three scales per token in two window slots; the
  // raw output rows and z in four (see `window`).
  __shared__ float4 s_qk[2][2][kW][d / 4];
  __shared__ float4 s_v[2][kW][d / 4];
  __shared__ float s_norm[2][kW][3];
  // The decays and betas of two blocks of 32 tokens. One wave computes a
  // block at once: a softplus is a long dependent chain however few of the
  // lanes need it, and every wave would wait for it at each window's barrier.
  constexpr int kGateRows = 32;
  __shared__ float2 s_gate[2 * kGateRows];
  __shared__ __attribute__((aligned(16))) float s_o[4][kW][d];
  __shared__ float4 s_z[4][kW][d / 4];

  // The lane's state rows, and where a state of the head keeps them.
  GdnKeys s[kRows][2];
  const auto state_row = [&](float* base, int rr) {
    return reinterpret_cast<float4*>(
               base + (static_cast<std::size_t>(h) * d + row_local(rr)) * d) +
           vec0;
  };
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    GdnLoadKeys(state_row(state, rr), 1, s[rr][0]);
    GdnLoadKeys(state_row(state, rr) + 4, 1, s[rr][1]);
  }
  const auto store_state = [&](float* base) {
#pragma unroll
    for (int rr = 0; rr < kRows; ++rr) {
      GdnStoreKeys(s[rr][0], state_row(base, rr));
      GdnStoreKeys(s[rr][1], state_row(base, rr) + 4);
    }
  };

  const bool qk_wave = wave < kW;
  const int load_token = wave % kW;
  // q or v, then k or z: float4 `lane` of the token's rows.
  const float* src0 =
      conv_out + (qk_wave ? kh : 2 * k_heads + h) * d + lane * 4;
  const float* src1 = qk_wave ? src0 + k_heads * d : z + h * d + lane * 4;
  const std::size_t stride1 = qk_wave ? channels : z_stride;
  const float a_h = a[h];
  const float dt_h = dt[h];
  // A token's 32 q/k float4 are stored [i][segment] so the four segments of
  // a row's lanes read adjacent 16-byte chunks.
  const int qk_slot = ((lane % kVec) * kLanesPerRow) + (lane / kVec);

  struct Window {
    float4 x0;
    float4 x1;
  };
  Window r0;
  Window r1;
  // Past the last token the rows are clamped to it and never used.
  const auto load_window = [&](int w, Window& r) {
    const auto t = static_cast<std::size_t>(min((w * kW) + load_token, last));
    r.x0 = *reinterpret_cast<const float4*>(src0 + t * channels);
    if (kOutput != GdnOutput::kRaw || qk_wave)
      r.x1 = *reinterpret_cast<const float4*>(src1 + t * stride1);
  };
  const auto commit_window = [&](const Window& r, int w) {
    const int lds = w & 1;
    if (qk_wave) {
      const float4 q4 = r.x0;
      const float4 k4 = r.x1;
      s_qk[lds][0][load_token][qk_slot] = q4;
      s_qk[lds][1][load_token][qk_slot] = k4;
      // The products and sums of the former standalone norm kernel, spelled
      // out: inlined here, fast-math reassociated them (and added eps before
      // the last butterfly step).
      const auto dot4 = [](float4 x, float4 y) {
        return Materialize(__builtin_fmaf(
            x.w, y.w,
            __builtin_fmaf(x.z, y.z, __builtin_fmaf(x.y, y.y, x.x * y.x))));
      };
      float qs = dot4(q4, q4);
      float ks = dot4(k4, k4);
      float kq = dot4(k4, q4);
#pragma unroll
      for (unsigned offset = 16; offset > 0; offset >>= 1) {
        qs = Materialize(qs + XorLane(qs, offset));
        ks = Materialize(ks + XorLane(ks, offset));
        kq = Materialize(kq + XorLane(kq, offset));
      }
      if (lane == 0) {
        s_norm[lds][load_token][0] = rsqrtf(ks + eps);
        s_norm[lds][load_token][1] =
            rsqrtf(qs + eps) * rsqrtf(static_cast<float>(d));
        s_norm[lds][load_token][2] = kq;
      }
    } else {
      s_v[lds][load_token][lane] = r.x0;
      if constexpr (kOutput != GdnOutput::kRaw)
        s_z[w & 3][load_token][lane] = r.x1;
    }
  };
  // Alpha and beta of the lane's token in the next 32, loaded that far ahead.
  const bool gate_wave = wave == kWaves - 1;
  float2 gate_row = make_float2(0.0F, 0.0F);
  const auto load_gates = [&](int block) {
    const float* src =
        alpha_beta +
        static_cast<std::size_t>(min(block * kGateRows + lane, last)) * 2 *
            v_heads +
        h;
    gate_row = make_float2(src[0], src[v_heads]);
  };
  const auto commit_gates = [&](int block) {
    // Opaque here, or every wave computes the gates.
    float2 row = gate_row;
    asm volatile("" : "+v"(row.x), "+v"(row.y));
    s_gate[(block & 1) * kGateRows + lane] =
        make_float2(__expf(a_h * SoftplusF(row.x + dt_h)), SigmoidF(row.y));
  };

  const int epilogue_group = wave / kW;
  float nw[kPerLane];
#pragma unroll
  for (int r = 0; r < kPerLane; ++r) {
    nw[r] = norm_w[r * 32 + lane];
  }
  const auto epilogue = [&](int w) {
    const int slot = w & 3;
    const int t = (w * kW) + load_token;
    if (t >= static_cast<int>(n_tokens)) {
      return;
    }
    if constexpr (kOutput == GdnOutput::kRaw) {
      reinterpret_cast<float4*>(
          out + ((static_cast<std::size_t>(t) * v_heads) + h) * d)[lane] =
          reinterpret_cast<const float4*>(s_o[slot][load_token])[lane];
      return;
    }
    const auto* zrow = reinterpret_cast<const float*>(s_z[slot][load_token]);
    float v[kPerLane];
    float zv[kPerLane];
#pragma unroll
    for (int r = 0; r < kPerLane; ++r) {
      v[r] = s_o[slot][load_token][r * 32 + lane];
      zv[r] = zrow[r * 32 + lane];
    }
    GdnEpilogueRow(
        v, zv, nw, (static_cast<std::size_t>(t) * v_heads) + h, lane, v_heads,
        eps, out, kOutput == GdnOutput::kQ8 ? out_q8 : nullptr,
        kOutput == GdnOutput::kHalf ? out_half : nullptr,
        kOutput == GdnOutput::kF32Q8_1 ? out_q8_1 : nullptr, out_half_stride);
  };
  // Only LDS needs ordering at the window barriers; a full __syncthreads
  // would also drain the loads still in flight for later windows.
  const auto lds_barrier = [] {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
  };

  std::uint32_t next_checkpoint = NextCheckpoint(checkpoint, 0);
  load_window(0, r0);
  load_window(1, r1);
  commit_window(r0, 0);
  if (gate_wave) {
    load_gates(0);
    commit_gates(0);
    load_gates(1);
  }
  lds_barrier();
  // A token's operands load while the token before it still computes, each
  // block of registers as soon as its last use has passed.
  GdnKeys kv[2];
  GdnKeys qv[2];
  float norm[3];
  float2 gates;
  float v[kRows];
  const auto fetch_keys = [&](int t, int which, int half, GdnKeys& keys) {
    GdnLoadKeys(
        &s_qk[(t / kW) & 1][which][t % kW][(half * 4 * kLanesPerRow) + segment],
        kLanesPerRow, keys);
  };
  const auto fetch_token = [&](int t) {
    const int lds = (t / kW) & 1;
#pragma unroll
    for (int i = 0; i < 3; ++i)
      norm[i] = s_norm[lds][t % kW][i];
    gates = s_gate[t % (2 * kGateRows)];
#pragma unroll
    for (int rr = 0; rr < kRows; ++rr)
      v[rr] = reinterpret_cast<const float*>(s_v[lds][t % kW])[row_local(rr)];
  };
  const auto step = [&](int t) {
    if (t >= static_cast<int>(n_tokens))
      return;
    float u[kRows];
    float p[kRows];
    // Wave-uniform, so an SGPR operand.
    const float decay = __builtin_bit_cast(
        float,
        __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, gates.x)));
    GdnDecayAndDot<0>(s, kv[0], qv[0], decay, u, p);
    fetch_keys(t + 1, 0, 0, qv[0]);
    GdnDecayAndDot<1>(s, kv[1], qv[1], decay, u, p);
    fetch_keys(t + 1, 0, 1, qv[1]);
    const float inv_k = norm[0];
    const float q_scale = norm[1];
    const float kq = norm[2];
    const float beta = gates.y;
    float update[kRows];
    float o[kRows];
#pragma unroll
    for (int rr = 0; rr < kRows; ++rr) {
      GdnRowReduce(u[rr], p[rr]);
      // (v - u * inv_k) * beta with the product fused into the subtract.
      float delta = __builtin_fmaf(-u[rr], inv_k, v[rr]) * beta;
      // Keeps fast-math from folding beta * inv_k across the two products.
      asm volatile("" : "+v"(delta));
      update[rr] = delta * inv_k;
      o[rr] = __builtin_fmaf(kq, update[rr], p[rr]) * q_scale;
    }
    fetch_token(t + 1);
    GdnUpdate<0>(s, kv[0], update);
    fetch_keys(t + 1, 1, 0, kv[0]);
    GdnUpdate<1>(s, kv[1], update);
    fetch_keys(t + 1, 1, 1, kv[1]);
    // The row's four lanes hold the same reduced value and store it together.
#pragma unroll
    for (int rr = 0; rr < kRows; ++rr)
      s_o[(t / kW) & 3][t % kW][row_local(rr)] = o[rr];
    const auto done = static_cast<std::uint32_t>(t + 1);
    if (done == next_checkpoint) [[unlikely]] {
      store_state(CheckpointState(checkpoint, done));
      next_checkpoint = NextCheckpoint(checkpoint, done);
    }
  };
  // `cur` held window w (committed already) and takes window w + 2; `next`
  // holds window w + 1, committed before this window's last token, which
  // fetches its first one. The slot it takes was last read by the previous
  // window's last fetch, before that window's barrier. A window's rows are
  // complete at the next window's barrier; its epilogue then reads them and its
  // z, two of the four slots ahead of the writers.
  const auto window = [&](int w, Window& cur, const Window& next) {
    if (w >= n_windows)
      return;
    load_window(w + kAhead, cur);
#pragma unroll 1
    for (int tl = 0; tl < kW; ++tl) {
      if (tl == kW - 1) {
        if (w + 1 < n_windows)
          commit_window(next, w + 1);
        if (gate_wave && (w + 1) % (kGateRows / kW) == 0 && w + 1 < n_windows) {
          const int block = (w + 1) / (kGateRows / kW);
          commit_gates(block);
          load_gates(block + 1);
        }
        lds_barrier();
        if (w > 0 && epilogue_group == ((w - 1) & 1))
          epilogue(w - 1);
      }
      step(w * kW + tl);
    }
  };
  fetch_token(0);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    fetch_keys(0, 0, half, qv[half]);
    fetch_keys(0, 1, half, kv[half]);
  }
  for (int w = 0; w < n_windows; w += kAhead) {
    window(w, r0, r1);
    window(w + 1, r1, r0);
  }
  lds_barrier();
  if (epilogue_group == ((n_windows - 1) & 1))
    epilogue(n_windows - 1);
  store_state(state);
}

/// Finishes the rows GdnPrefillKernel<kRaw> wrote: one wave per (token,
/// head) row, the per-head RMSNorm and sigmoid gate by GdnEpilogueRow, so
/// every output byte equals the fused kernel's.
template<GdnOutput kOutput>
__launch_bounds__(256) __global__
    void GdnRawEpilogueKernel(const float* raw, const float* z,
                              std::uint32_t z_stride, const float* norm_w,
                              float* out, void* out_q8, __half* out_half,
                              void* out_q8_1, std::uint32_t out_half_stride,
                              std::uint32_t n_rows, std::uint32_t v_heads,
                              float eps) {
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t kPerLane = d / 32;
  const std::uint32_t lane = threadIdx.x % 32;
  const std::size_t row =
      (static_cast<std::size_t>(blockIdx.x) * 8) + (threadIdx.x / 32);
  if (row >= n_rows)
    return;
  const float* src = raw + row * d + lane;
  const float* zrow =
      z + (row / v_heads) * z_stride + (row % v_heads) * d + lane;
  float v[kPerLane];
  float zv[kPerLane];
  float nw[kPerLane];
#pragma unroll
  for (std::uint32_t r = 0; r < kPerLane; ++r) {
    v[r] = src[r * 32];
    zv[r] = zrow[r * 32];
    nw[r] = norm_w[r * 32 + lane];
  }
  GdnEpilogueRow(v, zv, nw, row, lane, v_heads, eps, out,
                 kOutput == GdnOutput::kQ8 ? out_q8 : nullptr,
                 kOutput == GdnOutput::kHalf ? out_half : nullptr,
                 kOutput == GdnOutput::kF32Q8_1 ? out_q8_1 : nullptr,
                 out_half_stride);
}

/// Row j of the rolling state after token t is row (t + 1 + j) of the
/// concatenation [history ; rows], for any history depth `hist`.
__global__ void RollingSnapshotKernel(
    const float* rows, std::uint32_t row_stride, const float* history,
    RollbackRows snapshots, std::uint32_t n_tokens, std::uint32_t channels,
    std::uint32_t hist) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t per_token = static_cast<std::size_t>(hist) * channels;
  if (idx >= per_token * n_tokens) {
    return;
  }
  const std::uint32_t t = idx / per_token;
  const std::uint32_t j = (idx % per_token) / channels;
  const std::uint32_t c = idx % channels;
  const std::uint32_t src = t + 1 + j;
  snapshots.rows[t][idx % per_token] =
      src < hist ? history[static_cast<std::size_t>(src) * channels + c]
                 : rows[static_cast<std::size_t>(src - hist) * row_stride + c];
}

/// Causal conv over the chunk with the rolling state, SiLU applied.
__global__ void SsmConvKernel(const float* qkv, std::uint32_t qkv_stride,
                              const float* w, const float* conv_state,
                              float* out, std::uint32_t n_tokens,
                              std::uint32_t channels, std::uint32_t kernel) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tokens) * channels) {
    return;
  }
  const std::uint32_t t = idx / channels;
  const std::uint32_t c = idx % channels;
  float acc = 0.0f;
  for (std::uint32_t k = 0; k < kernel; ++k) {
    const std::int32_t src_t = static_cast<std::int32_t>(t) -
                               static_cast<std::int32_t>(kernel - 1 - k);
    const float v =
        src_t >= 0 ? qkv[static_cast<std::size_t>(src_t) * qkv_stride + c]
                   : conv_state[static_cast<std::size_t>(kernel - 1 + src_t) *
                                    channels +
                                c];
    acc += w[static_cast<std::size_t>(c) * kernel + k] * v;
  }
  out[idx] = SiluF(acc);
}

constexpr std::uint32_t kSsmConvTokensPerThread = 8;

template<bool kSaveHistory, bool kBatch>
__global__ void SsmConv4Kernel(const float* qkv, std::uint32_t qkv_stride,
                               const float* w, float* conv_state, float* out,
                               std::uint32_t n_tokens, std::uint32_t channels,
                               RollbackRows snapshots,
                               const GdnBatchItem* batch,
                               std::uint32_t active) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    qkv = item.qkv;
    conv_state = item.conv_state;
    out = item.conv_scratch;
    n_tokens = item.n_tokens;
  }
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  // A chained rollback's kept history; each channel reads its own before
  // this pass overwrites the snapshot rows.
  const float* history = conv_state;
  if constexpr (kBatch) {
    if (batch[blockIdx.z].conv_history != nullptr)
      history = batch[blockIdx.z].conv_history;
  }
  const std::uint32_t t0 = blockIdx.y * kSsmConvTokensPerThread;
  const float4 taps = *reinterpret_cast<const float4*>(w + c * kSsmConvTaps);
  // window[i] holds token t0 - 3 + i.
  float window[kSsmConvTaps - 1];
#pragma unroll
  for (std::uint32_t i = 0; i < kSsmConvTaps - 1; ++i) {
    const std::int32_t src_t =
        static_cast<std::int32_t>(t0) - 3 + static_cast<std::int32_t>(i);
    window[i] =
        src_t >= 0
            ? qkv[static_cast<std::size_t>(src_t) * qkv_stride + c]
            : history[static_cast<std::size_t>(kSsmConvTaps - 1 + src_t) *
                          channels +
                      c];
  }
#pragma unroll
  for (std::uint32_t i = 0; i < kSsmConvTokensPerThread; ++i) {
    const std::uint32_t t = t0 + i;
    if (t >= n_tokens) {
      break;
    }
    const float v = qkv[static_cast<std::size_t>(t) * qkv_stride + c];
    out[static_cast<std::size_t>(t) * channels + c] =
        SsmConv4Value(taps, window[0], window[1], window[2], v);
    window[0] = window[1];
    window[1] = window[2];
    window[2] = v;
    if constexpr (kSaveHistory) {
      if ((kBatch ? batch[blockIdx.z].conv_snapshots.rows[0]
                  : snapshots.rows[0]) != nullptr &&
          t + 1 < n_tokens) {
        float* snapshot = kBatch ? batch[blockIdx.z].conv_snapshots.rows[t]
                                 : snapshots.rows[t];
#pragma unroll
        for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
          snapshot[std::size_t{j} * channels + c] = window[j];
      }
    }
  }
  if constexpr (kSaveHistory) {
    // Only one token tile may update history: each channel then has one
    // owner, which has already consumed all three original history values.
#pragma unroll
    for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
      conv_state[std::size_t{j} * channels + c] = window[j];
  }
}

__global__ void CopyKernel(const float* src, float* dst, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    dst[i] = src[i];
  }
}

}  // namespace

/// Most value heads whose decays and betas GdnDecodeFusedKernel stages.
constexpr std::uint32_t kGdnFusedMaxHeads = 64;

/// Counters of GdnDecodeFusedKernel, zero between launches.
struct GdnFusedState {
  unsigned done[3];  ///< convolution, norm and recurrence/Z blocks finished
  unsigned exited;   ///< epilogue blocks finished
  unsigned ab_done;  ///< alpha/beta projection blocks finished
  /// Decay and beta [t][2][head]. The projection produces these once per
  /// head. Without a projection the recurrence stages only rollback gates.
  float gates[8 * 2 * kGdnFusedMaxHeads];
};

// One wave per deferred row, with the same K8 integer products, rounded
// weight-scale product, activation FMA and descending tree as mul_mat_vec_q8.
// A Q8_0 block is 34 bytes, so its codes need not be int-aligned.
template<unsigned tokens>
__device__ __forceinline__ void GdnProjectZ(GdnZTail tail, unsigned block) {
  constexpr unsigned blocks = GdnZTail::kCols / 32;
  const unsigned lane = threadIdx.x % 32;
  const unsigned row = block * (kThreads / 32) + threadIdx.x / 32;
  const unsigned offset = (lane % 4) * 8;
  const auto* weights = static_cast<const Q8_0Block*>(tail.weights);
  const auto* input = static_cast<const Q8_1Block*>(tail.input);
  float sum[tokens] = {};
#pragma unroll 1
  for (unsigned i = lane / 4; i < blocks; i += 8) {
    const auto& w = weights[row * blocks + i];
    const float scale = __half2float(w.d);
    int2 codes;
    __builtin_memcpy(&codes, w.qs + offset, sizeof(codes));
#pragma unroll
    for (unsigned t = 0; t < tokens; ++t) {
      const auto& x = input[t * blocks + i];
      int2 values;
      __builtin_memcpy(&values, x.qs + offset, sizeof(values));
      int dot =
          __builtin_amdgcn_sudot4(true, codes.x, true, values.x, 0, false);
      dot = __builtin_amdgcn_sudot4(true, codes.y, true, values.y, dot, false);
      sum[t] = __fmaf_rn(__fmul_rn(scale, static_cast<float>(dot)),
                         __low2float(x.ds), sum[t]);
    }
  }
#pragma unroll
  for (unsigned t = 0; t < tokens; ++t) {
    const float value = WaveSum(sum[t]);
    if (lane == 0)
      tail.out[t * GdnZTail::kRows + row] = value;
  }
}

/// A decode pass's Gated DeltaNet (one to eight rows, with or without
/// rollback rows) in one launch: SsmConv4Kernel<true, false>, GdnPrepKernel,
/// GdnKernel and GdnEpilogueKernel as consecutive block ranges of the grid,
/// each range waiting for the one before it. Four dependent launches cost
/// three ~1.9 us gaps and three kernel start-ups per layer; here the
/// recurrence blocks also read their state rows while the convolution and
/// the norms run. Blocks are dispatched in index order, so a waiting range
/// never holds wave slots a range it waits for still needs. Every value
/// keeps its kernel's lane mapping, products, FMA operands and reductions
/// (the recurrence maps two of GdnKernel's 128-thread blocks to one block).
/// With `ab_tokens` rows, the launch starts with SmallGemmKernel's whole-pass
/// rows of the alpha/beta projection (eight per block), which the recurrence
/// waits for as well. With a pending rollback (GdnPending), the convolution
/// and recurrence blocks start from the kept rows' history and state, which
/// they rebuild from the rollback rows, so the rollback rows' shared keys,
/// decays and betas are stored by the epilogue blocks, after every
/// recurrence block has read them; each block's own error and state rows
/// are read before it overwrites them. With a chained state (GdnChainWords)
/// the recurrence blocks rebuild it from the ring instead, store their rows'
/// keys, decays, betas and errors in the next ring slots and store no state
/// rows unless the host flushes the chain. kBatch: grid row y runs request
/// `items[y]` (GatedDeltaNetBatch's kernels, with its own counters `st + y`);
/// the block ranges are sized for `n_tokens`, the widest request.
template<WeightType ab_type, unsigned ab_tokens, bool kBatch = false>
__launch_bounds__(kThreads) __global__ void GdnDecodeFusedKernel(
    const void* ab_w, const float* ab_x, std::uint32_t ab_k, float* ab_out,
    const float* qkv, std::uint32_t qkv_stride, const float* z,
    std::uint32_t z_stride, const float* alpha_beta, const float* conv_w,
    const float* a, const float* dt, const float* norm_w, float* conv_state,
    float* conv_out, float* qn, float* kn, float* raw, float* state, float* out,
    void* out_q8_1, RollbackRows state_snapshots, RollbackRows conv_snapshots,
    std::uint32_t n_tokens, std::uint32_t k_heads, std::uint32_t v_heads,
    float eps, GdnFusedState* st, GdnPending pending, const GdnBatchItem* items,
    std::uint32_t active, const float* out_base, GdnZTail tail) {
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t kWaves = kThreads / 32;
  // Uniform per launch: the host writes it before the pass.
  const std::uint32_t keep = pending.keep != nullptr ? *pending.keep : 0;
  constexpr std::uint32_t kGdnBlocksPerHead = d * kGdnLanes / kThreads;
  const std::uint32_t channels = 2 * k_heads * d + v_heads * d;
  const std::uint32_t conv_blocks = channels / kThreads;
  const std::uint32_t prep_blocks = (n_tokens * k_heads + kWaves - 1) / kWaves;
  const std::uint32_t gdn_blocks = v_heads * kGdnBlocksPerHead;
  const std::uint32_t epilogue_blocks =
      (n_tokens * v_heads + kWaves - 1) / kWaves;
  std::uint32_t block = blockIdx.x;
  const std::uint32_t ab_blocks =
      ab_tokens != 0 ? (2 * v_heads + kWaves - 1) / kWaves : 0;
  // A batched request's rows and buffers (the ranges above stay sized for
  // the widest request); its chained rollback keeps its history apart.
  const float* conv_history = nullptr;
  if constexpr (kBatch) {
    static_assert(ab_tokens == 0);
    if ((active & (1U << blockIdx.y)) == 0)
      return;
    const GdnBatchItem& item = items[blockIdx.y];
    qkv = item.qkv;
    z = item.z;
    alpha_beta = item.alpha_beta;
    conv_state = item.conv_state;
    conv_out = item.conv_scratch;
    qn = item.qn;
    kn = item.kn;
    raw = item.raw;
    state = item.state;
    if (out_q8_1 != nullptr)
      out_q8_1 = static_cast<Q8_1Block*>(out_q8_1) + (item.out - out_base) / 32;
    out = item.out;
    state_snapshots = item.state_snapshots;
    conv_snapshots = item.conv_snapshots;
    n_tokens = item.n_tokens;
    conv_history =
        item.conv_history != nullptr ? item.conv_history : item.conv_state;
    pending.ring = item.ring;
    pending.chain = &item.chain;
    st += blockIdx.y;
  }

  if constexpr (ab_tokens != 0) {
    if (block < ab_blocks) {
      const std::uint32_t row = block * kWaves + threadIdx.x / warpSize;
      if (row < 2 * v_heads) {
        SmallGemmRow<ab_type, ab_tokens, true>(
            ab_w, ab_x, ab_out, 2 * v_heads, ab_k, row, threadIdx.x % warpSize);
      }
      // This block owns kWaves projection rows across all tokens. Publish
      // their gates with the raw projection, before the recurrence fans out
      // over the value columns. Keep the FP32 store/load boundary.
      __syncthreads();
      const unsigned col = block * kWaves + threadIdx.x % kWaves;
      const unsigned t = threadIdx.x / kWaves;
      if (t < ab_tokens && col < 2 * v_heads) {
        const bool beta = col >= v_heads;
        const unsigned h = beta ? col - v_heads : col;
        const float x = ab_out[t * 2 * v_heads + col];
        st->gates[(2 * t + beta) * kGdnFusedMaxHeads + h] =
            beta ? SigmoidF(x) : __expf(a[h] * SoftplusF(x + dt[h]));
      }
      FusedDone(&st->ab_done);
      return;
    }
    block -= ab_blocks;
  }

  if (block < conv_blocks) {
    // SsmConv4Kernel<true, false>, token tile 0.
    const std::uint32_t c = block * kThreads + threadIdx.x;
    const float4 taps =
        *reinterpret_cast<const float4*>(conv_w + c * kSsmConvTaps);
    const float* history = conv_history;
    if constexpr (!kBatch) {
      const std::uint32_t conv_keep = keep != 0 ? keep
                                      : pending.chain != nullptr
                                          ? pending.chain->conv
                                          : 0;
      history =
          conv_keep != 0 ? pending.conv_rows->rows[conv_keep - 1] : conv_state;
    }
    float window[kSsmConvTaps - 1];
#pragma unroll
    for (std::uint32_t i = 0; i < kSsmConvTaps - 1; ++i) {
      window[i] = history[static_cast<std::size_t>(i) * channels + c];
    }
#pragma unroll
    for (std::uint32_t t = 0; t < kSsmConvTokensPerThread; ++t) {
      if (t >= n_tokens) {
        break;
      }
      const float v = qkv[static_cast<std::size_t>(t) * qkv_stride + c];
      conv_out[static_cast<std::size_t>(t) * channels + c] =
          SsmConv4Value(taps, window[0], window[1], window[2], v);
      window[0] = window[1];
      window[1] = window[2];
      window[2] = v;
      if (conv_snapshots.rows[0] != nullptr && t + 1 < n_tokens) {
        float* snapshot = conv_snapshots.rows[t];
#pragma unroll
        for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
          snapshot[std::size_t{j} * channels + c] = window[j];
      }
    }
#pragma unroll
    for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
      conv_state[std::size_t{j} * channels + c] = window[j];
    FusedDone(&st->done[0]);
    return;
  }
  block -= conv_blocks;

  if (block < prep_blocks) {
    // GdnPrepKernel<false>.
    FusedWait(&st->done[0], conv_blocks);
    const std::uint32_t lane = threadIdx.x % warpSize;
    const std::uint32_t row = block * kWaves + threadIdx.x / warpSize;
    if (row < n_tokens * k_heads) {
      const std::uint32_t t = row / k_heads;
      const std::uint32_t kh = row % k_heads;
      const float* conv = conv_out + static_cast<std::size_t>(t) * channels;
      const std::uint32_t per_lane = d / warpSize;
      float qv[d / 32];
      float kv[d / 32];
      float qs = 0.0f;
      float ks = 0.0f;
#pragma unroll
      for (std::uint32_t r = 0; r < per_lane; ++r) {
        const std::uint32_t i = r * warpSize + lane;
        qv[r] = conv[kh * d + i];
        kv[r] = conv[k_heads * d + kh * d + i];
        qs += qv[r] * qv[r];
        ks += kv[r] * kv[r];
      }
      qs = rsqrtf(WaveSum(qs) + eps);
      ks = rsqrtf(WaveSum(ks) + eps);
      float* q_out = qn + static_cast<std::size_t>(row) * d;
      float* k_out = kn + static_cast<std::size_t>(row) * d;
#pragma unroll
      for (std::uint32_t r = 0; r < per_lane; ++r) {
        const std::uint32_t i = r * warpSize + lane;
        q_out[i] = qv[r] * qs;
        k_out[i] = kv[r] * ks;
      }
    }
    FusedDone(&st->done[1]);
    return;
  }
  block -= prep_blocks;

  if (block < gdn_blocks) {
    // GdnKernel<false> without in-pass checkpoints.
    constexpr std::uint32_t slice = d / kGdnLanes;
    const std::uint32_t h = block / kGdnBlocksPerHead;
    const std::uint32_t kh = h % k_heads;
    const std::uint32_t j =
        (block % kGdnBlocksPerHead) * (kThreads / kGdnLanes) +
        threadIdx.x / kGdnLanes;
    const std::uint32_t lane = threadIdx.x % kGdnLanes;
    const std::uint32_t i0 = lane * slice;
    const float a_h = a[h];
    const float dt_h = dt[h];
    float* S = state + static_cast<std::size_t>(h) * d * d + j * d + i0;
    float row[slice];
    if (keep != 0) {
      // RestoreGdnState of the pending rollback, element by element.
      const float* base = pending.state_rows->rows[0] +
                          static_cast<std::size_t>(h) * d * d + j * d + i0;
#pragma unroll
      for (std::uint32_t i = 0; i < slice; ++i)
        row[i] = base[i];
      for (std::uint32_t t = 1; t < keep; ++t) {
        const float* update = pending.state_rows->rows[t];
        const float decay = update[k_heads * d + h];
        const float beta = update[k_heads * d + v_heads + h];
        const float error = update[k_heads * d + 2 * v_heads + h * d + j];
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i) {
          const float key = update[kh * d + i0 + i];
          const float correction = __fmul_rn(error, key);
          row[i] = i + 1 == slice
                       ? GdnLastUpdate(row[i], decay, error, key, beta)
                       : __fmaf_rn(beta, correction, __fmul_rn(row[i], decay));
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t i = 0; i < slice; ++i) {
        row[i] = S[i];
      }
    }
    // A chained state: replay its update rows the same way, and store the
    // result when the host flushes the chain. This pass's own rows go to the
    // slots after the chain's, flushed or not.
    std::uint32_t chain_slot = 0;
    if (pending.ring != nullptr) {
      const GdnChainWords chain = *pending.chain;
      const std::size_t row_floats =
          std::size_t{k_heads} * d + v_heads * (d + 2);
      for (std::uint32_t t = 0; t < chain.rows; ++t) {
        const float* update =
            pending.ring + (chain.start + t) % kGdnChainSlots * row_floats;
        const float decay = update[k_heads * d + h];
        const float beta = update[k_heads * d + v_heads + h];
        const float error = update[k_heads * d + 2 * v_heads + h * d + j];
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i) {
          const float key = update[kh * d + i0 + i];
          const float correction = __fmul_rn(error, key);
          row[i] = i + 1 == slice
                       ? GdnLastUpdate(row[i], decay, error, key, beta)
                       : __fmaf_rn(beta, correction, __fmul_rn(row[i], decay));
        }
      }
      if (chain.flush != 0) {
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          __builtin_nontemporal_store(row[i], S + i);
      }
      chain_slot = chain.start + chain.rows;
    }
    FusedWait(&st->done[1], prep_blocks);
    // The gates are uniform per block: a per-lane index keeps their loads
    // off the scalar path, which need not see this launch's writes.
    std::uint32_t ab_lane = 0;
    if constexpr (ab_tokens != 0) {
      FusedWait(&st->ab_done, ab_blocks);
      asm volatile("" : "+v"(ab_lane));
    }
    const float q_scale = rsqrtf(static_cast<float>(d));
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
      const float* q =
          qn + (static_cast<std::size_t>(t) * k_heads + kh) * d + i0;
      const float* k =
          kn + (static_cast<std::size_t>(t) * k_heads + kh) * d + i0;
      const float vv = conv_out[static_cast<std::size_t>(t) * channels +
                                2 * k_heads * d + h * d + j];
      float decay;
      float b;
      if constexpr (ab_tokens != 0) {
        decay = st->gates[(2 * t) * kGdnFusedMaxHeads + h + ab_lane];
        b = st->gates[(2 * t + 1) * kGdnFusedMaxHeads + h + ab_lane];
      } else {
        const float alpha = alpha_beta[t * 2 * v_heads + h];
        const float beta = alpha_beta[t * 2 * v_heads + v_heads + h];
        decay = __expf(a_h * SoftplusF(alpha + dt_h));
        b = SigmoidF(beta);
      }
      float kr[slice];
      float u = 0.0f;
      const float last = row[slice - 1];
#pragma unroll
      for (std::uint32_t i = 0; i < slice; ++i) {
        kr[i] = k[i];
        row[i] *= decay;
        u += row[i] * kr[i];
      }
#pragma unroll
      for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1) {
        u += XorLane(u, off);
      }
      const float error = vv - u;
      float acc = 0.0f;
#pragma unroll
      for (std::uint32_t i = 0; i < slice; ++i) {
        const float correction = __fmul_rn(error, kr[i]);
        row[i] = i + 1 == slice ? GdnLastUpdate(last, decay, error, kr[i], b)
                                : __fmaf_rn(b, correction, row[i]);
        acc += row[i] * q[i];
      }
#pragma unroll
      for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1) {
        acc += XorLane(acc, off);
      }
      if (lane == 0) {
        raw[static_cast<std::size_t>(t) * v_heads * d + h * d + j] =
            acc * q_scale;
      }
      if (pending.ring != nullptr) {
        // GdnKernel's rollback row layout, in the next ring slot.
        float* update =
            pending.ring + (chain_slot + t) % kGdnChainSlots *
                               (std::size_t{k_heads} * d + v_heads * (d + 2));
        if (j == 0 && h < k_heads) {
#pragma unroll
          for (std::uint32_t i = 0; i < slice; ++i)
            update[h * d + i0 + i] = kr[i];
        }
        if (lane == 0) {
          if (j == 0) {
            update[k_heads * d + h] = decay;
            update[k_heads * d + v_heads + h] = b;
          }
          update[k_heads * d + 2 * v_heads + h * d + j] = error;
        }
      } else if (state_snapshots.rows[0] != nullptr && t + 1 < n_tokens) {
        float* snap = state_snapshots.rows[t];
        if (t == 0) {
          snap += static_cast<std::size_t>(h) * d * d + j * d + i0;
#pragma unroll
          for (std::uint32_t i = 0; i < slice; ++i)
            __builtin_nontemporal_store(row[i], snap + i);
        } else {
          // Keys, decays and betas follow in the epilogue blocks.
          if (lane == 0) {
            if (ab_tokens == 0 && j == 0) {
              st->gates[(t * 2) * kGdnFusedMaxHeads + h] = decay;
              st->gates[(t * 2 + 1) * kGdnFusedMaxHeads + h] = b;
            }
            snap[k_heads * d + 2 * v_heads + h * d + j] = error;
          }
        }
      }
    }
    // The epilogue reads only the raw rows: publish them first, so it runs
    // while this block's state rows drain to memory.
    FusedDone(&st->done[2]);
    if (pending.ring == nullptr) {
#pragma unroll
      for (std::uint32_t i = 0; i < slice; ++i) {
        __builtin_nontemporal_store(row[i], S + i);
      }
    }
    return;
  }
  block -= gdn_blocks;

  // Both independent ranges publish to the same epilogue fence. Neither
  // the convolution nor the recurrence consumes any of these gate rows.
  constexpr bool can_split = ab_tokens >= 2 && ab_type == WeightType::kF16;
  const unsigned z_blocks =
      can_split && tail.weights ? GdnZTail::kRows / kWaves : 0;
  if constexpr (can_split) {
    if (block < z_blocks) {
      GdnProjectZ<ab_tokens>(tail, block);
      FusedDone(&st->done[2]);
      return;
    }
    block -= z_blocks;
  }

  // GdnEpilogueKernel<false>, F32 rows (and their Q8_1 rows).
  FusedWait(&st->done[2], gdn_blocks + z_blocks);
  // The rollback rows' keys (the normalized keys of each row), decays and
  // betas, which every recurrence block has finished reading.
  if (pending.ring == nullptr && state_snapshots.rows[0] != nullptr &&
      n_tokens > 2) {
    const std::uint32_t row_floats = k_heads * d + 2 * v_heads;
    for (std::uint32_t at = block * kThreads + threadIdx.x;
         at < (n_tokens - 2) * row_floats; at += epilogue_blocks * kThreads) {
      const std::uint32_t t = 1 + at / row_floats;
      const std::uint32_t e = at % row_floats;
      const std::uint32_t g = e - k_heads * d;
      state_snapshots.rows[t][e] =
          e < k_heads * d
              ? kn[static_cast<std::size_t>(t) * k_heads * d + e]
              : st->gates[(t * 2 + g / v_heads) * kGdnFusedMaxHeads +
                          g % v_heads];
    }
  }
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::size_t row = block * kWaves + threadIdx.x / warpSize;
  if (row < n_tokens * v_heads) {
    const unsigned col = (row % v_heads) * d;
    const unsigned first = v_heads * d - GdnZTail::kRows;
    const float* zrow =
        z_blocks && col >= first
            ? tail.out + (row / v_heads) * GdnZTail::kRows + (col - first)
            : z + (row / v_heads) * z_stride + col;
    const float* src = raw + row * d;
    float v[d / 32];
    float zv[d / 32];
    float nw[d / 32];
#pragma unroll
    for (std::uint32_t r = 0; r < d / 32; ++r) {
      v[r] = src[r * warpSize + lane];
      zv[r] = zrow[r * warpSize + lane];
      nw[r] = norm_w[r * warpSize + lane];
    }
    GdnEpilogueRow(v, zv, nw, row, lane, v_heads, eps, out, nullptr, nullptr,
                   out_q8_1, 0);
  }
  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == epilogue_blocks - 1) {
    FusedClear(&st->done[0]);
    FusedClear(&st->done[1]);
    FusedClear(&st->done[2]);
    FusedClear(&st->exited);
    FusedClear(&st->ab_done);
  }
}

std::size_t GdnFusedStateBytes() {
  return sizeof(GdnFusedState);
}

void PleGate(const float* key_n, const float* query_n, const float* value,
             float* gated, std::uint32_t n_tokens, std::uint32_t hidden,
             std::uint32_t streams, hipStream_t stream) {
  hipLaunchKernelGGL(PleGateKernel, dim3(n_tokens, streams), dim3(kThreads), 0,
                     stream, key_n, query_n, value, gated, hidden, streams);
}

void PleConv(const float* in, const float* w, float* history,
             float* history_scratch, float* out, RollbackRows snapshots,
             std::uint32_t n_tokens, std::uint32_t channels,
             std::uint32_t kernel, std::uint32_t dilation, hipStream_t stream) {
  const std::uint32_t hist = (kernel - 1) * dilation;
  const std::size_t count = static_cast<std::size_t>(n_tokens) * channels;
  hipLaunchKernelGGL(PleConvKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, in, w, history, out, n_tokens, channels, kernel,
                     dilation, hist);
  if (snapshots.rows[0] != nullptr && n_tokens > 1) {
    const std::size_t saved = static_cast<std::size_t>(n_tokens - 1) * channels;
    hipLaunchKernelGGL(RollingSnapshotKernel, dim3(Blocks(saved * hist)),
                       dim3(kThreads), 0, stream, in, channels, history,
                       snapshots, n_tokens - 1, channels, hist);
  }
  // Device copies stay kernels: a copy engine transfer is not reliably
  // ordered behind the kernels on this stream.
  const std::size_t hist_count = static_cast<std::size_t>(hist) * channels;
  hipLaunchKernelGGL(HistoryShiftKernel, dim3(Blocks(hist_count)),
                     dim3(kThreads), 0, stream, in, channels, history,
                     history_scratch, n_tokens, channels, hist);
  hipLaunchKernelGGL(CopyKernel, dim3(Blocks(hist_count)), dim3(kThreads), 0,
                     stream, history_scratch, history, hist_count);
}

void PleInject(float* res, const float* gated, const float* conv,
               std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(PleInjectKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, res, gated, conv, count);
}

void ApplyGdnChains(const GdnChainLayers& layers, std::uint32_t start,
                    std::uint32_t rows, std::uint32_t k_heads,
                    std::uint32_t v_heads, hipStream_t stream) {
  if (layers.count == 0 || rows == 0)
    return;
  const std::size_t items = std::size_t{v_heads} * kGdnDim * kGdnDim / 4;
  hipLaunchKernelGGL(ApplyGdnChainsKernel,
                     dim3((items + 255) / 256, layers.count), dim3(256), 0,
                     stream, layers, start, rows, k_heads, v_heads);
}

void RestoreGdnState(float* state, RollbackRows snapshots, std::uint32_t keep,
                     std::uint32_t k_heads, std::uint32_t v_heads,
                     hipStream_t stream) {
  const auto count = std::size_t{v_heads} * kGdnDim * kGdnDim;
  RestoreGdnStateKernel<<<(count + 255) / 256, 256, 0, stream>>>(
      state, snapshots, keep, k_heads, v_heads);
}

bool RestoreGdnLayers(const GdnRestoreLayers& layers, std::uint32_t keep,
                      std::uint32_t k_heads, std::uint32_t v_heads,
                      std::uint32_t conv_elems, hipStream_t stream) {
  if (layers.count == 0)
    return true;
  if (conv_elems % 4 != 0 || layers.count > GdnRestoreLayers::kMax)
    return false;
  for (int l = 0; l < layers.count; ++l) {
    for (const void* p : {static_cast<const void*>(layers.state[l]),
                          static_cast<const void*>(layers.rows[l].rows[0]),
                          static_cast<const void*>(layers.conv[l]),
                          static_cast<const void*>(layers.conv_src[l])}) {
      if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0)
        return false;
    }
  }
  const std::size_t items =
      std::size_t{v_heads} * kGdnDim * kGdnDim / 4 + conv_elems / 4;
  RestoreGdnLayersKernel<<<dim3((items + 255) / 256, layers.count), 256, 0,
                           stream>>>(layers, keep, k_heads, v_heads,
                                     conv_elems);
  return true;
}

void HistoryPrefix(const float* in, std::uint32_t stride, const float* history,
                   float* destination, std::uint32_t tokens,
                   std::uint32_t channels, std::uint32_t history_rows,
                   hipStream_t stream) {
  hipLaunchKernelGGL(HistoryShiftKernel,
                     dim3(Blocks(std::size_t{history_rows} * channels)),
                     dim3(kThreads), 0, stream, in, stride, history,
                     destination, tokens, channels, history_rows);
}

bool GatedDeltaNet(const float* qkv, std::uint32_t qkv_stride, const float* z,
                   std::uint32_t z_stride, const float* alpha_beta,
                   const float* conv_w, const float* a, const float* dt,
                   const float* norm_w, float* conv_state, float* conv_scratch,
                   float* qn, float* kn, float* raw, float* state, float* out,
                   void* out_q8, RollbackRows state_snapshots,
                   RollbackRows conv_snapshots, std::uint32_t n_tokens,
                   std::uint32_t k_heads, std::uint32_t v_heads,
                   std::uint32_t d, std::uint32_t kernel, bool row_split,
                   bool convolved, float eps, hipStream_t stream,
                   __half* out_half, GdnCheckpoint checkpoint,
                   std::uint32_t out_half_stride, void* out_q8_1,
                   hipEvent_t z_ready, void* fused_state,
                   GdnAlphaBeta projection, GdnPending pending, GdnZTail tail) {
  const std::uint32_t channels = 2 * k_heads * d + v_heads * d;
  const std::size_t count = static_cast<std::size_t>(n_tokens) * channels;
  const bool saved_history = !convolved && kernel == kSsmConvTaps &&
                             n_tokens <= kSsmConvTokensPerThread;
  for (std::uint32_t i = 0; i < checkpoint.count; ++i)
    if (checkpoint.history[i] != nullptr)
      HistoryPrefix(qkv, qkv_stride, conv_state, checkpoint.history[i],
                    checkpoint.tokens[i], channels, kernel - 1, stream);
  // One launch for a decode pass (see GdnDecodeFusedKernel).
  const bool fused_decode =
      fused_state != nullptr && saved_history && d == kGdnDim &&
      channels % kThreads == 0 && v_heads <= kGdnFusedMaxHeads &&
      out_q8 == nullptr && out_half == nullptr && checkpoint.count == 0 &&
      z_ready == nullptr && !(row_split && state_snapshots.rows[0] == nullptr);
  // The fused launch projects alpha/beta too, for the shapes LaunchSmallGemm
  // gives its whole-pass rows.
  const bool fused_projection =
      fused_decode && projection.w != nullptr && n_tokens <= 8 &&
      projection.type != WeightType::kQ8_0 &&
      projection.k % (32 * 4 * 4) == 0 &&
      (reinterpret_cast<std::uintptr_t>(projection.w) |
       reinterpret_cast<std::uintptr_t>(projection.x)) %
              16 ==
          0;
  if (tail.weights &&
      (!fused_projection || projection.type != WeightType::kF16 ||
       n_tokens < 2 || v_heads * d < GdnZTail::kRows))
    return false;
  if (projection.w != nullptr && !fused_projection)
    SmallGemm(projection.w, projection.type, projection.x, projection.out,
              n_tokens, 2 * v_heads, projection.k, stream);
  // A chained state exists only for the fused route.
  if (pending.ring != nullptr && !fused_decode)
    return false;
  // Other routes apply a pending rollback first, in its own launch.
  if (pending.keep != nullptr && !fused_decode && d == kGdnDim) {
    const std::size_t items =
        (std::size_t{v_heads} * d * d + (kernel - 1) * channels) / 4;
    hipLaunchKernelGGL(ApplyGdnPendingKernel, dim3((items + 255) / 256),
                       dim3(256), 0, stream, state, conv_state, pending,
                       k_heads, v_heads, (kernel - 1) * channels);
  }
  if (!convolved && !fused_decode) {
    if (saved_history) {
      hipLaunchKernelGGL((SsmConv4Kernel<true, false>), dim3(Blocks(channels)),
                         dim3(kThreads), 0, stream, qkv, qkv_stride, conv_w,
                         conv_state, conv_scratch, n_tokens, channels,
                         conv_snapshots, nullptr, 0);
    } else if (kernel == kSsmConvTaps) {
      hipLaunchKernelGGL(
          (SsmConv4Kernel<false, false>),
          dim3(Blocks(channels), (n_tokens + kSsmConvTokensPerThread - 1) /
                                     kSsmConvTokensPerThread),
          dim3(kThreads), 0, stream, qkv, qkv_stride, conv_w, conv_state,
          conv_scratch, n_tokens, channels, RollbackRows{}, nullptr, 0);
    } else {
      hipLaunchKernelGGL(SsmConvKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                         stream, qkv, qkv_stride, conv_w, conv_state,
                         conv_scratch, n_tokens, channels, kernel);
    }
  }
  if (!saved_history) {
    if (conv_snapshots.rows[0] != nullptr && n_tokens > 1) {
      const std::size_t saved =
          static_cast<std::size_t>(n_tokens - 1) * channels;
      hipLaunchKernelGGL(RollingSnapshotKernel,
                         dim3(Blocks(saved * (kernel - 1))), dim3(kThreads), 0,
                         stream, qkv, qkv_stride, conv_state, conv_snapshots,
                         n_tokens - 1, channels, kernel - 1);
    }
    // The rolling state is the last kernel-1 projections: [history ; qkv].
    const std::uint32_t hist = kernel - 1;
    const std::size_t hist_count = static_cast<std::size_t>(hist) * channels;
    hipLaunchKernelGGL(HistoryShiftKernel, dim3(Blocks(hist_count)),
                       dim3(kThreads), 0, stream, qkv, qkv_stride, conv_state,
                       conv_scratch + count, n_tokens, channels, hist);
    hipLaunchKernelGGL(CopyKernel, dim3(Blocks(hist_count)), dim3(kThreads), 0,
                       stream, conv_scratch + count, conv_state, hist_count);
  }
  void* const out_q8_1_rows =
      out_q8 == nullptr && out_half == nullptr && d == kGdnDim ? out_q8_1
                                                               : nullptr;
  if (row_split && d == kGdnDim && state_snapshots.rows[0] == nullptr) {
    if (z_ready != nullptr && n_tokens >= kGdnRawMinTokens) {
      // The Z rows are still being projected on the side stream: run the
      // recurrence now, beside that GEMM (it occupies one block per head),
      // and gate its raw rows once they arrive. Shorter passes keep the
      // fused kernel: there the separate epilogue costs more than the
      // overlap saves (1k-token prompts 0.8% slower on the server).
      hipLaunchKernelGGL(GdnPrefillKernel<GdnOutput::kRaw>, dim3(v_heads),
                         dim3(kGdnPrefillWaves * 32), 0, stream, conv_scratch,
                         alpha_beta, a, dt, z, z_stride, norm_w, state, raw,
                         nullptr, nullptr, nullptr, 0, n_tokens, k_heads,
                         v_heads, eps, checkpoint);
      if (hipStreamWaitEvent(stream, z_ready, 0) != hipSuccess)
        return false;
      const std::uint32_t rows = n_tokens * v_heads;
      const auto finish = [&](auto kernel) {
        hipLaunchKernelGGL(kernel, dim3((rows + 7) / 8), dim3(256), 0, stream,
                           raw, z, z_stride, norm_w, out, out_q8, out_half,
                           out_q8_1_rows, out_half_stride, rows, v_heads, eps);
      };
      if (out_q8 != nullptr)
        finish(GdnRawEpilogueKernel<GdnOutput::kQ8>);
      else if (out_half != nullptr)
        finish(GdnRawEpilogueKernel<GdnOutput::kHalf>);
      else if (out_q8_1_rows != nullptr)
        finish(GdnRawEpilogueKernel<GdnOutput::kF32Q8_1>);
      else
        finish(GdnRawEpilogueKernel<GdnOutput::kF32>);
      return true;
    }
    // The fused recurrence and epilogue read z from its first token.
    if (z_ready != nullptr &&
        hipStreamWaitEvent(stream, z_ready, 0) != hipSuccess)
      return false;
    const auto launch = [&](auto kernel) {
      hipLaunchKernelGGL(kernel, dim3(v_heads), dim3(kGdnPrefillWaves * 32), 0,
                         stream, conv_scratch, alpha_beta, a, dt, z, z_stride,
                         norm_w, state, out, out_q8, out_half, out_q8_1_rows,
                         out_half_stride, n_tokens, k_heads, v_heads, eps,
                         checkpoint);
    };
    if (out_q8 != nullptr) {
      launch(GdnPrefillKernel<GdnOutput::kQ8>);
    } else if (out_half != nullptr) {
      launch(GdnPrefillKernel<GdnOutput::kHalf>);
    } else if (out_q8_1_rows != nullptr) {
      launch(GdnPrefillKernel<GdnOutput::kF32Q8_1>);
    } else {
      launch(GdnPrefillKernel<GdnOutput::kF32>);
    }
    return true;
  }
  const unsigned waves = kThreads / 32;
  if (fused_decode) {
    const std::uint32_t blocks = channels / kThreads +
                                 (n_tokens * k_heads + waves - 1) / waves +
                                 v_heads * (kGdnDim * kGdnLanes / kThreads) +
                                 (n_tokens * v_heads + waves - 1) / waves;
    static_assert(GdnZTail::kRows % waves == 0);
    const auto z_blocks = tail.weights ? GdnZTail::kRows / waves : 0;
    const auto launch = [&]<WeightType type, unsigned tokens>() {
      hipLaunchKernelGGL(
          (GdnDecodeFusedKernel<type, tokens>),
          dim3(blocks + z_blocks +
               (tokens != 0 ? (2 * v_heads + waves - 1) / waves : 0)),
          dim3(kThreads), 0, stream, projection.w, projection.x, projection.k,
          projection.out, qkv, qkv_stride, z, z_stride, alpha_beta, conv_w, a,
          dt, norm_w, conv_state, conv_scratch, qn, kn, raw, state, out,
          out_q8_1_rows, state_snapshots, conv_snapshots, n_tokens, k_heads,
          v_heads, eps, static_cast<GdnFusedState*>(fused_state), pending,
          nullptr, 0, nullptr, tail);
    };
    const auto launch_type = [&]<WeightType type>() {
      switch (n_tokens) {
        case 1:
          return launch.template operator()<type, 1>();
        case 2:
          return launch.template operator()<type, 2>();
        case 3:
          return launch.template operator()<type, 3>();
        case 4:
          return launch.template operator()<type, 4>();
        case 5:
          return launch.template operator()<type, 5>();
        case 6:
          return launch.template operator()<type, 6>();
        case 7:
          return launch.template operator()<type, 7>();
        default:
          return launch.template operator()<type, 8>();
      }
    };
    if (!fused_projection)
      launch.template operator()<WeightType::kF32, 0>();
    else if (projection.type == WeightType::kF32)
      launch_type.template operator()<WeightType::kF32>();
    else if (projection.type == WeightType::kF16)
      launch_type.template operator()<WeightType::kF16>();
    else
      launch_type.template operator()<WeightType::kBF16>();
    return true;
  }
  hipLaunchKernelGGL(GdnPrepKernel<false>,
                     dim3((n_tokens * k_heads + waves - 1) / waves),
                     dim3(kThreads), 0, stream, conv_scratch, qn, kn,
                     n_tokens * k_heads, k_heads, channels, eps, nullptr, 0);
  hipLaunchKernelGGL(
      GdnKernel<false>, dim3(v_heads, kGdnDim / kGdnRowsPerBlock),
      dim3(kGdnRowsPerBlock * kGdnLanes), 0, stream, conv_scratch, qn, kn,
      alpha_beta, a, dt, state, raw, state_snapshots, n_tokens, k_heads,
      v_heads, nullptr, 0, checkpoint);
  if (z_ready != nullptr &&
      hipStreamWaitEvent(stream, z_ready, 0) != hipSuccess)
    return false;
  hipLaunchKernelGGL(GdnEpilogueKernel<false>,
                     dim3((n_tokens * v_heads + waves - 1) / waves),
                     dim3(kThreads), 0, stream, raw, z, z_stride, norm_w, out,
                     out_q8, out_half, n_tokens * v_heads, v_heads, eps,
                     nullptr, 0, out_q8_1_rows, out_half_stride);
  return true;
}

/// SsmConv4Kernel<true, true> and GdnPrepKernel<true> in one launch without a
/// wait: a wave owns the 128 channels of one q, k or v head, four per lane, so
/// it normalizes the q or k row it has just convolved. Only the v channels
/// go to `conv_scratch`; the recurrence reads no others.
__launch_bounds__(kThreads) __global__
    void GdnConvPrepKernel(std::uint32_t qkv_stride, const float* w,
                           std::uint32_t k_heads, std::uint32_t v_heads,
                           float eps, const GdnBatchItem* batch,
                           std::uint32_t active) {
  if ((active & (1U << blockIdx.z)) == 0)
    return;
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t kPerLane = d / 32;
  const GdnBatchItem& item = batch[blockIdx.z];
  const std::uint32_t lane = threadIdx.x % 32;
  const std::uint32_t head = blockIdx.x * (kThreads / 32) + threadIdx.x / 32;
  if (head >= 2 * k_heads + v_heads)
    return;
  const std::uint32_t channels = 2 * k_heads * d + v_heads * d;
  // A chained rollback's kept history, read before this pass overwrites the
  // snapshot rows.
  const float* history =
      item.conv_history != nullptr ? item.conv_history : item.conv_state;
  float4 taps[kPerLane];
  float window[kPerLane][kSsmConvTaps - 1];
#pragma unroll
  for (std::uint32_t r = 0; r < kPerLane; ++r) {
    const std::uint32_t c = head * d + r * 32 + lane;
    taps[r] = *reinterpret_cast<const float4*>(w + c * kSsmConvTaps);
#pragma unroll
    for (std::uint32_t i = 0; i < kSsmConvTaps - 1; ++i)
      window[r][i] = history[static_cast<std::size_t>(i) * channels + c];
  }
  for (std::uint32_t t = 0; t < item.n_tokens; ++t) {
    float value[kPerLane];
#pragma unroll
    for (std::uint32_t r = 0; r < kPerLane; ++r) {
      const std::uint32_t c = head * d + r * 32 + lane;
      const float v = item.qkv[static_cast<std::size_t>(t) * qkv_stride + c];
      value[r] =
          SsmConv4Value(taps[r], window[r][0], window[r][1], window[r][2], v);
      window[r][0] = window[r][1];
      window[r][1] = window[r][2];
      window[r][2] = v;
      if (item.conv_snapshots.rows[0] != nullptr && t + 1 < item.n_tokens) {
        float* snapshot = item.conv_snapshots.rows[t];
#pragma unroll
        for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
          snapshot[std::size_t{j} * channels + c] = window[r][j];
      }
    }
    float* out =
        item.conv_scratch + static_cast<std::size_t>(t) * channels + head * d;
    if (head < 2 * k_heads) {
      float sum = 0.0f;
#pragma unroll
      for (std::uint32_t r = 0; r < kPerLane; ++r)
        sum += value[r] * value[r];
      const float scale = rsqrtf(WaveSum(sum) + eps);
      const std::size_t row = std::size_t{t} * k_heads + head % k_heads;
      out = (head < k_heads ? item.qn : item.kn) + row * d;
#pragma unroll
      for (std::uint32_t r = 0; r < kPerLane; ++r)
        value[r] *= scale;
    }
#pragma unroll
    for (std::uint32_t r = 0; r < kPerLane; ++r)
      out[r * 32 + lane] = value[r];
  }
#pragma unroll
  for (std::uint32_t r = 0; r < kPerLane; ++r) {
    const std::uint32_t c = head * d + r * 32 + lane;
#pragma unroll
    for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
      item.conv_state[std::size_t{j} * channels + c] = window[r][j];
  }
}

bool GatedDeltaNetBatch(const GdnBatchItem* items, std::uint32_t count,
                        std::uint32_t max_tokens, std::uint32_t active,
                        std::uint32_t qkv_stride, std::uint32_t z_stride,
                        const float* conv_w, const float* a, const float* dt,
                        const float* norm_w, std::uint32_t k_heads,
                        std::uint32_t v_heads, float eps, hipStream_t stream,
                        const float* out_base, void* out_q8_1,
                        void* fused_state, bool chained) {
  if (items == nullptr || count == 0 || count > 8 || max_tokens == 0 ||
      max_tokens > kSsmConvTokensPerThread ||
      (out_q8_1 != nullptr && out_base == nullptr))
    return false;
  const auto channels = (2 * k_heads + v_heads) * kGdnDim;
  constexpr auto waves = kThreads / 32;
  if (!chained && fused_state != nullptr && channels % kThreads == 0 &&
      v_heads <= kGdnFusedMaxHeads && max_tokens <= 8) {
    // The four kernels below in one launch, a grid row per request (see
    // GdnDecodeFusedKernel).
    const std::uint32_t blocks = channels / kThreads +
                                 (max_tokens * k_heads + waves - 1) / waves +
                                 v_heads * (kGdnDim * kGdnLanes / kThreads) +
                                 (max_tokens * v_heads + waves - 1) / waves;
    hipLaunchKernelGGL(
        (GdnDecodeFusedKernel<WeightType::kF32, 0, true>), dim3(blocks, count),
        dim3(kThreads), 0, stream, nullptr, nullptr, 0, nullptr, nullptr,
        qkv_stride, nullptr, z_stride, nullptr, conv_w, a, dt, norm_w, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, out_q8_1,
        RollbackRows{}, RollbackRows{}, max_tokens, k_heads, v_heads, eps,
        static_cast<GdnFusedState*>(fused_state), GdnPending{}, items, active,
        out_base, GdnZTail{});
    return hipGetLastError() == hipSuccess;
  }
  if (chained) {
    hipLaunchKernelGGL(
        GdnConvPrepKernel,
        dim3((2 * k_heads + v_heads + waves - 1) / waves, 1, count),
        dim3(kThreads), 0, stream, qkv_stride, conv_w, k_heads, v_heads, eps,
        items, active);
  } else {
    hipLaunchKernelGGL((SsmConv4Kernel<true, true>),
                       dim3(Blocks(channels), 1, count), dim3(kThreads), 0,
                       stream, nullptr, qkv_stride, conv_w, nullptr, nullptr,
                       max_tokens, channels, RollbackRows{}, items, active);
    hipLaunchKernelGGL(
        GdnPrepKernel<true>,
        dim3((max_tokens * k_heads + waves - 1) / waves, 1, count),
        dim3(kThreads), 0, stream, nullptr, nullptr, nullptr,
        max_tokens * k_heads, k_heads, channels, eps, items, active);
  }
  hipLaunchKernelGGL(
      GdnKernel<true>, dim3(v_heads, kGdnDim / kGdnRowsPerBlock, count),
      dim3(kGdnRowsPerBlock * kGdnLanes), 0, stream, nullptr, nullptr, nullptr,
      nullptr, a, dt, nullptr, nullptr, RollbackRows{}, max_tokens, k_heads,
      v_heads, items, active, GdnCheckpoint{});
  hipLaunchKernelGGL(GdnEpilogueKernel<true>,
                     dim3((max_tokens * v_heads + waves - 1) / waves, 1, count),
                     dim3(kThreads), 0, stream, nullptr, nullptr, z_stride,
                     norm_w, const_cast<float*>(out_base), nullptr, nullptr,
                     max_tokens * v_heads, v_heads, eps, items, active,
                     out_q8_1);
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::qwen4exp::rocm
