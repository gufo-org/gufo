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
  dot = BlockSum(dot, shared);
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

/// Window geometry of GdnPrefillKernel: four tokens staged per LDS slot,
/// three windows of loads in flight.
constexpr int kGdnWindow = 4;

constexpr int kGdnWindowsAhead = 3;

constexpr int kGdnRows = 2;  // state rows per lane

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
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          __builtin_nontemporal_store(row[i], S + i);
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
/// and applied to both rows. Every row keeps its per-lane summation order and
/// DPP reduction.
///
/// Windows of four tokens pass through LDS slots; loads run three windows
/// ahead (the conv output is far larger than the caches). Every thread issues
/// the same three loads per window, so the compiler's in-order wait for a
/// window's registers does not also drain the later windows' loads: waves
/// 0-3 load one token's q and k (lane l: float4 l), whose norms and q.k they
/// reduce at commit; waves 4-7 one token's v rows and z; every lane a gate,
/// which lanes 0 and 1 of the v waves keep. The finished rows of a window
/// wait in LDS for the epilogue, which waves 0-3 run after even windows and
/// 4-7 after odd ones (wave w takes token w % 4). Each instance writes one
/// GdnOutput layout.
constexpr int kGdnPrefillWaves = 8;

enum class GdnOutput { kF32, kF32Q8_1, kHalf, kQ8 };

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
  static_assert(kRowsPerWave * kWaves == d, "one head per block");
  static_assert(2 * kW == kWaves, "one load wave per token for q/k and v");
  static_assert(d == 32 * 4, "one float4 of q, k, v or z per lane and token");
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

  // Row rr of this lane within the head.
  const auto row_local = [&](int rr) {
    return wave * kRowsPerWave + rr * (32 / kLanesPerRow) + row_group;
  };

  // q and k rows, the head's v rows and the three scales and two gates per
  // token in two window slots; the raw output rows in two, and z in three:
  // a window's z is committed with it, while the previous window's epilogue
  // may still read its own.
  __shared__ float4 s_qk[2][2][kW][d / 4];
  __shared__ float4 s_v[2][kW][d / 4];
  __shared__ float s_misc[2][kW][5];
  __shared__ float s_o[2][kW][d];
  __shared__ float4 s_z[3][kW][d / 4];

  float4 s[kRows][kVec];
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    const auto* state4 = reinterpret_cast<const float4*>(
        state + (static_cast<std::size_t>(h) * d + row_local(rr)) * d);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      s[rr][i] = state4[vec0 + i];
    }
  }

  const bool qk_wave = wave < kW;
  const int load_token = wave % kW;
  // q or v, then k or z: float4 `lane` of the token's rows.
  const float* src0 =
      conv_out + (qk_wave ? kh * d : (2 * k_heads + h) * d) + lane * 4;
  const float* src1 = qk_wave ? src0 + k_heads * d : z + h * d + lane * 4;
  const std::size_t stride1 = qk_wave ? channels : z_stride;
  // Even lanes load alpha, odd lanes beta.
  const float* gate_src = alpha_beta + h + (lane % 2 == 1 ? v_heads : 0);
  const float a_h = a[h];
  const float dt_h = dt[h];
  // A token's 32 q/k float4 are stored [i][segment] so the four segments of
  // a row's lanes read adjacent 16-byte chunks.
  const int qk_slot = ((lane % kVec) * kLanesPerRow) + (lane / kVec);

  struct Window {
    float4 x0;
    float4 x1;
    float gate;
  };
  Window r0;
  Window r1;
  Window r2;
  // Past the last token the rows are clamped to it and never used.
  const auto load_window = [&](int w, Window& r) {
    const auto t = static_cast<std::size_t>(min((w * kW) + load_token, last));
    r.x0 = *reinterpret_cast<const float4*>(src0 + t * channels);
    r.x1 = *reinterpret_cast<const float4*>(src1 + t * stride1);
    r.gate = gate_src[t * 2 * v_heads];
  };
  const auto commit_window = [&](const Window& r, int lds, int zslot) {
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
        s_misc[lds][load_token][0] = rsqrtf(ks + eps);
        s_misc[lds][load_token][1] =
            rsqrtf(qs + eps) * rsqrtf(static_cast<float>(d));
        s_misc[lds][load_token][2] = kq;
      }
    } else {
      s_v[lds][load_token][lane] = r.x0;
      s_z[zslot][load_token][lane] = r.x1;
      if (lane == 0) {
        s_misc[lds][load_token][3] = __expf(a_h * SoftplusF(r.gate + dt_h));
      } else if (lane == 1) {
        s_misc[lds][load_token][4] = SigmoidF(r.gate);
      }
    }
  };

  const int epilogue_group = wave / kW;
  float nw[kPerLane];
#pragma unroll
  for (int r = 0; r < kPerLane; ++r) {
    nw[r] = norm_w[r * 32 + lane];
  }
  const auto epilogue = [&](int w, int zslot) {
    const int t = (w * kW) + load_token;
    if (t >= static_cast<int>(n_tokens)) {
      return;
    }
    const auto* zrow = reinterpret_cast<const float*>(s_z[zslot][load_token]);
    float v[kPerLane];
    float zv[kPerLane];
#pragma unroll
    for (int r = 0; r < kPerLane; ++r) {
      v[r] = s_o[w & 1][load_token][r * 32 + lane];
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
  load_window(2, r2);
  commit_window(r0, 0, 0);
  lds_barrier();
  // Window w = 3m + k: `cur` held it (committed already) and takes window
  // w + 3; `next` holds window w + 1, committed after this window's tokens.
  const auto window = [&](int w, int k, Window& cur, const Window& next) {
    if (w >= n_windows) {
      return;
    }
    const int lds = w & 1;
    load_window(w + kAhead, cur);
    const int t_end = min(kW, static_cast<int>(n_tokens) - (w * kW));
    for (int tl = 0; tl < t_end; ++tl) {
      const float4* q4 = s_qk[lds][0][tl];
      const float4* k4 = s_qk[lds][1][tl];
      // Wave-uniform: from an SGPR, the decays pair into dual issues.
      const float decay = __builtin_bit_cast(
          float, __builtin_amdgcn_readfirstlane(
                     __builtin_bit_cast(int, s_misc[lds][tl][3])));
      float u[kRows];
      float p[kRows];
      float4 kc[kVec];
      // Each row's u and p are one sequential FMA chain over its 32 keys in
      // natural order, the first term a plain product: the order the
      // single-row kernel compiled to, written out so it cannot change.
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float4 qv = q4[(i * kLanesPerRow) + segment];
        kc[i] = k4[(i * kLanesPerRow) + segment];
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr) {
          s[rr][i].x *= decay;
          s[rr][i].y *= decay;
          s[rr][i].z *= decay;
          s[rr][i].w *= decay;
          if (i == 0) {
            u[rr] = s[rr][i].x * kc[i].x;
            p[rr] = s[rr][i].x * qv.x;
          } else {
            u[rr] = __builtin_fmaf(s[rr][i].x, kc[i].x, u[rr]);
            p[rr] = __builtin_fmaf(s[rr][i].x, qv.x, p[rr]);
          }
          u[rr] = __builtin_fmaf(s[rr][i].y, kc[i].y, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].y, qv.y, p[rr]);
          u[rr] = __builtin_fmaf(s[rr][i].z, kc[i].z, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].z, qv.z, p[rr]);
          u[rr] = __builtin_fmaf(s[rr][i].w, kc[i].w, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].w, qv.w, p[rr]);
        }
      }
      const float inv_k = s_misc[lds][tl][0];
      const float q_scale = s_misc[lds][tl][1];
      const float kq = s_misc[lds][tl][2];
      const float beta = s_misc[lds][tl][4];
#pragma unroll
      for (int rr = 0; rr < kRows; ++rr) {
        GdnRowReduce(u[rr], p[rr]);
        const int row = row_local(rr);
        const float v = reinterpret_cast<const float*>(s_v[lds][tl])[row];
        // (v - u * inv_k) * beta with the product fused into the subtract.
        float delta = __builtin_fmaf(-u[rr], inv_k, v) * beta;
        // Keeps fast-math from folding beta * inv_k across the two products.
        asm volatile("" : "+v"(delta));
        const float update = delta * inv_k;
        // The row's four lanes hold the same reduced value and store it
        // together: a branch here would split the rows' code into separate
        // blocks and serialize their FMA chains.
        s_o[lds][tl][row] = __builtin_fmaf(kq, update, p[rr]) * q_scale;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          s[rr][i].x = __builtin_fmaf(update, kc[i].x, s[rr][i].x);
          s[rr][i].y = __builtin_fmaf(update, kc[i].y, s[rr][i].y);
          s[rr][i].z = __builtin_fmaf(update, kc[i].z, s[rr][i].z);
          s[rr][i].w = __builtin_fmaf(update, kc[i].w, s[rr][i].w);
        }
      }
      const auto done = static_cast<std::uint32_t>((w * kW) + tl + 1);
      if (done == next_checkpoint) [[unlikely]] {
        float* const captured = CheckpointState(checkpoint, done);
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr) {
          auto* target = reinterpret_cast<float4*>(
              captured + (static_cast<std::size_t>(h) * d + row_local(rr)) * d);
#pragma unroll
          for (int i = 0; i < kVec; ++i)
            target[vec0 + i] = s[rr][i];
        }
        next_checkpoint = NextCheckpoint(checkpoint, done);
      }
    }
    // The other q/k/v slot was last read one window ago (before the
    // previous barrier), so window w + 1 goes in without a second barrier.
    // Its output rows were read by the previous window's epilogue, which
    // finished before this window started.
    if (w + 1 < n_windows) {
      commit_window(next, lds ^ 1, (k + 1) % 3);
    }
    lds_barrier();
    if (epilogue_group == lds) {
      epilogue(w, k);
    }
  };
  for (int w = 0; w < n_windows; w += kAhead) {
    window(w, 0, r0, r1);
    window(w + 1, 1, r1, r2);
    window(w + 2, 2, r2, r0);
  }
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    auto* state4 = reinterpret_cast<float4*>(
        state + (static_cast<std::size_t>(h) * d + row_local(rr)) * d);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      state4[vec0 + i] = s[rr][i];
    }
  }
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

// Chunked gated delta rule for prompt passes: the prompt in chunks of 16
// positions, one workgroup per value head, 8 waves each owning 16 of the 128
// value columns of the f32 state (registers, scaled by 256). Per chunk:
//  1 bf16 q and k to shared memory with their norms; the running decay G;
//  2 A = strictly lower k k^T and P = lower q k^T (bf16 matrix products),
//    norms, betas and decays applied per entry;
//  3 T = (I + A)^-1 in f32, stored as two scaled half-precision parts each;
//  4 W = T diag(beta e r_k) k and T diag(beta) v;
//  5 per 16-key state tile W S and q S, then U = T beta v - W S, the outputs
//    and the state update.
// Half-precision operands are 16 x value; products carry 256.
constexpr int kGdnChunk = 16;

__device__ __forceinline__ v8f GdnWmmaBf16(v16h a, v16h b, v8f c) {
  using v16bf = __attribute__((ext_vector_type(16))) short;
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
      __builtin_bit_cast(v16bf, a), __builtin_bit_cast(v16bf, b), c);
}

/// B fragment (K = accumulator rows, N = this lane's column) of a 16 x 16
/// accumulator, scaled: lanes l and l ^ 16 hold the even and odd rows.
__device__ __forceinline__ v16h GdnAccToB(const v8f& x, float scale) {
  v16h f;
  const bool hi = (threadIdx.x & 16u) != 0;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float own = x[e] * scale;
    const float oth = XorLane(own, 16);
    f[2 * e] = static_cast<_Float16>(hi ? oth : own);
    f[2 * e + 1] = static_cast<_Float16>(hi ? own : oth);
  }
  return f;
}

/// 16 consecutive 16-bit values (32 bytes, 16-byte aligned) as one fragment.
__device__ __forceinline__ v16h GdnLoad16(const void* p) {
  v16h f;
  const uint4* s = reinterpret_cast<const uint4*>(p);
  const uint4 a = s[0], b = s[1];
  __builtin_memcpy(&f, &a, 16);
  __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &b, 16);
  return f;
}

__device__ __forceinline__ float GdnBf16Value(std::uint16_t bits) {
  return __uint_as_float(static_cast<std::uint32_t>(bits) << 16);
}
/// bf16 bits of x, rounded to nearest even.
__device__ __forceinline__ std::uint16_t GdnBf16Bits(float x) {
  const std::uint32_t u = __float_as_uint(x);
  return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Buffer view of a whole array (gfx11 descriptor, no range limit): a load's
// address is the scalar base plus a uniform byte offset (SGPR) plus a 32-bit
// per-lane byte offset, so per-chunk addresses need no 64-bit lane pointers.
__device__ __forceinline__ __amdgpu_buffer_rsrc_t GdnRsrc(const void* p) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), 0, -1,
                                           0x31004000);
}
__device__ __forceinline__ float GdnBufF32(__amdgpu_buffer_rsrc_t r,
                                           std::uint32_t voff,
                                           std::uint32_t soff) {
  return __uint_as_float(
      __builtin_amdgcn_raw_buffer_load_b32(r, voff, soff, 0));
}
__device__ __forceinline__ float4 GdnBufF32x4(__amdgpu_buffer_rsrc_t r,
                                              std::uint32_t voff,
                                              std::uint32_t soff) {
  const auto v = __builtin_amdgcn_raw_buffer_load_b128(r, voff, soff, 0);
  return make_float4(__uint_as_float(v[0]), __uint_as_float(v[1]),
                     __uint_as_float(v[2]), __uint_as_float(v[3]));
}

// End of the chunk walk starting at pass position `lo`: the next 16-position
// chunk edge, the pass end, or an in-pass checkpoint before them. Uniform.
__device__ __forceinline__ int GdnWalkEnd(const GdnCheckpoint& c, int lo,
                                          int n) {
  int e = min((lo / kGdnChunk + 1) * kGdnChunk, n);
  for (std::uint32_t i = 0; i < c.count; ++i) {
    const int t = static_cast<int>(c.tokens[i]);
    if (t > lo && t < e)
      e = t;
  }
  return e;
}

// Register budget: the state tile (64 per lane) plus phase 5's products is
// the peak, so nothing else may live across phase 5 (the next chunk's q and
// k are parked in shared memory first). Shared memory (33 KB per workgroup)
// then limits a WGP to three workgroups, which still runs all 48 heads at
// once on 20 WGPs; the 192 cap is not binding at that occupancy.
template<GdnOutput kOutput>
__launch_bounds__(256) __attribute__((amdgpu_num_vgpr(192))) __global__
    void GdnChunkKernel(const float* conv_out, const float* alpha_beta,
                        const float* a, const float* dt, const float* z,
                        std::uint32_t z_stride, const float* norm_w,
                        float* state, float* out, void* out_q8,
                        __half* out_half, void* out_q8_1,
                        std::uint32_t out_half_stride, std::uint32_t n_tokens,
                        std::uint32_t k_heads, std::uint32_t v_heads, float eps,
                        GdnCheckpoint checkpoint) {
  constexpr int d = kGdnDim;
  constexpr int C = kGdnChunk;
  constexpr int LD = d + 8;  // 272-byte rows of 128 16-bit values
  constexpr int LT = C + 8;  // 48-byte rows of 16 16-bit values
  const int h = blockIdx.x;
  // The wave index is uniform: in a scalar register, wave-indexed rows and
  // branches stay scalar instead of costing lane registers.
  const int tid = threadIdx.x, lane = tid & 31,
            wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int half = lane >> 4, l16 = lane & 15;
  const int kh = h % static_cast<int>(k_heads);
  const int channels =
      2 * static_cast<int>(k_heads) * d + static_cast<int>(v_heads) * d;
  const int n = static_cast<int>(n_tokens);
  // Shared memory: 28,864 bytes.
  __shared__
      __attribute__((aligned(16))) std::uint16_t s_k[C][LD];  // keys, bf16
  // Queries, two buffers by chunk parity: bf16, then half 16 r_q q. The
  // next chunk's are parked in the other buffer during phase 5.
  __shared__ __attribute__((aligned(16))) std::uint16_t s_qb[2][C][LD];
  __shared__ float s_b[C], s_G[C], s_d[C], s_e[C], s_rk[C], s_fw[C], s_rq[C];
  __shared__ float s_pg[C],
      s_pb[C];  // raw gates of the chunk in phase 1 (0 past the end)
  __shared__ float s_A[C][C];
  __shared__ __attribute__((aligned(16))) _Float16 s_P[C][LT];
  __shared__ __attribute__((aligned(16))) _Float16 s_kdT[d][LT];
  __shared__ __attribute__((aligned(16))) _Float16 s_T[4][C][LT];
  __shared__ __attribute__((aligned(16))) _Float16 s_w[C][LD];
  __shared__
      __attribute__((aligned(16))) std::uint16_t s_o[C][LD];  // outputs, bf16

  // State tile t (keys 16t..16t+15) x this wave's 16 value columns, as 256 x
  // value: element e of lane l is key 16t + 2e + half, column 16 wave + l16.
  v8f S[8];
  const int col = 16 * wave + l16;
#pragma unroll
  for (int t = 0; t < 8; ++t)
#pragma unroll
    for (int e = 0; e < 8; ++e)
      S[t][e] = 256.0f * state[(static_cast<std::size_t>(h) * d + col) * d +
                               16 * t + 2 * e + half];
  const auto store_state = [&](float* dst, int col, int half) {
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        dst[(static_cast<std::size_t>(h) * d + col) * d + 16 * t + 2 * e +
            half] = S[t][e] * (1.0f / 256.0f);
  };
  const float a_h = a[h], dt_h = dt[h];
  const __amdgpu_buffer_rsrc_t conv_rsrc = GdnRsrc(conv_out);
  const __amdgpu_buffer_rsrc_t gate_rsrc = GdnRsrc(alpha_beta);

  // Next chunk's q and k: position tid / 16, values 8 (tid % 16) .. + 7.
  // Held as bf16 pairs (rounding at fetch is the rounding phase 1 applies).
  std::uint32_t pq[4], pk[4];
  const auto pack2 = [](float x, float y) {
    return static_cast<std::uint32_t>(GdnBf16Bits(x)) |
           (static_cast<std::uint32_t>(GdnBf16Bits(y)) << 16);
  };
  const auto fetch_qk = [&](int cc, int lo, int hi, int pi, int pj) {
    const int tok = cc * C + pi;
    const bool live = tok >= lo && tok < hi;
    // Row min(tok, n - 1): uniform chunk offset plus this lane's row in it.
    const std::uint32_t soff =
        static_cast<std::uint32_t>(cc * C * channels) * 4u;
    const std::uint32_t qoff =
        static_cast<std::uint32_t>(min(pi, n - 1 - cc * C) * channels + kh * d +
                                   pj) *
        4u;
    const std::uint32_t koff =
        qoff + static_cast<std::uint32_t>(k_heads) * d * 4u;
    const float4 qa = GdnBufF32x4(conv_rsrc, qoff, soff),
                 qb = GdnBufF32x4(conv_rsrc, qoff + 16u, soff);
    const float4 ka = GdnBufF32x4(conv_rsrc, koff, soff),
                 kb = GdnBufF32x4(conv_rsrc, koff + 16u, soff);
    const float qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    const float kv[8] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      pq[j] = live ? pack2(qv[2 * j], qv[2 * j + 1]) : 0u;
      pk[j] = live ? pack2(kv[2 * j], kv[2 * j + 1]) : 0u;
    }
  };
  // Next chunk's raw gates: wave 7 (idle in phase 2), lane = position;
  // requested in phase 1, parked in shared memory in phase 2.
  constexpr int kGateWave = 7;
  float pg = 0.0f, pb = 0.0f;
  bool plive = false;
  // `l` is the caller's lane (the loop keeps its own opaque copy).
  const auto park_gates = [&](int l) {
    if (wave == kGateWave && l < C) {
      s_pg[l] = plive ? pg : 0.0f;
      s_pb[l] = plive ? pb : 0.0f;
    }
  };
  const auto fetch_gates = [&](int cc, int lo, int hi) {
    if (wave == kGateWave && lane < C) {
      const int tok = cc * C + lane;
      plive = tok >= lo && tok < hi;
      const std::uint32_t soff =
          static_cast<std::uint32_t>(cc * C) * 2u * v_heads * 4u;
      const std::uint32_t goff =
          (static_cast<std::uint32_t>(min(lane, n - 1 - cc * C)) * 2u *
               v_heads +
           h) *
          4u;
      pg = GdnBufF32(gate_rsrc, goff, soff);
      pb = GdnBufF32(gate_rsrc, goff + v_heads * 4u, soff);
    }
  };
  // This chunk's values, this lane's column, positions 0..15.
  std::uint32_t pv[C / 2];
  const auto fetch_v = [&](int cc, int col) {
    const std::uint32_t voff =
        static_cast<std::uint32_t>((2 * static_cast<int>(k_heads) + h) * d +
                                   col) *
        4u;
#pragma unroll
    for (int i = 0; i < C; i += 2) {
      const int tok = cc * C + i;
      const std::uint32_t s0 = static_cast<std::uint32_t>(tok * channels) * 4u;
      const std::uint32_t s1 = s0 + static_cast<std::uint32_t>(channels) * 4u;
      const float x = tok < n ? GdnBufF32(conv_rsrc, voff, s0) : 0.0f;
      const float y = tok + 1 < n ? GdnBufF32(conv_rsrc, voff, s1) : 0.0f;
      pv[i / 2] = pack2(x, y);
    }
  };
  // Output norm and gate of chunk cc's rows (s_o), waves first.. first+waves-1.
  const auto finish = [&](int cc, int lo, int hi, int first_wave, int waves,
                          int lane) {
    float nw[d / 32];
#pragma unroll
    for (int r = 0; r < d / 32; ++r)
      nw[r] = norm_w[r * 32 + lane];
    for (int i = wave - first_wave; i < C; i += waves) {
      if (i < 0)
        break;
      const int t = cc * C + i;
      if (t >= hi)
        break;
      if (t < lo)
        continue;
      float v[d / 32], zv[d / 32];
      const float* zr = z + static_cast<std::size_t>(t) * z_stride + h * d;
#pragma unroll
      for (int rr = 0; rr < d / 32; ++rr) {
        v[rr] = GdnBf16Value(s_o[i][rr * 32 + lane]);
        zv[rr] = zr[rr * 32 + lane];
      }
      GdnEpilogueRow(
          v, zv, nw, static_cast<std::size_t>(t) * v_heads + h, lane, v_heads,
          eps, out, kOutput == GdnOutput::kQ8 ? out_q8 : nullptr,
          kOutput == GdnOutput::kHalf ? out_half : nullptr,
          kOutput == GdnOutput::kF32Q8_1 ? out_q8_1 : nullptr, out_half_stride);
    }
  };

  // Parks the fetched q and k rows (bf16) and their inverse norms in shared
  // memory: q into buffer qbuf, k into s_k.
  const auto park_qk = [&](std::uint16_t (*qbuf)[LD], int pi, int pj) {
    float qs = 0.0f, ks = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const std::uint16_t qbits =
          static_cast<std::uint16_t>(pq[j / 2] >> (16 * (j & 1)));
      const std::uint16_t kbits =
          static_cast<std::uint16_t>(pk[j / 2] >> (16 * (j & 1)));
      const float qb = GdnBf16Value(qbits), kb = GdnBf16Value(kbits);
      qbuf[pi][pj + j] = qbits;
      s_k[pi][pj + j] = kbits;
      qs = j == 0 ? qb * qb : __builtin_fmaf(qb, qb, qs);
      ks = j == 0 ? kb * kb : __builtin_fmaf(kb, kb, ks);
    }
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) {
      qs += XorLane(qs, m);
      ks += XorLane(ks, m);
    }
    if ((pj >> 3) == 0) {
      s_rk[pi] = rsqrtf(ks + eps);
      s_rq[pi] = rsqrtf(qs + eps) * rsqrtf(static_cast<float>(d));
    }
  };
  // Walks: one per 16-position chunk, except that a chunk with a checkpoint
  // inside it is walked in parts, each with the positions outside it dead
  // (zero keys and gates: no write, no decay, no output), so the state at
  // the checkpoint is captured. [wlo, whi) is the current walk's positions.
  int wlo = 0, whi = GdnWalkEnd(checkpoint, 0, n);
  int pc = 0, plo = 0, phi = 0;  // the previous walk, finished one walk late
  fetch_qk(0, wlo, whi, tid >> 4, (tid & 15) * 8);
  park_qk(s_qb[0], tid >> 4, (tid & 15) * 8);
  fetch_gates(0, wlo, whi);
  park_gates(lane);
  __syncthreads();
  for (int c = 0; wlo < n; ++c) {
    const int cc = wlo / C, t0 = cc * C;
    const int nlo = whi, nhi = nlo < n ? GdnWalkEnd(checkpoint, nlo, n) : n;
    const bool more = nlo < n;
    // Lane indices made opaque per chunk: shared-memory addresses are then
    // recomputed in each phase instead of being held (and spilled) as
    // loop-invariant registers for the whole walk.
    int tid_o = tid;
    asm volatile("" : "+v"(tid_o));
    const int lane = tid_o & 31, half = lane >> 4, l16 = lane & 15;
    const int col = 16 * wave + l16, pi = tid_o >> 4, pj = (tid_o & 15) * 8;
    std::uint16_t (*const s_q)[LD] = s_qb[c & 1];
    // ---- Phase 1 ----
    if (more)
      fetch_gates(nlo / C, nlo, nhi);
    fetch_v(cc, col);
    if (wave == 0) {
      const bool live = lane < C && t0 + lane >= wlo && t0 + lane < whi;
      const float g = live ? a_h * SoftplusF(s_pg[lane] + dt_h) : 0.0f;
      float G = 0.0f, mine = 0.0f;
#pragma unroll
      for (int m = 0; m < C; ++m) {
        const float gm = __shfl(g, m, 32);
        G = m == 0 ? gm : G + gm;
        if (lane == m)
          mine = G;
      }
      if (lane < C) {
        s_G[lane] = mine;
        s_b[lane] = live ? SigmoidF(s_pb[lane]) : 0.0f;
      }
    }
    __syncthreads();
    // ---- Phase 2 ----
    if (more) {
      fetch_qk(nlo / C, nlo, nhi, pi, pj);
      park_gates(lane);
    }
    if (wave < 2) {
      // k k^T (wave 0) and q k^T (wave 1) from the unscaled bf16 rows.
      v8f acc = {};
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const v16h kb = GdnLoad16(&s_k[l16][16 * t]);
        const v16h xa = wave == 0 ? kb : GdnLoad16(&s_q[l16][16 * t]);
        acc = GdnWmmaBf16(xa, kb, acc);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int i = 2 * e + half, j = l16;
        const float eij = __expf(s_G[i] - s_G[j]);
        if (wave == 0)
          s_A[i][j] = j < i ? acc[e] * s_rk[i] * s_rk[j] * s_b[i] * eij : 0.0f;
        else
          s_P[i][j] = static_cast<_Float16>(
              j <= i ? 16.0f * (acc[e] * s_rq[i] * s_rk[j] * eij) : 0.0f);
      }
    } else if (wave == 2 && lane < C) {
      const float e = __expf(s_G[lane]);
      s_e[lane] = e;
      s_d[lane] = __expf(s_G[C - 1] - s_G[lane]);
      s_fw[lane] = 16.0f * s_b[lane] * e * s_rk[lane];
    }
    __syncthreads();
    // ---- Phase 3 ----
    if (wave == 0) {
      if (lane < C) {
        // Column j of T = (I + A)^-1 in 32-bit registers.
        const int j = lane;
        float tc[C];
#pragma unroll
        for (int i = 0; i < C; ++i) {
          float acc = i == j ? 1.0f : 0.0f;
#pragma unroll
          for (int m = 0; m < i; ++m)
            acc = __builtin_fmaf(-s_A[i][m], tc[m], acc);
          tc[i] = i < j ? 0.0f : acc;
          asm volatile("" ::: "memory");  // one row of A in flight
        }
        const float fw = s_fw[j], bj = s_b[j];
#pragma unroll
        for (int i = 0; i < C; ++i) {
          const float x = tc[i] * fw, y = tc[i] * bj;
          const _Float16 xh = static_cast<_Float16>(x),
                         yh = static_cast<_Float16>(y);
          s_T[0][i][j] = xh;
          s_T[1][i][j] = static_cast<_Float16>(x - static_cast<float>(xh));
          s_T[2][i][j] = yh;
          s_T[3][i][j] = static_cast<_Float16>(y - static_cast<float>(yh));
        }
      }
    } else {
      const int u = tid - 32;  // 0..223
      if (u < d) {
        // Update keys, transposed: k(i) 16 r_k(i) d(i), one key row per lane.
        const int m = u;
        _Float16 kd[C];
#pragma unroll
        for (int i = 0; i < C; ++i)
          kd[i] = static_cast<_Float16>(GdnBf16Value(s_k[i][m]) *
                                        (16.0f * s_rk[i] * s_d[i]));
        uint4 lo, hi;
        __builtin_memcpy(&lo, &kd[0], 16);
        __builtin_memcpy(&hi, &kd[8], 16);
        uint4* dst = reinterpret_cast<uint4*>(&s_kdT[m][0]);
        dst[0] = lo;
        dst[1] = hi;
      }
      // Queries for q S, in place: q(i) 16 r_q(i) / sqrt(d).
      for (int idx = u; idx < C * d; idx += 224) {
        const int i = idx >> 7, m = idx & (d - 1);
        s_q[i][m] = __builtin_bit_cast(
            std::uint16_t,
            static_cast<_Float16>(GdnBf16Value(s_q[i][m]) * (16.0f * s_rq[i])));
      }
      if (c > 0 && wave >= 2)
        finish(pc, plo, phi, 2, 6, lane);
    }
    __syncthreads();
    // ---- Phase 4 ----
    v8f TBV = {};
    {
      // W tile: this wave's 16 key columns.
      v16h kb;
#pragma unroll
      for (int i = 0; i < C; ++i)
        kb[i] = static_cast<_Float16>(GdnBf16Value(s_k[i][col]));
      v8f acc = {};
      acc = Wmma(GdnLoad16(&s_T[0][l16][0]), kb, acc);
      acc = Wmma(GdnLoad16(&s_T[1][l16][0]), kb, acc);
#pragma unroll
      for (int e = 0; e < 8; ++e)
        s_w[2 * e + half][col] = static_cast<_Float16>(acc[e]);
      // T b v for this wave's value columns, from the registers of phase 1.
      v16h vb;
#pragma unroll
      for (int i = 0; i < C; ++i)
        vb[i] = static_cast<_Float16>(GdnBf16Value(
            static_cast<std::uint16_t>(pv[i / 2] >> (16 * (i & 1)))));
      TBV = Wmma(GdnLoad16(&s_T[2][l16][0]), vb, TBV);
      TBV = Wmma(GdnLoad16(&s_T[3][l16][0]), vb, TBV);
    }
    __syncthreads();
    // ---- Phase 5 ----
    // s_k, s_rk and s_rq are not read again this chunk: park the next
    // chunk's q and k now, so their registers are free for the products.
    if (more)
      park_qk(s_qb[(c + 1) & 1], pi, pj);
    {
      v8f WS = {}, QS = {};
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const v16h sb = GdnAccToB(S[t], 1.0f / 16.0f);
        WS = Wmma(GdnLoad16(&s_w[l16][16 * t]), sb, WS);
        QS = Wmma(GdnLoad16(&s_q[l16][16 * t]), sb, QS);
        asm volatile("" ::: "memory");  // one tile of operands in flight
      }
      v8f U;
#pragma unroll
      for (int e = 0; e < 8; ++e)
        U[e] = TBV[e] - WS[e] * (1.0f / 256.0f);
      const v16h ub = GdnAccToB(U, 16.0f);
      v8f PU = {};
      PU = Wmma(GdnLoad16(&s_P[l16][0]), ub, PU);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int i = 2 * e + half;
        const float o = (s_e[i] * QS[e] + PU[e]) * (1.0f / 256.0f);
        s_o[i][col] = GdnBf16Bits(o);
      }
      const float e16 = __expf(s_G[C - 1]);
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        v8f D = {};
        D = Wmma(GdnLoad16(&s_kdT[16 * t + l16][0]), ub, D);
#pragma unroll
        for (int e = 0; e < 8; ++e)
          S[t][e] = __builtin_fmaf(e16, S[t][e], D[e]);
        asm volatile("" ::: "memory");
      }
    }
    if (float* const captured =
            CheckpointState(checkpoint, static_cast<std::uint32_t>(whi)))
      store_state(captured, col, half);
    __syncthreads();
    pc = cc;
    plo = wlo;
    phi = whi;
    wlo = nlo;
    whi = nhi;
  }
  store_state(state, col, half);
  finish(pc, plo, phi, 0, 8, lane);
}

}  // namespace

/// Most value heads whose decays and betas GdnDecodeFusedKernel stages.
constexpr std::uint32_t kGdnFusedMaxHeads = 64;

/// Counters of GdnDecodeFusedKernel, zero between launches.
struct GdnFusedState {
  unsigned done[3];  ///< convolution, norm and recurrence blocks finished
  unsigned exited;   ///< epilogue blocks finished
  unsigned ab_done;  ///< alpha/beta projection blocks finished
  /// Decay and beta [t][2][head] of the pass's rollback rows, which the
  /// epilogue blocks store once every recurrence block has read the last
  /// rollback's rows.
  float gates[8 * 2 * kGdnFusedMaxHeads];
};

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
/// rows unless the host flushes the chain.
template<WeightType ab_type, unsigned ab_tokens>
__launch_bounds__(kThreads) __global__ void GdnDecodeFusedKernel(
    const void* ab_w, const float* ab_x, std::uint32_t ab_k, float* ab_out,
    const float* qkv, std::uint32_t qkv_stride, const float* z,
    std::uint32_t z_stride, const float* alpha_beta, const float* conv_w,
    const float* a, const float* dt, const float* norm_w, float* conv_state,
    float* conv_out, float* qn, float* kn, float* raw, float* state, float* out,
    void* out_q8_1, RollbackRows state_snapshots, RollbackRows conv_snapshots,
    std::uint32_t n_tokens, std::uint32_t k_heads, std::uint32_t v_heads,
    float eps, GdnFusedState* st, GdnPending pending) {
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

  if constexpr (ab_tokens != 0) {
    if (block < ab_blocks) {
      const std::uint32_t row = block * kWaves + threadIdx.x / warpSize;
      if (row < 2 * v_heads) {
        SmallGemmRow<ab_type, ab_tokens, true>(
            ab_w, ab_x, ab_out, 2 * v_heads, ab_k, row, threadIdx.x % warpSize);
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
    const std::uint32_t conv_keep = keep != 0 ? keep
                                    : pending.chain != nullptr
                                        ? pending.chain->conv
                                        : 0;
    const float* history =
        conv_keep != 0 ? pending.conv_rows->rows[conv_keep - 1] : conv_state;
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
      const float alpha = alpha_beta[t * 2 * v_heads + h + ab_lane];
      const float beta = alpha_beta[t * 2 * v_heads + v_heads + h + ab_lane];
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
            if (j == 0) {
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

  // GdnEpilogueKernel<false>, F32 rows (and their Q8_1 rows).
  FusedWait(&st->done[2], gdn_blocks);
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
    const float* zrow = z + (row / v_heads) * z_stride + (row % v_heads) * d;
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
                   GdnAlphaBeta projection, GdnPending pending) {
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
    // Prompt passes run the chunked gated delta rule (GdnChunkKernel). Its
    // chunks start at each pass, so a row's bytes can depend on how a prompt
    // is split into passes, within tolerance (gdn_ops_test CheckSplitPasses).
    if (out_q8 != nullptr) {
      launch(GdnChunkKernel<GdnOutput::kQ8>);
    } else if (out_half != nullptr) {
      launch(GdnChunkKernel<GdnOutput::kHalf>);
    } else if (out_q8_1_rows != nullptr) {
      launch(GdnChunkKernel<GdnOutput::kF32Q8_1>);
    } else {
      launch(GdnChunkKernel<GdnOutput::kF32>);
    }
    return true;
  }
  const unsigned waves = kThreads / 32;
  if (fused_decode) {
    const std::uint32_t blocks = channels / kThreads +
                                 (n_tokens * k_heads + waves - 1) / waves +
                                 v_heads * (kGdnDim * kGdnLanes / kThreads) +
                                 (n_tokens * v_heads + waves - 1) / waves;
    const auto launch = [&]<WeightType type, unsigned tokens>() {
      hipLaunchKernelGGL(
          (GdnDecodeFusedKernel<type, tokens>),
          dim3(blocks + (tokens != 0 ? (2 * v_heads + waves - 1) / waves : 0)),
          dim3(kThreads), 0, stream, projection.w, projection.x, projection.k,
          projection.out, qkv, qkv_stride, z, z_stride, alpha_beta, conv_w, a,
          dt, norm_w, conv_state, conv_scratch, qn, kn, raw, state, out,
          out_q8_1_rows, state_snapshots, conv_snapshots, n_tokens, k_heads,
          v_heads, eps, static_cast<GdnFusedState*>(fused_state), pending);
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

bool GatedDeltaNetBatch(const GdnBatchItem* items, std::uint32_t count,
                        std::uint32_t max_tokens, std::uint32_t active,
                        std::uint32_t qkv_stride, std::uint32_t z_stride,
                        const float* conv_w, const float* a, const float* dt,
                        const float* norm_w, std::uint32_t k_heads,
                        std::uint32_t v_heads, float eps, hipStream_t stream) {
  if (items == nullptr || count == 0 || count > 8 || max_tokens == 0 ||
      max_tokens > kSsmConvTokensPerThread)
    return false;
  const auto channels = (2 * k_heads + v_heads) * kGdnDim;
  constexpr auto waves = kThreads / 32;
  hipLaunchKernelGGL((SsmConv4Kernel<true, true>),
                     dim3(Blocks(channels), 1, count), dim3(kThreads), 0,
                     stream, nullptr, qkv_stride, conv_w, nullptr, nullptr,
                     max_tokens, channels, RollbackRows{}, items, active);
  hipLaunchKernelGGL(GdnPrepKernel<true>,
                     dim3((max_tokens * k_heads + waves - 1) / waves, 1, count),
                     dim3(kThreads), 0, stream, nullptr, nullptr, nullptr,
                     max_tokens * k_heads, k_heads, channels, eps, items,
                     active);
  hipLaunchKernelGGL(
      GdnKernel<true>, dim3(v_heads, kGdnDim / kGdnRowsPerBlock, count),
      dim3(kGdnRowsPerBlock * kGdnLanes), 0, stream, nullptr, nullptr, nullptr,
      nullptr, a, dt, nullptr, nullptr, RollbackRows{}, max_tokens, k_heads,
      v_heads, items, active, GdnCheckpoint{});
  hipLaunchKernelGGL(GdnEpilogueKernel<true>,
                     dim3((max_tokens * v_heads + waves - 1) / waves, 1, count),
                     dim3(kThreads), 0, stream, nullptr, nullptr, z_stride,
                     norm_w, nullptr, nullptr, nullptr, max_tokens * v_heads,
                     v_heads, eps, items, active, nullptr);
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::qwen4exp::rocm
