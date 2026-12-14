#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

// qwen4exp kernels: q/gate unpacking, RoPE, KV stores, the QSA indexer and
// block selection, and full attention (WMMA). They follow the layouts and
// operator formulas in reference.cpp.

namespace gufo::models::qwen4exp::rocm {

namespace {

/// Row t of a batch launch: its session's position and local row index.
/// Single-session launches (kRows false) keep their own arguments.
template<bool kRows>
__device__ __forceinline__ std::uint32_t BatchPosition(
    AttentionBatchTable table, const std::uint32_t* start_pos,
    std::uint32_t t) {
  if constexpr (kRows) {
    const AttentionBatchRow row = table.rows[t];
    return *row.start_pos + row.local;
  } else {
    return *start_pos + t;
  }
}

__global__ void UnpackQGateKernel(const float* qg, std::uint32_t qg_stride,
                                  float* q, float* gate, float* k, float* v,
                                  std::uint32_t heads, std::uint32_t d,
                                  std::uint32_t kv_width) {
  const std::uint32_t t = blockIdx.x;
  const std::size_t width = static_cast<std::size_t>(heads) * d;
  const float* row = qg + static_cast<std::size_t>(t) * qg_stride;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const std::uint32_t h = i / d;
    const std::uint32_t j = i % d;
    q[t * width + i] = row[h * 2 * d + j];
    gate[t * width + i] = row[h * 2 * d + d + j];
  }
  // A stacked [q|gate ; k ; v] projection carries k and v after the heads.
  if (k != nullptr) {
    for (std::size_t i = threadIdx.x; i < kv_width; i += blockDim.x) {
      k[t * kv_width + i] = row[2 * width + i];
      v[t * kv_width + i] = row[2 * width + kv_width + i];
    }
  }
}

// Keep each head's original eight-wave reduction. Heads in a block share
// rotary angles; normalization statistics remain independent.
template<std::uint32_t kHeadsPerBlock, bool kYarn, bool kRows = false>
__global__ void PrepareAttentionKernel(
    const float* __restrict__ packed, std::uint32_t stride,
    const float* __restrict__ q_gamma, const float* __restrict__ k_gamma,
    float* __restrict__ q, float* __restrict__ gate,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t rotary, const std::uint32_t* start_pos, float theta,
    float eps, const qwen::vision::DeviceRope* rope,
    [[maybe_unused]] YarnRope yarn,
    [[maybe_unused]] AttentionBatchTable table = {}) {
  __shared__ float partial[kHeadsPerBlock][8];
  __shared__ float norm[kHeadsPerBlock][256];
  const std::uint32_t t = blockIdx.x, first = blockIdx.y * kHeadsPerBlock,
                      tid = threadIdx.x;
  const std::uint32_t pos = BatchPosition<kRows>(table, start_pos, t);
  if constexpr (kRows) {
    const AttentionBatchSession& session =
        table.sessions[table.rows[t].session];
    k_cache = session.k_cache;
    v_cache = session.v_cache;
  }
  const std::uint32_t lane = tid % 32, wave = tid / 32;
  const std::uint32_t live = min(kHeadsPerBlock, heads + kv_heads - first);
  const std::size_t width = std::size_t(heads) * d,
                    kv_width = std::size_t(kv_heads) * d;
  const float* row = packed + std::size_t(t) * stride;
  float values[kHeadsPerBlock];
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    values[j] = j < live && tid < d
                    ? row[(query ? head * 2 * d : 2 * width + head * d) + tid]
                    : 0.0f;
    float ss = values[j] * values[j];
    // Match the separate RMS kernel's rounded square before its reduction.
    // Otherwise fast-math can contract it with the first shuffle addition.
    asm volatile("" : "+v"(ss));
    ss = WaveSum(ss);
    if (lane == 0)
      partial[j][wave] = ss;
  }
  __syncthreads();
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    if (j >= live)
      continue;
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    float total = 0.0f;
    for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w)
      total += partial[j][w];
    const float scale = rsqrtf(total / static_cast<float>(d) + eps);
    const float* gamma = query ? q_gamma : k_gamma;
    if (tid < d) {
      norm[j][tid] = values[j] * scale * (gamma != nullptr ? gamma[tid] : 1.0f);
      if (query)
        gate[std::size_t(t) * width + head * d + tid] =
            row[head * 2 * d + d + tid];
      else
        v_cache[std::size_t(pos) * kv_width + head * d + tid] =
            __float2half(row[2 * width + kv_width + head * d + tid]);
    }
  }
  __syncthreads();
  const std::uint32_t half = rotary / 2;
  float sine = 0.0f, cosine = 0.0f;
  if (tid < half) {
    float freq = powf(
        theta, -2.0f * static_cast<float>(tid) / static_cast<float>(rotary));
    if constexpr (kYarn)
      freq = YarnFrequency(freq, tid, yarn);
    qwen::vision::RopeSinCos(qwen::vision::RopePosition(rope, pos, tid) * freq,
                             &sine, &cosine);
    if constexpr (kYarn)
      YarnScale(sine, cosine, yarn);
  }
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    if (j >= live)
      continue;
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    if (tid < half) {
      const float a = norm[j][tid], b = norm[j][tid + half];
      const float lo = __fmaf_rn(a, cosine, -__fmul_rn(b, sine)),
                  hi = __fmaf_rn(a, sine, __fmul_rn(b, cosine));
      if (query) {
        q[std::size_t(t) * width + head * d + tid] = lo;
        q[std::size_t(t) * width + head * d + tid + half] = hi;
      } else {
        k_cache[std::size_t(pos) * kv_width + head * d + tid] =
            __float2half(lo);
        k_cache[std::size_t(pos) * kv_width + head * d + tid + half] =
            __float2half(hi);
      }
    }
    if (tid >= rotary && tid < d) {
      if (query)
        q[std::size_t(t) * width + head * d + tid] = norm[j][tid];
      else
        k_cache[std::size_t(pos) * kv_width + head * d + tid] =
            __float2half(norm[j][tid]);
    }
  }
}

template<bool kYarn, bool kRows = false>
__global__ void RopeKernel(float* x, std::uint32_t heads, std::uint32_t d,
                           std::uint32_t rotary_dim,
                           const std::uint32_t* start_pos, float theta,
                           const qwen::vision::DeviceRope* rope,
                           [[maybe_unused]] YarnRope yarn,
                           [[maybe_unused]] AttentionBatchTable table = {}) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t pos = BatchPosition<kRows>(table, start_pos, t);
  const std::uint32_t half = rotary_dim / 2;
  for (std::uint32_t idx = threadIdx.x; idx < heads * half; idx += blockDim.x) {
    const std::uint32_t h = idx / half;
    const std::uint32_t i = idx % half;
    float* v = x + (static_cast<std::size_t>(t) * heads + h) * d;
    float freq = powf(
        theta, -2.0f * static_cast<float>(i) / static_cast<float>(rotary_dim));
    if constexpr (kYarn)
      freq = YarnFrequency(freq, i, yarn);
    float s = 0.0f;
    float c = 0.0f;
    qwen::vision::RopeSinCos(qwen::vision::RopePosition(rope, pos, i) * freq,
                             &s, &c);
    if constexpr (kYarn)
      YarnScale(s, c, yarn);
    const float a = v[i];
    const float b = v[i + half];
    if constexpr (kYarn) {
      // Explicit rounding, as in PrepareAttention and the GEMM epilogue:
      // fast-math may otherwise contract a * s + b * c either way round.
      v[i] = __fmaf_rn(a, c, -__fmul_rn(b, s));
      v[i + half] = __fmaf_rn(a, s, __fmul_rn(b, c));
    } else {
      v[i] = a * c - b * s;
      v[i + half] = a * s + b * c;
    }
  }
}

__global__ void StoreKvKernel(const float* src, __half* cache,
                              std::uint32_t row_dim,
                              const std::uint32_t* start_pos) {
  const std::uint32_t t = blockIdx.x;
  for (std::uint32_t i = threadIdx.x; i < row_dim; i += blockDim.x) {
    cache[static_cast<std::size_t>(*start_pos + t) * row_dim + i] =
        __float2half(src[static_cast<std::size_t>(t) * row_dim + i]);
  }
}

template<bool kRows = false>
__global__ void StoreRowsKernel(
    const float* src, float* dst, std::uint32_t row_dim,
    const std::uint32_t* start_pos, std::uint32_t capacity,
    [[maybe_unused]] AttentionBatchTable table = {}) {
  const std::uint32_t t = blockIdx.x;
  if constexpr (kRows)
    dst = table.sessions[table.rows[t].session].ring;
  const std::uint32_t row =
      BatchPosition<kRows>(table, start_pos, t) & (capacity - 1);
  for (std::uint32_t i = threadIdx.x; i < row_dim; i += blockDim.x) {
    dst[static_cast<std::size_t>(row) * row_dim + i] =
        src[static_cast<std::size_t>(t) * row_dim + i];
  }
}

/// grid: the most blocks a batch can complete. Block b pools raw keys
/// [b*ratio, (b+1)*ratio) once every one of them is stored, i.e. for
/// b in [*first_block, (*start_pos + n_tokens) / ratio).
template<bool kYarn, bool kRows = false>
__global__ void PoolBlocksKernel(
    const float* raw, const float* gamma, __half* blocks,
    const std::uint32_t* first_block, const std::uint32_t* start_pos,
    std::uint32_t n_tokens, std::uint32_t ratio, std::uint32_t dim,
    std::uint32_t rotary_dim, float theta, float eps, std::uint32_t capacity,
    const qwen::vision::DeviceRope* rope, [[maybe_unused]] YarnRope yarn,
    [[maybe_unused]] AttentionBatchTable table = {}) {
  __shared__ float v[256];
  __shared__ float shared[32];
  if constexpr (kRows) {
    // grid.y: the session. A session's own launch would have had
    // pool_blocks workgroups.
    const AttentionBatchSession& session = table.sessions[blockIdx.y];
    if (blockIdx.x >= session.pool_blocks)
      return;
    raw = session.ring;
    blocks = session.blocks;
    first_block = session.first_block;
    start_pos = session.start_pos;
    n_tokens = session.n_tokens;
  }
  const std::uint32_t b = *first_block + blockIdx.x;
  if (b >= (*start_pos + n_tokens) / ratio) {
    return;
  }
  const std::uint32_t i = threadIdx.x;
  float mean = 0.0f;
  if (i < dim) {
    for (std::uint32_t r = 0; r < ratio; ++r) {
      const std::uint32_t row = (b * ratio + r) & (capacity - 1);
      mean += raw[static_cast<std::size_t>(row) * dim + i];
    }
    mean /= static_cast<float>(ratio);
  }
  const float ss = BlockSum(i < dim ? mean * mean : 0.0f, shared);
  const float scale = rsqrtf(ss / static_cast<float>(dim) + eps);
  if (i < dim) {
    v[i] = mean * scale * gamma[i];
  }
  __syncthreads();
  const std::uint32_t half = rotary_dim / 2;
  float outv = i < dim ? v[i] : 0.0f;
  if (i < rotary_dim) {
    const std::uint32_t p = i < half ? i : i - half;
    float freq = powf(
        theta, -2.0f * static_cast<float>(p) / static_cast<float>(rotary_dim));
    if constexpr (kYarn)
      freq = YarnFrequency(freq, p, yarn);
    float s = 0.0f;
    float c = 0.0f;
    qwen::vision::RopeSinCos(
        qwen::vision::RopePosition(rope, b * ratio, p) * freq, &s, &c);
    if constexpr (kYarn)
      YarnScale(s, c, yarn);
    const float a = v[p];
    const float bb = v[p + half];
    outv = i < half ? a * c - bb * s : a * s + bb * c;
  }
  if (i < dim) {
    blocks[static_cast<std::size_t>(b) * dim + i] = __float2half_rn(outv);
  }
}

// Dynamic YaRN: turns cached post-RoPE keys written under `from` into the keys
// `to` would have written. Each pair recomputes both rounded angles exactly as
// the writing kernels do (base frequency, YarnFrequency, RopeSinCos of the rope
// position, YarnScale), inverts the old scaled rotation and applies the new
// one. Row r of `source` sits at rope position (first_row + r) * pos_stride;
// `destination` may alias it.
template<bool kFrom, bool kTo>
__global__ void RerotateKeysKernel(
    const __half* source, __half* destination, std::uint32_t first_row,
    std::uint32_t row_width, std::uint32_t head_dim, std::uint32_t rotary,
    std::uint32_t pos_stride, float theta, const qwen::vision::DeviceRope* rope,
    [[maybe_unused]] YarnRope from, [[maybe_unused]] YarnRope to) {
  const std::uint32_t r = blockIdx.x, h = blockIdx.y, p = threadIdx.x;
  const std::uint32_t half = rotary / 2;
  const float base =
      powf(theta, -2.0f * static_cast<float>(p) / static_cast<float>(rotary));
  const float position =
      qwen::vision::RopePosition(rope, (first_row + r) * pos_stride, p);
  float fa = base, fb = base;
  if constexpr (kFrom)
    fa = YarnFrequency(base, p, from);
  if constexpr (kTo)
    fb = YarnFrequency(base, p, to);
  float sa = 0.0f, ca = 0.0f, sb = 0.0f, cb = 0.0f;
  qwen::vision::RopeSinCos(position * fa, &sa, &ca);
  qwen::vision::RopeSinCos(position * fb, &sb, &cb);
  if constexpr (kFrom)
    YarnScale(sa, ca, from);
  if constexpr (kTo)
    YarnScale(sb, cb, to);
  const std::size_t offset = static_cast<std::size_t>(r) * row_width +
                             static_cast<std::size_t>(h) * head_dim;
  const __half* x = source + offset;
  __half* y = destination + offset;
  const float lo = __half2float(x[p]), hi = __half2float(x[p + half]);
  const float norm = ca * ca + sa * sa;
  const float a = (lo * ca + hi * sa) / norm;
  const float b = (hi * ca - lo * sa) / norm;
  y[p] = __float2half_rn(__fmaf_rn(a, cb, -__fmul_rn(b, sb)));
  y[p + half] = __float2half_rn(__fmaf_rn(a, sb, __fmul_rn(b, cb)));
  for (std::uint32_t i = rotary + p; i < head_dim; i += half)
    y[i] = x[i];
}

// Keep indexer queries in F32: narrowing them before ranking can swap blocks
// at the selection boundary. A thread scores one key, reusing it across all
// four heads. Preserve the original wave32 F32 accumulation and reduction
// tree: even tiny changes can exchange blocks at the top-k boundary.
constexpr std::uint32_t kSelectHeads = 4;

constexpr std::uint32_t kSelectDim = 128;

// F16 fragments are used by attention and projection kernels below.
__device__ __forceinline__ v16h LoadFrag(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

/// SelectScoreKernel's score of key block `b` for one query row (kSelectHeads
/// x kSelectDim F32 values). SelectMarkKernel<.., true> rescores boundary
/// blocks with the same function, so both produce bitwise the same sums.
__device__ __forceinline__ float SelectScoreBlock(const float* row_query,
                                                  const __half* blocks,
                                                  std::uint32_t b) {
#pragma clang fp reassociate(off)
  // Load both stored halves together. Unpacking preserves their exact F32
  // values while avoiding a separate narrow memory load for each component.
  std::uint32_t key[kSelectDim / 2];
#pragma unroll
  for (unsigned i = 0; i < kSelectDim / 2; ++i)
    key[i] = reinterpret_cast<const std::uint32_t*>(
        blocks)[std::size_t{b} * kSelectDim / 2 + i];
  float total = 0.0F;
#if __clang_major__ >= 23
  // Newer LLVM versions hoist queries from all four unrolled heads,
  // overflowing the scalar register file. LLVM 23 also spills into private
  // memory. Keep one head live without changing the FMA or reduction order.
#pragma unroll 1
#else
#pragma unroll
#endif
  for (unsigned h = 0; h < kSelectHeads; ++h) {
    __builtin_amdgcn_sched_barrier(0);
    const auto* query = row_query + std::size_t{h} * kSelectDim;
    float partial[32];
#pragma unroll
    for (unsigned lane = 0; lane < 32; ++lane) {
      float dot = 0.0F;
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) {
        const auto bits = static_cast<unsigned short>(
            key[(lane + i * 32) / 2] >> ((lane & 1) * 16));
        dot = fmaf(query[lane + i * 32], __half2float(__ushort_as_half(bits)),
                   dot);
      }
      partial[lane] = dot;
      // Bound query-load hoisting: keeping all 128 scalar values live spills
      // registers on gfx1151. Scheduling groups retain every FMA and sum.
      if ((lane + 1) % 16 == 0)
        __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (unsigned delta = 16; delta; delta >>= 1) {
#pragma unroll
      for (unsigned lane = 0; lane < delta; ++lane)
        partial[lane] += partial[lane + delta];
    }
    total += fmaxf(partial[0], 0.0F);
  }
  return total;
}

template<bool kRows = false>
__global__ void SelectScoreKernel(
    const float* q, const __half* blocks, float* scores, std::uint32_t n_tokens,
    const std::uint32_t* start_pos, std::uint32_t first_token,
    std::uint32_t ratio, std::uint32_t budget, std::uint32_t max_blocks,
    [[maybe_unused]] AttentionBatchTable table = {}) {
#pragma clang fp reassociate(off)
  const auto t0 = blockIdx.x;
  if constexpr (kRows)
    blocks = table.sessions[table.rows[t0].session].blocks;
  const auto complete =
      (BatchPosition<kRows>(table, start_pos, t0) + first_token + 1) / ratio;
  const auto b = blockIdx.y * blockDim.x + threadIdx.x;
  // The position comes from the device, the row size from the host: a block
  // past max_blocks has no score slot in this row.
  if (t0 >= n_tokens || complete <= budget || b >= complete || b >= max_blocks)
    return;
  const float total = SelectScoreBlock(
      q + std::size_t{t0} * kSelectHeads * kSelectDim, blocks, b);
  scores[std::size_t{t0} * max_blocks + b] = total;
}

// Indexer scores on the matrix cores, for prompt passes (SelectBlocks picks it
// above 8 rows; decode and draft verification keep SelectScoreKernel). A
// workgroup takes 32 rows (8 waves x 16 query rows: 4 rows x 4 heads) and
// sweeps up to kSelChunks x 128 key blocks staged through LDS. Queries enter as
// one f16 product, accumulated in f32: within about 5e-3 (relative) of
// SelectScoreKernel's F32 sums, not bit-identical (blocks at the top-k boundary
// can swap). Each row's arithmetic is the same however rows are grouped into
// launches. SelectMarkKernel<.., true> restores the exact selection: the last
// row tile also records each key dimension's largest magnitude (F16 bits) in
// key_max, which bounds every score's error (see kSelErrAcc).
constexpr std::uint32_t kSelTok = 32;
constexpr std::uint32_t kSelKeys = 128;
constexpr std::uint32_t kSelKStride = kSelectDim + 8;
constexpr std::uint32_t kSelChunks = 8;

__global__ __launch_bounds__(256) void SelectScoreWmmaKernel(
    const float* q, const __half* blocks, float* scores, std::uint32_t n_tokens,
    const std::uint32_t* start_pos, std::uint32_t first_token,
    std::uint32_t ratio, std::uint32_t budget, std::uint32_t max_blocks,
    std::uint32_t grid_blocks, std::uint32_t* key_max) {
  __shared__ __attribute__((aligned(16))) __half k_lds[kSelKeys * kSelKStride];
  __shared__ std::uint32_t dim_max[kSelectDim];
  // The last row tile stages every key any row of this launch scores.
  const bool track_max = blockIdx.x + 1 == gridDim.x;
  if (track_max && threadIdx.x < kSelectDim)
    dim_max[threadIdx.x] = 0;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const std::uint32_t tok0 = blockIdx.x * kSelTok;
  const std::uint32_t start = *start_pos + first_token;
  // A fragment: lane sub holds query row sub = (token sub / 4, head sub % 4).
  const std::uint32_t row_tok = tok0 + wave * 4U + sub / 4U;
  const bool row_live = row_tok < n_tokens;
  const float* q_row =
      q + ((static_cast<std::size_t>(row_live ? row_tok : 0) * kSelectHeads) +
           (sub % 4U)) *
              kSelectDim;
  v16h qh[kSelectDim / 16];
#pragma unroll
  for (std::uint32_t ks = 0; ks < kSelectDim / 16; ++ks) {
#pragma unroll
    for (std::uint32_t j = 0; j < 16; j += 4) {
      const float4 v =
          row_live ? *reinterpret_cast<const float4*>(q_row + (ks * 16) + j)
                   : float4{0, 0, 0, 0};
      const float f[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (std::uint32_t u = 0; u < 4; ++u) {
        qh[ks][j + u] = static_cast<_Float16>(f[u]);
      }
    }
  }
  const std::uint32_t last_tok = min(tok0 + kSelTok, n_tokens) - 1U;
  const std::uint32_t limit =
      min(min((start + last_tok + 1U) / ratio, max_blocks), grid_blocks);
  const std::uint32_t key_base = blockIdx.y * kSelKeys * kSelChunks;
  for (std::uint32_t c = 0; c < kSelChunks; ++c) {
    const std::uint32_t k0 = key_base + (c * kSelKeys);
    if (k0 >= limit)
      break;  // uniform over the workgroup
    __syncthreads();
    for (std::uint32_t i = tid; i < kSelKeys * (kSelectDim / 8); i += 256) {
      const std::uint32_t kb = i / (kSelectDim / 8);
      const std::uint32_t part = i % (kSelectDim / 8);
      uint4 v = {0, 0, 0, 0};
      if (k0 + kb < limit)
        v = reinterpret_cast<const uint4*>(
            blocks + (static_cast<std::size_t>(k0 + kb) * kSelectDim))[part];
      *reinterpret_cast<uint4*>(&k_lds[(kb * kSelKStride) + (part * 8)]) = v;
      if (track_max) {
        // F16 magnitude bits order like their values (NaN above infinity).
        const std::uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (std::uint32_t j = 0; j < 4; ++j) {
          atomicMax(&dim_max[(part * 8) + (2 * j)], w[j] & 0x7FFFU);
          atomicMax(&dim_max[(part * 8) + (2 * j) + 1], (w[j] >> 16) & 0x7FFFU);
        }
      }
    }
    __syncthreads();
#pragma unroll 1
    for (std::uint32_t ct = 0; ct < kSelKeys / 16; ++ct) {
      v8f acc = {};
      const __half* kr = k_lds + (((ct * 16) + sub) * kSelKStride);
#pragma unroll
      for (std::uint32_t ks = 0; ks < kSelectDim / 16; ++ks) {
        const v16h kf = LoadFrag(kr + (ks * 16));
        acc = Wmma(qh[ks], kf, acc);
      }
      // D fragment: acc[i] is row 2i + half_id, column sub. Token t holds
      // rows 4t..4t+3 (its four heads): two in each half of the wave.
      const std::uint32_t b = k0 + (ct * 16) + sub;
#pragma unroll
      for (std::uint32_t t = 0; t < 4; ++t) {
        float part_sum =
            fmaxf(acc[2 * t], 0.0F) + fmaxf(acc[(2 * t) + 1], 0.0F);
        part_sum += __shfl_xor(part_sum, 16, 32);
        const std::uint32_t tok = tok0 + (wave * 4U) + t;
        if (half_id == 0 && tok < n_tokens) {
          const std::uint32_t complete = (start + tok + 1U) / ratio;
          if (complete > budget && b < complete && b < max_blocks)
            scores[(static_cast<std::size_t>(tok) * max_blocks) + b] = part_sum;
        }
      }
    }
  }
  if (track_max) {
    __syncthreads();
    if (threadIdx.x < kSelectDim)
      atomicMax(&key_max[threadIdx.x], dim_max[threadIdx.x]);
  }
}

// Error bound of SelectScoreWmmaKernel against SelectScoreKernel, per head:
// |wmma - exact| <= sum_i (|q_i - f16(q_i)| + kSelErrAcc |q_i| + kSelErrAbs)
// kmax_i, where kmax_i bounds key dimension i. The first term is the F16
// query's own rounding; F16 x F16 products are exact in F32; each side's F32
// accumulation of 128 products, its head ReLU and the four-head sum add below
// 160 * 2^-24 relative even if the matrix cores truncate, under 270 * 2^-24.
// kSelErrAcc = 2^-15 keeps a margin over both.
constexpr float kSelErrAcc = 1.0F / 32768.0F;
constexpr float kSelErrAbs = 1.0F / 16777216.0F;
// Rows whose boundary band exceeds this many blocks rescore it in place and
// rank the whole row again.
constexpr std::uint32_t kSelBand = 1024;
// F16 queries overflow at 65520; rows reaching this magnitude rescore exactly.
constexpr float kSelQueryLimit = 65504.0F;

// Query rows staged for SelectScoreHead: one padding float per head keeps the
// four heads read together on distinct LDS banks.
constexpr std::uint32_t kSelQueryStride = kSelectDim + 1;

/// One head's ReLU term of SelectScoreBlock, with bitwise the same F32
/// operations: summing the four heads' terms onto 0 in head order reproduces
/// SelectScoreBlock's total. The pairwise tree (partial[l] += partial[l + d]
/// for d = 16 .. 1) is evaluated depth first, so few partial sums are live:
/// SelectMarkKernel keeps its occupancy.
__device__ __forceinline__ float SelectScoreHead(const float* query,
                                                 const __half* key) {
#pragma clang fp reassociate(off)
  const auto leaf = [&](unsigned lane) {
    float dot = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      dot = fmaf(query[lane + i * 32], __half2float(key[lane + i * 32]), dot);
    return dot;
  };
  const auto s16 = [&](unsigned l) { return leaf(l) + leaf(l + 16); };
  const auto s8 = [&](unsigned l) {
    const float a = s16(l);
    __builtin_amdgcn_sched_barrier(0);
    const float b = s16(l + 8);
    __builtin_amdgcn_sched_barrier(0);
    return a + b;
  };
  const auto s4 = [&](unsigned l) {
    const float a = s8(l);
    __builtin_amdgcn_sched_barrier(0);
    const float b = s8(l + 4);
    __builtin_amdgcn_sched_barrier(0);
    return a + b;
  };
  const float s2_0 = s4(0) + s4(2);
  const float s2_1 = s4(1) + s4(3);
  return fmaxf(s2_0 + s2_1, 0.0F);
}

/// Per-thread share of a row's score error bound (see kSelErrAcc), reduced
/// per wave into wave_sums; infinite for rows the matrix cores cannot score.
/// Also stages the row's queries for SelectScoreHead. Issued before the
/// threshold search so its loads overlap it.
template<std::uint32_t kBlock>
__device__ void StageRowBound(const float* row_q, const std::uint32_t* key_max,
                              float* query, float* wave_sums) {
  float bound = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < kSelectHeads * kSelectDim;
       i += kBlock) {
    const float value = row_q[i];
    query[(i / kSelectDim * kSelQueryStride) + (i % kSelectDim)] = value;
    const float a = fabsf(value);
    // The F16 query's own rounding error, then the accumulation terms.
    const float rounding =
        fabsf(value - static_cast<float>(static_cast<_Float16>(value)));
    const std::uint32_t bits = key_max[i % kSelectDim];
    const float k_mag =
        bits >= 0x7C00U
            ? INFINITY
            : __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
    bound += a < kSelQueryLimit
                 ? (rounding + (kSelErrAcc * a) + kSelErrAbs) * k_mag
                 : INFINITY;
  }
#pragma unroll
  for (int offset = 16; offset != 0; offset >>= 1)
    bound += XorLane(bound, offset);
  if ((threadIdx.x & 31U) == 0)
    wave_sums[threadIdx.x >> 5U] = bound;
}

/// SelectMarkKernel<.., true>'s band repair for one row (see there). Writes
/// the mask words and returns true, or, when the band exceeds kSelBand blocks,
/// stores the band's exact scores, clears the words and returns false.
template<std::uint32_t kBlock>
__device__ bool RepairSelection(std::uint32_t* words, float* row_scores,
                                const float* query, const __half* blocks,
                                std::uint32_t complete, std::uint32_t budget,
                                std::uint32_t threshold, std::uint32_t* band,
                                float* band_score, float* wave_sums,
                                std::uint32_t* band_count,
                                std::uint32_t* high_count, bool aligned) {
  // StageRowBound's wave sums; the threshold search synchronized since.
  float bound = 0.0F;
  for (std::uint32_t w = 0; w < kBlock / 32; ++w)
    bound += wave_sums[w];
  // Twice the per-score bound, widened for the bound's own F32 rounding.
  const float width = 2.0F * 1.001F * bound;
  const float center = __uint_as_float(threshold);
  float lo = center - width;
  float hi = center + width;
  if (!(width <= 3.0e38F)) {
    lo = -INFINITY;
    hi = INFINITY;
  }
  std::uint32_t highs = 0;
  const auto classify = [&](float v, std::uint32_t b, std::uint32_t& bits) {
    if (v > hi) {
      bits |= 1U << (b % 32);
    } else if (v >= lo) {
      const std::uint32_t slot = atomicAdd(band_count, 1U);
      if (slot < kSelBand)
        band[slot] = b;
    }
  };
  for (std::uint32_t w = threadIdx.x; w * 32 < complete; w += kBlock) {
    const std::uint32_t b0 = w * 32;
    std::uint32_t bits = 0;
    if (b0 + 31 < complete && aligned) {
      float4 v[8];
#pragma unroll
      for (std::uint32_t j = 0; j < 8; ++j)
        v[j] = reinterpret_cast<const float4*>(row_scores + b0)[j];
#pragma unroll
      for (std::uint32_t j = 0; j < 8; ++j) {
        classify(v[j].x, b0 + (4 * j), bits);
        classify(v[j].y, b0 + (4 * j) + 1, bits);
        classify(v[j].z, b0 + (4 * j) + 2, bits);
        classify(v[j].w, b0 + (4 * j) + 3, bits);
      }
    } else {
      for (std::uint32_t j = 0; j < 32 && b0 + j < complete; ++j)
        classify(row_scores[b0 + j], b0 + j, bits);
    }
    words[w] = bits;
    highs += __popc(bits);
  }
  if (highs != 0)
    atomicAdd(high_count, highs);
  __syncthreads();
  const std::uint32_t m = *band_count;
  if (m <= kSelBand) {
    // Four lanes per block, one head each, summed in head order.
    const std::uint32_t head = threadIdx.x % kSelectHeads;
    const std::uint32_t group = threadIdx.x & ~(kSelectHeads - 1);
    for (std::uint32_t i0 = 0; i0 < m; i0 += kBlock / kSelectHeads) {
      const std::uint32_t i = i0 + (threadIdx.x / kSelectHeads);
      const std::uint32_t b = band[min(i, m - 1)];
      const float term =
          SelectScoreHead(query + (head * kSelQueryStride),
                          blocks + (std::size_t{b} * kSelectDim));
      float total = 0.0F;
#pragma unroll
      for (std::uint32_t h = 0; h < kSelectHeads; ++h)
        total += __shfl(term, static_cast<int>((group + h) & 31U), 32);
      if (head == 0 && i < m) {
        band_score[i] = total;
        row_scores[b] = total;
      }
    }
    __syncthreads();
    // Fewer than `budget` scores exceed the threshold, so rank >= 1 remains.
    const std::uint32_t rank_limit = budget - *high_count;
    for (std::uint32_t i = threadIdx.x; i < m; i += kBlock) {
      const float s = band_score[i];
      const std::uint32_t b = band[i];
      std::uint32_t rank = 0;
      for (std::uint32_t j = 0; j < m; ++j) {
        const float other = band_score[j];
        rank += (other > s || (other == s && band[j] < b)) ? 1U : 0U;
      }
      if (rank < rank_limit)
        atomicOr(&words[b / 32], 1U << (b % 32));
    }
    return true;
  }
  for (std::uint32_t b = threadIdx.x; b < complete; b += kBlock) {
    const float v = row_scores[b];
    if (v >= lo && v <= hi) {
      float total = 0.0F;
      for (std::uint32_t h = 0; h < kSelectHeads; ++h)
        total += SelectScoreHead(query + (h * kSelQueryStride),
                                 blocks + (std::size_t{b} * kSelectDim));
      row_scores[b] = total;
    }
  }
  __threadfence_block();
  __syncthreads();
  for (std::uint32_t w = threadIdx.x; w * 32 < complete; w += kBlock)
    words[w] = 0;
  __syncthreads();
  return false;
}

/// Locate a descending histogram rank cooperatively over kBins bins with a
/// kBlock-thread block. Each thread owns consecutive bins (threads past the
/// bins own none); state receives the bin, its remaining rank and count.
template<std::uint32_t kBins, std::uint32_t kBlock>
__device__ void FindHistogramThreshold(const std::uint32_t* histogram,
                                       std::uint32_t wanted,
                                       std::uint32_t* wave_sums,
                                       std::uint32_t* state) {
  constexpr std::uint32_t kBinsPerThread = kBins >= kBlock ? kBins / kBlock : 1;
  static_assert(kBins % kBinsPerThread == 0, "bins split evenly");
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5;
  const bool owner = threadIdx.x < kBins / kBinsPerThread;
  const std::uint32_t first =
      owner ? kBins - 1 - threadIdx.x * kBinsPerThread : 0;
  std::uint32_t count = 0;
  if (owner) {
#pragma unroll
    for (std::uint32_t j = 0; j < kBinsPerThread; ++j)
      count += histogram[first - j];
  }
  std::uint32_t inclusive = count;
#pragma unroll
  for (std::uint32_t distance = 1; distance < 32; distance *= 2) {
    const std::uint32_t other = __shfl_up(inclusive, distance);
    if (lane >= distance)
      inclusive += other;
  }
  if (lane == 31)
    wave_sums[wave] = inclusive;
  __syncthreads();
  std::uint32_t before = inclusive - count;
  for (std::uint32_t w = 0; w < wave; ++w)
    before += wave_sums[w];
  if (owner && before < wanted && before + count >= wanted) {
    for (std::uint32_t j = 0; j < kBinsPerThread; ++j) {
      const std::uint32_t bin = first - j;
      const std::uint32_t bin_count = histogram[bin];
      if (before + bin_count >= wanted) {
        state[0] = bin;
        state[1] = wanted - before;
        state[2] = bin_count;
        break;
      }
      before += bin_count;
    }
  }
  __syncthreads();
}

/// Exact top-k over non-negative score bits. A sample chooses a histogram
/// window; a clipped threshold falls back to the full key range. At most
/// 4096 candidates are refined in LDS; larger bins use the original scores.
/// Every score participates, and the final mask keeps lowest-index ties.
/// Narrow batches use 1,024 threads per row: a single row's passes over its
/// scores are bound by how much one block keeps in flight.
/// kRepair ranks SelectScoreWmmaKernel's scores, then rescores with
/// SelectScoreBlock every block within twice the error bound of the
/// threshold. Blocks above that band are in the exact top-k and blocks below
/// it are out, so ranking the band by exact score (lowest index first among
/// ties) reproduces SelectScoreKernel's selection bit for bit. Band scores are
/// written back, so the stored scores rank to the returned mask.
template<std::uint32_t kBlock, bool kRepair = false, bool kRows = false>
__launch_bounds__(kBlock) __global__
    void SelectMarkKernel(std::uint32_t* mask, float* scores,
                          const std::uint32_t* start_pos,
                          std::uint32_t first_token, std::uint32_t ratio,
                          std::uint32_t budget, std::uint32_t mask_words,
                          std::uint32_t max_blocks, const float* q = nullptr,
                          const __half* blocks = nullptr,
                          const std::uint32_t* key_max = nullptr,
                          [[maybe_unused]] AttentionBatchTable table = {}) {
  __shared__ std::uint32_t candidates[4096];
  __shared__ std::uint32_t hist[256];
  __shared__ std::uint32_t candidate_count;
  __shared__ std::uint32_t wave_ties[kBlock / 32];
  __shared__ std::uint32_t state[3];  // threshold, remaining, bin count
  __shared__ std::uint32_t band_count;
  __shared__ std::uint32_t high_count;
  __shared__ float band_score[kRepair ? kSelBand : 1];
  __shared__ float wave_sums[kBlock / 32];
  __shared__ float row_query[kRepair ? kSelectHeads * kSelQueryStride : 1];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t pos =
      BatchPosition<kRows>(table, start_pos, t) + first_token;
  // Only max_blocks scores exist per row (see SelectScoreKernel).
  const std::uint32_t complete = min((pos + 1) / ratio, max_blocks);
  std::uint32_t* words = mask + static_cast<std::size_t>(t) * mask_words;
  for (std::uint32_t w = threadIdx.x; w < mask_words; w += blockDim.x) {
    words[w] = complete <= budget ? 0xFFFFFFFFu : 0u;
  }
  if (complete <= budget) {
    return;
  }
  const auto* sc = reinterpret_cast<const std::uint32_t*>(
      scores + static_cast<std::size_t>(t) * max_blocks);
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5;
  // Short rows already fit the original histogram cheaply.
  const bool windowed = complete >= 4096;
  std::uint32_t threshold = 0;
  std::uint32_t remaining = 0;
  const auto find_threshold = [&] {
    __syncthreads();  // a second search reuses the shared state
    std::uint32_t maximum = 0;
    if (windowed) {
      maximum = threadIdx.x < min(complete, kThreads) ? sc[threadIdx.x] : 0u;
#pragma unroll
      for (unsigned offset = 16; offset > 0; offset /= 2)
        maximum = max(maximum, XorLane(maximum, offset));
      if (lane == 0)
        wave_ties[wave] = maximum;
      __syncthreads();
      for (unsigned w = 0; w < kBlock / 32; ++w)
        maximum = max(maximum, wave_ties[w]);
    }
    // Finer bins reduce contention among scores with similar exponents.
    // The sample only places the window: clipped tails are still counted.
    unsigned prefix_bits = windowed ? 14 : 20;
    unsigned base =
        (maximum >> prefix_bits) > 2047 ? (maximum >> prefix_bits) - 2047 : 0;
    if (threadIdx.x == 0)
      candidate_count = 0;
    // Visit every score of the row. Aligned rows give each thread four
    // 16-byte loads per step, issued before any of them is used.
    const auto for_each_score = [&](auto&& visit) {
      constexpr std::uint32_t kLoads = 4;
      constexpr std::uint32_t kStep = kLoads * 4;
      for (std::uint32_t b = threadIdx.x * kStep; b < complete;
           b += blockDim.x * kStep) {
        if (b + kStep - 1 < complete && max_blocks % 4 == 0) {
          uint4 v[kLoads];
#pragma unroll
          for (std::uint32_t j = 0; j < kLoads; ++j)
            v[j] = *reinterpret_cast<const uint4*>(sc + b + (j * 4));
#pragma unroll
          for (std::uint32_t j = 0; j < kLoads; ++j) {
            visit(v[j].x);
            visit(v[j].y);
            visit(v[j].z);
            visit(v[j].w);
          }
        } else {
          for (std::uint32_t j = 0; j < kStep && b + j < complete; ++j)
            visit(sc[b + j]);
        }
      }
    };
    for (unsigned attempt = 0; attempt < 2; ++attempt) {
      for (unsigned i = threadIdx.x; i < 4096; i += blockDim.x)
        candidates[i] = 0;
      __syncthreads();
      const auto bin = [&](std::uint32_t value) {
        const auto key = value >> prefix_bits;
        return key > base ? min(key - base, 4095u) : 0u;
      };
      for_each_score(
          [&](std::uint32_t v) { atomicAdd(&candidates[bin(v)], 1u); });
      __syncthreads();
      FindHistogramThreshold<4096, kBlock>(candidates, budget, wave_ties,
                                           state);
      if (!windowed || attempt != 0 ||
          (state[0] != 4095 && (state[0] != 0 || base == 0)))
        break;
      // A clipped threshold needs a histogram over the full 32-bit keys.
      prefix_bits = 20;
      base = 0;
    }
    std::uint32_t prefix = (base + state[0]) << prefix_bits;
    remaining = state[1];
    // Reuse the first histogram as a bounded candidate list. If its bin is
    // larger, later radix passes read the original scores instead.
    const bool compact = state[2] <= 4096 && remaining != state[2];
    const std::uint32_t input_count = compact ? state[2] : complete;
    if (compact) {
      // Candidate order is irrelevant: only their values are refined.
      const auto keep = [&](std::uint32_t v) {
        if ((v & (~0u << prefix_bits)) == prefix)
          candidates[atomicAdd(&candidate_count, 1u)] = v;
      };
      for_each_score(keep);
      __syncthreads();
    }
    // A whole bin can be accepted as soon as its count fills the remaining
    // budget. Otherwise refine the remaining bits, at most eight per pass.
    for (unsigned bits = prefix_bits; bits > 0 && remaining != state[2];) {
      const unsigned digit_bits = min(bits, 8u);
      const std::uint32_t prefix_mask = ~0u << bits;
      bits -= digit_bits;
      const std::uint32_t radix_mask = (1u << digit_bits) - 1;
      if (threadIdx.x < 256)
        hist[threadIdx.x] = 0;
      __syncthreads();
      const auto count_digit = [&](std::uint32_t v) {
        if ((v & prefix_mask) == prefix)
          atomicAdd(&hist[(v >> bits) & radix_mask], 1u);
      };
      if (compact) {
        for (std::uint32_t b = threadIdx.x; b < input_count; b += blockDim.x)
          count_digit(candidates[b]);
      } else {
        for_each_score(count_digit);
      }
      __syncthreads();
      FindHistogramThreshold<256, kBlock>(hist, remaining, wave_ties, state);
      prefix |= state[0] << bits;
      remaining = state[1];
      __syncthreads();
    }
    threshold = prefix;
  };
  if constexpr (kRepair) {
    StageRowBound<kBlock>(q + std::size_t{t} * kSelectHeads * kSelectDim,
                          key_max, row_query, wave_sums);
    if (threadIdx.x == 0) {
      band_count = 0;
      high_count = 0;
    }
  }
  find_threshold();
  if constexpr (kRepair) {
    if (RepairSelection<kBlock>(words, scores + std::size_t{t} * max_blocks,

                                row_query, blocks, complete, budget, threshold,
                                candidates, band_score, wave_sums, &band_count,
                                &high_count, max_blocks % 4 == 0)) {
      return;
    }
    // The band overflowed: its exact scores are stored, rank them again.
    find_threshold();
  }
  // Blocks strictly above the threshold are in; the first `remaining` ties
  // in index order fill the budget. Ties are ranked with a wave ballot and
  // a per-chunk scan over the eight waves.
  if (remaining == state[2]) {
    // Every threshold tie fits (in particular, a unique threshold). No
    // prefix scan is needed: each thread writes complete mask words.
    for (std::uint32_t w = threadIdx.x; w * 32 < complete; w += blockDim.x) {
      const std::uint32_t b0 = w * 32;
      std::uint32_t bits = 0;
      if (b0 + 31 < complete && max_blocks % 4 == 0) {
#pragma unroll
        for (std::uint32_t j = 0; j < 32; j += 4) {
          const uint4 v = *reinterpret_cast<const uint4*>(sc + b0 + j);
          bits |= (v.x >= threshold ? 1u : 0u) << j;
          bits |= (v.y >= threshold ? 1u : 0u) << (j + 1);
          bits |= (v.z >= threshold ? 1u : 0u) << (j + 2);
          bits |= (v.w >= threshold ? 1u : 0u) << (j + 3);
        }
      } else {
        for (std::uint32_t j = 0; j < 32 && b0 + j < complete; ++j)
          bits |= (sc[b0 + j] >= threshold ? 1u : 0u) << j;
      }
      words[w] = bits;
    }
    return;
  }
  std::uint32_t ties_before = 0;
  for (std::uint32_t chunk = 0; chunk < complete; chunk += blockDim.x) {
    const std::uint32_t b = chunk + threadIdx.x;
    const std::uint32_t v = b < complete ? sc[b] : 0u;
    const bool tie = b < complete && v == threshold;
    if (b < complete && v > threshold) {
      atomicOr(&words[b / 32], 1u << (b % 32));
    }
    const std::uint64_t ballot = __ballot(tie);
    if (lane == 0) {
      wave_ties[wave] = static_cast<std::uint32_t>(__popcll(ballot));
    }
    __syncthreads();
    std::uint32_t before = ties_before;
    for (std::uint32_t w = 0; w < wave; ++w) {
      before += wave_ties[w];
    }
    before += static_cast<std::uint32_t>(
        __popcll(ballot & ((std::uint64_t{1} << lane) - 1)));
    if (tie && before < remaining) {
      atomicOr(&words[b / 32], 1u << (b % 32));
    }
    std::uint32_t chunk_ties = 0;
    for (std::uint32_t w = 0; w < kBlock / 32; ++w) {
      chunk_ties += wave_ties[w];
    }
    ties_before += chunk_ties;
    __syncthreads();
  }
}

/// grid n_tokens rows, block 256. Writes row t's selected complete blocks, in
/// ascending order, to lists[t * capacity ..] and their number to counts[t].
/// AttentionKernel would otherwise rebuild this list in every (head, split)
/// block, walking all of the row's mask words each time.
/// Invariant: a row has at most `capacity` selected blocks. SelectMarkKernel
/// marks at most budget = indexer_top_k / compress_ratio blocks per row and
/// the executor passes that budget as `capacity`, so the guards below never
/// trigger; they only keep a broken invariant from writing out of bounds.
template<bool kRows = false>
__global__ void CompactSelectionKernel(
    const std::uint32_t* mask, std::uint32_t mask_words,
    const std::uint32_t* start_pos, std::uint32_t ratio, std::uint32_t* lists,
    std::uint32_t* counts, std::uint32_t capacity,
    [[maybe_unused]] AttentionBatchTable table = {}) {
  // Each thread owns kWords consecutive mask words, so one pass covers
  // 256 * kWords * 32 blocks (131,072 tokens at ratio 4) and the loads are
  // issued together instead of one dependent window at a time.
  constexpr std::uint32_t kWords = 4;
  constexpr std::uint32_t kChunk = 256 * kWords;  // words per pass
  __shared__ std::uint32_t wave_total[8];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
  const std::uint32_t n_kv = BatchPosition<kRows>(table, start_pos, t) + 1;
  const std::uint32_t n_complete = n_kv / ratio;  // tail_start / ratio
  // The position comes from the device, the row size from the host: blocks
  // past mask_words have no mask bits and are not selected.
  const std::uint32_t n_words = min((n_complete + 31) / 32, mask_words);
  const std::uint32_t* words = mask + static_cast<std::size_t>(t) * mask_words;
  std::uint32_t* out = lists + static_cast<std::size_t>(t) * capacity;
  std::uint32_t written = 0;  // selected blocks of the earlier passes
  for (std::uint32_t c0 = 0; c0 < n_words; c0 += kChunk) {
    std::uint32_t bits[kWords];
    std::uint32_t count = 0;
#pragma unroll
    for (std::uint32_t j = 0; j < kWords; ++j) {
      const std::uint32_t w = c0 + (i * kWords) + j;
      bits[j] = w < n_words ? words[w] : 0u;
      // Only complete blocks are listed.
      if ((w + 1) * 32 > n_complete) {
        bits[j] &= w * 32 >= n_complete ? 0u : (1u << (n_complete % 32)) - 1u;
      }
      count += __popc(bits[j]);
    }
    std::uint32_t incl = count;
    for (std::uint32_t off = 1; off < 32; off <<= 1) {
      const std::uint32_t v = __shfl_up(incl, off);
      incl += lane >= off ? v : 0u;
    }
    if (lane == 31) {
      wave_total[wave] = incl;
    }
    __syncthreads();
    std::uint32_t base = 0;
    for (std::uint32_t w = 0; w < wave; ++w) {
      base += wave_total[w];
    }
    std::uint32_t total = 0;
    for (std::uint32_t w = 0; w < 8; ++w) {
      total += wave_total[w];
    }
    std::uint32_t slot = written + base + incl - count;
#pragma unroll
    for (std::uint32_t j = 0; j < kWords; ++j) {
      const std::uint32_t w = c0 + (i * kWords) + j;
      for (std::uint32_t b = bits[j]; b != 0; b &= b - 1) {
        if (slot < capacity) {
          out[slot] = (w * 32) + static_cast<std::uint32_t>(__builtin_ctz(b));
        }
        ++slot;
      }
    }
    written += total;
    __syncthreads();  // wave_total is rewritten by the next pass
  }
  if (i == 0) {
    counts[t] = min(written, capacity);
  }
}

/// grid (heads, queries), block 256 = head dim. Keys stream in tiles of 256
/// positions: lane j scores key j of the tile, then lane d accumulates
/// value column d with online softmax rescaling. In the sparse window the
/// tiles are gathered from the query's selected blocks (compacted through
/// LDS in windows of 1024 blocks, tiles cut across windows), so the key
/// work costs the budget rather than the context.
/// grid.z splits the key tiles round-robin across `gridDim.z` blocks; with
/// more than one split each block writes (max, sum, unnormalized acc) to
/// `partials[(t * heads + h) * splits + z]` and AttentionMergeKernel
/// combines them, otherwise the normalized row goes straight to `out`.
/// With `lists`/`counts` (CompactSelectionKernel's output, ratio 4 only) the
/// selected blocks are read from the ready-made list instead of being
/// compacted from the mask. The tiles are the same 64-block tiles dealt to the
/// splits in the same order, so the output is bitwise identical.
/// A row seeing at most `dense_extent` keys (a query before the token
/// budget) sweeps them densely even with a mask: the sparse walk attends the
/// incomplete tail block in a tile of its own, so the same position would
/// round differently alone and in a chain that crosses the budget.
template<std::uint32_t kGroup, bool kRows = false>
__global__ void AttentionKernel(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    float* partials, const std::uint32_t* start_pos, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
    const std::uint32_t* lists, const std::uint32_t* counts,
    std::uint32_t capacity, std::uint32_t dense_extent,
    [[maybe_unused]] AttentionBatchTable table = {}) {
  constexpr std::uint32_t kTile = 256;
  constexpr std::uint32_t kWindow = 1024;  // blocks compacted per pass
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t splits = gridDim.z;
  __shared__ float qs[kGroup][256];
  __shared__ float p[kGroup][kTile];
  __shared__ float shared[kGroup][8];
  __shared__ std::uint32_t keys[kTile];
  // Room for one carried partial tile at the model's ratio of 4 (under a
  // tile's worth of blocks). A whole tile of keys would push the kernel past
  // 16 KiB of LDS and cost a resident block per CU on multi-row calls; below
  // ratio 4 a partial tile too big to carry is attended in its window.
  constexpr std::uint32_t kCarry = kTile / 4;
  __shared__ std::uint32_t list[kWindow + kCarry];
  __shared__ std::uint32_t wave_total[8];
  // A block serves kGroup query heads of one KV head: every K and V row it
  // loads feeds each head's unchanged arithmetic.
  const std::uint32_t h0 = blockIdx.x * kGroup;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t pos = BatchPosition<kRows>(table, start_pos, t);
  if constexpr (kRows) {
    const AttentionBatchSession& session =
        table.sessions[table.rows[t].session];
    k_cache = session.k_cache;
    v_cache = session.v_cache;
  }
  const std::uint32_t kvh = h0 / (heads / kv_heads);
  const std::uint32_t n_kv = pos + 1;
  const std::uint32_t tail_start = (n_kv / ratio) * ratio;
  const std::uint32_t* words =
      mask == nullptr || n_kv <= dense_extent
          ? nullptr
          : mask + static_cast<std::size_t>(t) * mask_words;
  const float scale = rsqrtf(static_cast<float>(d));
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    qs[g][i] = i < d ? q[(static_cast<std::size_t>(t) * heads + h0 + g) * d + i]
                     : 0.0f;
  }
  __syncthreads();
  float m[kGroup];
  float l[kGroup];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }
  // Every wave accumulates its own 32 keys of each tile into a partial
  // context row (eight dims per lane); the partials are summed at the end.
  float acc[kGroup][8] = {};
  const std::size_t kv_stride = static_cast<std::size_t>(kv_heads) * d;
  const __half* k_head = k_cache + kvh * d;
  const __half* v_head = v_cache + kvh * d;

  // Rows are read eight contiguous halves per lane, one 16-byte load, so a
  // wave reads a whole 256-wide row at once. A wave issues the rows of
  // `kBatch` consecutive keys of its 32 before using any, so their loads
  // overlap instead of each waiting out its own latency. Empty lanes read
  // the last key's row and are never used; a batch with no key at all is
  // skipped (returns false).
  constexpr std::uint32_t kBatch = 8;
  const auto load_batch = [&](const __half* head, std::uint32_t base,
                              uint4* rows) {
    bool any = false;
#pragma unroll
    for (std::uint32_t b = 0; b < kBatch; ++b) {
      any = any || keys[base + b] < n_kv;
    }
    if (!any) {
      return false;
    }
#pragma unroll
    for (std::uint32_t b = 0; b < kBatch; ++b) {
      const std::uint32_t j = min(keys[base + b], n_kv - 1);
      rows[b] = *reinterpret_cast<const uint4*>(
          head + (static_cast<std::size_t>(j) * kv_stride) + (lane * 8));
    }
    return true;
  };
  const auto unpack8 = [](const uint4& packed, float* out8) {
    const auto* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h2[j]);
      out8[2 * j] = f.x;
      out8[2 * j + 1] = f.y;
    }
  };

  // One tile: lane i holds key position keys[i] (n_kv marks an empty lane).
  // Scores: wave w takes keys 32w..32w+31, a wave-wide dot product per key.
  // Values: the same split, eight dims per lane.
  // The block reductions of every head in one pass: each head keeps
  // BlockMax/BlockSum's order (lane tree, then waves in order).
  const auto group_max = [&](float* v) {
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v[g] = fmaxf(v[g], XorLane(v[g], offset));
      }
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g)
        shared[g][wave] = v[g];
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      float total = -INFINITY;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total = fmaxf(total, shared[g][w]);
      }
      v[g] = total;
    }
  };
  const auto group_sum = [&](float* v) {
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v[g] += XorLane(v[g], offset);
      }
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g)
        shared[g][wave] = v[g];
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      float total = 0.0f;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total += shared[g][w];
      }
      v[g] = total;
    }
  };

  // One tile: lane i holds key position keys[i] (n_kv marks an empty lane).
  // Scores: wave w takes keys 32w..32w+31, a wave-wide dot product per key.
  // Values: the same split, eight dims per lane.
  const auto tile_step = [&]() {
    float qv[kGroup][8];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (std::uint32_t j = 0; j < 8; ++j) {
        qv[g][j] = qs[g][(lane * 8) + j];
      }
    }
    float s_mine[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g)
      s_mine[g] = -INFINITY;
    for (std::uint32_t k0 = 0; k0 < 32; k0 += kBatch) {
      uint4 rows[kBatch];
      if (!load_batch(k_head, (wave * 32) + k0, rows)) {
        continue;
      }
#pragma unroll
      for (std::uint32_t b = 0; b < kBatch; ++b) {
        const std::uint32_t j = keys[(wave * 32) + k0 + b];
        float kv[8];
        unpack8(rows[b], kv);
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          // The lane's eight products in the order fast-math has always
          // summed them, spelled out so the scores stay bitwise.
          float dot = qv[g][7] * kv[7];
          dot = fmaf(qv[g][3], kv[3], dot);
          dot = fmaf(qv[g][5], kv[5], dot);
          dot = fmaf(qv[g][1], kv[1], dot);
          dot = fmaf(qv[g][6], kv[6], dot);
          dot = fmaf(qv[g][2], kv[2], dot);
          dot = fmaf(qv[g][4], kv[4], dot);
          dot = fmaf(qv[g][0], kv[0], dot);
          dot = WaveSum(dot);
          if (lane == k0 + b) {
            s_mine[g] = j < n_kv ? dot * scale : -INFINITY;
          }
        }
      }
    }
    float tile_max[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g)
      tile_max[g] = s_mine[g];
    group_max(tile_max);
    float rescale[kGroup];
    float tile_sum[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      const float m_new = fmaxf(m[g], tile_max[g]);
      rescale[g] = m[g] == -INFINITY ? 0.0f : __expf(m[g] - m_new);
      const float pj =
          s_mine[g] == -INFINITY ? 0.0f : __expf(s_mine[g] - m_new);
      p[g][i] = pj;
      tile_sum[g] = pj;
      m[g] = m_new;
    }
    group_sum(tile_sum);
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      l[g] = l[g] * rescale[g] + tile_sum[g];
#pragma unroll
      for (std::uint32_t x = 0; x < 8; ++x) {
        acc[g][x] *= rescale[g];
      }
    }
    __syncthreads();
    for (std::uint32_t k0 = 0; k0 < 32; k0 += kBatch) {
      uint4 rows[kBatch];
      if (!load_batch(v_head, (wave * 32) + k0, rows)) {
        continue;
      }
#pragma unroll
      for (std::uint32_t b = 0; b < kBatch; ++b) {
        float vv[8];
        unpack8(rows[b], vv);
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          const float w = p[g][(wave * 32) + k0 + b];
          if (w != 0.0f) {
#pragma unroll
            for (std::uint32_t x = 0; x < 8; ++x) {
              acc[g][x] = fmaf(w, vv[x], acc[g][x]);
            }
          }
        }
      }
    }
    __syncthreads();
  };

  if (words == nullptr) {
    for (std::uint32_t tile = split * kTile; tile < n_kv;
         tile += kTile * splits) {
      keys[i] = tile + i < n_kv ? tile + i : n_kv;
      __syncthreads();
      tile_step();
    }
  } else {
    const std::uint32_t n_complete = tail_start / ratio;
    const std::uint32_t lane = i & 31u;
    const std::uint32_t wave = i >> 5u;
    // Tiles are cut from the running compacted list, not per window: the
    // budget's ~512 selected blocks make the same eight full tiles at any
    // depth, dealt round-robin over the splits. Cut per window, a deep
    // context scattered them into dozens of mostly empty tiles, and every
    // window holding fewer than one tile's blocks landed on split 0 alone,
    // so decode attention grew with the context instead of the budget.
    const std::uint32_t per_tile = kTile / ratio;
    std::uint32_t carry = 0;    // compacted blocks not yet cut into a tile
    std::uint32_t tile_no = 0;  // tiles cut so far (the same in every split)
    if (lists != nullptr) {
      // The whole row's list is ready (ratio 4: a tile is 64 blocks, exactly
      // the carry room, so the window loop below never attends a partial tile
      // in its window; it cuts full tiles and leaves one trailing partial
      // tile, which is the last tile here).
      const std::uint32_t n = counts[t];
      const std::uint32_t* row = lists + static_cast<std::size_t>(t) * capacity;
      const std::uint32_t entry = i / ratio;   // this thread's block in a tile
      const std::uint32_t offset = i % ratio;  // and its key within the block
      for (std::uint32_t t0 = 0; t0 < n; t0 += per_tile, ++tile_no) {
        if (tile_no % splits != split) {
          continue;
        }
        const std::uint32_t len = min(per_tile, n - t0);
        keys[i] = entry < len ? (row[t0 + entry] * ratio) + offset : n_kv;
        __syncthreads();
        tile_step();
      }
    }
    for (std::uint32_t w0 = 0; lists == nullptr && w0 < n_complete;
         w0 += kWindow) {
      // Thread i owns blocks w0 + 4i .. +3 of the window: flag the selected
      // ones and compact their indices with a block-wide exclusive scan,
      // appending after the carried-over blocks.
      // The four blocks share one mask word: read it once.
      std::uint32_t flags = 0;
      std::uint32_t count = 0;
      const std::uint32_t b0 = w0 + (i * 4);
      // Blocks past the mask row are unselected (see CompactSelectionKernel).
      const std::uint32_t word =
          b0 < n_complete && b0 / 32 < mask_words ? words[b0 / 32] : 0u;
      for (std::uint32_t k = 0; k < 4; ++k) {
        const std::uint32_t b = b0 + k;
        const bool set = b < n_complete && ((word >> (b % 32)) & 1u);
        flags |= (set ? 1u : 0u) << k;
        count += set ? 1u : 0u;
      }
      std::uint32_t incl = count;
      for (std::uint32_t off = 1; off < 32; off <<= 1) {
        const std::uint32_t v = __shfl_up(incl, off);
        incl += lane >= off ? v : 0u;
      }
      if (lane == 31) {
        wave_total[wave] = incl;
      }
      __syncthreads();
      std::uint32_t base = 0;
      for (std::uint32_t w = 0; w < wave; ++w) {
        base += wave_total[w];
      }
      std::uint32_t total = 0;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total += wave_total[w];
      }
      std::uint32_t slot = carry + base + incl - count;
      for (std::uint32_t k = 0; k < 4; ++k) {
        if ((flags >> k) & 1u) {
          list[slot++] = w0 + (i * 4) + k;
        }
      }
      __syncthreads();
      const std::uint32_t n = carry + total;
      std::uint32_t t0 = 0;
      for (; t0 < n; t0 += per_tile, ++tile_no) {
        const std::uint32_t len = min(per_tile, n - t0);
        if (len < per_tile && len <= kCarry) {
          break;  // carried into the next window
        }
        if (tile_no % splits != split) {
          continue;
        }
        const std::uint32_t entry = i / ratio;
        keys[i] = entry < len ? (list[t0 + entry] * ratio) + (i % ratio) : n_kv;
        __syncthreads();
        tile_step();
      }
      // Move the partial tile's blocks to the front for the next window.
      carry = t0 < n ? n - t0 : 0;
      if (t0 > 0) {
        const std::uint32_t moved = i < carry ? list[t0 + i] : 0u;
        __syncthreads();
        if (i < carry) {
          list[i] = moved;
        }
      }
      __syncthreads();
    }
    if (carry > 0 && tile_no % splits == split) {
      const std::uint32_t entry = i / ratio;
      keys[i] = entry < carry ? (list[entry] * ratio) + (i % ratio) : n_kv;
      __syncthreads();
      tile_step();
    }
    // The incomplete tail block is always visible.
    if (tail_start < n_kv && split == 0) {
      keys[i] = tail_start + i < n_kv ? tail_start + i : n_kv;
      __syncthreads();
      tile_step();
    }
  }
  // Sum the eight wave partials: wave w's lane holds dims 8*lane..+7.
  __shared__ float red[8][256];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    const std::uint32_t h = h0 + g;
#pragma unroll
    for (std::uint32_t x = 0; x < 8; ++x) {
      red[wave][(lane * 8) + x] = acc[g][x];
    }
    __syncthreads();
    float total = 0.0f;
    for (std::uint32_t w = 0; w < 8; ++w) {
      total += red[w][i];
    }
    if (splits == 1) {
      if (i < d) {
        out[(static_cast<std::size_t>(t) * heads + h) * d + i] = total / l[g];
      }
    } else {
      float* part =
          partials +
          ((static_cast<std::size_t>(t) * heads + h) * splits + split) *
              (d + 2);
      if (i < d) {
        part[2 + i] = total;
      }
      if (i == 0) {
        part[0] = m[g];
        part[1] = l[g];
      }
    }
    __syncthreads();  // red is rewritten by the next head
  }
}

/// grid (heads, queries): merges the split partials of one row with the
/// usual log-sum-exp rescaling.
__global__ void AttentionMergeKernel(const float* partials, float* out,
                                     std::uint32_t heads, std::uint32_t d,
                                     std::uint32_t splits) {
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = threadIdx.x;
  const float* base =
      partials + (static_cast<std::size_t>(t) * heads + h) * splits * (d + 2);
  float m = -INFINITY;
  for (std::uint32_t s = 0; s < splits; ++s) {
    m = fmaxf(m, base[s * (d + 2)]);
  }
  float l = 0.0f;
  float acc = 0.0f;
  for (std::uint32_t s = 0; s < splits; ++s) {
    const float* part = base + s * (d + 2);
    const float ms = part[0];
    const float scale = ms == -INFINITY ? 0.0f : __expf(ms - m);
    l += part[1] * scale;
    if (i < d) {
      acc += part[2 + i] * scale;
    }
  }
  if (i < d) {
    out[(static_cast<std::size_t>(t) * heads + h) * d + i] = acc / l;
  }
}

// Masked prefill attention on the WMMA matrix cores, ported from the Qwen
// 27B route (src/families/qwen/kernels/attention_wmma.hip) to this
// model's 24 x 256 query heads over two KV heads. Wave32 fragment layout: A
// holds row L%16 and 16 contiguous k, B holds column L%16 and 16 contiguous
// k, and C element i is row 2i + L/16, column L%16. Every block owns 32
// queries x 2 heads = 64 rows against one 16-key tile at a time; eight waves
// split as four S tiles x two halves of the head dimension, and the next
// tile's K/V is prefetched into registers behind the current tile's S,
// softmax and PV phases. V reaches LDS transposed with one key per lane so
// the writes stay conflict-free. The optional block mask follows the model's
// sparse selection: keys at or past the query's incomplete tail block are
// always visible, earlier blocks only when their bit is set.
constexpr std::uint32_t kWmmaHeadDim = 256;

constexpr std::uint32_t kWmmaKvHeads = 2;

constexpr std::uint32_t kWmmaKvWidth = kWmmaKvHeads * kWmmaHeadDim;

constexpr std::uint32_t kWmmaHeads = 2;  // query heads per block, divides GQA

// Sixteen queries keep the causal-tail accumulator in registers.
constexpr std::uint32_t kWmmaQueryRows = 16;

constexpr std::uint32_t kWmmaKeys = 16;

constexpr std::uint32_t kWmmaRatio = 4;

constexpr std::uint32_t kWmmaKSteps = kWmmaHeadDim / 16;

// Row padding keeps a 16-byte-per-lane fragment read off a single bank group.
constexpr std::uint32_t kWmmaKStride = kWmmaHeadDim + 8;

// The sparse window builds its union mask in passes of 256 threads x eight
// words (one bit per 4-token block, 262,144 visible tokens per pass), so the
// live extent is not bounded by the pass. A compact list entry keeps the block
// index below its membership bits, which bounds the extent at 2^28 blocks.
constexpr std::uint32_t kWmmaPassWords = 256 * 8;

constexpr std::uint32_t kWmmaMemberShift = 28;

// Qwen4's sparse prefill attends at most this many selected blocks per
// four-query group (the tail excluded).
constexpr unsigned kWmmaUnionCap = 640;

/// Two row layouts share the kernel. The dense window packs 16 queries x 2
/// heads (a row block is 16 queries of one head, grid.y over head pairs).
/// The sparse window packs four queries x twelve heads into three row
/// blocks without padding, with adjacent blocks covering both KV heads: the key
/// tiles are gathered from the union of the block's query selections and
/// four selections overlap far less than 32 (measured at 16k depth: 846
/// versus 2,478 selected blocks against 512 per query).
/// Qwen4-35B-A3B (16 query heads) caps that union at kWmmaUnionCap blocks
/// (Loom's capped-union rule, approximate): blocks chosen by all four
/// queries go first, then by three, two and one, each tier in block order;
/// the always-visible tail stays, and every query still applies its own mask
/// inside the capped union. The result depends on the four-query grouping.
/// Flash-Next (24 heads) keeps the exact union.
template<std::uint32_t kQueryRows, std::uint32_t kKeys, bool kPackHeads,
         std::uint32_t kQueryHeads>
__launch_bounds__(256, 2) __global__ void WmmaCausalAttentionKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const std::uint32_t* __restrict__ mask, std::uint32_t mask_words,
    float* __restrict__ out, std::uint32_t start_pos, std::uint32_t n_tokens,
    std::uint32_t first_query_group = 0) {
  // The launcher accepts only four-token selection blocks. Keep that
  // geometry constant throughout the key sweep.
  constexpr std::uint32_t ratio = kWmmaRatio;
  // Query heads per KV head, and the row width of the q and output rows.
  constexpr std::uint32_t kWmmaGqa = kQueryHeads / kWmmaKvHeads;
  constexpr std::uint32_t kWmmaAttnWidth = kQueryHeads * kWmmaHeadDim;
  constexpr std::uint32_t kHeadDim = kWmmaHeadDim;
  constexpr std::uint32_t kRowBlocks = kPackHeads
                                           ? (kQueryRows * kWmmaGqa + 15) / 16
                                           : (kQueryRows / 16) * kWmmaHeads;
  static_assert(!kPackHeads || (kQueryRows * kWmmaGqa) % 16 == 0,
                "packed queries x heads fill whole 16-row tiles");
  constexpr std::uint32_t kKeyBlocks = kKeys / 16;
  constexpr std::uint32_t kSTiles = kRowBlocks * kKeyBlocks;
  constexpr std::uint32_t kKStepsPerWave = kWmmaKSteps / 2;
  constexpr std::uint32_t kRows = kRowBlocks * 16;
  constexpr std::uint32_t kOTilesPerWave = (kRowBlocks * kWmmaKSteps) / 8;
  constexpr std::uint32_t kSoftmaxLanes = 4;
  constexpr std::uint32_t kVtStride = kKeys + 8;
  static_assert(2 * kSTiles <= 8, "two waves per S tile");
  static_assert(kOTilesPerWave == 2 * kRowBlocks, "O tiles per wave");
  static_assert(kKeys % 16 == 0 && (kPackHeads || kQueryRows % 16 == 0),
                "16-row WMMA tiles");
  static_assert(kKStepsPerWave * 2 == kWmmaKSteps, "k split");
  static_assert(kWmmaKStride % 8 == 0 && kVtStride % 8 == 0,
                "fragment rows must start on a 16-byte boundary");
  static_assert(kSoftmaxLanes * (kKeys / kSoftmaxLanes) == kKeys, "softmax");

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;

  // Keep the two KV heads of nearby queries together in the launch order.
  // This improves cache reuse without changing any query's key sweep.
  const std::uint32_t linear = blockIdx.y * gridDim.x + blockIdx.x;
  const std::uint32_t query_group =
      first_query_group + (kPackHeads ? linear / kWmmaKvHeads : blockIdx.x);
  const std::uint32_t query_start = query_group * kQueryRows;
  const std::uint32_t kv_head =
      kPackHeads ? linear % kWmmaKvHeads : blockIdx.y / (kWmmaGqa / kWmmaHeads);
  const std::uint32_t first_query_head =
      kPackHeads ? kv_head * kWmmaGqa
                 : (kv_head * kWmmaGqa) +
                       ((blockIdx.y % (kWmmaGqa / kWmmaHeads)) * kWmmaHeads);
  constexpr float attention_scale = 1.0F / 16.0F;

  // Row (row block rb, row r) -> (local query, query head, live).
  const auto row_query = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? query_start + (rb * 16 + r) / kWmmaGqa
                      : query_start + ((rb / kWmmaHeads) * 16) + r;
  };
  const auto row_head = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? first_query_head + (rb * 16 + r) % kWmmaGqa
                      : first_query_head + (rb % kWmmaHeads);
  };
  const auto row_live = [&](std::uint32_t rb, std::uint32_t r) {
    return row_query(rb, r) < n_tokens &&
           (!kPackHeads || rb * 16 + r < kQueryRows * kWmmaGqa);
  };

  // K and V^T have their own buffers so the next tile's S overlaps this
  // tile's PV (see the key sweep below).
  __shared__ __half k_lds[kKeys * kWmmaKStride];
  __shared__ __attribute__((aligned(16))) __half v_lds[kHeadDim * kVtStride];
  // Pad score rows for the four-lane softmax reads and probability rows
  // for the WMMA fragments. Both transposes otherwise repeat LDS banks.
  // Dense score rows are padded to 20 floats: the WMMA scatter stays nearly
  // conflict-free and each softmax lane reads its four scores as a float4.
  // The sparse window keeps 17-float rows and scalar reads (faster there).
  constexpr bool kVectorSoftmax = !kPackHeads;
  constexpr std::uint32_t kScoreStride = kVectorSoftmax ? 20 : 17;
  static_assert(kKeys / kSoftmaxLanes == 4, "one float4 of scores per lane");
  __shared__
      __attribute__((aligned(16))) float s_lds[2][kSTiles][16][kScoreStride];
  __shared__ __attribute__((aligned(16))) __half p_lds[kRows][kKeys + 8];
  __shared__ float row_sum[kRows];
  // Rescale factors grouped as [row block][row parity][row / 2]: a lane of
  // the PV phase needs the eight rows of its parity, read as two float4.
  __shared__ __attribute__((aligned(16))) float row_scale[kRows];

  const std::uint32_t s_tile = wave % kSTiles;
  const std::uint32_t s_kh = wave / kSTiles;
  const std::uint32_t s_rb = s_tile % kRowBlocks;
  const std::uint32_t s_kb = s_tile / kRowBlocks;

  v16h q_frag[kKStepsPerWave];
  if (wave < 2 * kSTiles) {
    const std::uint32_t local_query = row_query(s_rb, sub);
    const bool live = row_live(s_rb, sub);
    const float* q_row =
        q +
        (static_cast<std::size_t>(live ? local_query : 0) * kWmmaAttnWidth) +
        (static_cast<std::size_t>(live ? row_head(s_rb, sub) : 0) * kHeadDim);
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
      const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
      const auto* qp = reinterpret_cast<const float4*>(q_row + d0);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        q_frag[ks][(v * 4) + 0] = static_cast<_Float16>(f.x * attention_scale);
        q_frag[ks][(v * 4) + 1] = static_cast<_Float16>(f.y * attention_scale);
        q_frag[ks][(v * 4) + 2] = static_cast<_Float16>(f.z * attention_scale);
        q_frag[ks][(v * 4) + 3] = static_cast<_Float16>(f.w * attention_scale);
      }
    }
  }

  // This wave owns dim tiles `wave` and `wave + 8` for every row block.
  v8f o_acc[kRowBlocks][2] = {};
  // The same four threads own each softmax row throughout the key sweep.
  // Keep its running statistics in registers; only the final denominator
  // and each tile's rescale factor need to cross waves.
  float running_max = -INFINITY;
  float running_sum = 0.0F;

  const std::uint32_t context_end = start_pos + n_tokens;
  const std::uint32_t max_visible =
      min(context_end, start_pos + query_start + kQueryRows);

  // Key tiles are gathered from `kBlocksPerTile` selection blocks (ratio
  // keys each). In the sparse window the blocks come from the union of this
  // block's query masks (every row still applies its own mask below), then
  // every block from the earliest row's tail on; the dense window walks the
  // blocks in order. The sweep therefore costs the union of the selected
  // windows, not the context.
  constexpr std::uint32_t kBlocksPerTile = kKeys / 4;
  static_assert(kBlocksPerTile == 4, "a tile is four selection blocks");
  const std::uint32_t n_blocks = (max_visible + ratio - 1) / ratio;
  const std::uint32_t tail_block =
      ((start_pos + query_start + 1) / ratio);  // first always-visible block
  constexpr bool sparse = kPackHeads;
  // Four 512-block selections plus their incomplete tail. The same LDS
  // stores the union words of wider selections used by operator callers
  // while they fit.
  constexpr unsigned kListCapacity = 4 * 512 + 4;
  // A compact entry also carries which of the packed queries selected the
  // block, so the softmax reads its mask bits from the tile, not global.
  constexpr unsigned kMaskRows = kPackHeads ? kQueryRows : 1;
  constexpr unsigned kMemberShift = kWmmaMemberShift;
  static_assert(kMaskRows <= 32 - kMemberShift, "membership bits fit");
  __shared__ unsigned union_words[kListCapacity];
  __shared__ unsigned wave_counts[8];
  bool compact = false;
  unsigned selected = 0;
  const unsigned word_count = (n_blocks + 31) / 32;
  // A non-compact union keeps its words in LDS while they fit; past that the
  // walk recomputes each word from the rows' masks.
  const bool words_in_lds = word_count <= kListCapacity;
  const unsigned live_rows = min(kQueryRows, n_tokens - query_start);
  // Union word `w` once the always-visible tail and the live extent apply.
  const auto clip_word = [&](unsigned w, unsigned bits) {
    if (w * 32 >= tail_block)
      bits = ~0u;
    else if ((w + 1) * 32 > tail_block)
      bits |= ~0u << (tail_block % 32);
    if ((w + 1) * 32 > n_blocks)
      bits &= (1u << (n_blocks % 32)) - 1u;
    return bits;
  };
  if (sparse) {
    // Consecutive word ranges per thread make the prefix scan preserve
    // increasing block order, including ties and the always-visible tail.
    // A pass covers 256 x 8 words; wider extents take several in block order.
    unsigned local_words[8];
    unsigned row_words[8][kMaskRows];
    unsigned pass_first = 0;
    unsigned pass_words = 0;
    unsigned words_per_thread = 0;
    const auto load_pass = [&](unsigned first_word) {
      pass_first = first_word;
      pass_words = min(word_count - first_word, kWmmaPassWords);
      words_per_thread = (pass_words + 255) / 256;
      unsigned count = 0;
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned offset = tid * words_per_thread + j;
        const unsigned w = first_word + offset;
        unsigned bits = 0;
#pragma unroll
        for (unsigned r = 0; r < kMaskRows; ++r)
          row_words[j][r] = 0;
        if (j < words_per_thread && offset < pass_words) {
#pragma unroll
          for (unsigned r = 0; r < kMaskRows; ++r) {
            if (r < live_rows) {
              row_words[j][r] = mask[size_t(query_start + r) * mask_words + w];
              bits |= row_words[j][r];
            }
          }
          bits = clip_word(w, bits);
        }
        local_words[j] = bits;
        count += __popc(bits);
      }
      return count;
    };
    // Block-wide exclusive prefix of `count` in thread order, and the total.
    const auto scan_counts = [&](unsigned count, unsigned* prefix) {
      unsigned scan = count;
#pragma unroll
      for (unsigned offset = 1; offset < 32; offset *= 2) {
        unsigned before = __shfl_up(scan, offset, 32);
        if (lane >= offset)
          scan += before;
      }
      if (lane == 31)
        wave_counts[wave] = scan;
      __syncthreads();
      unsigned before = scan - count;
      unsigned total = 0;
#pragma unroll
      for (unsigned w = 0; w < 8; ++w) {
        if (w < wave)
          before += wave_counts[w];
        total += wave_counts[w];
      }
      *prefix = before;
      return total;
    };
    // This thread's list entries of the loaded pass from `index` on; a
    // bounded emission drops the entries past the list capacity.
    const auto emit_entries = [&](unsigned index, bool bounded) {
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned word = pass_first + tid * words_per_thread + j;
        unsigned bits = local_words[j];
        while (bits) {
          unsigned bit = __builtin_ctz(bits);
          unsigned members = 0;
#pragma unroll
          for (unsigned r = 0; r < kMaskRows; ++r)
            members |= ((row_words[j][r] >> bit) & 1u) << r;
          if (!bounded || index < kListCapacity)
            union_words[index] = (word * 32 + bit) | (members << kMemberShift);
          ++index;
          bits &= bits - 1;
        }
      }
    };
    const auto store_words = [&] {
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned offset = tid * words_per_thread + j;
        if (j < words_per_thread && offset < pass_words)
          union_words[pass_first + offset] = local_words[j];
      }
    };
    if (word_count <= kWmmaPassWords) {
      unsigned prefix = 0;
      selected = scan_counts(load_pass(0), &prefix);
      compact = selected <= kListCapacity;
      if (compact)
        emit_entries(prefix, false);
      else
        store_words();
    } else {
      // Count and emit in one read of the masks. Entries keep block order
      // across passes, so the first kListCapacity are exact; an overflowing
      // union is rewritten as words when they fit LDS.
      for (unsigned first = 0; first < word_count; first += kWmmaPassWords) {
        if (first != 0)
          __syncthreads();  // every wave has read wave_counts
        unsigned prefix = 0;
        const unsigned total = scan_counts(load_pass(first), &prefix);
        emit_entries(selected + prefix, true);
        selected += total;
      }
      compact = selected <= kListCapacity;
      if (!compact && words_in_lds) {
        __syncthreads();  // the dropped list is overwritten
        for (unsigned first = 0; first < word_count; first += kWmmaPassWords) {
          load_pass(first);
          store_words();
        }
      }
    }
    if constexpr (kPackHeads && kQueryHeads == 16) {
      static_assert(kQueryRows == 4, "the union cap ranks four-query tiers");
      __syncthreads();  // the list is complete
      // Room for the capped selections plus the tail (at most two blocks).
      __shared__ unsigned kept_list[kWmmaUnionCap + 8];
      const unsigned per = (selected + 255) / 256;
      const unsigned lo = min(selected, tid * per);
      const unsigned hi = min(selected, lo + per);
      // Tier of an entry: how many queries selected it, 5 for the tail.
      const auto entry_tier = [&](unsigned e) -> unsigned {
        if ((e & ((1u << kMemberShift) - 1u)) >= tail_block)
          return 5;
        return __popc(e >> kMemberShift);
      };
      unsigned c[6] = {};
      if (compact) {
        for (unsigned i = lo; i < hi; ++i)
          ++c[entry_tier(union_words[i])];
      }
      // Tier counts fit 16 bits (at most kListCapacity entries).
      unsigned p12 = 0, p34 = 0;
      const unsigned t12 = scan_counts(c[1] | (c[2] << 16), &p12);
      __syncthreads();
      const unsigned t34 = scan_counts(c[3] | (c[4] << 16), &p34);
      __syncthreads();
      const unsigned total[5] = {0, t12 & 0xFFFFu, t12 >> 16, t34 & 0xFFFFu,
                                 t34 >> 16};
      const unsigned before[5] = {0, p12 & 0xFFFFu, p12 >> 16, p34 & 0xFFFFu,
                                  p34 >> 16};
      const unsigned sel = total[1] + total[2] + total[3] + total[4];
      if (compact && sel > kWmmaUnionCap) {
        // The cut tier and how many of its blocks still fit.
        unsigned cut = 0, quota = 0, kept_above = 0;
        for (unsigned t = 4; t >= 1; --t) {
          if (kept_above + total[t] >= kWmmaUnionCap) {
            cut = t;
            quota = kWmmaUnionCap - kept_above;
            break;
          }
          kept_above += total[t];
        }
        unsigned rank = before[cut];
        unsigned keep_count = 0;
        for (unsigned i = lo; i < hi; ++i) {
          const unsigned t = entry_tier(union_words[i]);
          keep_count += (t > cut || (t == cut && rank++ < quota)) ? 1u : 0u;
        }
        unsigned dst = 0;
        const unsigned kept = scan_counts(keep_count, &dst);
        rank = before[cut];
        for (unsigned i = lo; i < hi; ++i) {
          const unsigned e = union_words[i];
          const unsigned t = entry_tier(e);
          if (t > cut || (t == cut && rank++ < quota))
            kept_list[dst++] = e;
        }
        __syncthreads();
        for (unsigned i = tid; i < kept; i += 256)
          union_words[i] = kept_list[i];
        selected = kept;
        __syncthreads();
      }
    }
    __syncthreads();
  }
  // Word `w` of the non-compact union.
  const auto union_word = [&](std::uint32_t w) -> std::uint32_t {
    if (words_in_lds)
      return union_words[w];
    unsigned bits = 0;
#pragma unroll
    for (unsigned r = 0; r < kMaskRows; ++r) {
      if (r < live_rows)
        bits |= mask[size_t(query_start + r) * mask_words + w];
    }
    return clip_word(w, bits);
  };
  // First visible block at or after `b` (n_blocks when none). Uniform across
  // the block: every thread walks the same words.
  const auto next_block = [&](std::uint32_t b) -> std::uint32_t {
    if (!sparse) {
      return b;
    }
    while (b < tail_block && b < n_blocks) {
      const std::uint32_t bits = union_word(b / 32) >> (b % 32);
      // Never jump past the tail: from tail_block on every block is visible.
      if (bits != 0) {
        return min(b + static_cast<std::uint32_t>(__builtin_ctz(bits)),
                   tail_block);
      }
      b = min(((b / 32) + 1) * 32u, tail_block);
    }
    return b;
  };
  struct Tile {
    std::uint32_t block[kBlocksPerTile];
    std::uint32_t count;
    std::uint32_t members;  // kMaskRows bits per block, compact lists only
  };
  // Gathers the next tile starting the search at block `b`; returns the
  // block to continue from.
  const auto gather_tile = [&](std::uint32_t b, Tile& tile) {
    if constexpr (!sparse) {
      // The dense window's tiles are four consecutive blocks.
      tile.count = min(kBlocksPerTile, n_blocks - min(b, n_blocks));
      tile.members = 0;
#pragma unroll
      for (std::uint32_t i = 0; i < kBlocksPerTile; ++i)
        tile.block[i] = b + i < n_blocks ? b + i : n_blocks;
      return b + tile.count;
    }
    if (compact) {
      tile.count = min(kBlocksPerTile, selected - min(b, selected));
      tile.members = 0;
#pragma unroll
      for (unsigned i = 0; i < kBlocksPerTile; ++i) {
        const unsigned entry = b + i < selected ? union_words[b + i] : 0u;
        tile.block[i] =
            b + i < selected ? entry & ((1u << kMemberShift) - 1u) : n_blocks;
        tile.members |= (entry >> kMemberShift) << (i * kMaskRows);
      }
      return b + tile.count;
    }
    tile.count = 0;
    tile.members = 0;
#pragma unroll
    for (std::uint32_t i = 0; i < kBlocksPerTile; ++i) {
      b = next_block(b);
      const bool have = b < n_blocks;
      tile.block[i] = have ? b : n_blocks;
      tile.count += have ? 1u : 0u;
      b = have ? b + 1 : b;
    }
    return b;
  };
  // Key position of tile row `r` (0..15), or context_end past the tile.
  const auto tile_key = [&](const Tile& tile, std::uint32_t r) {
    if constexpr (!sparse) {
      const std::uint32_t blk = tile.block[0] + (r / ratio);
      return blk < n_blocks ? (blk * ratio) + (r % ratio) : context_end;
    }
    const std::uint32_t i = r / ratio;
    std::uint32_t blk = n_blocks;
#pragma unroll
    for (std::uint32_t j = 0; j < kBlocksPerTile; ++j) {
      if (i == j) {
        blk = tile.block[j];
      }
    }
    return blk < n_blocks ? (blk * ratio) + (r % ratio) : context_end;
  };

  // One key per lane for V, a 16-dim slice per thread: a strided global read
  // in exchange for conflict-free transpose writes.
  constexpr std::uint32_t kVRegs = (kKeys * kHeadDim) / (256 * 8);
  constexpr std::uint32_t kKRegs = (kKeys * (kHeadDim / 8)) / 256;
  static_assert(kKRegs * 256 == kKeys * (kHeadDim / 8), "K stages evenly");
  const std::uint32_t v_key = lane % kKeys;
  const std::uint32_t v_slice = (tid / kKeys) * (kVRegs * 8);
  const auto* v_base =
      v_cache + (static_cast<std::size_t>(kv_head) * kHeadDim) + v_slice;
  const auto* k_base = k_cache + (static_cast<std::size_t>(kv_head) * kHeadDim);

  const auto load_v = [&](const Tile& tile, uint4* dst) {
    const std::uint32_t key_position = tile_key(tile, v_key);
    const bool live = key_position < context_end;
    const auto* src =
        v_base +
        (static_cast<std::size_t>(live ? key_position : 0) * kWmmaKvWidth);
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      dst[j] = live ? *reinterpret_cast<const uint4*>(src + (j * 8))
                    : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  // Coalesced: a wave reads one key row's 512 contiguous bytes.
  const auto load_k = [&](const Tile& tile, uint4* dst) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_position = tile_key(tile, idx / (kHeadDim / 8));
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      const bool live = key_position < context_end;
      dst[n] =
          live ? *reinterpret_cast<const uint4*>(
                     k_base +
                     (static_cast<std::size_t>(key_position) * kWmmaKvWidth) +
                     d8)
               : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  const auto stage_k = [&](const uint4* regs) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_row = idx / (kHeadDim / 8);
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      *reinterpret_cast<uint4*>(&k_lds[(key_row * kWmmaKStride) + d8]) =
          regs[n];
    }
  };
  const auto stage_v = [&](const uint4* regs) {
    // Neighbouring lanes hold neighbouring keys of the same dims. Swapping
    // one half with the partner lets each lane store a key pair of one dim
    // as a word: the even lane the even dim, the odd lane the odd dim.
    const bool odd = (v_key & 1u) != 0u;
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      const std::uint32_t words[4] = {regs[j].x, regs[j].y, regs[j].z,
                                      regs[j].w};
#pragma unroll
      for (std::uint32_t w = 0; w < 4; ++w) {
        const std::uint32_t own = words[w];
        const auto partner =
            static_cast<std::uint32_t>(__builtin_amdgcn_mov_dpp(
                static_cast<int>(own), 0xB1, 0xF, 0xF, false));
        const std::uint32_t pair =
            odd ? __builtin_amdgcn_perm(partner, own, 0x03020706U)
                : __builtin_amdgcn_perm(partner, own, 0x05040100U);
        const std::uint32_t dim = v_slice + (j * 8) + (2 * w) + (odd ? 1 : 0);
        *reinterpret_cast<std::uint32_t*>(
            &v_lds[(dim * kVtStride) + (v_key & ~1u)]) = pair;
      }
    }
  };

  // --- S = Q K^T of the tile in k_lds. Each half writes its own slot; the
  // reader sums them.
  const auto scores = [&] {
    if (wave < 2 * kSTiles) {
      v8f s_acc = {};
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
        const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
        const v16h k_frag =
            LoadFrag(&k_lds[(((s_kb * 16) + sub) * kWmmaKStride) + d0]);
        s_acc = Wmma(q_frag[ks], k_frag, s_acc);
        if constexpr (kPackHeads) {
          // Bound temporary K fragments without changing the dot-product
          // sequence. Hoisting all eight LDS fragments raises register use.
          if ((ks + 1) % 2 == 0)
            __builtin_amdgcn_sched_barrier(0);
        }
      }
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s_acc[i];
      }
    }
  };

  // --- online softmax of the scores in s_lds: kSoftmaxLanes threads per
  // query row ---
  const auto softmax = [&](const Tile& tile) {
    const std::uint32_t rg = tid / kSoftmaxLanes;
    if (rg < kRows) {
      const std::uint32_t seg = tid % kSoftmaxLanes;
      constexpr std::uint32_t kPerLane = kKeys / kSoftmaxLanes;
      const std::uint32_t rb = rg / 16;
      const std::uint32_t row = rg % 16;
      const std::uint32_t local_query = row_query(rb, row);
      const bool live_row = row_live(rb, row);
      const std::uint32_t absolute_query = start_pos + local_query;
      // Keys in the query's own incomplete block are always visible; earlier
      // blocks follow the selection mask.
      const std::uint32_t tail_start = ((absolute_query + 1) / ratio) * ratio;
      // The dense window runs without a selection mask.
      const std::uint32_t* words =
          !sparse || mask == nullptr || !live_row
              ? nullptr
              : mask + static_cast<std::size_t>(local_query) * mask_words;
      float part_max = -INFINITY;
      float vals[kPerLane];
      float s0v[kPerLane];
      float s1v[kPerLane];
      // A lane's four keys form one selection block, so the sparse window
      // decides its mask bit once per lane instead of once per key.
      static_assert(kPerLane == ratio, "one selection block per lane");
      bool block_selected = true;
      std::uint32_t blk = 0;
      if constexpr (sparse) {
        blk = n_blocks;
#pragma unroll
        for (std::uint32_t j = 0; j < kBlocksPerTile; ++j) {
          if (seg == j) {
            blk = tile.block[j];
          }
        }
        if (words != nullptr && blk < n_blocks && blk * ratio < tail_start) {
          const std::uint32_t member =
              (seg * kMaskRows) + (local_query - query_start);
          block_selected = compact
                               ? ((tile.members >> member) & 1u) != 0u
                               : ((words[blk / 32] >> (blk % 32)) & 1u) != 0u;
        }
      }
      if constexpr (kVectorSoftmax) {
        const float4 s0 = *reinterpret_cast<const float4*>(
            &s_lds[0][rb][row][seg * kPerLane]);
        const float4 s1 = *reinterpret_cast<const float4*>(
            &s_lds[1][rb][row][seg * kPerLane]);
        s0v[0] = s0.x, s0v[1] = s0.y, s0v[2] = s0.z, s0v[3] = s0.w;
        s1v[0] = s1.x, s1v[1] = s1.y, s1v[2] = s1.z, s1v[3] = s1.w;
      } else {
        // Only lanes with a visible block read their scores, which saves
        // LDS bandwidth, but under one condition so the reads share a wait.
#pragma unroll
        for (std::uint32_t m = 0; m < kPerLane; ++m)
          s0v[m] = s1v[m] = 0.0F;
        if (live_row && block_selected && blk < n_blocks) {
#pragma unroll
          for (std::uint32_t m = 0; m < kPerLane; ++m) {
            const std::uint32_t col = (seg * kPerLane) + m;
            const std::uint32_t s_index = ((col / 16) * kRowBlocks) + rb;
            s0v[m] = s_lds[0][s_index][row][col % 16];
            s1v[m] = s_lds[1][s_index][row][col % 16];
          }
        }
      }
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const std::uint32_t col = (seg * kPerLane) + m;
        const std::uint32_t key_position = tile_key(tile, col);
        const bool valid = live_row && key_position <= absolute_query &&
                           key_position < context_end && block_selected;
        vals[m] = valid ? (s0v[m] + s1v[m]) : -INFINITY;
        part_max = fmaxf(part_max, vals[m]);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_max = fmaxf(part_max, XorLane(part_max, off));
      }
      const float prev_max = running_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
      float part_sum = 0.0F;
      __half p[kPerLane];
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
        part_sum += w;
        p[m] = static_cast<__half>(w);
        if constexpr (!kVectorSoftmax)
          p_lds[rg][(seg * kPerLane) + m] = p[m];
      }
      if constexpr (kVectorSoftmax)
        __builtin_memcpy(&p_lds[rg][seg * kPerLane], p, sizeof(p));
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_sum += XorLane(part_sum, off);
      }
      running_max = next_max;
      // The completed partial sum, then one fused update: written out so
      // fast-math cannot reassociate the reduction into the update.
      running_sum = __fmaf_rn(prior_scale, running_sum, part_sum);
      if (seg == 0) {
        row_scale[kVectorSoftmax ? (rb * 16) + ((row % 2) * 8) + (row / 2)
                                 : rg] = prior_scale;
      }
    }
  };

  // --- rescale the running O by the tile's new maximum, then O += P V. A
  // lane touches only rows 2i + half_id, so the factors are read once per
  // row block.
  const auto accumulate = [&](const Tile& tile) {
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
      float scale[8];
      if constexpr (kVectorSoftmax) {
        const auto* factors = reinterpret_cast<const float4*>(
            &row_scale[(rb * 16) + (half_id * 8)]);
        const float4 f0 = factors[0];
        const float4 f1 = factors[1];
        scale[0] = f0.x, scale[1] = f0.y, scale[2] = f0.z, scale[3] = f0.w;
        scale[4] = f1.x, scale[5] = f1.y, scale[6] = f1.z, scale[7] = f1.w;
      } else {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i)
          scale[i] = row_scale[(rb * 16) + (2 * i) + half_id];
      }
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          o_acc[rb][t][i] *= scale[i];
        }
      }
    }
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
      v16h v_frag[kKeyBlocks];
#pragma unroll
      for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
        v_frag[kb] =
            LoadFrag(&v_lds[(((dim_tile * 16) + sub) * kVtStride) + (kb * 16)]);
      }
#pragma unroll
      for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
        for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
          const v16h p_frag = LoadFrag(&p_lds[(rb * 16) + sub][kb * 16]);
          v8f next = Wmma(p_frag, v_frag[kb], o_acc[rb][t]);
          if constexpr (!kPackHeads) {
            const std::uint32_t first_key = tile.block[0] * ratio;
            // WMMA's dot accumulation can change its last bits when zero
            // probabilities multiply populated future values instead of the
            // zero padding at a chunk boundary. Accumulate each query's final
            // partial tile over its visible keys only. Earlier complete tiles
            // retain the matrix-core path.
            if (first_key + kKeys - 1 > start_pos + query_start) {
#pragma unroll
              for (std::uint32_t i = 0; i < 8; ++i) {
                const std::uint32_t row = (2 * i) + half_id;
                const std::uint32_t absolute_query =
                    start_pos + row_query(rb, row);
                if (absolute_query < first_key + kKeys - 1) {
                  float acc = o_acc[rb][t][i];
                  for (std::uint32_t key = 0;
                       key < kKeys && first_key + key <= absolute_query;
                       ++key) {
                    acc = fmaf(
                        __half2float(p_lds[(rb * 16) + row][key]),
                        __half2float(
                            v_lds[((dim_tile * 16) + sub) * kVtStride + key]),
                        acc);
                  }
                  next[i] = acc;
                }
              }
            }
          }
          o_acc[rb][t] = next;
        }
      }
    }
  };

  // Software-pipelined key sweep. Phase A of step j accumulates tile j's PV
  // while the score waves compute tile j + 1's S; phase B runs tile j + 1's
  // softmax while staging K for tile j + 2 and V for tile j + 1, whose
  // registers were loaded one step earlier. Every row sees the same S, P,
  // rescale and accumulation sequence as a sequential sweep.
  uint4 k_regs[kKRegs] = {};
  uint4 v_regs[kVRegs] = {};
  Tile cur;     // tile j: P in p_lds, V in v_lds
  Tile next;    // tile j + 1: K in k_lds
  Tile k_tile;  // tile j + 2: K in k_regs
  Tile v_tile;  // tile j + 1 V in v_regs
  std::uint32_t cursor = gather_tile(0, cur);
  if (cur.count != 0) {
    load_k(cur, k_regs);
    load_v(cur, v_regs);
  }
  stage_k(k_regs);
  stage_v(v_regs);
  cursor = gather_tile(cursor, next);
  if (next.count != 0) {
    load_k(next, k_regs);
    load_v(next, v_regs);
  }
  SyncLds();
  if (cur.count != 0)
    scores();
  SyncLds();
  if (cur.count != 0)
    softmax(cur);
  stage_k(k_regs);
  v_tile = next;
  cursor = gather_tile(cursor, k_tile);
  if (k_tile.count != 0)
    load_k(k_tile, k_regs);
  SyncLds();

  while (cur.count != 0) {
    // Phase A: k_lds = K(j + 1), v_lds = V(j), p_lds = P(j).
    if (next.count != 0)
      scores();
    accumulate(cur);
    // Finish PV before the barrier. Left alone, the compiler sinks these
    // WMMAs into phase B behind the softmax, which is the critical path.
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb)
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t)
        asm volatile("" : "+v"(o_acc[rb][t]));
    SyncLds();
    // Phase B.
    if (next.count != 0)
      softmax(next);
    stage_v(v_regs);
    stage_k(k_regs);
    cur = next;
    next = k_tile;
    v_tile = next;
    cursor = gather_tile(cursor, k_tile);
    if (k_tile.count != 0)
      load_k(k_tile, k_regs);
    if (v_tile.count != 0)
      load_v(v_tile, v_regs);
    SyncLds();
  }
  if (tid < kRows * kSoftmaxLanes && tid % kSoftmaxLanes == 0)
    row_sum[tid / kSoftmaxLanes] = running_sum;
  SyncLds();

  // --- epilogue: normalize and apply the sigmoid output gate ---
#pragma unroll
  for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t row = (2 * i) + half_id;
        if (!row_live(rb, row)) {
          continue;
        }
        const float denominator = row_sum[(rb * 16) + row];
        const std::size_t offset =
            (static_cast<std::size_t>(row_query(rb, row)) * kWmmaAttnWidth) +
            (static_cast<std::size_t>(row_head(rb, row)) * kHeadDim) +
            (dim_tile * 16) + sub;
        float value =
            (denominator > 0.0F) ? (o_acc[rb][t][i] / denominator) : 0.0F;
        if (gate != nullptr) {
          value *= SigmoidF(gate[offset]);
        }
        out[offset] = value;
      }
    }
  }
}

}  // namespace

void UnpackQGate(const float* qg, std::uint32_t qg_stride, float* q,
                 float* gate, float* k, float* v, std::uint32_t n_tokens,
                 std::uint32_t heads, std::uint32_t d, std::uint32_t kv_width,
                 hipStream_t stream) {
  hipLaunchKernelGGL(UnpackQGateKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, qg, qg_stride, q, gate, k, v, heads, d, kv_width);
}

bool PrepareAttention(const float* packed, std::uint32_t stride,
                      const float* q_gamma, const float* k_gamma, float* q,
                      float* gate, __half* k_cache, __half* v_cache,
                      std::uint32_t n_tokens, std::uint32_t heads,
                      std::uint32_t kv_heads, std::uint32_t d,
                      std::uint32_t rotary_dim, const std::uint32_t* start_pos,
                      float theta, float eps, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope, bool prefill,
                      const YarnRope& yarn) {
  if (d == 0 || d > 256 || rotary_dim == 0 || rotary_dim > d ||
      rotary_dim % 2 != 0 || kv_heads == 0 ||
      stride < static_cast<std::size_t>(2) * (heads + kv_heads) * d) {
    return false;
  }
  if (n_tokens == 0)
    return true;
  if (yarn.enabled != 0) {
    if (!prefill && n_tokens < 32) {
      hipLaunchKernelGGL(
          (PrepareAttentionKernel<1, true>), dim3(n_tokens, heads + kv_heads),
          dim3(kThreads), 0, stream, packed, stride, q_gamma, k_gamma, q, gate,
          k_cache, v_cache, heads, kv_heads, d, rotary_dim, start_pos, theta,
          eps, rope, yarn, AttentionBatchTable{});
    } else {
      hipLaunchKernelGGL((PrepareAttentionKernel<4, true>),
                         dim3(n_tokens, (heads + kv_heads + 3) / 4),
                         dim3(kThreads), 0, stream, packed, stride, q_gamma,
                         k_gamma, q, gate, k_cache, v_cache, heads, kv_heads, d,
                         rotary_dim, start_pos, theta, eps, rope, yarn,
                         AttentionBatchTable{});
    }
  } else {
    if (!prefill && n_tokens < 32) {
      hipLaunchKernelGGL(
          (PrepareAttentionKernel<1, false>), dim3(n_tokens, heads + kv_heads),
          dim3(kThreads), 0, stream, packed, stride, q_gamma, k_gamma, q, gate,
          k_cache, v_cache, heads, kv_heads, d, rotary_dim, start_pos, theta,
          eps, rope, yarn, AttentionBatchTable{});
    } else {
      hipLaunchKernelGGL((PrepareAttentionKernel<4, false>),
                         dim3(n_tokens, (heads + kv_heads + 3) / 4),
                         dim3(kThreads), 0, stream, packed, stride, q_gamma,
                         k_gamma, q, gate, k_cache, v_cache, heads, kv_heads, d,
                         rotary_dim, start_pos, theta, eps, rope, yarn,
                         AttentionBatchTable{});
    }
  }
  return true;
}

void Rope(float* x, std::uint32_t n_tokens, std::uint32_t heads,
          std::uint32_t d, std::uint32_t rotary_dim,
          const std::uint32_t* start_pos, float theta, hipStream_t stream,
          const qwen::vision::DeviceRope* rope, const YarnRope& yarn) {
  if (yarn.enabled != 0)
    hipLaunchKernelGGL(RopeKernel<true>, dim3(n_tokens), dim3(kThreads), 0,
                       stream, x, heads, d, rotary_dim, start_pos, theta, rope,
                       yarn, AttentionBatchTable{});
  else
    hipLaunchKernelGGL(RopeKernel<false>, dim3(n_tokens), dim3(kThreads), 0,
                       stream, x, heads, d, rotary_dim, start_pos, theta, rope,
                       yarn, AttentionBatchTable{});
}

void StoreKv(const float* src, __half* cache, std::uint32_t n_tokens,
             std::uint32_t row_dim, const std::uint32_t* start_pos,
             hipStream_t stream) {
  hipLaunchKernelGGL(StoreKvKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     src, cache, row_dim, start_pos);
}

void StoreRows(const float* src, float* dst, std::uint32_t n_tokens,
               std::uint32_t row_dim, const std::uint32_t* start_pos,
               std::uint32_t capacity, hipStream_t stream) {
  hipLaunchKernelGGL(StoreRowsKernel<>, dim3(n_tokens), dim3(kThreads), 0,
                     stream, src, dst, row_dim, start_pos, capacity,
                     AttentionBatchTable{});
}

void PoolIndexerBlocks(const float* raw_keys, const float* gamma,
                       __half* blocks, const std::uint32_t* first_block,
                       const std::uint32_t* start_pos, std::uint32_t n_tokens,
                       std::uint32_t grid_blocks, std::uint32_t ratio,
                       std::uint32_t dim, std::uint32_t rotary_dim, float theta,
                       float eps, std::uint32_t capacity, hipStream_t stream,
                       const qwen::vision::DeviceRope* rope,
                       const YarnRope& yarn) {
  if (grid_blocks == 0) {
    return;
  }
  if (yarn.enabled != 0)
    hipLaunchKernelGGL(PoolBlocksKernel<true>, dim3(grid_blocks),
                       dim3(kThreads), 0, stream, raw_keys, gamma, blocks,
                       first_block, start_pos, n_tokens, ratio, dim, rotary_dim,
                       theta, eps, capacity, rope, yarn, AttentionBatchTable{});
  else
    hipLaunchKernelGGL(PoolBlocksKernel<false>, dim3(grid_blocks),
                       dim3(kThreads), 0, stream, raw_keys, gamma, blocks,
                       first_block, start_pos, n_tokens, ratio, dim, rotary_dim,
                       theta, eps, capacity, rope, yarn, AttentionBatchTable{});
}

void RerotateKeys(const __half* source, __half* destination,
                  std::uint32_t first_row, std::uint32_t n_rows,
                  std::uint32_t heads, std::uint32_t head_dim,
                  std::uint32_t rotary, std::uint32_t pos_stride, float theta,
                  const qwen::vision::DeviceRope* rope, const YarnRope& from,
                  const YarnRope& to, hipStream_t stream) {
  if (n_rows == 0 || heads == 0 || rotary == 0) {
    return;
  }
  const dim3 grid(n_rows, heads), block(rotary / 2);
  const std::uint32_t width = heads * head_dim;
  if (from.enabled != 0 && to.enabled != 0)
    hipLaunchKernelGGL((RerotateKeysKernel<true, true>), grid, block, 0, stream,
                       source, destination, first_row, width, head_dim, rotary,
                       pos_stride, theta, rope, from, to);
  else if (from.enabled != 0)
    hipLaunchKernelGGL((RerotateKeysKernel<true, false>), grid, block, 0,
                       stream, source, destination, first_row, width, head_dim,
                       rotary, pos_stride, theta, rope, from, to);
  else if (to.enabled != 0)
    hipLaunchKernelGGL((RerotateKeysKernel<false, true>), grid, block, 0,
                       stream, source, destination, first_row, width, head_dim,
                       rotary, pos_stride, theta, rope, from, to);
}

void SelectBlocks(const float* q, const __half* blocks, std::uint32_t* mask,
                  float* scores, std::uint32_t n_tokens,
                  const std::uint32_t* start_pos, std::uint32_t first_token,
                  std::uint32_t heads, std::uint32_t dim, std::uint32_t ratio,
                  std::uint32_t budget, std::uint32_t mask_words,
                  std::uint32_t max_blocks, hipStream_t stream,
                  std::uint32_t live_blocks) {
  if (heads != kSelectHeads || dim != kSelectDim) {
    return;
  }
  // Graph grids are sized by max_blocks so a captured decode graph replays
  // at any position; blocks past the live range return at once. An eager
  // launch passes its live range, sparing the empty workgroups.
  const std::uint32_t grid_blocks =
      live_blocks != 0 ? std::min(live_blocks, max_blocks) : max_blocks;
  // Prompt passes (more than 8 rows) score on the matrix cores; decode and
  // draft verification keep SelectScoreKernel.
  if (n_tokens > 8) {
    auto* key_max = reinterpret_cast<std::uint32_t*>(
        scores + (static_cast<std::size_t>(n_tokens) * max_blocks));
    (void)hipMemsetAsync(key_max, 0, kSelectDim * sizeof(std::uint32_t),
                         stream);
    const dim3 wgrid(
        (n_tokens + kSelTok - 1) / kSelTok,
        (grid_blocks + (kSelKeys * kSelChunks) - 1) / (kSelKeys * kSelChunks));
    hipLaunchKernelGGL(SelectScoreWmmaKernel, wgrid, dim3(256), 0, stream, q,
                       blocks, scores, n_tokens, start_pos, first_token, ratio,
                       budget, max_blocks, grid_blocks, key_max);
    hipLaunchKernelGGL((SelectMarkKernel<kThreads, true>), dim3(n_tokens),
                       dim3(kThreads), 0, stream, mask, scores, start_pos,
                       first_token, ratio, budget, mask_words, max_blocks, q,
                       blocks, key_max, AttentionBatchTable{});
    return;
  } else {
    const dim3 grid(n_tokens, (grid_blocks + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(SelectScoreKernel<>, grid, dim3(kThreads), 0, stream, q,
                       blocks, scores, n_tokens, start_pos, first_token, ratio,
                       budget, max_blocks, AttentionBatchTable{});
  }
  constexpr std::uint32_t kNarrowMarkThreads = 1024;
  const auto mark = n_tokens <= 4 ? SelectMarkKernel<kNarrowMarkThreads>
                                  : SelectMarkKernel<kThreads>;
  hipLaunchKernelGGL(
      mark, dim3(n_tokens), dim3(n_tokens <= 4 ? kNarrowMarkThreads : kThreads),
      0, stream, mask, scores, start_pos, first_token, ratio, budget,
      mask_words, max_blocks, nullptr, nullptr, nullptr, AttentionBatchTable{});
}

void Attention(const float* q, const __half* k_cache, const __half* v_cache,
               const std::uint32_t* mask, std::uint32_t mask_words, float* out,
               float* partials, std::uint32_t splits, std::uint32_t n_tokens,
               const std::uint32_t* start_pos, std::uint32_t heads,
               std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
               hipStream_t stream, std::uint32_t* lists, std::uint32_t* counts,
               std::uint32_t list_capacity, std::uint32_t dense_extent) {
  if (d != 256) {
    return;  // the kernel is written for the model's 256-wide heads
  }
  const std::uint32_t z = partials != nullptr ? std::max(splits, 1u) : 1u;
  if (ratio != 4 || mask == nullptr || lists == nullptr || counts == nullptr ||
      list_capacity == 0) {
    lists = nullptr;
    counts = nullptr;
    list_capacity = 0;
  }
  if (lists != nullptr) {
    // Compact each row's selection once; the attention blocks of every head
    // and split then read the list. Both launches read *start_pos on device.
    hipLaunchKernelGGL(CompactSelectionKernel<>, dim3(n_tokens), dim3(kThreads),
                       0, stream, mask, mask_words, start_pos, ratio, lists,
                       counts, list_capacity, AttentionBatchTable{});
  }
  // Query heads sharing a KV head share each block's K/V loads. Two per
  // block keep enough blocks in flight for one or two rows; four suit wider
  // verification batches (measured at d32K/d128K).
  if ((heads / kv_heads) % 4 != 0) {
    return;
  }
  const auto launch = [&](auto kernel, std::uint32_t group) {
    hipLaunchKernelGGL(kernel, dim3(heads / group, n_tokens, z), dim3(kThreads),
                       0, stream, q, k_cache, v_cache, mask, mask_words, out,
                       partials, start_pos, heads, kv_heads, d, ratio, lists,
                       counts, list_capacity, dense_extent,
                       AttentionBatchTable{});
  };
  if (n_tokens <= 2) {
    launch(AttentionKernel<2>, 2);
  } else {
    launch(AttentionKernel<4>, 4);
  }
  if (z > 1) {
    hipLaunchKernelGGL(AttentionMergeKernel, dim3(heads, n_tokens),
                       dim3(kThreads), 0, stream, partials, out, heads, d, z);
  }
}

std::uint32_t WmmaCausalAttentionContextLimit(std::uint32_t heads,
                                              std::uint32_t kv_heads,
                                              std::uint32_t d,
                                              std::uint32_t ratio) {
  // Flash-Next packs 24 query heads, Qwen4-35B-A3B 16, over two KV heads.
  if (!AnyKnownGeometry([&](const Geometry& g) { return heads == g.heads; }) ||
      kv_heads != kWmmaKvHeads || d != kWmmaHeadDim || ratio != kWmmaRatio)
    return 0;
  return (std::uint32_t{1} << kWmmaMemberShift) * kWmmaRatio;
}

template<std::uint32_t kQueryHeads>
static void LaunchWmmaCausalAttention(
    const float* q, const float* gate, const __half* k_cache,
    const __half* v_cache, const std::uint32_t* mask, std::uint32_t mask_words,
    float* out, std::uint32_t n_tokens, std::uint32_t start_pos,
    hipStream_t stream, bool last_only) {
  constexpr std::uint32_t kGqa = kQueryHeads / kWmmaKvHeads;
  if (mask != nullptr) {
    constexpr std::uint32_t kPackedQueries = 4;
    const std::uint32_t first_group =
        last_only ? (n_tokens - 1) / kPackedQueries : 0;
    const dim3 grid(
        (n_tokens + kPackedQueries - 1) / kPackedQueries - first_group,
        kWmmaKvHeads);
    hipLaunchKernelGGL((WmmaCausalAttentionKernel<kPackedQueries, kWmmaKeys,
                                                  true, kQueryHeads>),
                       grid, dim3(kThreads), 0, stream, q, gate, k_cache,
                       v_cache, mask, mask_words, out, start_pos, n_tokens,
                       first_group);
    return;
  }
  const std::uint32_t first_group =
      last_only ? (n_tokens - 1) / kWmmaQueryRows : 0;
  const dim3 grid(
      (n_tokens + kWmmaQueryRows - 1) / kWmmaQueryRows - first_group,
      kWmmaKvHeads * (kGqa / kWmmaHeads));
  hipLaunchKernelGGL((WmmaCausalAttentionKernel<kWmmaQueryRows, kWmmaKeys,
                                                false, kQueryHeads>),
                     grid, dim3(kThreads), 0, stream, q, gate, k_cache, v_cache,
                     mask, mask_words, out, start_pos, n_tokens, first_group);
}

bool WmmaCausalAttention(const float* q, const float* gate,
                         const __half* k_cache, const __half* v_cache,
                         const std::uint32_t* mask, std::uint32_t mask_words,
                         float* out, std::uint32_t n_tokens,
                         std::uint32_t start_pos, std::uint32_t heads,
                         std::uint32_t kv_heads, std::uint32_t d,
                         std::uint32_t ratio, hipStream_t stream,
                         bool last_only) {
  if (WmmaCausalAttentionContextLimit(heads, kv_heads, d, ratio) == 0 ||
      n_tokens == 0) {
    return false;
  }
  if (mask != nullptr) {
    // The kernel reads the union mask over the LIVE visible extent;
    // mask_words is only the row stride and may be wider (the session
    // capacity), never narrower.
    const std::uint64_t live_blocks =
        (std::uint64_t{start_pos} + n_tokens + kWmmaRatio - 1) / kWmmaRatio;
    const std::uint64_t live_words = (live_blocks + 31) / 32;
    if (live_blocks > (std::uint64_t{1} << kWmmaMemberShift) ||
        live_words > mask_words)
      return false;
  }
  if (heads == 24) {
    LaunchWmmaCausalAttention<24>(q, gate, k_cache, v_cache, mask, mask_words,
                                  out, n_tokens, start_pos, stream, last_only);
  } else {
    LaunchWmmaCausalAttention<16>(q, gate, k_cache, v_cache, mask, mask_words,
                                  out, n_tokens, start_pos, stream, last_only);
  }
  return true;
}

bool PrepareAttentionBatch(const float* packed, std::uint32_t stride,
                           const float* q_gamma, const float* k_gamma, float* q,
                           float* gate, std::uint32_t n_rows,
                           std::uint32_t heads, std::uint32_t kv_heads,
                           std::uint32_t d, std::uint32_t rotary_dim,
                           float theta, float eps, AttentionBatchTable table,
                           hipStream_t stream) {
  // The geometry PrepareAttention accepts, at the decode width (n < 32).
  if (d == 0 || d > 256 || rotary_dim == 0 || rotary_dim > d ||
      rotary_dim % 2 != 0 || kv_heads == 0 ||
      stride < static_cast<std::size_t>(2) * (heads + kv_heads) * d) {
    return false;
  }
  if (n_rows == 0)
    return true;
  hipLaunchKernelGGL((PrepareAttentionKernel<1, false, true>),
                     dim3(n_rows, heads + kv_heads), dim3(kThreads), 0, stream,
                     packed, stride, q_gamma, k_gamma, q, gate, nullptr,
                     nullptr, heads, kv_heads, d, rotary_dim, nullptr, theta,
                     eps, nullptr, YarnRope{}, table);
  return true;
}

void StoreRowsBatch(const float* src, std::uint32_t n_rows,
                    std::uint32_t row_dim, std::uint32_t capacity,
                    AttentionBatchTable table, hipStream_t stream) {
  hipLaunchKernelGGL(StoreRowsKernel<true>, dim3(n_rows), dim3(kThreads), 0,
                     stream, src, nullptr, row_dim, nullptr, capacity, table);
}

void RopeBatch(float* x, std::uint32_t n_rows, std::uint32_t heads,
               std::uint32_t d, std::uint32_t rotary_dim, float theta,
               AttentionBatchTable table, hipStream_t stream) {
  hipLaunchKernelGGL((RopeKernel<false, true>), dim3(n_rows), dim3(kThreads), 0,
                     stream, x, heads, d, rotary_dim, nullptr, theta, nullptr,
                     YarnRope{}, table);
}

void PoolIndexerBlocksBatch(const float* gamma, std::uint32_t n_sessions,
                            std::uint32_t grid_blocks, std::uint32_t ratio,
                            std::uint32_t dim, std::uint32_t rotary_dim,
                            float theta, float eps, std::uint32_t capacity,
                            AttentionBatchTable table, hipStream_t stream) {
  if (grid_blocks == 0 || n_sessions == 0)
    return;
  hipLaunchKernelGGL(
      (PoolBlocksKernel<false, true>), dim3(grid_blocks, n_sessions),
      dim3(kThreads), 0, stream, nullptr, gamma, nullptr, nullptr, nullptr, 0U,
      ratio, dim, rotary_dim, theta, eps, capacity, nullptr, YarnRope{}, table);
}

void SelectBlocksBatch(const float* q, std::uint32_t* mask, float* scores,
                       std::uint32_t n_rows, std::uint32_t heads,
                       std::uint32_t dim, std::uint32_t ratio,
                       std::uint32_t budget, std::uint32_t mask_words,
                       std::uint32_t max_blocks, AttentionBatchTable table,
                       hipStream_t stream) {
  if (heads != kSelectHeads || dim != kSelectDim || n_rows == 0) {
    return;
  }
  // As the single-session launch: score columns past a row's complete
  // blocks return at once. The selection is the exact top `budget` with
  // lowest-index ties at any block size.
  const dim3 grid(n_rows, (max_blocks + kThreads - 1) / kThreads);
  hipLaunchKernelGGL(SelectScoreKernel<true>, grid, dim3(kThreads), 0, stream,
                     q, nullptr, scores, n_rows, nullptr, 0U, ratio, budget,
                     max_blocks, table);
  hipLaunchKernelGGL((SelectMarkKernel<kThreads, false, true>), dim3(n_rows),
                     dim3(kThreads), 0, stream, mask, scores, nullptr, 0U,
                     ratio, budget, mask_words, max_blocks, nullptr, nullptr,
                     nullptr, table);
}

void AttentionBatch(const float* q, const std::uint32_t* mask,
                    std::uint32_t mask_words, float* out, float* partials,
                    std::uint32_t splits, std::uint32_t n_rows,
                    std::uint32_t heads, std::uint32_t kv_heads,
                    std::uint32_t d, std::uint32_t ratio, std::uint32_t* lists,
                    std::uint32_t* counts, std::uint32_t list_capacity,
                    std::uint32_t dense_extent, AttentionBatchTable table,
                    hipStream_t stream) {
  // The decode route of Attention: lists at ratio 4, split partials. Without
  // a mask every row takes the dense sweep, which reads no list.
  if (d != 256 || ratio != 4 ||
      (mask != nullptr &&
       (lists == nullptr || counts == nullptr || list_capacity == 0)) ||
      partials == nullptr || (heads / kv_heads) % 4 != 0 || n_rows == 0) {
    return;
  }
  const std::uint32_t z = std::max(splits, 1U);
  if (mask == nullptr) {
    lists = nullptr;
    counts = nullptr;
    list_capacity = 0;
  } else {
    hipLaunchKernelGGL(CompactSelectionKernel<true>, dim3(n_rows),
                       dim3(kThreads), 0, stream, mask, mask_words, nullptr,
                       ratio, lists, counts, list_capacity, table);
  }
  // Every head's arithmetic is the same in a block of two or four heads.
  hipLaunchKernelGGL((AttentionKernel<4, true>), dim3(heads / 4, n_rows, z),
                     dim3(kThreads), 0, stream, q, nullptr, nullptr, mask,
                     mask_words, out, partials, nullptr, heads, kv_heads, d,
                     ratio, lists, counts, list_capacity, dense_extent, table);
  if (z > 1) {
    hipLaunchKernelGGL(AttentionMergeKernel, dim3(heads, n_rows),
                       dim3(kThreads), 0, stream, partials, out, heads, d, z);
  }
}

}  // namespace gufo::models::qwen4exp::rocm
