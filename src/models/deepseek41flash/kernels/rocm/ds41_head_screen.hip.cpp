/* The token a decode row selects, without its logits: the argmax, or a
 * seeded draw from its softmax.
 *
 * Draws. The largest of l_i / T + g_i, with g_i independent standard Gumbel
 * values, is distributed as softmax(l / T). Here g_i is a hash of the draw's
 * key and i, so a token depends on the row and the key alone, and the
 * selection is an argmax like the greedy one: score l_i + T g_i.
 *
 * Screen. A two-bit sketch of the head (2.25 bits per weight) bounds every
 * score, and only the rows that can still be the largest compute their logit,
 * as ds41_v41_gemv does it. Adapted from the Qwen output heads' sketch
 * (src/families/qwen/qwen4exp_mmq/head_sketch.hpp), for FP32 inputs and rows
 * of 5120 values.
 *
 * Codes. Weights come in blocks of 32 with a scale s >= max |w|. With u_j a
 * number in [0, 1) that belongs to column j, a weight's code is
 *   c = floor(1.5 (w / s + 1) + u_j), 0 to 3,
 * and stands for w' = s (c - 1 - u_j) / 1.5.
 *
 * Bound. Over the draw of u_j, w - w' is uniform in +-s / 3 whatever w is, and
 * independent between columns. A row's error (w - w').x is then a sum of
 * independent terms, each sub-Gaussian with variance (s x_j)^2 / 27, so it
 * exceeds z sqrt(sum_b s_b^2 |x_b|^2 / 27) with a probability of at most
 * exp(-z^2 / 2): 2^-50 for a row and an input at kDeviations. The dither is
 * fixed and depends on neither weights nor inputs, and only the row that has
 * the largest score can be lost by an excess.
 *
 * kRounding covers the inputs' 16-bit rounding, |x - x'| <= max |x_b| / 65534
 * per value against |w'| <= 4/3 s_b: at most 4/3 32 sqrt(160) / 65534 =
 * 8.3e-3 of sqrt(sum_b s_b^2 |x_b|^2), and the float sums of the exact logit
 * and of the sketch's, under 2e-3 together. */
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "ds41_draw.hpp"
#include "ds41_gemv_formats.hpp"
#include "ds41_v41.h"

namespace {

constexpr int kDim = 5120;
constexpr int kBlock = 32;  // weights per scale
constexpr int kUnit = 64;   // weights per 16 bytes of codes
constexpr int kUnits = kDim / kUnit;
constexpr int kMaxRows = 8;  // inputs of one screen
constexpr int kShards = 256;
constexpr int kExactRows = 4;  // head rows an exact block computes at once
constexpr int kChunk = 256;    // head rows per rescoring block
constexpr float kDeviations = 8.3256f;  // sqrt(100 ln 2)
constexpr float kRounding = 1.2e-2f;
constexpr float kSlack = kDeviations * 0.1924501f + kRounding;
constexpr float kMargin = 2e-5f;
constexpr int kScaleShift = 18;  // a scale code's step, in float bits

/* The sketch: this header, then each head row's kUnits code vectors, then
 * each row's 2 kUnits scale codes. Value j of a unit is at bits
 * 8 (j % 4) + 2 (j % 16 / 4) of word j / 16. */
struct Header {
  uint32_t base;  // float bits of scale code 0
  uint32_t pad[31];
};
struct View {
  Header* header;
  uint4* codes;
  uint16_t* scales;  // both blocks' codes of a unit
  __host__ __device__ View(void* sketch, uint32_t rows)
      : header(static_cast<Header*>(sketch)),
        codes(reinterpret_cast<uint4*>(header + 1)),
        scales(reinterpret_cast<uint16_t*>(codes + (uint64_t)rows * kUnits)) {}
};

/* Column j's 16 dither bits (MurmurHash3's finalizer), and u_j. */
__device__ __forceinline__ uint32_t dither_bits(uint32_t column) {
  uint32_t h = (column + 1) * 0x9E3779B9u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h >> 16;
}
__device__ __forceinline__ float dither(uint32_t column) {
  return ((float)dither_bits(column) + 0.5f) * 0x1p-16f;
}
__device__ __forceinline__ float scale_of(uint32_t base, uint32_t code) {
  return __uint_as_float(base + (code << kScaleShift));
}

/* The 256 values of super-block `blk` of `row`, in LDS. */
template<int kType>
__device__ __forceinline__ void decode_super(const uint8_t* w, uint32_t row,
                                             uint32_t blk, uint32_t per_row,
                                             float* vals) {
  using F = Format<kType>;
  const int t = threadIdx.x;
  if (t < 8) {
    float wv[32];
    F::Decode(w + ((uint64_t)row * per_row + blk) * F::kBlockBytes, t, wv);
    if constexpr (kType == 14 || kType == 13 || kType == 12) {
      const int base = kType == 14 ? OffsetQ6K32(t) : OffsetQ45K(t);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        vals[base + i] = wv[i];
        vals[base + 32 + i] = wv[16 + i];
      }
    } else {
#pragma unroll
      for (int i = 0; i < 32; ++i)
        vals[32 * t + i] = wv[i];
    }
  }
  __syncthreads();
}

/* The float bits of the head's largest magnitude; above every finite
 * value's when one is not finite. */
template<int kType>
__global__ void __launch_bounds__(256)
    sketch_range_kernel(const uint8_t* w, uint32_t* peak) {
  __shared__ float vals[256];
  __shared__ uint32_t top;
  if (threadIdx.x == 0)
    top = 0;
  for (uint32_t blk = 0; blk < kDim / 256; ++blk) {
    decode_super<kType>(w, blockIdx.x, blk, kDim / 256, vals);
    atomicMax(&top, __float_as_uint(vals[threadIdx.x]) & 0x7FFFFFFFu);
    __syncthreads();
  }
  if (threadIdx.x == 0)
    atomicMax(peak, top);
}

template<int kType>
__global__ void __launch_bounds__(256)
    sketch_encode_kernel(const uint8_t* w, void* sketch, uint32_t rows) {
  __shared__ float vals[256];
  __shared__ uint32_t tops[8], words[16];
  const View view(sketch, rows);
  const uint32_t base = view.header->base;
  const uint32_t row = blockIdx.x;
  const int t = threadIdx.x;
  for (uint32_t blk = 0; blk < kDim / 256; ++blk) {
    if (t < 8)
      tops[t] = 0;
    if (t < 16)
      words[t] = 0;
    decode_super<kType>(w, row, blk, kDim / 256, vals);
    const float v = vals[t];
    atomicMax(&tops[t / kBlock], __float_as_uint(v) & 0x7FFFFFFFu);
    __syncthreads();
    /* The smallest scale that is not below the largest magnitude. */
    const uint32_t top = tops[t / kBlock];
    const uint32_t code =
        top <= base ? 0u
                    : (top - base + (1u << kScaleShift) - 1u) >> kScaleShift;
    const float at = 1.5f * (v / scale_of(base, code) + 1.0f) +
                     dither(blk * 256 + (uint32_t)t);
    const uint32_t c = (uint32_t)min(max((int)floorf(at), 0), 3);
    atomicOr(&words[t / 16], c << (8 * (t % 4) + 2 * (t % 16 / 4)));
    __syncthreads();
    const uint64_t unit = (uint64_t)row * kUnits + blk * 4;
    if (t < 16)
      reinterpret_cast<uint32_t*>(view.codes + unit)[t] = words[t];
    if (t % kBlock == 0)
      reinterpret_cast<uint8_t*>(view.scales + unit)[t / kBlock] =
          (uint8_t)code;
    __syncthreads();
  }
}

/* One unit of an input: 16-bit fixed-point values in the order of the codes
 * (word 4 w + p goes with bits 2 p of code word w), their upper bytes signed;
 * and for each of its two blocks the scale times 2 / 3, minus the dither's
 * dot and the squared norm. */
struct Unit {
  uint32_t hi[16], lo[16];
  float4 dot;  // scale 0, dither 0, scale 1, dither 1
  float2 square;
  float2 pad;
};
static_assert(sizeof(Unit) == 160);

/* Device words of a screen, zero between launches: each shard's best
 * screened row per input, the thresholds, the best exact scores and the
 * rescoring blocks that finished. */
struct Scratch {
  unsigned long long shard[kMaxRows][kShards];
  unsigned long long best[kMaxRows];
  float threshold[kMaxRows];
  uint32_t done;
  Unit units[kMaxRows][kUnits];
};
static_assert(sizeof(Scratch) <= DS41_V41_HEAD_SCREEN_SCRATCH_BYTES);

__global__ void __launch_bounds__(256)
    prepare_kernel(const float* __restrict__ x, Scratch* __restrict__ sc,
                   uint32_t blocks) {
  const uint32_t i = blockIdx.x * 256 + threadIdx.x;  // block of 32 values
  if (i >= blocks)
    return;
  const uint32_t token = i / (2 * kUnits), b = i % (2 * kUnits);
  const float* xb = x + (uint64_t)i * kBlock;
  float v[kBlock];
  float top = 0.0f;
  double square = 0.0;
#pragma unroll
  for (int j = 0; j < kBlock; ++j)
    v[j] = xb[j];
#pragma unroll
  for (int j = 0; j < kBlock; ++j) {
    top = fmaxf(top, fabsf(v[j]));
    square += (double)v[j] * (double)v[j];
  }
  /* A row with a value that is not finite keeps NaN bounds: every head row
   * is computed. */
  const float d = top > 0.0f ? top / 32767.0f : 1.0f;
  Unit& u = sc->units[token][b / 2];
  uint32_t hi[8] = {}, lo[8] = {};
  double dithered = 0.0;
#pragma unroll
  for (int j = 0; j < kBlock; ++j) {
    const int q = min(max((int)rintf(v[j] / d), -32767), 32767);
    const int word = 4 * (j / 16) + j % 16 / 4;
    hi[word] |= ((uint32_t)(q >> 8) & 0xFFu) << (8 * (j % 4));
    lo[word] |= ((uint32_t)q & 0xFFu) << (8 * (j % 4));
    dithered += (double)q * (1.0 + (double)dither(b * kBlock + j));
  }
  const int at = 8 * (b % 2);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    u.hi[at + k] = hi[k];
    u.lo[at + k] = lo[k];
  }
  reinterpret_cast<float2*>(&u.dot)[b % 2] =
      make_float2(d / 1.5f, (float)-dithered);
  reinterpret_cast<float*>(&u.square)[b % 2] = (float)square;
}

/* Order-preserving image of a float, and the word that orders rows by score,
 * then by the lowest row; 0 is empty. */
__device__ __forceinline__ uint32_t float_order(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ unsigned long long nomination(float v,
                                                         uint32_t row) {
  return ((unsigned long long)float_order(v) << 32) | (0xFFFFFFFFu - row);
}
__device__ __forceinline__ uint32_t nominated_row(unsigned long long key) {
  return 0xFFFFFFFFu - (uint32_t)key;
}

struct Part {
  float dot, square;
};
__device__ __forceinline__ Part score_unit(const uint4& codes, uint32_t scales,
                                           uint32_t base, const Unit& x) {
  const uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
  int hi[2] = {0, 0}, lo[2] = {0, 0};
#pragma unroll
  for (int w = 0; w < 4; ++w)
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint32_t c = (words[w] >> (2 * p)) & 0x03030303u;
      hi[w / 2] = __builtin_amdgcn_sudot4(false, c, true, x.hi[4 * w + p],
                                          hi[w / 2], false);
      lo[w / 2] = __builtin_amdgcn_sudot4(false, c, false, x.lo[4 * w + p],
                                          lo[w / 2], false);
    }
  const float s0 = scale_of(base, scales & 0xFFu);
  const float s1 = scale_of(base, scales >> 8);
  return {fmaf(s1 * x.dot.z, (float)(256 * hi[1] + lo[1]) + x.dot.w,
               s0 * x.dot.x * ((float)(256 * hi[0] + lo[0]) + x.dot.y)),
          fmaf(s0 * s0, x.square.x, s1 * s1 * x.square.y)};
}

/* Bounds of every head row's score for `kRows` inputs, and each shard's best
 * screened row. A wave takes kPairs pairs of head rows: 2.5 units of each row
 * per lane. */
constexpr int kScreenWaves = 8;
template<int kRows, int kPairs>
__global__ void __launch_bounds__(32 * kScreenWaves)
    screen_kernel(const void* __restrict__ sketch, Scratch* __restrict__ sc,
                  float* __restrict__ bounds, uint32_t rows,
                  ds41_v41_draws draws) {
  constexpr int kLaneUnits = 5;
  constexpr int kBlockRows = 2 * kPairs * kScreenWaves;
  static_assert(kLaneUnits * 32 == 2 * kUnits);
  __shared__ unsigned long long block_best[kRows];
  if (threadIdx.x < kRows)
    block_best[threadIdx.x] = 0;
  const View view(const_cast<void*>(sketch), rows);
  const uint32_t lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const uint32_t row0 = blockIdx.x * kBlockRows + wave * 2 * kPairs;
  uint4 codes[kPairs][kLaneUnits];
  uint32_t scales[kPairs][kLaneUnits];
#pragma unroll
  for (int q = 0; q < kPairs; ++q) {
    const uint64_t start =
        (uint64_t)min(row0 + 2 * q, rows - 2) * kUnits + lane;
#pragma unroll
    for (int j = 0; j < kLaneUnits; ++j) {
      codes[q][j] = view.codes[start + 32 * j];
      scales[q][j] = view.scales[start + 32 * j];
    }
  }
  const uint32_t base = view.header->base;
  __syncthreads();
#pragma unroll 1
  for (int t = 0; t < kRows; ++t) {
    /* The pair's units in order: vectors 0 and 1 are the first row's, 3 and 4
     * the second's, and lanes from 16 on hold the second's in vector 2. */
    float dot[kPairs][2], square[kPairs][2];
#pragma unroll
    for (int q = 0; q < kPairs; ++q)
      dot[q][0] = dot[q][1] = square[q][0] = square[q][1] = 0.0f;
#pragma unroll
    for (int j = 0; j < kLaneUnits; ++j) {
      const uint32_t at = lane + 32 * j;
      const uint32_t second = at >= kUnits;
      const Unit x = sc->units[t][at - second * kUnits];
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        const Part p = score_unit(codes[q][j], scales[q][j], base, x);
        if (second) {
          dot[q][1] += p.dot;
          square[q][1] += p.square;
        } else {
          dot[q][0] += p.dot;
          square[q][0] += p.square;
        }
      }
    }
#pragma unroll
    for (int q = 0; q < kPairs; ++q) {
      /* Lanes below 16 finish the pair's first row, the others its second. */
      const int own = lane / 16;
      float v = dot[q][own] + __shfl_xor(dot[q][own ^ 1], 16, 32);
      float c = square[q][own] + __shfl_xor(square[q][own ^ 1], 16, 32);
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) {
        v += __shfl_xor(v, o, 32);
        c += __shfl_xor(c, o, 32);
      }
      if (lane % 16 != 0)
        continue;
      const uint32_t row = row0 + 2 * q + own;
      if (row >= rows)
        continue;
      c = kSlack * sqrtf(c);
      const float g = ds41_draw_noise(draws, t, row);
      const float s = v + g;
      bounds[(uint64_t)t * rows + row] =
          s + c + kMargin * (fabsf(v) + fabsf(g) + c);
      if (isfinite(s))
        atomicMax(&block_best[t], nomination(s, row));
    }
  }
  __syncthreads();
  if (threadIdx.x < kRows && block_best[threadIdx.x] != 0)
    atomicMax(&sc->shard[threadIdx.x][blockIdx.x % kShards],
              block_best[threadIdx.x]);
}

/* The logits of head rows ids[0 .. kExactRows), as gemv_rows computes them
 * for one token in eight slices; lane 8 r of wave 0 returns row r's. */
template<int kType>
__device__ __forceinline__ float exact_logits(const uint8_t* __restrict__ w,
                                              const float* __restrict__ x,
                                              const uint32_t* ids,
                                              float (&partial)[8][32]) {
  using F = Format<kType>;
  constexpr uint32_t kBlocks = kDim / 256;
  const int lane = threadIdx.x % 32, slice = threadIdx.x / 32;
  const int t = lane % 8;
  const uint8_t* base = w + (uint64_t)ids[lane / 8] * kBlocks * F::kBlockBytes;
  float acc = 0.0f;
  for (uint32_t blk = slice; blk < kBlocks; blk += 8) {
    float wv[32];
    F::Decode(base + (uint64_t)blk * F::kBlockBytes, t, wv);
    acc = F::Dot(acc, wv, t, x + blk * 256);
  }
#pragma unroll
  for (int o = 4; o > 0; o >>= 1)
    acc += __shfl_xor(acc, o, 32);
  partial[slice][lane] = acc;
  __syncthreads();
  if (slice != 0)
    return 0.0f;
  {
#pragma clang fp reassociate(off)
#pragma unroll
    for (int s = 1; s < 8; ++s)
      acc += partial[s][lane];
  }
  return acc;
}

/* Input t's threshold: the best exact score among its kExactRows best
 * nominees (-inf without a finite one). Clears the shards. */
template<int kType>
__global__ void __launch_bounds__(256)
    nominee_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                   Scratch* __restrict__ sc, ds41_v41_draws draws) {
  __shared__ unsigned long long top[kExactRows];
  __shared__ uint32_t ids[kExactRows];
  __shared__ float partial[8][32], scores[kExactRows];
  const int t = blockIdx.x, i = threadIdx.x;
  unsigned long long key = sc->shard[t][i];
  sc->shard[t][i] = 0;
  if (i < kExactRows)
    top[i] = 0;
  __syncthreads();
  for (int r = 0; r < kExactRows; ++r) {
    atomicMax(&top[r], key);
    __syncthreads();
    if (key == top[r])
      key = 0;
    if (i == 0)
      ids[r] = top[r] != 0 ? nominated_row(top[r]) : 0;
    __syncthreads();
  }
  const float v = exact_logits<kType>(w, x + (uint64_t)t * kDim, ids, partial);
  if (i < 32 && i % 8 == 0) {
    const int r = i / 8;
    const float s =
        isfinite(v) ? v + ds41_draw_noise(draws, t, ids[r]) : -INFINITY;
    scores[r] = top[r] != 0 && isfinite(s) ? s : -INFINITY;
  }
  __syncthreads();
  if (i == 0) {
    float best = -INFINITY;
#pragma unroll
    for (int r = 0; r < kExactRows; ++r)
      best = fmaxf(best, scores[r]);
    sc->threshold[t] = best;
    sc->best[t] = 0;
  }
}

/* The exact score of every row whose bound reaches the threshold (or is not
 * a number); the last block stores each input's best row, -1 without a finite
 * one. */
template<int kType>
__global__ void __launch_bounds__(kChunk)
    rescore_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                   const float* __restrict__ bounds, Scratch* __restrict__ sc,
                   int32_t* __restrict__ tokens, uint32_t rows, uint32_t n,
                   ds41_v41_draws draws) {
  __shared__ uint32_t list[kChunk + kExactRows], ids[kExactRows], count;
  __shared__ float partial[8][32];
  __shared__ unsigned long long best;
  __shared__ bool last;
  const uint32_t i = threadIdx.x;
  const uint32_t row = blockIdx.x * kChunk + i;
  for (uint32_t t = 0; t < n; ++t) {
    if (i == 0) {
      count = 0;
      best = 0;
    }
    __syncthreads();
    if (row < rows && !(bounds[(uint64_t)t * rows + row] < sc->threshold[t]))
      list[atomicAdd(&count, 1u)] = row;
    __syncthreads();
    const uint32_t found = count;
    for (uint32_t at = 0; at < found; at += kExactRows) {
      if (i < kExactRows)
        ids[i] = list[min(at + i, found - 1)];
      __syncthreads();
      const float v =
          exact_logits<kType>(w, x + (uint64_t)t * kDim, ids, partial);
      if (i < 32 && i % 8 == 0) {
        const float s = v + ds41_draw_noise(draws, t, ids[i / 8]);
        if (isfinite(v) && isfinite(s))
          atomicMax(&best, nomination(s, ids[i / 8]));
      }
      __syncthreads();
    }
    if (i == 0 && best != 0)
      atomicMax(&sc->best[t], best);
    __syncthreads();
  }
  if (i == 0) {
    __threadfence();
    last = atomicAdd(&sc->done, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last)
    return;
  __threadfence();
  if (i < n) {
    const unsigned long long key = atomicAdd(&sc->best[i], 0ull);
    tokens[i] = key != 0 ? (int32_t)nominated_row(key) : -1;
  }
  if (i == 0)
    sc->done = 0;
}

/* The same selection from whole logits rows. */
constexpr uint32_t kDrawBlocks = 64;
__device__ unsigned long long g_draw_best[DS41_V41_MAX_DRAWS];
__device__ uint32_t g_draw_done[DS41_V41_MAX_DRAWS];
__global__ void __launch_bounds__(256)
    draw_rows_kernel(const float* __restrict__ logits, uint32_t n,
                     ds41_v41_draws draws, int32_t* __restrict__ tokens) {
  __shared__ unsigned long long best;
  __shared__ bool last;
  const uint32_t t = blockIdx.y;
  if (threadIdx.x == 0)
    best = 0;
  __syncthreads();
  unsigned long long key = 0;
  for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < n;
       i += kDrawBlocks * 256) {
    const float v = logits[(uint64_t)t * n + i];
    const float s = v + ds41_draw_noise(draws, t, i);
    if (isfinite(v) && isfinite(s))
      key = max(key, nomination(s, i));
  }
  atomicMax(&best, key);
  __syncthreads();
  if (threadIdx.x != 0)
    return;
  atomicMax(&g_draw_best[t], best);
  __threadfence();
  if (atomicAdd(&g_draw_done[t], 1u) != kDrawBlocks - 1)
    return;
  __threadfence();
  const unsigned long long top = atomicExch(&g_draw_best[t], 0ull);
  tokens[t] = top != 0 ? (int32_t)nominated_row(top) : -1;
  g_draw_done[t] = 0;
}

int launched(const char* what) {
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess)
    return 0;
  fprintf(stderr, "ds41: %s launch failed: %s\n", what, hipGetErrorString(err));
  return 1;
}

template<int kType>
int build(const void* w, uint32_t rows, void* sketch) {
  auto* header = static_cast<Header*>(sketch);
  uint32_t peak = 0;
  if (hipMemset(header, 0, sizeof(Header)) != hipSuccess)
    return 1;
  sketch_range_kernel<kType>
      <<<rows, 256>>>(static_cast<const uint8_t*>(w), &header->base);
  if (launched("head sketch range") ||
      hipMemcpy(&peak, &header->base, sizeof(peak), hipMemcpyDeviceToHost) !=
          hipSuccess)
    return 1;
  constexpr uint32_t kStep = 1u << kScaleShift, kSpan = 255u << kScaleShift;
  const uint32_t top = (peak + kStep - 1) / kStep * kStep;
  /* Scales stay normal, and far enough from the smallest ones to square. */
  if (top >= 0x7F800000u || top < 0x30000000u)
    return 1;
  const uint32_t base = top - kSpan;
  if (hipMemcpy(&header->base, &base, sizeof(base), hipMemcpyHostToDevice) !=
      hipSuccess)
    return 1;
  sketch_encode_kernel<kType>
      <<<rows, 256>>>(static_cast<const uint8_t*>(w), sketch, rows);
  return launched("head sketch") || hipDeviceSynchronize() != hipSuccess;
}

template<int kType>
void rescore(const void* w, const float* x, const float* bounds, Scratch* sc,
             int32_t* tokens, uint32_t rows, uint32_t n,
             const ds41_v41_draws& draws) {
  const auto* wp = static_cast<const uint8_t*>(w);
  nominee_kernel<kType><<<n, 256>>>(wp, x, sc, draws);
  rescore_kernel<kType><<<(rows + kChunk - 1) / kChunk, kChunk>>>(
      wp, x, bounds, sc, tokens, rows, n, draws);
}

template<int kRows, int kPairs>
void screen(const void* sketch, Scratch* sc, float* bounds, uint32_t rows,
            const ds41_v41_draws& draws) {
  constexpr uint32_t kBlockRows = 2 * kPairs * kScreenWaves;
  screen_kernel<kRows, kPairs>
      <<<(rows + kBlockRows - 1) / kBlockRows, 32 * kScreenWaves>>>(
          sketch, sc, bounds, rows, draws);
}

}  // namespace

extern "C" uint64_t ds41_v41_head_sketch_bytes(int type, uint32_t rows,
                                               uint32_t k) {
  if ((type != 8 && type != 13 && type != 14) || k != kDim || rows < 256 ||
      rows % 2 != 0)
    return 0;
  return sizeof(Header) + (uint64_t)rows * kUnits * (16 + 2);
}

extern "C" int ds41_v41_head_sketch(int type, const void* w, uint32_t rows,
                                    uint32_t k, void* sketch) {
  if (!w || !sketch || ds41_v41_head_sketch_bytes(type, rows, k) == 0)
    return 1;
  return type == 8    ? build<8>(w, rows, sketch)
         : type == 13 ? build<13>(w, rows, sketch)
                      : build<14>(w, rows, sketch);
}

extern "C" int ds41_v41_head_select(int type, const void* w, const void* sketch,
                                    const float* x, uint32_t rows, uint32_t n,
                                    const ds41_v41_draws* draws, float* bounds,
                                    void* scratch, int32_t* tokens) {
  if (!w || !sketch || !x || !draws || !bounds || !scratch || !tokens ||
      n == 0 || n > DS41_V41_MAX_DRAWS ||
      ds41_v41_head_sketch_bytes(type, rows, kDim) == 0)
    return 1;
  auto* sc = static_cast<Scratch*>(scratch);
  for (uint32_t at = 0; at < n; at += kMaxRows) {
    const uint32_t count = min(n - at, (uint32_t)kMaxRows);
    ds41_v41_draws part{};
    for (uint32_t t = 0; t < count; ++t) {
      part.temperature[t] = draws->temperature[at + t];
      part.key[t] = draws->key[at + t];
    }
    const float* xt = x + (uint64_t)at * kDim;
    const uint32_t blocks = count * 2 * kUnits;
    prepare_kernel<<<(blocks + 255) / 256, 256>>>(xt, sc, blocks);
    switch (count) {
      case 1:
        screen<1, 2>(sketch, sc, bounds, rows, part);
        break;
      case 2:
        screen<2, 2>(sketch, sc, bounds, rows, part);
        break;
      case 3:
        screen<3, 2>(sketch, sc, bounds, rows, part);
        break;
      case 4:
        screen<4, 2>(sketch, sc, bounds, rows, part);
        break;
      case 5:
        screen<5, 2>(sketch, sc, bounds, rows, part);
        break;
      case 6:
        screen<6, 2>(sketch, sc, bounds, rows, part);
        break;
      case 7:
        screen<7, 2>(sketch, sc, bounds, rows, part);
        break;
      default:
        screen<8, 2>(sketch, sc, bounds, rows, part);
        break;
    }
    if (type == 8)
      rescore<8>(w, xt, bounds, sc, tokens + at, rows, count, part);
    else if (type == 13)
      rescore<13>(w, xt, bounds, sc, tokens + at, rows, count, part);
    else
      rescore<14>(w, xt, bounds, sc, tokens + at, rows, count, part);
  }
  return launched("head select");
}

extern "C" int ds41_v41_draw_rows(const float* logits, uint32_t n,
                                  uint32_t rows, const ds41_v41_draws* draws,
                                  int32_t* tokens) {
  if (!logits || !draws || !tokens || n == 0 || rows == 0 ||
      rows > DS41_V41_MAX_DRAWS)
    return 1;
  draw_rows_kernel<<<dim3(kDrawBlocks, rows), 256>>>(logits, n, *draws, tokens);
  return launched("draw rows");
}
