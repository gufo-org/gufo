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
 * as ds41_v41_gemv does it. Adapted from an earlier sketch of the Qwen output
 * heads (src/families/qwen/qwen4exp_mmq/head_sketch.hpp at 761e35580), for
 * FP32 inputs and rows of 5120 values.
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
 * Inputs take 8 bits a value, rounded up or down by a second, independent
 * dither v_j: x' = d_b floor(x / d_b + v_j) with d_b = max |x_b| / 127. That
 * error has mean zero and spans d_b, so against |w'| <= 4/3 s_b each term is
 * sub-Gaussian with variance (4/3 s_b d_b)^2 / 4 for any codes. Both errors
 * together have sum_b s_b^2 (|x_b|^2 + 384 d_b^2) / 27, at most 1.2% more
 * deviation than exact inputs.
 *
 * kRounding covers the float sums of the exact logit and of the sketch's,
 * under 2e-3 of sqrt(sum_b s_b^2 |x_b|^2) together.
 *
 * Halves. A TP2 rank selects among its own rows, the tokens from `first` on,
 * and keeps the selection's nomination: the larger of the two ranks' is the
 * whole head's. */
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "ds41_draw.hpp"
#include "ds41_gemv_formats.hpp"
#include "ds41_launch.hpp"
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
constexpr float kRounding = 4e-3f;
constexpr float kSlack = kDeviations * 0.1924501f + kRounding;
constexpr float kMargin = 2e-5f;
constexpr int kScaleShift = 18;  // a scale code's step, in float bits

/* The sketch: this header, then the code vectors, then the scale codes, both
 * by groups of kGroup head rows, unit by unit, so that a wave with a row per
 * lane reads a unit with one load. Value j of a unit is at bits
 * 8 (j % 4) + 2 (j % 16 / 4) of word j / 16. */
constexpr int kGroup = 32;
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
  __device__ __forceinline__ static uint64_t at(uint32_t row, uint32_t unit) {
    return ((uint64_t)(row / kGroup) * kUnits + unit) * kGroup + row % kGroup;
  }
};

/* Column j's dither bits (MurmurHash3's finalizer): the upper half is u_j, the
 * lower half v_j. */
__device__ __forceinline__ uint32_t dither_bits(uint32_t column) {
  uint32_t h = (column + 1) * 0x9E3779B9u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h;
}
__device__ __forceinline__ float dither(uint32_t column) {
  return ((float)(dither_bits(column) >> 16) + 0.5f) * 0x1p-16f;
}
__device__ __forceinline__ float input_dither(uint32_t column) {
  return ((float)(dither_bits(column) & 0xFFFFu) + 0.5f) * 0x1p-16f;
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
    const uint64_t unit = View::at(row, blk * 4 + t / kUnit);
    if (t < 16)
      reinterpret_cast<uint32_t*>(
          view.codes + View::at(row, blk * 4 + t / 4))[t % 4] = words[t];
    if (t % kBlock == 0)
      reinterpret_cast<uint8_t*>(view.scales + unit)[t / kBlock % 2] =
          (uint8_t)code;
    __syncthreads();
  }
}

/* One unit of an input: signed 8-bit values in the order of the codes (word
 * 4 w + p goes with bits 2 p of code word w); and for each of its two blocks
 * the scale times 2 / 3, minus the dither's dot, and the squared norm with the
 * rounding's share. */
struct Unit {
  uint32_t q[16];
  float4 dot;  // scale 0, dither 0, scale 1, dither 1
  float2 square;
  float2 pad;
};
static_assert(sizeof(Unit) == 96);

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
  const float d = top > 0.0f ? top / 127.0f : 1.0f;
  Unit& u = sc->units[token][b / 2];
  uint32_t codes[8] = {};
  double dithered = 0.0;
#pragma unroll
  for (int j = 0; j < kBlock; ++j) {
    const uint32_t column = b * kBlock + j;
    const int q =
        min(max((int)floorf(v[j] / d + input_dither(column)), -127), 127);
    const int word = 4 * (j / 16) + j % 16 / 4;
    codes[word] |= ((uint32_t)q & 0xFFu) << (8 * (j % 4));
    dithered += (double)q * (1.0 + (double)dither(column));
  }
  const int at = 8 * (b % 2);
#pragma unroll
  for (int k = 0; k < 8; ++k)
    u.q[at + k] = codes[k];
  reinterpret_cast<float2*>(&u.dot)[b % 2] =
      make_float2(d / 1.5f, (float)-dithered);
  reinterpret_cast<float*>(&u.square)[b % 2] =
      (float)(square + 384.0 * (double)d * (double)d);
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

/* Bounds of every head row's score for `kRows` inputs, and each shard's best
 * screened row. A block takes a group of head rows, one per lane, and each of
 * its waves kWaveUnits units of them: the inputs are uniform in a wave and come
 * through scalar loads, and the vector unit loads only the sketch. */
constexpr int kScreenWaves = 8;
constexpr int kWaveUnits = kUnits / kScreenWaves;
template<int kRows>
__global__ void __launch_bounds__(kGroup* kScreenWaves)
    screen_kernel(const void* __restrict__ sketch,
                  const Unit* __restrict__ units, Scratch* __restrict__ sc,
                  float* __restrict__ bounds, uint32_t rows, uint32_t first,
                  ds41_v41_draws draws, uint64_t* __restrict__ started,
                  uint32_t group_bytes) {
  /* `started` is an argument of its own: after an atomic that may alias the
   * units the compiler takes no scalar loads of them. */
  ds41_meter_add({started, group_bytes});
  static_assert(kRows <= kScreenWaves && kUnits % kScreenWaves == 0);
  __shared__ float part[kScreenWaves][kRows][2][kGroup];
  __shared__ unsigned long long block_best[kRows];
  const View view(const_cast<void*>(sketch), rows);
  const uint32_t lane = threadIdx.x % kGroup;
  const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kGroup);
  const uint32_t row = blockIdx.x * kGroup + lane;
  const uint32_t unit0 = wave * kWaveUnits;
  uint4 codes[kWaveUnits];
  uint32_t scales[kWaveUnits];
#pragma unroll
  for (int j = 0; j < kWaveUnits; ++j) {
    const uint64_t at =
        ((uint64_t)blockIdx.x * kUnits + unit0 + j) * kGroup + lane;
    codes[j] = view.codes[at];
    scales[j] = view.scales[at];
  }
  const uint32_t base = view.header->base;
  float dot[kRows] = {}, square[kRows] = {};
#pragma unroll
  for (int j = 0; j < kWaveUnits; ++j) {
    const uint32_t words[4] = {codes[j].x, codes[j].y, codes[j].z, codes[j].w};
    uint32_t c[16];
#pragma unroll
    for (int k = 0; k < 16; ++k)
      c[k] = (words[k / 4] >> (2 * (k % 4))) & 0x03030303u;
    const float s0 = scale_of(base, scales[j] & 0xFFu);
    const float s1 = scale_of(base, scales[j] >> 8);
    const float s00 = s0 * s0, s11 = s1 * s1;
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
      const Unit& x = units[t * kUnits + unit0 + j];
      int sum[2] = {0, 0};
#pragma unroll
      for (int k = 0; k < 16; ++k)
        sum[k / 8] = __builtin_amdgcn_sudot4(false, c[k], true, x.q[k],
                                             sum[k / 8], false);
      dot[t] = fmaf(s0 * x.dot.x, (float)sum[0] + x.dot.y, dot[t]);
      dot[t] = fmaf(s1 * x.dot.z, (float)sum[1] + x.dot.w, dot[t]);
      square[t] = fmaf(s00, x.square.x, square[t]);
      square[t] = fmaf(s11, x.square.y, square[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < kRows; ++t) {
    part[wave][t][0][lane] = dot[t];
    part[wave][t][1][lane] = square[t];
  }
  if (threadIdx.x < kRows)
    block_best[threadIdx.x] = 0;
  __syncthreads();
  /* Wave t finishes input t. */
  if (wave < kRows) {
    float v = 0.0f, e = 0.0f;
#pragma unroll
    for (int w = 0; w < kScreenWaves; ++w) {
      v += part[w][wave][0][lane];
      e += part[w][wave][1][lane];
    }
    e = kSlack * sqrtf(e);
    const float g = ds41_draw_noise(draws, wave, first + row);
    const float s = v + g;
    bounds[(uint64_t)wave * rows + row] =
        s + e + kMargin * (fabsf(v) + fabsf(g) + e);
    if (isfinite(s))
      atomicMax(&block_best[wave], nomination(s, row));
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
                   Scratch* __restrict__ sc, uint32_t first,
                   ds41_v41_draws draws) {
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
        isfinite(v) ? v + ds41_draw_noise(draws, t, first + ids[r]) : -INFINITY;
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
 * a number); the last block stores each input's best token, -1 without a
 * finite one, or with `keys` its nomination, 0 without one. */
template<int kType>
__global__ void __launch_bounds__(kChunk)
    rescore_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                   const float* __restrict__ bounds, Scratch* __restrict__ sc,
                   int32_t* __restrict__ tokens,
                   unsigned long long* __restrict__ keys, uint32_t rows,
                   uint32_t first, uint32_t n, ds41_v41_draws draws) {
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
        const float s = v + ds41_draw_noise(draws, t, first + ids[i / 8]);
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
    /* A nomination's lower word falls as its row grows. */
    if (keys)
      keys[i] = key != 0 ? key - first : 0;
    else
      tokens[i] = key != 0 ? (int32_t)(first + nominated_row(key)) : -1;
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
             int32_t* tokens, unsigned long long* keys, uint32_t rows,
             uint32_t first, uint32_t n, const ds41_v41_draws& draws) {
  const auto* wp = static_cast<const uint8_t*>(w);
  nominee_kernel<kType><<<n, 256>>>(wp, x, sc, first, draws);
  rescore_kernel<kType><<<(rows + kChunk - 1) / kChunk, kChunk>>>(
      wp, x, bounds, sc, tokens, keys, rows, first, n, draws);
}

template<int kRows>
void screen(const void* sketch, Scratch* sc, float* bounds, uint32_t rows,
            uint32_t first, const ds41_v41_draws& draws) {
  const ds41_read_meter meter =
      ds41_meter_launch(rows / kGroup, kUnits * kGroup * sizeof(uint4));
  screen_kernel<kRows><<<rows / kGroup, kGroup * kScreenWaves>>>(
      sketch, sc->units[0], sc, bounds, rows, first, draws, meter.started,
      meter.group_bytes);
}

}  // namespace

extern "C" uint64_t ds41_v41_head_sketch_bytes(int type, uint32_t rows,
                                               uint32_t k) {
  if ((type != 8 && type != 13 && type != 14) || k != kDim || rows < 256 ||
      rows % kGroup != 0)
    return 0;
  return sizeof(Header) + (uint64_t)rows * kUnits * (16 + 2);
}

extern "C" const void* ds41_v41_head_sketch_codes(const void* sketch,
                                                  uint32_t rows,
                                                  uint64_t* bytes) {
  *bytes = (uint64_t)rows * kUnits * sizeof(uint4);
  return static_cast<const Header*>(sketch) + 1;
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
                                    void* scratch, int32_t* tokens,
                                    uint32_t first, uint64_t* keys) {
  if (!w || !sketch || !x || !draws || !bounds || !scratch ||
      !tokens == !keys || n == 0 || n > DS41_V41_MAX_DRAWS ||
      ds41_v41_head_sketch_bytes(type, rows, kDim) == 0)
    return 1;
  auto* sc = static_cast<Scratch*>(scratch);
  auto* own = reinterpret_cast<unsigned long long*>(keys);
  for (uint32_t at = 0; at < n; at += kMaxRows) {
    const uint32_t count = min(n - at, (uint32_t)kMaxRows);
    ds41_v41_draws part{};
    for (uint32_t t = 0; t < count; ++t) {
      part.temperature[t] = draws->temperature[at + t];
      part.key[t] = draws->key[at + t];
    }
    const float* xt = x + (uint64_t)at * kDim;
    const uint32_t blocks = count * 2 * kUnits;
    int32_t* const tokens_at = tokens ? tokens + at : nullptr;
    unsigned long long* const keys_at = own ? own + at : nullptr;
    prepare_kernel<<<(blocks + 255) / 256, 256>>>(xt, sc, blocks);
    switch (count) {
      case 1:
        screen<1>(sketch, sc, bounds, rows, first, part);
        break;
      case 2:
        screen<2>(sketch, sc, bounds, rows, first, part);
        break;
      case 3:
        screen<3>(sketch, sc, bounds, rows, first, part);
        break;
      case 4:
        screen<4>(sketch, sc, bounds, rows, first, part);
        break;
      case 5:
        screen<5>(sketch, sc, bounds, rows, first, part);
        break;
      case 6:
        screen<6>(sketch, sc, bounds, rows, first, part);
        break;
      case 7:
        screen<7>(sketch, sc, bounds, rows, first, part);
        break;
      default:
        screen<8>(sketch, sc, bounds, rows, first, part);
        break;
    }
    if (type == 8)
      rescore<8>(w, xt, bounds, sc, tokens_at, keys_at, rows, first, count,
                 part);
    else if (type == 13)
      rescore<13>(w, xt, bounds, sc, tokens_at, keys_at, rows, first, count,
                  part);
    else
      rescore<14>(w, xt, bounds, sc, tokens_at, keys_at, rows, first, count,
                  part);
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
