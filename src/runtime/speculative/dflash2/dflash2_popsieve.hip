#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "src/runtime/speculative/dflash2/dflash2_popsieve.hpp"

namespace gufo::speculative::dflash2 {
namespace {

constexpr int kWave = 32;
constexpr int kBlockRows = 256;
constexpr int kRotateThreads = 256;  // 8 waves of 32
constexpr int kMaxSteps = 18;        // covers E = 2048 (16) and E = 2304 (18)
constexpr float kClipSigma = 3.0f;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("dflash2 popsieve: ") + what + ": " +
                             hipGetErrorString(e));
}

/// 8-byte per-row coefficient packed alongside the 1-bit sign codes:
///   f:      exact least-squares RaBitQ scale |v|^2 / (s . v)
///   c_bf16: top 16 bits of (w . u) (BF16)
///   bias:   2 * popcnt(bits) - E (enables 16-level symmetric-odd 4-bit
///           activations {-15,-13,...,+15} with zero inner-loop popcount)
struct Coef {
  float f;
  std::uint16_t c_bf16;
  std::int16_t bias;
};
static_assert(sizeof(Coef) == 8);

struct View {
  const float* direction;
  const uint4* first;
  const Coef* coef;

  __host__ __device__ View(const void* data, int vocab, int embd) {
    const std::size_t dir_bytes =
        ((static_cast<std::size_t>(embd) * sizeof(float) + 15) / 16) * 16;
    const std::size_t padded = PopSievePaddedRows(vocab);
    const auto* base = static_cast<const std::uint8_t*>(data);
    direction = reinterpret_cast<const float*>(base);
    first = reinterpret_cast<const uint4*>(base + dir_bytes);
    coef = reinterpret_cast<const Coef*>(first + padded * (embd / 128));
  }
};

/// Prepared 4-bit symmetric-odd rotated query for one draft hidden row.
/// Compact per-shape layout keeps all kT=8 queries inside the 16 KiB RDNA3.5
/// scalar L1 cache (1,040 B for E=2048, 1,168 B for E=2304).
template<int kSteps>
struct Query {
  std::uint32_t high[kSteps][4][4];
  float half_step;  // unbiased unit: clip / 16
  float shared;     // x . u
  int sum_k;        // sum_j k_j
  int pad;
};

/// DPP lane XOR (register-only on RDNA3.5, no LDS round-trip).
template<int kOffset, class T>
__device__ __forceinline__ T XorLane(T x) {
  const int v = __builtin_bit_cast(int, x);
  if constexpr (kOffset < 16)
    return __builtin_bit_cast(
        T, __builtin_amdgcn_update_dpp(0, v, 0x160 | kOffset, 0xF, 0xF, false));
  else
    return __builtin_bit_cast(
        T, __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                        false));
}

__device__ __forceinline__ float WaveSum(float v) {
  v += XorLane<16>(v);
  v += XorLane<8>(v);
  v += XorLane<4>(v);
  v += XorLane<2>(v);
  v += XorLane<1>(v);
  return v;
}

__device__ __forceinline__ float2 BlockSums(float x, float y,
                                            float2 (&part)[8]) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  x = WaveSum(x);
  y = WaveSum(y);
  if (lane == 0)
    part[wave] = make_float2(x, y);
  __syncthreads();
  float sx = 0.0f, sy = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    sx += part[w].x;
    sy += part[w].y;
  }
  __syncthreads();
  return make_float2(sx, sy);
}

/// Stateless MurmurHash3 fmix32 Rademacher sign bit (0 bytes persistent VRAM).
__device__ __forceinline__ std::uint32_t SignBit(int round, int idx) {
  auto h = static_cast<std::uint32_t>(round * 16384 + idx + 1) * 0x9E3779B9u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return h & 0x80000000u;
}

__device__ __forceinline__ float FlipSign(float v, std::uint32_t sign) {
  return __uint_as_float(__float_as_uint(v) ^ sign);
}

/// In-register 8-point Walsh-Hadamard transform (unnormalized).
__device__ __forceinline__ void Hadamard8(float (&v)[8]) {
#pragma unroll
  for (int s = 4; s > 0; s >>= 1) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if ((i & s) != 0)
        continue;
      const float a = v[i], b = v[i + s];
      v[i] = a + b;
      v[i + s] = a - b;
    }
  }
}

/// In-wave 32-point Walsh-Hadamard transform via DPP (unnormalized).
__device__ __forceinline__ float Hadamard32(float x, int lane) {
  auto step = [&](auto tag, int mask) {
    constexpr int kOff = decltype(tag)::value;
    const float o = XorLane<kOff>(x);
    x = (lane & mask) != 0 ? (o - x) : (x + o);
  };
  step(std::integral_constant<int, 1>{}, 1);
  step(std::integral_constant<int, 2>{}, 2);
  step(std::integral_constant<int, 4>{}, 4);
  step(std::integral_constant<int, 8>{}, 8);
  step(std::integral_constant<int, 16>{}, 16);
  return x;
}

/// Exact 2-round orthonormal 256-point FWHT over `a[kCols]` (kCols % 256 == 0)
/// with an exact in-place involution block permutation between rounds:
///   P(b, i) = ((i - b) mod kBlks, i).
/// Uses H_256 = (1/16) * (H_8 x H_32) entirely in Wave32 registers (no LDS
/// traffic inside the butterfly). Caller must ensure `a` is visible prior to
/// entry; returns behind a barrier.
template<int kCols>
__device__ __forceinline__ void Rotate(float (&a)[kCols]) {
  static_assert(kCols % 256 == 0);
  constexpr int kBlks = kCols / 256;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  __syncthreads();

  // Round 0: Rademacher sign + orthonormal 256-pt FWHT per block.
  for (int c = wave; c < kBlks; c += 8) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = c * 256 + i * 32 + lane;
      v[i] = FlipSign(a[idx], SignBit(0, idx));
    }
    Hadamard8(v);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = c * 256 + i * 32 + lane;
      a[idx] = Hadamard32(v[i], lane) * 0.0625f;
    }
  }
  __syncthreads();

  // Exact in-place involution across blocks: thread `tid` owns column `tid`
  // exclusively (0..255), so there are no cross-thread conflicts.
  if constexpr (kBlks > 1) {
    const int r = tid % kBlks;
    for (int b = 0; b < kBlks; ++b) {
      int b2 = r - b;
      if (b2 < 0)
        b2 += kBlks;
      if (b < b2) {
        const float tmp = a[b * 256 + tid];
        a[b * 256 + tid] = a[b2 * 256 + tid];
        a[b2 * 256 + tid] = tmp;
      }
    }
    __syncthreads();
  }

  // Round 1: Rademacher sign + orthonormal 256-pt FWHT per block.
  for (int c = wave; c < kBlks; c += 8) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = c * 256 + i * 32 + lane;
      v[i] = FlipSign(a[idx], SignBit(1, idx));
    }
    Hadamard8(v);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = c * 256 + i * 32 + lane;
      a[idx] = Hadamard32(v[i], lane) * 0.0625f;
    }
  }
  __syncthreads();
}

/// Pass 1 of build: column sums of chunks of 256 Q8_0 rows.
template<int kCols>
__global__ __launch_bounds__(128) void ChunkSumKernel(
    const std::uint8_t* __restrict__ w, float* __restrict__ sums, int vocab) {
  constexpr int kBlocks = kCols / 32;
  const int b = threadIdx.x;
  if (b >= kBlocks)
    return;
  float acc[32] = {};
  const int first = blockIdx.x * kBlockRows;
  const int end = min(first + kBlockRows, vocab);
  for (int row = first; row < end; ++row) {
    const std::uint8_t* blk =
        w + (static_cast<std::size_t>(row) * kBlocks + b) * 34;
    __half dh;
    __builtin_memcpy(&dh, blk, 2);
    const float d = __half2float(dh);
#pragma unroll
    for (int j = 0; j < 32; ++j)
      acc[j] = fmaf(d, static_cast<float>(static_cast<std::int8_t>(blk[2 + j])),
                    acc[j]);
  }
  float* dst = sums + static_cast<std::size_t>(blockIdx.x) * kCols + b * 32;
#pragma unroll
  for (int j = 0; j < 32; ++j)
    dst[j] = acc[j];
}

__global__ __launch_bounds__(256) void ColumnSumKernel(
    const float* __restrict__ sums, float* __restrict__ out, int chunks,
    int cols) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= cols)
    return;
  float s = 0.0f;
  for (int c = 0; c < chunks; ++c)
    s += sums[static_cast<std::size_t>(c) * cols + i];
  out[i] = s;
}

/// Pass 2 of build: one block (256 threads) per padded slot.
/// Maps slot -> chunk-strided vocab row `orig = local * n_chunks + chunk`,
/// subtracts c_v * u, rotates via 2-round FWHT, and writes coalesced uint4
/// 1-bit codes + 8-byte Coef.
template<int kCols>
__global__ __launch_bounds__(kRotateThreads) void EncodeKernel(
    const std::uint8_t* __restrict__ w, void* __restrict__ data, int vocab,
    int n_chunks, int tiles_per_chunk) {
  constexpr int kWords = kCols / 32;
  constexpr int kSteps = kCols / 128;
  __shared__ float a[kCols];
  __shared__ float2 part[8];

  const int tid = threadIdx.x;
  const int chunk_rows = tiles_per_chunk * kBlockRows;
  const int slot = blockIdx.x;
  const int chunk = slot / chunk_rows;
  const int local = slot % chunk_rows;
  const int tile = local / kBlockRows;
  const int in_tile = local % kBlockRows;
  const int orig = local * n_chunks + chunk;

  const View view(data, vocab, kCols);
  auto* first =
      reinterpret_cast<std::uint32_t*>(const_cast<uint4*>(view.first));
  auto* coef_out = const_cast<Coef*>(view.coef);

  const std::size_t block_id =
      static_cast<std::size_t>(chunk) * tiles_per_chunk + tile;

  if (orig >= vocab) {
    if (tid < kWords) {
      first[((block_id * kSteps + tid / 4) * kBlockRows + in_tile) * 4 +
            (tid & 3)] = 0u;
    }
    if (tid == 0)
      coef_out[slot] = {0.0f, 0u, 0};
    return;
  }

  // Load Q8_0 row into LDS and compute c = w . u.
  float dot_u = 0.0f;
  const std::uint8_t* row_ptr =
      w + static_cast<std::size_t>(orig) * kWords * 34;
  for (int i = tid; i < kCols; i += kRotateThreads) {
    const int b = i >> 5;
    const int j = i & 31;
    const std::uint8_t* blk = row_ptr + b * 34;
    __half dh;
    __builtin_memcpy(&dh, blk, 2);
    const float v = __half2float(dh) *
                    static_cast<float>(static_cast<std::int8_t>(blk[2 + j]));
    a[i] = v;
    dot_u = fmaf(v, view.direction[i], dot_u);
  }
  const float c_exact = BlockSums(dot_u, 0.0f, part).x;
  // Round c to BF16 and subtract the stored BF16 value so the remainder is
  // exact with respect to the stored c.
  const std::uint32_t c_bits =
      isfinite(c_exact) ? ((__float_as_uint(c_exact) + 0x8000u) & 0xFFFF0000u)
                        : 0u;
  const float c_bf16_f = __uint_as_float(c_bits);
  for (int i = tid; i < kCols; i += kRotateThreads)
    a[i] = fmaf(-c_bf16_f, view.direction[i], a[i]);

  Rotate<kCols>(a);

  // Compute exact RaBitQ least-squares scale f = |v|^2 / sum(|v|) and
  // popcount bias = 2 * popcnt(bits) - kCols.
  float sq = 0.0f, l1 = 0.0f;
  for (int i = tid; i < kCols; i += kRotateThreads) {
    const float v = a[i];
    sq = fmaf(v, v, sq);
    l1 += fabsf(v);
  }
  const float2 norms = BlockSums(sq, l1, part);

  int pop_local = 0;
  if (tid < kWords) {
    std::uint32_t word = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i)
      word |= (a[32 * tid + i] >= 0.0f ? 1u : 0u) << i;
    first[((block_id * kSteps + tid / 4) * kBlockRows + in_tile) * 4 +
          (tid & 3)] = word;
    pop_local = __popc(word);
  }
  const int pop_total =
      static_cast<int>(BlockSums(static_cast<float>(pop_local), 0.0f, part).x);

  if (tid == 0) {
    const float f = (norms.x > 0.0f && norms.y > 0.0f && isfinite(norms.x) &&
                     isfinite(norms.y))
                        ? norms.x / norms.y
                        : 0.0f;
    coef_out[slot] = {f, static_cast<std::uint16_t>(c_bits >> 16),
                      static_cast<std::int16_t>(2 * pop_total - kCols)};
  }
}

/// Prepare one Query per F16 draft hidden row (1 block per row).
/// Rotates x with the exact same 2-round FWHT and quantizes to 4-bit
/// symmetric-odd q = 2*k + 1 (k in [-8, +7]) clipped at kClipSigma * rms.
template<int kCols>
__global__ __launch_bounds__(kRotateThreads) void PrepareKernel(
    const void* __restrict__ data, const _Float16* __restrict__ h16,
    Query<kCols / 128>* __restrict__ queries, int vocab, int rows) {
  constexpr int kWords = kCols / 32;
  __shared__ float a[kCols];
  __shared__ float2 part[8];

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  Query<kCols / 128>& q = queries[row];
  if (row >= rows) {
    if (tid < kWords) {
#pragma unroll
      for (int g = 0; g < 4; ++g)
        q.high[tid >> 2][g][tid & 3] = 0u;
    }
    if (tid == 0) {
      q.half_step = 0.0f;
      q.shared = 0.0f;
      q.sum_k = 0;
      q.pad = 0;
    }
    return;
  }
  const View view(data, vocab, kCols);
  const _Float16* x = h16 + static_cast<std::size_t>(row) * kCols;

  // Sanitize non-finite inputs and compute max-abs for exact power-of-2
  // overflow/underflow guarding (ldexpf +/-80) before squaring.
  float amax = 0.0f;
  for (int i = tid; i < kCols; i += kRotateThreads) {
    float v = static_cast<float>(x[i]);
    if (!isfinite(v))
      v = 0.0f;
    a[i] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  amax = fmaxf(amax, XorLane<16>(amax));
  amax = fmaxf(amax, XorLane<8>(amax));
  amax = fmaxf(amax, XorLane<4>(amax));
  amax = fmaxf(amax, XorLane<2>(amax));
  amax = fmaxf(amax, XorLane<1>(amax));
  if ((tid & 31) == 0)
    part[tid >> 5].x = amax;
  __syncthreads();
  if (tid < 32) {
    float mv = tid < 8 ? part[tid].x : 0.0f;
    mv = fmaxf(mv, XorLane<4>(mv));
    mv = fmaxf(mv, XorLane<2>(mv));
    mv = fmaxf(mv, XorLane<1>(mv));
    if (tid == 0)
      part[0].x = mv;
  }
  __syncthreads();
  const float max_abs = part[0].x;
  __syncthreads();
  const float scale_dn =
      max_abs > 1e16f
          ? ldexpf(1.0f, -80)
          : (max_abs > 0.0f && max_abs < 1e-16f ? ldexpf(1.0f, 80) : 1.0f);
  const float scale_up =
      max_abs > 1e16f
          ? ldexpf(1.0f, 80)
          : (max_abs > 0.0f && max_abs < 1e-16f ? ldexpf(1.0f, -80) : 1.0f);

  float shared = 0.0f, sq = 0.0f;
  for (int i = tid; i < kCols; i += kRotateThreads) {
    const float v = a[i];
    const float vs = v * scale_dn;
    shared = fmaf(v, view.direction[i], shared);
    sq = fmaf(vs, vs, sq);
  }
  const float2 whole = BlockSums(shared, sq, part);

  // Overflow/underflow-safe RMS pre-scaling before FWHT.
  const float rms_s = sqrtf(whole.y / static_cast<float>(kCols));
  const float rms = rms_s * scale_up;
  const float inv_rms_s =
      (rms_s > 0.0f && isfinite(rms_s)) ? (scale_dn / rms_s) : 0.0f;
  for (int i = tid; i < kCols; i += kRotateThreads)
    a[i] *= inv_rms_s;

  Rotate<kCols>(a);

  // Now rotated `a` has unit RMS (std ~ 1.0). Quantize to k in [-8, +7] at
  // clip = kClipSigma * 1.0: inv_step = 8.0f / kClipSigma (8/3 for 3 sigma),
  // and unbiased half_step = (kClipSigma * rms) / 16.0f.
  constexpr float kInvStep = 8.0f / kClipSigma;
  int sum_k_local = 0;
  if (tid < kWords) {
    std::uint32_t high[4] = {};
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const float v = a[32 * tid + i] * kInvStep;
      const int k = max(-8, min(7, static_cast<int>(floorf(v))));
      sum_k_local += k;
      high[i & 3] |= (static_cast<std::uint32_t>(k) & 15u) << ((i >> 2) * 4);
    }
#pragma unroll
    for (int g = 0; g < 4; ++g)
      q.high[tid >> 2][g][tid & 3] = high[g];
  }
  const int sum_k = static_cast<int>(
      BlockSums(static_cast<float>(sum_k_local), 0.0f, part).x);
  if (tid == 0) {
    q.half_step = rms * (kClipSigma / 16.0f);
    q.shared = whole.x;
    q.sum_k = sum_k;
    q.pad = 0;
  }
}

/// Native RDNA3.5 8-way 4-bit dot product: acc += sum_{i=0..7} u4(x_i) *
/// s4(y_i).
__device__ __forceinline__ void DotNibbles(std::uint32_t x, std::uint32_t y,
                                           int& acc) {
  asm("v_dot8_i32_iu4 %0, %1, %2, %0 neg_lo:[0,1,0]"
      : "+v"(acc)
      : "v"(x), "s"(y));
}

/// Stage-1 shortlist kernel: scores `kT` rows (up to 16) across one strided
/// chunk of `tiles_per_chunk * 256` vocab rows using v_dot8_i32_iu4 with
/// scalar-cache query broadcast, and emits `k_per_chunk` deterministic
/// candidate token IDs per row (ordered by score descending, orig ascending).
/// Grid: dim3(n_row_tiles, n_chunks) so row tiles of the same vocab chunk
/// launch concurrently and share `view.first` in L2/MALL across tiles.
/// Block: 256 threads (8 waves of 32).
template<int kCols, int kT>
__global__ __launch_bounds__(kBlockRows) void PopSieveShortlistKernel(
    const void* __restrict__ data,
    const Query<kCols / 128>* __restrict__ queries, int vocab, int n_chunks,
    int tiles_per_chunk, int k_per_chunk, int rows, int* __restrict__ out_i) {
  constexpr int kSteps = kCols / 128;
  // Unroll factor: keeps live SGPRs well below 106 (0 SGPR & 0 VGPR spills).
  constexpr int kStepChunk = kT <= 4 ? 2 : 1;
  static_assert(kSteps % kStepChunk == 0);
  // Maximum wave-level candidates stored per row across tiles of one chunk:
  //   tiles=4, k=3 -> 96; tiles=2, k=4 -> 64; tiles=1, k=16 -> 128.
  constexpr int kMaxWaveCands = 128;
  __shared__ float s_v[kT][kMaxWaveCands];
  __shared__ int s_i[kT][kMaxWaveCands];

  const int row0 = blockIdx.x * kT;
  const int rows_here = min(kT, rows - row0);
  const int chunk = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;

  const View view(data, vocab, kCols);
  const int m = n_chunks * k_per_chunk;
  const int chunk_rows = tiles_per_chunk * kBlockRows;

  // Score each 256-row tile of this chunk and stash each wave's top
  // `k_per_chunk` into LDS.
  for (int tile = 0; tile < tiles_per_chunk; ++tile) {
    const std::size_t block_id =
        static_cast<std::size_t>(chunk) * tiles_per_chunk + tile;
    const int local = tile * kBlockRows + tid;
    const int orig = local * n_chunks + chunk;
    const bool valid = orig < vocab;

    const uint4* at = view.first + block_id * kSteps * kBlockRows + tid;
    const Coef coef = view.coef[chunk * chunk_rows + local];
    const float c_f =
        __uint_as_float(static_cast<std::uint32_t>(coef.c_bf16) << 16);

    int acc[kT] = {};
    const auto* qbase =
        (const
         __attribute__((address_space(4))) Query<kSteps>*)(queries + row0);
#pragma nounroll
    for (int from = 0; from < kSteps; from += kStepChunk) {
      uint4 c[kStepChunk];
#pragma unroll
      for (int j = 0; j < kStepChunk; ++j)
        c[j] = at[(from + j) * kBlockRows];
#pragma unroll
      for (int j = 0; j < kStepChunk; ++j) {
        const std::uint32_t bits[4] = {c[j].x, c[j].y, c[j].z, c[j].w};
        std::uint32_t ones[4][4];
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
          for (int w = 0; w < 4; ++w)
            ones[g][w] = (bits[w] >> g) & 0x11111111u;
#pragma unroll
        for (int t = 0; t < kT; ++t) {
          const auto* q = qbase + t;
#pragma unroll
          for (int g = 0; g < 4; ++g)
#pragma unroll
            for (int w = 0; w < 4; ++w)
              DotNibbles(ones[g][w], q->high[from + j][g][w], acc[t]);
        }
      }
    }

    // Per-wave top `k_per_chunk` extraction into LDS (no barrier inside loop).
    const int base_off = (tile * 8 + wave) * k_per_chunk;
    for (int t = 0; t < kT; ++t) {
      if (t >= rows_here)
        break;
      const auto& q = qbase[t];
      const int raw = 4 * acc[t] - 2 * q.sum_k + static_cast<int>(coef.bias);
      float score = valid ? fmaf(coef.f, q.half_step * static_cast<float>(raw),
                                 c_f * q.shared)
                          : -INFINITY;
      if (score != score)
        score = -INFINITY;
      int id = valid ? orig : -1;

      for (int r = 0; r < k_per_chunk; ++r) {
        float bv = score;
        int bi = id;
        // Unrolled DPP wave-max by (value descending, orig ascending).
        auto cmp = [&](float ov, int oi) {
          if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
          }
        };
        cmp(XorLane<16>(bv), XorLane<16>(bi));
        cmp(XorLane<8>(bv), XorLane<8>(bi));
        cmp(XorLane<4>(bv), XorLane<4>(bi));
        cmp(XorLane<2>(bv), XorLane<2>(bi));
        cmp(XorLane<1>(bv), XorLane<1>(bi));
        if (lane == 0) {
          s_v[t][base_off + r] = bv;
          s_i[t][base_off + r] = bi;
        }
        if (id == bi && bi >= 0) {
          score = -INFINITY;
          id = -1;
        }
      }
    }
  }

  __syncthreads();

  // Merge each row's wave candidates in parallel across the 8 waves.
  const int n_cand = tiles_per_chunk * 8 * k_per_chunk;
  for (int t = wave; t < rows_here; t += 8) {
    float cv[4];
    int ci[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = lane + p * kWave;
      if (idx < n_cand) {
        cv[p] = s_v[t][idx];
        ci[p] = s_i[t][idx];
      } else {
        cv[p] = -INFINITY;
        ci[p] = -1;
      }
    }
    int* dst =
        out_i + static_cast<std::size_t>(row0 + t) * m + chunk * k_per_chunk;
    for (int r = 0; r < k_per_chunk; ++r) {
      float bv = -INFINITY;
      int bi = -1;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        if (ci[p] >= 0 &&
            (bi < 0 || cv[p] > bv || (cv[p] == bv && ci[p] < bi))) {
          bv = cv[p];
          bi = ci[p];
        }
      }
      auto cmp = [&](float ov, int oi) {
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
          bv = ov;
          bi = oi;
        }
      };
      cmp(XorLane<16>(bv), XorLane<16>(bi));
      cmp(XorLane<8>(bv), XorLane<8>(bi));
      cmp(XorLane<4>(bv), XorLane<4>(bi));
      cmp(XorLane<2>(bv), XorLane<2>(bi));
      cmp(XorLane<1>(bv), XorLane<1>(bi));
      if (lane == 0)
        dst[r] = bi;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        if (ci[p] == bi && bi >= 0) {
          cv[p] = -INFINITY;
          ci[p] = -1;
        }
      }
    }
  }
}

}  // namespace

std::size_t PopSieveScratchBytes(int embd) {
  if (embd <= 0 || embd % 256 != 0 || embd / 128 > kMaxSteps)
    throw std::runtime_error("dflash2 popsieve: unsupported embedding width");
  return static_cast<std::size_t>(kPopSieveMaxRows) * sizeof(Query<kMaxSteps>);
}

template<class S>
PopSieveHead BuildPopSieveHead(hipStream_t s, const void* q8_head, int vocab,
                               void* memory) {
  constexpr int kCols = S::E;
  static_assert(kCols % 256 == 0 && kCols / 128 <= kMaxSteps);
  if (q8_head == nullptr || memory == nullptr || vocab <= 0)
    throw std::runtime_error("dflash2 popsieve: invalid build arguments");

  const int n_chunks = PopSieveChunks(vocab);
  const int tiles_per_chunk = PopSieveTilesPerChunk(vocab);
  const int k_per_chunk = PopSieveKPerChunk(vocab);
  const int padded = static_cast<int>(PopSievePaddedRows(vocab));

  const View view(memory, vocab, kCols);
  auto* direction = const_cast<float*>(view.direction);

  // Reuse `view.first` as temporary staging for chunk sums: each 256-row chunk
  // needs kCols * 4 B, while `view.first` has at least kCols * 32 B per chunk.
  const int sum_chunks = (vocab + kBlockRows - 1) / kBlockRows;
  float* sums = reinterpret_cast<float*>(const_cast<uint4*>(view.first));

  ChunkSumKernel<kCols><<<sum_chunks, 128, 0, s>>>(
      static_cast<const std::uint8_t*>(q8_head), sums, vocab);
  ColumnSumKernel<<<(kCols + 255) / 256, 256, 0, s>>>(sums, direction,
                                                      sum_chunks, kCols);
  Check(hipGetLastError(), "mean direction");

  std::vector<float> mean(kCols);
  Check(hipMemcpyAsync(mean.data(), direction, kCols * sizeof(float),
                       hipMemcpyDeviceToHost, s),
        "mean copy D2H");
  Check(hipStreamSynchronize(s), "mean sync");

  double sq = 0.0;
  for (const float v : mean)
    sq += static_cast<double>(v) * v;
  const double inv_norm =
      (sq > 0.0 && std::isfinite(sq)) ? (1.0 / std::sqrt(sq)) : 0.0;
  for (float& v : mean)
    v = inv_norm > 0.0 ? static_cast<float>(v * inv_norm) : 0.0f;

  Check(hipMemcpyAsync(direction, mean.data(), kCols * sizeof(float),
                       hipMemcpyHostToDevice, s),
        "mean copy H2D");

  EncodeKernel<kCols><<<padded, kRotateThreads, 0, s>>>(
      static_cast<const std::uint8_t*>(q8_head), memory, vocab, n_chunks,
      tiles_per_chunk);
  Check(hipGetLastError(), "encode");
  Check(hipStreamSynchronize(s), "encode sync");

  return PopSieveHead{
      .data = memory,
      .vocab = vocab,
      .embd = kCols,
      .n_chunks = n_chunks,
      .tiles_per_chunk = tiles_per_chunk,
      .k_per_chunk = k_per_chunk,
  };
}

template<class S>
void PopSieveShortlist(hipStream_t s, const PopSieveHead& head,
                       const _Float16* h16, int rows, void* scratch,
                       int* out_i) {
  constexpr int kCols = S::E;
  if (rows <= 0)
    return;
  if (rows > kPopSieveMaxRows || head.data == nullptr || head.embd != kCols ||
      h16 == nullptr || scratch == nullptr || out_i == nullptr)
    throw std::runtime_error("dflash2 popsieve: invalid shortlist arguments");

  auto* queries = static_cast<Query<kCols / 128>*>(scratch);
  const bool use_t7 =
      (rows > 4 && rows <= 7) || (rows > 8 && rows <= 56 && rows % 7 == 0);
  const int kT_sel = rows == 1   ? 1
                     : rows <= 2 ? 2
                     : rows <= 4 ? 4
                     : use_t7    ? 7
                                 : 8;
  const int padded_rows = ((rows + kT_sel - 1) / kT_sel) * kT_sel;
  PrepareKernel<kCols><<<padded_rows, kRotateThreads, 0, s>>>(
      head.data, h16, queries, head.vocab, rows);

  auto launch = [&]<int kT>() {
    const int n_tiles = (rows + kT - 1) / kT;
    PopSieveShortlistKernel<kCols, kT>
        <<<dim3(n_tiles, head.n_chunks), kBlockRows, 0, s>>>(
            head.data, queries, head.vocab, head.n_chunks, head.tiles_per_chunk,
            head.k_per_chunk, rows, out_i);
  };
  if (rows == 1)
    launch.template operator()<1>();
  else if (rows <= 2)
    launch.template operator()<2>();
  else if (rows <= 4)
    launch.template operator()<4>();
  else if (use_t7)
    launch.template operator()<7>();
  else
    launch.template operator()<8>();
  Check(hipGetLastError(), "shortlist");
}

#define INSTANTIATE_POPSIEVE(S)                                             \
  template PopSieveHead BuildPopSieveHead<S>(hipStream_t, const void*, int, \
                                             void*);                        \
  template void PopSieveShortlist<S>(hipStream_t, const PopSieveHead&,      \
                                     const _Float16*, int, void*, int*);

INSTANTIATE_POPSIEVE(Shape2304x8)
INSTANTIATE_POPSIEVE(Shape2048x16)

#undef INSTANTIATE_POPSIEVE

}  // namespace gufo::speculative::dflash2
