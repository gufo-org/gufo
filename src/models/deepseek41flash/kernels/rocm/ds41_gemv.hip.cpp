/* Single-token decode projections for the V4.1 Flash dense Q5_K, Q6_K and
 * Q8_0 weights (and the DSpark drafter's Q4_K): weights stay in their GGUF
 * blocks, activations stay FP32. A
 * lane's unit of work is one 16-byte vector of quantized values; lanes
 * holding the same task of different rows read the same activations, which
 * the hardware broadcasts. A workgroup's eight waves form 8 / S row groups
 * of S waves; the S waves of a group take interleaved super-blocks of its
 * rows and are summed in wave order. */
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>

#include "ds41_draw.hpp"
#include "ds41_gemv_formats.hpp"
#include "ds41_gemv_tasks.hpp"
#include "ds41_launch.hpp"
#include "ds41_v41.h"

namespace {

using namespace ds41_gemv_tasks;

constexpr int kWave = 32;
constexpr int kWaves = 8;

/* Row r of token c reads x + c * x_stride + (r / rows_per_x) * k, for the
 * first n <= kCols tokens. Rows from m1 on come from w2 and go to y2 (row
 * r - m1, token stride m - m1); the others to y (token stride y_stride). With
 * kSwiGLU, w_up holds a second matrix of the same shape whose rows are taken
 * in the same pass, and row r stores silu(min(gate, limit)) * clamp(up,
 * +-limit). Each lane decodes its weights once for all tokens; every token
 * sees the FMA order of a single-token pass. kParts slices share a wave
 * (one token's plain Q8_0 rows): the sums are those of S waves. */
template<int kType, int S, bool kSwiGLU, int kCols, int kParts = 1>
__device__ __forceinline__ void gemv_rows(
    uint32_t block, const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_up, float limit, const float* __restrict__ x,
    uint64_t x_stride, float* __restrict__ y, uint32_t y_stride, uint32_t m,
    uint32_t k, uint32_t rows_per_x, const uint8_t* __restrict__ w2,
    float* __restrict__ y2, uint32_t m1, uint32_t n) {
  using F = Format<kType>;
  constexpr int kRowsPerWave = kWave / F::kTasks;
  static_assert(kParts == 1 || (kCols == 1 && kIsQ8<kType> && !kSwiGLU &&
                                S % kParts == 0 && S > kParts));
  constexpr int kRowWaves = S / kParts;
  constexpr int kGroups = kWaves / kRowWaves;
  __shared__ float partial[S > 1 ? kCols * kParts : 1][kWaves][kWave];
  __shared__ float partial_up[S > 1 && kSwiGLU ? kCols : 1][kWaves][kWave];
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int group = wave / kRowWaves;
  const int slice = wave % kRowWaves;
  const int t = lane % F::kTasks;
  const uint32_t row =
      (block * kGroups + group) * kRowsPerWave + lane / F::kTasks;
  const uint32_t blocks_per_row = k / 256;
  float acc[kCols * kParts] = {};
  float acc_up[kCols] = {};
  const bool second = row >= m1;
  if (row < m) {
    const uint64_t offset =
        (uint64_t)(second ? row - m1 : row) * RowBytes<kType>(k);
    const uint8_t* base = (second ? w2 : w) + offset;
    const float* xr = x + (uint64_t)(row / rows_per_x) * k;
    if constexpr (kCols > 1 && requires { typename F::Raw; }) {
      /* Several tokens make each block's FMAs long; the next block's
       * weights load before this block is decoded. */
      const uint8_t* base_up = kSwiGLU ? w_up + offset : nullptr;
      typename F::Raw next{}, next_up{};
      if (slice < (int)blocks_per_row) {
        next = F::Load(base + (uint64_t)slice * F::kBlockBytes, t);
        if constexpr (kSwiGLU)
          next_up = F::Load(base_up + (uint64_t)slice * F::kBlockBytes, t);
      }
      for (uint32_t blk = slice; blk < blocks_per_row; blk += S) {
        const typename F::Raw raw = next, raw_up = next_up;
        if (blk + S < blocks_per_row) {
          next = F::Load(base + (uint64_t)(blk + S) * F::kBlockBytes, t);
          if constexpr (kSwiGLU)
            next_up =
                F::Load(base_up + (uint64_t)(blk + S) * F::kBlockBytes, t);
        }
        float wv[32];
        F::Decode(raw, t, wv);
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          if (c < (int)n)
            acc[c] = F::Dot(acc[c], wv, t, xr + c * x_stride + blk * 256);
        if constexpr (kSwiGLU) {
          F::Decode(raw_up, t, wv);
#pragma unroll
          for (int c = 0; c < kCols; ++c)
            if (c < (int)n)
              acc_up[c] =
                  F::Dot(acc_up[c], wv, t, xr + c * x_stride + blk * 256);
        }
      }
    } else if constexpr (kCols > 1 && kIsQ8<kType>) {
      /* Multi-row Q8_0 (plain n=2, fused SwiGLU n=2..4): software-pipeline
       * the next block's weight loads ahead of decoding and FMAs. */
      const uint8_t* base_up = kSwiGLU ? w_up + offset : nullptr;
      using RawT = typename F::SplitRaw;
      RawT next{}, next_up{};
      if (slice < (int)blocks_per_row) {
        next = F::LoadSplit(base + (uint64_t)slice * F::kBlockBytes, t);
        if constexpr (kSwiGLU)
          next_up = F::LoadSplit(base_up + (uint64_t)slice * F::kBlockBytes, t);
      }
      for (uint32_t blk = slice; blk < blocks_per_row; blk += S) {
        const RawT raw = next, raw_up = next_up;
        if (blk + S < blocks_per_row) {
          next = F::LoadSplit(base + (uint64_t)(blk + S) * F::kBlockBytes, t);
          if constexpr (kSwiGLU)
            next_up =
                F::LoadSplit(base_up + (uint64_t)(blk + S) * F::kBlockBytes, t);
        }
        float wv[32];
        F::DecodeSplit(raw, t, wv);
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          if (c < (int)n)
            acc[c] = F::Dot(acc[c], wv, t, xr + c * x_stride + blk * 256);
        if constexpr (kSwiGLU) {
          F::DecodeSplit(raw_up, t, wv);
#pragma unroll
          for (int c = 0; c < kCols; ++c)
            if (c < (int)n)
              acc_up[c] =
                  F::Dot(acc_up[c], wv, t, xr + c * x_stride + blk * 256);
        }
      }
    } else if constexpr (kCols == 1 && kIsQ8<kType>) {
      /* Single-row Q8_0: a lane has U blocks of weight loads in flight, then
       * decodes and accumulates them in block order. With SwiGLU it reads all
       * of its gate blocks before its up blocks: DRAM serves few long reads
       * faster than many side by side. For the same reason two blocks beat
       * four where eight waves share a row (o_a, o_b and gate/up 3-5%). A wave
       * with two slices takes their blocks in turn, one of each in flight
       * (q_b 41.8 us from the cache, 44.2 one slice after the other). */
      using RawT = typename F::SplitRaw;
      static_assert(kParts <= 2);
      const auto row_sum = [&](const uint8_t* matrix, float* sum) {
        const OnceRead weights(matrix);
        const auto row_at = (uint32_t)offset;
        constexpr int U = kParts > 1 ? kParts : S == 8 ? 2 : 4;
        uint32_t blk = slice;
        for (; blk + (U - 1) * kRowWaves < blocks_per_row;
             blk += U * kRowWaves) {
          RawT r[U];
#pragma unroll
          for (int u = 0; u < U; ++u)
            r[u] = F::LoadSplit(
                weights, row_at + (blk + u * kRowWaves) * F::kBlockBytes, t);
#pragma unroll
          for (int u = 0; u < U; ++u) {
            float wv[32];
            F::DecodeSplit(r[u], t, wv);
            float& part = sum[u % kParts];
            part = F::Dot(part, wv, t, xr + (blk + u * kRowWaves) * 256);
          }
        }
        // With two slices one block at most is left, the first one's.
        for (; blk < blocks_per_row; blk += kRowWaves) {
          float wv[32];
          F::DecodeSplit(
              F::LoadSplit(weights, row_at + blk * F::kBlockBytes, t), t, wv);
          sum[0] = F::Dot(sum[0], wv, t, xr + blk * 256);
        }
      };
      row_sum(second ? w2 : w, acc);
      if constexpr (kSwiGLU)
        row_sum(w_up, acc_up);
    } else
#pragma unroll 2
      for (uint32_t blk = slice; blk < blocks_per_row; blk += S) {
        float wv[32];
        F::Decode(base + (uint64_t)blk * F::kBlockBytes, t, wv);
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          if (kCols == 1 || c < (int)n)
            acc[c] = F::Dot(acc[c], wv, t, xr + c * x_stride + blk * 256);
        if constexpr (kSwiGLU) {
          F::Decode(w_up + offset + (uint64_t)blk * F::kBlockBytes, t, wv);
#pragma unroll
          for (int c = 0; c < kCols; ++c)
            if (kCols == 1 || c < (int)n)
              acc_up[c] =
                  F::Dot(acc_up[c], wv, t, xr + c * x_stride + blk * 256);
        }
      }
  }
#pragma unroll
  for (int c = 0; c < kCols * kParts; ++c) {
#pragma unroll
    for (int offset = F::kTasks / 2; offset > 0; offset >>= 1) {
      acc[c] += __shfl_xor(acc[c], offset, kWave);
      if constexpr (kSwiGLU)
        acc_up[c] += __shfl_xor(acc_up[c], offset, kWave);
    }
  }
  if constexpr (S > 1) {
#pragma unroll
    for (int c = 0; c < kCols * kParts; ++c) {
      partial[c][wave][lane] = acc[c];
      if constexpr (kSwiGLU)
        partial_up[c][wave][lane] = acc_up[c];
    }
    __syncthreads();
    if (slice != 0)
      return;
    {
/* The slices add in wave order whatever inlines this body: reassociation
 * would otherwise pick the order per caller. */
#pragma clang fp reassociate(off)
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
#pragma unroll
        for (int s = 1; s < S; ++s) {
          acc[c] += partial[c + s / kRowWaves][wave + s % kRowWaves][lane];
          if constexpr (kSwiGLU)
            acc_up[c] += partial_up[c][wave + s][lane];
        }
      }
    }
  }
  if (t != 0 || row >= m)
    return;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    if (kCols > 1 && c >= (int)n)
      break;
    if constexpr (kSwiGLU) {
      float g = acc[c];
      float u = acc_up[c];
      if (limit > 0.0f) {
        u = fminf(fmaxf(u, -limit), limit);
        g = fminf(g, limit);
      }
      y[(uint64_t)c * y_stride + row] = g / (1.0f + expf(-g)) * u;
    } else if (second) {
      y2[(uint64_t)c * (m - m1) + row - m1] = acc[c];
    } else {
      y[(uint64_t)c * y_stride + row] = acc[c];
    }
  }
}

template<int kType, int S, bool kSwiGLU, int kCols, int kParts = 1>
__global__ void __launch_bounds__(kWave* kWaves)
    gemv_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ w_up,
                float limit, const float* __restrict__ x, uint64_t x_stride,
                float* __restrict__ y, uint32_t y_stride, uint32_t m,
                uint32_t k, uint32_t rows_per_x, const uint8_t* __restrict__ w2,
                float* __restrict__ y2, uint32_t m1, uint32_t n,
                ds41_launch_steps steps, ds41_read_meter meter) {
  if constexpr (kCols == 1) {
    ds41_steps_wait(steps);
    ds41_meter_add(meter);
  }
  gemv_rows<kType, S, kSwiGLU, kCols, kParts>(blockIdx.x, w, w_up, limit, x,
                                              x_stride, y, y_stride, m, k,
                                              rows_per_x, w2, y2, m1, n);
  if constexpr (kCols == 1)
    ds41_steps_post(steps);
}

/* One launch's counters of gemv_chain_kernel, a cache line. */
struct ChainState {
  uint32_t claim_a, done_a, claim_b, pad[13];
};

/* y1 = A x (with kSwiGLU, the SwiGLU of A x and wa_up x), then y2 = B y1,
 * for one token in one launch: between two launches the memory idles while
 * the first one's last workgroups finish and the second one's start (wo_a
 * then wo_b as two bridged launches 343 us, here 331 us). kChainBlocks
 * workgroups stay resident and claim row tiles from atomic counters, the
 * tiles gemv_kernel's workgroups take; once every tile of A is stored they
 * claim B's. A workgroup that starts late finds the counters past the end
 * and leaves, so no workgroup waits on one that has not started. Each row
 * sums as in gemv_kernel<kType, SA, kSwiGLU, 1> and <kType, SB, false, 1>.
 * Launches take kChainStates states in turn and clear the one two turns ahead:
 * neighbouring launches may overlap (with tickets), but an ordinary launch
 * always separates a launch from the second one after it. */
constexpr uint32_t kChainBlocks = 48;
constexpr uint32_t kChainStates = 4;

template<int kType, int SA, bool kSwiGLU, int SB>
__global__ void __launch_bounds__(kWave* kWaves)
    gemv_chain_kernel(const uint8_t* __restrict__ wa,
                      const uint8_t* __restrict__ wa_up, float limit,
                      const float* __restrict__ x, float* __restrict__ y1,
                      uint32_t ma, uint32_t ka, uint32_t rows_per_x,
                      const uint8_t* __restrict__ wb, float* __restrict__ y2,
                      uint32_t mb, uint32_t tiles_a, uint32_t tiles_b,
                      ChainState* state, ChainState* other, uint32_t* posted,
                      const uint32_t* after, uint32_t count,
                      ds41_read_meter meter_a, ds41_read_meter meter_b) {
  if (after)
    ds41_ticket_wait(after, count);
  __shared__ uint32_t tile;
  if (threadIdx.x == 0) {
    other->claim_a = 0;
    other->done_a = 0;
    other->claim_b = 0;
  }
  for (bool stored = false;; stored = true) {
    /* All of the previous tile's rows are stored before it counts as done. */
    __syncthreads();
    if (threadIdx.x == 0) {
      if (stored)
        atomicAdd(&state->done_a, 1u);
      tile = atomicAdd(&state->claim_a, 1u);
    }
    __syncthreads();
    const uint32_t block = tile;
    if (block >= tiles_a)
      break;
    ds41_meter_add(meter_a);
    gemv_rows<kType, SA, kSwiGLU, 1>(block, wa, wa_up, limit, x, 0, y1, 0, ma,
                                     ka, rows_per_x, nullptr, nullptr, ma, 1);
  }
  if (threadIdx.x == 0) {
    while (atomicAdd(&state->done_a, 0u) < tiles_a) {
    }
  }
  for (bool stored = false;; stored = true) {
    if (stored && posted)
      ds41_ticket_post_group(posted);
    __syncthreads();
    if (threadIdx.x == 0)
      tile = atomicAdd(&state->claim_b, 1u);
    __syncthreads();
    const uint32_t block = tile;
    if (block >= tiles_b)
      break;
    ds41_meter_add(meter_b);
    gemv_rows<kType, SB, false, 1>(block, wb, nullptr, 0.0f, y1, 0, y2, 0, mb,
                                   ma, mb, nullptr, nullptr, mb, 1);
  }
}

/* Several tokens over Q5_K rows. The lane layout above re-reads each
 * block's activations in every wave, eight tasks per load, and at 8 tokens
 * those vector loads, not the weights, bound it. Here wave w takes task w of
 * 32 rows (one per lane), so a wave's activations are uniform and come
 * through scalar loads; the vector unit loads only weights. Workgroup
 * (tile, slice) runs blocks slice, slice + S, ... in order, as a slice wave
 * above does, reduces the tasks in its xor-tree order
 * ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7)) and stores the slice
 * result; the tile's last workgroup (atomic counter) adds the S slice
 * results in wave order. With kSwiGLU, w_up's rows run in the same pass
 * (their slice results follow the gate's in part) and the last workgroup
 * stores the SwiGLU as the kernel above does. Every row and token matches
 * the kernel above bit for bit. */
template<int kType, int S, bool kSwiGLU, int kCols>
__global__ void __launch_bounds__(kWave* kWaves)
    split_gemv_kernel(const uint8_t* __restrict__ w,
                      const uint8_t* __restrict__ w_up, float limit,
                      const float* __restrict__ x, uint64_t x_stride,
                      float* __restrict__ y, uint32_t y_stride, uint32_t m,
                      uint32_t k, uint32_t rows_per_x,
                      const uint8_t* __restrict__ w2, float* __restrict__ y2,
                      uint32_t m1, uint32_t n, float* __restrict__ part,
                      uint32_t* __restrict__ counter) {
  using F = Format<kType>;
  static_assert(F::kTasks == kWaves, "one wave per task");
  constexpr int kMats = kSwiGLU ? 2 : 1;
  __shared__ float red[kWaves / 2][kMats][kCols][kWave];
  const int lane = threadIdx.x % kWave;
  const int t = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
  const uint32_t tile = blockIdx.x / S;
  const uint32_t slice = blockIdx.x % S;
  const uint32_t row0 = tile * kWave;
  const uint32_t row = min(row0 + lane, m - 1);
  const uint32_t blocks_per_row = k / 256;
  // m1 is a multiple of 32, so a workgroup's rows come from one matrix.
  const bool second = row0 >= m1;
  const uint64_t offset =
      (uint64_t)(second ? row - m1 : row) * RowBytes<kType>(k);
  const uint8_t* base[kMats];
  base[0] = (second ? w2 : w) + offset;
  if constexpr (kSwiGLU)
    base[kMats - 1] = w_up + offset;
  // rows_per_x is m or a multiple of 32, so a workgroup shares its x row.
  const float* xr = x + (uint64_t)(row0 / rows_per_x) * k;
  float acc[kMats][kCols] = {};
  typename F::SplitRaw next[kMats] = {};
  if (slice < blocks_per_row)
#pragma unroll
    for (int i = 0; i < kMats; ++i)
      next[i] = F::LoadSplit(base[i] + (uint64_t)slice * F::kBlockBytes, t);
  for (uint32_t blk = slice; blk < blocks_per_row; blk += S) {
    typename F::SplitRaw raw[kMats];
#pragma unroll
    for (int i = 0; i < kMats; ++i) {
      raw[i] = next[i];
      if (blk + S < blocks_per_row)
        next[i] =
            F::LoadSplit(base[i] + (uint64_t)(blk + S) * F::kBlockBytes, t);
    }
#pragma unroll
    for (int i = 0; i < kMats; ++i) {
      float wv[32];
      F::DecodeSplit(raw[i], t, wv);
      const float* xb = xr + blk * 256;
      int c = 0;
      if constexpr (kCols >= 4) {
#pragma unroll
        for (; c + 4 <= kCols; c += 4) {
          if (c + 3 < (int)n) {
            F::Dot4(acc[i] + c, wv, t, xb + c * x_stride, x_stride);
          } else {
#pragma unroll
            for (int r = 0; r < 4; ++r)
              if (c + r < (int)n)
                acc[i][c + r] =
                    F::Dot(acc[i][c + r], wv, t, xb + (c + r) * x_stride);
          }
        }
      }
#pragma unroll
      for (; c < kCols; ++c)
        if (c < (int)n)
          acc[i][c] = F::Dot(acc[i][c], wv, t, xb + c * x_stride);
    }
  }
  /* Xor tree over the tasks: partner offset 4, then 2, then 1. */
#pragma unroll
  for (int offset = kWaves / 2; offset > 0; offset >>= 1) {
    if (t >= offset && t < 2 * offset)
#pragma unroll
      for (int i = 0; i < kMats; ++i)
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          red[t - offset][i][c][lane] = acc[i][c];
    __syncthreads();
    if (t < offset)
#pragma unroll
      for (int i = 0; i < kMats; ++i)
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          acc[i][c] += red[t][i][c][lane];
    __syncthreads();
  }
  if (t != 0)
    return;
  const bool valid = row0 + lane < m;  // part rows are exactly m apart
#pragma unroll
  for (int i = 0; i < kMats; ++i)
#pragma unroll
    for (int c = 0; c < kCols; ++c)
      if (c < (int)n && valid)
        part[(((uint64_t)i * S + slice) * kCols + c) * m + row0 + lane] =
            acc[i][c];
  __threadfence();
  uint32_t done = 0;
  if (lane == 0)
    done = atomicAdd(&counter[tile], 1u);
  if (__shfl(done, 0, kWave) != S - 1)
    return;
  __threadfence();
  if (lane == 0)
    counter[tile] = 0;  // ready for the next launch
  if (!valid)
    return;
  for (int c = 0; c < kCols; ++c) {
    if (c >= (int)n)
      break;
    float total[kMats];
#pragma unroll
    for (int i = 0; i < kMats; ++i) {
#pragma unroll
      for (int s = 0; s < S; ++s) {
        const float v = __hip_atomic_load(
            &part[(((uint64_t)i * S + s) * kCols + c) * m + row0 + lane],
            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        total[i] = s ? total[i] + v : v;
      }
    }
    if constexpr (kSwiGLU) {
      float g = total[0];
      float u = total[1];
      if (limit > 0.0f) {
        u = fminf(fmaxf(u, -limit), limit);
        g = fminf(g, limit);
      }
      y[(uint64_t)c * y_stride + row0 + lane] = g / (1.0f + expf(-g)) * u;
    } else if (second) {
      y2[(uint64_t)c * (m - m1) + row0 + lane - m1] = total[0];
    } else {
      y[(uint64_t)c * y_stride + row0 + lane] = total[0];
    }
  }
}

/* Slice results and per-tile counters of split_gemv_kernel: every launch
 * runs on the null stream, so one buffer serves them in turn. 64 MiB holds
 * the 129,280-row output head's 8 slices for 16 tokens (DSpark verification),
 * which took 43-47% less time than the lane layout there. */
constexpr uint64_t kSplitPartFloats = 16ull * 16 * 65536;
struct SplitScratch {
  float* part = nullptr;
  uint32_t* counter = nullptr;
};
const SplitScratch& split_scratch() {
  static const SplitScratch scratch = [] {
    SplitScratch s;
    const uint64_t tiles = kSplitPartFloats / 32;
    if (hipMalloc(&s.part, kSplitPartFloats * sizeof(float)) != hipSuccess ||
        hipMalloc(&s.counter, tiles * sizeof(uint32_t)) != hipSuccess ||
        hipMemset(s.counter, 0, tiles * sizeof(uint32_t)) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
      (void)hipGetLastError();
      s = {};
    }
    return s;
  }();
  return scratch;
}

std::atomic<uint64_t> meter_launched{0};

}  // namespace

uint64_t* ds41_meter_started() {
  static uint64_t* const started = [] {
    uint64_t* p = nullptr;
    if (hipMalloc(&p, sizeof(*p)) != hipSuccess ||
        hipMemset(p, 0, sizeof(*p)) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
      (void)hipGetLastError();
      p = nullptr;
    }
    return p;
  }();
  return started;
}

uint64_t ds41_meter_launched() {
  return meter_launched.load(std::memory_order_relaxed);
}

ds41_read_meter ds41_meter_launch(uint64_t groups, uint64_t group_bytes) {
  uint64_t* const started = ds41_meter_started();
  if (!started)
    return {};
  meter_launched.fetch_add(groups * group_bytes, std::memory_order_relaxed);
  return {started, (uint32_t)group_bytes};
}

namespace {

/* The second matrix of a pair (w2, y2 from row m1), or none (m1 = m). */
struct Second {
  const void* w;
  float* y;
  uint32_t m1;
};

/* Tokens of one launch: x rows x_stride floats apart, y rows y_stride apart. */
struct Tokens {
  uint32_t n;
  uint64_t x_stride;
  uint32_t y_stride;
  /* One token's rows: launched unordered, waiting for these steps. */
  const ds41_v41_ticket* after = nullptr;
  /* One token's rows: the launch's workgroups count their steps here. */
  ds41_v41_ticket* post = nullptr;
};

template<int kType, int S, int kCols, int kParts = 1>
void launch(const void* w, const void* w_up, float limit, const float* x,
            float* y, uint32_t m, uint32_t k, uint32_t rows_per_x,
            Second second, Tokens tokens) {
  constexpr uint32_t kRows =
      (kWave / Format<kType>::kTasks) * (kWaves / S) * kParts;
  const uint32_t blocks = (m + kRows - 1) / kRows;
  const auto* w2 = static_cast<const uint8_t*>(second.w);
  if constexpr ((kType == 13 || kType == 12 || kIsQ8<kType> || kType == 14) &&
                kCols > 1) {
    /* Plain Q5_K and Q4_K rows from 2 tokens, plain and paired Q6_K/Q8_0 rows
     * from 4, the fused SwiGLU from 6; below those the lane layout is as fast
     * or faster. */
    const bool split =
        w_up ? kCols >= 6 : kCols >= (kType == 13 || kType == 12 ? 2 : 4);
    if (split && second.m1 % kWave == 0 &&
        (rows_per_x == m || rows_per_x % kWave == 0) &&
        (uint64_t)m * S * kCols * (w_up ? 2 : 1) <= kSplitPartFloats) {
      const SplitScratch& scratch = split_scratch();
      if (scratch.part) {
        const auto* wu = static_cast<const uint8_t*>(w_up);
        const auto* wg = static_cast<const uint8_t*>(w);
        const uint32_t grid = (m + kWave - 1) / kWave * S;
        if (w_up)
          split_gemv_kernel<kType, S, true, kCols><<<grid, kWave * kWaves>>>(
              wg, wu, limit, x, tokens.x_stride, y, tokens.y_stride, m, k,
              rows_per_x, w2, second.y, second.m1, tokens.n, scratch.part,
              scratch.counter);
        else
          split_gemv_kernel<kType, S, false, kCols><<<grid, kWave * kWaves>>>(
              wg, nullptr, 0.0f, x, tokens.x_stride, y, tokens.y_stride, m, k,
              rows_per_x, w2, second.y, second.m1, tokens.n, scratch.part,
              scratch.counter);
        return;
      }
    }
  }
  const ds41_read_meter meter =
      kCols == 1 ? ds41_meter_launch(
                       blocks, kRows * RowBytes<kType>(k) * (w_up ? 2 : 1))
                 : ds41_read_meter{};
  const ds41_launch_steps steps{tokens.after ? tokens.after->done : nullptr,
                                tokens.after ? tokens.after->count : 0,
                                tokens.post ? tokens.post->done : nullptr};
  if (kCols == 1 && tokens.after)
    (void)ds41_launch_unordered(
        w_up ? gemv_kernel<kType, S, true, kCols>
             : gemv_kernel<kType, S, false, kCols, kParts>,
        dim3(blocks), dim3(kWave * kWaves), static_cast<const uint8_t*>(w),
        static_cast<const uint8_t*>(w_up), w_up ? limit : 0.0f, x,
        tokens.x_stride, y, tokens.y_stride, m, k, rows_per_x, w2, second.y,
        second.m1, tokens.n, steps, meter);
  else if (w_up)
    gemv_kernel<kType, S, true, kCols><<<blocks, kWave * kWaves>>>(
        static_cast<const uint8_t*>(w), static_cast<const uint8_t*>(w_up),
        limit, x, tokens.x_stride, y, tokens.y_stride, m, k, rows_per_x, w2,
        second.y, second.m1, tokens.n, steps, meter);
  else
    gemv_kernel<kType, S, false, kCols, kParts><<<blocks, kWave * kWaves>>>(
        static_cast<const uint8_t*>(w), nullptr, 0.0f, x, tokens.x_stride, y,
        tokens.y_stride, m, k, rows_per_x, w2, second.y, second.m1, tokens.n,
        steps, meter);
  if (tokens.post && hipPeekAtLastError() == hipSuccess)
    tokens.post->count += blocks;
}

template<int kType, int kCols>
bool dispatch_slices(const void* w, const void* w_up, float limit,
                     const float* x, float* y, uint32_t m, uint32_t k,
                     uint32_t rows_per_x, int slices, Second second,
                     Tokens tokens) {
  switch (slices) {
    case 1:
      launch<kType, 1, kCols>(w, w_up, limit, x, y, m, k, rows_per_x, second,
                              tokens);
      return true;
    case 2:
      launch<kType, 2, kCols>(w, w_up, limit, x, y, m, k, rows_per_x, second,
                              tokens);
      return true;
    case 4:
      /* Four waves on a row of up to seven blocks (q_b: five) wait for the
       * one or more with two: two waves take two slices each. */
      if constexpr (kCols == 1 && kIsQ8<kType>)
        if (k <= 7 * 256 && !w_up) {
          launch<kType, 4, kCols, 2>(w, w_up, limit, x, y, m, k, rows_per_x,
                                     second, tokens);
          return true;
        }
      launch<kType, 4, kCols>(w, w_up, limit, x, y, m, k, rows_per_x, second,
                              tokens);
      return true;
    case 8:
      launch<kType, 8, kCols>(w, w_up, limit, x, y, m, k, rows_per_x, second,
                              tokens);
      return true;
    default:
      return false;
  }
}

template<int kType>
int dispatch(const void* w, const void* w_up, float limit, const float* x,
             float* y, uint32_t m, uint32_t k, uint32_t rows_per_x, int slices,
             Second second, Tokens tokens) {
  bool ok = false;
  if (tokens.n == 1)
    ok = dispatch_slices<kType, 1>(w, w_up, limit, x, y, m, k, rows_per_x,
                                   slices, second, tokens);
  else if (tokens.n == 2)
    ok = dispatch_slices<kType, 2>(w, w_up, limit, x, y, m, k, rows_per_x,
                                   slices, second, tokens);
  else if (tokens.n <= 4)
    ok = dispatch_slices<kType, 4>(w, w_up, limit, x, y, m, k, rows_per_x,
                                   slices, second, tokens);
  else if (tokens.n <= 6)
    ok = dispatch_slices<kType, 6>(w, w_up, limit, x, y, m, k, rows_per_x,
                                   slices, second, tokens);
  else if (tokens.n <= 8)
    ok = dispatch_slices<kType, 8>(w, w_up, limit, x, y, m, k, rows_per_x,
                                   slices, second, tokens);
  else if (tokens.n <= 16)
    ok = dispatch_slices<kType, 16>(w, w_up, limit, x, y, m, k, rows_per_x,
                                    slices, second, tokens);
  if (!ok)
    return 1;
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess)
    return 0;
  fprintf(stderr, "ds41: gemv launch failed: %s\n", hipGetErrorString(err));
  return 1;
}

}  // namespace

namespace {

int run(int type, const void* w, const void* w_up, float limit, const float* x,
        float* y, uint32_t m, uint32_t k, uint32_t rows_per_x, int slices,
        Second second, Tokens tokens) {
  if (k % 256 != 0 || m == 0 || tokens.n == 0 ||
      tokens.n > DS41_V41_GEMV_MAX_TOKENS)
    return 1;
  if (rows_per_x == 0)
    rows_per_x = m;
  if (slices <= 0)
    slices = 8;
  if (!second.w)
    second.m1 = m;
  switch (type) {
    case 13:
      return dispatch<13>(w, w_up, limit, x, y, m, k, rows_per_x, slices,
                          second, tokens);
    case 8:
      return dispatch<8>(w, w_up, limit, x, y, m, k, rows_per_x, slices, second,
                         tokens);
    case DS41_V41_Q8_LEVELS:
      return dispatch<DS41_V41_Q8_LEVELS>(w, w_up, limit, x, y, m, k,
                                          rows_per_x, slices, second, tokens);
    case 12:
      return dispatch<12>(w, w_up, limit, x, y, m, k, rows_per_x, slices,
                          second, tokens);
    case 14:
      return dispatch<14>(w, w_up, limit, x, y, m, k, rows_per_x, slices,
                          second, tokens);
    default:
      return 1;
  }
}

/* Weight bytes of an m x k matrix of a run() type. */
uint64_t matrix_bytes(int type, uint32_t m, uint32_t k) {
  switch (type) {
    case 13:
      return m * RowBytes<13>(k);
    case 8:
      return m * RowBytes<8>(k);
    case DS41_V41_Q8_LEVELS:
      return m * RowBytes<DS41_V41_Q8_LEVELS>(k);
    case 12:
      return m * RowBytes<12>(k);
    case 14:
      return m * RowBytes<14>(k);
    default:
      return 0;
  }
}

/* run(), then the bridge after a launch that streams `bytes`. */
int run_bridged(uint64_t bytes, int type, const void* w, const void* w_up,
                float limit, const float* x, float* y, uint32_t m, uint32_t k,
                uint32_t rows_per_x, int slices, Second second, Tokens tokens) {
  const int rc =
      run(type, w, w_up, limit, x, y, m, k, rows_per_x, slices, second, tokens);
  if (rc == 0)
    ds41_v41_bridge(bytes);
  return rc;
}

}  // namespace

extern "C" int ds41_v41_gemv(int type, const void* w, const float* x, float* y,
                             uint32_t m, uint32_t k, uint32_t rows_per_x,
                             int slices, uint32_t n, uint64_t x_stride,
                             uint32_t y_stride, const ds41_v41_ticket* after) {
  return run_bridged(matrix_bytes(type, m, k), type, w, nullptr, 0.0f, x, y, m,
                     k, rows_per_x, slices, Second{nullptr, nullptr, 0},
                     Tokens{n, x_stride, y_stride, after});
}

namespace {

/* The states of the chain launches, zeroed; null when the
 * allocation fails. */
ChainState* chain_states() {
  static ChainState* const states = [] {
    ChainState* s = nullptr;
    if (hipMalloc(&s, kChainStates * sizeof(ChainState)) != hipSuccess ||
        hipMemset(s, 0, kChainStates * sizeof(ChainState)) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
      (void)hipGetLastError();
      s = nullptr;
    }
    return s;
  }();
  return states;
}

std::mutex chain_mutex;
uint32_t chain_turn = 0;  // guarded by chain_mutex

template<int kType, int SA, bool kSwiGLU, int SB>
int launch_chain(const void* wa, const void* wa_up, float limit, const float* x,
                 float* y1, uint32_t ma, uint32_t ka, uint32_t rows_per_x,
                 const void* wb, float* y2, uint32_t mb,
                 ds41_v41_ticket* ticket, const ds41_v41_ticket* after) {
  constexpr uint32_t kRowsA = (kWave / Format<kType>::kTasks) * (kWaves / SA);
  constexpr uint32_t kRowsB = (kWave / Format<kType>::kTasks) * (kWaves / SB);
  ChainState* const states = chain_states();
  if (!states)
    return -1;
  /* Launch order is turn order: each launch finds its state cleared by the
   * one two before it. */
  std::lock_guard<std::mutex> lock(chain_mutex);
  const auto kernel = gemv_chain_kernel<kType, SA, kSwiGLU, SB>;
  const uint32_t tiles_a = (ma + kRowsA - 1) / kRowsA;
  const uint32_t tiles_b = (mb + kRowsB - 1) / kRowsB;
  const auto start = [&](auto&&... args) {
    if (after)
      (void)ds41_launch_unordered(kernel, dim3(kChainBlocks),
                                  dim3(kWave * kWaves), args...);
    else
      gemv_chain_kernel<kType, SA, kSwiGLU, SB>
          <<<kChainBlocks, kWave * kWaves>>>(args...);
  };
  start(static_cast<const uint8_t*>(wa), static_cast<const uint8_t*>(wa_up),
        limit, x, y1, ma, ka, rows_per_x, static_cast<const uint8_t*>(wb), y2,
        mb, tiles_a, tiles_b, states + chain_turn,
        states + (chain_turn + 2) % kChainStates,
        ticket ? ticket->done : nullptr, after ? after->done : nullptr,
        after ? after->count : 0,
        ds41_meter_launch(tiles_a,
                          kRowsA * RowBytes<kType>(ka) * (kSwiGLU ? 2 : 1)),
        ds41_meter_launch(tiles_b, kRowsB * RowBytes<kType>(ma)));
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "ds41: gemv chain launch failed: %s\n",
            hipGetErrorString(err));
    return 1;
  }
  chain_turn = (chain_turn + 1) % kChainStates;
  if (ticket)
    ticket->count += tiles_b;
  return 0;
}

}  // namespace

extern "C" int ds41_v41_gemv_chain(int type, const void* wa, const void* wa_up,
                                   float limit, const float* x, float* y1,
                                   uint32_t ma, uint32_t ka,
                                   uint32_t rows_per_x, int slices_a,
                                   const void* wb, float* y2, uint32_t mb,
                                   int slices_b, ds41_v41_ticket* ticket,
                                   const ds41_v41_ticket* after) {
  if (!wa || !wb || ka % 256 != 0 || ma % 256 != 0 || ma == 0 || mb == 0 ||
      slices_a != 8)
    return -1;
  if (rows_per_x == 0)
    rows_per_x = ma;
  int rc = -1;
  if (type == 8 && !wa_up && slices_b == 8)
    rc = launch_chain<8, 8, false, 8>(wa, nullptr, 0.0f, x, y1, ma, ka,
                                      rows_per_x, wb, y2, mb, ticket, after);
  else if (type == DS41_V41_Q8_LEVELS && !wa_up && slices_b == 8)
    rc = launch_chain<DS41_V41_Q8_LEVELS, 8, false, 8>(wa, nullptr, 0.0f, x, y1,
                                                       ma, ka, rows_per_x, wb,
                                                       y2, mb, ticket, after);
  else if (type == 14 && !wa_up && slices_b == 8)
    rc = launch_chain<14, 8, false, 8>(wa, nullptr, 0.0f, x, y1, ma, ka,
                                       rows_per_x, wb, y2, mb, ticket, after);
  else if (type == 8 && wa_up && slices_b == 4)
    rc = launch_chain<8, 8, true, 4>(wa, wa_up, limit, x, y1, ma, ka,
                                     rows_per_x, wb, y2, mb, ticket, after);
  else if (type == DS41_V41_Q8_LEVELS && wa_up && slices_b == 4)
    rc = launch_chain<DS41_V41_Q8_LEVELS, 8, true, 4>(
        wa, wa_up, limit, x, y1, ma, ka, rows_per_x, wb, y2, mb, ticket, after);
  else if (type == 14 && wa_up && slices_b == 2)
    rc = launch_chain<14, 8, true, 2>(wa, wa_up, limit, x, y1, ma, ka,
                                      rows_per_x, wb, y2, mb, ticket, after);
  return rc;
}

namespace {

/* Packs `count` blocks of a Q8_0 matrix with `row_blocks` to a row, from a
 * row's first, into `out`; with a null out, only counts the blocks whose floats
 * the levels do not hold. */
constexpr uint32_t kPackThreads = 256, kNoLevel = 0xFFu;
__global__ void __launch_bounds__(kPackThreads)
    pack_q8_kernel(const uint8_t* __restrict__ w, uint8_t* __restrict__ out,
                   uint32_t row_blocks, uint32_t count, uint32_t* bad) {
  namespace levels = ds41_q8_levels;
  /* The lowest level of each Q8_0 magnitude, for each mantissa. */
  __shared__ uint32_t level_of[8][128];
  for (uint32_t i = threadIdx.x; i < 8 * 128; i += kPackThreads)
    level_of[i / 128][i % 128] = kNoLevel;
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < 8 * levels::kLevels; i += kPackThreads) {
    const uint32_t mantissa = i / levels::kLevels, level = i % levels::kLevels;
    const float half = static_cast<float>(
        levels::Round(level << 7, levels::ScaleOf(mantissa)).x);
    const auto q = static_cast<uint32_t>(2.0f * (half - 768.0f));
    if (q < 128)
      atomicMin(&level_of[mantissa][q], level);
  }
  __syncthreads();
  for (uint32_t i = blockIdx.x * kPackThreads + threadIdx.x; i < count;
       i += gridDim.x * kPackThreads) {
    const uint8_t* src = w + (uint64_t)i * 34;
    const float scale = Half(src);
    int q[32];
#pragma unroll
    for (int v = 0; v < 32; ++v)
      q[v] = reinterpret_cast<const int8_t*>(src + 2)[v];
    /* The largest value's code is the one nearest 127 scale. */
    const int near = (static_cast<int>(__float_as_uint(127.0f * scale)) -
                      (111 << 23) + (1 << 19)) >>
                     20;
    const uint32_t code = near < 0 ? 0u : near > 255 ? 255u : near;
    uint32_t r[7] = {}, digits[4][2] = {};
    bool held = true;
    for (int v = 0; v < 32; ++v) {
      const int p = v % 16, side = v / 16;
      const uint32_t magnitude = q[v] < 0 ? -q[v] : q[v];
      const uint32_t level =
          magnitude < 128 ? level_of[code & 7u][magnitude] : kNoLevel;
      held = held && level != kNoLevel;
      const uint32_t trit = (level >> 4) & 3u;
      r[p / 4] |= (level & 15u) << (4 * (p % 4) + 16 * side);
      r[4] |= (q[v] < 0 ? 1u : 0u) << (p + 16 * side);
      const int byte = p == 15 ? 3 : p % 8 >= 5 ? 2 : p / 8;
      digits[byte][side] = digits[byte][side] * 3 + trit;
    }
    const auto fraction = [](uint32_t five) {
      return (five * 256 + 242) / 243;
    };
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      r[5] |= fraction(digits[0][side]) << (16 * side);
      r[5] |= fraction(digits[2][side]) << (16 * side + 8);
      r[6] |= fraction(digits[1][side]) << (16 * side);
      r[6] |= digits[3][side] << (16 * side + 8);
    }
    r[6] |= (code & 7u) << 10 | (code >> 3) << 26;
    if (out) {
      auto* const dst = reinterpret_cast<uint32_t*>(
          out + (uint64_t)(i / row_blocks) * levels::RowBytes(32 * row_blocks) +
          i % row_blocks * levels::kBlockBytes);
#pragma unroll
      for (int word = 0; word < 7; ++word)
        dst[word] = r[word];
      continue;
    }
    float decoded[32];
    Format<DS41_V41_Q8_LEVELS>::DecodeSplit(
        {{r[0], r[1], r[2], r[3], r[4], r[5], r[6]}}, 0, decoded);
#pragma unroll
    for (int v = 0; v < 32; ++v)
      held = held && __float_as_uint(decoded[v]) ==
                         __float_as_uint(scale * static_cast<float>(q[v]));
    if (!held)
      atomicAdd(bad, 1u);
  }
}

}  // namespace

extern "C" int ds41_v41_pack_q8_0(void* w, uint32_t m, uint32_t k,
                                  uint64_t* packed_bytes) {
  if (!w || m == 0 || k == 0 || k % 256 != 0)
    return -1;
  auto* const bytes = static_cast<uint8_t*>(w);
  const uint32_t row_blocks = k / 32;
  const uint64_t to = ds41_q8_levels::RowBytes(k), from = row_blocks * 34ull;
  /* Rows packed at a time: they end before the Q8_0 rows not yet read. */
  const uint32_t step = std::min(m, std::max(1u, (1u << 20) / row_blocks));
  constexpr uint64_t kCount = 64;  // bytes before the rows, for the count
  uint8_t* scratch = nullptr;
  if (hipMalloc(&scratch, kCount + step * to) != hipSuccess)
    return -1;
  auto* const count = reinterpret_cast<uint32_t*>(scratch);
  uint32_t bad = 0;
  const auto run = [&](bool write) {
    for (uint32_t row = 0; row < m; row += step) {
      const uint32_t rows = std::min(step, m - row), blocks = rows * row_blocks;
      pack_q8_kernel<<<(blocks + kPackThreads - 1) / kPackThreads,
                       kPackThreads>>>(bytes + row * from,
                                       write ? scratch + kCount : nullptr,
                                       row_blocks, blocks, count);
      if (write && hipMemcpyAsync(bytes + row * to, scratch + kCount, rows * to,
                                  hipMemcpyDeviceToDevice, 0) != hipSuccess)
        return false;
    }
    return hipGetLastError() == hipSuccess;
  };
  bool ok =
      hipMemsetAsync(scratch, 0, kCount + step * to, 0) == hipSuccess &&
      run(false) &&
      hipMemcpy(&bad, count, sizeof(bad), hipMemcpyDeviceToHost) == hipSuccess;
  if (ok && bad == 0)
    ok = run(true) && hipDeviceSynchronize() == hipSuccess;
  (void)hipFree(scratch);
  if (!ok || bad != 0)
    return ok ? 0 : -1;
  *packed_bytes = m * to;
  return 1;
}

extern "C" int ds41_v41_gemv_pair(int type, const void* w1, float* y1,
                                  uint32_t m1, const void* w2, float* y2,
                                  uint32_t m2, const float* x, uint32_t k,
                                  int slices, uint32_t n,
                                  ds41_v41_ticket* post) {
  if (!w2 || m2 == 0 || (post && n != 1))
    return 1;
  return run_bridged(matrix_bytes(type, m1 + m2, k), type, w1, nullptr, 0.0f, x,
                     y1, m1 + m2, k, 0, slices, Second{w2, y2, m1},
                     Tokens{n, k, m1, nullptr, post});
}

extern "C" int ds41_v41_gemv_swiglu(int type, const void* gate, const void* up,
                                    const float* x, float* y, uint32_t m,
                                    uint32_t k, float limit, int slices,
                                    uint32_t n, const ds41_v41_ticket* after) {
  if (!up || (after && n != 1))
    return 1;
  return run_bridged(2 * matrix_bytes(type, m, k), type, gate, up, limit, x, y,
                     m, k, 0, slices, Second{nullptr, nullptr, 0},
                     Tokens{n, k, m, after});
}

namespace {

template<int n>
__device__ __forceinline__ float UByteD(uint32_t v) {
  float r;
  if constexpr (n == 0)
    asm("v_cvt_f32_ubyte0 %0, %1" : "=v"(r) : "v"(v));
  else if constexpr (n == 1)
    asm("v_cvt_f32_ubyte1 %0, %1" : "=v"(r) : "v"(v));
  else if constexpr (n == 2)
    asm("v_cvt_f32_ubyte2 %0, %1" : "=v"(r) : "v"(v));
  else
    asm("v_cvt_f32_ubyte3 %0, %1" : "=v"(r) : "v"(v));
  return r;
}

template<int kType>
__device__ __forceinline__ void ScatterDecoded(const float (&wv)[32], int t,
                                               float* dst) {
  if constexpr (kType == 12 || kType == 13) {
    const int base = OffsetQ45K(t);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      dst[base + i] = wv[i];
      dst[base + 32 + i] = wv[16 + i];
    }
  } else if constexpr (kType == 14) {
    const int base = OffsetQ6K32(t);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      dst[base + i] = wv[i];
      dst[base + 32 + i] = wv[16 + i];
    }
  } else {
#pragma unroll
    for (int i = 0; i < 32; ++i)
      dst[32 * t + i] = wv[i];
  }
}

__device__ __forceinline__ float Group64Sum(float v, int wave, int g,
                                            float (&wsum)[8]) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor(v, off, kWave);
  if ((threadIdx.x & 31) == 0)
    wsum[wave] = v;
  __syncthreads();
  const float total = wsum[2 * g] + wsum[2 * g + 1];
  __syncthreads();
  return total;
}

/* Quantizes each 256-value super-block of src (Q8_0, Q4_K, Q5_K or Q6_K) into
 * Q2_S64 (72 bytes): four FP16 scales for the 64-value groups and 64 bytes of
 * Lloyd-Max 2-bit symmetric codes {-3, -1, +1, +3}. */
template<int kType>
__global__ void __launch_bounds__(256)
    quantize_q2s64_kernel(const uint8_t* __restrict__ src,
                          uint8_t* __restrict__ dst, uint32_t m,
                          uint32_t blocks_per_row) {
  using F = Format<kType>;
  const uint32_t row = blockIdx.x;
  if (row >= m)
    return;
  const int tid = (int)threadIdx.x;
  const int wave = tid >> 5;
  const int g = tid >> 6;
  __shared__ float vals[256];
  __shared__ float wsum[8];
  __shared__ uint16_t hscales[4];
  __shared__ uint8_t q_arr[256];
  const uint8_t* srow = src + (uint64_t)row * blocks_per_row * F::kBlockBytes;
  uint8_t* drow =
      dst + (uint64_t)row * blocks_per_row * DS41_V41_Q2S64_BLOCK_BYTES;
  for (uint32_t blk = 0; blk < blocks_per_row; ++blk) {
    if (tid < 8) {
      float wv[32];
      F::Decode(srow + (uint64_t)blk * F::kBlockBytes, tid, wv);
      ScatterDecoded<kType>(wv, tid, vals);
    }
    __syncthreads();
    const float v = vals[tid];
    const float sum_sq = Group64Sum(v * v, wave, g, wsum);
    float s = sqrtf(sum_sq * (1.0f / 64.0f)) * 0.5f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const float c = s > 0.0f ? ((v >= 0.0f ? 1.0f : -1.0f) *
                                  (fabsf(v) >= 2.0f * s ? 3.0f : 1.0f))
                               : 0.0f;
      const float num = Group64Sum(v * c, wave, g, wsum);
      const float den = Group64Sum(c * c, wave, g, wsum);
      s = den > 0.0f ? fmaxf(num / den, 0.0f) : 0.0f;
    }
    const __half hs = __float2half(s);
    const float sf = __half2float(hs);
    if ((tid & 63) == 0) {
      uint16_t bits;
      __builtin_memcpy(&bits, &hs, 2);
      hscales[g] = bits;
    }
    uint8_t q = 2u;
    if (sf > 0.0f) {
      const float thr = 2.0f * sf;
      q = v < -thr ? 0u : (v < 0.0f ? 1u : (v < thr ? 2u : 3u));
    }
    q_arr[tid] = q;
    __syncthreads();
    uint8_t* out = drow + (uint64_t)blk * DS41_V41_Q2S64_BLOCK_BYTES;
    if (tid < 4)
      __builtin_memcpy(out + 2 * tid, &hscales[tid], 2);
    if (tid < 16) {
      const int base = tid * 16;
      uint32_t word = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int b = 0; b < 4; ++b)
          word |= (uint32_t)q_arr[base + 4 * j + b] << (8 * b + 2 * j);
      __builtin_memcpy(out + 8 + 4 * tid, &word, 4);
    }
    __syncthreads();
  }
}

using Fp16x2 = _Float16 __attribute__((ext_vector_type(2)));

constexpr uint32_t kQ2S64MaxXFloats = DS41_V41_Q2S64_MAX_TOKENS * 16384u;

Fp16x2* q2s64_xh_scratch() {
  static Fp16x2* buf = []() -> Fp16x2* {
    Fp16x2* p = nullptr;
    if (hipMalloc(&p, (uint64_t)kQ2S64MaxXFloats * sizeof(_Float16)) !=
        hipSuccess) {
      (void)hipGetLastError();
      return nullptr;
    }
    return p;
  }();
  return buf;
}

__global__ void __launch_bounds__(256)
    f32_to_fp16x2_kernel(const float* __restrict__ src,
                         Fp16x2* __restrict__ dst, uint32_t pairs) {
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  if (i >= pairs)
    return;
  const float2 f = reinterpret_cast<const float2*>(src)[i];
  dst[i] = {(_Float16)f.x, (_Float16)f.y};
}

__device__ __forceinline__ void DecodeQ2S64HalfChunk(uint32_t word, int shift,
                                                     Fp16x2* dst) {
  const uint32_t v = (word >> shift) & 0x03030303u;
  const Fp16x2 a = {(_Float16)UByteD<0>(v), (_Float16)UByteD<1>(v)};
  const Fp16x2 b = {(_Float16)UByteD<2>(v), (_Float16)UByteD<3>(v)};
  const Fp16x2 two = {(_Float16)2.0f, (_Float16)2.0f};
  const Fp16x2 m3 = {(_Float16)-3.0f, (_Float16)-3.0f};
  dst[0] = a * two + m3;
  dst[1] = b * two + m3;
}

__device__ __forceinline__ void DecodeQ2S64Half(uint2 qw, Fp16x2 (&wh)[16]) {
  DecodeQ2S64HalfChunk(qw.x, 0, wh + 0);
  DecodeQ2S64HalfChunk(qw.x, 2, wh + 2);
  DecodeQ2S64HalfChunk(qw.x, 4, wh + 4);
  DecodeQ2S64HalfChunk(qw.x, 6, wh + 6);
  DecodeQ2S64HalfChunk(qw.y, 0, wh + 8);
  DecodeQ2S64HalfChunk(qw.y, 2, wh + 10);
  DecodeQ2S64HalfChunk(qw.y, 4, wh + 12);
  DecodeQ2S64HalfChunk(qw.y, 6, wh + 14);
}

__device__ __forceinline__ float DotQ2S64Half(const Fp16x2 (&wh)[16],
                                              const Fp16x2* xh) {
  float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; i += 2) {
    d0 = __builtin_amdgcn_fdot2(wh[i], xh[i], d0, false);
    d1 = __builtin_amdgcn_fdot2(wh[i + 1], xh[i + 1], d1, false);
  }
  return d0 + d1;
}

/* Q2_S64 screening GEMV: 8 waves x 4 rows = 32 rows per workgroup, S = 1;
 * uses v_dot2_f32_f16 with exact {-3,-1,+1,+3} FP16 weights and pre-converted
 * FP16x2 activations, bit-identical per token across n = 1..16. */
template<int kCols>
__global__ void __launch_bounds__(kWave* kWaves)
    gemv_q2s64_kernel(const uint8_t* __restrict__ w,
                      const Fp16x2* __restrict__ xh, float* __restrict__ y,
                      uint32_t m, uint32_t k, uint32_t n) {
  constexpr int kTasks = 8;
  constexpr int kRowsPerWave = kWave / kTasks;
  const int lane = (int)(threadIdx.x % kWave);
  const int wave = (int)(threadIdx.x / kWave);
  const int t = lane % kTasks;
  const uint32_t row =
      (blockIdx.x * kWaves + wave) * kRowsPerWave + (lane / kTasks);
  const uint32_t blocks_per_row = k / 256;
  const uint32_t kh = k / 2;
  float acc[kCols] = {};
  if (row < m) {
    const uint8_t* base =
        w + (uint64_t)row * blocks_per_row * DS41_V41_Q2S64_BLOCK_BYTES;
    const uint32_t scale_off = 2u * (uint32_t)(t >> 1);
    const uint32_t q_off = 8u + 8u * (uint32_t)t;
    for (uint32_t blk = 0; blk < blocks_per_row; ++blk) {
      const uint8_t* bp = base + (uint64_t)blk * DS41_V41_Q2S64_BLOCK_BYTES;
      uint16_t hs;
      __builtin_memcpy(&hs, bp + scale_off, 2);
      const float s = HalfBits(hs);
      const uint2 qw = *reinterpret_cast<const uint2*>(bp + q_off);
      Fp16x2 wh[16];
      DecodeQ2S64Half(qw, wh);
      const Fp16x2* xb = xh + (uint64_t)blk * 128 + 16 * t;
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        if (kCols == 1 || c < (int)n)
          acc[c] = __builtin_fmaf(s, DotQ2S64Half(wh, xb + (uint64_t)c * kh),
                                  acc[c]);
      }
    }
  }
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int off = kTasks / 2; off > 0; off >>= 1)
      acc[c] += __shfl_xor(acc[c], off, kWave);
  }
  if (t != 0 || row >= m)
    return;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    if (kCols > 1 && c >= (int)n)
      break;
    y[(uint64_t)c * m + row] = acc[c];
  }
}

/* Task-major Q2_S64 GEMV for n >= 2: wave t owns task t (32 values) of 32 rows
 * (one per lane), so FP16x2 x loads are wave-uniform scalar loads while the
 * vector unit loads only Q2_S64 weights (software-prefetched one block ahead)
 * and decodes each 32-weight block once into 16 FP16x2 pairs for dual-accum
 * v_dot2_f32_f16 across all n tokens. The 8 waves reduce in LDS in the exact
 * xor-tree order of gemv_q2s64_kernel<1>, matching n = 1 bit for bit. */
template<int kCols, bool kExact>
__global__ void __launch_bounds__(kWave* kWaves)
    task_gemv_q2s64_kernel(const uint8_t* __restrict__ w,
                           const Fp16x2* __restrict__ xh, float* __restrict__ y,
                           uint32_t m, uint32_t k, uint32_t n) {
  constexpr int kRed = kCols < 16 ? kCols : 16;
  __shared__ float red[kWaves / 2][kRed][kWave];
  const int lane = (int)(threadIdx.x % kWave);
  const int t = __builtin_amdgcn_readfirstlane((int)(threadIdx.x / kWave));
  const uint32_t row0 = blockIdx.x * kWave;
  const uint32_t row = min(row0 + (uint32_t)lane, m - 1);
  const uint32_t blocks_per_row = k / 256;
  const uint32_t kh = k / 2;
  const uint8_t* base =
      w + (uint64_t)row * blocks_per_row * DS41_V41_Q2S64_BLOCK_BYTES;
  const uint32_t scale_off = 2u * (uint32_t)(t >> 1);
  const uint32_t q_off = 8u + 8u * (uint32_t)t;
  float acc[kCols] = {};
  uint16_t next_hs = 0;
  uint2 next_qw{};
  if (blocks_per_row > 0) {
    __builtin_memcpy(&next_hs, base + scale_off, 2);
    next_qw = *reinterpret_cast<const uint2*>(base + q_off);
  }
  for (uint32_t blk = 0; blk < blocks_per_row; ++blk) {
    const uint16_t hs = next_hs;
    const uint2 qw = next_qw;
    if (blk + 1 < blocks_per_row) {
      const uint8_t* nb =
          base + (uint64_t)(blk + 1) * DS41_V41_Q2S64_BLOCK_BYTES;
      __builtin_memcpy(&next_hs, nb + scale_off, 2);
      next_qw = *reinterpret_cast<const uint2*>(nb + q_off);
    }
    const float s = HalfBits(hs);
    Fp16x2 wh[16];
    DecodeQ2S64Half(qw, wh);
    const Fp16x2* xb = xh + (uint64_t)blk * 128 + 16 * t;
    /* Columns past n repeat the last token (in bounds; never stored): a
     * per-column guard cost more than the unused products. */
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      const uint32_t col = kExact || c < (int)n ? (uint32_t)c : n - 1;
      acc[c] =
          __builtin_fmaf(s, DotQ2S64Half(wh, xb + (uint64_t)col * kh), acc[c]);
    }
  }
  /* Unrolled with constant accumulator indices: a runtime column loop here
   * kept acc[] in scratch memory. */
#pragma unroll
  for (int c0 = 0; c0 < kCols; c0 += kRed) {
    if (!kExact && c0 >= (int)n)
      continue;
#pragma unroll
    for (int off = kWaves / 2; off > 0; off >>= 1) {
      if (t >= off && t < 2 * off)
#pragma unroll
        for (int c = 0; c < kRed; ++c)
          if (c0 + c < kCols)
            red[t - off][c][lane] = acc[c0 + c];
      __syncthreads();
      if (t < off)
#pragma unroll
        for (int c = 0; c < kRed; ++c)
          if (c0 + c < kCols)
            acc[c0 + c] += red[t][c][lane];
      __syncthreads();
    }
  }
  if (t != 0 || row0 + (uint32_t)lane >= m)
    return;
#pragma unroll
  for (int c = 0; c < kCols; ++c)
    if (c < (int)n)
      y[(uint64_t)c * m + row0 + (uint32_t)lane] = acc[c];
}

/* Quantizes rank-256 FP16 Markov W2 into symmetric 4-bit codes per 32 values:
 * 128 B/row qs (32 u32 words, 8 nibbles in [1..15] representing [-7..+7] per
 * lane) + 16 B/row FP16 scales (8 per row, 1 per 4 lanes). Total 18.6 MB for
 * 129,280 rows, fitting inside gfx1151's 32 MiB MALL across sequential slots.
 */
__global__ void __launch_bounds__(256)
    quantize_markov_q4_kernel(const _Float16* __restrict__ w2,
                              uint32_t* __restrict__ dst_qs,
                              uint16_t* __restrict__ dst_scales,
                              uint32_t vocab) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wave = threadIdx.x >> 5;
  const uint32_t row = blockIdx.x * 8u + wave;
  if (row >= vocab)
    return;
  const uint4 packed =
      reinterpret_cast<const uint4*>(w2 + (uint64_t)row * 256)[lane];
  const _Float16* h = reinterpret_cast<const _Float16*>(&packed);
  float v[8];
  float amax = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    v[e] = (float)h[e];
    amax = fmaxf(amax, fabsf(v[e]));
  }
  amax = fmaxf(amax, __shfl_xor(amax, 1, kWave));
  amax = fmaxf(amax, __shfl_xor(amax, 2, kWave));
  const __half hs = __float2half(amax * (1.0f / 7.0f));
  const float sf = __half2float(hs);
  const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
  if ((lane & 3u) == 0) {
    uint16_t bits;
    __builtin_memcpy(&bits, &hs, 2);
    dst_scales[(uint64_t)row * 8 + (lane >> 2)] = bits;
  }
  uint32_t q[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    int qi = sf > 0.0f ? (int)rintf(v[e] * inv) : 0;
    qi = qi < -7 ? -7 : (qi > 7 ? 7 : qi);
    q[e] = (uint32_t)(qi + 8);
  }
  uint32_t word = 0u;
#pragma unroll
  for (int b = 0; b < 4; ++b)
    word |= (q[b] | (q[b + 4] << 4)) << (8 * b);
  dst_qs[(uint64_t)row * 32 + lane] = word;
}

constexpr uint32_t kMarkovQ4Blocks = 128;
constexpr uint32_t kMarkovQ4PerBlock = 2;
constexpr uint32_t kMarkovRerankTop = 128;

struct MarkovRerankScratch {
  float block_score[kMarkovQ4Blocks * kMarkovQ4PerBlock];
  float block_bias[kMarkovQ4Blocks * kMarkovQ4PerBlock];
  int32_t block_id[kMarkovQ4Blocks * kMarkovQ4PerBlock];
  int32_t cand_ids[kMarkovRerankTop];
  float cand_bias[kMarkovRerankTop];
  float exact_score[kMarkovRerankTop];
};
static_assert(sizeof(MarkovRerankScratch) <=
                  DS41_V41_MARKOV_RERANK_SCRATCH_BYTES,
              "MarkovRerankScratch exceeds scratch budget");

__device__ __forceinline__ bool markov_better(float va, int32_t ia, float vb,
                                              int32_t ib) {
  const bool a_ok = ia >= 0 && isfinite(va);
  const bool b_ok = ib >= 0 && isfinite(vb);
  if (!a_ok)
    return false;
  if (!b_ok)
    return true;
  return va > vb || (va == vb && ia < ib);
}

/* Single pass over all vocab rows: 128 blocks (1,024 waves) strided in
 * coalesced 8-row chunks with 4x unroll and fast-path top-2 tracking per wave,
 * emitting 128 x 2 = 256 (score, bias, id) candidates for exact top-128 rerank.
 */
__global__ void __launch_bounds__(256)
    markov_q4_screen_kernel(const uint32_t* __restrict__ w2_qs,
                            const uint16_t* __restrict__ w2_scales,
                            const float* __restrict__ x,
                            const float* __restrict__ approx_logits,
                            uint32_t vocab, MarkovRerankScratch* sc) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wave = threadIdx.x >> 5;
  const uint32_t b = blockIdx.x;
  float xv[8];
  {
    const float4* xp = reinterpret_cast<const float4*>(x) + 2 * lane;
    const float4 a = xp[0], bx = xp[1];
    xv[0] = a.x;
    xv[1] = a.y;
    xv[2] = a.z;
    xv[3] = a.w;
    xv[4] = bx.x;
    xv[5] = bx.y;
    xv[6] = bx.z;
    xv[7] = bx.w;
  }
  const float xsum8 = -8.0f * (((xv[0] + xv[1]) + (xv[2] + xv[3])) +
                               ((xv[4] + xv[5]) + (xv[6] + xv[7])));
  const uint32_t sub = lane >> 2;
  float s0 = -INFINITY, b0 = 0.0f;
  int32_t i0 = -1;
  float s1 = -INFINITY, b1 = 0.0f;
  int32_t i1 = -1;
  constexpr uint32_t kUnroll = 4;
  constexpr uint32_t kChunkStride = kMarkovQ4Blocks * 8u;
  const uint32_t r_start = b * 8u + wave;
  for (uint32_t r0 = r_start; r0 < vocab; r0 += kChunkStride * kUnroll) {
    uint32_t qs[kUnroll];
    uint16_t scs[kUnroll];
    float lg[kUnroll];
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      const uint32_t r = r0 + u * kChunkStride;
      if (r < vocab) {
        qs[u] = w2_qs[(uint64_t)r * 32 + lane];
        scs[u] = w2_scales[(uint64_t)r * 8 + sub];
        lg[u] = approx_logits[r];
      } else {
        qs[u] = 0u;
        scs[u] = 0u;
        lg[u] = -INFINITY;
      }
    }
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      const uint32_t r = r0 + u * kChunkStride;
      const uint32_t q = qs[u];
      const float scale = HalfBits(scs[u]);
      const uint32_t lo = q & 0x0F0F0F0Fu;
      const uint32_t hi = (q >> 4) & 0x0F0F0F0Fu;
      float qdot = xsum8;
      qdot = __builtin_fmaf(UByteD<0>(lo), xv[0], qdot);
      qdot = __builtin_fmaf(UByteD<1>(lo), xv[1], qdot);
      qdot = __builtin_fmaf(UByteD<2>(lo), xv[2], qdot);
      qdot = __builtin_fmaf(UByteD<3>(lo), xv[3], qdot);
      qdot = __builtin_fmaf(UByteD<0>(hi), xv[4], qdot);
      qdot = __builtin_fmaf(UByteD<1>(hi), xv[5], qdot);
      qdot = __builtin_fmaf(UByteD<2>(hi), xv[6], qdot);
      qdot = __builtin_fmaf(UByteD<3>(hi), xv[7], qdot);
      float bias = scale * qdot;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        bias += __shfl_xor(bias, off, kWave);
      if (r >= vocab)
        continue;
      const float score = lg[u] + bias;
      if (score >= s1 && isfinite(score)) {
        const int32_t id = (int32_t)r;
        if (markov_better(score, id, s0, i0)) {
          s1 = s0;
          b1 = b0;
          i1 = i0;
          s0 = score;
          b0 = bias;
          i0 = id;
        } else if (markov_better(score, id, s1, i1)) {
          s1 = score;
          b1 = bias;
          i1 = id;
        }
      }
    }
  }
  __shared__ float ss[8][2];
  __shared__ float sb[8][2];
  __shared__ int32_t si[8][2];
  if (lane == 0) {
    ss[wave][0] = s0;
    sb[wave][0] = b0;
    si[wave][0] = i0;
    ss[wave][1] = s1;
    sb[wave][1] = b1;
    si[wave][1] = i1;
  }
  __syncthreads();
  if (threadIdx.x != 0)
    return;
  uint32_t head[8] = {};
  for (uint32_t j = 0; j < kMarkovQ4PerBlock; ++j) {
    int win = -1;
    for (int w = 0; w < 8; ++w) {
      if (head[w] >= 2 || si[w][head[w]] < 0)
        continue;
      if (win < 0 || markov_better(ss[w][head[w]], si[w][head[w]],
                                   ss[win][head[win]], si[win][head[win]]))
        win = w;
    }
    const uint32_t dst = b * kMarkovQ4PerBlock + j;
    if (win < 0) {
      sc->block_score[dst] = -INFINITY;
      sc->block_bias[dst] = 0.0f;
      sc->block_id[dst] = -1;
    } else {
      sc->block_score[dst] = ss[win][head[win]];
      sc->block_bias[dst] = sb[win][head[win]];
      sc->block_id[dst] = si[win][head[win]];
      ++head[win];
    }
  }
}

/* Batched single pass over all vocab rows for kBatch <= 8 independent Markov
 * queries sharing the same Q4_M256 W2 table: reads w2_qs/w2_scales ONCE per
 * vocab row across all active sessions, staging markov_x in 8 KiB LDS. */
template<int kBatch>
__global__ void __launch_bounds__(256)
    markov_q4_screen_batch_kernel(const uint32_t* __restrict__ w2_qs,
                                  const uint16_t* __restrict__ w2_scales,
                                  const float* __restrict__ markov_x,
                                  const float* __restrict__ approx_logits,
                                  uint32_t vocab,
                                  ds41_v41_markov_screen_batch desc,
                                  unsigned char* __restrict__ scratch_array) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wave = threadIdx.x >> 5;
  const uint32_t b = blockIdx.x;
  const uint32_t count = desc.count;
  __shared__ float sx[kBatch][256];
  __shared__ float sxsum[kBatch][32];
  for (uint32_t q = 0; q < count; ++q)
    sx[q][threadIdx.x] = markov_x[(uint64_t)q * 256 + threadIdx.x];
  __syncthreads();
  if (wave == 0) {
    for (uint32_t q = 0; q < count; ++q) {
      const float* xp = &sx[q][lane * 8];
      sxsum[q][lane] = -8.0f * (((xp[0] + xp[1]) + (xp[2] + xp[3])) +
                                ((xp[4] + xp[5]) + (xp[6] + xp[7])));
    }
  }
  __syncthreads();
  const uint32_t sub = lane >> 2;
  float s0[kBatch], b0[kBatch], s1[kBatch], b1[kBatch];
  int32_t i0[kBatch], i1[kBatch];
#pragma unroll
  for (int q = 0; q < kBatch; ++q) {
    s0[q] = -INFINITY;
    b0[q] = 0.0f;
    i0[q] = -1;
    s1[q] = -INFINITY;
    b1[q] = 0.0f;
    i1[q] = -1;
  }
  constexpr uint32_t kUnroll = 2;
  constexpr uint32_t kChunkStride = kMarkovQ4Blocks * 8u;
  const uint32_t r_start = b * 8u + wave;
  for (uint32_t r0 = r_start; r0 < vocab; r0 += kChunkStride * kUnroll) {
    uint32_t qs[kUnroll];
    uint16_t scs[kUnroll];
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      const uint32_t r = r0 + u * kChunkStride;
      if (r < vocab) {
        qs[u] = w2_qs[(uint64_t)r * 32 + lane];
        scs[u] = w2_scales[(uint64_t)r * 8 + sub];
      } else {
        qs[u] = 0u;
        scs[u] = 0u;
      }
    }
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      const uint32_t r = r0 + u * kChunkStride;
      if (r >= vocab)
        continue;
      const uint32_t qword = qs[u];
      const float scale = HalfBits(scs[u]);
      const uint32_t lo = qword & 0x0F0F0F0Fu;
      const uint32_t hi = (qword >> 4) & 0x0F0F0F0Fu;
      const float w0 = UByteD<0>(lo), w1 = UByteD<1>(lo), w2 = UByteD<2>(lo),
                  w3 = UByteD<3>(lo);
      const float w4 = UByteD<0>(hi), w5 = UByteD<1>(hi), w6 = UByteD<2>(hi),
                  w7 = UByteD<3>(hi);
      const int32_t id = (int32_t)r;
#pragma unroll
      for (int q = 0; q < kBatch; ++q) {
        if ((uint32_t)q >= count)
          break;
        const float* xp = &sx[q][lane * 8];
        float qdot = sxsum[q][lane];
        qdot = __builtin_fmaf(w0, xp[0], qdot);
        qdot = __builtin_fmaf(w1, xp[1], qdot);
        qdot = __builtin_fmaf(w2, xp[2], qdot);
        qdot = __builtin_fmaf(w3, xp[3], qdot);
        qdot = __builtin_fmaf(w4, xp[4], qdot);
        qdot = __builtin_fmaf(w5, xp[5], qdot);
        qdot = __builtin_fmaf(w6, xp[6], qdot);
        qdot = __builtin_fmaf(w7, xp[7], qdot);
        float bias = scale * qdot;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          bias += __shfl_xor(bias, off, kWave);
        const float lg = approx_logits[(uint64_t)desc.logit_row[q] * vocab + r];
        const float score = lg + bias;
        if (score >= s1[q] && isfinite(score)) {
          if (markov_better(score, id, s0[q], i0[q])) {
            s1[q] = s0[q];
            b1[q] = b0[q];
            i1[q] = i0[q];
            s0[q] = score;
            b0[q] = bias;
            i0[q] = id;
          } else if (markov_better(score, id, s1[q], i1[q])) {
            s1[q] = score;
            b1[q] = bias;
            i1[q] = id;
          }
        }
      }
    }
  }
  __shared__ float ss[8][2];
  __shared__ float sb[8][2];
  __shared__ int32_t si[8][2];
  for (uint32_t q = 0; q < count; ++q) {
    if (lane == 0) {
      ss[wave][0] = s0[q];
      sb[wave][0] = b0[q];
      si[wave][0] = i0[q];
      ss[wave][1] = s1[q];
      sb[wave][1] = b1[q];
      si[wave][1] = i1[q];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      auto* sc = reinterpret_cast<MarkovRerankScratch*>(
          scratch_array + (uint64_t)q * DS41_V41_MARKOV_RERANK_SCRATCH_BYTES);
      uint32_t head[8] = {};
      for (uint32_t j = 0; j < kMarkovQ4PerBlock; ++j) {
        int win = -1;
        for (int w = 0; w < 8; ++w) {
          if (head[w] >= 2 || si[w][head[w]] < 0)
            continue;
          if (win < 0 || markov_better(ss[w][head[w]], si[w][head[w]],
                                       ss[win][head[win]], si[win][head[win]]))
            win = w;
        }
        const uint32_t dst = b * kMarkovQ4PerBlock + j;
        if (win < 0) {
          sc->block_score[dst] = -INFINITY;
          sc->block_bias[dst] = 0.0f;
          sc->block_id[dst] = -1;
        } else {
          sc->block_score[dst] = ss[win][head[win]];
          sc->block_bias[dst] = sb[win][head[win]];
          sc->block_id[dst] = si[win][head[win]];
          ++head[win];
        }
      }
    }
    __syncthreads();
  }
}

/* Merges the 256 block candidates into the top-128 for exact head reranking. */
__global__ void __launch_bounds__(256)
    markov_q4_merge_kernel(MarkovRerankScratch* sc) {
  const uint32_t tid = threadIdx.x;
  __shared__ float ss[256];
  __shared__ float sb[256];
  __shared__ int32_t si[256];
  ss[tid] = sc->block_score[tid];
  sb[tid] = sc->block_bias[tid];
  si[tid] = sc->block_id[tid];
  __syncthreads();
  for (uint32_t k = 2; k <= 256; k <<= 1) {
    for (uint32_t j = k >> 1; j > 0; j >>= 1) {
      const uint32_t ixj = tid ^ j;
      if (ixj > tid) {
        const bool desc = (tid & k) == 0;
        const bool a_better = markov_better(ss[tid], si[tid], ss[ixj], si[ixj]);
        if (desc ? !a_better : a_better) {
          const float ts = ss[tid], tb = sb[tid];
          const int32_t ti = si[tid];
          ss[tid] = ss[ixj];
          sb[tid] = sb[ixj];
          si[tid] = si[ixj];
          ss[ixj] = ts;
          sb[ixj] = tb;
          si[ixj] = ti;
        }
      }
      __syncthreads();
    }
  }
  if (tid < kMarkovRerankTop) {
    sc->cand_ids[tid] = si[tid];
    sc->cand_bias[tid] = sb[tid];
    sc->exact_score[tid] = ss[tid];
  }
}

/* Exact target-head dot product over the 128 screened candidates + bias. */
template<int kType>
__global__ void __launch_bounds__(256)
    exact_rerank_markov_kernel(const uint8_t* __restrict__ exact_w,
                               const float* __restrict__ x, uint32_t k,
                               MarkovRerankScratch* sc) {
  using F = Format<kType>;
  const uint32_t r = blockIdx.x;
  const int32_t tok = sc->cand_ids[r];
  if (tok < 0) {
    if (threadIdx.x == 0)
      sc->exact_score[r] = -INFINITY;
    return;
  }
  const uint32_t blocks_per_row = k / 256;
  const uint32_t grp = threadIdx.x / 8;
  const int t = (int)(threadIdx.x % 8);
  const uint8_t* row_base =
      exact_w + (uint64_t)tok * blocks_per_row * F::kBlockBytes;
  float acc = 0.0f;
  for (uint32_t blk = grp; blk < blocks_per_row; blk += 32) {
    float wv[32];
    F::Decode(row_base + (uint64_t)blk * F::kBlockBytes, t, wv);
    acc = F::Dot(acc, wv, t, x + (uint64_t)blk * 256);
  }
#pragma unroll
  for (int off = 4; off > 0; off >>= 1)
    acc += __shfl_xor(acc, off, kWave);
  __shared__ float partial[32];
  if (t == 0)
    partial[grp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    const uint32_t used = blocks_per_row < 32 ? blocks_per_row : 32;
    for (uint32_t g = 0; g < used; ++g)
      sum += partial[g];
    sc->exact_score[r] = sum + sc->cand_bias[r];
  }
}

/* The share of the target row's noise a keyed draft adds to its scores: 0.7
 * and 1 accepted 69.1% and 68.4% of first drafts, 0.4 68.8%. */
constexpr float kDraftNoise = 0.7f;

/* Sorts the 128 exact biased scores descending and writes either greedy argmax
 * or a sampled top-8 ds41_v41_proposal + drawn token. */
__global__ void __launch_bounds__(kMarkovRerankTop)
    markov_q4_finalize_kernel(MarkovRerankScratch* sc, int selection,
                              const uint64_t* draw, float temperature,
                              ds41_v41_proposal* proposal, int32_t* tokens,
                              uint32_t token_index) {
  const uint32_t tid = threadIdx.x;
  __shared__ float sv[kMarkovRerankTop];
  __shared__ int32_t si[kMarkovRerankTop];
  sv[tid] = sc->exact_score[tid];
  si[tid] = sc->cand_ids[tid];
  __syncthreads();
  for (uint32_t k = 2; k <= kMarkovRerankTop; k <<= 1) {
    for (uint32_t j = k >> 1; j > 0; j >>= 1) {
      const uint32_t ixj = tid ^ j;
      if (ixj > tid) {
        const bool desc = (tid & k) == 0;
        const bool a_better = markov_better(sv[tid], si[tid], sv[ixj], si[ixj]);
        if (desc ? !a_better : a_better) {
          const float tv = sv[tid];
          const int32_t ti = si[tid];
          sv[tid] = sv[ixj];
          si[tid] = si[ixj];
          sv[ixj] = tv;
          si[ixj] = ti;
        }
      }
      __syncthreads();
    }
  }
  if (selection == DS41_V41_SELECT_KEYED) {
    /* The sorted scores, with the target row's noise added. */
    __shared__ unsigned long long first, second;
    if (tid == 0)
      first = second = 0;
    __syncthreads();
    const bool valid = si[tid] >= 0 && isfinite(sv[tid]);
    const float s =
        valid ? sv[tid] + kDraftNoise * ds41_gumbel_noise(temperature, *draw,
                                                          (uint32_t)si[tid])
              : -INFINITY;
    const float e = valid ? expf((sv[tid] - sv[0]) /
                                 (temperature > 0.0f ? temperature : 1.0f))
                          : 0.0f;
    const uint32_t bits = __float_as_uint(s);
    const unsigned long long key =
        valid ? ((unsigned long long)((bits & 0x80000000u) != 0
                                          ? ~bits
                                          : (bits | 0x80000000u))
                 << 32) |
                    (kMarkovRerankTop - tid)
              : 0ull;
    atomicMax(&first, key);
    __syncthreads();
    if (key != first)
      atomicMax(&second, key);
    __shared__ float mass[kMarkovRerankTop];
    mass[tid] = e;
    __syncthreads();
    for (uint32_t o = kMarkovRerankTop / 2; o > 0; o >>= 1) {
      if (tid < o)
        mass[tid] += mass[tid + o];
      __syncthreads();
    }
    if (tid != 0)
      return;
    const auto score = [](unsigned long long k) {
      const uint32_t u = (uint32_t)(k >> 32);
      return __uint_as_float((u & 0x80000000u) != 0 ? u & 0x7FFFFFFFu : ~u);
    };
    ds41_v41_proposal q{};
    q.size = 1;
    q.token = first != 0
                  ? si[kMarkovRerankTop - (uint32_t)(first & 0xFFFFFFFFu)]
                  : -1;
    q.ids[0] = q.token;
    if (first != 0)
      q.masses[0] = (uint32_t)floorf((float)(1u << 24) / mass[0]);
    const float lead =
        first != 0 && second != 0 ? score(first) - score(second) : 1e9f;
    __builtin_memcpy(&q.masses[1], &lead, sizeof(lead));
    *proposal = q;
    tokens[token_index] = q.token;
    return;
  }
  if (tid != 0)
    return;
  if (selection == DS41_V41_SELECT_ARGMAX) {
    tokens[token_index] = (si[0] >= 0 && isfinite(sv[0])) ? si[0] : -1;
    return;
  }
  constexpr uint32_t K = 8;
  ds41_v41_proposal q{};
  if (si[K - 1] < 0 || !isfinite(sv[K - 1])) {
    q.token = -1;
    *proposal = q;
    tokens[token_index] = -1;
    return;
  }
  float e[K], total = 0.0f;
  for (uint32_t j = 0; j < K; ++j)
    total += e[j] = expf((sv[j] - sv[0]) / temperature);
  constexpr uint32_t kUnits = 1u << 24;
  if (e[0] / total >= 0.7f) {
    q.size = 1;
    q.ids[0] = q.token = si[0];
    q.masses[0] = kUnits;
  } else {
    uint32_t sum = 0;
    for (uint32_t j = 0; j < K; ++j) {
      q.ids[j] = si[j];
      sum += q.masses[j] = (uint32_t)floorf(e[j] / total * (float)kUnits);
    }
    q.masses[0] += kUnits - sum;
    q.size = K;
    uint32_t cumulative = 0;
    q.token = si[K - 1];
    const uint32_t d = (uint32_t)*draw;
    for (uint32_t j = 0; j < K; ++j) {
      cumulative += q.masses[j];
      if (d < cumulative) {
        q.token = si[j];
        break;
      }
    }
  }
  *proposal = q;
  tokens[token_index] = q.token;
}

}  // namespace

extern "C" int ds41_v41_quantize_q2s64(int src_type, const void* src, void* dst,
                                       uint32_t m, uint32_t k) {
  if (!src || !dst || m == 0 || k == 0 || k % 256 != 0)
    return 1;
  const uint32_t blocks_per_row = k / 256;
  const auto* s = static_cast<const uint8_t*>(src);
  auto* d = static_cast<uint8_t*>(dst);
  switch (src_type) {
    case 8:
      quantize_q2s64_kernel<8><<<m, 256>>>(s, d, m, blocks_per_row);
      break;
    case 12:
      quantize_q2s64_kernel<12><<<m, 256>>>(s, d, m, blocks_per_row);
      break;
    case 13:
      quantize_q2s64_kernel<13><<<m, 256>>>(s, d, m, blocks_per_row);
      break;
    case 14:
      quantize_q2s64_kernel<14><<<m, 256>>>(s, d, m, blocks_per_row);
      break;
    default:
      return 1;
  }
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess)
    return 0;
  fprintf(stderr, "ds41: quantize q2s64 launch failed: %s\n",
          hipGetErrorString(err));
  return 1;
}

extern "C" int ds41_v41_gemv_q2s64(const void* w, const float* x, float* y,
                                   uint32_t m, uint32_t k, uint32_t n) {
  if (!w || !x || !y || m == 0 || k == 0 || k % 256 != 0 || n == 0 ||
      n > DS41_V41_Q2S64_MAX_TOKENS || (uint64_t)n * k > kQ2S64MaxXFloats)
    return 1;
  Fp16x2* xh = q2s64_xh_scratch();
  if (!xh)
    return 1;
  const uint32_t pairs = (n * k) / 2u;
  f32_to_fp16x2_kernel<<<(pairs + 255u) / 256u, 256>>>(x, xh, pairs);
  const uint32_t blocks = (m + 31) / 32;
  const auto* wp = static_cast<const uint8_t*>(w);
  if (n == 1)
    gemv_q2s64_kernel<1><<<blocks, kWave * kWaves>>>(wp, xh, y, m, k, n);
  else if (n == 2)
    task_gemv_q2s64_kernel<2, true>
        <<<blocks, kWave * kWaves>>>(wp, xh, y, m, k, n);
  else if (n <= 4)
    task_gemv_q2s64_kernel<4, false>
        <<<blocks, kWave * kWaves>>>(wp, xh, y, m, k, n);
  else if (n == 5)
    task_gemv_q2s64_kernel<5, true>
        <<<blocks, kWave * kWaves>>>(wp, xh, y, m, k, n);
  else if (n <= 8)
    task_gemv_q2s64_kernel<8, false>
        <<<blocks, kWave * kWaves>>>(wp, xh, y, m, k, n);
  else if (n == 10)
    task_gemv_q2s64_kernel<10, true>
        <<<blocks, kWave * kWaves>>>(wp, xh, y, m, k, n);
  else if (n <= 16)
    task_gemv_q2s64_kernel<16, false>
        <<<blocks, kWave * kWaves>>>(wp, xh, y, m, k, n);
  else
    task_gemv_q2s64_kernel<20, false>
        <<<blocks, kWave * kWaves>>>(wp, xh, y, m, k, n);
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess)
    return 0;
  fprintf(stderr, "ds41: gemv q2s64 launch failed: %s\n",
          hipGetErrorString(err));
  return 1;
}

extern "C" int ds41_v41_quantize_markov_q4(const uint16_t* w2_f16,
                                           uint32_t* dst_qs,
                                           uint16_t* dst_scales,
                                           uint32_t vocab) {
  if (!w2_f16 || !dst_qs || !dst_scales || vocab == 0)
    return 1;
  quantize_markov_q4_kernel<<<(vocab + 7) / 8, 256>>>(
      reinterpret_cast<const _Float16*>(w2_f16), dst_qs, dst_scales, vocab);
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess)
    return 0;
  fprintf(stderr, "ds41: quantize markov q4 launch failed: %s\n",
          hipGetErrorString(err));
  return 1;
}

extern "C" int ds41_v41_markov_q4_finish(
    int exact_type, const void* exact_w, const float* head_x, uint32_t k,
    int selection, const uint64_t* draw, float temperature, void* scratch,
    ds41_v41_proposal* proposal, int32_t* tokens, uint32_t token_index) {
  if (!scratch || !tokens)
    return 1;
  if (exact_w && (!head_x || k == 0 || k % 256 != 0))
    return 1;
  if (selection != DS41_V41_SELECT_ARGMAX &&
      (!draw || !proposal || !(temperature >= 0.0f) ||
       (selection == DS41_V41_SELECT_PROPOSAL && temperature == 0.0f)))
    return 1;
  auto* sc = static_cast<MarkovRerankScratch*>(scratch);
  markov_q4_merge_kernel<<<1, 256>>>(sc);
  if (exact_w) {
    const auto* ew = static_cast<const uint8_t*>(exact_w);
    switch (exact_type) {
      case 8:
        exact_rerank_markov_kernel<8>
            <<<kMarkovRerankTop, 256>>>(ew, head_x, k, sc);
        break;
      case 12:
        exact_rerank_markov_kernel<12>
            <<<kMarkovRerankTop, 256>>>(ew, head_x, k, sc);
        break;
      case 13:
        exact_rerank_markov_kernel<13>
            <<<kMarkovRerankTop, 256>>>(ew, head_x, k, sc);
        break;
      case 14:
        exact_rerank_markov_kernel<14>
            <<<kMarkovRerankTop, 256>>>(ew, head_x, k, sc);
        break;
      default:
        return 1;
    }
  }
  markov_q4_finalize_kernel<<<1, kMarkovRerankTop>>>(
      sc, selection, draw, temperature, proposal, tokens, token_index);
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess)
    return 0;
  fprintf(stderr, "ds41: markov q4 finish launch failed: %s\n",
          hipGetErrorString(err));
  return 1;
}

extern "C" int ds41_v41_markov_q4_screen_batch(
    const uint32_t* w2_qs, const uint16_t* w2_scales, const float* markov_x,
    const float* approx_logits, uint32_t vocab,
    ds41_v41_markov_screen_batch desc, void* scratch_array) {
  if (!w2_qs || !w2_scales || !markov_x || !approx_logits || !scratch_array ||
      vocab == 0 || desc.count == 0 || desc.count > DS41_V41_MARKOV_MAX_BATCH)
    return 1;
  auto* sa = static_cast<unsigned char*>(scratch_array);
  for (uint32_t q0 = 0; q0 < desc.count; q0 += 4) {
    ds41_v41_markov_screen_batch sub{};
    sub.count = desc.count - q0 < 4 ? desc.count - q0 : 4;
    for (uint32_t j = 0; j < sub.count; ++j)
      sub.logit_row[j] = desc.logit_row[q0 + j];
    markov_q4_screen_batch_kernel<4><<<kMarkovQ4Blocks, 256>>>(
        w2_qs, w2_scales, markov_x + (uint64_t)q0 * 256, approx_logits, vocab,
        sub, sa + (uint64_t)q0 * DS41_V41_MARKOV_RERANK_SCRATCH_BYTES);
  }
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess)
    return 0;
  fprintf(stderr, "ds41: markov q4 screen batch launch failed: %s\n",
          hipGetErrorString(err));
  return 1;
}

extern "C" int ds41_v41_markov_q4_rerank(
    const uint32_t* w2_qs, const uint16_t* w2_scales, const float* markov_x,
    const float* approx_logits, int exact_type, const void* exact_w,
    const float* head_x, uint32_t vocab, uint32_t k, int selection,
    const uint64_t* draw, float temperature, void* scratch,
    ds41_v41_proposal* proposal, int32_t* tokens, uint32_t token_index) {
  if (!w2_qs || !w2_scales || !markov_x || !approx_logits || !scratch ||
      !tokens || vocab == 0)
    return 1;
  auto* sc = static_cast<MarkovRerankScratch*>(scratch);
  markov_q4_screen_kernel<<<kMarkovQ4Blocks, 256>>>(w2_qs, w2_scales, markov_x,
                                                    approx_logits, vocab, sc);
  return ds41_v41_markov_q4_finish(exact_type, exact_w, head_x, k, selection,
                                   draw, temperature, scratch, proposal, tokens,
                                   token_index);
}
