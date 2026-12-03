#include "src/models/qwen38_flash_next/kernels/rocm/i4r_experts.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

// After the published i4r expert decode specification,
// https://github.com/doctorjei/i4r-expert-decode-halogen.
//
// A workgroup of 256 lanes owns 64 output rows of one expert; four lanes
// share a row, one 16-byte quarter of each 64-byte code block each. The last
// workgroup to arrive at a 128-row tile (arrival counters, reset by it)
// finishes the tile in one wave: the Hadamard rotations, SwiGLU, and for down
// the combine over the token's experts and the gated shared expert. In a
// batch of 2..32 tokens the first slot that selected an expert loads its codes
// once and applies them to every token that selected it.

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

constexpr int kThreads = 256;
constexpr int kWave = 32;
constexpr int kMaxMembers = 32;
constexpr int kMaxScanSlots = 256;

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef std::uint32_t u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ half2_t AsHalf2(std::uint32_t bits) {
  return __builtin_bit_cast(half2_t, bits);
}

__device__ __forceinline__ float Silu(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

// Orthonormal 128-point Walsh-Hadamard transform over one wave: lane l holds
// v[j] = block[l + 32 j].
__device__ __forceinline__ void Fwht128Wave(float v[4]) {
  const int lane = threadIdx.x & (kWave - 1);
#pragma unroll
  for (int s = 1; s < kWave; s <<= 1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float p = __shfl_xor(v[j], s, kWave);
      v[j] = (lane & s) ? (p - v[j]) : (v[j] + p);
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  const float a = v[0] + v[1], b = v[0] - v[1];
  const float c = v[2] + v[3], d = v[2] - v[3];
  v[0] = (a + c) * kInvSqrt128;
  v[2] = (a - c) * kInvSqrt128;
  v[1] = (b + d) * kInvSqrt128;
  v[3] = (b - d) * kInvSqrt128;
}

__device__ __forceinline__ float At(const __half* v, int i) {
  return __half2float(v[i]);
}

// Input value v goes to LDS at [x0, x2, x1, x3] within its group of four, so
// each code pair of a word meets one aligned half2.
__device__ __forceinline__ void Stage(_Float16* xs, int v, float x) {
  const int i = v & 3;
  xs[(v & ~3) | ((i & 1) << 1) | (i >> 1)] = static_cast<_Float16>(x);
}

// Dot of quarter q of a code block (values 16q.. and 64 + 16q..) with the
// block's staged input. A nibble or'ed into 0x6400 is the f16 1024 + code.
__device__ __forceinline__ float DotQuarter(u32x4 codes, const _Float16* xs,
                                            int q) {
  const half2_t bias = AsHalf2(0x64086408u);  // 1032 = 1024 + 8
  const half2_t* lo = reinterpret_cast<const half2_t*>(xs + 16 * q);
  const half2_t* hi = reinterpret_cast<const half2_t*>(xs + 64 + 16 * q);
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const std::uint32_t w = codes[k];
    const auto code = [&](int shift) {
      return AsHalf2(((w >> shift) & 0x000F000Fu) | 0x64006400u) - bias;
    };
    acc = __builtin_amdgcn_fdot2(code(0), lo[2 * k], acc, false);
    acc = __builtin_amdgcn_fdot2(code(8), lo[2 * k + 1], acc, false);
    acc = __builtin_amdgcn_fdot2(code(4), hi[2 * k], acc, false);
    acc = __builtin_amdgcn_fdot2(code(12), hi[2 * k + 1], acc, false);
  }
  return acc;
}

// True, uniformly, in the last workgroup to arrive; it resets the counter.
__device__ __forceinline__ bool LastArrival(unsigned* counter,
                                            unsigned expected) {
  __shared__ unsigned last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    last = atomicAdd(counter, 1u) == expected - 1u;
    if (last)
      atomicExch(counter, 0u);
  }
  __syncthreads();
  const bool is_last = last != 0u;
  if (is_last)
    __threadfence();
  return is_last;
}

// A partial another workgroup wrote.
__device__ __forceinline__ float LoadPartial(const float* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// The slots of the batch that selected this slot's expert, in slot order and
// starting with this slot; 0 when an earlier slot owns the expert. Without
// sharing (one token, or more than 32) every slot owns itself.
__device__ __forceinline__ int ExpertMembers(const std::int32_t* ids, int slot,
                                             int n_slots, int n_tokens,
                                             int* members) {
  __shared__ int count;
  __shared__ int wave_count[kThreads / kWave];
  if (n_tokens == 1 || n_tokens > kMaxMembers || n_slots > kMaxScanSlots) {
    if (threadIdx.x == 0)
      members[0] = slot;
    __syncthreads();
    return 1;
  }
  const int j = static_cast<int>(threadIdx.x);
  const bool match = j < n_slots && ids[j] == ids[slot];
  if (__syncthreads_or(match && j < slot))
    return 0;
  const unsigned long long ballot = __ballot(match);
  const int lane = j & (kWave - 1), wave = j / kWave;
  if (lane == 0)
    wave_count[wave] = __popcll(ballot);
  __syncthreads();
  int offset = 0;
  for (int w = 0; w < wave; ++w)
    offset += wave_count[w];
  if (match)
    members[offset + __popcll(ballot & ((1ull << lane) - 1ull))] = j;
  if (j == 0) {
    int total = 0;
    for (int w = 0; w < kThreads / kWave; ++w)
      total += wave_count[w];
    count = total;
  }
  __syncthreads();
  return count;
}

// Codes then scales of row `row` of expert `expert` in a repacked tensor.
template<int NB>
struct Row {
  const std::uint8_t* codes;
  const __half* scales;
  __device__ Row(const std::uint8_t* base, std::uint32_t n_experts,
                 std::uint32_t rows, int expert, int row) {
    const std::size_t r = static_cast<std::size_t>(expert) * rows + row;
    codes = base + r * NB * 64;
    scales = reinterpret_cast<const __half*>(base + std::size_t{n_experts} *
                                                        rows * NB * 64) +
             r * NB;
  }
};

// Dot of this lane's quarters of a row with the staged input, summed over
// the four lanes of the row.
template<int NB>
__device__ __forceinline__ float RowDot(const u32x4 (&c)[NB], const __half* s,
                                        const _Float16* xs, int q) {
  float acc = 0.0f;
#pragma unroll
  for (int b = 0; b < NB; ++b)
    acc = fmaf(DotQuarter(c[b], xs + b * 128, q), __half2float(s[b]), acc);
  acc += __shfl_xor(acc, 1, kWave);
  return acc + __shfl_xor(acc, 2, kWave);
}

// grid.x = slots * (ff / 128) * 4: per slot and 128-row tile, gate and up
// (bit 1) times the two 64-row halves (bit 0).
template<int NB>
__global__ __launch_bounds__(kThreads) void GateUpKernel(I4rExpertArgs a) {
  __shared__ __attribute__((aligned(16))) _Float16 xs[NB * 128];
  __shared__ int members[kMaxMembers];
  const int tiles = a.ff / 128;
  const int slot = blockIdx.x / (tiles * 4);
  const int r = blockIdx.x % (tiles * 4);
  const int tile = r >> 2, up = (r >> 1) & 1, half = r & 1;
  const int n_mem =
      ExpertMembers(a.ids, slot, a.n_tokens * a.used, a.n_tokens, members);
  if (n_mem == 0)
    return;
  const int tid = threadIdx.x, q = tid & 3;
  const int wave = tid / kWave, lane = tid & (kWave - 1);
  const int row = tile * 128 + half * 64 + (tid >> 2);
  const Row<NB> w(up ? a.up : a.gate, a.n_experts, a.ff, a.ids[slot], row);
  u32x4 c[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b)
    c[b] = __builtin_nontemporal_load(
        reinterpret_cast<const u32x4*>(w.codes + b * 64 + q * 16));
#pragma unroll 1
  for (int m = 0; m < n_mem; ++m) {
    const int ms = members[m];
    if (m > 0)
      __syncthreads();
    // Unpack the codes per member, not once for all of them.
#pragma unroll
    for (int b = 0; b < NB; ++b)
      asm volatile("" : "+v"(c[b]));
    const float* x = a.x + static_cast<std::size_t>(ms / a.used) * NB * 128;
    for (int b = wave; b < NB; b += kThreads / kWave) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = b * 128 + lane + 32 * j;
        v[j] = x[i] * At(a.su_experts, i);
      }
      Fwht128Wave(v);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        Stage(xs, b * 128 + lane + 32 * j, v[j]);
    }
    __syncthreads();
    const float acc = RowDot<NB>(c, w.scales, xs, q);
    if (q == 0)
      (up ? a.up_part : a.gate_part)[std::size_t(ms) * a.ff + row] = acc;
  }
  if (!LastArrival(a.up_counters + slot * tiles + tile, 4u) || tid >= kWave)
    return;
  // Down input: Hn(su_down * silu(sv_gate * Hn(g)) * sv_up * Hn(u)).
#pragma unroll 1
  for (int m = 0; m < n_mem; ++m) {
    float* gp = a.gate_part + std::size_t(members[m]) * a.ff + tile * 128;
    const float* upp = a.up_part + std::size_t(members[m]) * a.ff + tile * 128;
    float g[4], u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      g[j] = LoadPartial(gp + lane + 32 * j);
      u[j] = LoadPartial(upp + lane + 32 * j);
    }
    Fwht128Wave(g);
    Fwht128Wave(u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = tile * 128 + lane + 32 * j;
      g[j] = Silu(g[j] * At(a.sv_gate, i)) * u[j] * At(a.sv_up, i) *
             At(a.su_down, i);
    }
    Fwht128Wave(g);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      gp[lane + 32 * j] = g[j];
  }
}

// out = sv_down * Hn(sum of the token's weighted slot outputs) plus the gated
// shared expert, for one 128-row tile.
__device__ __forceinline__ void Combine(const I4rExpertArgs& a, int token,
                                        int tile) {
  const int lane = threadIdx.x & (kWave - 1);
  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (std::uint32_t e = 0; e < a.used; ++e) {
    const std::size_t sl = std::size_t(token) * a.used + e;
    const float* p = a.down_part + sl * a.hidden + tile * 128;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      sum[j] = fmaf(a.weights[sl], LoadPartial(p + lane + 32 * j), sum[j]);
  }
  Fwht128Wave(sum);
  const float gate =
      Sigmoid(a.shared_gate[std::size_t(token) * a.shared_gate_stride]);
  const std::size_t base = std::size_t(token) * a.hidden + tile * 128;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = lane + 32 * j;
    a.out[base + i] = fmaf(gate, a.shared_out[base + i],
                           sum[j] * At(a.sv_down, tile * 128 + i));
  }
}

// grid.x = n_tokens * (hidden / 128) * used * 2: per token and 128-row tile,
// its slots times the two 64-row halves.
template<int NB>
__global__ __launch_bounds__(kThreads) void DownKernel(I4rExpertArgs a) {
  __shared__ __attribute__((aligned(16))) _Float16 xs[NB * 128];
  __shared__ int members[kMaxMembers];
  const int tiles = a.hidden / 128;
  const int per_tile = a.used * 2;
  const int token = blockIdx.x / (tiles * per_tile);
  const int r = blockIdx.x % (tiles * per_tile);
  const int tile = r / per_tile, half = r & 1;
  const int slot = token * a.used + (r % per_tile) / 2;
  const int n_mem =
      ExpertMembers(a.ids, slot, a.n_tokens * a.used, a.n_tokens, members);
  if (n_mem == 0)
    return;
  const int tid = threadIdx.x, q = tid & 3;
  const int row = tile * 128 + half * 64 + (tid >> 2);
  const Row<NB> w(a.down, a.n_experts, a.hidden, a.ids[slot], row);
  u32x4 c[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b)
    c[b] = __builtin_nontemporal_load(
        reinterpret_cast<const u32x4*>(w.codes + b * 64 + q * 16));
#pragma unroll 1
  for (int m = 0; m < n_mem; ++m) {
    const int ms = members[m];
    if (m > 0)
      __syncthreads();
#pragma unroll
    for (int b = 0; b < NB; ++b)
      asm volatile("" : "+v"(c[b]));
    const float* din = a.gate_part + std::size_t(ms) * NB * 128;
    for (int i = tid; i < NB * 128; i += kThreads)
      Stage(xs, i, din[i]);
    __syncthreads();
    const float acc = RowDot<NB>(c, w.scales, xs, q);
    if (q == 0)
      a.down_part[std::size_t(ms) * a.hidden + row] = acc;
  }
  // One arrival per member token's tile; the last to arrive combines it.
#pragma unroll 1
  for (int m = 0; m < n_mem; ++m) {
    const int mt = members[m] / a.used;
    if (LastArrival(a.down_counters + mt * tiles + tile, per_tile) &&
        tid < kWave)
      Combine(a, mt, tile);
  }
}

__global__ void RepackKernel(const std::uint8_t* __restrict__ src,
                             std::uint8_t* __restrict__ dst,
                             std::size_t n_blocks) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_blocks)
    return;
  for (int k = 0; k < 64; ++k)
    dst[i * 64 + k] = src[i * 66 + k];
  dst[n_blocks * 64 + i * 2] = src[i * 66 + 64];
  dst[n_blocks * 64 + i * 2 + 1] = src[i * 66 + 65];
}

#define GUFO_I4R_LAUNCH(kernel, blocks, grid, a, stream) \
  switch (blocks) {                                      \
    case 1:                                              \
      kernel<1><<<grid, kThreads, 0, stream>>>(a);       \
      break;                                             \
    case 2:                                              \
      kernel<2><<<grid, kThreads, 0, stream>>>(a);       \
      break;                                             \
    case 4:                                              \
      kernel<4><<<grid, kThreads, 0, stream>>>(a);       \
      break;                                             \
    case 5:                                              \
      kernel<5><<<grid, kThreads, 0, stream>>>(a);       \
      break;                                             \
    case 8:                                              \
      kernel<8><<<grid, kThreads, 0, stream>>>(a);       \
      break;                                             \
    case 16:                                             \
      kernel<16><<<grid, kThreads, 0, stream>>>(a);      \
      break;                                             \
    case 20:                                             \
      kernel<20><<<grid, kThreads, 0, stream>>>(a);      \
      break;                                             \
    default:                                             \
      return false;                                      \
  }                                                      \
  return hipGetLastError() == hipSuccess

bool Built(std::uint32_t width) {
  switch (width / 128) {
    case 1:
    case 2:
    case 4:
    case 5:
    case 8:
    case 16:
    case 20:
      return width % 128 == 0;
    default:
      return false;
  }
}

}  // namespace

bool I4rExpertsSupported(std::uint32_t hidden, std::uint32_t ff) {
  return Built(hidden) && Built(ff);
}

bool I4rGateUp(const I4rExpertArgs& a, hipStream_t stream) {
  GUFO_I4R_LAUNCH(GateUpKernel, a.hidden / 128,
                  a.n_tokens * a.used * (a.ff / 32), a, stream);
}

bool I4rDown(const I4rExpertArgs& a, hipStream_t stream) {
  GUFO_I4R_LAUNCH(DownKernel, a.ff / 128,
                  a.n_tokens * (a.hidden / 128) * a.used * 2, a, stream);
}

bool I4rRepack(const void* src, void* dst, std::size_t n_blocks,
               hipStream_t stream) {
  if (n_blocks == 0)
    return true;
  RepackKernel<<<(n_blocks + 255) / 256, 256, 0, stream>>>(
      static_cast<const std::uint8_t*>(src), static_cast<std::uint8_t*>(dst),
      n_blocks);
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::qwen38_flash_next::rocm
