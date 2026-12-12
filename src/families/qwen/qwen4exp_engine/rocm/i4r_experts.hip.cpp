#include "src/families/qwen/qwen4exp_engine/rocm/i4r_experts.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <array>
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

namespace gufo::models::qwen4exp::rocm {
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
  // Verify batches: the inputs of up to kBatch member tokens are staged
  // together, then each member's dot runs as before (same arithmetic).
  constexpr int kBatch = NB <= 8 ? 8 : 2;
  __shared__ __attribute__((aligned(16))) _Float16 xs[kBatch][NB * 128];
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
  for (int m0 = 0; m0 < n_mem; m0 += kBatch) {
    const int nb = min(kBatch, n_mem - m0);
    if (m0 > 0)
      __syncthreads();
    for (int k = 0; k < nb; ++k) {
      const float* din = a.gate_part + std::size_t(members[m0 + k]) * NB * 128;
      for (int i = tid; i < NB * 128; i += kThreads)
        Stage(xs[k], i, din[i]);
    }
    __syncthreads();
#pragma unroll 1
    for (int k = 0; k < nb; ++k) {
      // Unpack the codes per member, not once for all of them.
#pragma unroll
      for (int b = 0; b < NB; ++b)
        asm volatile("" : "+v"(c[b]));
      const float acc = RowDot<NB>(c, w.scales, xs[k], q);
      if (q == 0)
        a.down_part[std::size_t(members[m0 + k]) * a.hidden + row] = acc;
    }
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

// Prompt passes: the slots are grouped by expert on the device, and each
// tile of an expert's slots (64 tokens, 128 from 4,096-token passes) is a
// work item. A workgroup takes one item and 256 rows of the expert's matrix
// (for gate and up, 128 gate rows and the matching 128 up rows, so it also
// finishes them), decodes the codes to f16 in registers and multiplies on
// the matrix cores. Down writes each slot's output; CombineKernel then
// combines every token.
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));

constexpr int kTileRows = 256;
constexpr std::uint32_t kWideTileTokens = 4096;  // passes that take 128

// A work item of kTok tokens. Inputs are staged kStage values at a time,
// double-buffered (half a block for 128-token items).
template<int kTok>
struct Tile {
  static constexpr int kGroups = kTok / 16;
  static constexpr int kStage = kTok == 64 ? 128 : 64;
  static constexpr int kStages = 128 / kStage;       // a block
  static constexpr int kPerToken = kThreads / kTok;  // staging threads
  struct Lds {
    _Float16 b[2][kTok][kStage + 8];
  };
};

// Sixteen f16 weights of one row: the low nibbles of a 16-byte quarter
// (values 16q..) or the high ones (64 + 16q..), times the block scale.
__device__ __forceinline__ v16h DecodeK16(u32x4 c, bool high, half2_t scale) {
  const half2_t bias = AsHalf2(0x64086408u);
  v16h f;
  half2_t* h = reinterpret_cast<half2_t*>(&f);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const std::uint32_t t = (high ? (c[k] >> 4) : c[k]) & 0x0F0F0F0Fu;
    h[2 * k] =
        (AsHalf2(__builtin_amdgcn_perm(0x64646464u, t, 0x04010400u)) - bias) *
        scale;
    h[2 * k + 1] =
        (AsHalf2(__builtin_amdgcn_perm(0x64646464u, t, 0x04030402u)) - bias) *
        scale;
  }
  return f;
}

// acc += a * b (wave32 16x16x16, f16 in, f32 accumulate). Written as
// assembly: through the builtin, gfx1151's 16-bit lowering rebuilt the
// decoded operand before every instruction.
__device__ __forceinline__ void WmmaF16(v8f& acc, const v16h& a,
                                        const v16h& b) {
  using u32x8 = __attribute__((__vector_size__(32))) std::uint32_t;
  asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
      : "+v"(acc)
      : "v"(__builtin_bit_cast(u32x8, a)), "v"(__builtin_bit_cast(u32x8, b)));
}

// The two row tiles of a wave: codes and scale of block b.
struct Rows {
  const std::uint8_t* codes[2];
  const __half* scales[2];
  __device__ void Load(int b, u32x4 (&c)[2][4], half2_t (&s)[2]) const {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        c[i][q] = *reinterpret_cast<const u32x4*>(codes[i] + b * 64 + q * 16);
      const _Float16 v = __builtin_bit_cast(_Float16, scales[i][b]);
      s[i] = half2_t{v, v};
    }
  }
};

// One staged part of a 128-value block against the wave's two row tiles,
// for the item's filled 16-token groups (all of them with kFull).
template<int kTok, bool kFull>
__device__ __forceinline__ void PromptStage(const typename Tile<kTok>::Lds& s,
                                            int buf, const u32x4 (&c)[2][4],
                                            const half2_t (&sc)[2],
                                            v8f (&acc)[2][kTok / 16],
                                            int n_groups, int stage) {
  using T = Tile<kTok>;
  const int lane = threadIdx.x & (kWave - 1);
#pragma unroll
  for (int kk = 0; kk < T::kStage / 16; ++kk) {
    const bool high = T::kStages == 1 ? kk >= 4 : stage != 0;
    const v16h a0 = DecodeK16(c[0][kk & 3], high, sc[0]);
    const v16h a1 = DecodeK16(c[1][kk & 3], high, sc[1]);
#pragma unroll
    for (int j = 0; j < T::kGroups; ++j) {
      if (!kFull && j >= n_groups)
        break;
      v16h b;
      __builtin_memcpy(&b, &s.b[buf][j * 16 + (lane & 15)][kk * 16], 32);
      WmmaF16(acc[0][j], a0, b);
      WmmaF16(acc[1][j], a1, b);
    }
  }
}

// Slot grouping: counts, offsets and a scatter. The order within an expert
// varies with the atomics; no slot's result depends on it.
__global__ void GroupCountKernel(const std::int32_t* ids, int n_slots,
                                 std::int32_t* offsets) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_slots)
    atomicAdd(&offsets[ids[i] + 1], 1);
}

__global__ void GroupScanKernel(std::int32_t* offsets, std::int32_t* cursor,
                                int n_experts, int tile, int2* items,
                                std::int32_t* n_items) {
  if (threadIdx.x != 0)
    return;
  int run = 0, k = 0;
  for (int e = 0; e < n_experts; ++e) {
    cursor[e] = run;
    const int n = offsets[e + 1];
    for (int s = 0; s < n; s += tile)
      items[k++] = make_int2(e, run + s);
    run += n;
    offsets[e + 1] = run;
  }
  *n_items = k;
}

__global__ void GroupScatterKernel(const std::int32_t* ids, int n_slots,
                                   std::int32_t* cursor, std::int32_t* slots) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_slots)
    slots[atomicAdd(&cursor[ids[i]], 1)] = i;
}

// xr = Hn(su * x) per 128-value block, in f16: gate and up's input.
__global__ void RotateInputKernel(I4rExpertArgs a, int total) {
  const int w = blockIdx.x * 8 + threadIdx.x / kWave;
  if (w >= total)
    return;
  const int lane = threadIdx.x & (kWave - 1);
  const int blocks = a.hidden / 128, b = w % blocks;
  const std::size_t base = std::size_t(w) * 128;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    v[j] =
        a.x[base + lane + 32 * j] * At(a.su_experts, b * 128 + lane + 32 * j);
  Fwht128Wave(v);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    a.xr[base + lane + 32 * j] = __float2half(v[j]);
}

// The item, its first slot index and token count; false past the list.
struct Item {
  int expert, first, n_tok, n_groups;
  template<int kTok>
  __device__ bool Read(const I4rExpertArgs& a, int item) {
    if (item >= *a.group_n_items)
      return false;
    const int2 it = a.group_items[item];
    expert = it.x;
    first = it.y;
    n_tok = min(first + kTok, a.group_offsets[expert + 1]) - first;
    n_groups = __builtin_amdgcn_readfirstlane((n_tok + 15) / 16);
    return true;
  }
};

// Runs the K walk: the next stage's input (and, for 64-token items, codes)
// is fetched while this stage multiplies.
template<int NB, int kTok, bool kFull, typename X, typename Fetch, typename Put>
__device__ __forceinline__ void PromptWalk(typename Tile<kTok>::Lds& s,
                                           const Rows& rows,
                                           v8f (&acc)[2][kTok / 16],
                                           int n_groups, Fetch fetch, Put put) {
  using T = Tile<kTok>;
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < T::kGroups; ++j)
      acc[i][j] = v8f{};
  u32x4 c[2][4], cn[2][4];
  half2_t sc[2], scn[2];
  rows.Load(0, c, sc);
  X x;
  fetch(0, x);
  put(0, x);
  __syncthreads();
  constexpr int kAll = NB * T::kStages;
#pragma unroll 1
  for (int g = 0; g < kAll; ++g) {
    const bool more = g + 1 < kAll;
    const int stage = g % T::kStages;
    if (more) {
      // 128-token items hold twice the accumulators: no code prefetch.
      if constexpr (kTok == 64)
        rows.Load(g + 1, cn, scn);
      fetch(g + 1, x);
    }
    PromptStage<kTok, kFull>(s, g & 1, c, sc, acc, n_groups, stage);
    if (more) {
      put((g + 1) & 1, x);
      if constexpr (kTok == 64) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          sc[i] = scn[i];
#pragma unroll
          for (int q = 0; q < 4; ++q)
            c[i][q] = cn[i][q];
        }
      } else if (stage == T::kStages - 1) {
        rows.Load(g / T::kStages + 1, c, sc);
      }
    }
    __syncthreads();
  }
}

// grid.x = (ff / 128) * items. 128-token items write the down input in f16.
template<int NB, int kTok>
__global__ __launch_bounds__(kThreads) void GateUpPromptKernel(
    I4rExpertArgs a) {
  using T = Tile<kTok>;
  __shared__ __attribute__((aligned(16))) typename T::Lds s;
  const int tiles = a.ff / 128, tile = blockIdx.x % tiles;
  Item it;
  if (!it.Read<kTok>(a, blockIdx.x / tiles))
    return;
  const int tid = threadIdx.x, wave = tid / kWave, lane = tid & (kWave - 1);
  // Wave w: row tiles 2w, 2w + 1 of 16 rows; rows 0-127 gate, 128-255 up.
  Rows rows;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = (2 * wave + i) * 16 + (lane & 15);
    const Row<NB> w(r < 128 ? a.gate : a.up, a.n_experts, a.ff, it.expert,
                    tile * 128 + (r & 127));
    rows.codes[i] = w.codes;
    rows.scales[i] = w.scales;
  }
  const int st = tid / T::kPerToken, c0 = (tid % T::kPerToken) * 32;
  const __half* xr =
      st < it.n_tok
          ? a.xr + std::size_t(a.group_slots[it.first + st] / a.used) * NB * 128
          : nullptr;
  v8f acc[2][T::kGroups];
  PromptWalk<NB, kTok, false, std::array<u32x4, 4>>(
      s, rows, acc, it.n_groups,
      [&](int g, std::array<u32x4, 4>& v) {
#pragma unroll
        for (int q = 0; q < 4; ++q)
          v[q] = xr != nullptr ? *reinterpret_cast<const u32x4*>(
                                     xr + g * T::kStage + c0 + 8 * q)
                               : u32x4{};
      },
      [&](int buf, const std::array<u32x4, 4>& v) {
        __builtin_memcpy(&s.b[buf][st][c0], v.data(), 64);
      });
  // The partials pass through LDS 32 tokens at a time (element k of lane l
  // is row 2k + l / 16 of its row tile, token l % 16), then one wave per
  // token finishes its 128-row tile as the decode finisher does.
  constexpr int kPart = 260;
  float (*xs)[kPart] = reinterpret_cast<float (*)[kPart]>(&s.b[0][0][0]);
#pragma unroll 1
  for (int half = 0; half * 32 < it.n_tok; ++half) {
    if (half > 0)
      __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < T::kGroups; ++j) {
        if ((j >> 1) != half)
          continue;
        const int t = (j & 1) * 16 + (lane & 15);
#pragma unroll
        for (int k = 0; k < 8; ++k)
          xs[t][(2 * wave + i) * 16 + (lane >> 4) + 2 * k] = acc[i][j][k];
      }
    __syncthreads();
#pragma unroll 1
    for (int t = wave; t < min(32, it.n_tok - 32 * half);
         t += kThreads / kWave) {
      float g[4], u[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        g[j] = xs[t][lane + 32 * j];
        u[j] = xs[t][128 + lane + 32 * j];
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
      const std::size_t o =
          std::size_t(a.group_slots[it.first + 32 * half + t]) * a.ff +
          tile * 128;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if constexpr (kTok == 128)
          reinterpret_cast<_Float16*>(a.gate_part)[o + lane + 32 * j] =
              static_cast<_Float16>(g[j]);
        else
          a.gate_part[o + lane + 32 * j] = g[j];
      }
    }
  }
}

// Writes each slot's output.
template<int NB, int kTok, bool kFull>
__device__ __forceinline__ void DownPromptBody(const I4rExpertArgs& a,
                                               typename Tile<kTok>::Lds& s,
                                               const Item& it, int tile) {
  using T = Tile<kTok>;
  const int tid = threadIdx.x, wave = tid / kWave, lane = tid & (kWave - 1);
  Rows rows;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const Row<NB> w(a.down, a.n_experts, a.hidden, it.expert,
                    tile * kTileRows + (2 * wave + i) * 16 + (lane & 15));
    rows.codes[i] = w.codes;
    rows.scales[i] = w.scales;
  }
  const int st = tid / T::kPerToken, c0 = (tid % T::kPerToken) * 32;
  const std::size_t din =
      st < it.n_tok ? std::size_t(a.group_slots[it.first + st]) * NB * 128 + c0
                    : ~std::size_t{0};
  v8f acc[2][T::kGroups];
  if constexpr (kTok == 128) {
    const auto* rows16 = reinterpret_cast<const _Float16*>(a.gate_part);
    PromptWalk<NB, kTok, kFull, std::array<u32x4, 4>>(
        s, rows, acc, it.n_groups,
        [&](int g, std::array<u32x4, 4>& v) {
#pragma unroll
          for (int q = 0; q < 4; ++q)
            v[q] = din != ~std::size_t{0} ? reinterpret_cast<const u32x4*>(
                                                rows16 + din + g * T::kStage)[q]
                                          : u32x4{};
        },
        [&](int buf, const std::array<u32x4, 4>& v) {
          __builtin_memcpy(&s.b[buf][st][c0], v.data(), 64);
        });
  } else {
    PromptWalk<NB, kTok, kFull, std::array<float4, 8>>(
        s, rows, acc, it.n_groups,
        [&](int g, std::array<float4, 8>& v) {
#pragma unroll
          for (int q = 0; q < 8; ++q)
            v[q] = din != ~std::size_t{0}
                       ? reinterpret_cast<const float4*>(a.gate_part + din +
                                                         g * T::kStage)[q]
                       : float4{};
        },
        [&](int buf, const std::array<float4, 8>& v) {
          _Float16 h[32];
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            h[4 * q] = static_cast<_Float16>(v[q].x);
            h[4 * q + 1] = static_cast<_Float16>(v[q].y);
            h[4 * q + 2] = static_cast<_Float16>(v[q].z);
            h[4 * q + 3] = static_cast<_Float16>(v[q].w);
          }
          __builtin_memcpy(&s.b[buf][st][c0], h, 64);
        });
  }
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < T::kGroups; ++j) {
      const int t = j * 16 + (lane & 15);
      if (t >= it.n_tok)
        continue;
      float* p = a.down_part +
                 std::size_t(a.group_slots[it.first + t]) * a.hidden +
                 tile * kTileRows + (2 * wave + i) * 16 + (lane >> 4);
#pragma unroll
      for (int k = 0; k < 8; ++k)
        p[2 * k] = acc[i][j][k];
    }
}

// grid.x = (hidden / 256) * items.
template<int NB, int kTok>
__global__ __launch_bounds__(kThreads) void DownPromptKernel(I4rExpertArgs a) {
  __shared__ __attribute__((aligned(16))) typename Tile<kTok>::Lds s;
  const int tiles = a.hidden / kTileRows, tile = blockIdx.x % tiles;
  Item it;
  if (!it.Read<kTok>(a, blockIdx.x / tiles))
    return;
  // Full 128-token items skip the per-group checks.
  if constexpr (kTok == 128)
    if (it.n_tok == kTok)
      return DownPromptBody<NB, kTok, true>(a, s, it, tile);
  DownPromptBody<NB, kTok, false>(a, s, it, tile);
}

// One wave per (token, 128-row tile), as the decode combine.
__global__ __launch_bounds__(256) void CombineKernel(I4rExpertArgs a,
                                                     int total) {
  const int w = blockIdx.x * 8 + threadIdx.x / kWave;
  if (w < total)
    Combine(a, w / (a.hidden / 128), w % (a.hidden / 128));
}

#define GUFO_I4R_LAUNCH(kernel, blocks, grid, a, stream, ...)                  \
  switch (blocks) {                                                            \
    case 1:                                                                    \
      kernel<1 __VA_OPT__(, ) __VA_ARGS__><<<grid, kThreads, 0, stream>>>(a);  \
      break;                                                                   \
    case 2:                                                                    \
      kernel<2 __VA_OPT__(, ) __VA_ARGS__><<<grid, kThreads, 0, stream>>>(a);  \
      break;                                                                   \
    case 4:                                                                    \
      kernel<4 __VA_OPT__(, ) __VA_ARGS__><<<grid, kThreads, 0, stream>>>(a);  \
      break;                                                                   \
    case 5:                                                                    \
      kernel<5 __VA_OPT__(, ) __VA_ARGS__><<<grid, kThreads, 0, stream>>>(a);  \
      break;                                                                   \
    case 8:                                                                    \
      kernel<8 __VA_OPT__(, ) __VA_ARGS__><<<grid, kThreads, 0, stream>>>(a);  \
      break;                                                                   \
    case 16:                                                                   \
      kernel<16 __VA_OPT__(, ) __VA_ARGS__><<<grid, kThreads, 0, stream>>>(a); \
      break;                                                                   \
    case 20:                                                                   \
      kernel<20 __VA_OPT__(, ) __VA_ARGS__><<<grid, kThreads, 0, stream>>>(a); \
      break;                                                                   \
    default:                                                                   \
      return false;                                                            \
  }                                                                            \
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

// Tokens a prompt-pass item takes; 0 for the decode kernels.
int PromptTile(const I4rExpertArgs& a) {
  if (a.group_offsets == nullptr || !I4rPromptBatch(a.n_tokens, a.used) ||
      a.hidden % kTileRows != 0)
    return 0;
  return a.n_tokens >= kWideTileTokens ? 128 : 64;
}

bool I4rGateUp(const I4rExpertArgs& a, hipStream_t stream) {
  if (const int tile = PromptTile(a); tile != 0) {
    const int slots = a.n_tokens * a.used, blocks = a.n_tokens * a.hidden / 128;
    const std::uint32_t items = I4rPromptItems(slots, a.n_experts);
    if (hipMemsetAsync(a.group_offsets, 0, (a.n_experts + 1) * 4, stream) !=
        hipSuccess)
      return false;
    GroupCountKernel<<<(slots + 255) / 256, 256, 0, stream>>>(a.ids, slots,
                                                              a.group_offsets);
    GroupScanKernel<<<1, 32, 0, stream>>>(a.group_offsets, a.group_cursor,
                                          a.n_experts, tile, a.group_items,
                                          a.group_n_items);
    GroupScatterKernel<<<(slots + 255) / 256, 256, 0, stream>>>(
        a.ids, slots, a.group_cursor, a.group_slots);
    RotateInputKernel<<<(blocks + 7) / 8, 256, 0, stream>>>(a, blocks);
    if (tile == 128) {
      GUFO_I4R_LAUNCH(GateUpPromptKernel, a.hidden / 128, (a.ff / 128) * items,
                      a, stream, 128);
    }
    GUFO_I4R_LAUNCH(GateUpPromptKernel, a.hidden / 128, (a.ff / 128) * items, a,
                    stream, 64);
  }
  GUFO_I4R_LAUNCH(GateUpKernel, a.hidden / 128,
                  a.n_tokens * a.used * (a.ff / 32), a, stream);
}

bool I4rDown(const I4rExpertArgs& a, hipStream_t stream) {
  if (const int tile = PromptTile(a); tile != 0) {
    const std::uint32_t items =
        I4rPromptItems(a.n_tokens * a.used, a.n_experts);
    const auto down = [&]() -> bool {
      if (tile == 128) {
        GUFO_I4R_LAUNCH(DownPromptKernel, a.ff / 128,
                        (a.hidden / kTileRows) * items, a, stream, 128);
      }
      GUFO_I4R_LAUNCH(DownPromptKernel, a.ff / 128,
                      (a.hidden / kTileRows) * items, a, stream, 64);
    };
    if (!down())
      return false;
    const int total = a.n_tokens * (a.hidden / 128);
    CombineKernel<<<(total + 7) / 8, 256, 0, stream>>>(a, total);
    return hipGetLastError() == hipSuccess;
  }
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

}  // namespace gufo::models::qwen4exp::rocm
