// The routed Q8_0 experts of one to eight token rows, gate, up and down
// projection, in one launch: the outputs of mul_mat_vec_moe_gated and
// mul_mat_vec_moe_dispatch bit for bit.
//
// Persistent waves replace the kernels' 64- and 32-thread blocks. A wave
// always has its next 4.3 KB of weights loading while it multiplies the last
// ones, and nothing else waits in the memory queue: the launch reads DRAM at
// the rate of a plain copy. Each block projects whole groups of 32 gate/up
// rows, so SwiGLU and the down input's quantization stay in LDS; the down
// rows follow in the same waves, expert by expert, long after most experts'
// inputs are complete. Rows that share an expert read its weights once.
#include "qwen4exp_mmq_prelude.h"
namespace qwen4exp_mmq {
#include "mmvq.hpp"
#include "vecdotq.hpp"

namespace {

constexpr int kSlots = kMoeFusedQ8Slots;
constexpr int kHidden = kMoeFusedQ8Hidden;
constexpr int kExpertFf = kMoeFusedQ8Ff;
constexpr int kThreads = 256;
constexpr int kWaves = kThreads / 32;
/// More blocks only queue more loads ahead of each other (128 waves: 118.3 us
/// for the 26.7 MB of eight experts, 256: 121.1, 512: 124.0; a copy: 115.1),
/// until the products of five rows take longer than their weights' loads
/// (eight rows: 635 us with 128 waves, 619 with 192, 622 with 256).
constexpr int Blocks(int tokens) {
  return tokens <= 4 ? 16 : 24;
}
/// Gate/up rows come in groups of one Q8_1 block of the down input.
constexpr int kGroupRows = QK8_1;
constexpr int kExpertGroups = kExpertFf / kGroupRows;
constexpr int kWaveRows = kGroupRows / kWaves;  // per wave and group
/// A down unit is eight rows of one expert: the bytes of a gate/up row pair.
constexpr int kUnitRows = 8;
constexpr int kExpertUnits = kHidden / kUnitRows;
static_assert(kSlots * kExpertUnits >= 2 * Blocks(kMoeFusedQ8Rows) * kWaves);
static_assert(kSlots == 8);  // a token's slots are a byte of Experts::slots

struct State {
  uint32_t done[kMoeFusedQ8Rows * kSlots];  ///< rows' groups quantized
  uint32_t claims;                          ///< down units; wraps to zero
  uint32_t exited;
  uint32_t taken;  ///< gate/up row pairs and down units, of kPairs per slot
};
constexpr int kPairs = kExpertFf + kExpertUnits;
static_assert(sizeof(State) <= kMoeFusedQ8State);

/// A lane's share of a wave's weights: eight codes and the scale of every
/// eighth block in two runs of eight.
constexpr int kRun = kHidden / QK8_0 / 8;
struct Weights {
  int lo[2 * kRun];
  int hi[2 * kRun];
  half d[2 * kRun];

  /// Nothing reads these weights again in this step: nontemporal loads leave
  /// the 32 MiB cache to the weights read ahead for the next launches.
  __device__ __forceinline__ void Load(const block_q8_0* a, const block_q8_0* b,
                                       int lane) {
    using Codes = int __attribute__((ext_vector_type(2), aligned(2)));
#pragma unroll
    for (int j = 0; j < 2 * kRun; ++j) {
      const block_q8_0* w = (j < kRun ? a : b) + lane / 4 + 8 * (j % kRun);
      const Codes v = __builtin_nontemporal_load(
          reinterpret_cast<const Codes*>(w->qs + lane % 4 * 8));
      lo[j] = v[0];
      hi[j] = v[1];
      const uint16_t scale =
          __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(&w->d));
      __builtin_memcpy(&d[j], &scale, sizeof(scale));
    }
  }

  /// sum + the j-th product: fma(scale * dot, input scale, sum), the order
  /// fast-math gives vec_dot_q8_0_q8_1 in the separate kernels. Left to
  /// fast-math here, it follows from unrelated code and changes last bits.
  __device__ __forceinline__ float Add(float sum, int j, const int (&x)[2],
                                       float dx) const {
#pragma clang fp reassociate(off) contract(off)
    int dot = __builtin_amdgcn_sudot4(true, lo[j], true, x[0], 0, false);
    dot = __builtin_amdgcn_sudot4(true, hi[j], true, x[1], dot, false);
    const float scaled = __half2float(d[j]) * static_cast<float>(dot);
    sum = __builtin_fmaf(scaled, dx, sum);
    asm volatile("" : "+v"(sum));
    return sum;
  }
};

/// A pass's distinct experts in slot order, and for each one the slots it
/// fills: at most one per token. A negative id (no expert) and a token's
/// second use of an expert get an entry of their own.
template<int kTokens>
struct Experts {
  static constexpr int kParts = (kTokens * kSlots + 31) / 32;
  int id[kParts];  // entry e is lane e % 32 of part e / 32
  int low[kParts];
  int high[kParts];
  int count{0};

  __device__ __forceinline__ static uint32_t Lane(const int (&v)[kParts],
                                                  int e) {
    const uint32_t first = __builtin_amdgcn_readlane(v[0], e);
    if constexpr (kParts == 1)
      return first;
    else
      return e < 32 ? first : __builtin_amdgcn_readlane(v[1], e - 32);
  }
  __device__ __forceinline__ static void Put(int (&v)[kParts], int e, int lane,
                                             uint32_t value) {
#pragma unroll
    for (int p = 0; p < kParts; ++p)
      v[p] = lane + 32 * p == e ? static_cast<int>(value) : v[p];
  }

  __device__ __forceinline__ Experts(const int32_t* ids, int lane) {
    int route[kParts];
#pragma unroll
    for (int p = 0; p < kParts; ++p) {
      const int slot = 32 * p + lane;
      route[p] = slot < kTokens * kSlots ? ids[slot] : INT32_MIN;
      id[p] = low[p] = high[p] = 0;
    }
#pragma unroll 1
    for (int s = 0; s < kTokens * kSlots; ++s) {
      const int expert = static_cast<int>(Lane(route, s));
      const uint64_t self = uint64_t{1} << s;
      uint64_t same = self;
      if (expert >= 0) {
        same = static_cast<uint32_t>(__ballot(route[0] == expert));
        if constexpr (kParts > 1)
          same |= uint64_t{static_cast<uint32_t>(
                      __ballot(route[kParts - 1] == expert))}
                  << 32;
        // Each byte's (token's) lowest bit.
        constexpr uint64_t kOnes = 0x0101010101010101ULL;
        same &= ((~same & 0x7f * kOnes) + kOnes) ^ (~same & 0x80 * kOnes);
        if (!(same & self))
          same = self;
        else if (same & (self - 1))
          continue;  // an earlier slot's entry
      }
      Put(id, count, lane, expert);
      Put(low, count, lane, static_cast<uint32_t>(same));
      if constexpr (kParts > 1)
        Put(high, count, lane, static_cast<uint32_t>(same >> 32));
      ++count;
    }
  }

  __device__ __forceinline__ int Id(int e) const {
    return static_cast<int>(Lane(id, e));
  }
  /// Entries without an expert read expert 0. Their SwiGLU rows are stored as
  /// zeros, and so is what the down projection makes of them.
  __device__ __forceinline__ size_t Read(int e) const {
    return static_cast<size_t>(max(Id(e), 0));
  }
  __device__ __forceinline__ uint64_t Slots(int e) const {
    uint64_t slots = Lane(low, e);
    if constexpr (kParts > 1)
      slots |= uint64_t{Lane(high, e)} << 32;
    return slots;
  }
};

/// Token t's slot among an expert's, or -1.
__device__ __forceinline__ int SlotOf(uint64_t slots, int t) {
  const uint32_t own = static_cast<uint32_t>(slots >> (t * kSlots)) & 0xffU;
  return own == 0 ? -1 : t * kSlots + __builtin_ctz(own);
}

template<int kTokens>
__launch_bounds__(kThreads) __global__
    void mul_mat_vec_moe_fused_q8(const block_q8_0* __restrict__ gate,
                                 const block_q8_0* __restrict__ up,
                                 const block_q8_0* __restrict__ down,
                                 const block_q8_1* __restrict__ input,
                                 const int32_t* __restrict__ ids,
                                 float* __restrict__ gate_out,
                                 float* __restrict__ down_out,
                                 block_q8_1* __restrict__ y, State* st) {
  constexpr int kBlocks = Blocks(kTokens);
  constexpr int kLaunchWaves = kBlocks * kWaves;
  constexpr int kInputBlocks = kHidden / QK8_1;
  __shared__ block_q8_1 x[kTokens * kInputBlocks];
  // SwiGLU of the block's group; the next group's rows take the other half
  // while some waves still quantize these.
  __shared__ float glu[2][kTokens][kGroupRows];
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int wave = tid / 32;
  const int block = blockIdx.x;

  const Experts<kTokens> experts(ids, lane);
  const int groups = experts.count * kExpertGroups;
  const int units = experts.count * kExpertUnits;

  // Slots that share an expert read nothing: their part is done.
  if (block == 0 && tid == 0 && experts.count < kTokens * kSlots)
    __hip_atomic_fetch_add(&st->taken,
                           (kTokens * kSlots - experts.count) * kPairs,
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  Weights w;
  const auto group_of = [&](int n) { return block + n / kWaveRows * kBlocks; };
  // The wave's n-th gate/up row.
  const auto load_gate = [&](int n) {
    const int group = group_of(n);
    const int row = group % kExpertGroups * kGroupRows + wave * kWaveRows +
                    n % kWaveRows;
    const size_t at = (experts.Read(group / kExpertGroups) * kExpertFf + row) *
                      (kHidden / QK8_0);
    w.Load(gate + at, up + at, lane);
  };
  load_gate(0);
#pragma unroll
  for (int i = tid; i < kTokens * kInputBlocks; i += kThreads)
    x[i] = input[i];
  __syncthreads();

  // Down units: a wave owns two from the start and claims each further one.
  int unit = block * kWaves + wave;
  int after = unit + kLaunchWaves;
  uint32_t claimed = 0;
  const auto claim = [&] {
    if (lane == 0) {
      claimed = atomicInc(&st->claims, units - kLaunchWaves - 1);
      __hip_atomic_fetch_add(&st->taken, 1u, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT);
    }
  };
  // The finished groups of a unit's expert, requested one unit ahead.
  uint32_t ready = 0;
  const auto ask = [&](int u) {
    if (lane == 0)
      ready = __hip_atomic_load(&st->done[u / kExpertUnits], __ATOMIC_RELAXED,
                                __HIP_MEMORY_SCOPE_AGENT);
  };
  int yc[kTokens][2][2];
  float yd[kTokens][2];
  uint64_t users = 0;
  const auto load_down = [&](int u) {
    const int e = u / kExpertUnits;
    users = experts.Slots(e);
    const uint32_t complete = __builtin_popcountll(users) * kExpertGroups;
    while (__builtin_amdgcn_readfirstlane(ready) < complete) {
      __builtin_amdgcn_s_sleep(4);
      ask(u);
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      const int slot = SlotOf(users, t);
      if (slot < 0)
        continue;
      const block_q8_1* yb = y + slot * kExpertGroups + lane / 4;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        __builtin_memcpy(yc[t][j], yb[8 * j].qs + lane % 4 * 8,
                         sizeof(yc[t][j]));
        yd[t][j] = __low2float(yb[8 * j].ds);
      }
    }
    const size_t at =
        (experts.Read(e) * kHidden + u % kExpertUnits * kUnitRows) *
        (kExpertFf / QK8_0);
    w.Load(down + at, down + at + kUnitRows / 2 * (kExpertFf / QK8_0), lane);
  };

  const int gate_rows = (groups - block + kBlocks - 1) / kBlocks * kWaveRows;
#pragma unroll 1
  for (int n = 0; n < gate_rows; ++n) {
    const int group = group_of(n);
    const uint64_t slots = experts.Slots(group / kExpertGroups);
    float gate_sum[kTokens];
    float up_sum[kTokens];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      if (SlotOf(slots, t) < 0)
        continue;
      gate_sum[t] = up_sum[t] = 0.0f;
#pragma unroll
      for (int j = 0; j < kRun; ++j) {
        const block_q8_1& b = x[t * kInputBlocks + lane / 4 + 8 * j];
        int codes[2];
        __builtin_memcpy(codes, b.qs + lane % 4 * 8, sizeof(codes));
        const float dx = __low2float(b.ds);
        gate_sum[t] = w.Add(gate_sum[t], j, codes, dx);
        up_sum[t] = w.Add(up_sum[t], j + kRun, codes, dx);
      }
    }
    if (n == gate_rows - 2)
      ask(unit);
    if (n < gate_rows - 1) {
      load_gate(n + 1);
    } else {
      load_down(unit);
      ask(after);
      claim();
    }
    const bool used = experts.Id(group / kExpertGroups) >= 0;
    const int half = n / kWaveRows % 2;
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      if (SlotOf(slots, t) < 0)
        continue;
      const float gs = warp_reduce_sum<32>(gate_sum[t]);
      const float us = warp_reduce_sum<32>(up_sum[t]);
      if (lane == 0) {
        const float g = isfinite(gs) ? gs : 0.0f;
        const float u = isfinite(us) ? us : 0.0f;
        glu[half][t][wave * kWaveRows + n % kWaveRows] =
            used ? (g * (1.0f / (1.0f + __expf(-g)))) * u : 0.0f;
      }
    }
    if (n % kWaveRows != kWaveRows - 1)
      continue;
    __syncthreads();
    if (tid == 0)
      __hip_atomic_fetch_add(&st->taken, uint32_t{kGroupRows},
                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    // Each token's rows go to a wave of their own.
    const int t = (wave + kWaves - group % kWaves) % kWaves;
    const int slot = t < kTokens ? SlotOf(slots, t) : -1;
    if (slot < 0)
      continue;
    // quantize_q8_1_by_expert's arithmetic on the group's values.
    const int at = slot * kExpertGroups + group % kExpertGroups;
    const float v = glu[half][t][lane];
    gate_out[at * kGroupRows + lane] = v;
    const float amax = warp_reduce_max<32>(fabsf(v));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
    const int sum = warp_reduce_sum<32>(static_cast<int>(q));
    y[at].qs[lane] = q;
    if (lane == 0)
      y[at].ds = make_half2(d, d * sum);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    if (lane == 0)
      __hip_atomic_fetch_add(&st->done[group / kExpertGroups], 1u,
                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }

#pragma unroll 1
  while (true) {
    float sum[kTokens][kUnitRows];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      if (SlotOf(users, t) < 0)
        continue;
#pragma unroll
      for (int r = 0; r < kUnitRows; ++r) {
        sum[t][r] = w.Add(0.0f, 2 * r, yc[t][0], yd[t][0]);
        sum[t][r] = w.Add(sum[t][r], 2 * r + 1, yc[t][1], yd[t][1]);
      }
    }
    const int row = unit % kExpertUnits * kUnitRows;
    const uint64_t slots = users;
    const bool more = after < units;
    if (more) {
      load_down(after);
      unit = after;
      after = 2 * kLaunchWaves + __builtin_amdgcn_readfirstlane(claimed);
      if (after < units) {
        ask(after);
        claim();
      }
    }
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      const int slot = SlotOf(slots, t);
      if (slot < 0)
        continue;
#pragma unroll
      for (int r = 0; r < kUnitRows; ++r) {
        const float v = warp_reduce_sum<32>(sum[t][r]);
        if (lane == 0)
          down_out[slot * kHidden + row + r] = isfinite(v) ? v : 0.0f;
      }
    }
    if (!more)
      break;
  }
  if (lane == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == kLaunchWaves - 1) {
    for (int e = 0; e < experts.count; ++e)
      __hip_atomic_store(&st->done[e], 0u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&st->taken, 0u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&st->exited, 0u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
  }
}

template<int kTokens>
void Launch(const void* gate, const void* up, const void* down,
            const block_q8_1* input, const int32_t* ids, float* gate_out,
            float* down_out, block_q8_1* y, uint32_t* counters,
            hipStream_t stream) {
  hipLaunchKernelGGL(mul_mat_vec_moe_fused_q8<kTokens>, dim3(Blocks(kTokens)),
                     dim3(kThreads), 0, stream,
                     static_cast<const block_q8_0*>(gate),
                     static_cast<const block_q8_0*>(up),
                     static_cast<const block_q8_0*>(down), input, ids, gate_out,
                     down_out, y, reinterpret_cast<State*>(counters));
}

}  // namespace

const uint32_t* moe_fused_q8_taken(const uint32_t* counters, int tokens,
                                  uint32_t* total) {
  *total = tokens * kSlots * kPairs;
  return &reinterpret_cast<const State*>(counters)->taken;
}

void mul_mat_vec_moe_fused_q8_dispatch(const void* gate, const void* up,
                                      const void* down,
                                      const block_q8_1* input,
                                      const int32_t* ids, float* gate_out,
                                      float* down_out, block_q8_1* y,
                                      uint32_t* counters, int tokens,
                                      hipStream_t stream) {
  switch (tokens) {
#define MOE_FUSED_Q8(T)                                                     \
  case T:                                                                  \
    return Launch<T>(gate, up, down, input, ids, gate_out, down_out, y,    \
                     counters, stream);
    MOE_FUSED_Q8(1)
    MOE_FUSED_Q8(2)
    MOE_FUSED_Q8(3)
    MOE_FUSED_Q8(4)
    MOE_FUSED_Q8(5)
    MOE_FUSED_Q8(6)
    MOE_FUSED_Q8(7)
    MOE_FUSED_Q8(8)
#undef MOE_FUSED_Q8
    default:
      GGML_ABORT("invalid routed Q8_0 batch width");
  }
}

}  // namespace qwen4exp_mmq
