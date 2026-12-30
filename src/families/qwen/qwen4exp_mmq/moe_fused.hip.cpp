// The routed experts of one to eight token rows, gate, up and down
// projection, in one launch: the outputs of mul_mat_vec_moe_gated and
// mul_mat_vec_moe_dispatch bit for bit.
//
// Persistent waves replace the kernels' 64- and 32-thread blocks. A wave
// always has its next 3 to 6 KB of weights loading while it multiplies the
// last ones, and nothing else waits in the memory queue: the launch reads DRAM
// at nearly the rate of a plain copy. Each block projects whole groups of 32
// gate/up rows, so SwiGLU and the down input's quantization stay in LDS; the
// down rows follow in the same waves, expert by expert, long after most
// experts' inputs are complete. Rows that share an expert read its weights
// once.
//
// Beside another process some blocks may only find room once others have ended.
// So blocks that are done with their gate/up rows also do those of the blocks
// that have not started, and then wait for running ones only.
#include "qwen4exp_mmq_prelude.h"
namespace qwen4exp_mmq {
#include "mmvq.hpp"
#include "unary.hpp"
#include "vecdotq.hpp"

namespace {

#include "row_formats.hpp"

constexpr int kThreads = 256;
constexpr int kWaves = kThreads / 32;
/// More blocks only queue more loads ahead of each other (Q8_0, 128 waves:
/// 118.3 us for the 26.7 MB of eight experts, 256: 121.1, 512: 124.0; a copy:
/// 115.1), until the products of five rows take longer than their weights'
/// loads (eight rows: 635 us with 128 waves, 619 with 192, 622 with 256).
/// Q4_K and Q5_K rows are half as long and take more waves for the same bytes.
template<class M>
constexpr int Blocks(ggml_type gate, int tokens) {
  if (gate == GGML_TYPE_Q8_0)
    return tokens <= 4 ? 16 : 24;
  if (M::kHidden > 2048)
    return tokens <= 3 ? 24 : 32;
  return tokens <= 4 ? 32 : 40;
}
/// Gate/up rows come in groups of one Q8_1 block of the down input.
constexpr int kGroupRows = QK8_1;
constexpr int kWaveRows = kGroupRows / kWaves;  // per wave and group
/// Rows of one expert in a down unit: 3 to 6 KB, or half where a wave has no
/// registers left for them (Q6_K, and others with the inputs of many tokens).
template<class M>
constexpr int UnitRows(ggml_type gate, ggml_type down, int tokens) {
  const bool half = down == GGML_TYPE_Q6_K ||
                    (down == GGML_TYPE_Q5_K && tokens > 5) ||
                    (down == GGML_TYPE_Q8_0 && gate == GGML_TYPE_Q8_0 &&
                     M::kHidden > 2048 && tokens > 2);
  return half ? 4 : 8;
}
constexpr int kMaxTokens = 8;
constexpr int kMaxBlocks = 40;
/// Blocks that may stay beside a launch (the engine's kStepReaderBlocks).
constexpr int kResidentBlocks = 4;

struct Qwen4 {
  static constexpr bool kRouted = true;
  static constexpr int kSlots = 8;
  static constexpr int kHidden = 2048;
  static constexpr int kFf = 512;
};
struct FlashNext {
  static constexpr bool kRouted = true;
  static constexpr int kSlots = 10;
  static constexpr int kHidden = 2560;
  static constexpr int kFf = 640;
};
/// A model's shared expert: one that every token uses.
template<class M>
struct SharedOf {
  static constexpr bool kRouted = false;
  static constexpr int kSlots = 1;
  static constexpr int kHidden = M::kHidden;
  static constexpr int kFf = M::kFf;
};
/// Its blocks: each owns a group of gate/up rows and its waves two down units.
constexpr int kSharedBlocks = 16;

struct State {
  uint64_t started;  ///< a bit per block: it, or another one, does its groups
  uint32_t done[kMaxTokens * FlashNext::kSlots];  ///< rows' groups quantized
  uint32_t claims;  ///< down units; wraps to zero
  uint32_t exited;
  uint32_t taken;  ///< bytes of weights
};
static_assert(sizeof(State) <= kMoeFusedState);

/// A pass's distinct experts in slot order, and for each one the slot of every
/// token that uses it, a nibble per token (15: none). A negative id (no
/// expert) and a token's second use of an expert get an entry of their own.
template<int kTokens, int kSlots>
struct Experts {
  static constexpr int kParts = (kTokens * kSlots + 31) / 32;
  static_assert(kSlots < 15 && kTokens <= 8);
  int id[kParts];  // entry e is lane e % 32 of part e / 32
  int map[kParts];
  int count{0};

  __device__ __forceinline__ static uint32_t Lane(const int (&v)[kParts],
                                                  int e) {
    uint32_t value = __builtin_amdgcn_readlane(v[0], e & 31);
#pragma unroll
    for (int p = 1; p < kParts; ++p)
      if (e >= 32 * p)
        value = __builtin_amdgcn_readlane(v[p], e & 31);
    return value;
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
      id[p] = INT32_MIN;
      map[p] = -1;
    }
#pragma unroll 1
    for (int s = 0; s < kTokens * kSlots; ++s) {
      const int expert = static_cast<int>(Lane(route, s));
      const int shift = 4 * (s / kSlots);
      const uint32_t own = uint32_t{15} << shift;
      const uint32_t slot = uint32_t(s % kSlots) << shift;
      if (kTokens > 1 && expert >= 0) {
        int entry = -1;
#pragma unroll
        for (int p = kParts - 1; p >= 0; --p) {
          const uint32_t same = static_cast<uint32_t>(
              __ballot(id[p] == expert && (map[p] & own) == own));
          if (same != 0)
            entry = 32 * p + __builtin_ctz(same);
        }
        if (entry >= 0) {
          Put(map, entry, lane, (Lane(map, entry) & ~own) | slot);
          continue;
        }
      }
      Put(id, count, lane, expert);
      Put(map, count, lane, ~own | slot);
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
  __device__ __forceinline__ uint32_t Users(int e) const {
    return Lane(map, e);
  }
  /// Token t's slot row among an expert's, or -1.
  __device__ __forceinline__ static int SlotOf(uint32_t users, int t) {
    const int slot = (users >> (4 * t)) & 15;
    return slot == 15 ? -1 : t * kSlots + slot;
  }
  __device__ __forceinline__ static int Count(uint32_t users) {
    int n = 0;
#pragma unroll
    for (int t = 0; t < kTokens; ++t)
      n += SlotOf(users, t) >= 0;
    return n;
  }
};

/// The same for one token's shared expert.
struct SharedExpert {
  static constexpr int count = 1;
  __device__ __forceinline__ SharedExpert(const int32_t*, int) {}
  __device__ __forceinline__ static int Id(int) { return 0; }
  __device__ __forceinline__ static size_t Read(int) { return 0; }
  __device__ __forceinline__ static uint32_t Users(int) { return ~15u; }
  __device__ __forceinline__ static int SlotOf(uint32_t, int) { return 0; }
  __device__ __forceinline__ static int Count(uint32_t) { return 1; }
};

template<class M, ggml_type kGate, ggml_type kDown>
constexpr int kPairBytes = 2 * Row<kGate, M::kHidden>::kBytes;
template<class M, ggml_type kGate, ggml_type kDown>
constexpr int kExpertBytes = M::kFf * kPairBytes<M, kGate, kDown> +
                             M::kHidden * Row<kDown, M::kFf>::kBytes;

template<class M, ggml_type kGate, ggml_type kDown, int kTokens>
__launch_bounds__(kThreads) __global__
    void mul_mat_vec_moe_fused(const void* __restrict__ gate,
                              const void* __restrict__ up,
                              const void* __restrict__ down,
                              const block_q8_1* __restrict__ input,
                              const int32_t* __restrict__ ids,
                              float* __restrict__ gate_out,
                              float* __restrict__ down_out,
                              block_q8_1* __restrict__ y, State* st) {
  using GateRow = Row<kGate, M::kHidden>;
  using DownRow = Row<kDown, M::kFf>;
  using Uses = std::conditional_t<M::kRouted, Experts<kTokens, M::kSlots>,
                                  SharedExpert>;
  static_assert(M::kRouted || kTokens == 1);
  constexpr int kUnitRows = UnitRows<M>(kGate, kDown, kTokens);
  constexpr int kInputBlocks = M::kHidden / QK8_1;
  constexpr int kExpertGroups = M::kFf / kGroupRows;
  constexpr int kExpertUnits = M::kHidden / kUnitRows;
  constexpr uint32_t kUnitBytes = kUnitRows * DownRow::kBytes;
  static_assert(M::kSlots * kExpertUnits >=
                2 * (M::kRouted ? kMaxBlocks : kSharedBlocks) * kWaves);
  static_assert(M::kRouted || kExpertGroups >= kSharedBlocks);
  __shared__ block_q8_1 x[kTokens * kInputBlocks];
  // SwiGLU of the block's group; the next group's rows take the other half
  // while some waves still quantize these.
  __shared__ float glu[2][kTokens][kGroupRows];
  // The block whose groups are next, -1 if every one is taken. Two in turn, so
  // that thread 0 writes one while others still read the last.
  __shared__ int turn[2];
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int wave = tid / 32;
  const int block = blockIdx.x;
  const int blocks = gridDim.x;
  const int launch_waves = blocks * kWaves;

  const Uses experts(ids, lane);
  const int groups = experts.count * kExpertGroups;
  const int units = experts.count * kExpertUnits;
  const auto take = [&](uint32_t bytes) {
    __hip_atomic_fetch_add(&st->taken, bytes, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
  };
  // Slots that share an expert read nothing: their part is done.
  if (block == 0 && tid == 0 && experts.count < kTokens * M::kSlots)
    take((kTokens * M::kSlots - experts.count) * kExpertBytes<M, kGate, kDown>);

  GateRow w[2];
  // The wave's row r of a group.
  const auto load_gate = [&](int group, int r) {
    const size_t row = experts.Read(group / kExpertGroups) * M::kFf +
                       group % kExpertGroups * kGroupRows + wave * kWaveRows +
                       r;
    w[0].Load(gate, row, lane);
    w[1].Load(up, row, lane);
  };
  // Thread 0's: the blocks that had started when it last looked. A bit stays
  // set, so once all are, no group is left.
  uint64_t started = 0;
  const auto start = [&](int b) {
    started = __hip_atomic_fetch_or(&st->started, uint64_t{1} << b,
                                    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  };
  const auto take_over = [&] {
    while (true) {
      const uint64_t waiting = ~started & ((uint64_t{1} << blocks) - 1);
      if (waiting == 0)
        return -1;
      const int b = __builtin_ctzll(waiting);
      start(b);
      if ((started >> b & 1) == 0)
        return b;
    }
  };
  load_gate(block, 0);
  if (tid == 0)
    start(block);
#pragma unroll
  for (int i = tid; i < kTokens * kInputBlocks; i += kThreads)
    x[i] = input[i];
  if (tid == 0)
    turn[0] = (started >> block & 1) == 0 ? block : take_over();
  __syncthreads();

  // Down units: a wave owns two from the start and claims each further one.
  int unit = block * kWaves + wave;
  int after = unit + launch_waves;
  uint32_t claimed = 0;
  const auto claim = [&] {
    if (lane == 0) {
      claimed = atomicInc(&st->claims, units - launch_waves - 1);
      take(kUnitBytes);
    }
  };
  // The finished groups of a unit's expert, requested one unit ahead.
  uint32_t ready = 0;
  const auto ask = [&](int u) {
    if (lane == 0)
      ready = __hip_atomic_load(&st->done[u / kExpertUnits], __ATOMIC_RELAXED,
                                __HIP_MEMORY_SCOPE_AGENT);
  };
  DownRow v[kUnitRows];
  RowInput<kDown, M::kFf> middle[kTokens];
  uint32_t users = ~0u;
  const auto load_rows = [&](int u) {
    const size_t row = experts.Read(u / kExpertUnits) * M::kHidden +
                       u % kExpertUnits * kUnitRows;
#pragma unroll
    for (int r = 0; r < kUnitRows; ++r)
      v[r].Load(down, row + r, lane);
  };
  const auto is_ready = [&](int u) {
    const uint32_t complete =
        Uses::Count(experts.Users(u / kExpertUnits)) * kExpertGroups;
    return __builtin_amdgcn_readfirstlane(ready) >= complete;
  };
  const auto load_input = [&](int u) {
    users = experts.Users(u / kExpertUnits);
    while (!is_ready(u)) {
      __builtin_amdgcn_s_sleep(4);
      ask(u);
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      const int slot = Uses::SlotOf(users, t);
      if (slot >= 0)
        middle[t].Load(y + slot * kExpertGroups, lane);
    }
  };
  const auto load_down = [&](int u) {
    load_input(u);
    load_rows(u);
  };

  // Row r of a group, the k-th the block does. `next` starts the loads for what
  // follows. The last group of a block's ends with the next turn.
  int turns = 0;
  const auto gate_row = [&](int group, int r, int k, auto next) {
    const uint32_t slots = experts.Users(group / kExpertGroups);
    float sum[kTokens][2];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      if (Uses::SlotOf(slots, t) < 0)
        continue;
      sum[t][0] = sum[t][1] = 0.0f;
#pragma unroll
      for (int s = 0; s < GateRow::kSteps; ++s) {
        typename GateRow::F::Input in;
        in.Load(x + t * kInputBlocks, lane, s);
        if constexpr (M::kRouted)
          sum[t][0] = w[0].part[s].Add(sum[t][0], in, lane);
        else
          sum[t][0] = w[0].part[s].AddGate(sum[t][0], in);
        sum[t][1] = w[1].part[s].Add(sum[t][1], in, lane);
      }
    }
    // Before the next loads, or the wait for `started` would include them.
    if (r == kWaveRows - 1 && group + blocks >= groups && tid == 0)
      turn[(turns + 1) % 2] = take_over();
    next();
    const bool used = experts.Id(group / kExpertGroups) >= 0;
    const int half = k % 2;
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      if (Uses::SlotOf(slots, t) < 0)
        continue;
      const float gs = warp_reduce_sum<32>(sum[t][0]);
      const float us = warp_reduce_sum<32>(sum[t][1]);
      if (!M::kRouted && lane == 0)
        glu[half][t][wave * kWaveRows + r] = us * ggml_hip_op_silu_single(gs);
      if (M::kRouted && lane == 0) {
        const float g = isfinite(gs) ? gs : 0.0f;
        const float u = isfinite(us) ? us : 0.0f;
        glu[half][t][wave * kWaveRows + r] =
            used ? (g * (1.0f / (1.0f + __expf(-g)))) * u : 0.0f;
      }
    }
    if (r != kWaveRows - 1)
      return;
    __syncthreads();
    if (tid == 0)
      take(kGroupRows * kPairBytes<M, kGate, kDown>);
    // Each token's rows go to a wave of their own.
    const int t = (wave + kWaves - group % kWaves) % kWaves;
    const int slot = t < kTokens ? Uses::SlotOf(slots, t) : -1;
    if (slot < 0)
      return;
    // quantize_q8_1_by_expert's arithmetic on the group's values.
    const int at = slot * kExpertGroups + group % kExpertGroups;
    const float value = glu[half][t][lane];
    gate_out[at * kGroupRows + lane] = value;
    const float amax = warp_reduce_max<32>(fabsf(value));
    const float d = amax / 127.0f;
    const int8_t code = amax == 0.0f ? 0 : roundf(value / d);
    const int total = warp_reduce_sum<32>(static_cast<int>(code));
    y[at].qs[lane] = code;
    if (lane == 0)
      y[at].ds = make_half2(d, d * total);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    if (lane == 0)
      __hip_atomic_fetch_add(&st->done[group / kExpertGroups], 1u,
                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  };
  const auto whose_turn = [&] {
    return static_cast<int>(__builtin_amdgcn_readfirstlane(turn[turns % 2]));
  };

  const int own_groups = (groups - block + blocks - 1) / blocks;
  const int gate_steps = own_groups * kWaveRows;
  bool have_input = false;
  // The last step loads down rows instead of gate/up rows. Their input is long
  // complete, unless some blocks have not started.
  const auto gate_step = [&](int n, auto last) {
    gate_row(block + n / kWaveRows * blocks, n % kWaveRows, n / kWaveRows, [&] {
      if (last) {
        if (M::kRouted && is_ready(unit)) {
          load_input(unit);
          have_input = true;
        }
        load_rows(unit);
        if (have_input)
          ask(after);
        claim();
        return;
      }
      if (n == gate_steps - 2) {
        ask(unit);
        if (tid == 0)
          started = __hip_atomic_load(&st->started, __ATOMIC_RELAXED,
                                      __HIP_MEMORY_SCOPE_AGENT);
      }
      load_gate(block + (n + 1) / kWaveRows * blocks, (n + 1) % kWaveRows);
    });
  };
  const auto wait_for_input = [&] {
    ask(unit);
    load_input(unit);
    ask(after);
  };
  int whose = whose_turn();
  const bool own = whose == block;
  if (__builtin_expect(own, 1)) {
    if constexpr (kGate == GGML_TYPE_Q8_0 && M::kHidden <= 2048) {
#pragma unroll 1
      for (int n = 0; n < gate_steps; ++n)
        gate_step(n, n == gate_steps - 1);
    } else {
      // In a copy of its own, or the registers of both kinds of weights would
      // be live through the loop: too many for the other experts.
#pragma unroll 1
      for (int n = 0; n < gate_steps - 1; ++n)
        gate_step(n, std::false_type{});
      gate_step(gate_steps - 1, std::true_type{});
    }
    ++turns;
    whose = whose_turn();
  } else {
    claim();
  }
  if (__builtin_expect(!own || whose >= 0, 0)) {
    started = 0;
    int k = own_groups;
#pragma unroll 1
    while (whose >= 0) {
#pragma unroll 1
      for (int group = whose; group < groups; group += blocks, ++k) {
        load_gate(group, 0);
#pragma unroll 1
        for (int r = 0; r < kWaveRows; ++r)
          gate_row(group, r, k, [&] {
            if (r + 1 < kWaveRows)
              load_gate(group, r + 1);
          });
      }
      ++turns;
      whose = whose_turn();
    }
    // Loaded here, down rows and their input need no registers until now.
    load_rows(unit);
    wait_for_input();
  } else if (!have_input) {
    wait_for_input();
  }

#pragma unroll 1
  while (true) {
    float sum[kTokens][kUnitRows];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      if (Uses::SlotOf(users, t) < 0)
        continue;
#pragma unroll
      for (int r = 0; r < kUnitRows; ++r) {
        sum[t][r] = 0.0f;
#pragma unroll
        for (int s = 0; s < DownRow::kSteps; ++s)
          if (DownRow::Has(lane, s))
            sum[t][r] = v[r].part[s].Add(sum[t][r], middle[t].part[s], lane);
      }
    }
    const int row = unit % kExpertUnits * kUnitRows;
    const uint32_t slots = users;
    const bool more = after < units;
    if (more) {
      load_down(after);
      unit = after;
      after = 2 * launch_waves + __builtin_amdgcn_readfirstlane(claimed);
      if (after < units) {
        ask(after);
        claim();
      }
    }
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      const int slot = Uses::SlotOf(slots, t);
      if (slot < 0)
        continue;
#pragma unroll
      for (int r = 0; r < kUnitRows; ++r) {
        const float value = warp_reduce_sum<32>(sum[t][r]);
        if (lane == 0)
          down_out[slot * M::kHidden + row + r] =
              !M::kRouted || isfinite(value) ? value : 0.0f;
      }
    }
    if (!more)
      break;
  }
  if (lane == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == launch_waves - 1) {
    for (int e = 0; e < experts.count; ++e)
      __hip_atomic_store(&st->done[e], 0u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&st->started, uint64_t{0}, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&st->taken, 0u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&st->exited, 0u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
  }
}

using LaunchFn = void (*)(const void*, const void*, const void*,
                          const block_q8_1*, const int32_t*, float*, float*,
                          block_q8_1*, State*, hipStream_t);

/// The blocks that find room at once beside a step reader, which stays until
/// the step moves on: more would only start when others end. A WGP holds two (a
/// SIMD's 1,536 registers five waves of 256), and a reader's block, wherever
/// its waves lie between them, takes the place of one at most.
int MostBlocks() {
  static const int wgps = [] {
    int n = 0;
    return hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount,
                                 ggml_hip_get_device()) == hipSuccess
               ? n
               : 8;
  }();
  return 2 * wgps - kResidentBlocks;
}

template<class M, ggml_type kGate, ggml_type kDown, int kTokens>
void Launch(const void* gate, const void* up, const void* down,
            const block_q8_1* input, const int32_t* ids, float* gate_out,
            float* down_out, block_q8_1* y, State* state, hipStream_t stream) {
  hipLaunchKernelGGL((mul_mat_vec_moe_fused<M, kGate, kDown, kTokens>),
                     dim3(std::min(Blocks<M>(kGate, kTokens), MostBlocks())), dim3(kThreads), 0, stream, gate, up,
                     down, input, ids, gate_out, down_out, y, state);
}

/// A pair of formats of one model's experts: launches by rows less one, null
/// where separate ones are faster, and the bytes of an expert.
struct Route {
  LaunchFn launch[kMaxTokens]{};
  uint32_t expert_bytes{0};
};
template<class M, ggml_type kGate, ggml_type kDown>
constexpr Route kRoute = [] {
  Route route{{Launch<M, kGate, kDown, 1>, Launch<M, kGate, kDown, 2>,
               Launch<M, kGate, kDown, 3>, Launch<M, kGate, kDown, 4>,
               Launch<M, kGate, kDown, 5>},
              kExpertBytes<M, kGate, kDown>};
  // Wider passes share most of their experts, as drafted repetitions do, and
  // spend their time in the products: there the separate launches are up to
  // 15% faster with a K-quant or Q5_1 down projection.
  if constexpr (kDown == GGML_TYPE_Q8_0) {
    route.launch[5] = Launch<M, kGate, kDown, 6>;
    route.launch[6] = Launch<M, kGate, kDown, 7>;
    route.launch[7] = Launch<M, kGate, kDown, 8>;
  }
  return route;
}();

/// The formats the two models' files use.
const Route* Find(int gate, int down, int rows, int hidden, int slots) {
  const auto shaped = [&](auto model) {
    using M = decltype(model);
    return rows == M::kFf && hidden == M::kHidden && slots == M::kSlots;
  };
  const auto is = [&](ggml_type g, ggml_type d) {
    return gate == g && down == d;
  };
  if (shaped(Qwen4{})) {
    if (is(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K))
      return &kRoute<Qwen4, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K>;
    if (is(GGML_TYPE_Q4_K, GGML_TYPE_Q6_K))
      return &kRoute<Qwen4, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K>;
    if (is(GGML_TYPE_Q5_K, GGML_TYPE_Q6_K))
      return &kRoute<Qwen4, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K>;
    if (is(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K))
      return &kRoute<Qwen4, GGML_TYPE_Q5_K, GGML_TYPE_Q5_K>;
    if (is(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0))
      return &kRoute<Qwen4, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>;
  }
  if (shaped(FlashNext{})) {
    if (is(GGML_TYPE_Q4_K, GGML_TYPE_Q5_1))
      return &kRoute<FlashNext, GGML_TYPE_Q4_K, GGML_TYPE_Q5_1>;
    if (is(GGML_TYPE_Q4_K, GGML_TYPE_Q8_0))
      return &kRoute<FlashNext, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0>;
    if (is(GGML_TYPE_Q5_K, GGML_TYPE_Q8_0))
      return &kRoute<FlashNext, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0>;
    if (is(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0))
      return &kRoute<FlashNext, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>;
  }
  return nullptr;
}

/// The shared expert's launch for a shape, null for another one.
LaunchFn FindShared(int ff, int hidden) {
  const auto launch = [](auto model) -> LaunchFn {
    using M = decltype(model);
    return [](const void* gate, const void* up, const void* down,
              const block_q8_1* input, const int32_t* ids, float* gate_out,
              float* down_out, block_q8_1* y, State* state,
              hipStream_t stream) {
      hipLaunchKernelGGL(
          (mul_mat_vec_moe_fused<M, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 1>),
          dim3(kSharedBlocks), dim3(kThreads), 0, stream, gate, up, down, input,
          ids, gate_out, down_out, y, state);
    };
  };
  if (ff == Qwen4::kFf && hidden == Qwen4::kHidden)
    return launch(SharedOf<Qwen4>{});
  if (ff == FlashNext::kFf && hidden == FlashNext::kHidden)
    return launch(SharedOf<FlashNext>{});
  return nullptr;
}

}  // namespace

bool shared_fused_covers(int ff, int hidden) {
  return FindShared(ff, hidden) != nullptr && is_gfx1151_wave32() &&
         MostBlocks() >= kSharedBlocks;
}

void mul_mat_vec_shared_fused_dispatch(const void* gate, const void* up,
                                       const void* down,
                                       const block_q8_1* input, float* gate_out,
                                       float* down_out, block_q8_1* y,
                                       uint32_t* counters, int ff, int hidden,
                                       hipStream_t stream) {
  const LaunchFn launch = FindShared(ff, hidden);
  if (launch == nullptr)
    GGML_ABORT("no one-launch kernel for this shared expert");
  launch(gate, up, down, input, nullptr, gate_out, down_out, y,
         reinterpret_cast<State*>(counters), stream);
}

bool moe_fused_covers(int gate_type, int down_type, int rows, int hidden,
                      int experts_used, int tokens) {
  if (tokens < 1 || tokens > kMaxTokens || !is_gfx1151_wave32())
    return false;
  const Route* route = Find(gate_type, down_type, rows, hidden, experts_used);
  return route != nullptr && route->launch[tokens - 1] != nullptr;
}

const uint32_t* moe_fused_taken(const uint32_t* counters) {
  return &reinterpret_cast<const State*>(counters)->taken;
}

void mul_mat_vec_moe_fused_dispatch(int gate_type, int down_type,
                                   const void* gate, const void* up,
                                   const void* down, const block_q8_1* input,
                                   const int32_t* ids, float* gate_out,
                                   float* down_out, block_q8_1* y,
                                   uint32_t* counters, int rows, int hidden,
                                   int experts_used, int tokens,
                                   hipStream_t stream) {
  const Route* route = Find(gate_type, down_type, rows, hidden, experts_used);
  if (route == nullptr || tokens < 1 || tokens > kMaxTokens ||
      route->launch[tokens - 1] == nullptr)
    GGML_ABORT("no one-launch kernel for these experts");
  route->launch[tokens - 1](gate, up, down, input, ids, gate_out, down_out, y,
                            reinterpret_cast<State*>(counters), stream);
}

}  // namespace qwen4exp_mmq
