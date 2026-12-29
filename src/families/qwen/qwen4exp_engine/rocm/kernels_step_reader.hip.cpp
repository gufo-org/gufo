#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/step_reader.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace {

constexpr std::uint32_t kChunkKib = kStepChunkBytes / 1024;
/// Nearer to the step than this, a launch gets to its weights first.
constexpr std::uint32_t kLeadKib = 2 << 10;
/// Each further reading wave stays this much nearer than the plan's window:
/// all of them read when the reader has fallen behind, few when the launches
/// need the bandwidth.
constexpr std::uint32_t kTaperKib = 650;
/// Ticks of the 100 MHz counter without a step's first launch (the graph runs
/// its branches one after the other) and without progress later on: launches
/// that count nothing, attention over a long context, take milliseconds.
constexpr std::uint64_t kFirstPatience = 200'000;
constexpr std::uint64_t kPatience = 2'000'000;

__device__ __forceinline__ std::uint32_t LoadWord(const std::uint32_t* p) {
  return __builtin_amdgcn_readfirstlane(
      __hip_atomic_load(const_cast<std::uint32_t*>(p), __ATOMIC_RELAXED,
                        __HIP_MEMORY_SCOPE_AGENT));
}

/// Where the step is, in KiB of its reads.
struct StepPosition {
  std::uint32_t stage{UINT32_MAX};
  std::uint32_t taken{0};
  StepStage at{};
  std::uint64_t moved{0};

  __device__ __forceinline__ std::uint32_t Follow(const StepPlan* plan,
                                                  const StepProgress* step) {
    const std::uint32_t now = LoadWord(&step->stage);
    if (now != stage) {
      stage = now;
      taken = 0;
      at = plan->stage[now];
      moved = __builtin_readsteadycounter();
    }
    if (at.units == 0)
      return at.at;
    const std::uint32_t count = LoadWord(at.counter);
    if (count > taken) {
      taken = min(count, at.units);
      moved = __builtin_readsteadycounter();
    } else if (count < taken) {
      taken = at.units;  // the launch took its last weights
    }
    return at.at + at.before +
           static_cast<std::uint32_t>(std::uint64_t{at.counted} * taken /
                                      at.units);
  }
};

constexpr std::uint32_t kResetThreads = 256;
static_assert(StepPlan::kMaxStages % kResetThreads == 0);

__launch_bounds__(kResetThreads) __global__
    void StepResetKernel(StepProgress* step) {
  const std::uint32_t word = blockIdx.x * kResetThreads + threadIdx.x;
  step->done[word] = 0;
  if (word != 0)
    return;
  step->stage = 0;
  for (std::uint32_t& next : step->next)
    next = 0;
  const std::uint32_t skip = step->skip;
  step->off = skip != 0;
  if (skip != 0)
    step->skip = skip - 1;
}

/// Block b of B reads chunks b, b + B, ... Wave 0 follows the step for the
/// others, so a chunk costs them no round trip besides its own loads: a word
/// of every 128-byte cache line.
__launch_bounds__(kThreads) __global__
    void StepReadKernel(const StepPlan* __restrict__ plan, StepProgress* step,
                        std::uint32_t part) {
  __shared__ std::uint32_t here;
  __shared__ std::uint32_t next;
  __shared__ std::uint32_t leave;
  const std::uint32_t lane = threadIdx.x % 32;
  const std::uint32_t wave = threadIdx.x / 32;
  const std::uint32_t weights = plan->weights;
  const std::uint32_t until = plan->until[part];
  const std::uint32_t chunks =
      weights == 0
          ? 0
          : plan->weight[weights - 1].first + plan->weight[weights - 1].chunks;
  const auto shared = [](std::uint32_t* v) {
    return __builtin_amdgcn_readfirstlane(
        __hip_atomic_load(v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP));
  };
  const auto share = [&](std::uint32_t* v, std::uint32_t value) {
    if (lane == 0)
      __hip_atomic_store(v, value, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_WORKGROUP);
  };
  StepPosition position;
  if (wave == 0) {
    share(&here, position.Follow(plan, step));
    share(&next, step->next[blockIdx.x]);
    // For the whole block: the other one may switch the reader off any time.
    share(&leave,
          chunks == 0 || position.stage >= until || LoadWord(&step->off) != 0);
  }
  __syncthreads();
  if (wave == 0) {
#pragma unroll 1
    while (shared(&leave) == 0) {
      share(&here, position.Follow(plan, step));
      const bool stuck = __builtin_readsteadycounter() - position.moved >
                         (position.stage == 0 ? kFirstPatience : kPatience);
      if (stuck && lane == 0) {
        __hip_atomic_store(&step->off, 1u, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&step->skip, kStepReaderPause, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
      }
      if (stuck || position.stage >= until ||
          shared(&next) * kStepReaderBlocks + blockIdx.x >= chunks ||
          LoadWord(&step->off) != 0)
        share(&leave, 1);
      else
        __builtin_amdgcn_s_sleep(2);
    }
  } else {
    const std::uint32_t window =
        plan->window -
        kTaperKib * ((wave - 1) * kStepReaderBlocks + blockIdx.x);
    std::uint32_t w = 0;
    StepWeights weight = plan->weight[0];
#pragma unroll 1
    while (shared(&leave) == 0) {
      const std::uint32_t step_at = shared(&here);
      // The step position of a chunk, and its weights in `weight`.
      const auto find = [&](std::uint32_t chunk) {
        while (chunk >= weight.first + weight.chunks)
          weight = plan->weight[++w];
        return weight.at + (chunk - weight.first) * kChunkKib;
      };
      std::uint32_t chunk = shared(&next) * kStepReaderBlocks + blockIdx.x;
      if (chunk >= chunks)
        break;
      if (find(chunk) > step_at + window) {
        __builtin_amdgcn_s_sleep(4);
        continue;
      }
      std::uint32_t claimed = 0;
      if (lane == 0)
        claimed = __hip_atomic_fetch_add(&next, 1u, __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_WORKGROUP);
      chunk = __builtin_amdgcn_readfirstlane(claimed) * kStepReaderBlocks +
              blockIdx.x;
      if (chunk >= chunks)
        break;
      const std::uint32_t nearest = step_at + kLeadKib;
      if (find(chunk) < nearest) {
        // The step got here first: go on ahead of it.
        while (w + 1 < weights &&
               weight.at + weight.chunks * kChunkKib <= nearest)
          weight = plan->weight[++w];
        const std::uint32_t to =
            weight.first +
            (nearest > weight.at ? (nearest - weight.at) / kChunkKib : 0);
        if (lane == 0)
          __hip_atomic_fetch_max(
              &next,
              (to + kStepReaderBlocks - 1 - blockIdx.x) / kStepReaderBlocks,
              __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        continue;
      }
      constexpr std::uint32_t kLine = 128;
      constexpr std::uint32_t kLoads = kStepChunkBytes / (32 * kLine);
      const char* data = weight.data +
                         std::size_t{chunk - weight.first} * kStepChunkBytes +
                         lane * kLine;
      // SLC alone, which no builtin gives: the lines stay in the 32 MiB cache
      // but only pass through L2, where the launches beside keep their inputs
      // and code. Nobody wants the values.
#pragma unroll
      for (std::uint32_t i = 0; i < kLoads; ++i) {
        std::uint32_t v;
        asm volatile("global_load_b32 %0, %1, off slc"
                     : "=&v"(v)
                     : "v"(data + i * 32 * kLine));
      }
      asm volatile("s_waitcnt vmcnt(0)");
    }
  }
  __syncthreads();
  if (threadIdx.x == 0)
    step->next[blockIdx.x] = next;
}

}  // namespace

void StepReset(StepProgress* progress, hipStream_t stream) {
  hipLaunchKernelGGL(StepResetKernel,
                     dim3(StepPlan::kMaxStages / kResetThreads),
                     dim3(kResetThreads), 0, stream, progress);
}

void StepRead(const StepPlan* plan, StepProgress* progress, std::uint32_t part,
              hipStream_t stream) {
  static_assert(kTaperKib * (kThreads / 32 - 1) * kStepReaderBlocks <
                (20 << 10) - kLeadKib);
  hipLaunchKernelGGL(StepReadKernel, dim3(kStepReaderBlocks), dim3(kThreads), 0,
                     stream, plan, progress, part);
}

}  // namespace gufo::models::qwen4exp::rocm
