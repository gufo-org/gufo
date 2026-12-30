#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/step_reader.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace {

constexpr std::uint32_t kChunkKib = kStepChunkBytes / 1024;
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
    void StepResetKernel(const StepPlan* plan, StepProgress* step) {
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
  const auto now = static_cast<std::uint32_t>(__builtin_readsteadycounter());
  const std::uint32_t took = now - step->began;
  if (step->kib != 0 && took < std::uint64_t{4} * step->kib) {
    const std::uint32_t kib = step->steps_kib + step->kib;
    const std::uint32_t ticks = step->steps_ticks + took;
    const bool judge = step->steps + 1 == kStepRateSteps;
    if (judge)
      step->crowded = std::uint64_t{3} * kib < std::uint64_t{4} * ticks;
    step->steps = judge ? 0 : step->steps + 1;
    step->steps_kib = judge ? 0 : kib;
    step->steps_ticks = judge ? 0 : ticks;
  }
  step->kib = plan->kib;
  step->began = now;
}

/// Block b of B reads chunks b, b + B, ... Wave 0 follows the step for the
/// others, so a chunk costs them no round trip besides its own loads: a word
/// of every 128-byte cache line.
__launch_bounds__(kThreads) __global__
    void StepReadKernel(const StepPlan* __restrict__ plan, StepProgress* step,
                        std::uint32_t part) {
  __shared__ std::uint32_t here;
  __shared__ std::uint32_t window;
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
  std::uint32_t most = 0;
  const auto reach = [&] {
    return position.stage >= plan->last ? position.at.window
                                        : min(position.at.window, most);
  };
  if (wave == 0) {
    most = LoadWord(&step->crowded) != 0 ? kCrowdedWindowKib : UINT32_MAX;
    share(&here, position.Follow(plan, step));
    share(&window, reach());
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
      share(&window, reach());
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
    const std::uint32_t nearer =
        plan->taper * ((wave - 1) * kStepReaderBlocks + blockIdx.x);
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
      if (find(chunk) + nearer > step_at + shared(&window)) {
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
      const std::uint32_t nearest = max(step_at + plan->lead, plan->start);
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
      static_assert(kStepChunkBytes == 2 * 32 * kLine);
      const char* data = weight.data +
                         std::size_t{chunk - weight.first} * kStepChunkBytes +
                         lane * kLine;
      // SLC alone, which no builtin gives: the lines stay in the 32 MiB cache
      // but only pass through L2, where the launches beside keep their inputs
      // and code. Nobody wants the values, but only this assembly knows that
      // they are still to come: it waits for them itself, or their registers
      // would be used for something else meanwhile.
      std::uint32_t v[2];
      asm volatile(
          "global_load_b32 %0, %2, off slc\n"
          "global_load_b32 %1, %3, off slc\n"
          "s_waitcnt vmcnt(0)"
          : "=&v"(v[0]), "=&v"(v[1])
          : "v"(data), "v"(data + 32 * kLine));
    }
  }
  __syncthreads();
  if (threadIdx.x == 0)
    step->next[blockIdx.x] = next;
}

}  // namespace

void StepReset(const StepPlan* plan, StepProgress* progress,
               hipStream_t stream) {
  hipLaunchKernelGGL(StepResetKernel,
                     dim3(StepPlan::kMaxStages / kResetThreads),
                     dim3(kResetThreads), 0, stream, plan, progress);
}

void StepRead(const StepPlan* plan, StepProgress* progress, std::uint32_t part,
              hipStream_t stream) {
  hipLaunchKernelGGL(StepReadKernel, dim3(kStepReaderBlocks), dim3(kThreads), 0,
                     stream, plan, progress, part);
}

}  // namespace gufo::models::qwen4exp::rocm
