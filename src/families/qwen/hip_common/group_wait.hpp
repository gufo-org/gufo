#ifndef GUFO_FAMILIES_QWEN_HIP_COMMON_GROUP_WAIT_HPP_
#define GUFO_FAMILIES_QWEN_HIP_COMMON_GROUP_WAIT_HPP_

// How the workgroups of one launch wait for each other without holding each
// other up for good.
//
// The device can save workgroups to memory, for example while the kernel driver
// moves buffers, and beside another GPU process it returns some of them only
// once others make room. So a workgroup that waits for those must not stay
// forever. After some looks at the counter of completed items it stops the
// launch (LookOrStop). All workgroups judge by the count at that moment, so a
// stage runs entirely or not at all, and the host launches the rest.
//
// A workgroup must not have written anything for its item before its wait. This
// is one thread's part; the kernels and the test that walks through every order
// of steps (waiting_kernels_model_test.cpp) compile the same code. `Memory` is
// where they differ, a small handle: each of its functions is one access to
// shared memory.

#include <cstdint>

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define GUFO_GROUP_WAIT __device__ __forceinline__
#else
#define GUFO_GROUP_WAIT inline
#endif

namespace gufo::qwen::group_wait {

enum class Order : std::uint8_t { kRelaxed };

/// 1 if the items before `first`, a stage's first one, are complete, after
/// `polls` more looks at most. If 0, the launch stops and the workgroup must
/// leave. The lower half of the word counts the completed items; once the
/// launch is to stop, the upper half is one more than that count was.
template<typename Memory>
GUFO_GROUP_WAIT std::uint32_t LookOrStop(const Memory& memory,
                                         std::uint32_t first,
                                         std::uint32_t polls) {
  std::uint32_t ready = 0;
  // An acquire invalidates the caches, so only the end of the wait has one. It
  // sees what every item counted by then has written: each count is a release,
  // and the later ones, the stop too, are read-modify-writes.
  std::uint64_t seen = memory.template Load<Order::kRelaxed>();
  for (std::uint32_t poll = 0;;) {
    const auto completed = static_cast<std::uint32_t>(seen);
    const auto stopped = static_cast<std::uint32_t>(seen >> 32U);
    if (stopped != 0 || completed >= first) {
      ready = stopped == 0 || stopped > first ? 1 : 0;
      break;
    }
    if (poll++ < polls) {
      memory.Rest();
      seen = memory.template Load<Order::kRelaxed>();
      continue;
    }
    const std::uint64_t stop =
        seen | (static_cast<std::uint64_t>(completed) + 1U) << 32U;
    if (memory.template Replace<Order::kRelaxed>(seen, stop)) {
      seen = stop;
      memory.TellHost();
    }
  }
  memory.Acquire();
  return ready;
}

}  // namespace gufo::qwen::group_wait

#endif  // GUFO_FAMILIES_QWEN_HIP_COMMON_GROUP_WAIT_HPP_
