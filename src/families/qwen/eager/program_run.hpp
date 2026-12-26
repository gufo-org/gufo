#ifndef GUFO_FAMILIES_QWEN_EAGER_PROGRAM_RUN_HPP_
#define GUFO_FAMILIES_QWEN_EAGER_PROGRAM_RUN_HPP_

#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <functional>

namespace gufo::qwen::eager {

/// What the workgroups of a program share: a dispatch that runs many stages,
/// whose workgroups take the items of all stages in order from one counter.
struct ProgramCounters {
  /// The next item to take.
  std::uint32_t claimed;
  std::uint32_t claimed_line[31];
  /// The items completed; once the launch is to stop, also one more than were
  /// completed at that moment in the upper half.
  std::uint64_t progress;
};

/// How a launch waits. Only tests change it.
struct ProgramLimits {
  /// How often a workgroup looks for the stage before until it stops the
  /// launch; the next one continues. These take 2 to 3 ms, a stage some 10 us.
  /// Only polls count: while the device holds the workgroup back, none pass.
  std::uint32_t polls{16384};
  /// How long the first workgroup sleeps before and after some of its waits, as
  /// if the device had held it back, in about 3 us.
  std::uint32_t delay{0};
  /// The host throws after this many launches of one run.
  std::uint32_t max_launches{64};
};

/// What a kernel receives of the limits.
struct ProgramWait {
  /// In host memory: set when the launch stops before its last item.
  std::uint32_t* stopped;
  std::uint32_t polls;
  std::uint32_t delay;
};

/// The launches that together run a program once.
///
/// The device can save workgroups to memory, for example while the kernel
/// driver moves buffers, and beside another GPU process it returns some of them
/// only once others make room. Workgroups that wait for those must not stay. So
/// one that has waited too long stops the launch: every stage that can start
/// still runs completely, the others not at all, and the next launch starts
/// with the first of those. Every item thus runs once.
class ProgramRun {
public:
  ProgramRun() = default;
  ~ProgramRun();
  ProgramRun(const ProgramRun&) = delete;
  ProgramRun& operator=(const ProgramRun&) = delete;

  /// Takes the device's counters. Returns false without memory for the flag.
  [[nodiscard]] bool Create(ProgramCounters* counters);

  /// Launches the kernel for a new run.
  using Dispatch = std::function<void(const ProgramWait& wait)>;
  void Start(Dispatch dispatch, hipStream_t stream);

  /// Once `stream` has completed the launch: whether it ended early. If so,
  /// launches the kernel again to continue.
  [[nodiscard]] bool Continue(hipStream_t stream);

  void set_limits(const ProgramLimits& limits) { limits_ = limits; }

  /// The launches since `Start`.
  [[nodiscard]] std::uint32_t launches() const { return launches_; }

private:
  void Launch();

  ProgramCounters* counters_{nullptr};
  Dispatch dispatch_;
  std::uint32_t* stopped_{nullptr};
  std::uint32_t* device_stopped_{nullptr};
  /// Where the counters of the next launch wait for their upload.
  ProgramCounters next_{};
  std::uint32_t started_at_{0};
  std::uint32_t launches_{0};
  ProgramLimits limits_{};
};

}  // namespace gufo::qwen::eager

#endif  // GUFO_FAMILIES_QWEN_EAGER_PROGRAM_RUN_HPP_
