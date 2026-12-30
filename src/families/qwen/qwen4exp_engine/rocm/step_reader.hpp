#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_STEP_READER_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_STEP_READER_HPP_

// Reads a decode step's weights into the GPU's last-level cache a bounded
// distance ahead of the launches that use them. DRAM then stays busy through
// the launches that wait for each other rather than for weights (the
// recurrence, attention, a mixer's epilogue, every launch boundary), and the
// projections behind them run from the cache.
//
// The launches say where the step is: each stores its number when it starts
// (StepMark), and the long ones count the weights they have taken. The reader
// runs beside them on the side stream, split into parts that leave before that
// stream's other work.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/families/qwen/qwen4exp_kernels/step_mark.hpp"

namespace gufo::models::qwen4exp::rocm {

/// Blocks per reader launch, and the bytes a wave reads at a time. Larger
/// pieces come in bursts that the launches beside them wait for.
inline constexpr std::uint32_t kStepReaderBlocks = 4;
inline constexpr std::uint32_t kStepChunkBytes = 8192;
/// Parts that hand over to the next at the first launches of a step whose side
/// stream has no other work. HIP runs a graph without at least five levels of
/// dependent forks on one stream (GraphExec's ShouldCollapseToSingleStream),
/// where the reader would only start behind the step.
inline constexpr std::uint32_t kStepReaderHandovers = 5;

/// What PrefetchStep reads of the first layer's input projection at the end of
/// a step, 20 blocks at a time with nothing else running: 16 to 25 MiB and 12
/// to 40 blocks measure within 0.2%. The next step's reader starts behind it.
inline constexpr std::size_t kStepPrefetchInputBytes = std::size_t{24} << 20;
inline constexpr std::uint32_t kStepPrefetchBlocks = 20;
/// Bytes of the next step's first weights the head's launch reads once the
/// sketch is counted; PrefetchStep takes the rest.
inline constexpr std::size_t kHeadPrefetchBytes = std::size_t{18} << 20;
/// Bytes of the PLE projection the first graph's reader loads for the second.
inline constexpr std::size_t kPlePrefetchBytes = std::size_t{12} << 20;

/// Two processes that decode at once share the last-level cache, and two whole
/// windows overflow it: about a third of such runs were 7% slower than without
/// a reader. Alone, a step reads its weights at 150 to 225 GB/s, beside another
/// one at about 110. Below 4/3 KiB per tick of 10 ns (137 GB/s) over
/// kStepRateSteps steps the reader keeps to this window, but for the last
/// stage: nothing moves the step on behind it. A step below 1/4 KiB per tick
/// had a prompt or a pause behind it and does not count.
inline constexpr std::uint32_t kCrowdedWindowKib = 14 << 10;
inline constexpr std::uint32_t kStepRateSteps = 16;

/// A step's weights in the order its launches read them. Positions count the
/// KiB the step reads before them.
struct StepWeights {
  const char* data;
  std::uint32_t first;   ///< index of the first chunk in the step
  std::uint32_t chunks;  ///< of kStepChunkBytes
  std::uint32_t at;
};
struct StepStage {
  const std::uint32_t* counter;  ///< null: the launch only says it started
  std::uint32_t at;
  std::uint32_t before;  ///< KiB read before the counted weights
  std::uint32_t counted;
  std::uint32_t units;   ///< the counter's value for all of `counted`
  std::uint32_t window;  ///< KiB between the step and the furthest chunk
};
struct StepPlan {
  static constexpr std::uint32_t kMaxWeights = 1024;
  static constexpr std::uint32_t kMaxStages = 1024;
  static constexpr std::uint32_t kMaxParts = 256;
  std::uint32_t weights;
  std::uint32_t window;  ///< KiB between the step and the furthest chunk
  /// Nearer to the step than this many KiB, a launch gets to its weights first:
  /// its loads leave them out of the cache, and reading them again is a waste.
  std::uint32_t lead;
  /// Each further reading wave stays this many KiB nearer than the window: all
  /// of them read when the reader has fallen behind, few when the launches need
  /// the bandwidth.
  std::uint32_t taper;
  std::uint32_t start;             ///< KiB nobody reads ahead: PrefetchStep did
  std::uint32_t kib;               ///< all the step reads, experts included
  std::uint32_t last;              ///< the step's last stage
  std::uint32_t until[kMaxParts];  ///< the stage at which each part leaves
  StepWeights weight[kMaxWeights];
  StepStage stage[kMaxStages];
};

/// Device words the launches and the reader share, zeroed at first.
struct StepProgress {
  std::uint32_t stage;
  std::uint32_t next[kStepReaderBlocks];  ///< each block's next chunk
  std::uint32_t off;                      ///< the reader sits this step out
  std::uint32_t skip;                     ///< further steps to sit out
  /// Another process decodes beside this one (kCrowdedWindowKib).
  std::uint32_t crowded;
  /// What StepReset measures that by: the last step's KiB and when it began,
  /// and the steps, KiB and ticks since the last verdict.
  std::uint32_t kib;
  std::uint32_t began;
  std::uint32_t steps;
  std::uint32_t steps_kib;
  std::uint32_t steps_ticks;
  /// Blocks started of the launch of each stage that counts them.
  std::uint32_t done[StepPlan::kMaxStages];
};

/// Records a step's launches while its graph is captured. Without an active
/// recording every call does nothing.
class StepReader {
public:
  /// Starts a recording into `host`, whose device copy the captured launches
  /// read, and queues the first part on `side` behind `main`. The step has
  /// `rows` token rows, and its first `start` bytes are being read already.
  bool Begin(StepPlan* host, const StepPlan* device, StepProgress* progress,
             hipEvent_t fork, hipStream_t main, hipStream_t side,
             std::uint32_t rows, std::size_t start);
  /// Ends it. The plan is complete once `host` is copied to the device; one
  /// too long for its arrays is left empty, and its parts leave at once.
  void End();
  [[nodiscard]] bool active() const { return host_ != nullptr; }

  /// The main stream's next launch. `ends`: it also says when it is over.
  StepMark Stage(bool ends = false);
  /// That launch took another route, without its mark. A part that waited for
  /// it would hold up the step.
  void Unmarked();
  /// The last launch and those up to the next Stage include routed experts,
  /// which read `bytes`.
  void Experts(std::size_t bytes);
  /// Weights the last launch reads, in order.
  void Reads(const void* data, std::size_t bytes);
  /// Then `bytes` more, which it counts from zero to `units` in `counter` (it
  /// may wrap to zero at the end): weights that Reads listed already
  /// (`listed`), or routed experts, which nobody can read ahead.
  void Counts(const std::uint32_t* counter, std::uint32_t units,
              std::size_t bytes, bool listed);

  /// The step's word for the last launch's blocks, a counter for Counts.
  [[nodiscard]] std::uint32_t* Done() const {
    return host_ != nullptr ? &progress_->done[stage_] : nullptr;
  }

  /// Before other work takes the side stream, and after it.
  void Leave();
  void Return();

private:
  StepPlan* host_{nullptr};
  const StepPlan* device_{nullptr};
  StepProgress* progress_{nullptr};
  hipStream_t side_{nullptr};
  hipStream_t main_{nullptr};
  hipEvent_t fork_{nullptr};
  std::uint32_t handovers_{0};  ///< still to make
  std::uint32_t stage_{0};
  std::uint32_t parts_{0};
  std::uint32_t chunk_{0};
  std::uint32_t at_{0};
  std::uint32_t kib_{0};
  bool experts_{false};  ///< they count in positions
  bool over_{false};     ///< stage_ is the end of a launch
  bool reading_{false};
  bool full_{false};
};

/// Starts a step: no launch has started, no chunk is taken. Also judges by the
/// steps before it whether the GPU is `crowded`.
void StepReset(const StepPlan* plan, StepProgress* progress,
               hipStream_t stream);
/// Reads ahead until stage until[part] starts or every weight is read. Gives
/// up when the step does not advance beside it, for this step and the next
/// kStepReaderPause ones.
void StepRead(const StepPlan* plan, StepProgress* progress, std::uint32_t part,
              hipStream_t stream);
inline constexpr std::uint32_t kStepReaderPause = 128;

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_STEP_READER_HPP_
