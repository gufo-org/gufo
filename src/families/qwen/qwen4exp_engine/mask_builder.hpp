#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_MASK_BUILDER_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_MASK_BUILDER_HPP_

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <future>
#include <gufo/ext/sampling.hpp>
#include <mutex>
#include <span>
#include <thread>

namespace gufo::models::qwen4exp {

/// Builds grammar masks on a worker thread while the GPU runs the pass whose
/// rows they apply to: the mask of a state that allows most of the vocabulary
/// takes about 15 ms, longer than a selection may wait. The masks go to the
/// request's shared cache (TokenConstraint), where PlanScreen finds them.
class MaskBuilder {
public:
  MaskBuilder() = default;
  /// Drops the queued builds.
  ~MaskBuilder();
  MaskBuilder(const MaskBuilder&) = delete;
  MaskBuilder& operator=(const MaskBuilder&) = delete;

  /// Queues the masks of the states after each token of `chain`, which
  /// `sampler` has yet to accept. The result is ready once they are built. A
  /// state without a mask stays uncached: its reader reports why.
  [[nodiscard]] std::shared_future<void> Build(
      sampling::SamplerState sampler, std::span<const std::int32_t> chain);

private:
  void Run();
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::packaged_task<void()>> tasks_;
  bool stop_{false};
  std::thread worker_;  ///< started by the first Build
};

}  // namespace gufo::models::qwen4exp

#endif
