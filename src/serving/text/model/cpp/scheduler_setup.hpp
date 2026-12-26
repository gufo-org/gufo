#ifndef GUFO_SERVER_SCHEDULER_SETUP_HPP_
#define GUFO_SERVER_SCHEDULER_SETUP_HPP_

#include <gufo/text_scheduler.h>

#include <memory>
#include <vector>

#include "src/serving/text/model/cpp/scheduler_policy.hpp"
#include "src/serving/text/scheduler/cpp/scheduler_host.hpp"

namespace gufo::server::detail {

/// The options of a pool's scheduler with everything they point at, which
/// outlives the scheduler.
class SchedulerSetup {
public:
  /// Throws std::invalid_argument when the pool, its runner's scheduling
  /// profile or the policy's limits are invalid. Prepares the runner's
  /// structured output.
  SchedulerSetup(std::shared_ptr<TextRunnerPool> runner_pool,
                 const TextSchedulerPolicy& policy);
  SchedulerSetup(const SchedulerSetup&) = delete;
  SchedulerSetup& operator=(const SchedulerSetup&) = delete;

  [[nodiscard]] const GufoSchedulerOptions& options() const { return options_; }

private:
  SchedulerHost host_;
  GufoSchedulerHost table_;
  std::vector<GufoSchedulerPlan> plans_;
  GufoSchedulerOptions options_{};
};

}  // namespace gufo::server::detail

#endif  // GUFO_SERVER_SCHEDULER_SETUP_HPP_
