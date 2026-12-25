#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string_view>
#include <utility>

#include "src/serving/text/scheduled_text_request.hpp"

namespace gufo::server::detail {

/// Shares demand-mapped session state between requests (#715): admits one when
/// its first claim fits, keeps each decoding one's claim ahead of its position,
/// and decides who makes room when memory is full. The scheduler keeps the
/// queues and calls this between work units, on its own thread.
class SharedStateQueue {
public:
  using Request = std::shared_ptr<ScheduledRequest>;
  using Queue = std::deque<Request>;

  // A decoding request claims more tokens when fewer than this many remain of
  // its claim: more than a few decode rounds between two checks.
  static constexpr std::size_t kLeadTokens = 1024;

  explicit SharedStateQueue(std::shared_ptr<TextRunnerPool> pool)
      : pool_(std::move(pool)) {}

  /// Reserves the tokens `request` claims at admission, reclaiming idle state
  /// when short; throws when `request` can never fit.
  [[nodiscard]] bool Reserve(ScheduledRequest& request);
  /// Marks a request that Reserve() refused, or that must not pass one.
  void Wait(ScheduledRequest& request);
  void EndWait(ScheduledRequest& request);

  /// Keeps each decoding request's claim ahead of its position. When one
  /// cannot grow, even after reclaiming idle sessions' state, the newest
  /// request that still holds rows makes room: it parks and pauses. Without a
  /// newer one, or where its rows cannot park, the request itself pauses.
  /// Requests in `paused` resume first as state frees, oldest to newest.
  /// `leaving` runs before the request at that index of `decoding` pauses,
  /// `resuming` before one joins its end.
  void Extend(Queue& decoding, Queue& paused,
              const std::function<void(std::size_t)>& leaving,
              const std::function<void(ScheduledRequest&)>& resuming);

  /// When every running request is paused for state, none can free any: the
  /// newest one that still holds rows parks, and the result is null. Where
  /// they do not fit, the newest request leaves `paused` for the caller to
  /// stop, so the others continue.
  [[nodiscard]] Request Preempt(Queue& paused);

  // Shared session state events, for /metrics.
  std::atomic<std::uint64_t> waits{0};
  std::atomic<std::uint64_t> pauses{0};
  std::atomic<std::uint64_t> parks{0};
  std::atomic<std::uint64_t> preemptions{0};

private:
  static void Log(const ScheduledRequest& request, std::string_view event);
  /// Claims a step more for `request` when its lead is short. A running one
  /// passes a smaller `least`, to use up what room is left before anyone
  /// makes some; one that resumes needs a whole step, or it soon pauses again.
  [[nodiscard]] bool Grow(
      ScheduledRequest& request,
      std::size_t least = TextRunnerPool::kStateDecodeTokens);
  /// Moves `request`'s rows to the RAM cache's backing, so its state goes to
  /// older requests. False when they do not fit there.
  [[nodiscard]] bool Park(ScheduledRequest& request);

  std::shared_ptr<TextRunnerPool> pool_;
};

}  // namespace gufo::server::detail
