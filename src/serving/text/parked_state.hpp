#ifndef GUFO_SERVING_TEXT_PARKED_STATE_HPP_
#define GUFO_SERVING_TEXT_PARKED_STATE_HPP_

#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "src/runtime/cache/component_resources.hpp"
#include "src/runtime/mem/account.hpp"

namespace gufo::server {

/// The rows of a parked session (#715), in the RAM cache's backing: its pages
/// go to other sessions, and the rows come back unchanged.
class ParkedState {
public:
  /// Moves the rows out of `account`'s regions and releases their pages and
  /// claim. All parked rows together, which `held` counts while they last,
  /// take up to `limit` bytes of `resources`' backing; when it is full,
  /// `evict` drops a checkpoint, or returns false when none can go.
  /// `detach` runs once the backing is there, before the rows are read: what
  /// borrows them must copy them. Null, with the rows still in place, when
  /// they do not fit. Call where no model work is in flight.
  [[nodiscard]] static std::optional<ParkedState> Save(
      mem::StateAccount& account,
      const cache::ComponentCacheResources& resources, std::size_t limit,
      std::atomic<std::size_t>& held, const std::function<bool()>& evict,
      const std::function<void()>& detach);

  /// Backs the rows again and copies them back, once `account` claimed their
  /// tokens. False, without a claim, when it cannot.
  [[nodiscard]] bool Load(mem::StateAccount& account) const;

private:
  mem::StateAccount::SavedRows rows_;
  std::vector<cache::Payload> payloads_;
  std::vector<std::span<std::byte>> host_;
  std::shared_ptr<void> held_;  // Its part of `held`.
};

/// What taking state back from idle sessions freed and cost, for the log.
struct StateReclaim {
  using Clock = std::chrono::steady_clock;

  void Log(std::size_t needed_bytes, bool enough) const;

  Clock::time_point start{Clock::now()};
  std::size_t tail_bytes{0}, frontier_bytes{0}, frontiers{0};
  /// Frontiers kept for a disk write still reading them, and those dropped
  /// with their write after its wait.
  std::size_t deferred{0}, dropped_writes{0};
  /// Where the time goes: unmapping waits for the device; reassigning a slot
  /// copies rows checkpoints still borrow from it.
  double unmap_ms{0}, reassign_ms{0};
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_TEXT_PARKED_STATE_HPP_
