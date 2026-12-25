#include "src/serving/text/parked_state.hpp"

#include <algorithm>
#include <string>

#include "src/runtime/logging/logging.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/serving/text/component_cache_support.hpp"

namespace gufo::server {
namespace {
using namespace component_cache_detail;

// Backing for `bytes`: one allocation holds at most the largest component's
// capture.
std::vector<cache::PayloadRequest> BackingRequests(
    const cache::Adapter& adapter, std::size_t bytes) {
  const auto capture_bytes = [](const cache::ComponentDescriptor& d) {
    return std::max(d.state_bytes, d.row_bytes * d.rows_per_chunk);
  };
  const auto descriptors = adapter.Components();
  const auto& largest =
      *std::ranges::max_element(descriptors, {}, capture_bytes);
  std::vector<cache::PayloadRequest> pieces;
  for (std::size_t left = bytes; left != 0; left -= pieces.back().bytes)
    pieces.push_back({largest.id,
                      cache::HasRows(largest.kind)
                          ? cache::ResourceCategory::kBackingAssigned
                          : cache::ResourceCategory::kPrivateState,
                      0, 0, std::min(left, capture_bytes(largest))});
  return pieces;
}

}  // namespace

std::optional<ParkedState> ParkedState::Save(
    mem::StateAccount& account, const cache::ComponentCacheResources& resources,
    std::size_t limit, std::atomic<std::size_t>& held,
    const std::function<bool()>& evict, const std::function<void()>& detach) {
  const auto start = Clock::now();
  ParkedState parked;
  parked.rows_ = account.PlanSave();
  const std::size_t bytes = parked.rows_.bytes;
  // No checkpoint is dropped for rows that would not fit even then: nothing
  // evicts what other sessions parked.
  if (!bytes || bytes > limit || held > limit - bytes)
    return std::nullopt;
  const auto pieces = BackingRequests(*resources.adapter, bytes);
  std::vector<cache::ComponentCaptureBuffer> buffers;
  std::size_t evicted = 0;
  while (buffers.empty()) {
    try {
      if (resources.can_capture && !resources.can_capture(pieces))
        throw cache::ResourceExhausted();
      for (const auto& piece : pieces)
        buffers.push_back(resources.allocate(piece));
    } catch (const cache::ResourceExhausted&) {
      buffers.clear();
      if (!evict())
        return std::nullopt;
      ++evicted;
    }
  }
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    parked.host_.push_back(buffers[i].bytes.first(pieces[i].bytes));
    parked.payloads_.push_back(buffers[i].finish());
  }
  detach();
  if (!account.Save(parked.rows_, parked.host_))
    return std::nullopt;
  (void)account.TrimTo(0);
  held += bytes;
  parked.held_ =
      std::shared_ptr<void>(nullptr, [&held, bytes](void*) { held -= bytes; });
  Logger::Info("memory", "event=state_saved tokens=" +
                             std::to_string(parked.rows_.tokens) +
                             " bytes=" + std::to_string(bytes) +
                             " evicted=" + std::to_string(evicted) +
                             " ms=" + std::to_string(ElapsedMs(start)));
  return parked;
}

bool ParkedState::Load(mem::StateAccount& account) const {
  const auto start = Clock::now();
  if (!account.Load(rows_, host_)) {
    (void)account.TrimTo(0);
    return false;
  }
  Logger::Info("memory",
               "event=state_loaded tokens=" + std::to_string(rows_.tokens) +
                   " bytes=" + std::to_string(rows_.bytes) +
                   " ms=" + std::to_string(ElapsedMs(start)));
  return true;
}

void StateReclaim::Log(std::size_t needed_bytes, bool enough) const {
  // Dropping a frontier with its disk write loses that checkpoint.
  (dropped_writes != 0 ? Logger::Warn : Logger::Info)(
      "memory",
      "event=state_reclaimed needed_bytes=" + std::to_string(needed_bytes) +
          " tail_bytes=" + std::to_string(tail_bytes) +
          " frontier_bytes=" + std::to_string(frontier_bytes) +
          " frontiers=" + std::to_string(frontiers) +
          " deferred_writes=" + std::to_string(deferred) +
          " dropped_writes=" + std::to_string(dropped_writes) +
          " reassign_ms=" + std::to_string(reassign_ms) +
          " unmap_ms=" + std::to_string(unmap_ms) + " chargeable_bytes=" +
          std::to_string(mem::StateLedger::Process().ChargeableBytes()) +
          " enough=" + (enough ? "true" : "false") +
          " ms=" + std::to_string(ElapsedMs(start)));
}

}  // namespace gufo::server
