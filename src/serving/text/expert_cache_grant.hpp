#ifndef GUFO_SERVER_EXPERT_CACHE_GRANT_HPP_
#define GUFO_SERVER_EXPERT_CACHE_GRANT_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>

#include "gufo/ext/text.hpp"
#include "src/ext/host_budget.hpp"
#include "src/runtime/cache/component_resources.hpp"
#include "src/runtime/cache/expert_cache.hpp"

namespace gufo::server {

// Sizes a streamed model's expert cache once the sessions exist and the
// prompt cache committed its backing: what the cache holds plus the memory it
// may grow into (ExpertCache::AvailableBytes), less the runner's headroom and,
// in host memory, the prompt-cache budget still to commit (`pending`, logged
// with what the backing committed, which may be less than it prepared).
// `resources` holds the `backing_bytes`; `budget` is the prompt cache's, for
// the log. Both ranks of a TP pair do this for their own store. Throws when
// filling the cache cost `runner` its GPU (CheckExpertFit).
void FitExpertCache(const ext::TextModelRunner& runner,
                    const ext::TextRunnerExpertCacheClaim& claim,
                    const cache::ComponentCacheResources& resources,
                    std::size_t backing_bytes, std::size_t budget);

// Gives a streamed model's expert cache back to the host while other programs
// need the memory. Its owner calls it between model calls, from one thread.
class ExpertCacheRelief {
public:
  using HostSampler = std::function<ext::HostMemorySample()>;
  explicit ExpertCacheRelief(cache::ExpertCache* store) : store_(store) {}

  // A streamed model's expert cache fills the host down to its own floor on
  // purpose, so below the host reserve is its steady state, not pressure.
  // Below that floor (or the free CMA pages), another process took the
  // memory. Missing without streaming, and for a cache in the GPU's dedicated
  // memory, which leaves the host alone and frees none of it: the host
  // reserve applies.
  [[nodiscard]] std::optional<std::uint64_t> Reserve(
      const ext::HostMemorySample& sample) const;

  // The store also stops at its floor of room under the cgroup
  // (ext::HostAvailableBytes), which MemAvailable does not see. Folds that
  // room into `sample.available`, so that measured against `reserve` a
  // cgroup below the floor is pressure, and one with room is required to
  // restore. The cgroup has no CMA pages: it is held to the floor itself.
  [[nodiscard]] ext::HostMemorySample Sample(ext::HostMemorySample sample,
                                             std::uint64_t reserve) const;

  // Under pressure the expert cache gives memory back first: its coldest
  // experts cost less than the prompt cache's checkpoints, and it is the
  // largest holder. It is restored to its grant once what it gave back is
  // free again: more than the floor, the released bytes and a margin are
  // available. Updates `sample` from `host_sample` after a release.
  void Relieve(ext::HostMemorySample& sample, std::uint64_t reserve,
               const HostSampler& host_sample);

private:
  static constexpr std::uint64_t kRestoreMarginBytes = std::uint64_t{256} << 20;
  cache::ExpertCache* store_;
  bool pressure_reported_{false};
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_EXPERT_CACHE_GRANT_HPP_
