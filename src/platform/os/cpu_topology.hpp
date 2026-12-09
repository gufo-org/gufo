#ifndef GUFO_CORE_PLATFORM_CPU_TOPOLOGY_HPP_
#define GUFO_CORE_PLATFORM_CPU_TOPOLOGY_HPP_

#include <vector>

namespace gufo::platform {

/// The CPUs this process may run on, in ascending order; empty when the OS
/// does not say.
std::vector<int> AllowedCpus();

/// The allowed CPUs grouped by the last-level cache they share (one group per
/// CCD on Strix Halo), ordered by their lowest CPU; empty when the topology
/// is unknown.
std::vector<std::vector<int>> LastLevelCacheGroups();

/// Restricts the calling thread to `cpus`. Returns false when that is
/// unsupported or fails; the thread then keeps its affinity.
bool PinCurrentThread(const std::vector<int>& cpus) noexcept;

}  // namespace gufo::platform

#endif  // GUFO_CORE_PLATFORM_CPU_TOPOLOGY_HPP_
