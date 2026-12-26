#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::ext {

/// MemAvailable from /proc/meminfo text minus CmaFree and the page cache
/// CMA pages may hold (CmaPageCacheBytes() of MeminfoSample()), in bytes.
/// Free CMA pages count as available but only hold movable pages, not GPU
/// allocations; the kernel's KHO scratch area can make that several GiB.
/// Nullopt when MemAvailable is missing.
[[nodiscard]] std::optional<std::uint64_t> MeminfoAvailableBytes(
    std::string_view meminfo);
/// `host_available` bounded by every cgroup v2 memory limit from the process's
/// cgroup (named in `membership_text`, the /proc/self/cgroup contents) up to
/// `root`. Inactive file pages in memory.stat are reclaimable page cache and
/// are not counted as used; without that line, memory.current is used as is.
[[nodiscard]] std::uint64_t CgroupAvailableBytes(
    const std::filesystem::path& root, std::string_view membership_text,
    std::uint64_t host_available);

/// The process's cgroup v2 memory figures, in bytes.
struct CgroupMemory {
  /// Room under the tightest limit: CgroupAvailableBytes() without a host
  /// bound; the maximum without a limit.
  std::uint64_t available{std::numeric_limits<std::uint64_t>::max()};
  /// memory.max of the level that leaves the least room.
  std::uint64_t limit{std::numeric_limits<std::uint64_t>::max()};
  /// memory.current of that level.
  std::uint64_t charged{};
  /// Inactive file pages of that level, less dirty and writeback pages,
  /// counted as free.
  std::uint64_t reclaimable{};
  /// The process's own cgroup memory.current less its anonymous and file
  /// pages, read only under a limit: what GPU memory would raise if the
  /// kernel charged it here. Pinned host memory stays out of it: Gufo pins
  /// anonymous pages, and hipHostMalloc memory is shared memory, which
  /// memory.stat counts as file pages. Nullopt when unreadable or unlimited.
  std::optional<std::uint64_t> other;
  /// Every memory.max on the path, the process's own cgroup first.
  std::vector<std::uint64_t> limits;
};
/// CgroupMemory for the process's cgroup named in `membership_text` under
/// `root`, walking every limited ancestor as CgroupAvailableBytes() does.
[[nodiscard]] CgroupMemory ReadCgroupMemory(const std::filesystem::path& root,
                                            std::string_view membership_text);

/// The memory of one DRM client, from /proc/<pid>/fdinfo text.
struct DrmClientGtt {
  /// `drm-pdev` and `drm-client-id`: descriptors duplicated from one DRM file
  /// share them and are counted once. Empty when the file names no client.
  std::string client;
  /// `drm-total-gtt` (amdgpu), or `drm-total-memory` without what it counts
  /// twice (amdxdna), in bytes.
  std::uint64_t bytes{};
};
/// The GTT the amdgpu DRM file of /proc/<pid>/fdinfo text holds; nullopt for
/// other files and drivers.
[[nodiscard]] std::optional<DrmClientGtt> DrmFdinfoGtt(std::string_view fdinfo);
/// The same for the buffers of the amdxdna driver.
[[nodiscard]] std::optional<DrmClientGtt> DrmFdinfoNpu(std::string_view fdinfo);

/// The process's GTT and its cgroup's other memory at one moment.
struct GttChargeReading {
  /// GTT held by this process's DRM clients (DrmFdinfoGtt()), each counted
  /// once.
  std::uint64_t process_gtt{};
  /// CgroupMemory::other.
  std::uint64_t cgroup_other{};
};
/// Process GTT growth from which GttChargedToCgroup() decides.
inline constexpr std::uint64_t kGttChargeProbeBytes = std::uint64_t{2} << 30;
/// Whether the kernel charges this process's GTT to its memory cgroup,
/// judged from the growth between two readings: charged when the cgroup's
/// other memory grew by at least half the process's GTT growth. Kernels
/// without memcg accounting for GPU memory leave memory.current flat while
/// GTT grows (kernel 7.3.7: 10 GiB hipMalloc under a 6 GiB memory.max).
/// Nullopt until the process's GTT grew by kGttChargeProbeBytes.
[[nodiscard]] std::optional<bool> GttChargedToCgroup(
    const GttChargeReading& baseline, const GttChargeReading& now);
/// Host RAM still available (MemAvailable minus CMA pages, or the
/// platform's figure) less the state the host has promised to sessions but
/// not committed, within the cgroup and GTT terms under a cgroup limit:
/// PinnableBytes(SampleHostMemory()).
/// Unified-memory device allocations draw from the same RAM, so HIP's device
/// capacity is not used.
[[nodiscard]] std::uint64_t HostAvailableBytes();
/// Default RAM left to the OS and other processes by an explicit cache limit;
/// --cache-ram-reserve-bytes replaces it (mem::HostReserveBytes()).
inline constexpr std::uint64_t kHostSnapshotHeadroomBytes = std::uint64_t{4}
                                                            << 30;

/// The host memory figures the snapshot budgets derive from, in bytes.
struct HostMemorySample {
  /// MemAvailable, or the platform's available figure without /proc/meminfo.
  std::uint64_t available{};
  /// CmaFree: free CMA pages, KHO scratch included. MemAvailable counts them,
  /// but they hold only movable pages (page cache, anonymous memory), never
  /// pinned or GPU memory.
  std::uint64_t cma_free{};
  /// The CMA area, free pages and used: CmaTotal or cma_free, whichever is
  /// larger, and from SampleHostMemory() at least the most free CMA pages
  /// this process has seen. KHO scratch is CMA that CmaTotal does not count,
  /// so until it drains this is less than its size (#2096).
  std::uint64_t cma_area{};
  /// Active(file) plus Inactive(file): page cache, which MemAvailable counts
  /// wherever it sits.
  std::uint64_t file{};
  /// Room left under the process's cgroup v2 limits; the maximum without one.
  std::uint64_t cgroup_available{std::numeric_limits<std::uint64_t>::max()};
  /// State promised to sessions but not yet committed (mem::LessOutstanding).
  std::uint64_t outstanding{};
  /// MemTotal; zero when unknown.
  std::uint64_t total{};
  /// Whether /proc/meminfo is a container's view of its cgroup (LXCFS):
  /// LXCFS serves it (ProcMeminfoIsLxcfs()) and MemTotal equals a memory.max
  /// on the process's cgroup path. Its MemAvailable then counts nothing
  /// outside the cgroup.
  bool meminfo_is_cgroup_view{};
  /// The limit, charged and reclaimable figures behind cgroup_available
  /// (CgroupMemory); the limit is the maximum without one.
  std::uint64_t cgroup_limit{std::numeric_limits<std::uint64_t>::max()};
  std::uint64_t cgroup_charged{};
  std::uint64_t cgroup_reclaimable{};
  /// amdgpu GTT limit and use over all processes, sampled only under a cgroup
  /// limit; zero total when not sampled or unreadable.
  std::uint64_t gtt_total{};
  std::uint64_t gtt_used{};
  /// Whether this kernel charges the process's GTT to its memory cgroup
  /// (GttChargedToCgroup()); nullopt until measured.
  std::optional<bool> gtt_charged;
  /// amdgpu VRAM (the BIOS carve-out on an APU) of the same device, sampled
  /// with the GTT figures. Session state is GTT only while VRAM is the
  /// smaller pool.
  std::uint64_t vram_total{};
};

/// The page cache that may sit in CMA pages: the CMA area less its free
/// pages, at most `file`. MemAvailable counts it, but reclaiming it frees CMA
/// pages, which pinned and GPU memory cannot use. A host under memory
/// pressure fills free KHO scratch with page cache, so subtracting only free
/// CMA pages showed it as available, and a streamed expert cache grew into
/// the memory the GPU still needed (#2096).
[[nodiscard]] std::uint64_t CmaPageCacheBytes(const HostMemorySample& sample);

/// Each bound the snapshot ceiling (or, without the reserve, PinnableBytes())
/// takes the smallest of; the maximum when a bound does not apply.
struct HostCeilingTerms {
  /// available less the larger of CMA pages and the reserve, less
  /// outstanding state. CMA pages are the free ones and the page cache in
  /// the others (CmaPageCacheBytes()). Not applied under a cgroup limit that
  /// GTT is not charged to when /proc/meminfo is the cgroup's view and the GTT
  /// term counts the state.
  std::uint64_t host{std::numeric_limits<std::uint64_t>::max()};
  /// cgroup_available less the reserve; less outstanding state too unless
  /// the kernel is known not to charge GTT to the cgroup.
  std::uint64_t cgroup{std::numeric_limits<std::uint64_t>::max()};
  /// GTT limit less GTT used (all processes), less the reserve, and less
  /// outstanding state unless VRAM is the larger pool (a carve-out holds the
  /// state). Only under a cgroup limit: the container cannot see the host's
  /// memory, but GTT figures are global.
  std::uint64_t gtt{std::numeric_limits<std::uint64_t>::max()};
};
/// The terms of `sample` with `reserve` kept back from each.
[[nodiscard]] HostCeilingTerms SnapshotCeilingTerms(
    const HostMemorySample& sample, std::uint64_t reserve);
/// The terms as space-separated key=value pairs, with the sample figures they
/// derive from and without the ceiling, which is their minimum.
[[nodiscard]] std::string DescribeHostCeilingTerms(
    const HostMemorySample& sample);

/// Whether /proc/self/mountinfo text mounts LXCFS over /proc/meminfo. A host
/// whose memory.max equals MemTotal (systemd's MemoryMax=100%) has the
/// kernel's own meminfo and is not a cgroup view.
[[nodiscard]] bool ProcMeminfoIsLxcfs(std::string_view mountinfo);

/// MemAvailable, MemTotal, CmaFree, CmaTotal and the file pages from
/// /proc/meminfo text; nullopt when MemAvailable is missing. The other fields
/// keep their defaults.
[[nodiscard]] std::optional<HostMemorySample> MeminfoSample(
    std::string_view meminfo);
/// This host's sample now: /proc/meminfo, /proc/self/cgroup and the state
/// ledger's outstanding promises; under a cgroup limit also amdgpu GTT and
/// whether GTT is charged to the cgroup.
[[nodiscard]] HostMemorySample SampleHostMemory();
/// RAM that pinned and GPU memory may still take: SnapshotCeilingTerms()
/// without a reserve. Without a cgroup limit, available less CMA pages (free,
/// and holding page cache) less outstanding state. Under one, also within the
/// cgroup limit and GTT headroom; outstanding state comes off the cgroup room
/// only while GTT may be charged to it.
[[nodiscard]] std::uint64_t PinnableBytes(const HostMemorySample& sample);
/// Automatic snapshot budget: half of PinnableBytes(), or
/// SnapshotCeilingBytes() when --cache-ram-reserve-bytes set the reserve.
[[nodiscard]] std::uint64_t SnapshotBudgetBytes(const HostMemorySample& sample);
/// Most an explicit cache limit may pin: the smallest of
/// SnapshotCeilingTerms() with the host reserve (mem::HostReserveBytes()).
/// Without a cgroup limit, available less the larger of CMA pages (free, and
/// holding page cache) and the reserve, less outstanding state. The reserve and
/// free CMA pages overlap: the OS and other processes keep their headroom in
/// pages pins cannot use, so it is not subtracted twice (#1198). Pins still
/// never count CMA pages. Under a cgroup limit, session state is budgeted where
/// it is charged: against the cgroup only when the kernel charges GTT there,
/// and always against GTT headroom (#2030).
[[nodiscard]] std::uint64_t SnapshotCeilingBytes(
    const HostMemorySample& sample);
/// How far the host's available memory is below its reserve:
/// max(CmaFree, mem::HostReserveBytes()) minus MemAvailable, or 0. Memory
/// actually in use, not state promised to sessions: a page the RAM cache
/// borrowed from that promise and gives back raises the promise as much as
/// MemAvailable, so only real memory measures what a release achieves. Gufo's
/// own growth stops well above it (mem::HostFreeFloorBytes), so a shortfall
/// means memory another process took (#932). The cgroup limit is not used:
/// state pages are not charged to it.
[[nodiscard]] std::uint64_t HostReserveShortfallBytes(
    const HostMemorySample& sample);
/// The sample and the ceiling it implies, as space-separated key=value pairs
/// for refusal logs.
[[nodiscard]] std::string DescribeHostMemory(const HostMemorySample& sample);

/// Automatic snapshot budget for this host: SnapshotBudgetBytes() of a fresh
/// sample.
[[nodiscard]] std::size_t HostSnapshotBudgetBytes();
/// Most an explicit --cache-ram-bytes may claim on this host:
/// SnapshotCeilingBytes() of a fresh sample.
[[nodiscard]] std::size_t HostSnapshotCeilingBytes();
/// The sample the last HostSnapshotCeilingBytes() call in this process
/// measured, so a log can itemize the ceiling a runner claimed; nullopt
/// before the first call.
[[nodiscard]] std::optional<HostMemorySample> LastSnapshotCeilingSample();

}  // namespace gufo::ext
