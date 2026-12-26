#include "src/ext/host_budget.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <ranges>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include "src/ext/process_gtt.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/runtime/mem/ledger.hpp"

namespace gufo::ext {

namespace {

struct CgroupStat {
  std::optional<std::uint64_t> inactive_file;
  std::optional<std::uint64_t> file;
  std::optional<std::uint64_t> anon;
  std::uint64_t unreclaimable = 0;
};

// The memory.stat keys the budget reads; nullopt when the file is missing or
// malformed.
std::optional<CgroupStat> ReadCgroupStat(const std::filesystem::path& path) {
  std::ifstream stat_file(path / "memory.stat");
  if (!stat_file)
    return std::nullopt;
  CgroupStat stat;
  for (std::string key; stat_file >> key;) {
    std::uint64_t value = 0;
    if (!(stat_file >> value))
      return std::nullopt;
    if (key == "inactive_file")
      stat.inactive_file = value;
    else if (key == "file")
      stat.file = value;
    else if (key == "anon")
      stat.anon = value;
    else if (key == "file_dirty" || key == "file_writeback")
      stat.unreclaimable += value;
  }
  return stat;
}

}  // namespace

CgroupMemory ReadCgroupMemory(const std::filesystem::path& root,
                              std::string_view membership_text) {
  CgroupMemory memory;
  // A cgroup limit can be much smaller than the host's available memory.
  // Walk parents too: a child may say "max" beneath a limited ancestor.
  for (const auto record : membership_text | std::views::split('\n')) {
    const std::string_view line(record.begin(), record.end());
    if (!line.starts_with("0::/"))
      continue;
    auto relative = std::filesystem::path(line.substr(4));
    if (relative.has_root_path() ||
        std::ranges::any_of(relative,
                            [](const auto& part) { return part == ".."; }))
      continue;
    // Walk the relative part so the supplied root is the final iteration,
    // including when the membership names the root itself.
    std::optional<std::pair<std::filesystem::path, std::uint64_t>> own_level;
    for (bool own = true;; relative = relative.parent_path(), own = false) {
      const auto path = relative.empty() ? root : root / relative;
      std::ifstream limit_file(path / "memory.max");
      std::ifstream used_file(path / "memory.current");
      std::uint64_t limit = 0, used = 0;
      const bool limited = static_cast<bool>(limit_file >> limit);
      const bool counted = static_cast<bool>(used_file >> used);
      if (counted && own)
        own_level.emplace(path, used);
      if (counted && limited) {
        // memory.current includes page cache the kernel reclaims under
        // pressure. Count inactive file pages as free; the active ones may
        // still be in use, so they stay charged. Dirty and writeback pages
        // cannot be dropped until written, so they stay charged too. A
        // malformed memory.stat is ignored.
        const auto stat = ReadCgroupStat(path);
        memory.limits.push_back(limit);
        const std::uint64_t reclaimable =
            stat && stat->inactive_file
                ? std::min(used,
                           *stat->inactive_file - std::min(*stat->inactive_file,
                                                           stat->unreclaimable))
                : 0;
        const std::uint64_t charged = used - reclaimable;
        const std::uint64_t room = limit > charged ? limit - charged : 0;
        if (room < memory.available) {
          memory.available = room;
          memory.limit = limit;
          memory.charged = used;
          memory.reclaimable = reclaimable;
        }
      }
      if (relative.empty())
        break;
    }
    // Only a limited path needs to know where GPU memory is charged.
    if (own_level && !memory.limits.empty())
      if (const auto stat = ReadCgroupStat(own_level->first);
          stat && stat->file && stat->anon) {
        const auto used = own_level->second;
        const auto paged = std::min(
            used, std::min(used, *stat->file) + std::min(used, *stat->anon));
        memory.other = used - paged;
      }
    break;
  }
  return memory;
}

std::uint64_t CgroupAvailableBytes(const std::filesystem::path& root,
                                   std::string_view membership_text,
                                   std::uint64_t host_available) {
  return std::min(host_available,
                  ReadCgroupMemory(root, membership_text).available);
}

namespace {

std::optional<DrmClientGtt> DrmFdinfo(std::string_view fdinfo,
                                      std::string_view driver,
                                      std::string_view total_key,
                                      std::string_view twice_key = {}) {
  bool wanted = false;
  std::uint64_t twice = 0;
  std::optional<std::uint64_t> gtt;
  std::string pdev, client_id;
  for (const auto record : fdinfo | std::views::split('\n')) {
    const std::string_view line(record.begin(), record.end());
    std::istringstream fields{std::string(line)};
    std::string key, value, unit;
    if (!(fields >> key >> value))
      continue;
    if (key == "drm-driver:") {
      wanted = value.starts_with(driver);
    } else if (key == "drm-pdev:") {
      pdev = value;
    } else if (key == "drm-client-id:") {
      client_id = value;
    } else if (key == total_key || key == twice_key) {
      std::uint64_t amount = 0;
      std::istringstream number(value);
      if (!(number >> amount))
        continue;
      fields >> unit;
      const int shift = unit == "KiB" ? 10 : unit == "MiB" ? 20 : 0;
      const std::uint64_t bytes =
          amount > (std::numeric_limits<std::uint64_t>::max() >> shift)
              ? std::numeric_limits<std::uint64_t>::max()
              : amount << shift;
      if (key == total_key)
        gtt = bytes;
      else
        twice = bytes;
    }
  }
  if (!wanted || !gtt)
    return std::nullopt;
  return DrmClientGtt{
      .client = client_id.empty() ? std::string() : pdev + "/" + client_id,
      .bytes = *gtt > twice ? *gtt - twice : 0};
}

}  // namespace

std::optional<DrmClientGtt> DrmFdinfoGtt(std::string_view fdinfo) {
  return DrmFdinfo(fdinfo, "amdgpu", "drm-total-gtt:");
}

std::optional<DrmClientGtt> DrmFdinfoNpu(std::string_view fdinfo) {
  // The total has the heap for instruction streams and also what is allocated
  // in it.
  return DrmFdinfo(fdinfo, "amdxdna",
                   "drm-total-memory:", "amdxdna_accel_driver-heap-alloc:");
}

std::optional<bool> GttChargedToCgroup(const GttChargeReading& baseline,
                                       const GttChargeReading& now) {
  if (now.process_gtt < baseline.process_gtt ||
      now.process_gtt - baseline.process_gtt < kGttChargeProbeBytes)
    return std::nullopt;
  const std::uint64_t grown = now.process_gtt - baseline.process_gtt;
  const std::uint64_t charged = now.cgroup_other > baseline.cgroup_other
                                    ? now.cgroup_other - baseline.cgroup_other
                                    : 0;
  return charged >= grown / 2;
}

namespace {

struct MeminfoKiB {
  std::optional<std::uint64_t> available;
  std::uint64_t cma_free = 0;
  std::uint64_t cma_total = 0;
  std::uint64_t file = 0;
  std::uint64_t total = 0;
};

std::uint64_t SaturatingAdd(std::uint64_t value, std::uint64_t amount) {
  constexpr auto max = std::numeric_limits<std::uint64_t>::max();
  return value > max - amount ? max : value + amount;
}

MeminfoKiB ParseMeminfoKiB(std::string_view meminfo) {
  MeminfoKiB result;
  for (const auto record : meminfo | std::views::split('\n')) {
    const std::string_view line(record.begin(), record.end());
    constexpr std::string_view kKeys[] = {
        "MemAvailable:", "CmaFree:", "CmaTotal:", "MemTotal:", "(file):"};
    if (std::ranges::none_of(kKeys, [&](std::string_view key) {
          return line.find(key) != std::string_view::npos;
        }))
      continue;
    std::istringstream fields{std::string(line)};
    std::string key;
    std::uint64_t kib = 0;
    if (!(fields >> key >> kib))
      continue;
    if (key == "MemAvailable:")
      result.available = kib;
    else if (key == "CmaFree:")
      result.cma_free = kib;
    else if (key == "CmaTotal:")
      result.cma_total = kib;
    else if (key == "Active(file):" || key == "Inactive(file):")
      result.file = SaturatingAdd(result.file, kib);
    else if (key == "MemTotal:")
      result.total = kib;
  }
  return result;
}

std::uint64_t KiBToBytes(std::uint64_t kib) {
  constexpr auto max_bytes = std::numeric_limits<std::uint64_t>::max();
  return kib > max_bytes / 1024 ? max_bytes : kib * 1024;
}

std::uint64_t SaturatingSubtract(std::uint64_t value, std::uint64_t amount) {
  return value > amount ? value - amount : 0;
}

// The page cache that can sit in CMA pages: what the CMA area holds beyond
// its free pages, at most all page cache. In any unit.
std::uint64_t CmaPageCache(std::uint64_t cma_area, std::uint64_t cma_free,
                           std::uint64_t file) {
  return std::min(file, SaturatingSubtract(cma_area, cma_free));
}

// The available memory that lives in CMA pages: free CMA pages and the page
// cache in the others.
std::uint64_t CmaCounted(const HostMemorySample& sample) {
  return SaturatingAdd(sample.cma_free, CmaPageCacheBytes(sample));
}

// The most free CMA pages this process has seen, in bytes: at least the size
// of a CMA area that CmaTotal does not count, as KHO scratch.
std::atomic<std::uint64_t>& LargestCmaFreeSeen() {
  static std::atomic<std::uint64_t> largest{0};
  return largest;
}

std::uint64_t ObserveCmaFree(std::uint64_t cma_free) {
  auto& largest = LargestCmaFreeSeen();
  std::uint64_t seen = largest.load(std::memory_order_relaxed);
  while (seen < cma_free && !largest.compare_exchange_weak(
                                seen, cma_free, std::memory_order_relaxed)) {
  }
  return std::max(seen, cma_free);
}

}  // namespace

std::uint64_t CmaPageCacheBytes(const HostMemorySample& sample) {
  return CmaPageCache(sample.cma_area, sample.cma_free, sample.file);
}

std::optional<std::uint64_t> MeminfoAvailableBytes(std::string_view meminfo) {
  const auto kib = ParseMeminfoKiB(meminfo);
  if (!kib.available)
    return std::nullopt;
  // The fields can exceed the byte range while their difference still fits.
  const std::uint64_t cma_cache = CmaPageCache(
      std::max(kib.cma_total, kib.cma_free), kib.cma_free, kib.file);
  return KiBToBytes(SaturatingSubtract(*kib.available,
                                       SaturatingAdd(kib.cma_free, cma_cache)));
}

bool ProcMeminfoIsLxcfs(std::string_view mountinfo) {
  for (const auto record : mountinfo | std::views::split('\n')) {
    const std::string_view line(record.begin(), record.end());
    // "<id> <parent> <dev> <root> <mount point> <options> [tags] - <type>
    // <source> <super options>"
    const auto separator = line.find(" - ");
    if (separator == std::string_view::npos)
      continue;
    std::istringstream mount{std::string(line.substr(0, separator))};
    std::istringstream kind{std::string(line.substr(separator + 3))};
    std::string id, parent, dev, root, point, type, source;
    if (!(mount >> id >> parent >> dev >> root >> point) ||
        point != "/proc/meminfo" || !(kind >> type >> source))
      continue;
    if (type == "fuse.lxcfs" || (type.starts_with("fuse") && source == "lxcfs"))
      return true;
  }
  return false;
}

std::optional<HostMemorySample> MeminfoSample(std::string_view meminfo) {
  const auto kib = ParseMeminfoKiB(meminfo);
  if (!kib.available)
    return std::nullopt;
  return HostMemorySample{
      .available = KiBToBytes(*kib.available),
      .cma_free = KiBToBytes(kib.cma_free),
      .cma_area = KiBToBytes(std::max(kib.cma_total, kib.cma_free)),
      .file = KiBToBytes(kib.file),
      .total = KiBToBytes(kib.total)};
}

namespace {

std::optional<std::uint64_t> ReadNumber(const std::filesystem::path& path) {
  std::ifstream file(path);
  std::uint64_t value = 0;
  if (file >> value)
    return value;
  return std::nullopt;
}

struct GttFigures {
  std::uint64_t total = 0;
  std::uint64_t used = 0;
  std::uint64_t vram_total = 0;
};

// The DRM device with the largest GTT pool: the integrated GPU on the APUs
// Gufo targets, also beside a discrete card. Found once; the figures are read
// on every call.
std::optional<GttFigures> ReadGttFigures() {
  static const std::optional<std::filesystem::path> device =
      []() -> std::optional<std::filesystem::path> {
    std::error_code ec;
    std::vector<std::filesystem::path> cards;
    for (const auto& entry :
         std::filesystem::directory_iterator("/sys/class/drm", ec)) {
      const auto name = entry.path().filename().string();
      if (name.starts_with("card") && name.find('-') == std::string::npos)
        cards.push_back(entry.path() / "device");
    }
    std::ranges::sort(cards);
    std::optional<std::filesystem::path> largest;
    std::uint64_t largest_total = 0;
    for (const auto& card : cards)
      if (const auto total =
              ReadNumber(card / "mem_info_gtt_total").value_or(0);
          total > largest_total) {
        largest = card;
        largest_total = total;
      }
    return largest;
  }();
  if (!device)
    return std::nullopt;
  const auto total = ReadNumber(*device / "mem_info_gtt_total");
  const auto used = ReadNumber(*device / "mem_info_gtt_used");
  if (!total || !used || *total == 0)
    return std::nullopt;
  return GttFigures{*total, *used,
                    ReadNumber(*device / "mem_info_vram_total").value_or(0)};
}

// Duplicated descriptors share a client and count once, as the DRM usage
// stats contract asks.
std::uint64_t ProcessBytes(
    std::optional<DrmClientGtt> (*read)(std::string_view fdinfo)) {
  std::uint64_t total = 0;
  std::vector<std::string> clients;
  std::error_code ec;
  for (const auto& entry :
       std::filesystem::directory_iterator("/proc/self/fdinfo", ec)) {
    std::ifstream file(entry.path());
    std::ostringstream text;
    text << file.rdbuf();
    const auto gtt = read(text.view());
    if (!gtt)
      continue;
    if (!gtt->client.empty()) {
      if (std::ranges::find(clients, gtt->client) != clients.end())
        continue;
      clients.push_back(gtt->client);
    }
    total = total > std::numeric_limits<std::uint64_t>::max() - gtt->bytes
                ? std::numeric_limits<std::uint64_t>::max()
                : total + gtt->bytes;
  }
  return total;
}

}  // namespace

std::uint64_t ReadProcessGttBytes() {
  return ProcessBytes(DrmFdinfoGtt);
}

std::uint64_t ReadProcessNpuBytes() {
  return ProcessBytes(DrmFdinfoNpu);
}

namespace {

// Whether this kernel charges the process's GTT to its memory cgroup, from
// the growth since the first reading. Readings are taken only when GTT use
// moved since the last one, so a settled server reads no fdinfo, and the
// answer is kept once known.
class GttChargeProbe {
public:
  std::optional<bool> Observe(std::uint64_t gtt_used,
                              std::optional<std::uint64_t> other) {
    const std::lock_guard lock(mutex_);
    if (decided_ || !other)
      return decided_;
    if (last_gtt_used_ && Distance(*last_gtt_used_, gtt_used) < kStepBytes)
      return decided_;
    last_gtt_used_ = gtt_used;
    const GttChargeReading now{.process_gtt = ReadProcessGttBytes(),
                               .cgroup_other = *other};
    // A lower point is the better baseline: GTT freed since says nothing.
    if (!baseline_ || now.process_gtt < baseline_->process_gtt) {
      baseline_ = now;
      return decided_;
    }
    decided_ = GttChargedToCgroup(*baseline_, now);
    return decided_;
  }

private:
  static constexpr std::uint64_t kStepBytes = std::uint64_t{256} << 20;
  static std::uint64_t Distance(std::uint64_t a, std::uint64_t b) {
    return a > b ? a - b : b - a;
  }
  std::mutex mutex_;
  std::optional<std::uint64_t> last_gtt_used_;
  std::optional<GttChargeReading> baseline_;
  std::optional<bool> decided_;
};

GttChargeProbe& ProcessGttChargeProbe() {
  static GttChargeProbe probe;
  return probe;
}

}  // namespace

HostMemorySample SampleHostMemory() {
  std::ifstream meminfo("/proc/meminfo");
  std::ostringstream meminfo_text;
  meminfo_text << meminfo.rdbuf();
  const auto parsed = MeminfoSample(meminfo_text.view());
  HostMemorySample sample =
      parsed ? *parsed
             : HostMemorySample{.available = platform::AvailableMemoryBytes()};
  // KHO scratch is CMA that CmaTotal leaves out; the most of it seen free
  // bounds its size from below (#2096).
  sample.cma_area = std::max(sample.cma_area, ObserveCmaFree(sample.cma_free));
  std::ifstream membership("/proc/self/cgroup");
  std::ostringstream membership_text;
  membership_text << membership.rdbuf();
  const auto cgroup =
      ReadCgroupMemory("/sys/fs/cgroup", membership_text.view());
  sample.cgroup_available = cgroup.available;
  sample.cgroup_limit = cgroup.limit;
  sample.cgroup_charged = cgroup.charged;
  sample.cgroup_reclaimable = cgroup.reclaimable;
  sample.outstanding = mem::StateLedger::Process().OutstandingBytes();
  // Without a cgroup limit nothing below reads GTT: the host figures decide.
  if (cgroup.limits.empty())
    return sample;
  // LXCFS reports the container's memory.max as MemTotal, to the KiB. A
  // limit can also equal the host's MemTotal (MemoryMax=100%), so the mount
  // must be LXCFS's too.
  constexpr std::uint64_t kib = 1024;
  if (std::ranges::any_of(cgroup.limits, [&](std::uint64_t limit) {
        return sample.total != 0 && sample.total / kib == limit / kib;
      })) {
    std::ifstream mountinfo("/proc/self/mountinfo");
    std::ostringstream mountinfo_text;
    mountinfo_text << mountinfo.rdbuf();
    sample.meminfo_is_cgroup_view = ProcMeminfoIsLxcfs(mountinfo_text.view());
  }
  if (const auto gtt = ReadGttFigures()) {
    sample.gtt_total = gtt->total;
    sample.gtt_used = gtt->used;
    sample.vram_total = gtt->vram_total;
    sample.gtt_charged =
        ProcessGttChargeProbe().Observe(gtt->used, cgroup.other);
  }
  return sample;
}

namespace {

std::size_t ClampToSize(std::uint64_t bytes) {
  return static_cast<std::size_t>(
      std::min<std::uint64_t>(bytes, std::numeric_limits<std::size_t>::max()));
}

}  // namespace

HostCeilingTerms SnapshotCeilingTerms(const HostMemorySample& sample,
                                      std::uint64_t reserve) {
  constexpr auto unbounded = std::numeric_limits<std::uint64_t>::max();
  HostCeilingTerms terms;
  const bool limited = sample.cgroup_available != unbounded;
  // Session state is GTT, unless a carve-out larger than GTT holds it. Where
  // the kernel does not charge GTT to the cgroup, state promised to sessions
  // takes nothing of the cgroup's room and is budgeted against GTT and the host
  // instead (#2030). Until that is measured, it comes off the cgroup room as
  // well.
  const bool state_outside_cgroup = limited && sample.gtt_charged == false;
  // With a large carve-out, session state lives in VRAM rather than GTT.
  const bool state_in_gtt =
      sample.gtt_total != 0 && sample.vram_total < sample.gtt_total;
  if (!(state_outside_cgroup && state_in_gtt && sample.meminfo_is_cgroup_view))
    terms.host = SaturatingSubtract(
        SaturatingSubtract(sample.available,
                           std::max(CmaCounted(sample), reserve)),
        sample.outstanding);
  if (limited) {
    terms.cgroup = SaturatingSubtract(sample.cgroup_available, reserve);
    if (!state_outside_cgroup)
      terms.cgroup = SaturatingSubtract(terms.cgroup, sample.outstanding);
    // Where /proc/meminfo is the cgroup's own view (LXCFS), the container
    // cannot see memory the host gave others, GTT included, but the GTT
    // figures are global: they keep the budget within what the host still
    // has (#2030). Where the device heap covers host memory, the caches are
    // device pages, which are GTT. Elsewhere they are pinned or managed host
    // memory, which the GTT figures do not count, and the host term sees
    // the host, so free GTT does not bound them (#2159).
    const bool caches_outside_gtt =
        !sample.meminfo_is_cgroup_view && sample.total != 0 &&
        !mem::HeapCoversHost(std::max(sample.gtt_total, sample.vram_total),
                             sample.total);
    if (sample.gtt_total != 0 && !caches_outside_gtt)
      terms.gtt = SaturatingSubtract(
          SaturatingSubtract(
              SaturatingSubtract(sample.gtt_total, sample.gtt_used), reserve),
          state_in_gtt ? sample.outstanding : 0);
  }
  return terms;
}

namespace {

std::uint64_t Smallest(const HostCeilingTerms& terms) {
  return std::min({terms.host, terms.cgroup, terms.gtt});
}

}  // namespace

std::uint64_t PinnableBytes(const HostMemorySample& sample) {
  return Smallest(SnapshotCeilingTerms(sample, 0));
}

std::uint64_t SnapshotBudgetBytes(const HostMemorySample& sample) {
  if (mem::HostReserveConfigured())
    return SnapshotCeilingBytes(sample);
  return PinnableBytes(sample) / 2;
}

std::uint64_t SnapshotCeilingBytes(const HostMemorySample& sample) {
  return Smallest(SnapshotCeilingTerms(sample, mem::HostReserveBytes()));
}

std::uint64_t HostAvailableBytes() {
  return PinnableBytes(SampleHostMemory());
}

std::uint64_t HostReserveShortfallBytes(const HostMemorySample& sample) {
  return SaturatingSubtract(std::max(sample.cma_free, mem::HostReserveBytes()),
                            sample.available);
}

std::string DescribeHostCeilingTerms(const HostMemorySample& sample) {
  constexpr auto unbounded = std::numeric_limits<std::uint64_t>::max();
  const auto reserve = mem::HostReserveBytes();
  const auto terms = SnapshotCeilingTerms(sample, reserve);
  std::string text =
      "host_available_bytes=" + std::to_string(sample.available) +
      " cma_free_bytes=" + std::to_string(sample.cma_free);
  if (sample.cma_area != 0)
    text +=
        " cma_area_bytes=" + std::to_string(sample.cma_area) +
        " cma_page_cache_bytes=" + std::to_string(CmaPageCacheBytes(sample));
  if (sample.cgroup_available != unbounded) {
    text +=
        " cgroup_available_bytes=" + std::to_string(sample.cgroup_available) +
        " cgroup_limit_bytes=" + std::to_string(sample.cgroup_limit) +
        " cgroup_charged_bytes=" + std::to_string(sample.cgroup_charged) +
        " cgroup_reclaimable_bytes=" +
        std::to_string(sample.cgroup_reclaimable) +
        " meminfo_total_bytes=" + std::to_string(sample.total) +
        " meminfo_cgroup_view=" +
        (sample.meminfo_is_cgroup_view ? "yes" : "no");
    if (sample.gtt_total != 0)
      text += " gtt_total_bytes=" + std::to_string(sample.gtt_total) +
              " gtt_used_bytes=" + std::to_string(sample.gtt_used) +
              " vram_total_bytes=" + std::to_string(sample.vram_total);
    text += std::string(" gtt_charged=") + (!sample.gtt_charged   ? "unknown"
                                            : *sample.gtt_charged ? "yes"
                                                                  : "no");
  }
  text += " outstanding_state_bytes=" + std::to_string(sample.outstanding) +
          " host_reserve_bytes=" + std::to_string(reserve);
  const auto term = [&](const char* name, std::uint64_t value) {
    if (value != unbounded)
      text += std::string(" ") + name + "=" + std::to_string(value);
  };
  term("host_term_bytes", terms.host);
  term("cgroup_term_bytes", terms.cgroup);
  term("gtt_term_bytes", terms.gtt);
  return text;
}

std::string DescribeHostMemory(const HostMemorySample& sample) {
  return DescribeHostCeilingTerms(sample) +
         " host_ceiling_bytes=" + std::to_string(SnapshotCeilingBytes(sample));
}

std::size_t HostSnapshotBudgetBytes() {
  return ClampToSize(SnapshotBudgetBytes(SampleHostMemory()));
}

namespace {

struct CeilingSampleRecord {
  std::mutex mutex;
  std::optional<HostMemorySample> sample;
};

CeilingSampleRecord& LastCeilingSample() {
  static CeilingSampleRecord record;
  return record;
}

}  // namespace

std::size_t HostSnapshotCeilingBytes() {
  const auto sample = SampleHostMemory();
  {
    auto& record = LastCeilingSample();
    const std::lock_guard lock(record.mutex);
    record.sample = sample;
  }
  return ClampToSize(SnapshotCeilingBytes(sample));
}

std::optional<HostMemorySample> LastSnapshotCeilingSample() {
  auto& record = LastCeilingSample();
  const std::lock_guard lock(record.mutex);
  return record.sample;
}
}  // namespace gufo::ext
