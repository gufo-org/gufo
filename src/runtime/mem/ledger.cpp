#include "src/runtime/mem/ledger.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>

#include "src/platform/os/os_info.hpp"

namespace gufo::mem {

namespace {

// `key` minus CmaFree, in bytes: free CMA pages count as free or available
// but hold only movable pages, never GPU memory.
std::optional<std::uint64_t> ParseMeminfo(std::string_view meminfo,
                                          std::string_view wanted) {
  std::optional<std::uint64_t> value_kib;
  std::uint64_t cma_free_kib = 0;
  std::istringstream lines{std::string(meminfo)};
  for (std::string line; std::getline(lines, line);) {
    std::istringstream fields(line);
    std::string key;
    std::uint64_t kib = 0;
    if (!(fields >> key >> kib))
      continue;
    if (key == wanted)
      value_kib = kib;
    else if (key == "CmaFree:")
      cma_free_kib = kib;
  }
  if (!value_kib)
    return std::nullopt;
  return (*value_kib > cma_free_kib ? *value_kib - cma_free_kib : 0) * 1024;
}

std::optional<std::uint64_t> ReadMeminfo(std::string_view wanted) {
  std::ifstream file("/proc/meminfo");
  if (!file)
    return std::nullopt;
  std::ostringstream text;
  text << file.rdbuf();
  return ParseMeminfo(text.str(), wanted);
}

thread_local const HostBudgetTesting* host_budget_testing{};

}  // namespace

std::optional<std::uint64_t> ParseMeminfoAvailable(std::string_view meminfo) {
  return ParseMeminfo(meminfo, "MemAvailable:");
}

std::optional<std::uint64_t> ParseMeminfoFree(std::string_view meminfo) {
  return ParseMeminfo(meminfo, "MemFree:");
}

std::uint64_t HostFreeBytes() {
  if (const auto free = ReadMeminfo("MemFree:"))
    return *free;
  return HostAvailableBytes();
}

std::optional<std::uint64_t> ParseBuddyinfoPageBlocks(
    std::string_view buddyinfo) {
  // "Node 0, zone   Normal  c0 c1 ... c10": counts of free blocks by order.
  constexpr std::size_t kOrder = 9;  // 2 MiB with 4 KiB pages
  std::istringstream lines{std::string(buddyinfo)};
  std::uint64_t bytes = 0;
  bool any = false;
  for (std::string line; std::getline(lines, line);) {
    const auto zone = line.find("zone");
    if (zone == std::string::npos)
      continue;
    std::istringstream fields(line.substr(zone + 4));
    std::string name;
    fields >> name;
    std::uint64_t count = 0;
    for (std::size_t order = 0; fields >> count; ++order)
      if (order >= kOrder)
        bytes += count * (std::uint64_t{4096} << order);
    any = true;
  }
  if (!any)
    return std::nullopt;
  return bytes;
}

std::uint64_t HostFreeFloorBytes() {
  if (host_budget_testing)
    return host_budget_testing->free_floor_bytes;
  static const std::uint64_t background = HostFloorBytes();
  const auto reserve = std::max(kDefaultHostReserveBytes, HostReserveBytes());
  return reserve +
         std::min(background,
                  std::numeric_limits<std::uint64_t>::max() - reserve);
}

bool CanCreatePagesWithoutReclaim(std::uint64_t bytes) {
  const std::uint64_t floor = HostFreeFloorBytes();
  // Blocks to spare beyond the request: 512 MiB.
  constexpr std::uint64_t kMargin = std::uint64_t{256} * kPageBytes;
  const auto free = HostFreeBytes();
  if (free < floor || free - floor < bytes)
    return false;
  std::ifstream file("/proc/buddyinfo");
  if (!file)
    return true;
  std::ostringstream text;
  text << file.rdbuf();
  const auto blocks = ParseBuddyinfoPageBlocks(text.str());
  return !blocks || (*blocks >= kMargin && *blocks - kMargin >= bytes);
}

std::optional<std::uint64_t> ParseVmstatCounter(std::string_view vmstat,
                                                std::string_view name) {
  while (!vmstat.empty()) {
    const auto end = vmstat.find('\n');
    const auto line = vmstat.substr(0, end);
    vmstat = end == std::string_view::npos ? std::string_view{}
                                           : vmstat.substr(end + 1);
    if (line.size() <= name.size() || !line.starts_with(name) ||
        line[name.size()] != ' ')
      continue;
    std::uint64_t value = 0;
    const auto digits = line.substr(name.size() + 1);
    const auto [ptr, ec] =
        std::from_chars(digits.data(), digits.data() + digits.size(), value);
    if (ec != std::errc{} || ptr == digits.data())
      return std::nullopt;
    return value;
  }
  return std::nullopt;
}

std::optional<std::uint64_t> HostRefaultedFileBytes() {
  std::ifstream file("/proc/vmstat");
  if (!file)
    return std::nullopt;
  std::ostringstream text;
  text << file.rdbuf();
  const auto pages = ParseVmstatCounter(text.str(), "workingset_refault_file");
  if (!pages)
    return std::nullopt;
  return *pages * platform::PageSizeBytes();
}

std::uint64_t HostAvailableBytes() {
  if (host_budget_testing)
    return host_budget_testing->available_bytes;
  if (const auto available = ReadMeminfo("MemAvailable:"))
    return *available;
  return platform::AvailableMemoryBytes();
}

UsableBorrow UsableBorrowForHost(std::size_t borrowable) {
  const auto floor = HostFreeFloorBytes();
  return {borrowable ? BorrowableAboveFreeFloor(borrowable,
                                                HostAvailableBytes(), floor)
                     : 0,
          floor};
}

HostBudgetTesting::HostBudgetTesting(std::uint64_t available,
                                     std::uint64_t free_floor) noexcept
    : available_bytes(available),
      free_floor_bytes(free_floor),
      previous_(host_budget_testing) {
  host_budget_testing = this;
}

HostBudgetTesting::~HostBudgetTesting() {
  host_budget_testing = previous_;
}

std::uint64_t HostFloorBytes() {
  const auto memory = platform::QueryHostMemory();
  return BackgroundFloorBytes(memory ? memory->total_bytes : 0);
}

}  // namespace gufo::mem
