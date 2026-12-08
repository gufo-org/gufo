#include "src/platform/os/cpu_topology.hpp"

#include <algorithm>

#if defined(__linux__)
#include <sched.h>

#include <cstdio>
#include <string>
#endif

namespace gufo::platform {

#if defined(__linux__)

namespace {

// The CPUs in `cpu`'s last-level cache's shared_cpu_list, e.g. "0-7,16-23".
std::vector<int> SharedLastLevelCache(int cpu) {
  std::vector<int> out;
  const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                           "/cache/index3/shared_cpu_list";
  std::FILE* f = std::fopen(path.c_str(), "r");
  if (f == nullptr)
    return out;
  int first = 0;
  while (std::fscanf(f, "%d", &first) == 1) {
    int last = first;
    int c = std::fgetc(f);
    if (c == '-' && std::fscanf(f, "%d", &last) == 1)
      c = std::fgetc(f);
    for (int i = std::max(first, 0); i <= last && i < CPU_SETSIZE; ++i)
      out.push_back(i);
    if (c != ',')
      break;
  }
  std::fclose(f);
  return out;
}

}  // namespace

std::vector<int> AllowedCpus() {
  std::vector<int> out;
  cpu_set_t allowed;
  if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0)
    return out;
  for (int c = 0; c < CPU_SETSIZE; ++c)
    if (CPU_ISSET(c, &allowed))
      out.push_back(c);
  return out;
}

std::vector<std::vector<int>> LastLevelCacheGroups() {
  const std::vector<int> allowed = AllowedCpus();
  std::vector<std::vector<int>> groups;
  for (const int cpu : allowed) {
    if (std::any_of(groups.begin(), groups.end(), [&](const auto& group) {
          return std::find(group.begin(), group.end(), cpu) != group.end();
        }))
      continue;
    std::vector<int> group;
    for (const int c : SharedLastLevelCache(cpu))
      if (std::binary_search(allowed.begin(), allowed.end(), c))
        group.push_back(c);
    if (group.empty())
      return {};
    groups.push_back(std::move(group));
  }
  return groups;
}

bool PinCurrentThread(const std::vector<int>& cpus) noexcept {
  cpu_set_t set;
  CPU_ZERO(&set);
  for (const int c : cpus)
    if (c >= 0 && c < CPU_SETSIZE)
      CPU_SET(c, &set);
  return CPU_COUNT(&set) > 0 && sched_setaffinity(0, sizeof(set), &set) == 0;
}

#else

std::vector<int> AllowedCpus() {
  return {};
}

std::vector<std::vector<int>> LastLevelCacheGroups() {
  return {};
}

bool PinCurrentThread(const std::vector<int>&) noexcept {
  return false;
}

#endif

}  // namespace gufo::platform
