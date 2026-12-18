#include "src/platform/os/cpu_topology.hpp"

#include <algorithm>
#include <string>

#if defined(__linux__)
#include <dirent.h>
#include <sched.h>

#include <cstdio>
#include <cstdlib>
#endif

namespace gufo::platform {

#if defined(__linux__)

namespace {

// The CPUs in a cache's shared_cpu_list, e.g. "0-7,16-23".
std::vector<int> SharedCpus(const std::string& path) {
  std::vector<int> out;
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

// The first line of a small sysfs file, without its newline.
std::string ReadLine(const std::string& path) {
  std::string out;
  std::FILE* f = std::fopen(path.c_str(), "r");
  if (f == nullptr)
    return out;
  for (int c = std::fgetc(f); c != EOF && c != '\n'; c = std::fgetc(f))
    out.push_back(char(c));
  std::fclose(f);
  return out;
}

// The CPUs that share `cpu`'s last-level cache: the data or unified cache
// with the highest level, which need not be index3.
std::vector<int> SharedLastLevelCache(const std::string& root, int cpu) {
  const std::string dir = root + "/cpu" + std::to_string(cpu) + "/cache/index";
  int best = 0;
  std::string list;
  for (int i = 0;; ++i) {
    const std::string index = dir + std::to_string(i);
    const std::string level = ReadLine(index + "/level");
    if (level.empty())
      break;
    const int value = std::atoi(level.c_str());
    if (value > best && ReadLine(index + "/type") != "Instruction") {
      best = value;
      list = index + "/shared_cpu_list";
    }
  }
  return list.empty() ? std::vector<int>() : SharedCpus(list);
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
  return LastLevelCacheGroups(AllowedCpus(), "/sys/devices/system/cpu");
}

std::vector<std::vector<int>> LastLevelCacheGroups(
    const std::vector<int>& allowed, const std::string& root) {
  std::vector<std::vector<int>> groups;
  for (const int cpu : allowed) {
    if (std::any_of(groups.begin(), groups.end(), [&](const auto& group) {
          return std::find(group.begin(), group.end(), cpu) != group.end();
        }))
      continue;
    std::vector<int> group;
    for (const int c : SharedLastLevelCache(root, cpu))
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

bool PinProcess(const std::vector<int>& cpus) noexcept {
  cpu_set_t set;
  CPU_ZERO(&set);
  for (const int c : cpus)
    if (c >= 0 && c < CPU_SETSIZE)
      CPU_SET(c, &set);
  if (CPU_COUNT(&set) == 0)
    return false;
  DIR* tasks = opendir("/proc/self/task");
  if (tasks == nullptr)
    return false;
  bool ok = true;
  while (const dirent* entry = readdir(tasks)) {
    const int tid = std::atoi(entry->d_name);
    if (tid > 0)
      ok = sched_setaffinity(tid, sizeof(set), &set) == 0 && ok;
  }
  closedir(tasks);
  return ok;
}

#else

std::vector<int> AllowedCpus() {
  return {};
}

std::vector<std::vector<int>> LastLevelCacheGroups() {
  return {};
}

std::vector<std::vector<int>> LastLevelCacheGroups(const std::vector<int>&,
                                                   const std::string&) {
  return {};
}

bool PinCurrentThread(const std::vector<int>&) noexcept {
  return false;
}

bool PinProcess(const std::vector<int>&) noexcept {
  return false;
}

#endif

}  // namespace gufo::platform
