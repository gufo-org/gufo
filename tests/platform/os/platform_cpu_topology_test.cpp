#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "src/platform/os/cpu_topology.hpp"

#if defined(__linux__)

namespace {

// Checks stay active under NDEBUG: several conditions carry the call under
// test.
void Require(bool ok, const char* condition, int line) {
  if (!ok) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, condition);
    std::exit(1);
  }
}
#define CHECK(condition) Require((condition), #condition, __LINE__)

namespace fs = std::filesystem;
using Groups = std::vector<std::vector<int>>;

struct Cache {
  int level;
  const char* type;
};

// A sysfs CPU directory under `root`: every CPU in `cpus` lists `caches` as
// index0, index1, ... in that order, and shared[n][i] is the shared_cpu_list
// of cpus[n]'s index i.
void Write(const fs::path& root, const std::vector<int>& cpus,
           const std::vector<Cache>& caches,
           const std::vector<std::vector<std::string>>& shared) {
  for (std::size_t n = 0; n < cpus.size(); ++n)
    for (std::size_t i = 0; i < caches.size(); ++i) {
      const fs::path dir = root / ("cpu" + std::to_string(cpus[n])) / "cache" /
                           ("index" + std::to_string(i));
      fs::create_directories(dir);
      std::ofstream(dir / "level") << caches[i].level << '\n';
      std::ofstream(dir / "type") << caches[i].type << '\n';
      std::ofstream(dir / "shared_cpu_list") << shared[n][i] << '\n';
    }
}

}  // namespace

int main() {
  using gufo::platform::LastLevelCacheGroups;
  const fs::path base =
      fs::temp_directory_path() /
      ("gufo_cpu_topology_test_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  const std::vector<int> cpus = {0, 1, 2, 3};
  // Private L1 and L2 per pair, L3 per pair of pairs: index3 is the L3.
  const std::vector<Cache> usual = {
      {1, "Data"}, {1, "Instruction"}, {2, "Unified"}, {3, "Unified"}};
  const std::vector<std::vector<std::string>> usual_lists = {
      {"0-1", "0-1", "0-1", "0-1"},
      {"0-1", "0-1", "0-1", "0-1"},
      {"2-3", "2-3", "2-3", "2-3"},
      {"2-3", "2-3", "2-3", "2-3"}};
  {
    const fs::path root = base / "usual";
    Write(root, cpus, usual, usual_lists);
    CHECK(
        (LastLevelCacheGroups(cpus, root.string()) == Groups{{0, 1}, {2, 3}}));
    // Only allowed CPUs are grouped.
    CHECK((LastLevelCacheGroups({1, 2, 3}, root.string()) ==
           Groups{{1}, {2, 3}}));
  }
  {
    // L3 at index2 and L2 at index3: the level decides, not the index.
    const fs::path root = base / "reordered";
    Write(root, cpus,
          {{1, "Data"}, {1, "Instruction"}, {3, "Unified"}, {2, "Unified"}},
          {{"0", "0", "0-3", "0-1"},
           {"1", "1", "0-3", "0-1"},
           {"2", "2", "0-3", "2-3"},
           {"3", "3", "0-3", "2-3"}});
    CHECK((LastLevelCacheGroups(cpus, root.string()) == Groups{{0, 1, 2, 3}}));
  }
  {
    // No L3: the L2 is the last level.
    const fs::path root = base / "no-l3";
    Write(root, cpus, {{1, "Data"}, {1, "Instruction"}, {2, "Unified"}},
          {{"0", "0", "0-1"},
           {"1", "1", "0-1"},
           {"2", "2", "2-3"},
           {"3", "3", "2-3"}});
    CHECK(
        (LastLevelCacheGroups(cpus, root.string()) == Groups{{0, 1}, {2, 3}}));
  }
  {
    // An instruction cache at the highest level does not hold data.
    const fs::path root = base / "instruction";
    Write(root, cpus, {{1, "Data"}, {2, "Unified"}, {3, "Instruction"}},
          {{"0", "0-1", "0-3"},
           {"1", "0-1", "0-3"},
           {"2", "2-3", "0-3"},
           {"3", "2-3", "0-3"}});
    CHECK(
        (LastLevelCacheGroups(cpus, root.string()) == Groups{{0, 1}, {2, 3}}));
  }
  {
    // A list with ranges and single CPUs.
    const fs::path root = base / "lists";
    Write(root, {0, 1, 2, 3, 4, 5}, {{3, "Unified"}},
          {{"0-1,4"}, {"0-1,4"}, {"2-3,5"}, {"2-3,5"}, {"0-1,4"}, {"2-3,5"}});
    CHECK((LastLevelCacheGroups({0, 1, 2, 3, 4, 5}, root.string()) ==
           Groups{{0, 1, 4}, {2, 3, 5}}));
  }
  // Unknown topology: no groups.
  CHECK(LastLevelCacheGroups(cpus, (base / "absent").string()).empty());
  {
    const fs::path root = base / "partial";
    Write(root, {0, 1}, usual, {usual_lists[0], usual_lists[1]});
    CHECK(LastLevelCacheGroups(cpus, root.string()).empty());
  }
  fs::remove_all(base);
  std::puts("platform_cpu_topology_test: ok");
  return 0;
}

#else

int main() {
  return 77;  // the topology is read from sysfs, on Linux only
}

#endif
