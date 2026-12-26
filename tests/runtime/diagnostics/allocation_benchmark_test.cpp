#include "src/runtime/diagnostics/allocation_benchmark.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string_view>

namespace {

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
  gufo::diagnostics::AllocationBenchmarkOptions options;
  options.working_set_bytes = {4ULL * 1024ULL * 1024ULL};
  options.warmup = 1;
  options.repetitions = 2;
  options.transfer_chunk_bytes = 1ULL * 1024ULL * 1024ULL;

  const auto measured = gufo::diagnostics::MeasureHipAllocation(options);
  Expect(measured.page_size_bytes != 0, "page size reported");
  Expect(measured.paths.size() == 5, "all five allocation paths reported");
  for (const auto& path : measured.paths) {
    if (path.status != "completed") {
      Expect(path.status == "unsupported" || path.status == "unavailable",
             "path has a bounded terminal status");
      Expect(!path.reason.empty(), "non-completed path has a reason");
      continue;
    }
    Expect(path.checksum_verified, "completed path checksum verified");
    // The phases that the report's verdict asks for.
    for (const std::string_view name :
         {"allocation", "first_gpu_touch_read", "warm_gpu_read",
          "warm_gpu_write", "teardown"}) {
      const auto phase = std::ranges::find_if(
          path.phases, [&](const auto& found) { return found.name == name; });
      Expect(phase != path.phases.end(), name);
      if (name == "allocation" || name == "teardown")
        Expect(phase->raw_repetitions.size() == options.repetitions, name);
    }
  }
  std::cout << "HIP allocation diagnostic tests passed.\n";
  return 0;
}
