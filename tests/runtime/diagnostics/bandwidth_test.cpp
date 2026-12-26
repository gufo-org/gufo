#include "src/runtime/diagnostics/bandwidth.hpp"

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

// Each HIP path runs as often and as long as asked, or says why it did not.
int main() {
  const auto paths = gufo::diagnostics::MeasureHipBandwidth(
      {.warmup = 1,
       .repetitions = 2,
       .duration_ms = 50,
       .working_set_bytes = 1ULL * 1024ULL * 1024ULL});
  Expect(!paths.empty(), "HIP paths are reported");
  for (const auto& path : paths) {
    Expect(!path.path_name.empty(), "a path has a name");
    if (path.status != "completed") {
      Expect(!path.reason.empty(), "an unavailable path has a reason");
      continue;
    }
    Expect(path.sentinel_verified, "sentinel bytes verified");
    Expect(path.raw_repetitions_gbps.size() >= 2 &&
               path.raw_repetitions_gbps.size() == path.repetitions,
           "at least the asked iterations, a sample of each");
    Expect(path.elapsed_ms >= 50.0, "at least the asked time");
    for (const double sample : path.raw_repetitions_gbps)
      Expect(sample > 0.0, "a sample is a speed");
  }
  std::cout << "PASS: " << paths.size() << " HIP bandwidth paths\n";
  return 0;
}
