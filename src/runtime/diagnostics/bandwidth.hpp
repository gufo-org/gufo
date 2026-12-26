#ifndef GUFO_CORE_DIAGNOSTICS_BANDWIDTH_HPP_
#define GUFO_CORE_DIAGNOSTICS_BANDWIDTH_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gufo::diagnostics {

// The statistics, the report and the CPU paths are in Rust
// (`diagnostic_artifacts/`), except for the loop of `cpu_read`.
struct BandwidthOptions {
  std::uint32_t warmup{3};
  std::uint32_t repetitions{10};  // Minimum measured iterations per path.
  std::uint32_t duration_ms{2000};
  std::size_t working_set_bytes{256ULL * 1024ULL * 1024ULL};  // 256 MiB
};

struct BandwidthPathResult {
  std::string path_name;        // e.g. "hip_h2d"
  std::string allocation_type;  // e.g. "hip_device_memory"
  std::size_t working_set_bytes{0};
  std::uint32_t warmup_runs{0};
  std::uint64_t repetitions{0};  // Actual measured iterations.
  double elapsed_ms{0.0};        // Measured loop wall time, excluding warmup.
  std::vector<double> raw_repetitions_gbps;
  bool sentinel_verified{true};
  std::string status{"completed"};  // "completed", "unsupported", "unavailable"
  std::string reason;
};

// The sum of `size` bytes, the loop that `cpu_read` times. It is C++ because
// the same loop in Rust reads a quarter slower, and results would no longer
// compare with earlier ones.
[[nodiscard]] std::uint64_t ReadMemory(const std::uint8_t* data,
                                       std::size_t size) noexcept;

[[nodiscard]] std::vector<BandwidthPathResult> MeasureHipBandwidth(
    const BandwidthOptions& options);

}  // namespace gufo::diagnostics

#endif  // GUFO_CORE_DIAGNOSTICS_BANDWIDTH_HPP_
