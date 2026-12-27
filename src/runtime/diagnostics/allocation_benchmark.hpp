#ifndef GUFO_CORE_DIAGNOSTICS_ALLOCATION_BENCHMARK_HPP_
#define GUFO_CORE_DIAGNOSTICS_ALLOCATION_BENCHMARK_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gufo::diagnostics {

struct AllocationBenchmarkOptions {
  std::vector<std::size_t> working_set_bytes{64ULL * 1024ULL * 1024ULL};
  std::uint32_t warmup{1};
  std::uint32_t repetitions{5};
  std::size_t transfer_chunk_bytes{64ULL * 1024ULL * 1024ULL};
};

struct AllocationFaultDelta {
  std::uint64_t minor{0};
  std::uint64_t major{0};
};

struct AllocationPhaseResult {
  std::string name;
  std::string operation;
  std::string unit;
  std::string status{"completed"};
  std::string reason;
  std::vector<double> raw_repetitions;
  AllocationFaultDelta faults;
};

struct AllocationPathResult {
  std::string path_name;
  std::string allocation_api;
  std::string flags;
  std::string status{"completed"};
  std::string reason;
  std::string pointer_memory_type;
  std::string residency_evidence;
  std::string placement_inference;
  std::size_t working_set_bytes{0};
  std::uint64_t expected_checksum{0};
  std::uint64_t cpu_checksum{0};
  std::uint64_t gpu_checksum{0};
  bool checksum_verified{false};
  bool managed{false};
  std::vector<AllocationPhaseResult> phases;
};

struct AllocationMeasurement {
  std::uint64_t page_size_bytes{0};
  std::uint64_t huge_pages_total{0};
  std::uint64_t huge_page_size_bytes{0};
  std::vector<AllocationPathResult> paths;
};

// Measures the five kinds of HIP memory for each size; only in a build with
// HIP. The statistics, the verdict and the report are in Rust
// (`diagnostic_artifacts/`).
[[nodiscard]] AllocationMeasurement MeasureHipAllocation(
    const AllocationBenchmarkOptions& options);

}  // namespace gufo::diagnostics

#endif  // GUFO_CORE_DIAGNOSTICS_ALLOCATION_BENCHMARK_HPP_
