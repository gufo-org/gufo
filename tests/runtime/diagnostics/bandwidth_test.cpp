#include "src/runtime/diagnostics/bandwidth.hpp"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

#include "gufo/cli.h"
#include "src/cli/diagnose/diagnose.h"
#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/diagnostics/artifact_validator.hpp"
#include "src/runtime/diagnostics/machine_inventory.hpp"

namespace {

void Expect(bool condition, std::string_view msg) {
  if (!condition) {
    std::cerr << "Assertion failed: " << msg << "\n";
    std::exit(1);
  }
}

std::filesystem::path FindFixturesRoot() {
#ifdef TEST_FIXTURES_DIR
  if (std::filesystem::exists(TEST_FIXTURES_DIR)) {
    return TEST_FIXTURES_DIR;
  }
#endif
  const std::array<std::filesystem::path, 3> paths = {
      "tests/fixtures/diagnostics",
      "../tests/fixtures/diagnostics",
      "../../tests/fixtures/diagnostics",
  };
  for (const auto& path : paths) {
    if (std::filesystem::exists(path)) {
      return path;
    }
  }
  return "tests/fixtures/diagnostics";
}

void TestCpuBandwidthCorrectness() {
  gufo::diagnostics::BandwidthOptions opts;
  opts.backends = {"cpu"};
  opts.warmup = 1;
  opts.repetitions = 3;
  opts.duration_ms = 0;
  opts.working_set_bytes = 16ULL * 1024ULL * 1024ULL;  // 16 MiB for fast test

  const auto results = gufo::diagnostics::MeasureCpuBandwidth(opts);
  Expect(results.size() == 3,
         "Expected 3 CPU bandwidth paths (copy, read, write)");

  for (const auto& r : results) {
    Expect(r.backend == "cpu", "Backend is cpu");
    Expect(r.sentinel_verified, "Sentinel bytes verified");
    Expect(r.status == "completed", "Status is completed");
    Expect(r.raw_repetitions_gbps.size() == 3, "Recorded 3 repetitions");
    Expect(r.median_gbps > 0.0, "Median GB/s > 0");
    Expect(r.min_gbps <= r.median_gbps, "min <= median");
    Expect(r.median_gbps <= r.max_gbps, "median <= max");
    Expect(r.p95_gbps >= r.median_gbps, "p95 >= median");
  }
}

void TestBandwidthReportJsonStructure() {
  const auto machine = gufo::diagnostics::CollectMachineSummary();

  gufo::diagnostics::BandwidthOptions opts;
  opts.backends = {"cpu"};
  opts.warmup = 1;
  opts.repetitions = 2;
  opts.duration_ms = 0;
  opts.working_set_bytes = 8ULL * 1024ULL * 1024ULL;

  const auto report =
      gufo::diagnostics::RunBandwidthBenchmark(opts, machine.fingerprint_id);
  const std::string json = report.ToJson();

  Expect(json.find("\"schemaVersion\": \"1.0.0\"") != std::string::npos,
         "Has schemaVersion");
  Expect(json.find("\"fingerprintId\": \"" + machine.fingerprint_id + "\"") !=
             std::string::npos,
         "Has matching fingerprintId");
  Expect(json.find("\"paths\":") != std::string::npos, "Has paths array");
  Expect(json.find("\"cpu_copy\"") != std::string::npos, "Has cpu_copy path");
  Expect(json.find("\"rawRepetitionsGbps\":") != std::string::npos,
         "Has rawRepetitionsGbps");

  // Validate artifact
  const auto val_res = gufo::diagnostics::ValidateArtifactContent(json);
  Expect(val_res.is_valid, "BandwidthReport JSON is valid artifact");
}

void TestBandwidthDuration() {
  gufo::diagnostics::BandwidthOptions opts;
  opts.backends = {"cpu"};
  opts.working_set_bytes = 1 << 20;
  opts.warmup = 1;
  opts.repetitions = 2;
  for (const auto duration_ms : {1U, 30U}) {
    opts.duration_ms = duration_ms;
    for (const auto& path : gufo::diagnostics::MeasureCpuBandwidth(opts)) {
      Expect(path.elapsed_ms >= duration_ms, "requested duration is measured");
      Expect(path.repetitions >= opts.repetitions &&
                 path.raw_repetitions_gbps.size() == path.repetitions,
             "artifact reports actual iteration count");
      Expect(path.sentinel_verified && path.median_gbps > 0,
             "sustained transfers retain correctness");
    }
  }
}

void TestArtifactValidation() {
  using gufo::diagnostics::ValidateArtifactContent;
  // A fixed artifact: IDs written earlier stay valid.
  const std::string fingerprint_id =
      "9bbc52a6d2d19ed6e6e2c6554aa1482e3ce7db7aa4cc3eb0ac31b8755526fa09";
  const std::string valid = R"json({
  "schemaVersion": "1.0.0",
  "fingerprintId": ")json" + fingerprint_id +
                            R"json(",
  "canonical": {
  "cppStandard": "C++20",
  "cpuArchitecture": "x86_64",
  "cpuLogicalCores": 32,
  "cpuModel": "a \"quoted\" CPU",
  "cpuPhysicalCores": 16,
  "cxxCompiler": "GCC 16.2.0",
  "gpuArchitecture": "gfx1151",
  "gpuComputeUnits": 40,
  "gpuDriver": "amdgpu",
  "gpuName": "GPU",
  "gpuPciId": "1002:1586",
  "kernelRelease": "7.3.7",
  "memoryTotalBytes": 132566831104,
  "memoryType": "LPDDR5X (Unified)",
  "rocmVersion": "10.1.0",
  "schemaVersion": "1.0.0"
}
}
)json";
  Expect(ValidateArtifactContent(valid).is_valid,
         "escaped canonical fields validate");
  for (const auto& text : {valid + "garbage", valid.substr(0, valid.size() - 3),
                           std::string("[]"), std::string("null")})
    Expect(!ValidateArtifactContent(text).is_valid,
           "malformed artifact rejected");
  auto root = gufo::json::parse(valid);
  root["fingerprintId"] = std::string(64, 'z');
  Expect(!ValidateArtifactContent(root.dump()).is_valid,
         "non-hex SHA rejected");
  root = gufo::json::parse(valid);
  root["schemaVersion"] = 1;
  Expect(!ValidateArtifactContent(root.dump()).is_valid, "wrong type rejected");
  root = gufo::json::parse(valid);
  root["canonical"]["cpuLogicalCores"] = -1;
  Expect(!ValidateArtifactContent(root.dump()).is_valid,
         "negative core count rejected");
  root = gufo::json::parse(valid);
  root["canonical"]["cpuLogicalCores"] = 4294967296.0;
  Expect(!ValidateArtifactContent(root.dump()).is_valid,
         "overflowing core count rejected");
  root = gufo::json::parse(valid);
  root["cpuModel"] = "spoofed value outside canonical";
  Expect(ValidateArtifactContent(root.dump()).is_valid,
         "only canonical fields are hashed");
  root["canonical"]["cpuModel"] = "tampered";
  Expect(!ValidateArtifactContent(root.dump()).is_valid,
         "tampered canonical field rejected");
  root = gufo::json::Value::object();
  root["nested"] = gufo::json::parse(valid);
  Expect(!ValidateArtifactContent(root.dump()).is_valid,
         "nested required fields rejected");
  root = gufo::json::parse(valid);
  root.append_member("fingerprintId", fingerprint_id);
  Expect(!ValidateArtifactContent(root.dump()).is_valid,
         "duplicate key rejected");
  root = gufo::json::parse(valid);
  root["canonical"] = "not an object";
  Expect(!ValidateArtifactContent(root.dump()).is_valid,
         "canonical must be an object");
  root = gufo::json::Value::object();
  root["schemaVersion"] = "1.0.0";
  root["fingerprintId"] = fingerprint_id;
  Expect(!ValidateArtifactContent(root.dump()).is_valid,
         "a schema and hash alone are not an artifact");
  root = gufo::json::parse(valid);
  root["artifactType"] = "unknown";
  Expect(!ValidateArtifactContent(root.dump()).is_valid,
         "unknown artifact type rejected");
}

void TestSchemaFileExists() {
  const auto schema_path = FindFixturesRoot() / "bandwidth_schema.json";
  Expect(std::filesystem::exists(schema_path),
         "bandwidth_schema.json fixture exists");
  std::ifstream f(schema_path);
  Expect(f.is_open(), "Can open bandwidth_schema.json");
  std::string line;
  std::getline(f, line);
  Expect(!line.empty(), "bandwidth_schema.json is non-empty");
}

}  // namespace

// Reports name the build that wrote them: its revision and the compiler CMake
// detected, never fixed historical values (issue #1617).
void TestBuildProvenance() {
  const std::string revision = GUFO_TEST_EXPECTED_REVISION;
  const std::string compiler = GUFO_TEST_EXPECTED_CXX_COMPILER;
  Expect(gufo::diagnostics::BuildRevision() == revision, "build revision");
  Expect(gufo::diagnostics::BuildCompiler() == compiler, "build compiler");

  const gufo::diagnostics::MachineHost host;
  const auto text = [](GufoMachineBytes bytes) {
    return std::string(reinterpret_cast<const char*>(bytes.data), bytes.len);
  };
  Expect(text(host.View().engine_revision) == revision,
         "diagnose engine revision");
  Expect(text(host.View().cxx_compiler) == compiler, "diagnose compiler");
  Expect(gufo::diagnostics::BandwidthReport{}.engine_revision == revision,
         "bandwidth engine revision");

  const auto machine = gufo::diagnostics::CollectMachineSummary();
  auto fingerprint = gufo::json::parse(machine.fingerprint_json);
  Expect(fingerprint["canonical"]["cxxCompiler"].dump() ==
             gufo::json::Value(compiler).dump(),
         "fingerprint compiler");
}

int main() {
  std::cout << "Running memory bandwidth benchmark test suite...\n";

  TestCpuBandwidthCorrectness();
  TestBandwidthDuration();
  TestBandwidthReportJsonStructure();
  TestSchemaFileExists();
  TestArtifactValidation();
  TestBuildProvenance();

  std::cout << "All memory bandwidth tests passed successfully.\n";
  return 0;
}
