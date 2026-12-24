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
#include "src/runtime/diagnostics/fingerprint.hpp"
#include "src/runtime/diagnostics/linux_sysfs.hpp"
#include "src/runtime/diagnostics/system_inventory.hpp"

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
  const auto inv = gufo::diagnostics::CollectSystemInventory();
  const auto fp = gufo::diagnostics::GenerateMachineFingerprint(inv);

  gufo::diagnostics::BandwidthOptions opts;
  opts.backends = {"cpu"};
  opts.warmup = 1;
  opts.repetitions = 2;
  opts.duration_ms = 0;
  opts.working_set_bytes = 8ULL * 1024ULL * 1024ULL;

  const auto report = gufo::diagnostics::RunBandwidthBenchmark(opts, fp);
  const std::string json = report.ToJson();

  Expect(json.find("\"schemaVersion\": \"1.0.0\"") != std::string::npos,
         "Has schemaVersion");
  Expect(json.find("\"fingerprintId\": \"" + fp.fingerprint_id + "\"") !=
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

// Fingerprint IDs are SHA-256 digests of the canonical JSON; known answers
// from FIPS 180-4 keep existing IDs stable.
void TestFingerprintSha256() {
  using gufo::diagnostics::ComputeSha256Hex;
  Expect(ComputeSha256Hex("") ==
             "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
         "SHA-256 of empty input");
  Expect(ComputeSha256Hex("abc") ==
             "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
         "SHA-256 of abc");
  Expect(ComputeSha256Hex(
             "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
             "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
         "SHA-256 across two blocks");
}

void TestArtifactValidation() {
  using gufo::diagnostics::ValidateArtifactContent;
  gufo::diagnostics::MachineFingerprint fingerprint;
  fingerprint.canonical.cpu_model = "a \"quoted\" CPU";
  fingerprint.fingerprint_id = fingerprint.canonical.ComputeFingerprintId();
  const auto valid = fingerprint.ToJson();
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
  root.append_member("fingerprintId", fingerprint.fingerprint_id);
  Expect(!ValidateArtifactContent(root.dump()).is_valid,
         "duplicate key rejected");
  root = gufo::json::parse(valid);
  root["canonical"] = "not an object";
  Expect(!ValidateArtifactContent(root.dump()).is_valid,
         "canonical must be an object");
  root = gufo::json::Value::object();
  root["schemaVersion"] = "1.0.0";
  root["fingerprintId"] = fingerprint.fingerprint_id;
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

  std::string reported;
  gufo::cli::CollectMachine(
      gufo::diagnostics::LinuxSysfs(), "platform", true, &reported,
      [](void* context, const GufoCliMachine* machine) {
        const auto& text = machine->engine_revision;
        static_cast<std::string*>(context)->assign(
            reinterpret_cast<const char*>(text.data), text.len);
      });
  Expect(reported == revision, "diagnose engine revision");
  Expect(gufo::diagnostics::BandwidthReport{}.engine_revision == revision,
         "bandwidth engine revision");

  const auto inventory = gufo::diagnostics::CollectSystemInventory();
  Expect(inventory.toolchain.cxx_compiler == compiler, "inventory compiler");
  const auto fingerprint =
      gufo::diagnostics::GenerateMachineFingerprint(inventory);
  Expect(fingerprint.canonical.cxx_compiler == compiler,
         "fingerprint compiler");

  // A different compiler is a different fingerprint.
  auto other = inventory;
  other.toolchain.cxx_compiler = compiler + "-other";
  Expect(gufo::diagnostics::GenerateMachineFingerprint(other).fingerprint_id !=
             fingerprint.fingerprint_id,
         "compiler changes the fingerprint");
}

int main() {
  std::cout << "Running memory bandwidth benchmark test suite...\n";

  TestCpuBandwidthCorrectness();
  TestBandwidthDuration();
  TestBandwidthReportJsonStructure();
  TestSchemaFileExists();
  TestFingerprintSha256();
  TestArtifactValidation();
  TestBuildProvenance();

  std::cout << "All memory bandwidth tests passed successfully.\n";
  return 0;
}
