#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/runtime/hip/detail/hipblaslt_plan_database.hpp"

namespace {

using gufo::hip::detail::HipblasLtPlanDatabase;
using gufo::hip::detail::HipblasLtPlanDatabaseKey;
using gufo::hip::detail::HipblasLtPlanDatabaseLoadStatus;
using gufo::hip::detail::HipblasLtPlanDataType;
using gufo::hip::detail::HipblasLtPlanRecord;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

HipblasLtPlanDatabase MakeDatabase() {
  return {
      .key =
          {
              .hardware_fingerprint = "gfx1151-test",
              .hip_runtime_version = 70203000,
              .hipblaslt_version = 10202,
          },
      .records =
          {
              {
                  .batch_size = 128,
                  .m = 17408,
                  .k = 5120,
                  .data_type = HipblasLtPlanDataType::kBfloat16,
                  .algorithm_id = 42,
                  .algorithm_blob = {1, 2, 3, 4},
                  .workspace_bytes = 4 * 1024 * 1024,
                  .median_nanoseconds = 125000,
                  .solution_name = "solution-42",
                  .kernel_name = "kernel-42",
              },
          },
  };
}

}  // namespace

// The start-up notice: one line telling an operator whether this box runs
// tuned or on heuristics. Every branch is pinned on its exact text.
void TestStartNotice(const std::filesystem::path& database_path) {
  const HipblasLtPlanDatabaseKey box_key{
      .hardware_fingerprint = "gfx1151-prod",
      .hip_runtime_version = 70203000,
      .hipblaslt_version = 10202,
  };
  const auto loaded = gufo::hip::detail::LoadHipblasLtPlanDatabase(
      database_path, MakeDatabase().key);
  Expect(loaded.status == HipblasLtPlanDatabaseLoadStatus::kLoaded,
         "notice fixture loads");
  const auto info = gufo::hip::detail::FormatHipblasLtPlanCacheStart(
      database_path, loaded, box_key);
  Expect(!info.warn, "loaded notice is INFO");
  Expect(info.line == "event=plan_cache loaded path=" + database_path.string() +
                          " records=1 workspace_mib=4",
         "loaded notice text: " + info.line);

  const auto disabled =
      gufo::hip::detail::FormatHipblasLtPlanCacheStart({}, loaded, box_key);
  Expect(disabled.warn, "disabled notice is WARN");
  Expect(disabled.line ==
             "event=plan_cache disabled hint=\"run: tune-plan-cache.sh --out "
             "/opt/gufo/tuning/plans.bin\"",
         "disabled notice text: " + disabled.line);

  auto missing_result = loaded;
  missing_result.status = HipblasLtPlanDatabaseLoadStatus::kNotFound;
  missing_result.error = "plan database not found";
  const auto missing = gufo::hip::detail::FormatHipblasLtPlanCacheStart(
      "/opt/gufo/tuning/plans.bin", missing_result, box_key);
  Expect(missing.warn, "missing notice is WARN");
  Expect(missing.line ==
             "event=plan_cache missing path=/opt/gufo/tuning/plans.bin "
             "hint=\"run: tune-plan-cache.sh --out "
             "/opt/gufo/tuning/plans.bin\"",
         "missing notice text: " + missing.line);

  auto incompatible = loaded;
  incompatible.status = HipblasLtPlanDatabaseLoadStatus::kIncompatible;
  incompatible.error = "hardware or ROCm version mismatch";
  const auto rejected = gufo::hip::detail::FormatHipblasLtPlanCacheStart(
      database_path, incompatible, box_key);
  Expect(rejected.warn, "rejected notice is WARN");
  Expect(rejected.line ==
             "event=plan_cache rejected path=" + database_path.string() +
                 " status=incompatible error=\"hardware or ROCm version "
                 "mismatch\" file_key=gfx1151-test/70203000/10202 "
                 "box_key=gfx1151-prod/70203000/10202",
         "rejected notice text: " + rejected.line);

  const auto unreadable = gufo::hip::detail::FormatHipblasLtPlanCacheStart(
      "/tmp/gufo-hipblaslt-cache-test/truncated.bin",
      {.status = HipblasLtPlanDatabaseLoadStatus::kInvalid,
       .error = "invalid plan database header"},
      box_key);
  Expect(unreadable.line ==
             "event=plan_cache rejected path=/tmp/gufo-hipblaslt-cache-test/"
             "truncated.bin status=invalid error=\"invalid plan database "
             "header\" file_key=none box_key=gfx1151-prod/70203000/10202",
         "unreadable file reports file_key=none: " + unreadable.line);
}

// The capability must stay wired into the constructor that owns the cache.
void TestKernelWiring() {
  std::ifstream kernel("src/families/qwen/kernels/hipblaslt_gemm.hip");
  const std::string source{(std::istreambuf_iterator<char>(kernel)),
                           std::istreambuf_iterator<char>()};
  Expect(source.find("FormatHipblasLtPlanCacheStart") != std::string::npos,
         "kernel constructor logs the plan-cache start notice");
  Expect(source.find("kHipblasLtPlanDatabaseDefaultPath") != std::string::npos,
         "kernel constructor falls back to the default tuning home");
}

std::size_t CountNeedle(const std::string& haystack, std::string_view needle) {
  std::size_t found = 0;
  for (auto at = haystack.find(needle); at != std::string::npos;
       at = haystack.find(needle, at + 1)) {
    ++found;
  }
  return found;
}

// The shape memo is what lets a tuned algorithm cross the batch axis: the
// projection GEMMs of a rerank forward keep their (m, k) and change their row
// count on nearly every request. A path that settles an algorithm and returns
// without recording it leaves the next uncovered row count to the hipBLASLt
// heuristic, which then replays for the life of the process. So both exits of
// the resolver - persisted hit and heuristic search - must seed the memo.
void TestShapeMemoSeeding() {
  std::ifstream kernel("src/families/qwen/kernels/hipblaslt_gemm.hip");
  const std::string source{(std::istreambuf_iterator<char>(kernel)),
                           std::istreambuf_iterator<char>()};

  const auto restore =
      source.find("RestorePersistedAlgorithm(handle, *plan, *record");
  Expect(restore != std::string::npos,
         "kernel restores a persisted algorithm record");
  const auto returned = source.find("return plan;", restore);
  Expect(returned != std::string::npos,
         "the persisted-hit path returns the restored plan");
  const auto hit_path = source.substr(restore, returned - restore);
  Expect(hit_path.find("SeedShapeMemo(shape_memo") != std::string::npos,
         "a persisted database hit records its algorithm in the shape memo "
         "before returning");

  const auto seed_calls = CountNeedle(source, "SeedShapeMemo(shape_memo");
  Expect(seed_calls == 2, "both algorithm paths seed the shape memo, found: " +
                              std::to_string(seed_calls));
}

int main() {
  const auto temporary_directory =
      std::filesystem::temp_directory_path() / "gufo-hipblaslt-cache-test";
  std::filesystem::create_directories(temporary_directory);
  const auto database_path = temporary_directory / "plans.bin";
  const auto truncated_path = temporary_directory / "truncated.bin";

  const auto expected = MakeDatabase();
  std::string error;
  Expect(gufo::hip::detail::SaveHipblasLtPlanDatabase(database_path, expected,
                                                      &error),
         "save database: " + error);

  const auto loaded =
      gufo::hip::detail::LoadHipblasLtPlanDatabase(database_path, expected.key);
  Expect(loaded.status == HipblasLtPlanDatabaseLoadStatus::kLoaded,
         "load compatible database");
  Expect(loaded.database.key == expected.key, "round-trip database key");
  Expect(loaded.database.records == expected.records,
         "round-trip database records");

  const auto* record = gufo::hip::detail::FindHipblasLtPlanRecord(
      loaded.database, 128, 17408, 5120, HipblasLtPlanDataType::kBfloat16);
  Expect(record != nullptr && record->algorithm_id == 42,
         "lookup exact GEMM shape");
  Expect(gufo::hip::detail::FindHipblasLtPlanRecord(
             loaded.database, 256, 17408, 5120,
             HipblasLtPlanDataType::kBfloat16) == nullptr,
         "reject unrecorded GEMM shape");

  auto incompatible_key = expected.key;
  ++incompatible_key.hip_runtime_version;
  const auto incompatible = gufo::hip::detail::LoadHipblasLtPlanDatabase(
      database_path, incompatible_key);
  Expect(incompatible.status == HipblasLtPlanDatabaseLoadStatus::kIncompatible,
         "detect ROCm runtime change");

  {
    std::ofstream truncated(truncated_path, std::ios::binary);
    truncated.write("STRIXLT", 7);
  }
  const auto invalid = gufo::hip::detail::LoadHipblasLtPlanDatabase(
      truncated_path, expected.key);
  Expect(invalid.status == HipblasLtPlanDatabaseLoadStatus::kInvalid,
         "reject truncated database");

  auto duplicate = expected;
  duplicate.records.push_back(duplicate.records.front());
  Expect(!gufo::hip::detail::SaveHipblasLtPlanDatabase(
             temporary_directory / "duplicate.bin", duplicate, &error),
         "reject duplicate shape records");

  const auto concurrent_path = temporary_directory / "concurrent.bin";
  std::filesystem::remove(concurrent_path);
  std::atomic<bool> writers_ok{true};
  std::vector<std::thread> writers;
  for (unsigned i = 1; i <= 8; ++i)
    writers.emplace_back([&, i] {
      auto update = MakeDatabase();
      update.records[0].batch_size = i;
      std::string failure;
      if (!gufo::hip::detail::SaveHipblasLtPlanDatabase(concurrent_path, update,
                                                        &failure))
        writers_ok = false;
    });
  for (auto& writer : writers)
    writer.join();
  const auto combined = gufo::hip::detail::LoadHipblasLtPlanDatabase(
      concurrent_path, expected.key);
  Expect(writers_ok &&
             combined.status == HipblasLtPlanDatabaseLoadStatus::kLoaded &&
             combined.database.records.size() == 8,
         "concurrent publications retain every distinct tuning result");
  for (const auto& entry :
       std::filesystem::directory_iterator(temporary_directory))
    Expect(entry.path().filename().string().find(".tmp.") == std::string::npos,
           "publication leaves no temporary files");
  TestStartNotice(database_path);
  TestKernelWiring();
  TestShapeMemoSeeding();
  std::filesystem::remove_all(temporary_directory);
  std::cout << "PASS: hipBLASLt plan database tests\n";
  return 0;
}
