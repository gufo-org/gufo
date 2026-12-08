#if defined(ENGINE_ENABLE_HIP)
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "src/runtime/hip/detail/dispatch_telemetry.hpp"
#include "src/runtime/hip/detail/hipblaslt_plan_database.hpp"
#include "src/runtime/hip/hip_utils.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/families/qwen/kernels/ops/gemm.hpp"

namespace gufo::hip {

namespace {

constexpr std::size_t kHipblasLtMaxAlgorithms = 16;
constexpr std::size_t kHipblasLtWideFfnThreshold = 3;
constexpr std::size_t kHipblasLtLargeBatch = 256;
constexpr std::size_t kHipblasLtLargeWideRank = 4;
constexpr std::size_t kHipblasLtTallRank = 5;
constexpr std::size_t kMaxPersistedWorkspaceBytes = 256ULL * 1024 * 1024;
constexpr double kTuningPromotionRatio = 0.98;

// Process-wide plan-cache counters, read back through HipblasLtPlanResolutions
// and HipblasLtPlanCacheHits. Relaxed: they exist so a test can assert each
// distinct shape resolves exactly once, not to order anything.
std::atomic<std::uint64_t> g_plan_resolutions{0};
std::atomic<std::uint64_t> g_plan_cache_hits{0};
// Resolutions served by replaying the algorithm already chosen for the same
// (m, k) at a different batch count, rather than searching Tensile again.
std::atomic<std::uint64_t> g_plan_shape_reuses{0};
std::atomic<std::uint64_t> g_plan_dispatches{0};

// The plan vector and Tensile resolution are process-wide critical sections, not
// per-object ones. A running server holds two HipblasLtGemm instances at once -
// the arena's (executor) and the hipBLAS fall-through singleton - and a lock
// owned by one Impl cannot exclude the other from shared state. `plans` needs
// this for the same reason it needed a lock at all: an unsynchronized scan raced
// a push_back reallocation and handed a reader a plan the vector was moving.
// rocBLASLt keeps
// a single lazy Tensile plan map for the whole process, so two instances that
// resolve at the same instant enter that map, and the host allocations under it,
// concurrently: that is the `free(): unaligned chunk detected in tcache 2` /
// `malloc(): unaligned tcache chunk` abort, reached from
// TensileLite::ContractionProblemGemm::normalize.
// Lock order, never inverted: g_resolve_mutex, then g_plans_mutex. A resolution
// holds g_resolve_mutex across the algorithm search and takes g_plans_mutex only
// to install the finished plan; readers (FindPlan, SavePlans, the telemetry
// line) take g_plans_mutex alone and never acquire g_resolve_mutex, so no path
// can hold the two in the opposite order.
// Resolution must stay off the dispatch path of an already-cached shape: a fused
// rerank forward hands the cache a new (batch, m, k) nearly every time, and
// holding the plan lock across a search made every concurrent request queue
// behind it.
std::mutex g_resolve_mutex;
std::mutex g_plans_mutex;
// rocBLASLt's hipblasLtMatmul is not safe for concurrent entry. Handles are
// per instance (`Impl::handle`), as are workspaces (`Impl::workspace`), and
// entry on one of those from two threads at once still aborts inside
// rocBLASLt's per-call host allocation with `free(): unaligned chunk detected
// in tcache 2`: the 8-thread plan-cache concurrency gate reproduces it on ONE
// instance, where the plan locks already serialize resolution, so the open
// door is the matmul entry itself. A per-instance handle bounds nothing here,
// because rocBLASLt keeps its allocation state per process, so entry is
// serialized process-wide by the lock below.
std::mutex g_matmul_mutex;
// Refusals, per reason, for the whole process: relaxed like the plan counters,
// they exist so a test can assert a bad dispatch is refused exactly once and so
// the operator can see them in every telemetry line without debug logging.
std::array<std::atomic<std::uint64_t>,
           static_cast<std::size_t>(HipblasGemmRefusal::kCount)>
    g_gemm_refusals{};

// A refused dispatch happens on every projection of every forward once the
// condition is real, so logging each one would drown the log.
constexpr std::uint64_t kHipblasGemmRefusalLogInterval = 252;

// One forward of the reranker issues 7 projections x 36 layers of these
// dispatches, so an interval of one forward emits one telemetry line.
constexpr std::uint64_t kPlanTelemetryInterval = 252;

/// The three plan counters, as one suffix shared by every telemetry line so a
/// bench cell can diff resolutions against shape_reuses directly.
[[nodiscard]] std::string PlanCounterSuffix() {
  std::uint64_t refusals = 0;
  for (const auto& counter : g_gemm_refusals) {
    refusals += counter.load(std::memory_order_relaxed);
  }
  return "resolutions=" +
         std::to_string(g_plan_resolutions.load(std::memory_order_relaxed)) +
         " shape_reuses=" +
         std::to_string(g_plan_shape_reuses.load(std::memory_order_relaxed)) +
         " cache_hits=" +
         std::to_string(g_plan_cache_hits.load(std::memory_order_relaxed)) +
         " refusals=" + std::to_string(refusals);
}

[[nodiscard]] const char* HipblasGemmRefusalName(HipblasGemmRefusal reason) {
  switch (reason) {
    case HipblasGemmRefusal::kNullInput:
      return "null_input";
    case HipblasGemmRefusal::kWorkspaceTooSmall:
      return "workspace_too_small";
    case HipblasGemmRefusal::kNullWorkspace:
      return "null_workspace";
    case HipblasGemmRefusal::kCount:
      break;
  }
  return "unknown";
}

struct HipblasLtPlan {
  std::size_t batch_size{0};
  std::size_t m{0};
  std::size_t k{0};
  hipblasLtMatmulDesc_t operation{nullptr};
  hipblasLtMatrixLayout_t a_layout{nullptr};
  hipblasLtMatrixLayout_t x_layout{nullptr};
  hipblasLtMatrixLayout_t y_layout{nullptr};
  hipblasLtMatmulAlgo_t algorithm{};
  std::size_t workspace_bytes{0};
  std::uint64_t median_nanoseconds{0};
  std::string solution_name;
  std::string kernel_name;
  std::string source{"heuristic"};
  std::string persistent_cache_status{"disabled"};
  double resolution_us{0.0};

  HipblasLtPlan() = default;
  HipblasLtPlan(const HipblasLtPlan&) = delete;
  HipblasLtPlan& operator=(const HipblasLtPlan&) = delete;

  ~HipblasLtPlan() {
    if (a_layout != nullptr) {
      (void)hipblasLtMatrixLayoutDestroy(a_layout);
    }
    if (x_layout != nullptr) {
      (void)hipblasLtMatrixLayoutDestroy(x_layout);
    }
    if (y_layout != nullptr) {
      (void)hipblasLtMatrixLayoutDestroy(y_layout);
    }
    if (operation != nullptr) {
      (void)hipblasLtMatmulDescDestroy(operation);
    }
  }
};

[[nodiscard]] std::size_t SelectHipblasLtHeuristicRank(
    std::size_t batch_size, std::size_t m, std::size_t k,
    std::size_t result_count) noexcept {
  if (batch_size >= kHipblasLtLargeBatch) {
    if (m <= 1024) {
      return kHipblasLtLargeWideRank;
    }
    return k >= kHipblasLtWideFfnThreshold * m ? kHipblasLtTallRank
                                               : kHipblasLtLargeWideRank;
  }
  const std::size_t tall_m_threshold = batch_size >= 128 ? k : 2 * k;
  if (m > tall_m_threshold || k >= kHipblasLtWideFfnThreshold * m) {
    return kHipblasLtTallRank;
  }
  return result_count - 1;
}

[[nodiscard]] bool IsUsable(const hipblasLtMatmulHeuristicResult_t& result,
                            std::size_t workspace_capacity) noexcept {
  return result.state == HIPBLAS_STATUS_SUCCESS &&
         result.workspaceSize <= workspace_capacity;
}

[[nodiscard]] std::unique_ptr<HipblasLtPlan> CreateHipblasLtDescriptorPlan(
    std::size_t batch_size, std::size_t m, std::size_t k) {
  auto plan = std::make_unique<HipblasLtPlan>();
  plan->batch_size = batch_size;
  plan->m = m;
  plan->k = k;

  if (hipblasLtMatmulDescCreate(&plan->operation, HIPBLAS_COMPUTE_32F,
                                HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) {
    return nullptr;
  }
  const hipblasOperation_t transpose = HIPBLAS_OP_T;
  if (hipblasLtMatmulDescSetAttribute(
          plan->operation, HIPBLASLT_MATMUL_DESC_TRANSA, &transpose,
          sizeof(transpose)) != HIPBLAS_STATUS_SUCCESS) {
    return nullptr;
  }
  if (hipblasLtMatrixLayoutCreate(&plan->a_layout, HIP_R_16BF, k, m, k) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&plan->x_layout, HIP_R_16BF, k, batch_size,
                                  k) != HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&plan->y_layout, HIP_R_32F, m, batch_size,
                                  m) != HIPBLAS_STATUS_SUCCESS) {
    return nullptr;
  }
  return plan;
}

[[nodiscard]] detail::HipblasLtPlanDatabaseKey CurrentPlanDatabaseKey(
    hipblasLtHandle_t handle) {
  hipDeviceProp_t properties{};
  int device = 0;
  int hip_runtime_version = 0;
  int hipblaslt_version = 0;
  if (hipGetDevice(&device) != hipSuccess ||
      hipGetDeviceProperties(&properties, device) != hipSuccess ||
      hipRuntimeGetVersion(&hip_runtime_version) != hipSuccess ||
      hipblasLtGetVersion(handle, &hipblaslt_version) !=
          HIPBLAS_STATUS_SUCCESS) {
    return {};
  }

  std::ostringstream fingerprint;
  fingerprint << properties.gcnArchName << '|' << properties.name
              << "|cu=" << properties.multiProcessorCount
              << "|wave=" << properties.warpSize
              << "|asic=" << properties.asicRevision;
  return {
      .hardware_fingerprint = fingerprint.str(),
      .hip_runtime_version = static_cast<std::uint32_t>(hip_runtime_version),
      .hipblaslt_version = static_cast<std::uint32_t>(hipblaslt_version),
  };
}

// One start-up line per HipblasLtGemm: whether the tuned plan cache loaded,
// or exactly what the operator must run to make the next start tuned.
void LogPlanCacheStartNotice(const detail::HipblasLtPlanCacheNotice& notice) {
  const auto level =
      notice.warn ? server::LogLevel::kWarn : server::LogLevel::kInfo;
  if (server::Logger::Enabled(level)) {
    server::Logger::LogFormatted(level, "hipblaslt", "%s",
                                 notice.line.c_str());
  }
}

[[nodiscard]] std::string DatabaseLoadStatusName(
    detail::HipblasLtPlanDatabaseLoadStatus status) {
  switch (status) {
    case detail::HipblasLtPlanDatabaseLoadStatus::kLoaded:
      return "loaded";
    case detail::HipblasLtPlanDatabaseLoadStatus::kNotFound:
      return "not_found";
    case detail::HipblasLtPlanDatabaseLoadStatus::kInvalid:
      return "invalid";
    case detail::HipblasLtPlanDatabaseLoadStatus::kIncompatible:
      return "incompatible";
  }
  return "invalid";
}

/// Installs the algorithm one stable solution index names, validated against
/// `plan`'s descriptors. `hipblasLtMatmulAlgo_t` is trivially copyable but not
/// process-stable: its opaque bytes carry solution-library state established by
/// whichever process resolved it, so a raw blob replayed into a second process
/// can segfault. Every caller therefore reconstructs from the solution index
/// and re-validates here rather than copying the descriptor.
///
/// `expected_workspace` pins the byte count when non-null. A persisted record
/// must match what was measured at tuning time; an algorithm reused across the
/// batch axis of the same (m, k) legitimately asks for a different workspace, so
/// that caller passes null and accepts anything the capacity allows.
[[nodiscard]] bool ApplyAlgorithmIndex(
    hipblasLtHandle_t handle, HipblasLtPlan& plan, std::int32_t algorithm_id,
    const std::string& expected_solution_name,
    const std::string& expected_kernel_name,
    const std::uint64_t* expected_workspace,
    std::size_t workspace_capacity) {
  std::vector<int> indices{algorithm_id};
  std::vector<hipblasLtMatmulHeuristicResult_t> results;
  if (hipblaslt_ext::getAlgosFromIndex(handle, indices, results) !=
          HIPBLAS_STATUS_SUCCESS ||
      results.empty()) {
    plan.persistent_cache_status = "algorithm_unavailable";
    return false;
  }
  hipblasLtMatmulAlgo_t algorithm = results.front().algo;
  if (hipblaslt_ext::getIndexFromAlgo(algorithm) != algorithm_id) {
    plan.persistent_cache_status = "algorithm_changed";
    return false;
  }
  constexpr float alpha = 1.0F;
  constexpr float beta = 0.0F;
  std::size_t workspace_bytes = 0;
  if (hipblaslt_ext::matmulIsAlgoSupported(
          handle, plan.operation, &alpha, plan.a_layout, plan.x_layout, &beta,
          plan.y_layout, plan.y_layout, algorithm,
          workspace_bytes) != HIPBLAS_STATUS_SUCCESS) {
    plan.persistent_cache_status = "unsupported";
    return false;
  }
  if (workspace_bytes > workspace_capacity ||
      (expected_workspace != nullptr &&
       workspace_bytes != *expected_workspace)) {
    plan.persistent_cache_status = "workspace_mismatch";
    return false;
  }

  const std::string solution_name =
      hipblaslt_ext::getSolutionNameFromAlgo(handle, algorithm);
  const std::string kernel_name =
      hipblaslt_ext::getKernelNameFromAlgo(handle, algorithm);
  if ((!expected_solution_name.empty() &&
       solution_name != expected_solution_name) ||
      (!expected_kernel_name.empty() && kernel_name != expected_kernel_name)) {
    plan.persistent_cache_status = "algorithm_changed";
    return false;
  }

  plan.algorithm = algorithm;
  plan.workspace_bytes = workspace_bytes;
  plan.solution_name = solution_name;
  plan.kernel_name = kernel_name;
  return true;
}

[[nodiscard]] bool RestorePersistedAlgorithm(
    hipblasLtHandle_t handle, HipblasLtPlan& plan,
    const detail::HipblasLtPlanRecord& record,
    std::size_t workspace_capacity) {
  static_assert(std::is_trivially_copyable_v<hipblasLtMatmulAlgo_t>);
  if (record.algorithm_blob.size() != sizeof(hipblasLtMatmulAlgo_t)) {
    plan.persistent_cache_status = "invalid_descriptor";
    return false;
  }
  if (!ApplyAlgorithmIndex(handle, plan, record.algorithm_id,
                           record.solution_name, record.kernel_name,
                           &record.workspace_bytes, workspace_capacity)) {
    return false;
  }
  plan.median_nanoseconds = record.median_nanoseconds;
  plan.source = "persistent";
  plan.persistent_cache_status = "hit";
  return true;
}

[[nodiscard]] bool SelectHeuristicAlgorithm(hipblasLtHandle_t handle,
                                            HipblasLtPlan& plan,
                                            std::size_t workspace_capacity) {
  hipblasLtMatmulPreference_t preference = nullptr;
  if (hipblasLtMatmulPreferenceCreate(&preference) != HIPBLAS_STATUS_SUCCESS) {
    return false;
  }
  const auto preference_status = hipblasLtMatmulPreferenceSetAttribute(
      preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
      &workspace_capacity, sizeof(workspace_capacity));

  std::vector<hipblasLtMatmulHeuristicResult_t> results(
      kHipblasLtMaxAlgorithms);
  int result_count = 0;
  const auto heuristic_status =
      preference_status == HIPBLAS_STATUS_SUCCESS
          ? hipblasLtMatmulAlgoGetHeuristic(
                handle, plan.operation, plan.a_layout, plan.x_layout,
                plan.y_layout, plan.y_layout, preference,
                static_cast<int>(results.size()), results.data(), &result_count)
          : preference_status;
  (void)hipblasLtMatmulPreferenceDestroy(preference);

  if (heuristic_status != HIPBLAS_STATUS_SUCCESS || result_count <= 0) {
    return false;
  }

  const auto result_span =
      std::span(results.data(), static_cast<std::size_t>(result_count));
  const auto preferred_rank = SelectHipblasLtHeuristicRank(
      plan.batch_size, plan.m, plan.k, result_span.size());
  if (preferred_rank < result_span.size() &&
      IsUsable(result_span[preferred_rank], workspace_capacity)) {
    plan.algorithm = result_span[preferred_rank].algo;
    plan.workspace_bytes = result_span[preferred_rank].workspaceSize;
    return true;
  }

  const auto fallback = std::ranges::find_if(
      result_span,
      [&](const auto& result) { return IsUsable(result, workspace_capacity); });
  if (fallback == result_span.end()) {
    return false;
  }
  plan.algorithm = fallback->algo;
  plan.workspace_bytes = fallback->workspaceSize;
  return true;
}

// Record the algorithm a plan settled on as the one remembered for its (m, k).
// Names come from the plan, so they are never empty on a path that validated
// them: the reuse path skips an empty name expectation, which would replay the
// memo with no name check at all.
void SeedShapeMemo(detail::HipblasLtPlanRecord* shape_memo,
                   HipblasLtPlan& plan) {
  if (shape_memo == nullptr) {
    return;
  }
  shape_memo->algorithm_id =
      static_cast<std::int32_t>(hipblaslt_ext::getIndexFromAlgo(plan.algorithm));
  shape_memo->m = plan.m;
  shape_memo->k = plan.k;
  shape_memo->batch_size = plan.batch_size;
  shape_memo->workspace_bytes = plan.workspace_bytes;
  shape_memo->median_nanoseconds = plan.median_nanoseconds;
  shape_memo->solution_name = plan.solution_name;
  shape_memo->kernel_name = plan.kernel_name;
}

[[nodiscard]] std::unique_ptr<HipblasLtPlan> CreateHipblasLtPlan(
    hipblasLtHandle_t handle, std::size_t batch_size, std::size_t m,
    std::size_t k, const detail::HipblasLtPlanDatabase* database,
    std::string_view database_status, std::size_t workspace_capacity,
    detail::HipblasLtPlanRecord* shape_memo) {
  const auto start = std::chrono::steady_clock::now();
  auto plan = CreateHipblasLtDescriptorPlan(batch_size, m, k);
  if (plan == nullptr) {
    return nullptr;
  }
  plan->persistent_cache_status = std::string(database_status);

  if (database != nullptr) {
    const auto* record = detail::FindHipblasLtPlanRecord(
        *database, batch_size, m, k, detail::HipblasLtPlanDataType::kBfloat16);
    if (record != nullptr &&
        RestorePersistedAlgorithm(handle, *plan, *record, workspace_capacity)) {
      // A tuned algorithm that stops here is known to one batch length only.
      // Recording it is what carries it to the row counts the database does not
      // cover, which is the state of a padded rerank forward: without this the
      // first uncovered row count searches, finds the heuristic, and replays it
      // for the rest of the process.
      SeedShapeMemo(shape_memo, *plan);
      plan->resolution_us = std::chrono::duration<double, std::micro>(
                                std::chrono::steady_clock::now() - start)
                                .count();
      return plan;
    }
    if (record == nullptr) {
      plan->persistent_cache_status = "miss";
    }
  }

  // A fused rerank forward packs a data-dependent token count, so the batch
  // axis of every projection GEMM is new on nearly every request while
  // (m, k) stays one of the seven projection pairs of the checkpoint. The
  // batch axis does not choose the Tensile kernel, so the algorithm this
  // process already selected for (m, k) is reused here: `ApplyAlgorithmIndex`
  // reconstructs and re-validates it against the new descriptors, which is a
  // library lookup, not the algorithm search below. Without this, each new
  // pack length pays 7 heuristic resolutions per layer, 252 per forward, on
  // the one mutex that serializes them.
  if (shape_memo != nullptr && shape_memo->algorithm_id >= 0 &&
      ApplyAlgorithmIndex(handle, *plan, shape_memo->algorithm_id,
                          shape_memo->solution_name, shape_memo->kernel_name,
                          nullptr, workspace_capacity)) {
    plan->median_nanoseconds = shape_memo->median_nanoseconds;
    plan->source = "shape_reuse";
    plan->persistent_cache_status = "shape_reuse";
    g_plan_shape_reuses.fetch_add(1, std::memory_order_relaxed);
    plan->resolution_us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - start)
                              .count();
    return plan;
  }

  if (!SelectHeuristicAlgorithm(handle, *plan, workspace_capacity)) {
    return nullptr;
  }
  // The expensive path: a Tensile algorithm search for one (m, k). Rare once
  // every projection has a remembered algorithm, so each occurrence is worth a
  // line.
  if (server::Logger::Enabled(server::LogLevel::kInfo)) {
    server::Logger::LogFormatted(
        server::LogLevel::kInfo, "hipblaslt",
        "tensile heuristic rows=%llu m=%llu k=%llu %s",
        static_cast<unsigned long long>(batch_size),
        static_cast<unsigned long long>(m),
        static_cast<unsigned long long>(k),
        PlanCounterSuffix().c_str());
  }
  plan->solution_name =
      hipblaslt_ext::getSolutionNameFromAlgo(handle, plan->algorithm);
  plan->kernel_name =
      hipblaslt_ext::getKernelNameFromAlgo(handle, plan->algorithm);
  SeedShapeMemo(shape_memo, *plan);
  plan->resolution_us = std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - start)
                            .count();
  return plan;
}

}  // namespace

std::uint64_t HipblasLtPlanResolutions() {
  return g_plan_resolutions.load(std::memory_order_relaxed);
}

std::uint64_t HipblasLtPlanCacheHits() {
  return g_plan_cache_hits.load(std::memory_order_relaxed);
}

void ResetHipblasLtPlanCounters() {
  g_plan_resolutions.store(0, std::memory_order_relaxed);
  g_plan_cache_hits.store(0, std::memory_order_relaxed);
  g_plan_shape_reuses.store(0, std::memory_order_relaxed);
  g_plan_dispatches.store(0, std::memory_order_relaxed);
  for (auto& counter : g_gemm_refusals) {
    counter.store(0, std::memory_order_relaxed);
  }
}

std::uint64_t HipblasGemmRefusals(HipblasGemmRefusal reason) {
  return g_gemm_refusals[static_cast<std::size_t>(reason)].load(
      std::memory_order_relaxed);
}

void NoteHipblasGemmRefusal(HipblasGemmRefusal reason,
                            const std::string& instance, std::size_t rows,
                            std::size_t m, std::size_t k,
                            std::int64_t algorithm_id) {
  const std::uint64_t count =
      g_gemm_refusals[static_cast<std::size_t>(reason)].fetch_add(
          1, std::memory_order_relaxed) +
      1;
  if (count != 1 && count % kHipblasGemmRefusalLogInterval != 0) {
    return;
  }
  if (!server::Logger::Enabled(server::LogLevel::kWarn)) {
    return;
  }
  server::Logger::LogFormatted(
      server::LogLevel::kWarn, "gufo.dispatch",
      "event=hipblaslt refused instance=%s reason=%s rows=%llu m=%llu k=%llu "
      "algorithmId=%lld refusals=%llu",
      instance.c_str(), HipblasGemmRefusalName(reason),
      static_cast<unsigned long long>(rows), static_cast<unsigned long long>(m),
      static_cast<unsigned long long>(k),
      static_cast<long long>(algorithm_id),
      static_cast<unsigned long long>(count));
}

std::uint64_t HipblasLtPlanShapeReuses() {
  return g_plan_shape_reuses.load(std::memory_order_relaxed);
}

struct HipblasLtGemm::Impl {
  // Shared ownership, so a reader that resolved a plan keeps it alive while
  // hipblasLtMatmul is still running against its descriptors even if tuning
  // replaces that shape's entry in the vector.
  struct PlanLookup {
    std::shared_ptr<HipblasLtPlan> plan;
    bool cache_hit{false};
  };

  hipblasLtHandle_t handle{nullptr};
  // Which object this is, for the refusal log: `arena` for the executor's, and
  // the default `global` for the fall-through singleton.
  std::string instance{"global"};
  void* workspace{nullptr};
  std::size_t workspace_capacity{0};
  detail::HipblasLtPlanDatabaseKey database_key;
  detail::HipblasLtPlanDatabase database;
  bool database_loaded{false};
  std::string database_status{"disabled"};

  // `plans` is guarded by the process-wide `g_plans_mutex`, and its resolution
  // path by `g_resolve_mutex`; both are declared with the reason they are not
  // per-Impl, above.
  std::vector<std::shared_ptr<HipblasLtPlan>> plans;
  // The algorithm this process chose for one (m, k), read back when a new
  // batch count arrives for that same projection. Touched only under
  // `g_resolve_mutex`, which already serializes every resolution in the
  // process, so it needs no lock of its own. A vector rather than a map: a
  // checkpoint has a handful of projection shapes, so the scan is free and the
  // translation unit keeps to
  // the headers that already compile for gfx1151.
  std::vector<detail::HipblasLtPlanRecord> shape_memos;

  explicit Impl(const HipblasLtGemmOptions& options) : instance(options.instance) {
    if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS) {
      handle = nullptr;
      return;
    }
    database_key = CurrentPlanDatabaseKey(handle);

    std::string database_path = options.plan_database_path;
    if (database_path.empty() && !options.ignore_environment) {
      if (const char* value = std::getenv("GUFO_HIPBLASLT_PLAN_CACHE");
          value != nullptr && *value != '\0') {
        database_path = value;
      } else {
        database_path = detail::kHipblasLtPlanDatabaseDefaultPath;
      }
    }
    std::size_t requested_workspace = options.tuning_workspace_bytes;
    if (!database_path.empty() && !database_key.hardware_fingerprint.empty()) {
      auto loaded =
          detail::LoadHipblasLtPlanDatabase(database_path, database_key);
      database_status = DatabaseLoadStatusName(loaded.status);
      LogPlanCacheStartNotice(detail::FormatHipblasLtPlanCacheStart(
          database_path, loaded, database_key));
      if (loaded.status == detail::HipblasLtPlanDatabaseLoadStatus::kLoaded) {
        database = std::move(loaded.database);
        database_loaded = true;
        for (const auto& record : database.records) {
          requested_workspace = std::max<std::size_t>(requested_workspace,
                                                      record.workspace_bytes);
        }
      }
    } else if (database_path.empty()) {
      LogPlanCacheStartNotice(
          detail::FormatHipblasLtPlanCacheStart({}, {}, database_key));
    }
    requested_workspace =
        std::min(requested_workspace, kMaxPersistedWorkspaceBytes);
    if (requested_workspace > 0 &&
        hipMalloc(&workspace, requested_workspace) == hipSuccess) {
      workspace_capacity = requested_workspace;
    }
  }

  ~Impl() {
    plans.clear();
    if (workspace != nullptr) {
      (void)hipFree(workspace);
    }
    if (handle != nullptr) {
      (void)hipblasLtDestroy(handle);
    }
  }

  /// The installed plan for one shape, or null. The map lock covers only the
  /// scan; the returned shared_ptr keeps the plan - and the descriptor handles
  /// hipblasLtMatmul is about to read - alive even if tuning replaces the entry.
  [[nodiscard]] std::shared_ptr<HipblasLtPlan> FindPlan(std::size_t batch_size,
                                                        std::size_t m,
                                                        std::size_t k) {
    const std::lock_guard<std::mutex> guard(g_plans_mutex);
    const auto existing = std::ranges::find_if(plans, [&](const auto& plan) {
      return plan->batch_size == batch_size && plan->m == m && plan->k == k;
    });
    return existing == plans.end() ? nullptr : *existing;
  }

  [[nodiscard]] PlanLookup GetPlan(std::size_t batch_size, std::size_t m,
                                   std::size_t k) {
    const auto serve = [](std::shared_ptr<HipblasLtPlan> plan) {
      g_plan_cache_hits.fetch_add(1, std::memory_order_relaxed);
      return PlanLookup{.plan = std::move(plan), .cache_hit = true};
    };
    if (auto plan = FindPlan(batch_size, m, k); plan != nullptr) {
      return serve(std::move(plan));
    }
    // Resolution runs here, outside `g_plans_mutex`: it needs no map state
    // (`handle`, `database`, `database_status` and `workspace_capacity` are all
    // fixed by the constructor), so a peer dispatching a cached shape never
    // waits for it.
    const std::lock_guard<std::mutex> resolving(g_resolve_mutex);
    // A peer that resolved this same shape while this thread waited on
    // `g_resolve_mutex` has installed it already: adopt theirs rather than
    // resolve the shape twice.
    if (auto plan = FindPlan(batch_size, m, k); plan != nullptr) {
      return serve(std::move(plan));
    }
    auto resolved = CreateHipblasLtPlan(
        handle, batch_size, m, k, database_loaded ? &database : nullptr,
        database_status, workspace_capacity, &ShapeMemo(m, k));
    if (resolved == nullptr) {
      return {};
    }
    g_plan_resolutions.fetch_add(1, std::memory_order_relaxed);
    std::shared_ptr<HipblasLtPlan> plan(std::move(resolved));
    const std::lock_guard<std::mutex> guard(g_plans_mutex);
    plans.push_back(plan);
    return {.plan = std::move(plan), .cache_hit = false};
  }

  /// The remembered algorithm for one (m, k), appended empty on first sight so
  /// the resolution that picks an algorithm has somewhere to record it. Its
  /// `algorithm_id` stays negative until then, and nothing is reused before it.
  /// Callers run under `g_resolve_mutex`.
  [[nodiscard]] detail::HipblasLtPlanRecord& ShapeMemo(std::size_t m,
                                                       std::size_t k) {
    for (auto& memo : shape_memos) {
      if (memo.m == m && memo.k == k) {
        return memo;
      }
    }
    auto& memo = shape_memos.emplace_back();
    memo.m = m;
    memo.k = k;
    return memo;
  }
};

HipblasLtGemm::HipblasLtGemm(HipblasLtGemmOptions options)
    : impl_(std::make_unique<Impl>(options)) {}

HipblasLtGemm::~HipblasLtGemm() = default;

HipblasLtGemm::HipblasLtGemm(HipblasLtGemm&&) noexcept = default;

HipblasLtGemm& HipblasLtGemm::operator=(HipblasLtGemm&&) noexcept = default;

bool HipblasLtGemm::RunBf16(const void* a_bf16, const void* x_bf16, float* y,
                            std::size_t batch_size, std::size_t m,
                            std::size_t k, hipStream_t stream,
                            HipblasLtDispatchInfo* dispatch_info) {
  if (impl_ == nullptr || impl_->handle == nullptr || batch_size == 0 ||
      m == 0 || k == 0) {
    return false;
  }
  // Refuse rather than launch when the kernel would dereference a pointer it
  // was never given, or scratch this instance does not own: hipBLASLt hands the
  // addresses straight to Tensile, and the resulting HSA memory fault takes the
  // process (`exit_status=75 device_lost_shutdown`) where a false return costs
  // only the hipBLAS fall-through.
  if (a_bf16 == nullptr || x_bf16 == nullptr || y == nullptr) {
    NoteHipblasGemmRefusal(HipblasGemmRefusal::kNullInput, impl_->instance,
                           batch_size, m, k, -1);
    return false;
  }
  const auto lookup = impl_->GetPlan(batch_size, m, k);
  if (lookup.plan == nullptr) {
    return false;
  }
  // The algorithm id is read only on the refusal path; a dispatch that clears
  // the guard must not pay for it twice.
  if (lookup.plan->workspace_bytes > 0 && impl_->workspace == nullptr) {
    NoteHipblasGemmRefusal(
        HipblasGemmRefusal::kNullWorkspace, impl_->instance, batch_size, m, k,
        hipblaslt_ext::getIndexFromAlgo(lookup.plan->algorithm));
    return false;
  }
  if (lookup.plan->workspace_bytes > impl_->workspace_capacity) {
    NoteHipblasGemmRefusal(
        HipblasGemmRefusal::kWorkspaceTooSmall, impl_->instance, batch_size, m,
        k, hipblaslt_ext::getIndexFromAlgo(lookup.plan->algorithm));
    return false;
  }

  const float alpha = 1.0F;
  const float beta = 0.0F;
  const std::uint64_t dispatches =
      g_plan_dispatches.fetch_add(1, std::memory_order_relaxed) + 1;
  if (dispatches % kPlanTelemetryInterval == 0 &&
      server::Logger::Enabled(server::LogLevel::kInfo)) {
    server::Logger::LogFormatted(
        server::LogLevel::kInfo, "hipblaslt",
        "plan telemetry dispatches=%llu rows=%llu m=%llu k=%llu %s",
        static_cast<unsigned long long>(dispatches),
        static_cast<unsigned long long>(batch_size),
        static_cast<unsigned long long>(m),
        static_cast<unsigned long long>(k), PlanCounterSuffix().c_str());
  }
  // Held across the entry only: the lock that makes the call safe is global
  // because the handle, the workspace, and rocBLASLt's internals all are.
  const std::lock_guard<std::mutex> entering_matmul(g_matmul_mutex);
  const bool succeeded =
      hipblasLtMatmul(impl_->handle, lookup.plan->operation, &alpha, a_bf16,
                      lookup.plan->a_layout, x_bf16, lookup.plan->x_layout,
                      &beta, y, lookup.plan->y_layout, y, lookup.plan->y_layout,
                      &lookup.plan->algorithm, impl_->workspace,
                      lookup.plan->workspace_bytes,
                      stream) == HIPBLAS_STATUS_SUCCESS;
  if (!succeeded) {
    return false;
  }

  if (dispatch_info != nullptr || detail::DispatchTelemetryEnabled()) {
    const int algorithm_id =
        hipblaslt_ext::getIndexFromAlgo(lookup.plan->algorithm);
    if (dispatch_info != nullptr) {
      *dispatch_info = {
          .algorithm_id = algorithm_id,
          .solution_name = lookup.plan->solution_name,
          .kernel_name = lookup.plan->kernel_name,
          .plan_source = lookup.plan->source,
          .persistent_cache_status = lookup.plan->persistent_cache_status,
          .workspace_bytes = lookup.plan->workspace_bytes,
          .plan_resolution_us = lookup.plan->resolution_us,
          .plan_cache_hit = lookup.cache_hit,
      };
    }
    detail::EmitHipblasLtDispatch(
        batch_size, m, k, algorithm_id, lookup.plan->solution_name,
        lookup.plan->kernel_name, lookup.plan->source,
        lookup.plan->persistent_cache_status, lookup.plan->workspace_bytes,
        lookup.cache_hit);
  }
  return true;
}

bool HipblasLtGemm::TuneBf16(const void* a_bf16, const void* x_bf16, float* y,
                             std::size_t batch_size, std::size_t m,
                             std::size_t k,
                             const HipblasLtTuningOptions& options,
                             HipblasLtTuningResult* result,
                             hipStream_t stream) {
  if (impl_ == nullptr || impl_->handle == nullptr || a_bf16 == nullptr ||
      x_bf16 == nullptr || y == nullptr || batch_size == 0 || m == 0 ||
      k == 0 || options.repetitions == 0 || options.max_algorithms == 0) {
    return false;
  }

  // Tuning enumerates and measures algorithms, which touches the same lazy
  // Tensile host state `GetPlan` resolves under, so it holds the resolution
  // lock too. Lock order is g_resolve_mutex then g_plans_mutex, matching
  // GetPlan.
  // Dispatches of cached shapes take neither, so tuning never stalls traffic.
  const std::lock_guard<std::mutex> resolving(g_resolve_mutex);

  auto plan = CreateHipblasLtDescriptorPlan(batch_size, m, k);
  if (plan == nullptr) {
    return false;
  }
  std::vector<hipblasLtMatmulHeuristicResult_t> algorithms;
  if (hipblaslt_ext::getAllAlgos(
          impl_->handle, hipblaslt_ext::GemmType::HIPBLASLT_GEMM, HIPBLAS_OP_T,
          HIPBLAS_OP_N, HIP_R_16BF, HIP_R_16BF, HIP_R_32F, HIP_R_32F,
          HIPBLAS_COMPUTE_32F, algorithms) != HIPBLAS_STATUS_SUCCESS) {
    return false;
  }

  hipEvent_t start_event = nullptr;
  hipEvent_t stop_event = nullptr;
  if (hipEventCreate(&start_event) != hipSuccess ||
      hipEventCreate(&stop_event) != hipSuccess) {
    if (start_event != nullptr) {
      (void)hipEventDestroy(start_event);
    }
    return false;
  }

  constexpr float alpha = 1.0F;
  constexpr float beta = 0.0F;
  const auto measure_once =
      [&](hipblasLtMatmulAlgo_t& algorithm,
          std::size_t workspace_bytes) -> std::optional<double> {
    if (hipEventRecord(start_event, stream) != hipSuccess ||
        hipblasLtMatmul(impl_->handle, plan->operation, &alpha, a_bf16,
                        plan->a_layout, x_bf16, plan->x_layout, &beta, y,
                        plan->y_layout, y, plan->y_layout, &algorithm,
                        impl_->workspace, workspace_bytes,
                        stream) != HIPBLAS_STATUS_SUCCESS ||
        hipEventRecord(stop_event, stream) != hipSuccess ||
        hipEventSynchronize(stop_event) != hipSuccess) {
      return std::nullopt;
    }
    float elapsed_ms = 0.0F;
    if (hipEventElapsedTime(&elapsed_ms, start_event, stop_event) !=
        hipSuccess) {
      return std::nullopt;
    }
    return static_cast<double>(elapsed_ms) * 1000.0;
  };
  const auto warm_up = [&](hipblasLtMatmulAlgo_t& algorithm,
                           std::size_t workspace_bytes, std::uint32_t warmups) {
    for (std::uint32_t warmup = 0; warmup < warmups; ++warmup) {
      if (hipblasLtMatmul(impl_->handle, plan->operation, &alpha, a_bf16,
                          plan->a_layout, x_bf16, plan->x_layout, &beta, y,
                          plan->y_layout, y, plan->y_layout, &algorithm,
                          impl_->workspace, workspace_bytes,
                          stream) != HIPBLAS_STATUS_SUCCESS) {
        return false;
      }
    }
    return hipStreamSynchronize(stream) == hipSuccess;
  };
  const auto median = [](std::vector<double> samples) {
    std::ranges::sort(samples);
    return samples[samples.size() / 2];
  };
  const auto measure = [&](hipblasLtMatmulAlgo_t& algorithm,
                           std::size_t workspace_bytes,
                           std::uint32_t repetitions) -> std::optional<double> {
    if (!warm_up(algorithm, workspace_bytes, options.warmup)) {
      return std::nullopt;
    }
    std::vector<double> samples;
    samples.reserve(repetitions);
    for (std::uint32_t repetition = 0; repetition < repetitions; ++repetition) {
      const auto sample = measure_once(algorithm, workspace_bytes);
      if (!sample.has_value()) {
        return std::nullopt;
      }
      samples.push_back(*sample);
    }
    return median(std::move(samples));
  };

  std::size_t supported_algorithms = 0;
  std::size_t measured_algorithms = 0;
  double best_median_us = std::numeric_limits<double>::infinity();
  std::size_t best_workspace_bytes = 0;
  hipblasLtMatmulAlgo_t best_algorithm{};
  bool found = false;

  for (auto& candidate : algorithms) {
    auto algorithm = candidate.algo;
    std::size_t workspace_bytes = 0;
    if (hipblaslt_ext::matmulIsAlgoSupported(
            impl_->handle, plan->operation, &alpha, plan->a_layout,
            plan->x_layout, &beta, plan->y_layout, plan->y_layout, algorithm,
            workspace_bytes) != HIPBLAS_STATUS_SUCCESS ||
        workspace_bytes > impl_->workspace_capacity) {
      continue;
    }
    ++supported_algorithms;
    if (measured_algorithms >= options.max_algorithms) {
      continue;
    }

    const auto candidate_median =
        measure(algorithm, workspace_bytes, options.repetitions);
    if (!candidate_median.has_value()) {
      continue;
    }
    ++measured_algorithms;
    if (*candidate_median < best_median_us) {
      best_median_us = *candidate_median;
      best_workspace_bytes = workspace_bytes;
      best_algorithm = algorithm;
      found = true;
    }
  }
  if (!found) {
    (void)hipEventDestroy(stop_event);
    (void)hipEventDestroy(start_event);
    return false;
  }

  int heuristic_algorithm_id = -1;
  double heuristic_median_us = 0.0;
  bool retained_tuned_algorithm = false;
  auto heuristic_plan = CreateHipblasLtDescriptorPlan(batch_size, m, k);
  if (heuristic_plan != nullptr &&
      SelectHeuristicAlgorithm(impl_->handle, *heuristic_plan, 0)) {
    heuristic_algorithm_id =
        hipblaslt_ext::getIndexFromAlgo(heuristic_plan->algorithm);
    const int best_algorithm_id =
        hipblaslt_ext::getIndexFromAlgo(best_algorithm);
    if (best_algorithm_id != heuristic_algorithm_id) {
      const std::uint32_t verification_repetitions =
          std::max<std::uint32_t>(options.repetitions, 7);
      bool verified =
          warm_up(best_algorithm, best_workspace_bytes, options.warmup) &&
          warm_up(heuristic_plan->algorithm, heuristic_plan->workspace_bytes,
                  options.warmup);
      std::vector<double> best_samples;
      std::vector<double> heuristic_samples;
      best_samples.reserve(verification_repetitions);
      heuristic_samples.reserve(verification_repetitions);
      for (std::uint32_t repetition = 0;
           verified && repetition < verification_repetitions; ++repetition) {
        const bool best_first = (repetition % 2) == 0;
        const auto first =
            best_first ? measure_once(best_algorithm, best_workspace_bytes)
                       : measure_once(heuristic_plan->algorithm,
                                      heuristic_plan->workspace_bytes);
        const auto second =
            best_first ? measure_once(heuristic_plan->algorithm,
                                      heuristic_plan->workspace_bytes)
                       : measure_once(best_algorithm, best_workspace_bytes);
        verified = first.has_value() && second.has_value();
        if (verified) {
          best_samples.push_back(best_first ? *first : *second);
          heuristic_samples.push_back(best_first ? *second : *first);
        }
      }
      if (verified) {
        best_median_us = median(std::move(best_samples));
        heuristic_median_us = median(std::move(heuristic_samples));
        retained_tuned_algorithm =
            best_median_us < heuristic_median_us * kTuningPromotionRatio;
      } else {
        const auto fallback_median =
            measure(heuristic_plan->algorithm, heuristic_plan->workspace_bytes,
                    options.repetitions);
        if (fallback_median.has_value()) {
          heuristic_median_us = *fallback_median;
        }
      }
      if (!retained_tuned_algorithm) {
        best_algorithm = heuristic_plan->algorithm;
        best_workspace_bytes = heuristic_plan->workspace_bytes;
        if (heuristic_median_us > 0.0) {
          best_median_us = heuristic_median_us;
        }
      }
    } else {
      heuristic_median_us = best_median_us;
    }
  }
  (void)hipEventDestroy(stop_event);
  (void)hipEventDestroy(start_event);

  plan->algorithm = best_algorithm;
  plan->workspace_bytes = best_workspace_bytes;
  plan->median_nanoseconds =
      static_cast<std::uint64_t>(std::llround(best_median_us * 1000.0));
  plan->solution_name =
      hipblaslt_ext::getSolutionNameFromAlgo(impl_->handle, plan->algorithm);
  plan->kernel_name =
      hipblaslt_ext::getKernelNameFromAlgo(impl_->handle, plan->algorithm);
  plan->source = "tuned";
  plan->persistent_cache_status = "tuned";

  // Installed under the same lock as GetPlan, and held here by shared ownership
  // so the fields read below stay valid even if another shape's tuning or a
  // concurrent RunBf16 replaces this entry.
  std::shared_ptr<HipblasLtPlan> installed;
  {
    const std::lock_guard<std::mutex> guard(g_plans_mutex);
    const auto existing =
        std::ranges::find_if(impl_->plans, [&](const auto& candidate) {
          return candidate->batch_size == batch_size && candidate->m == m &&
                 candidate->k == k;
        });
    installed = std::shared_ptr<HipblasLtPlan>(std::move(plan));
    if (existing == impl_->plans.end()) {
      impl_->plans.push_back(installed);
    } else {
      *existing = installed;
    }
  }

  if (result != nullptr) {
    *result = {
        .algorithm_id = hipblaslt_ext::getIndexFromAlgo(installed->algorithm),
        .heuristic_algorithm_id = heuristic_algorithm_id,
        .solution_name = installed->solution_name,
        .kernel_name = installed->kernel_name,
        .workspace_bytes = installed->workspace_bytes,
        .median_us = best_median_us,
        .heuristic_median_us = heuristic_median_us,
        .verified_speedup = heuristic_median_us > 0.0
                                ? heuristic_median_us / best_median_us
                                : 1.0,
        .supported_algorithms = supported_algorithms,
        .measured_algorithms = measured_algorithms,
        .retained_tuned_algorithm = retained_tuned_algorithm,
    };
  }
  return true;
}

bool HipblasLtGemm::SavePlans(const std::string& path,
                              std::string* error) const {
  if (impl_ == nullptr || impl_->database_key.hardware_fingerprint.empty()) {
    if (error != nullptr) {
      *error = "hipBLASLt hardware fingerprint is unavailable";
    }
    return false;
  }

  detail::HipblasLtPlanDatabase database{
      .key = impl_->database_key,
      .records = {},
  };
  const std::lock_guard<std::mutex> guard(g_plans_mutex);
  database.records.reserve(impl_->plans.size());
  for (const auto& plan : impl_->plans) {
    const int algorithm_id = hipblaslt_ext::getIndexFromAlgo(plan->algorithm);
    if (algorithm_id < 0) {
      continue;
    }
    database.records.push_back({
        .batch_size = plan->batch_size,
        .m = plan->m,
        .k = plan->k,
        .data_type = detail::HipblasLtPlanDataType::kBfloat16,
        .algorithm_id = algorithm_id,
        .algorithm_blob = std::vector<std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(&plan->algorithm),
            reinterpret_cast<const std::uint8_t*>(&plan->algorithm) +
                sizeof(plan->algorithm)),
        .workspace_bytes = plan->workspace_bytes,
        .median_nanoseconds = plan->median_nanoseconds,
        .solution_name = plan->solution_name,
        .kernel_name = plan->kernel_name,
    });
  }
  std::ranges::sort(database.records, [](const auto& left, const auto& right) {
    return std::tie(left.batch_size, left.m, left.k) <
           std::tie(right.batch_size, right.m, right.k);
  });
  return detail::SaveHipblasLtPlanDatabase(path, database, error);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
