// Concurrent plan-cache test for the hipBLASLt BF16 GEMM path.
//
// HipblasLtGemm caches one resolved plan per (batch, M, K) shape, and a serving
// process resolves shapes from several threads at once. This test drives many
// distinct shapes through one HipblasLtGemm from several threads and asserts
// the cache's own invariants under that pressure: a shape resolves exactly once
// per instance, every other dispatch is served from an installed plan, and the
// widest shape still produces the correct product.
//
// Two lanes run at once. Reader threads scan the installed plans through
// SavePlans, which takes the cache's lock without dispatching, so they overlap
// every install the dispatchers make. Dispatcher threads each hold one mutex
// immediately around their RunBf16 invocation: exactly one thread is inside the
// library at a time, and every thread still dispatches. Serializing library
// entry that way is what lets the cache's own concurrency be tested on its own,
// since hipBLASLt's behaviour when threads enter it at the same instant is a
// separate concern.
#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "src/families/qwen/kernels/ops.hpp"
#include "src/runtime/hip/hip_utils.hpp"

namespace {

constexpr std::size_t kMatrixM = 256;
constexpr std::size_t kMatrixK = 256;
constexpr std::size_t kThreadCount = 8;
constexpr std::size_t kShapeCount = 24;
constexpr std::size_t kRounds = 12;
constexpr std::size_t kMinBatch = 4;
constexpr std::size_t kMaxBatch = kMinBatch + kShapeCount;

// Held across each RunBf16 invocation and nothing else: one thread in the
// library at a time, every thread still dispatching. See the file header.
std::mutex g_dispatch_gate;

// Default threads scanning the plan cache while the dispatchers install into
// it. ReaderCount() can change this for one run.
constexpr std::size_t kReaderCount = 2;

std::uint16_t FloatToBf16Bits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<std::uint16_t>(bits >> 16);
}

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " + message + '\n';
    std::exit(1);
  }
}

// Batch size is part of the plan key, so one distinct batch per shape gives
// kShapeCount distinct cache entries and kShapeCount insertions.
std::size_t BatchForShape(std::size_t shape) {
  return kMinBatch + shape;
}

// A rerank server holds two HipblasLtGemm objects in one process - the arena's
// and the hipBLAS fall-through singleton - so two resolutions can start from
// different objects at the same instant. One instance is the default (that is
// the evidence the single-instance runs already carry); the env var opens more
// so the gate can drive the cross-instance window.
std::size_t InstanceCount() {
  const char* value = std::getenv("GUFO_PLAN_CACHE_TEST_INSTANCES");
  if (value == nullptr) {
    return 1;
  }
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(value, &end, 10);
  Expect(end != value && parsed >= 1,
         "GUFO_PLAN_CACHE_TEST_INSTANCES is a "
         "positive integer (got: " +
             std::string(value) + ")");
  return static_cast<std::size_t>(parsed);
}

// The plan-cache scans are the concurrent half of this test, so the gate can
// widen or close them without a rebuild: 0 leaves only the dispatcher lanes.
std::size_t ReaderCount() {
  const char* value = std::getenv("GUFO_PLAN_CACHE_TEST_READERS");
  if (value == nullptr) {
    return kReaderCount;
  }
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(value, &end, 10);
  Expect(end != value,
         "GUFO_PLAN_CACHE_TEST_READERS is a non-negative integer (got: " +
             std::string(value) + ")");
  return static_cast<std::size_t>(parsed);
}

// Read-only device inputs shared by every worker.
struct DeviceBuffers {
  void* a_bf16{nullptr};
  void* x_bf16{nullptr};

  explicit DeviceBuffers(std::size_t max_batch) {
    std::vector<std::uint16_t> host(
        static_cast<std::size_t>(kMatrixM) * kMatrixK, FloatToBf16Bits(1.0F));
    HIP_CHECK(hipMalloc(&a_bf16, host.size() * sizeof(std::uint16_t)));
    HIP_CHECK(hipMemcpy(a_bf16, host.data(),
                        host.size() * sizeof(std::uint16_t),
                        hipMemcpyHostToDevice));
    // Filled from the host rather than hipMemset: memset writes bytes, so it
    // cannot express the bf16 bit pattern for 1.0 (0x3F80).
    std::vector<std::uint16_t> host_x(max_batch * kMatrixK,
                                      FloatToBf16Bits(1.0F));
    HIP_CHECK(hipMalloc(&x_bf16, host_x.size() * sizeof(std::uint16_t)));
    HIP_CHECK(hipMemcpy(x_bf16, host_x.data(),
                        host_x.size() * sizeof(std::uint16_t),
                        hipMemcpyHostToDevice));
  }

  ~DeviceBuffers() {
    (void)hipFree(x_bf16);
    (void)hipFree(a_bf16);
  }
};

// Each worker writes its own output. Sharing one y across threads would add an
// output-buffer race to a test whose claim is about the plan cache, and would
// make a failure ambiguous about which race it caught.
struct DeviceOutput {
  float* y{nullptr};

  explicit DeviceOutput(std::size_t max_batch) {
    HIP_CHECK(hipMalloc(&y, max_batch * kMatrixM * sizeof(float)));
  }

  DeviceOutput(const DeviceOutput&) = delete;
  DeviceOutput& operator=(const DeviceOutput&) = delete;

  ~DeviceOutput() { (void)hipFree(y); }
};

// Reads the whole plan vector through SavePlans: the one public entry that
// takes the cache's lock without dispatching. Every scan therefore runs against
// the dispatchers installing into that vector, which is the window the lock
// exists to close - a reader walking a vector a push_back is reallocating
// follows a plan the vector is moving.
//
// A reader takes its own output path so two writers never share one file.
void ScanPlansLoop(gufo::hip::HipblasLtGemm& gemm, const std::string& path,
                   std::atomic<bool>& stop, std::atomic<std::uint64_t>& scans,
                   std::atomic<std::uint64_t>& failures,
                   std::string& first_error) {
  while (!stop.load(std::memory_order_relaxed)) {
    std::string error;
    if (!gemm.SavePlans(path, &error)) {
      ++failures;
      if (first_error.empty()) {
        first_error = error;
      }
    }
    ++scans;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

}  // namespace

int main() {
  // Hard failure, not a skip: this target is registered under the hip;gpu
  // labels, so a tier that builds it without a device is misconfigured, and a
  // skip here would let the concurrency evidence silently disappear.
  int device_count = 0;
  const hipError_t count_status = hipGetDeviceCount(&device_count);
  if (count_status != hipSuccess || device_count == 0) {
    std::cerr << "FAIL: no HIP device available for the concurrency tier\n";
    return 1;
  }

  // Default options: no persisted plan database, so every shape resolves
  // through the heuristic path - the path a fresh server takes at ramp-up.
  const std::size_t instances = InstanceCount();
  std::vector<std::unique_ptr<gufo::hip::HipblasLtGemm>> gemms;
  gemms.reserve(instances);
  for (std::size_t instance = 0; instance < instances; ++instance) {
    gufo::hip::HipblasLtGemmOptions options;
    options.instance = "gate" + std::to_string(instance);
    gemms.push_back(
        std::make_unique<gufo::hip::HipblasLtGemm>(std::move(options)));
  }

  DeviceBuffers buffers(kMaxBatch);

  // One single-threaded dispatch before any lane starts. It completes the
  // library's one-time host initialization on a single thread, so the
  // concurrent phase below races the plan cache rather than that
  // initialization. The shape is outside the measured set and the counters
  // reset after it, so no counter sees this dispatch.
  {
    DeviceOutput warmup_output(kMaxBatch);
    const bool warmed =
        gemms.front()->RunBf16(buffers.a_bf16, buffers.x_bf16, warmup_output.y,
                               kMaxBatch, kMatrixM, kMatrixK);
    Expect(warmed, "single-threaded dispatch before the concurrent phase");
    HIP_CHECK(hipDeviceSynchronize());
  }

  // Every counter is unsigned: the totals are counts of dispatches and shapes,
  // and the cache's own counters are std::uint64_t, so each comparison below
  // stays unsigned against unsigned.
  std::atomic<std::uint64_t> failures{0};
  std::atomic<std::uint64_t> dispatches{0};
  std::atomic<std::uint64_t> resolutions{0};
  // The cache's own tally, read back after the concurrent phase: it counts what
  // the implementation resolved, independent of what each dispatch reported.
  gufo::hip::ResetHipblasLtPlanCounters();

  // The reader lanes start before the dispatchers so their scans overlap the
  // whole install window, and stop only after every dispatcher has joined.
  const std::size_t readers = ReaderCount();
  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const auto scan_directory =
      std::filesystem::temp_directory_path() /
      ("gufo-plan-cache-concurrency-" + std::to_string(stamp));
  std::filesystem::create_directories(scan_directory);
  std::atomic<bool> stop_scans{false};
  std::atomic<std::uint64_t> scans{0};
  std::atomic<std::uint64_t> scan_failures{0};
  std::vector<std::string> scan_errors(readers);
  std::vector<std::thread> scan_threads;
  scan_threads.reserve(readers);
  for (std::size_t reader = 0; reader < readers; ++reader) {
    const auto name = "plans-" + std::to_string(reader);
    const auto path = (scan_directory / name).string();
    scan_threads.emplace_back([&, reader, path] {
      ScanPlansLoop(*gemms[reader % gemms.size()], path, stop_scans, scans,
                    scan_failures, scan_errors[reader]);
    });
  }

  std::vector<std::thread> workers;
  workers.reserve(kThreadCount);
  for (std::size_t thread = 0; thread < kThreadCount; ++thread) {
    workers.emplace_back([&, thread] {
      DeviceOutput output(kMaxBatch);
      // Threads are assigned round-robin, so with two instances every pair of
      // threads resolving the same shape can land on different objects.
      auto& gemm = *gemms[thread % gemms.size()];
      for (std::size_t round = 0; round < kRounds; ++round) {
        for (std::size_t shape = 0; shape < kShapeCount; ++shape) {
          // Stagger which shape each thread resolves first so insertions into
          // the shared plan vector interleave instead of serializing by luck.
          const std::size_t index = (shape + thread * 3 + round) % kShapeCount;
          const std::size_t batch = BatchForShape(index);
          gufo::hip::HipblasLtDispatchInfo info;
          bool ok = false;
          {
            // The gate covers the library invocation and nothing else, so the
            // plan-cache lanes above stay concurrent with this dispatch.
            const std::lock_guard<std::mutex> entering(g_dispatch_gate);
            ok = gemm.RunBf16(buffers.a_bf16, buffers.x_bf16, output.y, batch,
                              kMatrixM, kMatrixK, nullptr, &info);
          }
          if (!ok) {
            ++failures;
          }
          if (!info.plan_cache_hit) {
            ++resolutions;
          }
          ++dispatches;
        }
      }
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
  stop_scans.store(true, std::memory_order_relaxed);
  for (auto& scan_thread : scan_threads) {
    scan_thread.join();
  }
  std::filesystem::remove_all(scan_directory);

  // The scans are the point of the reader lanes, so a run where they never ran
  // is a test that proved nothing.
  std::string first_scan_error;
  for (const auto& error : scan_errors) {
    if (!error.empty()) {
      first_scan_error = error;
      break;
    }
  }
  Expect(scan_failures.load() == 0,
         "every concurrent plan-cache scan saved cleanly (first error: " +
             (first_scan_error.empty() ? "none" : first_scan_error) + ")");
  Expect(
      scans.load() > 0 || readers == 0,
      "the plan-cache reader lanes ran (scans=" + std::to_string(scans.load()) +
          ", readers=" + std::to_string(readers) + ")");

  Expect(failures.load() == 0,
         "every concurrent GEMM dispatch succeeded (failures=" +
             std::to_string(failures.load()) + ")");
  Expect(dispatches.load() == kThreadCount * kRounds * kShapeCount,
         "every thread ran every round");

  // Each distinct shape resolves exactly once per instance, so kShapeCount of
  // the dispatches miss for every object that has to resolve it. A second
  // resolution of the same shape means the lookup missed an entry another
  // thread was inserting - the double-insert the unsynchronized vector allowed.
  const std::uint64_t expected_resolutions = instances * kShapeCount;
  Expect(resolutions.load() == expected_resolutions,
         "each distinct shape resolved exactly once per instance "
         "(resolutions=" +
             std::to_string(resolutions.load()) + ", expected " +
             std::to_string(expected_resolutions) + ")");

  // The same invariant from the cache side. Resolution runs under its own lock
  // and outside the plan-map lock, so two threads that miss on one shape can
  // both reach the resolution path; the second re-reads the map and adopts the
  // peer's plan instead of resolving again, which is what these two counters
  // pin. They also pin the opposite failure: a lookup that misses an installed
  // plan and resolves a shape twice.
  const std::uint64_t resolved = gufo::hip::HipblasLtPlanResolutions();
  const std::uint64_t hits = gufo::hip::HipblasLtPlanCacheHits();
  Expect(resolved == expected_resolutions,
         "the cache resolved each distinct shape once per instance (cache "
         "resolutions=" +
             std::to_string(resolved) + ", expected " +
             std::to_string(expected_resolutions) + ")");
  Expect(hits == dispatches.load() - expected_resolutions,
         "every other dispatch was served from the cache (hits=" +
             std::to_string(hits) + ", expected " +
             std::to_string(dispatches.load() - expected_resolutions) + ")");

  // Numerical check on the widest shape: A and X are all 1.0, so each output
  // element is the dot product of length kMatrixK. A corrupted plan (wrong
  // algorithm, wrong layout, or a plan the vector moved under a reader) shows
  // up here as a wrong value rather than a crash.
  const std::size_t batch = BatchForShape(kShapeCount - 1);
  DeviceOutput output(kMaxBatch);
  Expect(gemms.front()->RunBf16(buffers.a_bf16, buffers.x_bf16, output.y, batch,
                                kMatrixM, kMatrixK),
         "single-threaded dispatch after the concurrent phase");
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<float> host_y(batch * kMatrixM, 0.0F);
  HIP_CHECK(hipMemcpy(host_y.data(), output.y, host_y.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  const float expected = static_cast<float>(kMatrixK);
  for (const float value : host_y) {
    Expect(value == expected,
           "concurrent plan cache produced correct output (expected " +
               std::to_string(expected) + ", got " + std::to_string(value) +
               ")");
  }

  // Reaching the normal exit path runs the static destructors, which is where
  // a plan still referenced after the cache released it shows up. std::flush
  // first: the exit handler writes the failure line through _exit, which does
  // not flush, and this result line must be in the log either way.
  std::cout << "PASS: hipBLASLt plan cache under " << kThreadCount
            << " concurrent threads across " << instances << " instance(s) ("
            << dispatches.load() << " dispatches, " << kShapeCount
            << " distinct shapes, " << resolved << " resolutions, "
            << scans.load() << " concurrent plan-cache scans)" << std::flush;
  return 0;
}
