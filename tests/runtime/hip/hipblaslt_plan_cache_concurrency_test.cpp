// Concurrent plan-cache test for the hipBLASLt BF16 GEMM path.
//
// HipblasLtGemm caches one resolved plan per (batch, M, K) shape. Concurrent
// rerank requests resolve different shapes, so before plans_mutex existed a
// find_if over the plan vector raced a push_back that reallocated it: the
// reader followed a plan the vector was moving, and the engine aborted with
// HSA_STATUS_ERROR_MEMORY_FAULT inside a Tensile kernel at >=4 in-flight
// requests. This test drives many distinct shapes through one HipblasLtGemm
// from several threads at once, which is the window that used to corrupt.
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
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
  // through the heuristic path - the path a fresh server takes at ramp-up, and
  // the one where Tensile's lazy host-library init used to race.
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

  std::atomic<int> failures{0};
  std::atomic<int> dispatches{0};
  std::atomic<int> resolutions{0};
  // The cache's own tally, read back after the concurrent phase: it counts what
  // the implementation resolved, independent of what each dispatch reported.
  gufo::hip::ResetHipblasLtPlanCounters();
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
          const bool ok =
              gemm.RunBf16(buffers.a_bf16, buffers.x_bf16, output.y, batch,
                           kMatrixM, kMatrixK, nullptr, &info);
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

  Expect(failures.load() == 0,
         "every concurrent GEMM dispatch succeeded (failures=" +
             std::to_string(failures.load()) + ")");
  Expect(dispatches.load() ==
             static_cast<int>(kThreadCount * kRounds * kShapeCount),
         "every thread ran every round");

  // Each distinct shape resolves exactly once per instance, so kShapeCount of
  // the dispatches miss for every object that has to resolve it. A second
  // resolution of the same shape means the lookup missed an entry another
  // thread was inserting - the double-insert the unsynchronized vector allowed.
  const int expected_resolutions = static_cast<int>(instances * kShapeCount);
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
  Expect(hits == static_cast<std::uint64_t>(dispatches.load() -
                                            expected_resolutions),
         "every other dispatch was served from the cache (hits=" +
             std::to_string(hits) + ", expected " +
             std::to_string(static_cast<std::uint64_t>(dispatches.load() -
                                                       expected_resolutions)) +
             ")");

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

  std::cout << "PASS: hipBLASLt plan cache under " << kThreadCount
            << " concurrent threads across " << instances << " instance(s) ("
            << dispatches.load() << " dispatches, " << kShapeCount
            << " distinct shapes, " << resolved << " resolutions)\n";
  return 0;
}
