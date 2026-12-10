// Concurrent first-entry stress for the hipBLASLt BF16 GEMM path.
//
// A serving process resolves and dispatches new GEMM shapes from several
// request threads at once, so many threads enter hipBLASLt for the first time
// on a given shape simultaneously. This test drives that pattern directly:
// kThreadCount threads resolve+dispatch kShapeCount distinct cold bf16 shapes
// through one HipblasLtGemm with no serialization around the library call,
// then the widest shape is checked for finite, correct output.
//
// GUFO_ENTRY_STRESS_INSTANCES selects how many HipblasLtGemm objects share
// the storm (default 1, so all threads share one plan cache; setting it to
// kThreadCount gives every thread its own instance, which removes the
// application-side plan sharing and leaves only concurrent library entry).
// Every instance uses ignore_environment so no persisted plan database can
// warm a shape: each shape resolves through the heuristic path exactly like a
// fresh server at ramp-up.
#include <hip/hip_runtime.h>

#include <atomic>
#include <cmath>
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
constexpr float kTolerance = 1.0e-3F;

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
// kShapeCount distinct cold shapes.
std::size_t BatchForShape(std::size_t shape) {
  return kMinBatch + shape;
}

// One instance is the default (all threads share one plan cache). Up to
// kThreadCount instances give every thread a private object, so a run with
// the maximum exercises concurrent library entry with no shared
// application-side state.
std::size_t InstanceCount() {
  const char* value = std::getenv("GUFO_ENTRY_STRESS_INSTANCES");
  if (value == nullptr) {
    return 1;
  }
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(value, &end, 10);
  Expect(end != value && parsed >= 1 && parsed <= kThreadCount,
         "GUFO_ENTRY_STRESS_INSTANCES is 1.." + std::to_string(kThreadCount) +
             " (got: " + std::string(value) + ")");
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

// Each worker writes its own output so a wrong value is never ambiguous about
// which dispatch produced it.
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
    std::cerr << "FAIL: no HIP device available for the entry stress tier\n";
    return 1;
  }

  // ignore_environment closes the persisted plan database even when the host
  // exports GUFO_HIPBLASLT_PLAN_CACHE, so every shape in the storm below is
  // cold and resolves through the heuristic path.
  const std::size_t instances = InstanceCount();
  std::vector<std::unique_ptr<gufo::hip::HipblasLtGemm>> gemms;
  gemms.reserve(instances);
  for (std::size_t instance = 0; instance < instances; ++instance) {
    gufo::hip::HipblasLtGemmOptions options;
    options.ignore_environment = true;
    gemms.push_back(
        std::make_unique<gufo::hip::HipblasLtGemm>(std::move(options)));
  }

  DeviceBuffers buffers(kMaxBatch);

  // One single-threaded dispatch before any lane starts. It completes the
  // library's one-time host initialization on a single thread, so the
  // concurrent phase below races first entry per shape rather than that
  // initialization. The shape is outside the measured set.
  {
    DeviceOutput warmup_output(kMaxBatch);
    const bool warmed =
        gemms.front()->RunBf16(buffers.a_bf16, buffers.x_bf16, warmup_output.y,
                               kMaxBatch, kMatrixM, kMatrixK);
    Expect(warmed, "single-threaded dispatch before the concurrent phase");
    HIP_CHECK(hipDeviceSynchronize());
  }

  // Every counter is unsigned to match the dispatch arithmetic below. The
  // resolution count is reported, not pinned: the plan cache is shared state
  // under this storm by design, so how many times a shape resolves is
  // information, not an invariant of this test.
  std::atomic<std::uint64_t> failures{0};
  std::atomic<std::uint64_t> dispatches{0};
  std::atomic<std::uint64_t> resolutions{0};

  std::vector<std::thread> workers;
  workers.reserve(kThreadCount);
  for (std::size_t thread = 0; thread < kThreadCount; ++thread) {
    workers.emplace_back([&, thread] {
      DeviceOutput output(kMaxBatch);
      // Threads are assigned round-robin, so with more than one instance
      // threads resolving the same shape can land on different objects.
      auto& gemm = *gemms[thread % gemms.size()];
      for (std::size_t round = 0; round < kRounds; ++round) {
        for (std::size_t shape = 0; shape < kShapeCount; ++shape) {
          // Stagger which shape each thread resolves first so first entries
          // interleave instead of serializing by luck.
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

  // Faults raised by a kernel launch surface at the next synchronization, so
  // this call is what converts an asynchronous illegal-memory-access into a
  // named failure instead of a silent pass.
  HIP_CHECK(hipDeviceSynchronize());

  Expect(failures.load() == 0,
         "every concurrent GEMM dispatch succeeded (failures=" +
             std::to_string(failures.load()) + ")");
  Expect(dispatches.load() == kThreadCount * kRounds * kShapeCount,
         "every thread ran every round");

  // Numerical check on the widest shape: A and X are all 1.0, so each output
  // element is the dot product of length kMatrixK. A corrupted plan (wrong
  // algorithm, wrong layout) shows up here as a wrong value rather than a
  // crash.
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
    Expect(std::isfinite(value) && std::fabs(value - expected) <= kTolerance,
           "concurrent entry produced correct output (expected " +
               std::to_string(expected) + ", got " + std::to_string(value) +
               ")");
  }

  // Reaching the normal exit path runs the static destructors, which is where
  // a plan still referenced after the cache released it shows up. std::flush
  // first: the exit handler writes the failure line through _exit, which does
  // not flush, and this result line must be in the log either way.
  std::cout << "PASS: hipBLASLt BF16 entry stress with " << kThreadCount
            << " concurrent threads across " << instances << " instance(s) ("
            << dispatches.load() << " dispatches, " << kShapeCount
            << " distinct cold shapes, " << resolutions.load()
            << " resolutions)" << std::flush;
  return 0;
}
