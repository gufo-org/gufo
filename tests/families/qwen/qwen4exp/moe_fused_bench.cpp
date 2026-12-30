// Times the routed experts of 1-8 token rows (diagnostic): gate, up and down
// projection as a decode pass launches them, one launch where
// qwen4exp_mmq_moe_one_launch covers the formats, on experts drawn at random
// from one layer's worth of weights, so that nothing is left in the caches.
//
// moe_fused_bench [launches] [rounds] [widest] [separate]
//
// A nonzero `separate` keeps the gate/up and down launches apart. Prints for
// every format pair and width the median microseconds of a launch, the rate
// at which it read its weights, and a hash of the last outputs.
#include <gufo/ext/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace {

namespace q = gufo::models::qwen4exp::rocm;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

std::uint32_t Next(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

struct Format {
  q::WeightType type;
  const char* name;
  std::size_t values, bytes;
};
constexpr Format kQ4K{q::WeightType::kQ4_K, "Q4_K", 256, 144};
constexpr Format kQ5K{q::WeightType::kQ5_K, "Q5_K", 256, 176};
constexpr Format kQ6K{q::WeightType::kQ6_K, "Q6_K", 256, 210};
constexpr Format kQ51{q::WeightType::kQ5_1, "Q5_1", 32, 24};
constexpr Format kQ80{q::WeightType::kQ8_0, "Q8_0", 32, 34};

std::vector<std::uint8_t> Packed(const Format& f, std::size_t values,
                                 std::uint32_t seed) {
  std::vector<std::uint8_t> host(values / f.values * f.bytes);
  for (std::size_t i = 0; i + 4 <= host.size(); i += 4) {
    const std::uint32_t v = Next(&seed);
    std::memcpy(host.data() + i, &v, 4);
  }
  for (std::size_t b = 0; b < host.size(); b += f.bytes) {
    const float d =
        4e-4F * (1.0F + static_cast<float>(Next(&seed) % 256) / 512);
    const __half scale = __float2half(f.values == 256 ? d : 4 * d);
    const __half low = __float2half(f.values == 256 ? d / 2 : -64 * d);
    const __half small = __float2half(d / 24);
    if (f.type == q::WeightType::kQ6_K) {
      std::memcpy(host.data() + b + 208, &small, 2);
      continue;
    }
    std::memcpy(host.data() + b, &scale, 2);
    if (f.type != q::WeightType::kQ8_0)
      std::memcpy(host.data() + b + 2, &low, 2);
  }
  return host;
}

void* Upload(const void* data, std::size_t bytes) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, bytes), "hipMalloc");
  CheckHip(hipMemcpy(p, data, bytes, hipMemcpyHostToDevice), "upload");
  return p;
}

/// A layer's projection: one random megabyte-sized expert, repeated.
void* Experts(const Format& f, std::size_t values, int experts,
              std::uint32_t seed) {
  const auto one = Packed(f, values, seed);
  void* p = nullptr;
  CheckHip(hipMalloc(&p, one.size() * experts), "hipMalloc");
  for (int e = 0; e < experts; ++e)
    CheckHip(hipMemcpy(static_cast<std::uint8_t*>(p) + e * one.size(),
                       one.data(), one.size(), hipMemcpyHostToDevice),
             "experts");
  return p;
}

std::uint64_t Hash(const float* p, std::size_t n) {
  std::vector<std::uint8_t> host(n * sizeof(float));
  CheckHip(hipMemcpy(host.data(), p, host.size(), hipMemcpyDeviceToHost),
           "download");
  std::uint64_t hash = 1469598103934665603ULL;
  for (const std::uint8_t c : host)
    hash = (hash ^ c) * 1099511628211ULL;
  return hash;
}

struct Shape {
  int hidden, ff, used, experts;
};

void Run(const Format& up_format, const Format& down_format, const Shape& s,
         int launches, int rounds, int widest, bool separate,
         hipStream_t stream) {
  const int type = static_cast<int>(up_format.type);
  const int down_type = static_cast<int>(down_format.type);
  const std::size_t values = std::size_t(s.hidden) * s.ff;
  void* gate = Experts(up_format, values, s.experts, 0x6A7F);
  void* up = Experts(up_format, values, s.experts, 0x0B0C);
  void* down = Experts(down_format, values, s.experts, 0xD0E2);
  const std::size_t expert_bytes =
      values / up_format.values * up_format.bytes * 2 +
      values / down_format.values * down_format.bytes;
  constexpr int kWidest = 8;
  std::uint32_t state = 0xF05EEU;
  std::vector<float> x(std::size_t(kWidest) * s.hidden);
  for (float& v : x)
    v = static_cast<float>(static_cast<int>(Next(&state) & 0xFFFF) - 32768) /
        16384.0F;
  auto* dx = static_cast<float*>(Upload(x.data(), x.size() * sizeof(float)));
  const std::vector<std::uint32_t> zeros(4096, 0);
  auto* counters = static_cast<std::uint32_t*>(
      Upload(zeros.data(), zeros.size() * sizeof(std::uint32_t)));
  const int slots = kWidest * s.used;
  void* glu = nullptr;
  void* out = nullptr;
  void* xq = nullptr;
  CheckHip(hipMalloc(&glu, sizeof(float) * slots * s.ff), "glu");
  CheckHip(hipMalloc(&out, sizeof(float) * slots * s.hidden), "out");
  CheckHip(hipMalloc(&xq, qwen4exp_mmq_q8_1_bytes(kWidest, s.hidden)), "xq");
  for (int tokens = 1; tokens <= widest; ++tokens) {
    if (qwen4exp_mmq_quantize_q8_1(dx, xq, tokens, s.hidden, stream) != 0)
      throw std::runtime_error("quantize");
    // A token's experts are distinct; a third of a row's are the first
    // row's, about what drafted tokens share.
    std::vector<std::int32_t> ids(std::size_t(launches) * tokens * s.used);
    double distinct = 0;
    for (int l = 0; l < launches; ++l) {
      std::int32_t* row = ids.data() + std::size_t(l) * tokens * s.used;
      std::vector<std::int32_t> all;
      for (int t = 0; t < tokens; ++t) {
        std::vector<std::int32_t> own;
        while (static_cast<int>(own.size()) < s.used) {
          const int e = t > 0 && static_cast<int>(Next(&state) % 100) < 33
                            ? row[Next(&state) % s.used]
                            : static_cast<int>(Next(&state) % s.experts);
          if (std::find(own.begin(), own.end(), e) == own.end())
            own.push_back(e);
        }
        std::copy(own.begin(), own.end(), row + t * s.used);
        all.insert(all.end(), own.begin(), own.end());
      }
      std::sort(all.begin(), all.end());
      distinct += static_cast<double>(std::unique(all.begin(), all.end()) -
                                      all.begin());
    }
    distinct /= launches;
    auto* di = static_cast<std::int32_t*>(
        Upload(ids.data(), ids.size() * sizeof(std::int32_t)));
    const bool one =
        !separate && qwen4exp_mmq_moe_one_launch(type, down_type, s.ff,
                                                 s.hidden, s.used, tokens);
    const auto launch = [&](int l) {
      const std::int32_t* row = di + std::size_t(l) * tokens * s.used;
      auto* g = static_cast<float*>(glu);
      auto* d = static_cast<float*>(out);
      if (one || (tokens == 1 && !separate)) {
        if (qwen4exp_mmq_moe_gated_down_vec(
                type, gate, up, xq, row, g, down_type, down, d, s.ff, s.hidden,
                s.experts, s.used, tokens, counters, stream) != 0)
          throw std::runtime_error("one launch");
        return;
      }
      if (qwen4exp_mmq_moe_gated_vec_preq(type, gate, up, xq, row, g, s.ff,
                                          s.hidden, tokens, s.experts, s.used,
                                          stream) != 0 ||
          qwen4exp_mmq_moe_vec(down_type, down, g, row, d, s.hidden, s.ff,
                               tokens * s.used, s.experts, 1, stream) != 0)
        throw std::runtime_error("separate launches");
    };
    hipEvent_t start, stop;
    CheckHip(hipEventCreate(&start), "event");
    CheckHip(hipEventCreate(&stop), "event");
    std::vector<double> times;
    for (int r = 0; r < rounds + 1; ++r) {
      CheckHip(hipEventRecord(start, stream), "record");
      for (int l = 0; l < launches; ++l)
        launch(l);
      CheckHip(hipEventRecord(stop, stream), "record");
      CheckHip(hipEventSynchronize(stop), "sync");
      float ms = 0.0F;
      CheckHip(hipEventElapsedTime(&ms, start, stop), "elapsed");
      if (r > 0)
        times.push_back(1000.0 * ms / launches);
    }
    std::sort(times.begin(), times.end());
    const double us = times[times.size() / 2];
    std::printf(
        "%s+%s %d/%d  rows %d  %8.2f us  %6.1f GB/s  %s  glu %016llx  "
        "down %016llx\n",
        up_format.name, down_format.name, s.hidden, s.ff, tokens, us,
        distinct * static_cast<double>(expert_bytes) / us / 1000,
        one ? "one" : "sep",
        static_cast<unsigned long long>(Hash(
            static_cast<float*>(glu), std::size_t(tokens) * s.used * s.ff)),
        static_cast<unsigned long long>(
            Hash(static_cast<float*>(out),
                 std::size_t(tokens) * s.used * s.hidden)));
    std::fflush(stdout);
    CheckHip(hipFree(di), "free");
    (void)hipEventDestroy(start);
    (void)hipEventDestroy(stop);
  }
  for (void* p : {gate, up, down, static_cast<void*>(dx),
                  static_cast<void*>(counters), glu, out, xq})
    CheckHip(hipFree(p), "free");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const int launches = argc > 1 ? std::atoi(argv[1]) : 64;
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 9;
    const int widest = argc > 3 ? std::clamp(std::atoi(argv[3]), 1, 8) : 8;
    const bool separate = argc > 4 && std::atoi(argv[4]) != 0;
    hipStream_t stream = nullptr;
    CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
    constexpr Shape kQwen4{2048, 512, 8, 256};
    constexpr Shape kFlashNext{2560, 640, 10, 512};
    Run(kQ4K, kQ5K, kQwen4, launches, rounds, widest, separate, stream);
    Run(kQ4K, kQ6K, kQwen4, launches, rounds, widest, separate, stream);
    Run(kQ5K, kQ6K, kQwen4, launches, rounds, widest, separate, stream);
    Run(kQ5K, kQ5K, kQwen4, launches, rounds, widest, separate, stream);
    Run(kQ80, kQ80, kQwen4, launches, rounds, widest, separate, stream);
    Run(kQ4K, kQ51, kFlashNext, launches, rounds, widest, separate, stream);
    Run(kQ4K, kQ80, kFlashNext, launches, rounds, widest, separate, stream);
    Run(kQ5K, kQ80, kFlashNext, launches, rounds, widest, separate, stream);
    Run(kQ80, kQ80, kFlashNext, launches, rounds, widest, separate, stream);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
