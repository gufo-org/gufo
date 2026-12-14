// Times the fused GDN prefill recurrence (diagnostic): one GatedDeltaNet
// call over convolved rows with F16 output, as a served prompt pass below
// the raw-epilogue threshold runs it.
//
// gdn_bench [tokens] [reps] [v_heads] [raw]
//
// `v_heads` picks the geometry: 32 (Qwen4-35B-A3B, the default) or 48
// (Flash-Next); both have 16 key heads of 128.
//
// Prints the median microseconds per call and an FNV-1a hash of the output
// rows and final state, so a change to the kernel can be checked for
// bit-identical results.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace {

namespace q = gufo::models::qwen4exp::rocm;

constexpr std::uint32_t kKHeads = 16;
constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kKernel = 4;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

std::vector<float> Values(std::size_t count, std::uint32_t seed, float scale,
                          float offset = 0.0F) {
  std::vector<float> v(count);
  for (auto& x : v) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    x = offset + scale * (static_cast<float>(seed % 20001) / 10000.0F - 1.0F);
  }
  return v;
}

float* Upload(const std::vector<float>& host) {
  float* p = nullptr;
  CheckHip(hipMalloc(&p, host.size() * sizeof(float)), "hipMalloc");
  CheckHip(hipMemcpy(p, host.data(), host.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "upload");
  return p;
}

std::uint64_t Fnv(const void* data, std::size_t bytes, std::uint64_t h) {
  const auto* p = static_cast<const std::uint8_t*>(data);
  for (std::size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 0x100000001b3ULL;
  }
  return h;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::uint32_t tokens =
        argc > 1 ? static_cast<std::uint32_t>(std::atoi(argv[1])) : 1749;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 20;
    const std::uint32_t v_heads =
        argc > 3 ? static_cast<std::uint32_t>(std::atoi(argv[3])) : 32;
    const std::uint32_t channels = 2 * kKHeads * kDim + v_heads * kDim;
    const std::uint32_t z_dim = v_heads * kDim;
    const std::size_t state_count = std::size_t{v_heads} * kDim * kDim;
    // Convolved q/k/v rows sit in the scratch's leading rows.
    float* scratch = Upload(
        Values(std::size_t{tokens + kKernel} * channels, 0x5B1101U, 1.0F));
    float* z = Upload(Values(std::size_t{tokens} * z_dim, 0x5B1102U, 2.0F));
    float* alpha_beta =
        Upload(Values(std::size_t{tokens} * 2 * v_heads, 0x5B1103U, 2.0F));
    float* conv_w =
        Upload(Values(std::size_t{channels} * kKernel, 0x5B1104U, 0.5F));
    float* a = Upload(Values(v_heads, 0x5B1105U, 1.0F, -1.5F));
    float* dt = Upload(Values(v_heads, 0x5B1106U, 1.0F));
    float* norm_w = Upload(Values(kDim, 0x5B1107U, 0.5F, 1.0F));
    float* conv_state =
        Upload(Values(std::size_t{kKernel - 1} * channels, 0x5B1108U, 1.0F));
    const auto state0 = Values(state_count, 0x5B1109U, 0.1F);
    float* state = Upload(state0);
    __half* out = nullptr;
    CheckHip(hipMalloc(&out, std::size_t{tokens} * z_dim * sizeof(__half)),
             "hipMalloc");
    // `raw`: the served long-pass route, the recurrence beside a Z
    // projection (its event already complete here) and a separate epilogue.
    const bool raw_route = argc > 4 && std::string(argv[4]) == "raw";
    float* raw = nullptr;
    hipEvent_t z_ready = nullptr;
    if (raw_route) {
      CheckHip(hipMalloc(&raw, std::size_t{tokens} * z_dim * sizeof(float)),
               "hipMalloc");
      CheckHip(hipEventCreate(&z_ready), "event");
      CheckHip(hipEventRecord(z_ready, nullptr), "record");
    }
    const auto run = [&] {
      if (!q::GatedDeltaNet(scratch, channels, z, z_dim, alpha_beta, conv_w, a,
                            dt, norm_w, conv_state, scratch, nullptr, nullptr,
                            raw, state, nullptr, nullptr, {}, {}, tokens,
                            kKHeads, v_heads, kDim, kKernel, true, true, 1e-6F,
                            nullptr, out, {}, z_dim, nullptr, z_ready))
        throw std::runtime_error("GatedDeltaNet failed");
    };
    // One pass from the initial state gives the hashed result.
    run();
    CheckHip(hipDeviceSynchronize(), "sync");
    std::vector<__half> rows(std::size_t{tokens} * z_dim);
    std::vector<float> final_state(state_count);
    CheckHip(hipMemcpy(rows.data(), out, rows.size() * sizeof(__half),
                       hipMemcpyDeviceToHost),
             "rows");
    CheckHip(
        hipMemcpy(final_state.data(), state, final_state.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "state");
    std::uint64_t h = 0xcbf29ce484222325ULL;
    h = Fnv(rows.data(), rows.size() * sizeof(__half), h);
    h = Fnv(final_state.data(), final_state.size() * sizeof(float), h);
    hipEvent_t start, stop;
    CheckHip(hipEventCreate(&start), "event");
    CheckHip(hipEventCreate(&stop), "event");
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
      CheckHip(hipMemcpy(state, state0.data(), state0.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "state reset");
      CheckHip(hipEventRecord(start, nullptr), "record");
      run();
      CheckHip(hipEventRecord(stop, nullptr), "record");
      CheckHip(hipEventSynchronize(stop), "sync");
      float t = 0;
      CheckHip(hipEventElapsedTime(&t, start, stop), "elapsed");
      ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    std::printf("tokens %u v_heads %u: %.1f us (min %.1f) hash %016llx\n",
                tokens, v_heads, 1000.0F * ms[ms.size() / 2],
                1000.0F * ms.front(), static_cast<unsigned long long>(h));
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
