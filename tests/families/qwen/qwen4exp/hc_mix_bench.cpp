// Times one decode HC mixer (diagnostic): the five-launch sequence
// (HcCombineQ8_1, Q8_0 down projection, SiluScaleQ8_1, Q8_0 up projection,
// HcMixEpilogue) against HcMixQ8Fused, both replayed from hipGraphs as decode
// runs them. Each graph holds `mixers` consecutive mixers whose weights
// rotate through `copies` sets (~7 MB each), well past the 32 MiB MALL.
//
// hc_mix_bench [mixers] [copies] [replays] [hidden] [moe] [next_bytes] [c12]
//              [cached]
//
// A nonzero `moe` runs the fused MoE epilogue first and `next_bytes` loads
// that much of another weight copy into the cache, as decode steps do.
//
// `hidden` picks the geometry: 2560 (Flash-Next, rank 320, the default) or
// 2048 (Qwen4-35B-A3B, rank 256).
//
// A nonzero `cached` times only the fused mixer of that many tokens (1, 2, 4
// or 8), with every copy read into the MALL first, as the step reader does:
// `mixers` and `copies` of 4 and 4 fit.
//
// Prints the median over alternating rounds of each graph's median
// microseconds per mixer for 1, 2, 4 and 8 tokens.
#include <gufo/ext/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"

namespace {

namespace q = gufo::models::qwen4exp::rocm;

constexpr std::uint32_t kStreams = 4;
constexpr std::uint32_t kMaxTokens = 8;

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

void* Device(std::size_t bytes) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, bytes), "hipMalloc");
  CheckHip(hipMemset(p, 0, bytes), "hipMemset");
  return p;
}

void* Q8Weights(std::size_t blocks, std::uint32_t seed) {
  std::vector<std::uint8_t> host(blocks * 34);
  for (std::size_t b = 0; b < blocks; ++b) {
    const __half d =
        __float2half_rn(static_cast<float>(1 + Next(&seed) % 13) / 2048.0F);
    std::memcpy(host.data() + b * 34, &d, sizeof(d));
    for (std::size_t j = 0; j < 32; ++j)
      host[b * 34 + 2 + j] =
          static_cast<std::uint8_t>(static_cast<int>(Next(&seed) % 255) - 127);
  }
  void* p = Device(host.size());
  CheckHip(hipMemcpy(p, host.data(), host.size(), hipMemcpyHostToDevice),
           "weights");
  return p;
}

/// BF16 rows of Gaussian weights as stored, and their 12.25-bit copy with its
/// escaped blocks.
struct C12Rows {
  void* bf16;
  void* rows;
  void* side;
};
C12Rows C12RowsOf(std::size_t rows, std::size_t cols, std::uint32_t seed) {
  std::vector<std::uint16_t> host(rows * cols);
  for (std::uint16_t& w : host) {
    float v = 0.0F;
    for (int i = 0; i < 12; ++i)
      v += static_cast<float>(Next(&seed) & 0xFFFF) / 65536.0F;
    v = (v - 6.0F) * 0.01F;
    std::uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    w = static_cast<std::uint16_t>(bits >> 16);
  }
  std::vector<std::uint8_t> packed(rows * cols / 32 * q::kC12BlockBytes);
  std::vector<std::uint16_t> side;
  if (!q::EncodeC12(host.data(), host.data(), rows, cols, packed.data(), &side,
                    rows * cols / 32))
    throw std::runtime_error("EncodeC12");
  side.resize(side.size() + 32);
  const auto upload = [](const void* p, std::size_t bytes) {
    void* d = Device(bytes);
    CheckHip(hipMemcpy(d, p, bytes, hipMemcpyHostToDevice), "rows");
    return d;
  };
  return {upload(host.data(), host.size() * 2),
          upload(packed.data(), packed.size()),
          upload(side.data(), side.size() * 2)};
}

float* Values(std::size_t count, std::uint32_t seed, float scale,
              float offset = 0.0F) {
  std::vector<float> host(count);
  for (float& v : host)
    v = offset +
        scale *
            static_cast<float>(static_cast<int>(Next(&seed) & 0xFFFF) - 32768) /
            32768.0F;
  auto* p = static_cast<float*>(Device(count * sizeof(float)));
  CheckHip(
      hipMemcpy(p, host.data(), count * sizeof(float), hipMemcpyHostToDevice),
      "values");
  return p;
}

double MedianMicros(hipGraphExec_t exec, hipStream_t stream, int replays,
                    int mixers) {
  hipEvent_t start, stop;
  CheckHip(hipEventCreate(&start), "event");
  CheckHip(hipEventCreate(&stop), "event");
  for (int i = 0; i < 3; ++i)
    CheckHip(hipGraphLaunch(exec, stream), "warm replay");
  std::vector<double> times;
  for (int i = 0; i < replays; ++i) {
    CheckHip(hipEventRecord(start, stream), "record");
    CheckHip(hipGraphLaunch(exec, stream), "replay");
    CheckHip(hipEventRecord(stop, stream), "record");
    CheckHip(hipEventSynchronize(stop), "sync");
    float ms = 0.0F;
    CheckHip(hipEventElapsedTime(&ms, start, stop), "elapsed");
    times.push_back(1000.0 * ms / mixers);
  }
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

hipGraphExec_t Capture(hipStream_t stream, const std::function<void()>& body) {
  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
           "capture");
  body();
  CheckHip(hipStreamEndCapture(stream, &graph), "capture end");
  CheckHip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
           "instantiate");
  (void)hipGraphDestroy(graph);
  return exec;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const int mixers = argc > 1 ? std::atoi(argv[1]) : 48;
    const int copies = argc > 2 ? std::atoi(argv[2]) : 16;
    const int replays = argc > 3 ? std::atoi(argv[3]) : 21;
    const std::uint32_t kHidden = argc > 4 ? std::atoi(argv[4]) : 2560;
    const std::uint32_t kRank = kHidden == 2048 ? 256 : 320;
    // As a decode step launches it: the MoE epilogue first, and the head of
    // the next projection's weights loaded by the idle blocks.
    const bool moe = argc > 5 && std::atoi(argv[5]) != 0;
    const std::size_t next_bytes =
        argc > 6 ? std::size_t(std::atoll(argv[6])) / 16 * 16 : 0;
    // The projections' format: Q8_0, or BF16 in 12.25 bits.
    const bool c12 = argc > 7 && std::atoi(argv[7]) != 0;
    const std::uint32_t cached = argc > 8 ? std::atoi(argv[8]) : 0;
    constexpr std::uint32_t kSlots = 8;
    const std::uint32_t kDim = kHidden * kStreams;
    hipStream_t stream = nullptr;
    CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
    std::vector<void*> down(copies), up(copies);
    std::vector<C12Rows> down12(copies), up12(copies);
    for (int i = 0; i < copies; ++i) {
      if (c12) {
        down12[i] = C12RowsOf(kRank, kDim, 0x1000U + i);
        up12[i] = C12RowsOf(kDim, kRank, 0x2000U + i);
        continue;
      }
      down[i] = Q8Weights(std::size_t{kRank} * kDim / 32, 0x1000U + i);
      up[i] = Q8Weights(std::size_t{kDim} * kRank / 32, 0x2000U + i);
    }
    const std::uint32_t parts = q::HcInjectParts(kHidden);
    const auto lo_cols =
        static_cast<std::uint32_t>(qwen4exp_mmq_q8_1_bytes(1, kRank) / 36 * 32);
    float* res = Values(std::size_t{kMaxTokens} * kDim, 1, 1.0F);
    float* block_out = Values(std::size_t{kMaxTokens} * kHidden, 2, 0.01F);
    float* inject = Values(std::size_t{kMaxTokens} * kStreams * parts, 3, 0.0F);
    float* gamma = Values(kDim, 4, 0.25F, 1.0F);
    float* inject_w = Values(std::size_t{kStreams} * kDim, 5, 0.02F);
    auto* xn = static_cast<float*>(Device(sizeof(float) * kMaxTokens * kDim));
    void* xn_q8 = Device(qwen4exp_mmq_q8_1_bytes(kMaxTokens, kDim));
    auto* lo = static_cast<float*>(Device(sizeof(float) * kMaxTokens * kRank));
    void* lo_q8 = Device(qwen4exp_mmq_q8_1_bytes(kMaxTokens, kRank));
    auto* gate = static_cast<float*>(Device(sizeof(float) * kMaxTokens * kDim));
    auto* mixed =
        static_cast<float*>(Device(sizeof(float) * kMaxTokens * kHidden));
    void* mixed_q8 = Device(qwen4exp_mmq_q8_1_bytes(kMaxTokens, kHidden));
    float* moe_out =
        Values(std::size_t{kMaxTokens} * kSlots * kHidden, 6, 0.01F);
    float* moe_weights = Values(std::size_t{kMaxTokens} * kSlots, 7, 0.1F);
    float* moe_shared = Values(std::size_t{kMaxTokens} * kHidden, 8, 0.01F);
    float* moe_gate = Values(std::size_t{kMaxTokens} * 257, 9, 1.0F);
    std::vector<void*> next(copies);
    for (int i = 0; i < copies; ++i)
      next[i] = next_bytes != 0 ? Device(next_bytes) : nullptr;
    // The mixers chain through one inject buffer, as a decode step does;
    // block_out stays tiny so the residual stays bounded across replays.
    void* state =
        Device(q::testing::OpsForHidden(kHidden).hc_mix_q8_fused_state_bytes());
    // cold_us: with the caches evicted between mixers, as in a decode step.
    constexpr std::size_t kEvictBytes = std::size_t{64} << 20;
    void* evicting = Device(kEvictBytes);
    std::printf("tokens  five-launch_us  fused_us  speedup  cold_us\n");
    for (const std::uint32_t n : {1U, 2U, 4U, 8U}) {
      if (cached != 0 && cached != n)
        continue;
      const auto old_exec = Capture(stream, [&] {
        for (int m = 0; m < mixers; ++m) {
          const int c = m % copies;
          if (c12) {
            const auto bf16 = q::WeightType::kBF16;
            q::HcCombine(res, block_out, inject, parts, gamma, xn, n, kHidden,
                         kStreams, 1e-6F, stream);
            q::SmallGemm(down12[c].bf16, bf16, xn, lo, n, kRank, kDim, stream);
            q::SiluScale(lo, 1.0F / kStreams, std::size_t{n} * kRank, stream);
            q::SmallGemm(up12[c].bf16, bf16, lo, gate, n, kDim, kRank, stream);
            q::HcMixEpilogue(xn, gate, inject_w, mixed, inject, n, kHidden,
                             kStreams, stream, mixed_q8);
            continue;
          }
          q::HcCombineQ8_1(res, block_out, inject, parts, gamma, xn, xn_q8, n,
                           kHidden, kStreams, 1e-6F, stream);
          qwen4exp_mmq_q8_0_dense_vec_preq(down[c], nullptr, xn_q8, lo, kRank,
                                           static_cast<int>(n), kDim, stream);
          q::SiluScaleQ8_1(lo, 1.0F / kStreams, n, kRank, lo_cols, lo_q8,
                           stream);
          qwen4exp_mmq_q8_0_dense_vec_preq(up[c], nullptr, lo_q8, gate, kDim,
                                           static_cast<int>(n), kRank, stream);
          q::HcMixEpilogue(xn, gate, inject_w, mixed, inject, n, kHidden,
                           kStreams, stream, mixed_q8);
        }
      });
      const auto fused = [&](bool evict) {
        for (int m = 0; m < mixers; ++m) {
          if (evict)
            q::testing::EvictCaches(evicting, kEvictBytes, stream);
          const int c = m % copies;
          q::HcFusedMix mix{down[c],        up[c],    res,      block_out,
                            inject,         parts,    gamma,    xn,
                            xn_q8,          lo,       lo_q8,    lo_cols,
                            inject_w,       mixed,    mixed_q8, inject,
                            kHidden,        kStreams, kRank,    1e-6F,
                            1.0F / kStreams};
          if (c12) {
            mix.weights = q::HcMixWeights::kC12;
            mix.down = down12[c].rows;
            mix.down_side = down12[c].side;
            mix.up = up12[c].rows;
            mix.up_side = up12[c].side;
          }
          mix.next = next[(c + 1) % copies];
          mix.next_bytes = next_bytes;
          if (moe) {
            mix.moe_out = moe_out;
            mix.moe_block_out = block_out;
            mix.moe_weights = moe_weights;
            mix.moe_shared = moe_shared;
            mix.moe_gate = moe_gate;
            mix.moe_gate_stride = 257;
            mix.moe_k = kSlots;
          }
          if (!q::testing::OpsForHidden(kHidden).hc_mix_q8_fused(
                  state, mix, n, stream, nullptr))
            throw std::runtime_error("fused mixer rejected");
        }
      };
      // As behind the step reader, whose plain loads put the weights in the
      // last-level cache.
      const auto touch = [&] {
        const std::size_t rows = std::size_t{kRank} * kDim;
        for (int c = 0; c < copies; ++c)
          for (void* w :
               {c12 ? down12[c].rows : down[c], c12 ? up12[c].rows : up[c]})
            q::testing::EvictCaches(
                w, rows / 32 * (c12 ? q::kC12BlockBytes : 34) / 4096 * 4096,
                stream);
      };
      const auto touch_exec = Capture(stream, touch);
      const auto fused_exec = Capture(stream, [&] {
        if (cached != 0)
          touch();
        fused(false);
      });
      const auto cold_exec = Capture(stream, [&] { fused(true); });
      const auto evict_exec = Capture(stream, [&] {
        for (int m = 0; m < mixers; ++m)
          q::testing::EvictCaches(evicting, kEvictBytes, stream);
      });
      // Alternating rounds share whatever else loads the memory system.
      std::vector<double> old_rounds, fused_rounds, cold_rounds;
      for (int round = 0; round < 7; ++round) {
        const auto time = [&](hipGraphExec_t exec) {
          return MedianMicros(exec, stream, replays, mixers);
        };
        fused_rounds.push_back(time(fused_exec) -
                               (cached != 0 ? time(touch_exec) : 0.0));
        cold_rounds.push_back(cached != 0 ? 0.0
                                          : time(cold_exec) - time(evict_exec));
        old_rounds.push_back(cached != 0 ? 0.0 : time(old_exec));
      }
      std::sort(old_rounds.begin(), old_rounds.end());
      std::sort(cold_rounds.begin(), cold_rounds.end());
      std::sort(fused_rounds.begin(), fused_rounds.end());
      const double old_us = old_rounds[old_rounds.size() / 2];
      const double fused_us = fused_rounds[fused_rounds.size() / 2];
      const double cold_us = cold_rounds[cold_rounds.size() / 2];
      // The fused graph ran last: its mixer outputs, for rewrites that must
      // keep them.
      std::vector<std::uint8_t> out(sizeof(float) * n * kHidden);
      CheckHip(hipMemcpy(out.data(), mixed, out.size(), hipMemcpyDeviceToHost),
               "mixed");
      std::uint64_t hash = 1469598103934665603ULL;
      for (std::uint8_t c : out)
        hash = (hash ^ c) * 1099511628211ULL;
      std::printf("%6u  %14.2f  %8.2f  %7.3f  %7.2f  hash %016llx\n", n, old_us,
                  fused_us, old_us / fused_us, cold_us,
                  static_cast<unsigned long long>(hash));
      (void)hipGraphExecDestroy(old_exec);
      (void)hipGraphExecDestroy(fused_exec);
      (void)hipGraphExecDestroy(cold_exec);
      (void)hipGraphExecDestroy(evict_exec);
      (void)hipGraphExecDestroy(touch_exec);
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
