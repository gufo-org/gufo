#include <gufo/ext/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace {

// The model's linear-attention geometry: 16 key heads, 48 value heads,
// 128-wide state, kernel-4 causal conv.

constexpr std::uint32_t kKHeads = 16;
constexpr std::uint32_t kVHeads = 48;
constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kKernel = 4;
constexpr std::uint32_t kChannels = 2 * kKHeads * kDim + kVHeads * kDim;
constexpr std::uint32_t kZ = kVHeads * kDim;
constexpr float kEps = 1e-6F;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }

  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  HipBuffer(HipBuffer&&) = delete;
  HipBuffer& operator=(HipBuffer&&) = delete;

  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale, float offset = 0.0F) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = offset +
            scale *
                static_cast<float>(
                    static_cast<int>(NextRandom(&seed) & 0xFFFFU) - 32768) /
                32768.0F;
  }
  return values;
}

void Upload(HipBuffer<float>* destination, const std::vector<float>& source) {
  CheckHip(hipMemcpy(destination->get(), source.data(), destination->bytes(),
                     hipMemcpyHostToDevice),
           "upload");
}

/// Runs a GatedDeltaNetBatch launch (`launch(fused_state)`) unfused, then
/// fused from the same starting bytes: every listed buffer must end with
/// the same bytes, and the fused counters must be zero again. With `chained`
/// (every active item has a ring), a third run takes the chained launches.
template<typename Launch>
void CheckFusedBatch(
    const Launch& launch,
    std::initializer_list<std::pair<void*, std::size_t>> buffers,
    bool chained = false) {
  std::vector<std::vector<std::uint8_t>> before, unfused;
  for (const auto& [p, n] : buffers) {
    before.emplace_back(n);
    CheckHip(hipMemcpy(before.back().data(), p, n, hipMemcpyDeviceToHost),
             "fused check save");
  }
  launch(nullptr, false);
  CheckHip(hipDeviceSynchronize(), "unfused batch");
  for (const auto& [p, n] : buffers) {
    unfused.emplace_back(n);
    CheckHip(hipMemcpy(unfused.back().data(), p, n, hipMemcpyDeviceToHost),
             "unfused batch result");
  }
  std::size_t i = 0;
  for (const auto& [p, n] : buffers)
    CheckHip(hipMemcpy(p, before[i++].data(), n, hipMemcpyHostToDevice),
             "fused check restore");
  const std::size_t state_bytes = 8 * q::GdnFusedStateBytes();
  void* state = nullptr;
  CheckHip(hipMalloc(&state, state_bytes), "fused batch state");
  CheckHip(hipMemset(state, 0, state_bytes), "fused batch state");
  launch(state, false);
  CheckHip(hipDeviceSynchronize(), "fused batch");
  i = 0;
  for (const auto& [p, n] : buffers) {
    std::vector<std::uint8_t> fused(n);
    CheckHip(hipMemcpy(fused.data(), p, n, hipMemcpyDeviceToHost),
             "fused batch result");
    if (fused != unfused[i++])
      throw std::runtime_error("fused GDN batch changed a buffer");
  }
  for (std::size_t r = 0; r < 8; ++r) {
    std::array<unsigned, 5> counters{};
    CheckHip(hipMemcpy(counters.data(),
                       static_cast<std::uint8_t*>(state) +
                           r * q::GdnFusedStateBytes(),
                       sizeof(counters), hipMemcpyDeviceToHost),
             "fused batch counters");
    for (const unsigned c : counters)
      if (c != 0)
        throw std::runtime_error("fused GDN batch left a counter set");
  }
  CheckHip(hipFree(state), "fused batch state");
  if (!chained)
    return;
  i = 0;
  for (const auto& [p, n] : buffers)
    CheckHip(hipMemcpy(p, before[i++].data(), n, hipMemcpyHostToDevice),
             "chained check restore");
  launch(nullptr, true);
  CheckHip(hipDeviceSynchronize(), "chained batch");
  i = 0;
  for (const auto& [p, n] : buffers) {
    std::vector<std::uint8_t> got(n);
    CheckHip(hipMemcpy(got.data(), p, n, hipMemcpyDeviceToHost),
             "chained batch result");
    if (got != unfused[i++])
      throw std::runtime_error("chained GDN batch changed a buffer");
  }
}

std::vector<float> Download(HipBuffer<float>* source, std::size_t count) {
  std::vector<float> values(count);
  CheckHip(hipMemcpy(values.data(), source->get(), source->bytes(),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

double WorstRelative(const std::vector<float>& reference,
                     const std::vector<float>& candidate) {
  double worst = 0.0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    const double scale =
        std::max(1e-3, std::abs(static_cast<double>(reference[i])));
    worst = std::max(
        worst,
        std::abs(static_cast<double>(reference[i] - candidate[i])) / scale);
  }
  return worst;
}

/// Worst absolute difference over the reference's RMS: the chunked route
/// rounds its operands to F16, so near-zero elements carry the row's
/// rounding noise. A non-finite candidate element is an infinite error.
double WorstOverRms(const std::vector<float>& reference,
                    const std::vector<float>& candidate) {
  double ss = 0.0;
  double worst = 0.0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    ss += static_cast<double>(reference[i]) * reference[i];
    if (!std::isfinite(candidate[i]))
      return std::numeric_limits<double>::infinity();
    worst = std::max(
        worst, std::abs(static_cast<double>(reference[i]) - candidate[i]));
  }
  return worst / std::sqrt(ss / static_cast<double>(reference.size()));
}

int RunCase(std::uint32_t kTokens, bool extreme_gates = false) {
  {
    const std::size_t kQkvCount = static_cast<std::size_t>(kTokens) * kChannels;
    const std::size_t kStateCount =
        static_cast<std::size_t>(kVHeads) * kDim * kDim;
    const std::size_t kConvState =
        static_cast<std::size_t>(kKernel - 1) * kChannels;
    const std::size_t kScratch =
        static_cast<std::size_t>(kTokens + kKernel) * kChannels;
    const std::size_t kQn = static_cast<std::size_t>(kTokens) * kKHeads * kDim;
    const std::size_t kRaw = static_cast<std::size_t>(kTokens) * kVHeads * kDim;
    const std::size_t kOut = static_cast<std::size_t>(kTokens) * kZ;

    const auto qkv = MakeValues(kQkvCount, 0x1234ABCDU, 1.0F);
    const auto z = MakeValues(kOut, 0x0BADF00DU, 2.0F);
    auto alpha_beta = MakeValues(
        static_cast<std::size_t>(kTokens) * 2 * kVHeads, 0xBADC0FFEU, 2.0F);
    const auto conv_w = MakeValues(
        static_cast<std::size_t>(kChannels) * kKernel, 0xDEADBEEFU, 0.5F);
    auto a = MakeValues(kVHeads, 0xC0FFEE11U, 1.0F, -1.5F);
    auto dt = MakeValues(kVHeads, 0xFEEDFACEU, 1.0F);
    if (extreme_gates) {
      // Finite gates on both sides of the softplus threshold and expf overflow.
      constexpr float gates[] = {-100.0F, 19.9F, 20.1F, 88.8F, 100.0F, 1000.0F};
      for (std::uint32_t h = 0; h < kVHeads; ++h) {
        a[h] = -0.01F;
        dt[h] = 0.0F;
        for (std::uint32_t t = 0; t < kTokens; ++t)
          alpha_beta[t * 2 * kVHeads + h] = gates[h % 6];
      }
    }
    const auto norm_w = MakeValues(kDim, 0x600DCAFEU, 0.5F, 1.0F);
    const auto conv_state = MakeValues(kConvState, 0x13579BDFU, 1.0F);
    const auto state = MakeValues(kStateCount, 0x2468ACE0U, 0.1F);

    HipBuffer<float> d_qkv(kQkvCount);
    HipBuffer<float> d_z(kOut);
    HipBuffer<float> d_alpha_beta(alpha_beta.size());
    HipBuffer<float> d_conv_w(conv_w.size());
    HipBuffer<float> d_a(kVHeads);
    HipBuffer<float> d_dt(kVHeads);
    HipBuffer<float> d_norm_w(kDim);
    HipBuffer<float> d_scratch(kScratch);
    HipBuffer<float> d_qn(kQn);
    HipBuffer<float> d_kn(kQn);
    HipBuffer<float> d_raw(kRaw);
    Upload(&d_qkv, qkv);
    Upload(&d_z, z);
    Upload(&d_alpha_beta, alpha_beta);
    Upload(&d_conv_w, conv_w);
    Upload(&d_a, a);
    Upload(&d_dt, dt);
    Upload(&d_norm_w, norm_w);

    std::vector<float> outs[2];
    std::vector<float> states[2];
    std::vector<float> raws[2];
    std::vector<float> conv_out;
    for (int route = 0; route < 2; ++route) {
      HipBuffer<float> d_conv_state(kConvState);
      HipBuffer<float> d_state(kStateCount);
      HipBuffer<float> d_out(kOut);
      Upload(&d_conv_state, conv_state);
      Upload(&d_state, state);
      q::GatedDeltaNet(
          d_qkv.get(), kChannels, d_z.get(), kZ, d_alpha_beta.get(),
          d_conv_w.get(), d_a.get(), d_dt.get(), d_norm_w.get(),
          d_conv_state.get(), d_scratch.get(), d_qn.get(), d_kn.get(),
          d_raw.get(), d_state.get(), d_out.get(), nullptr, {}, {}, kTokens,
          kKHeads, kVHeads, kDim, kKernel, route == 1, false, kEps, nullptr);
      CheckHip(hipDeviceSynchronize(), "GDN synchronization");
      outs[route] = Download(&d_out, kOut);
      states[route] = Download(&d_state, kStateCount);
      raws[route] = Download(&d_raw, kRaw);
      constexpr std::size_t kCheckpointGuard = 16;
      constexpr float kCheckpointSentinel = 12345.0F;
      HipBuffer<float> checkpoint_state(kStateCount + kCheckpointGuard);
      HipBuffer<float> checkpoint_conv(kConvState + kCheckpointGuard);
      const auto forward = [&](std::uint32_t count,
                               q::GdnCheckpoint checkpoint) {
        Upload(&d_conv_state, conv_state);
        Upload(&d_state, state);
        q::GatedDeltaNet(d_qkv.get(), kChannels, d_z.get(), kZ,
                         d_alpha_beta.get(), d_conv_w.get(), d_a.get(),
                         d_dt.get(), d_norm_w.get(), d_conv_state.get(),
                         d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
                         d_state.get(), d_out.get(), nullptr, {}, {}, count,
                         kKHeads, kVHeads, kDim, kKernel, route == 1, false,
                         kEps, nullptr, nullptr, checkpoint);
      };
      for (const auto prefix : {1U, std::max(1U, kTokens / 2), kTokens}) {
        Upload(&checkpoint_state,
               std::vector<float>(kStateCount + kCheckpointGuard,
                                  kCheckpointSentinel));
        Upload(&checkpoint_conv,
               std::vector<float>(kConvState + kCheckpointGuard,
                                  kCheckpointSentinel));
        q::GdnCheckpoint one;
        one.state[0] = checkpoint_state.get();
        one.history[0] = checkpoint_conv.get();
        one.tokens[0] = prefix;
        one.count = 1;
        forward(kTokens, one);
        const auto final_state = Download(&d_state, kStateCount);
        const auto final_out = Download(&d_out, kOut);
        if (std::memcmp(final_state.data(), states[route].data(),
                        kStateCount * sizeof(float)) ||
            std::memcmp(final_out.data(), outs[route].data(),
                        kOut * sizeof(float)))
          throw std::runtime_error(
              "GDN checkpoint changed full-pass arithmetic");
        const auto captured =
            Download(&checkpoint_state, kStateCount + kCheckpointGuard);
        const auto history =
            Download(&checkpoint_conv, kConvState + kCheckpointGuard);
        forward(prefix, {});
        const auto expected_state = Download(&d_state, kStateCount);
        const auto expected_conv = Download(&d_conv_state, kConvState);
        if (std::memcmp(captured.data(), expected_state.data(),
                        kStateCount * sizeof(float)) ||
            std::memcmp(history.data(), expected_conv.data(),
                        kConvState * sizeof(float)))
          throw std::runtime_error("GDN checkpoint changed boundary state");
        for (std::size_t i = 0; i < kCheckpointGuard; ++i)
          if (captured[kStateCount + i] != kCheckpointSentinel ||
              history[kConvState + i] != kCheckpointSentinel)
            throw std::runtime_error(
                "GDN checkpoint wrote beyond its boundary");
      }
      // Several checkpoints in one pass: each equals a pass ending there.
      {
        const std::vector<std::uint32_t> prefixes = [&] {
          std::vector<std::uint32_t> p{1U};
          for (const auto v : {kTokens / 3, kTokens / 2, kTokens})
            if (v > p.back())
              p.push_back(v);
          return p;
        }();
        std::vector<std::unique_ptr<HipBuffer<float>>> states_at, convs_at;
        q::GdnCheckpoint many;
        for (const auto prefix : prefixes) {
          states_at.push_back(std::make_unique<HipBuffer<float>>(kStateCount));
          convs_at.push_back(std::make_unique<HipBuffer<float>>(kConvState));
          many.state[many.count] = states_at.back()->get();
          many.history[many.count] = convs_at.back()->get();
          many.tokens[many.count++] = prefix;
        }
        forward(kTokens, many);
        if (std::memcmp(Download(&d_state, kStateCount).data(),
                        states[route].data(), kStateCount * sizeof(float)))
          throw std::runtime_error(
              "GDN checkpoints changed full-pass arithmetic");
        for (std::size_t i = 0; i < prefixes.size(); ++i) {
          const auto captured = Download(states_at[i].get(), kStateCount);
          const auto history = Download(convs_at[i].get(), kConvState);
          forward(prefixes[i], {});
          if (std::memcmp(captured.data(),
                          Download(&d_state, kStateCount).data(),
                          kStateCount * sizeof(float)) ||
              std::memcmp(history.data(),
                          Download(&d_conv_state, kConvState).data(),
                          kConvState * sizeof(float)))
            throw std::runtime_error(
                "GDN checkpoints changed a boundary state");
        }
      }
      // Direct F16 output must equal narrowing the independently checked
      // F32 epilogue and must not change the recurrent state.
      constexpr std::size_t kHalfGuard = 16;
      HipBuffer<__half> d_half(kOut + kHalfGuard);
      CheckHip(hipMemset(d_half.get(), 0x7F, d_half.bytes()), "half guard");
      Upload(&d_conv_state, conv_state);
      Upload(&d_state, state);
      q::GatedDeltaNet(d_qkv.get(), kChannels, d_z.get(), kZ,
                       d_alpha_beta.get(), d_conv_w.get(), d_a.get(),
                       d_dt.get(), d_norm_w.get(), d_conv_state.get(),
                       d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
                       d_state.get(), nullptr, nullptr, {}, {}, kTokens,
                       kKHeads, kVHeads, kDim, kKernel, route == 1, false, kEps,
                       nullptr, d_half.get());
      std::vector<__half> half(kOut + kHalfGuard);
      CheckHip(hipMemcpy(half.data(), d_half.get(), d_half.bytes(),
                         hipMemcpyDeviceToHost),
               "half output");
      for (std::size_t i = 0; i < kOut; ++i) {
        const __half expected = __float2half_rn(outs[route][i]);
        if (std::memcmp(&expected, &half[i], sizeof(__half)) != 0)
          throw std::runtime_error("GDN F16 epilogue changed rounding");
      }
      for (std::size_t i = kOut; i < half.size(); ++i) {
        std::uint16_t bits;
        std::memcpy(&bits, &half[i], sizeof(bits));
        if (bits != 0x7F7F)
          throw std::runtime_error("GDN F16 epilogue wrote past its output");
      }
      const auto half_state = Download(&d_state, kStateCount);
      if (std::memcmp(half_state.data(), states[route].data(),
                      kStateCount * sizeof(float)) != 0)
        throw std::runtime_error("GDN F16 epilogue changed the state");
      constexpr std::size_t kHalfStride = kZ + 32;
      const auto padded_count = (kTokens - 1) * kHalfStride + kZ + kHalfGuard;
      HipBuffer<__half> padded(padded_count);
      CheckHip(hipMemset(padded.get(), 0x7F, padded.bytes()), "padded guard");
      Upload(&d_conv_state, conv_state);
      Upload(&d_state, state);
      q::GatedDeltaNet(d_qkv.get(), kChannels, d_z.get(), kZ,
                       d_alpha_beta.get(), d_conv_w.get(), d_a.get(),
                       d_dt.get(), d_norm_w.get(), d_conv_state.get(),
                       d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
                       d_state.get(), nullptr, nullptr, {}, {}, kTokens,
                       kKHeads, kVHeads, kDim, kKernel, route == 1, false, kEps,
                       nullptr, padded.get(), {}, kHalfStride);
      std::vector<__half> padded_host(padded_count);
      CheckHip(hipMemcpy(padded_host.data(), padded.get(), padded.bytes(),
                         hipMemcpyDeviceToHost),
               "padded half output");
      for (std::size_t i = 0; i < padded_count; ++i) {
        const auto token = i / kHalfStride;
        const auto channel = i % kHalfStride;
        if (token < kTokens && channel < kZ) {
          const auto expected = half[token * kZ + channel];
          if (std::memcmp(&expected, &padded_host[i], sizeof(__half)))
            throw std::runtime_error("padded GDN output changed rounding");
        } else {
          std::uint16_t bits;
          std::memcpy(&bits, &padded_host[i], sizeof(bits));
          if (bits != 0x7F7F)
            throw std::runtime_error("padded GDN output overwrote padding");
        }
      }
      // The causal conv's output (the scratch's first rows) against a CPU
      // reference over the same history.
      conv_out = Download(&d_scratch, kScratch);
      double worst_conv = 0.0;
      for (std::uint32_t t = 0; t < kTokens; ++t) {
        for (std::uint32_t c = 0; c < kChannels; ++c) {
          double acc = 0.0;
          for (std::uint32_t k = 0; k < kKernel; ++k) {
            const std::int32_t src = static_cast<std::int32_t>(t + k) -
                                     static_cast<std::int32_t>(kKernel - 1);
            const double v =
                src >= 0
                    ? qkv[static_cast<std::size_t>(src) * kChannels + c]
                    : conv_state[static_cast<std::size_t>(kKernel - 1 + src) *
                                     kChannels +
                                 c];
            acc += static_cast<double>(conv_w[c * kKernel + k]) * v;
          }
          const double ref = acc / (1.0 + std::exp(-acc));
          worst_conv = std::max(
              worst_conv,
              std::abs(ref -
                       conv_out[static_cast<std::size_t>(t) * kChannels + c]) /
                  std::max(1e-3, std::abs(ref)));
        }
      }
      std::cout << "GDN conv vs CPU worst relative error " << worst_conv
                << '\n';
      if (worst_conv > 1e-4) {
        return 1;
      }
    }
    if (kTokens <= 8) {
      // Every rollback prefix must match a fresh forward of that prefix.
      // The final state stays live; no snapshot may be written for it.
      constexpr std::size_t kGuard = 32;
      constexpr float kSentinel = 12345.0F;
      const std::size_t saved = kTokens - 1;
      std::vector<std::size_t> state_offsets(saved);
      std::size_t state_storage = kGuard;
      for (std::size_t i = saved; i-- > 0;) {
        state_offsets[i] = state_storage;
        state_storage +=
            q::GdnRollbackRowFloats(i, kKHeads, kVHeads, kDim) + kGuard;
      }
      HipBuffer<float> state_snaps(state_storage);
      HipBuffer<float> conv_snaps(saved * kConvState + kGuard);
      Upload(&state_snaps, std::vector<float>(state_storage, kSentinel));
      Upload(&conv_snaps,
             std::vector<float>(saved * kConvState + kGuard, kSentinel));
      HipBuffer<float> current_state(kStateCount), current_conv(kConvState);
      HipBuffer<float> current_out(kOut);
      HipBuffer<q::GdnBatchItem> batch_items(3);
      // The batch epilogue's Q8_1 rows, one row of padding in front so the
      // item's offset from the batch's first row is exercised.
      const std::size_t q8_bytes = qwen4exp_mmq_q8_1_bytes(kTokens + 1, kZ);
      const std::size_t q8_row = qwen4exp_mmq_q8_1_bytes(1, kZ);
      HipBuffer<std::uint8_t> out_q8(q8_bytes), ref_q8(q8_bytes);
      auto forward = [&](std::uint32_t n, float* ss, float* cs,
                         bool batch = false) {
        q::RollbackRows states, convs;
        // Reverse the physical rows to prove that the kernel honors independent
        // prefix addresses rather than relying on a contiguous allocation.
        for (std::size_t i = 0; i < saved; ++i) {
          states.rows[i] = ss ? ss + state_offsets[i] : nullptr;
          convs.rows[i] = cs ? cs + (saved - 1 - i) * kConvState : nullptr;
        }
        Upload(&current_state, state);
        Upload(&current_conv, conv_state);
        if (batch) {
          // Cancelled peers have no valid pointers. Every batch stage must
          // skip them before reading or mutating any request-local state.
          std::array<q::GdnBatchItem, 3> items{};
          items[1] = {d_qkv.get(),
                      d_z.get(),
                      d_alpha_beta.get(),
                      current_conv.get(),
                      d_scratch.get(),
                      d_qn.get(),
                      d_kn.get(),
                      d_raw.get(),
                      current_state.get(),
                      current_out.get(),
                      states,
                      convs,
                      n};
          CheckHip(hipMemcpy(batch_items.get(), items.data(),
                             batch_items.bytes(), hipMemcpyHostToDevice),
                   "batch descriptors");
          CheckHip(hipMemset(out_q8.get(), 0x5A, q8_bytes), "clear Q8 rows");
          // The batch's first row one row before the item's own: only the
          // pointer difference reaches the kernel.
          CheckFusedBatch(
              [&](void* fused, bool /*chained*/) {
                if (!q::GatedDeltaNetBatch(
                        batch_items.get(), items.size(), kTokens, 2U, kChannels,
                        kZ, d_conv_w.get(), d_a.get(), d_dt.get(),
                        d_norm_w.get(), kKHeads, kVHeads, kEps, nullptr,
                        current_out.get() - kZ, out_q8.get(), fused))
                  throw std::runtime_error("GDN batch launch failed");
              },
              {{current_state.get(), current_state.bytes()},
               {current_conv.get(), current_conv.bytes()},
               {current_out.get(), current_out.bytes()},
               {state_snaps.get(), state_snaps.bytes()},
               {conv_snaps.get(), conv_snaps.bytes()},
               {out_q8.get(), out_q8.bytes()}});
          return;
        }
        q::GatedDeltaNet(d_qkv.get(), kChannels, d_z.get(), kZ,
                         d_alpha_beta.get(), d_conv_w.get(), d_a.get(),
                         d_dt.get(), d_norm_w.get(), current_conv.get(),
                         d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
                         current_state.get(), current_out.get(), nullptr,
                         states, convs, n, kKHeads, kVHeads, kDim, kKernel,
                         false, false, kEps, nullptr);
      };
      forward(kTokens, state_snaps.get(), conv_snaps.get());
      const auto saved_states = Download(&state_snaps, state_storage);
      const auto saved_convs =
          Download(&conv_snaps, saved * kConvState + kGuard);
      const auto final_state = Download(&current_state, kStateCount);
      const auto final_out = Download(&current_out, kOut);
      if (std::memcmp(final_state.data(), states[0].data(),
                      kStateCount * sizeof(float)) ||
          std::memcmp(final_out.data(), outs[0].data(), kOut * sizeof(float))) {
        throw std::runtime_error("GDN snapshots changed the full forward");
      }
      forward(kTokens, state_snaps.get(), conv_snaps.get(), true);
      const auto exact = [](const auto& a, const auto& b) {
        return a.size() == b.size() &&
               std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
      };
      if (!exact(Download(&current_state, kStateCount), final_state) ||
          !exact(Download(&current_out, kOut), final_out) ||
          !exact(Download(&state_snaps, state_storage), saved_states) ||
          !exact(Download(&conv_snaps, saved * kConvState + kGuard),
                 saved_convs))
        throw std::runtime_error("GDN batch changed output or rollback state");
      {
        // The epilogue's Q8_1 rows (one row in) equal quantize_q8_1 of the
        // F32 rows it wrote; the padding row in front stays untouched.
        CheckHip(hipMemset(ref_q8.get(), 0x5A, q8_bytes), "clear reference");
        if (qwen4exp_mmq_quantize_q8_1(current_out.get(), ref_q8.get() + q8_row,
                                       static_cast<int>(kTokens),
                                       static_cast<int>(kZ), nullptr) != 0)
          throw std::runtime_error("reference quantization failed");
        CheckHip(hipDeviceSynchronize(), "reference quantization");
        std::vector<std::uint8_t> got(q8_bytes), want(q8_bytes);
        CheckHip(hipMemcpy(got.data(), out_q8.get(), q8_bytes,
                           hipMemcpyDeviceToHost),
                 "download Q8 rows");
        CheckHip(hipMemcpy(want.data(), ref_q8.get(), q8_bytes,
                           hipMemcpyDeviceToHost),
                 "download reference");
        if (got != want)
          throw std::runtime_error("GDN batch Q8_1 rows differ from quantize");
      }
      for (std::size_t i = 0; i < kGuard; ++i) {
        if (saved_states[i] != kSentinel ||
            saved_convs[saved * kConvState + i] != kSentinel) {
          throw std::runtime_error("GDN wrote an unused final snapshot");
        }
      }
      for (std::size_t row = 0; row < saved; ++row) {
        const auto end = state_offsets[row] +
                         q::GdnRollbackRowFloats(row, kKHeads, kVHeads, kDim);
        for (std::size_t i = 0; i < kGuard; ++i)
          if (saved_states[end + i] != kSentinel)
            throw std::runtime_error("GDN overwrote a compact rollback row");
      }
      for (std::uint32_t keep = 1; keep < kTokens; ++keep) {
        forward(keep, nullptr, nullptr, true);
        const auto expected_state = Download(&current_state, kStateCount);
        const auto expected_conv = Download(&current_conv, kConvState);
        // An independent host FMA oracle fixes the rounded-product contract.
        // Comparing only two GPU executions misses compiler reassociation.
        const auto product = [](float a, float b) {
          volatile float rounded = a * b;
          return rounded;
        };
        for (std::size_t index = 0; index < kStateCount; ++index) {
          const auto h = index / (kDim * kDim);
          const auto j = (index / kDim) % kDim;
          const auto k = index % kDim;
          float value = saved_states[state_offsets[0] + index];
          for (std::uint32_t t = 1; t < keep; ++t) {
            const auto* update = saved_states.data() + state_offsets[t];
            const float key = update[(h % kKHeads) * kDim + k];
            const float decay = update[kKHeads * kDim + h];
            const float beta = update[kKHeads * kDim + kVHeads + h];
            const float error =
                update[kKHeads * kDim + 2 * kVHeads + h * kDim + j];
            const float correction = product(error, key);
            value = (k + 1) % 32 == 0
                        ? std::fma(value, decay, product(beta, correction))
                        : std::fma(beta, correction, product(value, decay));
          }
          if (std::memcmp(&value, &expected_state[index], sizeof(float)))
            throw std::runtime_error(
                "GDN changed its rounded-product contract");
        }
        q::RollbackRows replay;
        for (std::size_t i = 0; i < saved; ++i)
          replay.rows[i] = state_snaps.get() + state_offsets[i];
        q::RestoreGdnState(current_state.get(), replay, keep, kKHeads, kVHeads,
                           nullptr);
        const auto restored_state = Download(&current_state, kStateCount);
        if (std::memcmp(expected_state.data(), restored_state.data(),
                        kStateCount * sizeof(float)) ||
            std::memcmp(expected_conv.data(),
                        saved_convs.data() + (saved - keep) * kConvState,
                        kConvState * sizeof(float))) {
          throw std::runtime_error("GDN rollback prefix changed state");
        }
      }

      // A chained batch request (GdnBatchItem::ring) keeps its outputs and
      // stores no state: its ring rows rebuild the unchained state bit for
      // bit. After a rollback to `keep` rows, the next pass reads the kept
      // convolution history, flushes the rebuilt state and continues exactly
      // like an unchained pass from the kept prefix. Ring slots wrap.
      {
        const std::size_t row_floats =
            q::GdnRollbackRowFloats(1, kKHeads, kVHeads, kDim);
        HipBuffer<float> ring(q::kGdnChainSlots * row_floats);
        const auto run = [&](q::GdnBatchItem item) {
          std::array<q::GdnBatchItem, 3> items{};
          items[1] = item;
          CheckHip(hipMemcpy(batch_items.get(), items.data(),
                             batch_items.bytes(), hipMemcpyHostToDevice),
                   "batch descriptors");
          CheckFusedBatch(
              [&](void* fused, bool chained) {
                if (!q::GatedDeltaNetBatch(
                        batch_items.get(), items.size(), kTokens, 2U, kChannels,
                        kZ, d_conv_w.get(), d_a.get(), d_dt.get(),
                        d_norm_w.get(), kKHeads, kVHeads, kEps, nullptr,
                        nullptr, nullptr, fused, chained))
                  throw std::runtime_error("GDN batch launch failed");
              },
              {{current_state.get(), current_state.bytes()},
               {current_conv.get(), current_conv.bytes()},
               {current_out.get(), current_out.bytes()},
               {ring.get(), ring.bytes()},
               {conv_snaps.get(), conv_snaps.bytes()}},
              item.ring != nullptr);
        };
        const auto item = [&](std::uint32_t n, q::RollbackRows convs,
                              float* ring_rows, const float* history,
                              q::GdnChainWords chain) {
          return q::GdnBatchItem{d_qkv.get(),
                                 d_z.get(),
                                 d_alpha_beta.get(),
                                 current_conv.get(),
                                 d_scratch.get(),
                                 d_qn.get(),
                                 d_kn.get(),
                                 d_raw.get(),
                                 current_state.get(),
                                 current_out.get(),
                                 q::RollbackRows{},
                                 convs,
                                 n,
                                 ring_rows,
                                 history,
                                 chain};
        };
        const auto apply = [&](std::uint32_t start, std::uint32_t rows) {
          q::GdnChainLayers layers;
          layers.state[0] = current_state.get();
          layers.ring[0] = ring.get();
          layers.count = 1;
          q::ApplyGdnChains(layers, start, rows, kKHeads, kVHeads, nullptr);
          CheckHip(hipDeviceSynchronize(), "chain replay");
        };
        q::RollbackRows convs;
        for (std::size_t i = 0; i < saved; ++i)
          convs.rows[i] = conv_snaps.get() + (saved - 1 - i) * kConvState;
        constexpr std::uint32_t kStart = q::kGdnChainSlots - 4;
        Upload(&current_state, state);
        Upload(&current_conv, conv_state);
        run(item(kTokens, convs, ring.get(), nullptr, {0, kStart, 0, 0}));
        if (!exact(Download(&current_out, kOut), final_out) ||
            !exact(Download(&current_state, kStateCount), state))
          throw std::runtime_error("chained GDN batch changed output or state");
        apply(kStart, kTokens);
        if (!exact(Download(&current_state, kStateCount), final_state))
          throw std::runtime_error("GDN chain replay differs from the state");
        for (std::uint32_t keep = 1; keep < kTokens; ++keep) {
          // Reference: the kept prefix, then an unchained pass from it.
          Upload(&current_state, state);
          Upload(&current_conv, conv_state);
          run(item(keep, {}, nullptr, nullptr, {}));
          const auto kept_state = Download(&current_state, kStateCount);
          run(item(kTokens, {}, nullptr, nullptr, {}));
          const auto next_out = Download(&current_out, kOut);
          const auto next_state = Download(&current_state, kStateCount);
          const auto next_conv = Download(&current_conv, kConvState);
          // Chained: the full pass, rolled back to `keep`, then a flush.
          Upload(&current_state, state);
          Upload(&current_conv, conv_state);
          run(item(kTokens, convs, ring.get(), nullptr, {0, kStart, 0, 0}));
          run(item(kTokens, {}, ring.get(), convs.rows[keep - 1],
                   {keep, kStart, keep, 1}));
          if (!exact(Download(&current_out, kOut), next_out) ||
              !exact(Download(&current_state, kStateCount), kept_state) ||
              !exact(Download(&current_conv, kConvState), next_conv))
            throw std::runtime_error("chained GDN rollback changed the pass");
          apply((kStart + keep) % q::kGdnChainSlots, kTokens);
          if (!exact(Download(&current_state, kStateCount), next_state))
            throw std::runtime_error("chained GDN flush lost update rows");
        }
      }

      // The PLE convolution has a dilated history and the same prefix contract.
      constexpr std::uint32_t kDilation = 2;
      constexpr std::size_t kPleHistory = (kKernel - 1) * kDilation * kChannels;
      const auto ple_history = MakeValues(kPleHistory, 0x12873491U, 1.0F);
      HipBuffer<float> ple_current(kPleHistory), ple_scratch(kPleHistory);
      HipBuffer<float> ple_out(kQkvCount),
          ple_snaps(saved * kPleHistory + kGuard);
      Upload(&ple_snaps,
             std::vector<float>(saved * kPleHistory + kGuard, kSentinel));
      auto ple = [&](std::uint32_t n, float* snapshots) {
        q::RollbackRows rows;
        for (std::size_t i = 0; i < saved; ++i)
          rows.rows[i] =
              snapshots ? snapshots + (saved - 1 - i) * kPleHistory : nullptr;
        Upload(&ple_current, ple_history);
        q::PleConv(d_qkv.get(), d_conv_w.get(), ple_current.get(),
                   ple_scratch.get(), ple_out.get(), rows, n, kChannels,
                   kKernel, kDilation, nullptr);
      };
      ple(kTokens, ple_snaps.get());
      const auto saved_ple = Download(&ple_snaps, saved * kPleHistory + kGuard);
      const auto full_ple = Download(&ple_current, kPleHistory);
      const auto full_ple_out = Download(&ple_out, kQkvCount);
      for (std::size_t i = 0; i < kGuard; ++i) {
        if (saved_ple[saved * kPleHistory + i] != kSentinel)
          throw std::runtime_error("PLE wrote an unused final snapshot");
      }
      for (std::uint32_t keep = 1; keep <= kTokens; ++keep) {
        ple(keep, nullptr);
        const auto expected = Download(&ple_current, kPleHistory);
        const float* actual =
            keep == kTokens ? full_ple.data()
                            : saved_ple.data() + (saved - keep) * kPleHistory;
        if (std::memcmp(expected.data(), actual, kPleHistory * sizeof(float)))
          throw std::runtime_error("PLE rollback prefix changed history");
      }
      const auto plain_ple_out = Download(&ple_out, kQkvCount);
      if (std::memcmp(full_ple_out.data(), plain_ple_out.data(),
                      kQkvCount * sizeof(float)))
        throw std::runtime_error("PLE snapshots changed the full forward");
    }
    for (float v : outs[1]) {
      if (!std::isfinite(v)) {
        std::cerr << "row-split output is not finite\n";
        return 1;
      }
    }
    {
      // Double-precision recurrence over the conv output: the final state and
      // the normalized, gated output rows of both routes against it, and the
      // raw rows of the decode route (the prefill kernel keeps them on chip).
      std::vector<float> raw_ref(kRaw);
      std::vector<float> state_ref(kStateCount);
      std::vector<double> S(static_cast<std::size_t>(kDim) * kDim);
      for (std::uint32_t h = 0; h < kVHeads; ++h) {
        const std::uint32_t kh = h % kKHeads;
        for (std::size_t i = 0; i < S.size(); ++i) {
          S[i] = state[h * S.size() + i];
        }
        for (std::uint32_t t = 0; t < kTokens; ++t) {
          const float* row = conv_out.data() + t * kChannels;
          const float* q = row + kh * kDim;
          const float* k = row + (kKHeads + kh) * kDim;
          const float* v = row + 2 * kKHeads * kDim + h * kDim;
          double qs = 0.0;
          double ks = 0.0;
          for (std::uint32_t i = 0; i < kDim; ++i) {
            qs += static_cast<double>(q[i]) * q[i];
            ks += static_cast<double>(k[i]) * k[i];
          }
          const double q_scale = 1.0 / std::sqrt(qs + kEps) / std::sqrt(128.0);
          const double inv_k = 1.0 / std::sqrt(ks + kEps);
          const double alpha = alpha_beta[t * 2 * kVHeads + h];
          const double beta_raw = alpha_beta[t * 2 * kVHeads + kVHeads + h];
          const double x = alpha + dt[h];
          const double softplus =
              std::max(x, 0.0) + std::log1p(std::exp(-std::abs(x)));
          const double g = std::exp(a[h] * softplus);
          const double beta = 1.0 / (1.0 + std::exp(-beta_raw));
          for (std::uint32_t r = 0; r < kDim; ++r) {
            double u = 0.0;
            for (std::uint32_t c = 0; c < kDim; ++c) {
              S[r * kDim + c] *= g;
              u += S[r * kDim + c] * k[c] * inv_k;
            }
            const double delta = (v[r] - u) * beta;
            double o = 0.0;
            for (std::uint32_t c = 0; c < kDim; ++c) {
              S[r * kDim + c] += delta * k[c] * inv_k;
              o += S[r * kDim + c] * q[c] * q_scale;
            }
            raw_ref[(t * kVHeads + h) * kDim + r] = static_cast<float>(o);
          }
        }
        for (std::size_t i = 0; i < S.size(); ++i) {
          state_ref[h * S.size() + i] = static_cast<float>(S[i]);
        }
      }
      std::vector<double> out_ref(kOut);
      for (std::uint32_t tt = 0; tt < kTokens; ++tt) {
        for (std::uint32_t h = 0; h < kVHeads; ++h) {
          const std::size_t row = (tt * kVHeads + h) * kDim;
          double ss = 0.0;
          for (std::uint32_t v = 0; v < kDim; ++v)
            ss += static_cast<double>(raw_ref[row + v]) * raw_ref[row + v];
          const double scale = 1.0 / std::sqrt(ss / kDim + kEps);
          for (std::uint32_t v = 0; v < kDim; ++v) {
            const double gate = 1.0 / (1.0 + std::exp(-static_cast<double>(
                                                 z[tt * kZ + h * kDim + v])));
            out_ref[row + v] = raw_ref[row + v] * scale * norm_w[v] * gate;
          }
        }
      }
      // Per (token, head) row and per-head state: worst error over that
      // row's / head's own RMS (heads decay at very different rates).
      const auto worst_rows = [&](const auto& reference, const auto& actual) {
        double result = 0.0;
        for (std::uint32_t tt = 0; tt < kTokens; ++tt) {
          for (std::uint32_t h = 0; h < kVHeads; ++h) {
            double ss = 0.0;
            double worst = 0.0;
            for (std::uint32_t v = 0; v < kDim; ++v) {
              const std::size_t idx = (tt * kVHeads + h) * kDim + v;
              const auto expected = static_cast<double>(reference[idx]);
              ss += expected * expected;
              worst = std::max(worst, std::abs(expected - actual[idx]));
            }
            result = std::max(result, worst / std::sqrt(ss / kDim + 1e-30));
          }
        }
        return result;
      };
      const double worst_raw = worst_rows(raw_ref, raws[0]);
      double worst_row[2] = {0.0, 0.0};
      double worst_head[2] = {0.0, 0.0};
      for (int route = 0; route < 2; ++route) {
        worst_row[route] = worst_rows(out_ref, outs[route]);
        for (std::uint32_t h = 0; h < kVHeads; ++h) {
          double ss = 0.0;
          double worst = 0.0;
          for (std::uint32_t i = 0; i < kDim * kDim; ++i) {
            const std::size_t idx = h * kDim * kDim + i;
            ss += static_cast<double>(state_ref[idx]) * state_ref[idx];
            worst =
                std::max(worst, std::abs(static_cast<double>(state_ref[idx]) -
                                         states[route][idx]));
          }
          worst_head[route] = std::max(
              worst_head[route], worst / std::sqrt(ss / (kDim * kDim) + 1e-30));
        }
      }
      std::cout << "  per row / head over own RMS: raw route0 " << worst_raw
                << "; output route0 " << worst_row[0] << " route1 "
                << worst_row[1] << "; state route0 " << worst_head[0]
                << " route1 " << worst_head[1] << '\n';
      // Both routes accumulate in F32: F64 agreement to accumulation order.
      if (std::max({worst_raw, worst_row[0], worst_row[1], worst_head[0],
                    worst_head[1]}) > 1e-3) {
        return 1;
      }
    }
    const double worst_out = WorstRelative(outs[0], outs[1]);
    const double worst_state = WorstRelative(states[0], states[1]);
    std::cout << "GDN row-split worst relative error: output " << worst_out
              << ", state " << worst_state << "; over RMS: output "
              << WorstOverRms(outs[0], outs[1]) << ", state "
              << WorstOverRms(states[0], states[1]) << '\n';
    if (worst_out > 1e-3 || worst_state > 1e-3) {
      return 1;
    }
    return 0;
  }
}

// Output layouts of a prefill pass: F32 rows, F16 rows with a padded stride
// (the ssm_out F16 GEMM's input) and the W8A8 GEMM's tiled Q8 activations.
enum class SplitOutput { kF32, kHalf, kQ8 };

// The W8A8 activation tiles (kernels.hip.cpp): 16 tokens x one 32-wide K
// block, two 256-byte halves of 16 tokens x 16 codes, then 16 F32 scales.
constexpr std::size_t kQ8TileTokens = 16;
constexpr std::size_t kQ8TileBytes = 576;
constexpr std::size_t kHalfStride = kZ + 32;

// One token row of a pass's output, as bytes comparable across passes: the
// row itself, or for Q8 its codes followed by its 192 block scales.
std::vector<std::uint8_t> OutputRow(const std::vector<std::uint8_t>& out,
                                    SplitOutput mode, std::uint32_t row) {
  switch (mode) {
    case SplitOutput::kF32: {
      const auto* first = out.data() + std::size_t{row} * kZ * sizeof(float);
      return {first, first + kZ * sizeof(float)};
    }
    case SplitOutput::kHalf: {
      const auto* first =
          out.data() + std::size_t{row} * kHalfStride * sizeof(__half);
      return {first, first + kZ * sizeof(__half)};
    }
    case SplitOutput::kQ8: {
      constexpr std::size_t blocks = kZ / 32;
      std::vector<std::uint8_t> bytes(kZ + blocks * sizeof(float));
      const std::size_t tt = row / kQ8TileTokens;
      const std::size_t tl = row % kQ8TileTokens;
      for (std::size_t kb = 0; kb < blocks; ++kb) {
        const auto* tile = out.data() + ((tt * blocks) + kb) * kQ8TileBytes;
        for (std::size_t lane = 0; lane < 32; ++lane)
          bytes[kb * 32 + lane] =
              tile[((lane >> 4U) * 256) + (tl * 16) + (lane & 15U)];
        std::memcpy(bytes.data() + kZ + kb * sizeof(float),
                    tile + 512 + tl * sizeof(float), sizeof(float));
      }
      return bytes;
    }
  }
  return {};
}

// A prefill pass that finishes a prompt after a checkpoint restore covers
// only its last rows: eight or fewer take the history-saving convolution,
// wider ones the token-tiled one. Each row's output and the final recurrent
// and convolution state must equal the single pass's, bit for bit, in every
// output layout and for prefixes ending anywhere in the recurrence's
// four-token windows.
void CheckSplitPasses(std::uint32_t tokens, SplitOutput mode,
                      std::initializer_list<std::uint32_t> tails) {
  const std::size_t qkv_count = std::size_t{tokens} * kChannels;
  const std::size_t state_count = std::size_t{kVHeads} * kDim * kDim;
  const std::size_t conv_count = std::size_t{kKernel - 1} * kChannels;
  const std::size_t out_count = std::size_t{tokens} * kZ;
  const auto qkv = MakeValues(qkv_count, 0x5B117001U, 1.0F);
  const auto z = MakeValues(out_count, 0x5B117002U, 2.0F);
  const auto alpha_beta =
      MakeValues(std::size_t{tokens} * 2 * kVHeads, 0x5B117003U, 2.0F);
  const auto conv_w =
      MakeValues(std::size_t{kChannels} * kKernel, 0x5B117004U, 0.5F);
  const auto a = MakeValues(kVHeads, 0x5B117005U, 1.0F, -1.5F);
  const auto dt = MakeValues(kVHeads, 0x5B117006U, 1.0F);
  const auto norm_w = MakeValues(kDim, 0x5B117007U, 0.5F, 1.0F);
  const auto conv_state = MakeValues(conv_count, 0x5B117008U, 1.0F);
  const auto state = MakeValues(state_count, 0x5B117009U, 0.1F);
  HipBuffer<float> d_qkv(qkv_count), d_z(out_count);
  HipBuffer<float> d_alpha_beta(alpha_beta.size()), d_conv_w(conv_w.size());
  HipBuffer<float> d_a(kVHeads), d_dt(kVHeads), d_norm_w(kDim);
  HipBuffer<float> d_scratch(std::size_t{tokens + kKernel} * kChannels);
  HipBuffer<float> d_qn(std::size_t{tokens} * kKHeads * kDim);
  HipBuffer<float> d_kn(std::size_t{tokens} * kKHeads * kDim);
  HipBuffer<float> d_raw(std::size_t{tokens} * kVHeads * kDim);
  HipBuffer<float> d_conv_state(conv_count), d_state(state_count);
  // Each pass writes its rows from the start of its own output buffer.
  const std::size_t out_bytes =
      mode == SplitOutput::kQ8
          ? ((tokens + kQ8TileTokens - 1) / kQ8TileTokens) * (kZ / 32) *
                kQ8TileBytes
          : std::size_t{tokens} * kHalfStride * sizeof(float);
  HipBuffer<std::uint8_t> d_out(out_bytes);
  Upload(&d_qkv, qkv);
  Upload(&d_z, z);
  Upload(&d_alpha_beta, alpha_beta);
  Upload(&d_conv_w, conv_w);
  Upload(&d_a, a);
  Upload(&d_dt, dt);
  Upload(&d_norm_w, norm_w);
  // Rows [first, first + count) continuing from the current state; returns
  // the pass's output.
  const auto pass = [&](std::uint32_t first, std::uint32_t count) {
    CheckHip(hipMemset(d_out.get(), 0, out_bytes), "output reset");
    void* out = d_out.get();
    q::GatedDeltaNet(
        d_qkv.get() + std::size_t{first} * kChannels, kChannels,
        d_z.get() + std::size_t{first} * kZ, kZ,
        d_alpha_beta.get() + std::size_t{first} * 2 * kVHeads, d_conv_w.get(),
        d_a.get(), d_dt.get(), d_norm_w.get(), d_conv_state.get(),
        d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(), d_state.get(),
        mode == SplitOutput::kF32 ? static_cast<float*>(out) : nullptr,
        mode == SplitOutput::kQ8 ? out : nullptr, {}, {}, count, kKHeads,
        kVHeads, kDim, kKernel, true, false, kEps, nullptr,
        mode == SplitOutput::kHalf ? static_cast<__half*>(out) : nullptr, {},
        mode == SplitOutput::kHalf ? kHalfStride : 0);
    std::vector<std::uint8_t> bytes(out_bytes);
    CheckHip(
        hipMemcpy(bytes.data(), d_out.get(), out_bytes, hipMemcpyDeviceToHost),
        "pass output");
    return bytes;
  };
  Upload(&d_conv_state, conv_state);
  Upload(&d_state, state);
  const auto out = pass(0, tokens);
  const auto final_state = Download(&d_state, state_count);
  const auto final_conv = Download(&d_conv_state, conv_count);
  for (const std::uint32_t tail : tails) {
    const std::uint32_t prefix = tokens - tail;
    Upload(&d_conv_state, conv_state);
    Upload(&d_state, state);
    pass(0, prefix);
    const auto split_out = pass(prefix, tail);
    for (std::uint32_t r = 0; r < tail; ++r)
      if (OutputRow(split_out, mode, r) != OutputRow(out, mode, prefix + r))
        throw std::runtime_error("GDN rows depend on the prefill split (" +
                                 std::to_string(prefix) + " + " +
                                 std::to_string(tail) + " rows)");
    if (Download(&d_state, state_count) != final_state ||
        Download(&d_conv_state, conv_count) != final_conv)
      throw std::runtime_error("GDN state depends on the prefill split (" +
                               std::to_string(prefix) + " + " +
                               std::to_string(tail) + " rows)");
  }
  std::cout << "GDN prefill splits of " << tokens << " rows ("
            << (mode == SplitOutput::kF32    ? "F32"
                : mode == SplitOutput::kHalf ? "F16"
                                             : "Q8")
            << "): exact\n";
}

/// A decode pass as one launch (GdnDecodeFusedKernel) against the separate
/// convolution, norm, recurrence and epilogue launches: every byte of the
/// outputs, their Q8_1 rows, both states and all rollback rows.
void CheckFusedDecode(std::uint32_t tokens, bool rollback) {
  const std::size_t qkv_count = std::size_t{tokens} * kChannels;
  const std::size_t state_count = std::size_t{kVHeads} * kDim * kDim;
  const std::size_t conv_count = std::size_t{kKernel - 1} * kChannels;
  const std::size_t out_count = std::size_t{tokens} * kZ;
  const std::size_t q8_bytes = out_count / 32 * 36;
  const auto qkv = MakeValues(qkv_count, 0x51F0A11DU + tokens, 1.0F);
  const auto z = MakeValues(out_count, 0x0DDBA11U, 2.0F);
  const auto alpha_beta =
      MakeValues(std::size_t{tokens} * 2 * kVHeads, 0xA1FABE7AU, 2.0F);
  const auto conv_w =
      MakeValues(std::size_t{kChannels} * kKernel, 0xC0471234U, 0.5F);
  const auto a = MakeValues(kVHeads, 0xC0FFEE11U, 1.0F, -1.5F);
  const auto dt = MakeValues(kVHeads, 0xFEEDFACEU, 1.0F);
  const auto norm_w = MakeValues(kDim, 0x600DCAFEU, 0.5F, 1.0F);
  const auto conv_state = MakeValues(conv_count, 0x13579BDFU, 1.0F);
  const auto state = MakeValues(state_count, 0x2468ACE0U, 0.1F);
  HipBuffer<float> d_qkv(qkv_count), d_z(out_count);
  HipBuffer<float> d_alpha_beta(alpha_beta.size()), d_conv_w(conv_w.size());
  HipBuffer<float> d_a(kVHeads), d_dt(kVHeads), d_norm_w(kDim);
  Upload(&d_qkv, qkv);
  Upload(&d_z, z);
  Upload(&d_alpha_beta, alpha_beta);
  Upload(&d_conv_w, conv_w);
  Upload(&d_a, a);
  Upload(&d_dt, dt);
  Upload(&d_norm_w, norm_w);
  HipBuffer<std::uint8_t> fused(q::GdnFusedStateBytes());
  CheckHip(hipMemset(fused.get(), 0, fused.bytes()), "fused state");
  // Routes 3 to 6 also project alpha/beta inside the launch (F32, then F16
  // weights): their gates come from SmallGemm for the reference.
  constexpr std::uint32_t kHidden = 2560;
  const auto ab_x = MakeValues(std::size_t{tokens} * kHidden, 0xAB0001U, 1.0F);
  const auto ab_w =
      MakeValues(std::size_t{2} * kVHeads * kHidden, 0xAB0002U, 0.03F);
  std::vector<_Float16> ab_w_half(ab_w.size());
  for (std::size_t i = 0; i < ab_w.size(); ++i)
    ab_w_half[i] = static_cast<_Float16>(ab_w[i]);
  HipBuffer<float> d_ab_x(ab_x.size()), d_ab_w(ab_w.size());
  HipBuffer<_Float16> d_ab_w_half(ab_w.size());
  HipBuffer<float> d_ab_out(alpha_beta.size());
  Upload(&d_ab_x, ab_x);
  Upload(&d_ab_w, ab_w);
  CheckHip(hipMemcpy(d_ab_w_half.get(), ab_w_half.data(), d_ab_w_half.bytes(),
                     hipMemcpyHostToDevice),
           "upload F16 alpha/beta weights");
  std::vector<std::vector<float>> reference;
  std::vector<std::uint8_t> reference_q8;
  // At both width limits, compare the deferred Z rows with a complete
  // vector projection. Poison the corresponding original rows before use.
  const bool split = rollback && (tokens == 2 || tokens == 8);
  constexpr auto rows = q::GdnZTail::kRows;
  constexpr auto cols = q::GdnZTail::kCols;
  HipBuffer<std::uint8_t> zw(split ? rows * (cols / 32) * 34 : 1);
  HipBuffer<std::uint8_t> zx(split ? tokens * (cols / 32) * 36 : 1);
  HipBuffer<float> tail(split ? tokens * rows : 1);
  if (split) {
    std::vector<std::uint8_t> blocks(zw.bytes());
    std::uint32_t seed = 0xA712BEU;
    for (std::size_t b = 0; b < blocks.size(); b += 34) {
      const auto d =
          static_cast<std::uint16_t>(0x1800U | (NextRandom(&seed) & 0x83ffU));
      std::memcpy(blocks.data() + b, &d, 2);
      for (unsigned j = 0; j < 32; ++j)
        blocks[b + 2 + j] = static_cast<std::uint8_t>(NextRandom(&seed));
    }
    CheckHip(
        hipMemcpy(zw.get(), blocks.data(), zw.bytes(), hipMemcpyHostToDevice),
        "Z weights");
    if (qwen4exp_mmq_quantize_q8_1(d_ab_x.get(), zx.get(), tokens, cols,
                                   nullptr) ||
        qwen4exp_mmq_q8_0_dense_vec_preq(zw.get(), nullptr, zx.get(),
                                         tail.get(), rows, tokens, cols,
                                         nullptr))
      throw std::runtime_error("Z reference projection failed");
    CheckHip(hipMemcpy2D(d_z.get() + kZ - rows, kZ * sizeof(float), tail.get(),
                         rows * sizeof(float), rows * sizeof(float), tokens,
                         hipMemcpyDeviceToDevice),
             "reference Z rows");
  }
  // Route 0 is the separate launches; the fused launch runs twice, the
  // second on the counters the first one left.
  int reference_format = -1;
  for (int route = 0; route < 7; ++route) {
    const bool project = route >= 3;
    const bool half = route >= 5;
    q::GdnAlphaBeta projection;
    if (project) {
      projection = {
          half ? static_cast<const void*>(d_ab_w_half.get()) : d_ab_w.get(),
          half ? q::WeightType::kF16 : q::WeightType::kF32, d_ab_x.get(),
          d_ab_out.get(), kHidden};
      // A new reference for each weight format, from the separate launches.
      if (reference_format != static_cast<int>(half)) {
        reference_format = static_cast<int>(half);
        q::SmallGemm(projection.w, projection.type, d_ab_x.get(),
                     d_alpha_beta.get(), tokens, 2 * kVHeads, kHidden, nullptr);
        CheckHip(hipDeviceSynchronize(), "alpha/beta reference");
        reference.clear();
      }
      CheckHip(hipMemset(d_ab_out.get(), 0xFF, d_ab_out.bytes()),
               "clear alpha/beta");
    }
    HipBuffer<float> d_conv_state(conv_count), d_state(state_count);
    HipBuffer<float> d_out(out_count);
    HipBuffer<float> d_scratch(std::size_t{tokens + kKernel} * kChannels);
    HipBuffer<float> d_qn(std::size_t{tokens} * kKHeads * kDim);
    HipBuffer<float> d_kn(std::size_t{tokens} * kKHeads * kDim);
    HipBuffer<float> d_raw(std::size_t{tokens} * kVHeads * kDim);
    HipBuffer<std::uint8_t> d_q8(q8_bytes);
    CheckHip(hipMemset(d_q8.get(), 0, q8_bytes), "Q8_1 rows");
    Upload(&d_conv_state, conv_state);
    Upload(&d_state, state);
    std::vector<std::unique_ptr<HipBuffer<float>>> state_rows, conv_rows;
    q::RollbackRows state_snapshots, conv_snapshots;
    for (std::uint32_t t = 0; rollback && t + 1 < tokens; ++t) {
      state_rows.push_back(std::make_unique<HipBuffer<float>>(
          q::GdnRollbackRowFloats(t, kKHeads, kVHeads, kDim)));
      conv_rows.push_back(std::make_unique<HipBuffer<float>>(conv_count));
      CheckHip(
          hipMemset(state_rows.back()->get(), 0, state_rows.back()->bytes()),
          "rollback rows");
      state_snapshots.rows[t] = state_rows.back()->get();
      conv_snapshots.rows[t] = conv_rows.back()->get();
    }
    // The reference of a projecting route is the fused launch on SmallGemm's
    // gates; the route itself reads the gates it projects.
    const bool reference_pass = reference.empty();
    q::GdnZTail deferred;
    if (route == 6 && split) {
      deferred = {zw.get(), zx.get(), tail.get()};
      CheckHip(hipMemset(tail.get(), 0xff, tail.bytes()), "reset Z tail");
      CheckHip(hipMemset2D(d_z.get() + kZ - rows, kZ * sizeof(float), 0xff,
                           rows * sizeof(float), tokens),
               "invalidate original Z tail");
    }
    if (!q::GatedDeltaNet(
            d_qkv.get(), kChannels, d_z.get(), kZ,
            project && !reference_pass ? d_ab_out.get() : d_alpha_beta.get(),
            d_conv_w.get(), d_a.get(), d_dt.get(), d_norm_w.get(),
            d_conv_state.get(), d_scratch.get(), d_qn.get(), d_kn.get(),
            d_raw.get(), d_state.get(), d_out.get(), nullptr, state_snapshots,
            conv_snapshots, tokens, kKHeads, kVHeads, kDim, kKernel, false,
            false, kEps, nullptr, nullptr, {}, 0, d_q8.get(), nullptr,
            route == 0 ? nullptr : fused.get(),
            project && !reference_pass ? projection : q::GdnAlphaBeta{}, {},
            deferred))
      throw std::runtime_error("fused GDN decode launch failed");
    CheckHip(hipDeviceSynchronize(), "fused GDN synchronization");
    std::vector<std::vector<float>> results;
    if (split)
      results.push_back(Download(&tail, tokens * rows));
    if (project)
      results.push_back(Download(reference_pass ? &d_alpha_beta : &d_ab_out,
                                 alpha_beta.size()));
    results.push_back(Download(&d_out, out_count));
    results.push_back(Download(&d_state, state_count));
    results.push_back(Download(&d_conv_state, conv_count));
    results.push_back(Download(&d_raw, d_raw.bytes() / sizeof(float)));
    for (std::size_t t = 0; t < state_rows.size(); ++t) {
      results.push_back(Download(state_rows[t].get(),
                                 state_rows[t]->bytes() / sizeof(float)));
      results.push_back(Download(conv_rows[t].get(), conv_count));
    }
    std::vector<std::uint8_t> q8(q8_bytes);
    CheckHip(hipMemcpy(q8.data(), d_q8.get(), q8_bytes, hipMemcpyDeviceToHost),
             "Q8_1 rows download");
    if (reference_pass) {
      reference = std::move(results);
      reference_q8 = std::move(q8);
      // Run the projecting route itself next.
      if (project)
        --route;
      continue;
    }
    for (std::size_t i = 0; i < results.size(); ++i)
      if (std::memcmp(results[i].data(), reference[i].data(),
                      results[i].size() * sizeof(float)) != 0)
        throw std::runtime_error("fused GDN decode changed result " +
                                 std::to_string(i) + " at " +
                                 std::to_string(tokens) + " rows");
    if (q8 != reference_q8)
      throw std::runtime_error("fused GDN decode changed the Q8_1 rows");
  }
}

/// A verification of `first` rows cut back to `keep` rows, then a pass of
/// `second` rows: the rollback applied before the pass (RestoreGdnState and
/// the history copy) against the pass rebuilding it from the rollback rows
/// itself (GdnPending), fused and separate launches. Every byte of the
/// outputs, Q8_1 rows, both states, the raw rows and all rollback rows.
void CheckPendingRollback(std::uint32_t first, std::uint32_t keep,
                          std::uint32_t second, bool fused_route) {
  constexpr std::uint32_t kRows = 7;
  const std::size_t state_count = std::size_t{kVHeads} * kDim * kDim;
  const std::size_t conv_count = std::size_t{kKernel - 1} * kChannels;
  const auto conv_w =
      MakeValues(std::size_t{kChannels} * kKernel, 0xC0471234U, 0.5F);
  const auto a = MakeValues(kVHeads, 0xC0FFEE11U, 1.0F, -1.5F);
  const auto dt = MakeValues(kVHeads, 0xFEEDFACEU, 1.0F);
  const auto norm_w = MakeValues(kDim, 0x600DCAFEU, 0.5F, 1.0F);
  HipBuffer<float> d_conv_w(conv_w.size()), d_a(kVHeads), d_dt(kVHeads),
      d_norm_w(kDim);
  Upload(&d_conv_w, conv_w);
  Upload(&d_a, a);
  Upload(&d_dt, dt);
  Upload(&d_norm_w, norm_w);
  struct Pass {
    std::uint32_t tokens;
    std::vector<float> qkv, z, alpha_beta;
  };
  const auto make_pass = [](std::uint32_t tokens, std::uint32_t seed) {
    return Pass{tokens, MakeValues(std::size_t{tokens} * kChannels, seed, 1.0F),
                MakeValues(std::size_t{tokens} * kZ, seed + 1, 2.0F),
                MakeValues(std::size_t{tokens} * 2 * kVHeads, seed + 2, 2.0F)};
  };
  const Pass passes[] = {make_pass(first, 0x1234567U + first),
                         make_pass(second, 0x7654321U + second)};
  std::vector<std::vector<float>> reference;
  std::vector<std::uint8_t> reference_q8;
  for (const bool pending : {false, true}) {
    HipBuffer<std::uint8_t> fused(q::GdnFusedStateBytes());
    CheckHip(hipMemset(fused.get(), 0, fused.bytes()), "fused state");
    HipBuffer<float> d_conv_state(conv_count), d_state(state_count);
    Upload(&d_conv_state, MakeValues(conv_count, 0x13579BDFU, 1.0F));
    Upload(&d_state, MakeValues(state_count, 0x2468ACE0U, 0.1F));
    std::vector<std::unique_ptr<HipBuffer<float>>> state_rows, conv_rows;
    q::RollbackRows state_snapshots, conv_snapshots;
    for (std::uint32_t t = 0; t < kRows; ++t) {
      state_rows.push_back(std::make_unique<HipBuffer<float>>(
          q::GdnRollbackRowFloats(t, kKHeads, kVHeads, kDim)));
      conv_rows.push_back(std::make_unique<HipBuffer<float>>(conv_count));
      CheckHip(
          hipMemset(state_rows.back()->get(), 0, state_rows.back()->bytes()),
          "rollback rows");
      CheckHip(hipMemset(conv_rows.back()->get(), 0, conv_rows.back()->bytes()),
               "rollback rows");
      state_snapshots.rows[t] = state_rows.back()->get();
      conv_snapshots.rows[t] = conv_rows.back()->get();
    }
    HipBuffer<std::uint32_t> d_keep(1);
    HipBuffer<q::RollbackRows> d_table(2);
    const q::RollbackRows table[] = {state_snapshots, conv_snapshots};
    CheckHip(
        hipMemcpy(d_table.get(), table, sizeof(table), hipMemcpyHostToDevice),
        "rollback table");
    std::vector<std::vector<float>> results;
    std::vector<std::uint8_t> q8;
    for (std::size_t p = 0; p < 2; ++p) {
      const Pass& pass = passes[p];
      const std::uint32_t n = pass.tokens;
      const bool speculative = p == 0 || n > 1;
      HipBuffer<float> d_qkv(pass.qkv.size()), d_z(pass.z.size()),
          d_alpha_beta(pass.alpha_beta.size()), d_out(pass.z.size());
      Upload(&d_qkv, pass.qkv);
      Upload(&d_z, pass.z);
      Upload(&d_alpha_beta, pass.alpha_beta);
      HipBuffer<float> d_scratch(std::size_t{n + kKernel} * kChannels);
      HipBuffer<float> d_qn(std::size_t{n} * kKHeads * kDim);
      HipBuffer<float> d_kn(std::size_t{n} * kKHeads * kDim);
      HipBuffer<float> d_raw(std::size_t{n} * kVHeads * kDim);
      const std::size_t q8_bytes = pass.z.size() / 32 * 36;
      HipBuffer<std::uint8_t> d_q8(q8_bytes);
      CheckHip(hipMemset(d_q8.get(), 0, q8_bytes), "Q8_1 rows");
      const std::uint32_t word = p == 1 && pending ? keep : 0;
      CheckHip(
          hipMemcpy(d_keep.get(), &word, sizeof(word), hipMemcpyHostToDevice),
          "pending word");
      if (p == 1 && !pending) {
        q::RestoreGdnState(d_state.get(), state_snapshots, keep, kKHeads,
                           kVHeads, nullptr);
        CheckHip(hipMemcpy(d_conv_state.get(), conv_snapshots.rows[keep - 1],
                           conv_count * sizeof(float), hipMemcpyDeviceToDevice),
                 "history rollback");
      }
      const q::GdnPending args =
          p == 1 ? q::GdnPending{d_keep.get(), d_table.get(), d_table.get() + 1}
                 : q::GdnPending{};
      if (!q::GatedDeltaNet(d_qkv.get(), kChannels, d_z.get(), kZ,
                            d_alpha_beta.get(), d_conv_w.get(), d_a.get(),
                            d_dt.get(), d_norm_w.get(), d_conv_state.get(),
                            d_scratch.get(), d_qn.get(), d_kn.get(),
                            d_raw.get(), d_state.get(), d_out.get(), nullptr,
                            speculative ? state_snapshots : q::RollbackRows{},
                            speculative ? conv_snapshots : q::RollbackRows{}, n,
                            kKHeads, kVHeads, kDim, kKernel, false, false, kEps,
                            nullptr, nullptr, {}, 0, d_q8.get(), nullptr,
                            fused_route ? fused.get() : nullptr, {}, args))
        throw std::runtime_error("GDN pass launch failed");
      CheckHip(hipDeviceSynchronize(), "GDN pass synchronization");
      if (p == 0)
        continue;
      results.push_back(Download(&d_out, pass.z.size()));
      results.push_back(Download(&d_raw, d_raw.bytes() / sizeof(float)));
      q8.resize(q8_bytes);
      CheckHip(
          hipMemcpy(q8.data(), d_q8.get(), q8_bytes, hipMemcpyDeviceToHost),
          "Q8_1 rows download");
    }
    results.push_back(Download(&d_state, state_count));
    results.push_back(Download(&d_conv_state, conv_count));
    for (std::uint32_t t = 0; t < kRows; ++t) {
      results.push_back(Download(state_rows[t].get(),
                                 state_rows[t]->bytes() / sizeof(float)));
      results.push_back(Download(conv_rows[t].get(), conv_count));
    }
    if (!pending) {
      reference = std::move(results);
      reference_q8 = std::move(q8);
      continue;
    }
    for (std::size_t i = 0; i < results.size(); ++i)
      if (std::memcmp(results[i].data(), reference[i].data(),
                      results[i].size() * sizeof(float)) != 0)
        throw std::runtime_error(
            "pending GDN rollback changed result " + std::to_string(i) + " (" +
            std::to_string(first) + " rows kept to " + std::to_string(keep) +
            ", then " + std::to_string(second) + ")");
    if (q8 != reference_q8)
      throw std::runtime_error("pending GDN rollback changed the Q8_1 rows");
  }
}

/// A sequence of decode passes and verifications cut back to their kept
/// rows, once storing the state every pass with eager rollbacks
/// (RestoreGdnState and the history copy) and once chaining it
/// (GdnChainWords) as Executor::Forward and Rollback do, with flushes when
/// the chain would exceed kGdnChainRows and ApplyGdnChains at the end. Every
/// byte of each pass's outputs, raw and Q8_1 rows, and of the final states.
void CheckChainedPasses() {
  struct Step {
    std::uint32_t tokens, keep;
  };
  const Step steps[] = {{1, 1}, {8, 3}, {1, 1}, {5, 5}, {8, 2}, {1, 1},
                        {1, 1}, {7, 7}, {8, 8}, {4, 1}, {1, 1}, {8, 6},
                        {2, 2}, {1, 1}, {8, 1}, {1, 1}, {6, 4}, {1, 1}};
  const std::size_t state_count = std::size_t{kVHeads} * kDim * kDim;
  const std::size_t conv_count = std::size_t{kKernel - 1} * kChannels;
  const std::size_t row_floats =
      q::GdnRollbackRowFloats(1, kKHeads, kVHeads, kDim);
  const auto conv_w =
      MakeValues(std::size_t{kChannels} * kKernel, 0xC0471234U, 0.5F);
  const auto a = MakeValues(kVHeads, 0xC0FFEE11U, 1.0F, -1.5F);
  const auto dt = MakeValues(kVHeads, 0xFEEDFACEU, 1.0F);
  const auto norm_w = MakeValues(kDim, 0x600DCAFEU, 0.5F, 1.0F);
  HipBuffer<float> d_conv_w(conv_w.size()), d_a(kVHeads), d_dt(kVHeads),
      d_norm_w(kDim);
  Upload(&d_conv_w, conv_w);
  Upload(&d_a, a);
  Upload(&d_dt, dt);
  Upload(&d_norm_w, norm_w);
  std::vector<std::vector<float>> reference;
  std::vector<std::vector<std::uint8_t>> reference_q8;
  std::uint32_t flushes = 0;
  for (const bool chained : {false, true}) {
    HipBuffer<std::uint8_t> fused(q::GdnFusedStateBytes());
    CheckHip(hipMemset(fused.get(), 0, fused.bytes()), "fused state");
    HipBuffer<float> d_conv_state(conv_count), d_state(state_count);
    Upload(&d_conv_state, MakeValues(conv_count, 0x13579BDFU, 1.0F));
    Upload(&d_state, MakeValues(state_count, 0x2468ACE0U, 0.1F));
    std::vector<std::unique_ptr<HipBuffer<float>>> state_rows, conv_rows;
    q::RollbackRows state_snapshots, conv_snapshots;
    for (std::uint32_t t = 0; t < 7; ++t) {
      state_rows.push_back(std::make_unique<HipBuffer<float>>(
          q::GdnRollbackRowFloats(t, kKHeads, kVHeads, kDim)));
      conv_rows.push_back(std::make_unique<HipBuffer<float>>(conv_count));
      state_snapshots.rows[t] = state_rows.back()->get();
      conv_snapshots.rows[t] = conv_rows.back()->get();
    }
    HipBuffer<float> d_ring(q::kGdnChainSlots * row_floats);
    CheckHip(hipMemset(d_ring.get(), 0xFF, d_ring.bytes()), "ring");
    HipBuffer<std::uint32_t> d_keep(1);
    CheckHip(hipMemset(d_keep.get(), 0, d_keep.bytes()), "keep word");
    HipBuffer<q::GdnChainWords> d_chain(1);
    HipBuffer<q::RollbackRows> d_table(2);
    const q::RollbackRows table[] = {state_snapshots, conv_snapshots};
    CheckHip(
        hipMemcpy(d_table.get(), table, sizeof(table), hipMemcpyHostToDevice),
        "rollback table");
    std::uint32_t start = 0, rows = 0, conv_pending = 0;
    std::vector<std::vector<float>> results;
    std::vector<std::vector<std::uint8_t>> q8s;
    std::uint32_t seed = 0x5EED0000U;
    for (const auto& step : steps) {
      const std::uint32_t n = step.tokens;
      const bool speculative = n > 1;
      const auto qkv = MakeValues(std::size_t{n} * kChannels, ++seed, 1.0F);
      const auto z = MakeValues(std::size_t{n} * kZ, ++seed, 2.0F);
      const auto ab = MakeValues(std::size_t{n} * 2 * kVHeads, ++seed, 2.0F);
      HipBuffer<float> d_qkv(qkv.size()), d_z(z.size()), d_ab(ab.size()),
          d_out(z.size());
      Upload(&d_qkv, qkv);
      Upload(&d_z, z);
      Upload(&d_ab, ab);
      HipBuffer<float> d_scratch(std::size_t{n + kKernel} * kChannels);
      HipBuffer<float> d_qn(std::size_t{n} * kKHeads * kDim);
      HipBuffer<float> d_kn(std::size_t{n} * kKHeads * kDim);
      HipBuffer<float> d_raw(std::size_t{n} * kVHeads * kDim);
      const std::size_t q8_bytes = z.size() / 32 * 36;
      HipBuffer<std::uint8_t> d_q8(q8_bytes);
      CheckHip(hipMemset(d_q8.get(), 0, q8_bytes), "Q8_1 rows");
      const bool flush = rows + n > q::kGdnChainRows;
      const q::GdnChainWords words{conv_pending, start, rows, flush};
      CheckHip(hipMemcpy(d_chain.get(), &words, sizeof(words),
                         hipMemcpyHostToDevice),
               "chain words");
      flushes += chained && flush;
      conv_pending = 0;
      const q::GdnPending args =
          chained
              ? q::GdnPending{d_keep.get(), d_table.get(), d_table.get() + 1,
                              d_chain.get(), d_ring.get()}
              : q::GdnPending{};
      if (!q::GatedDeltaNet(
              d_qkv.get(), kChannels, d_z.get(), kZ, d_ab.get(), d_conv_w.get(),
              d_a.get(), d_dt.get(), d_norm_w.get(), d_conv_state.get(),
              d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
              d_state.get(), d_out.get(), nullptr,
              speculative ? state_snapshots : q::RollbackRows{},
              speculative ? conv_snapshots : q::RollbackRows{}, n, kKHeads,
              kVHeads, kDim, kKernel, false, false, kEps, nullptr, nullptr, {},
              0, d_q8.get(), nullptr, fused.get(), {}, args))
        throw std::runtime_error("chained GDN pass launch failed");
      if (chained) {
        if (flush) {
          start = (start + rows) % q::kGdnChainSlots;
          rows = 0;
        }
        rows += n;
      }
      if (step.keep < n) {
        if (chained) {
          rows -= n - step.keep;
          conv_pending = step.keep;
        } else {
          q::RestoreGdnState(d_state.get(), state_snapshots, step.keep, kKHeads,
                             kVHeads, nullptr);
          CheckHip(
              hipMemcpy(d_conv_state.get(), conv_snapshots.rows[step.keep - 1],
                        conv_count * sizeof(float), hipMemcpyDeviceToDevice),
              "history rollback");
        }
      }
      CheckHip(hipDeviceSynchronize(), "chained GDN pass");
      results.push_back(Download(&d_out, z.size()));
      results.push_back(Download(&d_raw, d_raw.bytes() / sizeof(float)));
      q8s.emplace_back(q8_bytes);
      CheckHip(hipMemcpy(q8s.back().data(), d_q8.get(), q8_bytes,
                         hipMemcpyDeviceToHost),
               "Q8_1 rows download");
    }
    if (chained) {
      q::GdnChainLayers layers;
      layers.state[0] = d_state.get();
      layers.ring[0] = d_ring.get();
      layers.count = 1;
      q::ApplyGdnChains(layers, start, rows, kKHeads, kVHeads, nullptr);
      if (conv_pending != 0)
        CheckHip(
            hipMemcpy(d_conv_state.get(), conv_snapshots.rows[conv_pending - 1],
                      conv_count * sizeof(float), hipMemcpyDeviceToDevice),
            "history rollback");
      CheckHip(hipDeviceSynchronize(), "chain materialization");
    }
    results.push_back(Download(&d_state, state_count));
    results.push_back(Download(&d_conv_state, conv_count));
    if (!chained) {
      reference = std::move(results);
      reference_q8 = std::move(q8s);
      continue;
    }
    for (std::size_t i = 0; i < results.size(); ++i)
      if (std::memcmp(results[i].data(), reference[i].data(),
                      results[i].size() * sizeof(float)) != 0)
        throw std::runtime_error("chained GDN state changed result " +
                                 std::to_string(i));
    if (q8s != reference_q8)
      throw std::runtime_error("chained GDN state changed the Q8_1 rows");
  }
  if (flushes < 2)
    throw std::runtime_error("chained GDN sequence did not flush");
}

}  // namespace

int main() {
  try {
    // Short batches cover every rollback prefix and the no-snapshot case.
    // Longer batches exercise full and ragged recurrence windows.
    for (std::uint32_t n : {1u, 8u, 37u, 99u}) {
      std::cout << "n=" << n << '\n';
      if (RunCase(n) != 0) {
        return 1;
      }
    }
    if (RunCase(1, true) != 0 || RunCase(8, true) != 0)
      return 1;
    for (std::uint32_t n = 1; n <= 8; ++n) {
      CheckFusedDecode(n, false);
      CheckFusedDecode(n, true);
    }
    // Every kept prefix of a full verification, before a one-row pass and
    // before another full verification, fused and separate.
    for (const bool fused : {true, false})
      for (std::uint32_t keep = 1; keep < 8; ++keep)
        for (std::uint32_t second : {1u, 3u, 8u})
          CheckPendingRollback(8, keep, second, fused);
    CheckPendingRollback(3, 2, 2, true);
    CheckChainedPasses();
    for (const auto mode :
         {SplitOutput::kF32, SplitOutput::kHalf, SplitOutput::kQ8})
      CheckSplitPasses(99, mode, {1U, 7U, 8U, 9U, 40U});
    // Several hundred windows; prefixes end at every position of a window.
    CheckSplitPasses(1031, SplitOutput::kHalf, {1U, 2U, 3U, 4U, 5U, 515U});
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
