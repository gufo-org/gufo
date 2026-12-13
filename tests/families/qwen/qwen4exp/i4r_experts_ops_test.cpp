#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/i4r_experts.hpp"
#include "src/runtime/quant/i4r_rotation.hpp"

namespace {

namespace rocm = gufo::models::qwen4exp::rocm;

constexpr std::uint32_t kHidden = 256;
constexpr std::uint32_t kFf = 128;
constexpr std::uint32_t kExperts = 4;
constexpr std::uint32_t kUsed = 2;

void Expect(bool ok, const std::string& message) {
  if (!ok) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

template<typename T>
T* Device(const std::vector<T>& host) {
  T* p = nullptr;
  Expect(hipMalloc(&p, host.size() * sizeof(T)) == hipSuccess, "hipMalloc");
  Expect(hipMemcpy(p, host.data(), host.size() * sizeof(T),
                   hipMemcpyHostToDevice) == hipSuccess,
         "upload");
  return p;
}

float Value(std::uint32_t i, std::uint32_t seed) {
  return static_cast<float>((i * 2654435761U + seed * 40503U) % 1000) / 500.0F -
         1.0F;
}

std::uint32_t Hash(std::size_t i, std::uint32_t seed) {
  return static_cast<std::uint32_t>((i + 1) * 2654435761U ^ seed * 40503U) >> 7;
}

// Stored values M = code - 8 (scale 1) for `experts` [rows x cols] matrices,
// as GGUF blocks repacked on the device.
struct Experts {
  std::vector<float> m;
  std::uint8_t* device{nullptr};
};

Experts Make(std::uint32_t rows, std::uint32_t cols, std::uint32_t seed) {
  Experts e;
  e.m.resize(std::size_t{kExperts} * rows * cols);
  std::vector<std::uint8_t> gguf;
  for (std::size_t i = 0; i < e.m.size(); i += 128) {
    for (std::size_t k = 0; k < 128; ++k)
      e.m[i + k] = static_cast<float>(Hash(i + k, seed) % 16) - 8.0F;
    for (std::size_t k = 0; k < 64; ++k)
      gguf.push_back(static_cast<std::uint8_t>(
          static_cast<int>(e.m[i + k] + 8) |
          static_cast<int>(e.m[i + 64 + k] + 8) << 4));
    gguf.push_back(0x00);  // fp16 1.0
    gguf.push_back(0x3C);
  }
  const auto* staged = Device(gguf);
  Expect(hipMalloc(&e.device, gguf.size()) == hipSuccess, "hipMalloc");
  Expect(rocm::I4rRepack(staged, e.device, gguf.size() / 66, nullptr) &&
             hipDeviceSynchronize() == hipSuccess,
         "repack");
  return e;
}

std::vector<float> Signs(std::uint32_t n, std::uint32_t seed) {
  std::vector<float> s(n);
  for (std::uint32_t i = 0; i < n; ++i)
    s[i] = Value(i, seed) < 0 ? -1.0F : 1.0F;
  return s;
}

const __half* HalfSigns(const std::vector<float>& s) {
  std::vector<std::uint16_t> h(s.size());
  for (std::size_t i = 0; i < s.size(); ++i)
    h[i] = s[i] < 0 ? 0xBC00 : 0x3C00;
  return reinterpret_cast<const __half*>(Device(h));
}

void TestBatch(std::uint32_t n_tokens, bool prompt = false) {
  const auto gate = Make(kFf, kHidden, 1), up = Make(kFf, kHidden, 2),
             down = Make(kHidden, kFf, 3);
  const auto su = Signs(kHidden, 4), sv_gate = Signs(kFf, 5),
             sv_up = Signs(kFf, 6), su_down = Signs(kFf, 7),
             sv_down = Signs(kHidden, 8);
  const std::uint32_t slots = n_tokens * kUsed;
  std::vector<float> x(n_tokens * kHidden), weights(slots), shared(x.size()),
      shared_gate(n_tokens);
  std::vector<std::int32_t> ids(slots);
  for (std::uint32_t i = 0; i < x.size(); ++i) {
    x[i] = 0.05F * Value(i, 9);
    shared[i] = Value(i, 10);
  }
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    shared_gate[t] = Value(t, 11);
    for (std::uint32_t k = 0; k < kUsed; ++k) {
      ids[t * kUsed + k] = static_cast<std::int32_t>((t + 3 * k) % kExperts);
      weights[t * kUsed + k] =
          0.25F + 0.5F * std::abs(Value(t * kUsed + k, 12));
    }
  }

  std::vector<float> want(x.size(), 0.0F), g(kFf), u(kFf), y(kHidden);
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    for (std::uint32_t k = 0; k < kUsed; ++k) {
      const std::uint32_t e = ids[t * kUsed + k];
      const float* xt = &x[t * kHidden];
      gufo::quant::RotatedGemv(&gate.m[e * kFf * kHidden], kFf, kHidden, xt,
                               su.data(), sv_gate.data(), g.data());
      gufo::quant::RotatedGemv(&up.m[e * kFf * kHidden], kFf, kHidden, xt,
                               su.data(), sv_up.data(), u.data());
      for (std::uint32_t i = 0; i < kFf; ++i)
        g[i] = g[i] / (1.0F + std::exp(-g[i])) * u[i];
      gufo::quant::RotatedGemv(&down.m[e * kHidden * kFf], kHidden, kFf,
                               g.data(), su_down.data(), sv_down.data(),
                               y.data());
      for (std::uint32_t i = 0; i < kHidden; ++i)
        want[t * kHidden + i] += weights[t * kUsed + k] * y[i];
    }
    const float sg = 1.0F / (1.0F + std::exp(-shared_gate[t]));
    for (std::uint32_t i = 0; i < kHidden; ++i)
      want[t * kHidden + i] += sg * shared[t * kHidden + i];
  }

  const std::vector<float> parts(std::size_t{slots} * kHidden, 0.0F);
  const std::vector<unsigned> counters(
      slots * (kFf / 128) + n_tokens * (kHidden / 128), 0U);
  auto* counter = Device(counters);
  auto* out = Device(std::vector<float>(x.size(), 0.0F));
  rocm::I4rExpertArgs a{.gate = gate.device,
                        .up = up.device,
                        .down = down.device,
                        .n_experts = kExperts,
                        .su_experts = HalfSigns(su),
                        .sv_gate = HalfSigns(sv_gate),
                        .sv_up = HalfSigns(sv_up),
                        .su_down = HalfSigns(su_down),
                        .sv_down = HalfSigns(sv_down),
                        .x = Device(x),
                        .ids = Device(ids),
                        .weights = Device(weights),
                        .shared_out = Device(shared),
                        .shared_gate = Device(shared_gate),
                        .shared_gate_stride = 1,
                        .gate_part = Device(parts),
                        .up_part = Device(parts),
                        .down_part = Device(parts),
                        .up_counters = counter,
                        .down_counters = counter + slots * (kFf / 128),
                        .out = out,
                        .hidden = kHidden,
                        .ff = kFf,
                        .used = kUsed,
                        .n_tokens = n_tokens};
  if (prompt) {
    const auto words = [](std::size_t n) {
      return Device(std::vector<std::int32_t>(n, 0));
    };
    a.group_offsets = words(kExperts + 1);
    a.group_cursor = words(kExperts);
    a.group_slots = words(slots);
    a.group_items = reinterpret_cast<int2*>(
        words(2 * rocm::I4rPromptItems(slots, kExperts)));
    a.group_n_items = words(1);
    a.xr = reinterpret_cast<__half*>(
        Device(std::vector<std::uint16_t>(x.size(), 0)));
  }
  std::vector<float> got(x.size());
  // Twice: the counters must come back to zero.
  for (int run = 0; run < 2; ++run) {
    Expect(rocm::I4rGateUp(a, nullptr) && rocm::I4rDown(a, nullptr) &&
               hipMemcpy(got.data(), out, got.size() * sizeof(float),
                         hipMemcpyDeviceToHost) == hipSuccess,
           "launch");
    float scale = 0.0F;
    for (float v : want)
      scale = std::max(scale, std::abs(v));
    for (std::size_t i = 0; i < got.size(); ++i)
      Expect(std::abs(got[i] - want[i]) <= 5.0e-3F * scale,
             std::to_string(n_tokens) + " tokens: expert output " +
                 std::to_string(got[i]) + " vs " + std::to_string(want[i]));
  }
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP: no GPU\n";
    return 77;
  }
  Expect(rocm::I4rExpertsSupported(2560, 640) &&
             !rocm::I4rExpertsSupported(2560, 700),
         "supported geometries");
  TestBatch(1);           // decode
  TestBatch(3);           // verify: tokens share experts
  TestBatch(40);          // wider than the sharing scan, decode kernels
  TestBatch(40, true);    // the same batch on the prompt-pass kernels
  TestBatch(300, true);   // several 64-token tiles per expert
  TestBatch(4200, true);  // 128-token tiles, full and partial
  return 0;
}
