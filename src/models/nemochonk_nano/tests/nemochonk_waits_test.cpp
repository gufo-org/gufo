// The waits inside the decode launches (hipk::WaitBound): the split attention,
// alone and over lanes, and the fused, one-launch and batched GDP mixers, on
// random inputs. A launch whose waits all give up must end and set the host
// word; once the counters are zeroed, the next launch must give the outputs of
// the first one bit for bit, with the word left alone. No model.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_batch.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_gdp.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_misc.hpp"
#include "src/models/nemochonk_nano/nemochonk_config.hpp"

namespace {

namespace hipk = gufo::models::nemochonk::hipk;
using C = gufo::models::nemochonk::Config;

void Check(hipError_t e) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(e));
    std::exit(2);
  }
}

template<typename T>
T* Zeroed(std::size_t n) {
  T* p = nullptr;
  Check(hipMalloc(&p, n * sizeof(T)));
  Check(hipMemset(p, 0, n * sizeof(T)));
  return p;
}

std::mt19937 rng(11);

float* Random(std::size_t n, float scale) {
  std::normal_distribution<float> normal(0.0F, scale);
  std::vector<float> h(n);
  for (float& v : h)
    v = normal(rng);
  float* p = Zeroed<float>(n);
  Check(hipMemcpy(p, h.data(), n * sizeof(float), hipMemcpyHostToDevice));
  return p;
}

__half* RandomHalf(std::size_t n) {
  // Bit patterns of halves between 0.5 and 1 with random signs.
  std::vector<std::uint16_t> h(n);
  for (auto& v : h)
    v = static_cast<std::uint16_t>(0x3800u | (rng() & 0x83FFu));
  __half* p = Zeroed<__half>(n);
  Check(hipMemcpy(p, h.data(), n * 2, hipMemcpyHostToDevice));
  return p;
}

/// A random matrix; every weight scale is 2^-10.
hipk::Q8Matrix Matrix(int n, int k) {
  const int ldq = hipk::Q8RowStride(k);
  std::vector<std::int8_t> qs(static_cast<std::size_t>(n) * ldq);
  for (auto& v : qs)
    v = static_cast<std::int8_t>(static_cast<int>(rng() % 255) - 127);
  std::vector<std::uint16_t> d(static_cast<std::size_t>(n) * k / 32, 0x1400);
  auto* q = Zeroed<std::int8_t>(qs.size());
  auto* s = Zeroed<__half>(d.size());
  Check(hipMemcpy(q, qs.data(), qs.size(), hipMemcpyHostToDevice));
  Check(hipMemcpy(s, d.data(), d.size() * 2, hipMemcpyHostToDevice));
  hipk::Q8Matrix m{q, s, n, k, ldq};
  m.tail = hipk::PackQ8Tails(nullptr, m);
  return m;
}

struct Region {
  float* p;
  std::size_t n;
};

int failures = 0;
unsigned* word = nullptr;  // host
hipk::WaitBound bound;     // its device address

/// `run` launches with `bound`; `state` is what it changes in place, `sync` the
/// GDP counters (null: the attention's own).
void Case(const char* name, const std::vector<Region>& outputs,
          const std::vector<Region>& state, unsigned* sync,
          std::size_t sync_bytes, const std::function<bool()>& run) {
  const auto read = [](const std::vector<Region>& regions) {
    std::vector<std::vector<float>> all;
    for (const Region& r : regions)
      Check(hipMemcpy(all.emplace_back(r.n).data(), r.p, r.n * sizeof(float),
                      hipMemcpyDeviceToHost));
    return all;
  };
  const auto before = read(state);
  const auto launch = [&](unsigned rounds) {
    for (std::size_t i = 0; i < state.size(); ++i)
      Check(hipMemcpy(state[i].p, before[i].data(), state[i].n * sizeof(float),
                      hipMemcpyHostToDevice));
    for (const Region& r : outputs)
      Check(hipMemset(r.p, 0, r.n * sizeof(float)));
    *word = 0;
    bound.rounds = rounds;
    if (!run()) {
      std::printf("%s: not launched\n", name);
      std::exit(1);
    }
    Check(hipStreamSynchronize(nullptr));
    auto all = read(outputs);
    for (auto& r : read(state))
      all.push_back(std::move(r));
    return all;
  };
  const auto expect = [&](bool ok, const char* what) {
    if (!ok) {
      std::printf("%s: %s\n", name, what);
      ++failures;
    }
  };
  constexpr unsigned kRounds = hipk::WaitBound{}.rounds;
  const auto same = [](const auto& a, const auto& b) {
    for (std::size_t i = 0; i < a.size(); ++i)
      if (std::memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(float)) !=
          0)
        return false;
    return true;
  };
  const auto reference = launch(kRounds);
  expect(*word == 0, "a launch in time set the word");
  float sum = 0.0F;
  for (const float v : reference.front())
    sum += v < 0.0F ? -v : v;
  expect(sum > 0.0F && sum < 1e30F, "the outputs say nothing");
  // Several times: the late blocks differ from launch to launch.
  for (int i = 0; i < 20; ++i) {
    (void)launch(0);
    expect(*word == 1, "waits gave up without setting the word");
    if (sync != nullptr)
      Check(hipMemset(sync, 0, sync_bytes));
    else
      hipk::ResetAttentionCounters(nullptr);
    Check(hipStreamSynchronize(nullptr));
    const auto again = launch(kRounds);
    expect(*word == 0, "the launch after a give-up set the word");
    expect(same(reference, again), "the launch after a give-up differs");
  }
  std::printf("%s: done\n", name);
}

void Attention() {
  constexpr int kRows = 3, kPos = 1500;
  constexpr std::size_t kKeys = kPos + kRows;
  float* q = Random(std::size_t{kRows} * C::kQ, 0.1F);
  const __half* k = RandomHalf(kKeys * C::kHeadDim);
  const __half* v = RandomHalf(kKeys * C::kHeadDim);
  constexpr std::size_t kOut = std::size_t{kRows} * C::kQ;
  float* out = Zeroed<float>(kOut);
  float* part =
      Zeroed<float>(std::size_t{32} * kRows * C::kHeads * (C::kHeadDim + 2));
  Case("attention", {{out, kOut}}, {}, nullptr, 0, [&] {
    return hipk::AttentionSplitCombine(nullptr, q, C::kQ, k, v, kPos, kRows,
                                       nullptr, nullptr, 0, out, C::kQ, part, 0,
                                       bound);
  });
  hipk::AttnLanes lanes;
  lanes.lane[lanes.n++] = {k, v, kPos, 0, 2, false};
  lanes.lane[lanes.n++] = {k, v, 700, 2, 1, false};
  Case("attention lanes", {{out, kOut}}, {}, nullptr, 0, [&] {
    return hipk::AttentionSplitCombineLanes(
        nullptr, q, C::kQ, lanes, nullptr, nullptr, 0, out, C::kQ, part, bound);
  });
}

void Gdp() {
  constexpr int kGate = C::kGdpChannels, kAlpha = kGate + C::kGdpInner;
  constexpr int kBeta = kAlpha + C::kGdpHeads, kProj = kBeta + C::kGdpBeta;
  constexpr int kRows = 2;
  constexpr std::size_t kState =
      std::size_t{C::kGdpHeads} * C::kGdpValue * C::kGdpKey;
  constexpr std::size_t kHist = std::size_t{3} * C::kGdpChannels;
  constexpr float kEps = 1e-5F;
  const hipk::Q8Matrix w = Matrix(kProj, C::kEmbd);
  const float* x = Random(std::size_t{kRows} * C::kEmbd, 0.5F);
  float* proj = Zeroed<float>(std::size_t{kRows} * kProj);
  const float* conv_w =
      Random(std::size_t{C::kGdpConv} * C::kGdpChannels, 0.5F);
  float* conv = Zeroed<float>(std::size_t{kRows} * C::kGdpChannels);
  const float* a = Random(C::kGdpHeads, 0.1F);
  const float* bias = Random(C::kGdpHeads, 0.1F);
  const float* norm = Random(C::kGdpInner, 1.0F);
  float* beta = Zeroed<float>(std::size_t{kRows} * C::kGdpBeta);
  float* g = Zeroed<float>(std::size_t{kRows} * C::kGdpHeads);
  constexpr std::size_t kOut = std::size_t{kRows} * C::kGdpInner;
  float* out = Zeroed<float>(kOut);
  std::vector<Region> both;
  for (int l = 0; l < kRows; ++l) {
    both.push_back({Random(kState, 0.1F), kState});
    both.push_back({Random(kHist, 0.5F), kHist});
  }
  const std::vector<Region> one(both.begin(), both.begin() + 2);

  // The fused launch reads a projection that is there already.
  float* ready = Random(std::size_t{kRows} * kProj, 0.5F);
  const std::size_t fused_bytes = hipk::GdpDecodeSyncBytes();
  auto* fused = Zeroed<unsigned>(fused_bytes / sizeof(unsigned));
  Case("fused GDP", {{out, kOut}}, one, fused, fused_bytes, [&] {
    return hipk::GdpDecodeFused(
        nullptr, ready, kProj, one[1].p, conv_w, conv, C::kGdpChannels, kRows,
        0, kAlpha, kBeta, a, bias, beta, g, one[0].p, out, C::kGdpInner,
        ready + kGate, kProj, norm, kEps, fused, {}, nullptr, bound);
  });

  const auto fill = [&](auto& A) {
    A.rows = kRows;
    A.proj_w = {w, {}, false};
    A.x = x;
    A.ldx = C::kEmbd;
    A.proj = proj;
    A.ld_proj = kProj;
    A.conv_w = conv_w;
    A.conv = conv;
    A.alpha_off = kAlpha;
    A.beta_off = kBeta;
    A.a = a;
    A.dt_bias = bias;
    A.beta = beta;
    A.g = g;
    A.out = out;
    A.ldo = C::kGdpInner;
    A.gate = proj + kGate;
    A.ld_gate = kProj;
    A.norm = norm;
    A.eps = kEps;
    A.waits = bound;
  };
  const std::size_t mega_bytes = hipk::GdpMegaSyncBytes();
  auto* mega = Zeroed<unsigned>(mega_bytes / sizeof(unsigned));
  Case("one-launch GDP", {{out, kOut}}, one, mega, mega_bytes, [&] {
    hipk::GdpMegaArgs A;
    fill(A);
    A.state = one[0].p;
    A.hist = one[1].p;
    A.sync = mega;
    return hipk::GdpLayerMega(nullptr, A) != hipk::GdpMegaRan::kNo;
  });
  const std::size_t batch_bytes = hipk::GdpBatchSyncBytes();
  auto* batch = Zeroed<unsigned>(batch_bytes / sizeof(unsigned));
  Case("batched GDP", {{out, kOut}}, both, batch, batch_bytes, [&] {
    hipk::GdpBatchArgs A;
    fill(A);
    A.nlanes = kRows;
    for (int l = 0; l < kRows; ++l)
      A.lane[l] = {both[2 * l + 1].p, both[2 * l].p, {}, l, 1};
    A.sync = batch;
    return hipk::GdpBatchMega(nullptr, A);
  });
}

}  // namespace

int main() {
  Check(hipHostMalloc(&word, sizeof *word));
  Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&bound.gave_up), word,
                                0));
  Attention();
  Gdp();
  if (failures > 0) {
    std::printf("%d failures\n", failures);
    return 1;
  }
  std::puts("waits: ok");
  return 0;
}
