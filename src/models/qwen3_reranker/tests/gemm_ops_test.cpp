// GPU test of the BF16 GEMM family (hip/rr_gemm.hpp) against a host reference.
//
//   qwen3_reranker_gemm_ops_test
//
// Needs no model. For ragged token counts and the shapes of the model, plus one
// K that takes the K-stage-32 kernel, it checks:
//   - every output against an fp64 sum over the same BF16 operands, within
//     sqrt(k) fp32 roundings;
//   - that a row has the same bits alone as in a batch;
//   - that the fused residual add and SiLU product equal the plain GEMM's
//     output put through the same arithmetic on the host;
//   - that the input rows after the last token (the kernels read whole tiles)
//     do not matter: they hold NaN;
//   - that nothing is written past the last row;
//   - for the residual add with the row norm, on both sides of the token count
//     where its kernels change: the residual bits, the norm against fp64, and
//     that the first rows have the same bits at every token count;
//   - for the qkv stage, in blocks of 128 and 256 tokens: K and V equal the
//     plain GEMM put through the separate epilogue kernel, and the first rows
//     of Q have the same bits at every token count.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen3_reranker/hip/kernels.hpp"

namespace k = gufo::models::qwen3_reranker::k;
namespace {

int failures = 0;

void Hip(hipError_t e) {
  if (e != hipSuccess)
    throw std::runtime_error(hipGetErrorString(e));
}

template<typename T>
class Device {
public:
  explicit Device(const std::vector<T>& host) : n_(host.size()) {
    Hip(hipMalloc(reinterpret_cast<void**>(&p_), n_ * sizeof(T)));
    Hip(hipMemcpy(p_, host.data(), n_ * sizeof(T), hipMemcpyHostToDevice));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { (void)hipFree(p_); }
  T* get() const { return p_; }
  std::vector<T> Read() const {
    std::vector<T> out(n_);
    Hip(hipDeviceSynchronize());
    Hip(hipMemcpy(out.data(), p_, n_ * sizeof(T), hipMemcpyDeviceToHost));
    return out;
  }

private:
  T* p_{nullptr};
  std::size_t n_;
};

float FromBf16(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
std::uint32_t Bits(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
std::uint16_t ToBf16(float f) {
  const std::uint32_t u = Bits(f);
  return static_cast<std::uint16_t>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}

constexpr std::uint16_t kNanBf16 = 0x7fc1;
constexpr float kGuard = 12345.5F;

// rows x cols normal values, row pitch ld, `extra` more rows of NaN; the pitch
// padding is NaN too.
std::vector<std::uint16_t> Operand(std::mt19937& rng, int rows, int cols,
                                   int ld, int extra, float scale) {
  std::normal_distribution<float> normal(0.0F, scale);
  std::vector<std::uint16_t> v(static_cast<std::size_t>(rows + extra) * ld,
                               kNanBf16);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      v[static_cast<std::size_t>(r) * ld + c] = ToBf16(normal(rng));
  return v;
}

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

int Padding(int rows) {
  return (k::kRowPad - rows % k::kRowPad) % k::kRowPad;
}

void CheckShape(int n, int kk, int tokens) {
  const std::string name = "n " + std::to_string(n) + " k " +
                           std::to_string(kk) + " tokens " +
                           std::to_string(tokens);
  std::mt19937 rng(static_cast<unsigned>(n * 31 + kk * 7 + tokens));
  const int ld = kk + 64;
  const auto w = Operand(rng, n, kk, ld, 0, 0.05F);
  const auto x = Operand(rng, tokens, kk, ld, Padding(tokens), 1.0F);
  const Device<std::uint16_t> dw(w), dx(x);
  const std::size_t cells = static_cast<std::size_t>(tokens) * n;
  const std::size_t guard = static_cast<std::size_t>(n) * 2;

  const Device<float> dy(std::vector<float>(cells + guard, kGuard));
  k::Gemm(dw.get(), dx.get(), dy.get(), tokens, n, kk, ld, ld, n, nullptr);
  const std::vector<float> y = dy.Read();

  // k roundings of at most u = 2^-24 of the running sum, as a random walk. The
  // worst case bound (k instead of its root) would hide a lost bit or two.
  bool close = true;
  double worst = 0;
  std::vector<float> xf(static_cast<std::size_t>(kk)),
      wf(static_cast<std::size_t>(n) * kk);
  for (int f = 0; f < n; ++f)
    for (int c = 0; c < kk; ++c)
      wf[static_cast<std::size_t>(f) * kk + c] =
          FromBf16(w[static_cast<std::size_t>(f) * ld + c]);
  for (int t = 0; t < tokens; ++t) {
    // Every row near a tile edge, and a sample of the others.
    if (t % 64 > 1 && t % 64 < 62 && t % 7 != 0 && t != tokens - 1)
      continue;
    for (int c = 0; c < kk; ++c)
      xf[static_cast<std::size_t>(c)] =
          FromBf16(x[static_cast<std::size_t>(t) * ld + c]);
    for (int f = 0; f < n; f += (t == tokens - 1 ? 1 : 5)) {
      double sum = 0, mag = 0;
      const float* wr = &wf[static_cast<std::size_t>(f) * kk];
      for (int c = 0; c < kk; ++c) {
        const double p =
            static_cast<double>(xf[static_cast<std::size_t>(c)]) * wr[c];
        sum += p;
        mag += std::fabs(p);
      }
      const double err =
          std::fabs(y[static_cast<std::size_t>(t) * n + f] - sum);
      const double bound =
          std::sqrt(static_cast<double>(kk)) * std::ldexp(1.0, -24) * mag;
      worst = std::fmax(worst, err / bound);
      close = close && err <= bound;  // false for NaN
    }
  }
  Expect(close, name + ": fp64 reference");
  bool clean = true;
  for (std::size_t i = cells; i < y.size(); ++i)
    clean = clean && y[i] == kGuard;
  Expect(clean, name + ": rows after the last token stay untouched");

  // The last and a middle row alone.
  for (const int t : {tokens - 1, tokens / 2}) {
    std::vector<std::uint16_t> one(static_cast<std::size_t>(k::kRowPad) * ld,
                                   kNanBf16);
    std::memcpy(one.data(), &x[static_cast<std::size_t>(t) * ld],
                static_cast<std::size_t>(kk) * 2);
    const Device<std::uint16_t> done(one);
    const Device<float> dalone(std::vector<float>(guard, kGuard));
    k::Gemm(dw.get(), done.get(), dalone.get(), 1, n, kk, ld, ld, n, nullptr);
    Expect(
        std::memcmp(dalone.Read().data(), &y[static_cast<std::size_t>(t) * n],
                    static_cast<std::size_t>(n) * 4) == 0,
        name + ": row " + std::to_string(t) + " alone == batched");
  }

  // The fused epilogues against the plain output.
  std::vector<float> r0(cells + guard, kGuard);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  for (std::size_t i = 0; i < cells; ++i)
    r0[i] = normal(rng);
  const Device<float> dr(r0);
  k::GemmResid(dw.get(), dx.get(), dr.get(), tokens, n, kk, ld, ld, n, nullptr);
  const std::vector<float> r1 = dr.Read();
  bool same = true;
  for (std::size_t i = 0; i < r1.size(); ++i)
    same = same && Bits(r1[i]) == Bits(i < cells ? r0[i] + y[i] : kGuard);
  Expect(same, name + ": residual add");

  const int inter = n / 2;
  const std::size_t half = static_cast<std::size_t>(tokens) * inter;
  const Device<std::uint16_t> dg(
      std::vector<std::uint16_t>(half + guard, 0x1234));
  k::GemmGateUpSilu(dw.get(), dx.get(), dg.get(), tokens, inter, kk, ld, ld,
                    inter, nullptr);
  const std::vector<std::uint16_t> g = dg.Read();
  bool silu = true;
  for (int t = 0; t < tokens; ++t)
    for (int f = 0; f < inter; ++f) {
      const std::size_t row = static_cast<std::size_t>(t) * n;
      const double gate = y[row + f];
      const double want = gate / (1.0 + std::exp(-gate)) * y[row + inter + f];
      const double got = FromBf16(g[static_cast<std::size_t>(t) * inter + f]);
      silu = silu && std::fabs(got - want) <=
                         std::fabs(want) * (1.0 / 256 + 1e-5) + 1e-30;
    }
  for (std::size_t i = half; i < g.size(); ++i)
    silu = silu && g[i] == 0x1234;
  Expect(silu, name + ": SiLU product");
  // Up to 256 tokens another kernel runs: a row alone has the same bits.
  for (const int t : {tokens - 1, tokens / 2}) {
    std::vector<std::uint16_t> one(static_cast<std::size_t>(k::kRowPad) * ld,
                                   kNanBf16);
    std::memcpy(one.data(), &x[static_cast<std::size_t>(t) * ld],
                static_cast<std::size_t>(kk) * 2);
    const Device<std::uint16_t> done(one);
    const Device<std::uint16_t> dalone(
        std::vector<std::uint16_t>(guard, 0x1234));
    k::GemmGateUpSilu(dw.get(), done.get(), dalone.get(), 1, inter, kk, ld, ld,
                      inter, nullptr);
    Expect(std::memcmp(dalone.Read().data(),
                       &g[static_cast<std::size_t>(t) * inter],
                       static_cast<std::size_t>(inter) * 2) == 0,
           name + ": SiLU row " + std::to_string(t) + " alone == batched");
  }
  std::printf("%-28s worst error %.3f of the bound\n", name.c_str(), worst);
}

// The stage behind the O and down projections. Rows are drawn in order, so the
// batches of one K share their first rows; `first` keeps those of the first
// call.
struct NormRows {
  std::vector<float> resid;
  std::vector<std::uint16_t> norm;
};
void CheckResidNorm(int kk, int tokens, NormRows& first) {
  constexpr int kN = 1024, kLdN = kN + 64;
  constexpr float kEps = 1e-6F;
  const std::string name = "residual norm k " + std::to_string(kk) +
                           " tokens " + std::to_string(tokens);
  std::mt19937 rng_w(static_cast<unsigned>(kk)), rng_x(7), rng_r(8), rng_n(9);
  const int ld = kk + 64;
  const Device<std::uint16_t> dw(Operand(rng_w, kN, kk, ld, 0, 0.05F));
  const Device<std::uint16_t> dx(
      Operand(rng_x, tokens, kk, ld, Padding(tokens), 1.0F));
  const std::vector<std::uint16_t> nw = Operand(rng_n, 1, kN, kN, 0, 2.0F);
  const Device<std::uint16_t> dn(nw);
  const std::size_t rows = static_cast<std::size_t>(tokens);
  std::vector<float> r0((rows + 1) * k::kLdR, kGuard);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  for (std::size_t t = 0; t < rows; ++t)
    for (int f = 0; f < kN; ++f)
      r0[t * k::kLdR + f] = normal(rng_r);
  const Device<float> dr(r0);
  const Device<float> dy(std::vector<float>(rows * kN));
  k::Gemm(dw.get(), dx.get(), dy.get(), tokens, kN, kk, ld, ld, kN, nullptr);
  const Device<int> dc(std::vector<int>(rows / 256 + 2, 0));
  const Device<std::uint16_t> dout(
      std::vector<std::uint16_t>((rows + 1) * kLdN, 0x1234));
  k::GemmResidNorm(dw.get(), dx.get(), dr.get(), tokens, kN, kk, ld, ld,
                   k::kLdR, dc.get(), dn.get(), dout.get(), kLdN, kEps,
                   nullptr);
  const std::vector<float> y = dy.Read(), r1 = dr.Read();
  const std::vector<std::uint16_t> out = dout.Read();
  bool resid = true, norm = true, clean = true;
  for (std::size_t t = 0; t <= rows; ++t) {
    double sum = 0;
    for (int f = 0; f < kN; ++f)
      sum += static_cast<double>(r1[t * k::kLdR + f]) * r1[t * k::kLdR + f];
    const double inv = 1.0 / std::sqrt(sum / kN + kEps);
    for (int f = 0; f < k::kLdR; ++f) {
      const std::size_t i = t * k::kLdR + f;
      const bool cell = t < rows && f < kN;
      resid =
          resid && Bits(r1[i]) == Bits(cell ? r0[i] + y[t * kN + f] : r0[i]);
    }
    for (int f = 0; f < kLdN; ++f) {
      const std::uint16_t got = out[t * kLdN + f];
      if (t == rows || f >= kN) {
        clean = clean && got == 0x1234;
        continue;
      }
      const double want =
          r1[t * k::kLdR + f] * inv * FromBf16(nw[static_cast<std::size_t>(f)]);
      norm = norm && std::fabs(FromBf16(got) - want) <=
                         std::fabs(want) * (1.0 / 256 + 1e-5) + 1e-30;
    }
  }
  Expect(resid, name + ": residual add");
  Expect(norm, name + ": norm");
  Expect(clean, name + ": nothing written outside the rows");
  for (const int c : dc.Read())
    Expect(c == 0, name + ": arrival counters left zero");

  if (first.resid.empty()) {
    first.resid.assign(r1.begin(), r1.begin() + tokens * k::kLdR);
    first.norm.assign(out.begin(), out.begin() + tokens * kLdN);
  }
  Expect(
      std::memcmp(first.resid.data(), r1.data(), first.resid.size() * 4) == 0 &&
          std::memcmp(first.norm.data(), out.data(), first.norm.size() * 2) ==
              0,
      name + ": first rows as in the smallest batch");
}

// The qkv stage on one sequence of `tokens` rows. `first` keeps the Q rows of
// the first call.
void CheckQkv(int tokens, std::vector<std::uint16_t>& first) {
  constexpr int kK = 1024, kLd = kK + 64, kHeads = 16;
  constexpr float kEps = 1e-6F;
  const std::string name = "qkv tokens " + std::to_string(tokens);
  std::mt19937 rng_w(1), rng_x(2), rng_n(3);
  const Device<std::uint16_t> dw(Operand(rng_w, 4096, kK, kLd, 0, 0.05F));
  const Device<std::uint16_t> dx(
      Operand(rng_x, tokens, kK, kLd, Padding(tokens), 1.0F));
  const Device<std::uint16_t> dn(
      Operand(rng_n, 1, k::kHeadDim, k::kHeadDim, 0, 2.0F));
  std::vector<float> inv(k::kHeadDim / 2);
  for (std::size_t i = 0; i < inv.size(); ++i)
    inv[i] = std::pow(1e6F, -static_cast<float>(i) / 64.0F);
  const Device<float> di(inv);
  std::vector<std::int32_t> pos(static_cast<std::size_t>(tokens));
  std::iota(pos.begin(), pos.end(), 0);
  const Device<std::int32_t> dp(pos);
  const k::AttnPlan plan = k::BuildAttnPlan({{0, tokens, 0, 0, 0}}, tokens);
  const Device<std::int32_t> off(plan.row_slot_off), slots(plan.row_slots),
      qrs(plan.q_row_slot);
  const std::vector<std::uint16_t> kv0(std::size_t{plan.nkt} * 8 * 8 * 256, 0);
  const Device<std::uint16_t> kf(kv0), vf(kv0), kf2(kv0), vf2(kv0);
  const Device<std::uint16_t> qf(std::vector<std::uint16_t>(
      std::size_t{plan.ntiles} * kHeads * 8 * 256, 0));
  k::GemmQkvPrep(dw.get(), dx.get(), tokens, kLd, kLd, dp.get(), dn.get(),
                 dn.get(), di.get(), kEps, off.get(), slots.get(), kf.get(),
                 vf.get(), plan.nkt, qf.get(), qrs.get(), nullptr);
  const Device<float> dy(
      std::vector<float>(static_cast<std::size_t>(tokens) * 2048));
  k::Gemm(dw.get() + std::size_t{2048} * kLd, dx.get(), dy.get(), tokens, 2048,
          kK, kLd, kLd, 2048, nullptr);
  k::KvPrepFrag(dy.get(), 2048, dp.get(), dn.get(), di.get(), off.get(),
                slots.get(), kf2.get(), vf2.get(), plan.nkt, tokens, kEps,
                nullptr);
  Expect(kf.Read() == kf2.Read(), name + ": K");
  Expect(vf.Read() == vf2.Read(), name + ": V");

  // Q back in rows: tile fragments of 16 queries x 16 dimensions.
  const std::vector<std::uint16_t> frag = qf.Read();
  std::vector<std::uint16_t> q;
  for (const std::int32_t slot : plan.q_row_slot)
    for (int d = 0; d < kHeads * k::kHeadDim; ++d)
      q.push_back(frag[(static_cast<std::size_t>(slot / 16) * kHeads * 8 +
                        static_cast<std::size_t>(d / 16)) *
                           256 +
                       static_cast<std::size_t>(slot % 16 * 16 + d % 16)]);
  if (first.empty())
    first = q;
  Expect(std::equal(first.begin(), first.end(), q.begin()),
         name + ": first Q rows as in the smallest batch");
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("no HIP device\n");
    return 77;
  }
  // 385 tokens: gate/up in its full blocks, on every GPU.
  for (const int tokens : {1, 15, 63, 64, 65, 255, 257, 385, 1025})
    CheckShape(1024, 1024, tokens);
  for (const int tokens : {1, 130, 300})
    CheckShape(1024, 2048, tokens);
  for (const int tokens : {17, 256, 321})
    CheckShape(1024, 3072, tokens);
  for (const int tokens : {1, 33, 200})  // k % 64 != 0: the K-stage-32 kernel
    CheckShape(256, 1056, tokens);
  for (const int kk : {2048, 3072}) {
    NormRows first;  // 1,280 tokens: the last short batch on 20 WGPs
    for (const int tokens : {70, 257, 600, 1280, 1281, 1700})
      CheckResidNorm(kk, tokens, first);
  }
  std::vector<std::uint16_t> first_q;
  for (const int tokens : {70, 200, 300, 1300})
    CheckQkv(tokens, first_q);
  std::printf(
      failures == 0 ? "all GEMM checks passed\n" : "%d GEMM checks FAILED\n",
      failures);
  return failures == 0 ? 0 : 1;
}
