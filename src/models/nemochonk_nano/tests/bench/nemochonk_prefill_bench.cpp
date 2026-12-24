// Prefill WMMA GEMMs: row invariance, accuracy against the F32 decode
// kernels, and speed (random weights; never loads the model).
//
//   nemochonk_nano_prefill_bench [--check-only | --bench-only] [--quick]
//                                [--packed]
//                                [--dense | --moe | --attn]
//                                [--route FILE]... [--sustain]
//
// Invariance: the outputs of 2048 tokens computed in batches of 1, 7, 64,
// 333, 512 and 2048 rows (the head: 64 tokens) must be byte-identical (dense,
// MoE up, MoE down + combine; both activation precisions). Accuracy: max abs /
// relative error against GemvQ8, MoeUp and MoeDown. Speed: rotated weight
// copies beyond the 32 MiB MALL; TFLOP/s counts 2 n k rows; dense
// activations at hipk::ActStride (--packed: stride k).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_prefill.hpp"

namespace hipk = gufo::models::nemochonk::hipk;

namespace {
// --route <file>: int32 [4096][10] ids of recorded routing for the MoE
// timings.
std::vector<std::string> g_routes;
// --sustain: time the routes at the clock the device holds under load.
bool g_sustain = false;
}  // namespace

namespace {

constexpr int kExperts = 512, kUsed = 10, kLatent = 768, kFf = 4096;
constexpr int kTokens = 2048;  // dense rows (several MALL panels)

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP %s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}
#define HIPC(x) Check((x), #x)

struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
  std::uint64_t Next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  float Uniform() { return (Next() >> 40) * (1.0f / 16777216.0f); }
  float Normal() {
    const float u1 = std::max(Uniform(), 1e-7f), u2 = Uniform();
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
  }
};

std::uint16_t HalfBits(float f) {
  const __half h = __float2half(f);
  std::uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

template<typename T>
T* DevAlloc(std::size_t n) {
  T* p = nullptr;
  HIPC(hipMalloc(&p, n * sizeof(T)));
  return p;
}

template<typename T>
std::vector<T> Down(const T* d, std::size_t n) {
  std::vector<T> h(n);
  HIPC(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return h;
}

template<typename T>
void Up(T* d, const std::vector<T>& h) {
  HIPC(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
}

struct DevQ8 {
  hipk::Q8Matrix m;
  std::int8_t* qs{nullptr};
  __half* d{nullptr};
};

/// Random Q8_0 matrix: int8 in [-127, 127], scales ~ 1 / (40 sqrt(k)) so
/// W x of N(0, 1) inputs is O(1).
DevQ8 MakeQ8(int n, int k, std::uint64_t seed) {
  DevQ8 q;
  const int ldq = hipk::Q8RowStride(k);
  q.qs = DevAlloc<std::int8_t>(static_cast<std::size_t>(n) * ldq);
  q.d = DevAlloc<__half>(static_cast<std::size_t>(n) * (k / 32));
  Rng r(seed);
  const std::size_t chunk_rows = std::max(1, (64 << 20) / ldq);
  std::vector<std::int8_t> hq;
  for (std::size_t r0 = 0; r0 < static_cast<std::size_t>(n); r0 += chunk_rows) {
    const std::size_t nr = std::min<std::size_t>(chunk_rows, n - r0);
    hq.resize(nr * ldq);
    for (std::size_t i = 0; i < hq.size(); i += 8) {
      const std::uint64_t v = r.Next();
      for (int b = 0; b < 8 && i + b < hq.size(); ++b) {
        const int x = static_cast<int>((v >> (8 * b)) & 0xFF) - 128;
        hq[i + b] = static_cast<std::int8_t>(x == -128 ? 0 : x);
      }
    }
    HIPC(hipMemcpy(q.qs + r0 * ldq, hq.data(), hq.size(),
                   hipMemcpyHostToDevice));
  }
  std::vector<std::uint16_t> hd(static_cast<std::size_t>(n) * (k / 32));
  const float base = 1.0f / (40.0f * std::sqrt(static_cast<float>(k)));
  for (auto& d : hd)
    d = HalfBits(base * (0.5f + r.Uniform()));
  HIPC(hipMemcpy(q.d, hd.data(), hd.size() * 2, hipMemcpyHostToDevice));
  q.m = {q.qs, q.d, n, k, ldq};
  return q;
}

struct DevQ6 {
  hipk::Q6Matrix m{};
  std::uint8_t* ql{nullptr};
  std::uint8_t* qh{nullptr};
  std::int8_t* scales{nullptr};
  __half* d{nullptr};
};

DevQ6 MakeQ6(int n, int k, std::uint64_t seed) {
  DevQ6 q;
  const int ld_ql = hipk::Q6RowStride(k);
  const std::size_t ql_sz = static_cast<std::size_t>(n) * ld_ql;
  const std::size_t qh_sz = static_cast<std::size_t>(n) * hipk::Q6QhStride(k);
  const std::size_t sc_sz = static_cast<std::size_t>(n) * hipk::Q6ScStride(k);
  const std::size_t d_sz = static_cast<std::size_t>(n) * (k / 256);
  q.ql = DevAlloc<std::uint8_t>(ql_sz);
  q.qh = DevAlloc<std::uint8_t>(qh_sz);
  q.scales = DevAlloc<std::int8_t>(sc_sz);
  q.d = DevAlloc<__half>(d_sz);
  Rng r(seed);
  auto fill_bytes = [&](std::uint8_t* dst, std::size_t sz) {
    const std::size_t chunk = std::size_t{64} << 20;
    std::vector<std::uint8_t> h;
    for (std::size_t o = 0; o < sz; o += chunk) {
      const std::size_t nb = std::min(chunk, sz - o);
      h.resize(nb);
      for (std::size_t i = 0; i < nb; i += 8) {
        const std::uint64_t v = r.Next();
        for (int b = 0; b < 8 && i + b < nb; ++b)
          h[i + b] = static_cast<std::uint8_t>(v >> (8 * b));
      }
      HIPC(hipMemcpy(dst + o, h.data(), nb, hipMemcpyHostToDevice));
    }
  };
  fill_bytes(q.ql, ql_sz);
  fill_bytes(q.qh, qh_sz);
  fill_bytes(reinterpret_cast<std::uint8_t*>(q.scales), sc_sz);
  std::vector<std::uint16_t> hd(d_sz);
  const float base = 1.0f / (40.0f * 64.0f * std::sqrt(static_cast<float>(k)));
  for (auto& d : hd)
    d = HalfBits(base * (0.5f + r.Uniform()));
  HIPC(hipMemcpy(q.d, hd.data(), d_sz * 2, hipMemcpyHostToDevice));
  q.m = {q.ql, q.qh, q.scales, q.d, n, k, ld_ql, false};
  q.m.fold_ok = hipk::Q6ScaleFoldExact(nullptr, q.m);
  if (!q.m.fold_ok) {
    std::fprintf(stderr, "MakeQ6(%d, %d): expected fold_ok=true\n", n, k);
    std::exit(1);
  }
  return q;
}

void FreeQ6(DevQ6& q) {
  (void)hipFree(q.ql);
  (void)hipFree(q.qh);
  (void)hipFree(q.scales);
  (void)hipFree(q.d);
}

void FreeQ8(DevQ8& q) {
  (void)hipFree(q.qs);
  (void)hipFree(q.d);
}

struct DevFp4 {
  hipk::Mxfp4Experts m;
  std::uint8_t* qs{nullptr};
  std::uint8_t* e{nullptr};
};

/// Random MXFP4 experts; exponents around 2^-6 / sqrt(k / 768) (E8M0 e
/// gives 2^(e - 128)).
DevFp4 MakeFp4(int n, int k, int ebase, std::uint64_t seed) {
  DevFp4 f;
  const std::size_t blocks = hipk::Mxfp4Blocks(kExperts, n, k / 32);
  f.qs = DevAlloc<std::uint8_t>(blocks * 16);
  f.e = DevAlloc<std::uint8_t>(blocks);
  Rng r(seed);
  std::vector<std::uint8_t> h;
  const std::size_t chunk = std::size_t{64} << 20;
  for (std::size_t o = 0; o < blocks * 16; o += chunk) {
    const std::size_t nb = std::min(chunk, blocks * 16 - o);
    h.resize(nb);
    for (std::size_t i = 0; i < nb; i += 8) {
      std::uint64_t v = r.Next();
      // As repacked: no -0 nibbles.
      constexpr std::uint64_t k7 = 0x7777777777777777ull;
      v &= (((v & k7) + k7) & ~k7) | k7;
      for (int b = 0; b < 8 && i + b < nb; ++b)
        h[i + b] = static_cast<std::uint8_t>(v >> (8 * b));
    }
    HIPC(hipMemcpy(f.qs + o, h.data(), nb, hipMemcpyHostToDevice));
  }
  h.resize(blocks);
  for (auto& e : h)
    e = static_cast<std::uint8_t>(ebase + static_cast<int>(r.Next() % 4));
  HIPC(hipMemcpy(f.e, h.data(), blocks, hipMemcpyHostToDevice));
  // Down experts are paired (random bytes: any order is a valid layout).
  f.m = {.qs = f.qs, .e = f.e, .n = n, .k = k, .pairs = k == kFf};
  return f;
}

void FreeFp4(DevFp4& f) {
  (void)hipFree(f.qs);
  (void)hipFree(f.e);
}

enum class Dist { kNormal, kRelu2 };

std::vector<float> Activations(int rows, int k, Dist dist, std::uint64_t seed) {
  Rng r(seed);
  std::vector<float> x(static_cast<std::size_t>(rows) * k);
  for (auto& v : x) {
    if (dist == Dist::kNormal) {
      v = r.Normal();
    } else {
      // relu2 outputs: ~70% zeros, the rest relu(16 tanh(z/16))^2 of a wide
      // pre-activation, up to 256.
      const float z = 4.0f * r.Normal();
      const float a = std::max(0.0f, 16.0f * std::tanh(z / 16.0f));
      v = r.Uniform() < 0.4f ? a * a : 0.0f;
    }
  }
  return x;
}

struct ErrStat {
  double max_abs{0}, max_rel{0}, ref_max{0}, rms_rel{0};
};

/// max |a - b|, and max |a - b| / max(|b|, 1e-3 * max|b|).
ErrStat Compare(const std::vector<float>& a, const std::vector<float>& b) {
  ErrStat s;
  for (float v : b)
    s.ref_max = std::max(s.ref_max, static_cast<double>(std::fabs(v)));
  const double floor = std::max(1e-30, 1e-3 * s.ref_max);
  double se = 0, sr = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = std::fabs(static_cast<double>(a[i]) - b[i]);
    se += d * d;
    sr += static_cast<double>(b[i]) * b[i];
    if (!(d <= 1e30)) {  // NaN / inf
      s.max_abs = s.max_rel = INFINITY;
      return s;
    }
    s.max_abs = std::max(s.max_abs, d);
    s.max_rel =
        std::max(s.max_rel, d / std::max<double>(std::fabs(b[i]), floor));
  }
  s.rms_rel = std::sqrt(se / std::max(sr, 1e-300));
  return s;
}

bool Same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

const int kBatches[] = {1, 7, 64, 333, 512, 2048, 4096};
// MoE calls take up to kMoePassTokens tokens in one grouping pass.
constexpr int kMoeTokens = hipk::kMoePassTokens;
const int kMoeBatches[] = {1, 7, 64, 333, 512, 2048, 4096};
const hipk::ActPrecision kModes[] = {hipk::ActPrecision::kF16,
                                     hipk::ActPrecision::kF16x2};
// The MoE GEMMs also have the scale-folding mode; F16x2 does not read
// paired down experts.
const hipk::ActPrecision kMoeModes[] = {hipk::ActPrecision::kF16,
                                        hipk::ActPrecision::kF16Fold};
const char* ModeName(hipk::ActPrecision p) {
  return p == hipk::ActPrecision::kF16     ? "f16"
         : p == hipk::ActPrecision::kF16x2 ? "f16x2"
                                           : "fold";
}

struct Shape {
  const char* name;
  int n, k;
  Dist in;
};

const Shape kShapes[] = {
    {"gdp_proj", 18528, 3072, Dist::kNormal},
    {"gdp_out", 3072, 1536, Dist::kNormal},
    {"mqa_proj", 4736, 3072, Dist::kNormal},
    {"mqa_out", 3072, 4096, Dist::kNormal},
    {"dense_up", 12288, 3072, Dist::kNormal},
    {"dense_down", 3072, 12288, Dist::kRelu2},
    {"up_shexp", 4096, 3072, Dist::kNormal},
    {"down_shexp", 3072, 4096, Dist::kRelu2},
    {"latent_down", 768, 3072, Dist::kNormal},
    {"latent_up", 3072, 768, Dist::kNormal},
    {"idx_q_b", 512, 3072, Dist::kNormal},
    {"eh_proj", 3072, 6144, Dist::kNormal},
    {"head", 262144, 3072, Dist::kNormal},
};

int failures = 0;

// ---- dense -----------------------------------------------------------------

void CheckDense(const Shape& sh) {
  // The head is checked on 64 tokens (its outputs are 1 GiB at 512), the
  // rest on one 4096-row pass.
  const int tokens = sh.n > 100000 ? 64 : 2 * kTokens;
  DevQ8 w = MakeQ8(sh.n, sh.k, 1000 + sh.n + sh.k);
  const std::vector<float> hx = Activations(tokens, sh.k, sh.in, sh.n);
  float* x = DevAlloc<float>(hx.size());
  Up(x, hx);
  const std::size_t ny = static_cast<std::size_t>(tokens) * sh.n;
  float* y = DevAlloc<float>(ny);
  float* yr = DevAlloc<float>(ny);
  hipk::GemvQ8(nullptr, w.m, x, sh.k, yr, sh.n, tokens, hipk::Epilogue::kStore);
  const std::vector<float> ref = Down(yr, ny);
  for (hipk::ActPrecision p : kModes) {
    HIPC(hipMemset(y, 0xFF, ny * sizeof(float)));
    hipk::GemmQ8(nullptr, w.m, x, sh.k, y, sh.n, tokens, hipk::Epilogue::kStore,
                 p);
    const std::vector<float> full = Down(y, ny);
    const ErrStat e = Compare(full, ref);
    bool inv = true;
    std::string which;
    for (int b : kBatches) {
      if (b > tokens)
        continue;
      HIPC(hipMemset(y, 0xFF, ny * sizeof(float)));
      for (int t0 = 0; t0 < tokens; t0 += b)
        hipk::GemmQ8(nullptr, w.m, x + static_cast<std::size_t>(t0) * sh.k,
                     sh.k, y + static_cast<std::size_t>(t0) * sh.n, sh.n,
                     std::min(b, tokens - t0), hipk::Epilogue::kStore, p);
      if (!Same(Down(y, ny), full)) {
        inv = false;
        which += " " + std::to_string(b);
      }
    }
    if (!inv)
      ++failures;
    std::printf(
        "check %-11s %-5s invariance %s%s  |ref|max %.3g  abs %.3g  rel "
        "%.3g  rms %.3g\n",
        sh.name, ModeName(p), inv ? "PASS" : "FAIL batches", which.c_str(),
        e.ref_max, e.max_abs, e.max_rel, e.rms_rel);
  }
  (void)hipFree(x);
  (void)hipFree(y);
  (void)hipFree(yr);
  FreeQ8(w);
}

/// The scales by chunk (Q8Matrix::dc) give the bytes the scales by row give:
/// the whole matrix, and its rows from n / 3 on.
void CheckChunkedScales(const Shape& sh) {
  const int tokens = 333;
  DevQ8 w = MakeQ8(sh.n, sh.k, 2000 + sh.n + sh.k);
  const std::vector<float> hx = Activations(tokens, sh.k, sh.in, sh.n);
  float* x = DevAlloc<float>(hx.size());
  Up(x, hx);
  const std::size_t ny = static_cast<std::size_t>(tokens) * sh.n;
  float* y = DevAlloc<float>(ny);
  __half* dc = DevAlloc<__half>(static_cast<std::size_t>(sh.n) * (sh.k / 32));
  hipk::ChunkQ8Scales(nullptr, w.m, dc);
  hipk::Q8Matrix chunked = w.m;
  chunked.d = nullptr;
  chunked.dc = dc;
  chunked.dc_rows = sh.n;
  const auto run = [&](const hipk::Q8Matrix& m, int row0) {
    HIPC(hipMemset(y, 0xFF, ny * sizeof(float)));
    hipk::GemmQ8(nullptr, m, x, sh.k, y + row0, sh.n, tokens,
                 hipk::Epilogue::kStore, hipk::ActPrecision::kF16);
    return Down(y, ny);
  };
  const int row0 = sh.n / 3;
  const bool whole = Same(run(chunked, 0), run(w.m, 0));
  const bool view = Same(run(hipk::Q8Rows(chunked, row0, sh.n - row0), row0),
                         run(hipk::Q8Rows(w.m, row0, sh.n - row0), row0));
  failures += !whole + !view;
  std::printf("check %-11s scales by chunk: whole %s, rows %d.. %s\n", sh.name,
              whole ? "PASS" : "FAIL", row0, view ? "PASS" : "FAIL");
  (void)hipFree(x);
  (void)hipFree(y);
  (void)hipFree(dc);
  FreeQ8(w);
}

/// kAdd and kRelu2 epilogues against GemvQ8's, on one shape, invariance too.
void CheckEpilogues() {
  const int n = 4096, k = 3072, tokens = 2 * kTokens;
  DevQ8 w = MakeQ8(n, k, 77);
  const std::vector<float> hx = Activations(tokens, k, Dist::kNormal, 78);
  float* x = DevAlloc<float>(hx.size());
  Up(x, hx);
  const std::size_t ny = static_cast<std::size_t>(tokens) * n;
  std::vector<float> base(ny);
  Rng r(79);
  for (auto& v : base)
    v = r.Normal();
  float* y = DevAlloc<float>(ny);
  for (hipk::Epilogue ep : {hipk::Epilogue::kAdd, hipk::Epilogue::kRelu2}) {
    Up(y, base);
    hipk::GemvQ8(nullptr, w.m, x, k, y, n, tokens, ep);
    const std::vector<float> ref = Down(y, ny);
    for (hipk::ActPrecision p : kModes) {
      Up(y, base);
      hipk::GemmQ8(nullptr, w.m, x, k, y, n, tokens, ep, p);
      const std::vector<float> full = Down(y, ny);
      bool inv = true;
      for (int b : kBatches) {
        Up(y, base);
        for (int t0 = 0; t0 < tokens; t0 += b)
          hipk::GemmQ8(nullptr, w.m, x + static_cast<std::size_t>(t0) * k, k,
                       y + static_cast<std::size_t>(t0) * n, n,
                       std::min(b, tokens - t0), ep, p);
        inv = inv && Same(Down(y, ny), full);
      }
      if (!inv)
        ++failures;
      const ErrStat e = Compare(full, ref);
      std::printf(
          "check %-11s %-5s invariance %s  abs %.3g  rel %.3g  rms %.3g\n",
          ep == hipk::Epilogue::kAdd ? "ep_add" : "ep_relu2", ModeName(p),
          inv ? "PASS" : "FAIL", e.max_abs, e.max_rel, e.rms_rel);
    }
  }
  (void)hipFree(x);
  (void)hipFree(y);
  FreeQ8(w);
}

// ---- MoE -------------------------------------------------------------------

/// Top-10 distinct experts per token; skewed: experts drawn with weight
/// 1 / (rank + 1) over a fixed permutation (a few hot experts).
std::vector<std::int32_t> Routing(int tokens, bool skewed, std::uint64_t seed) {
  Rng r(seed);
  std::vector<int> perm(kExperts);
  std::iota(perm.begin(), perm.end(), 0);
  for (int i = kExperts - 1; i > 0; --i)
    std::swap(perm[i], perm[r.Next() % (i + 1)]);
  std::vector<double> cdf(kExperts);
  double acc = 0;
  for (int i = 0; i < kExperts; ++i)
    cdf[i] = acc += skewed ? 1.0 / (i + 1) : 1.0;
  std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) * kUsed);
  for (int t = 0; t < tokens; ++t) {
    std::vector<bool> used(kExperts, false);
    for (int s = 0; s < kUsed;) {
      const double u = r.Uniform() * acc;
      const int i = static_cast<int>(
          std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
      const int e = perm[std::min(i, kExperts - 1)];
      if (used[e])
        continue;
      used[e] = true;
      ids[t * kUsed + s++] = e;
    }
  }
  return ids;
}

std::vector<float> RouteWeights(int tokens, std::uint64_t seed) {
  Rng r(seed);
  std::vector<float> w(static_cast<std::size_t>(tokens) * kUsed);
  for (int t = 0; t < tokens; ++t) {
    float s = 0;
    for (int j = 0; j < kUsed; ++j)
      s += w[t * kUsed + j] = 0.05f + r.Uniform();
    for (int j = 0; j < kUsed; ++j)
      w[t * kUsed + j] *= 2.5f / s;
  }
  return w;
}

struct MoeBufs {
  float *lat, *h, *hr, *hb, *ys, *ysr, *out, *outr, *wts;
  std::int32_t* ids;
  void* scratch;
};

float HalfToFloat(std::uint16_t h) {
  const std::uint32_t sign = (h & 0x8000u) << 16;
  std::uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, bits;
  if (e == 0) {
    float f = std::ldexp(static_cast<float>(m), -24);
    return sign ? -f : f;
  }
  bits = e == 31 ? sign | 0x7F800000u | (m << 13)
                 : sign | ((e + 112u) << 23) | (m << 13);
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

/// F16 inputs give the bytes the same values give as F32: another load loop in
/// the kernel, the same arithmetic. 333 tokens: whole and partial blocks.
void CheckHalfInputs(const Shape& sh) {
  const int tokens = 333;
  DevQ8 w = MakeQ8(sh.n, sh.k, 3000 + sh.n + sh.k);
  std::vector<float> hx = Activations(tokens, sh.k, sh.in, sh.n);
  std::vector<std::uint16_t> hh(hx.size());
  for (std::size_t i = 0; i < hx.size(); ++i) {
    hh[i] = HalfBits(hx[i]);
    hx[i] = HalfToFloat(hh[i]);
  }
  float* x = DevAlloc<float>(hx.size());
  auto* x16 = DevAlloc<std::uint16_t>(hh.size());
  Up(x, hx);
  Up(x16, hh);
  const std::size_t ny = static_cast<std::size_t>(tokens) * sh.n;
  float* y = DevAlloc<float>(ny);
  HIPC(hipMemset(y, 0xFF, ny * sizeof(float)));
  hipk::GemmQ8(nullptr, w.m, x, sh.k, y, sh.n, tokens, hipk::Epilogue::kStore,
               hipk::ActPrecision::kF16);
  const std::vector<float> ref = Down(y, ny);
  HIPC(hipMemset(y, 0xFF, ny * sizeof(float)));
  hipk::GemmQ8(nullptr, w.m, reinterpret_cast<const _Float16*>(x16), sh.k, y,
               sh.n, tokens, hipk::Epilogue::kStore);
  const bool same = Same(Down(y, ny), ref);
  failures += !same;
  std::printf("check %-11s F16 inputs: %s\n", sh.name, same ? "PASS" : "FAIL");
  (void)hipFree(x);
  (void)hipFree(x16);
  (void)hipFree(y);
  FreeQ8(w);
}

// In kF16 mode h is F16 in bucket order per call: row i of the call's region
// holds the pair at bucket position i (pairs stably sorted by expert).
std::vector<int> BucketOrder(const std::vector<std::int32_t>& ids, int t0,
                             int n) {
  std::vector<int> order(static_cast<std::size_t>(n) * kUsed);
  std::iota(order.begin(), order.end(), 0);
  const std::int32_t* e = ids.data() + static_cast<std::size_t>(t0) * kUsed;
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) { return e[a] < e[b]; });
  return order;
}

/// The up output of calls of `bt` tokens in token order, as F32.
std::vector<float> HTokenOrder(const float* dh,
                               const std::vector<std::int32_t>& ids, int tokens,
                               int bt, hipk::ActPrecision p) {
  const std::size_t nh = static_cast<std::size_t>(tokens) * kUsed * kFf;
  if (p == hipk::ActPrecision::kF16x2)
    return Down(dh, nh);
  std::vector<std::uint16_t> raw(2 * nh);
  HIPC(hipMemcpy(raw.data(), dh, nh * 4, hipMemcpyDeviceToHost));
  std::vector<float> h(nh);
  for (int t0 = 0; t0 < tokens; t0 += bt) {
    const int n = std::min(bt, tokens - t0);
    const std::vector<int> order = BucketOrder(ids, t0, n);
    const std::size_t base = 2 * static_cast<std::size_t>(t0) * kUsed * kFf;
    const std::size_t pair0 = static_cast<std::size_t>(t0) * kUsed;
    for (std::size_t i = 0; i < order.size(); ++i)
      for (int c = 0; c < kFf; ++c)
        h[(pair0 + order[i]) * kFf + c] = HalfToFloat(raw[base + i * kFf + c]);
  }
  return h;
}

/// A token-order F32 h (the decode one) in the down input layout of calls of
/// `bt` tokens.
void HInput(float* dst, const std::vector<float>& h,
            const std::vector<std::int32_t>& ids, int tokens, int bt,
            hipk::ActPrecision p) {
  if (p == hipk::ActPrecision::kF16x2) {
    Up(dst, h);
    return;
  }
  const std::size_t nh = static_cast<std::size_t>(tokens) * kUsed * kFf;
  std::vector<std::uint16_t> raw(2 * nh, 0);
  for (int t0 = 0; t0 < tokens; t0 += bt) {
    const int n = std::min(bt, tokens - t0);
    const std::vector<int> order = BucketOrder(ids, t0, n);
    const std::size_t base = 2 * static_cast<std::size_t>(t0) * kUsed * kFf;
    const std::size_t pair0 = static_cast<std::size_t>(t0) * kUsed;
    for (std::size_t i = 0; i < order.size(); ++i)
      for (int c = 0; c < kFf; ++c)
        raw[base + i * kFf + c] = HalfBits(h[(pair0 + order[i]) * kFf + c]);
  }
  HIPC(hipMemcpy(dst, raw.data(), nh * 4, hipMemcpyHostToDevice));
}

/// Rows of one decode MoE call: the decode GEMVs group a pass's rows by
/// expert with a per-block scan of its ids (quadratic in the rows), so the
/// reference runs passes of the most rows a decode step has. Each row's
/// result does not depend on the pass it is in (batched == serial).
constexpr int kDecodeRows = 8;

/// The decode up GEMV into b.hr, the down GEMV into b.ysr and its fused
/// combine and norm into b.outr.
void DecodeMoe(const DevFp4& up, const DevFp4& down, MoeBufs& b, int tokens) {
  static float* ones = [] {
    float* d = DevAlloc<float>(kLatent);
    Up(d, std::vector<float>(kLatent, 1.0f));
    return d;
  }();
  for (int t0 = 0; t0 < tokens; t0 += kDecodeRows) {
    const int n = std::min(kDecodeRows, tokens - t0);
    const std::size_t e0 = static_cast<std::size_t>(t0) * kUsed;
    hipk::MoeUp(nullptr, up.m, b.lat + static_cast<std::size_t>(t0) * kLatent,
                b.ids + e0, b.hr + e0 * kFf, n);
    hipk::MoeDown(nullptr, down.m, b.hr + e0 * kFf, b.ids + e0, b.wts + e0,
                  b.ysr + e0 * kLatent, ones,
                  b.outr + static_cast<std::size_t>(t0) * kLatent, kLatent,
                  1e-5f, n);
  }
}

void CheckMoe(const DevFp4& up, const DevFp4& down, MoeBufs& b, bool skewed) {
  const int tokens = kMoeTokens;
  const std::vector<std::int32_t> ids = Routing(tokens, skewed, 5);
  Up(b.ids, ids);
  Up(b.wts, RouteWeights(tokens, 6));
  Up(b.lat, Activations(tokens, kLatent, Dist::kNormal, 7));
  const std::size_t nh = static_cast<std::size_t>(tokens) * kUsed * kFf;
  const std::size_t no = static_cast<std::size_t>(tokens) * kLatent;
  DecodeMoe(up, down, b, tokens);
  // MoeDown fuses the combine with the next norm, so the reference rows are
  // the decode slots combined in slot order.
  hipk::MoeCombine(nullptr, b.ysr, b.wts, b.outr, tokens);
  const std::vector<float> href = Down(b.hr, nh), oref = Down(b.outr, no);
  const char* dist = skewed ? "skewed" : "uniform";
  if (!skewed) {
    // The fold mode is exact for these experts' scales.
    for (const DevFp4* f : {&up, &down}) {
      const hipk::E8m0Range r = hipk::Mxfp4ScaleRange(nullptr, f->m, kExperts);
      const bool ok = r.FoldExact();
      failures += !ok;
      std::printf(
          "check e8m0 range %s: nonzero blocks [%d, %d], all [%d, %d]; fold "
          "exact: %s\n",
          f == &up ? "up  " : "down", r.lo, r.hi, r.lo_all, r.hi_all,
          ok ? "PASS" : "FAIL");
    }
  }
  std::vector<float> h16, o16;  // kF16 outputs, against the fold mode's
  for (hipk::ActPrecision p : kMoeModes) {
    hipk::MoeUpGemm(nullptr, up.m, b.lat, b.ids, b.h, tokens, b.scratch, p);
    const std::vector<float> hfull = HTokenOrder(b.h, ids, tokens, tokens, p);
    // Down from the decode h, so its error is the down GEMM's own.
    HInput(b.hb, href, ids, tokens, tokens, p);
    hipk::MoeDownGemm(nullptr, down.m, b.hb, b.ids, b.wts, b.ys, b.out, tokens,
                      b.scratch, p);
    const std::vector<float> ofull = Down(b.out, no);
    const ErrStat eu = Compare(hfull, href), ed = Compare(ofull, oref);
    if (p == hipk::ActPrecision::kF16) {
      h16 = hfull;
      o16 = ofull;
    } else if (p == hipk::ActPrecision::kF16Fold) {
      const auto differ = [](const std::vector<float>& a,
                             const std::vector<float>& b) {
        std::size_t n = 0;
        for (std::size_t i = 0; i < a.size(); ++i)
          n += a[i] != b[i];
        return n;
      };
      std::printf("fold vs f16: up %zu / %zu, down %zu / %zu values differ\n",
                  differ(hfull, h16), hfull.size(), differ(ofull, o16),
                  ofull.size());
    }
    bool inv_up = true, inv_down = true;
    for (int bt : kMoeBatches) {
      HIPC(hipMemset(b.h, 0xFF, nh * sizeof(float)));
      HIPC(hipMemset(b.out, 0xFF, no * sizeof(float)));
      // Each down call follows the up call of its rows (MoeDownGemm reuses
      // that call's grouping).
      HInput(b.hb, href, ids, tokens, bt, p);
      for (int t0 = 0; t0 < tokens; t0 += bt) {
        const int n = std::min(bt, tokens - t0);
        const std::size_t tt = static_cast<std::size_t>(t0);
        hipk::MoeUpGemm(nullptr, up.m, b.lat + tt * kLatent, b.ids + tt * kUsed,
                        b.h + tt * kUsed * kFf, n, b.scratch, p);
        hipk::MoeDownGemm(nullptr, down.m, b.hb + tt * kUsed * kFf,
                          b.ids + tt * kUsed, b.wts + tt * kUsed,
                          b.ys + tt * kUsed * kLatent, b.out + tt * kLatent, n,
                          b.scratch, p);
      }
      inv_up = inv_up && Same(HTokenOrder(b.h, ids, tokens, bt, p), hfull);
      inv_down = inv_down && Same(Down(b.out, no), ofull);
    }
    failures += !inv_up + !inv_down;
    std::printf(
        "check moe_up   %-7s %-5s invariance %s  |ref|max %.3g  abs %.3g  "
        "rel %.3g  rms %.3g\n",
        dist, ModeName(p), inv_up ? "PASS" : "FAIL", eu.ref_max, eu.max_abs,
        eu.max_rel, eu.rms_rel);
    std::printf(
        "check moe_down %-7s %-5s invariance %s  |ref|max %.3g  abs %.3g  "
        "rel %.3g  rms %.3g\n",
        dist, ModeName(p), inv_down ? "PASS" : "FAIL", ed.ref_max, ed.max_abs,
        ed.max_rel, ed.rms_rel);
  }
}

// ---- timing ----------------------------------------------------------------

template<typename F>
double TimeUs(F&& f, int iters) {
  hipEvent_t a, b;
  HIPC(hipEventCreate(&a));
  HIPC(hipEventCreate(&b));
  for (int i = 0; i < 3; ++i)
    f(i);
  HIPC(hipEventRecord(a, nullptr));
  for (int i = 0; i < iters; ++i)
    f(i);
  HIPC(hipEventRecord(b, nullptr));
  HIPC(hipEventSynchronize(b));
  float ms = 0;
  HIPC(hipEventElapsedTime(&ms, a, b));
  (void)hipEventDestroy(a);
  (void)hipEventDestroy(b);
  return 1e3 * ms / iters;
}

// --quick: kF16 only, 2048 and 512 rows, no head; MoE: uniform 4096 and
// 2048 tokens (kernel iteration).
bool g_quick = false;
// --packed: activation rows at stride k instead of hipk::ActStride(k).
bool g_packed = false;

void BenchDenseQ6() {
  const int max_rows = 2 * kTokens;
  float* x = DevAlloc<float>(static_cast<std::size_t>(max_rows) *
                             hipk::ActStride(12288));
  Up(x, Activations(max_rows, hipk::ActStride(12288), Dist::kNormal, 3));
  float* y = DevAlloc<float>(std::max(std::size_t{kTokens} * 262144,
                                      std::size_t{2 * kTokens} * 18528));
  HIPC(hipMemset(y, 0,
                 std::max(std::size_t{kTokens} * 262144,
                          std::size_t{2 * kTokens} * 18528) *
                     sizeof(float)));
  std::printf(
      "\nQ6_K dense prefill:\n%-11s %6s %5s %4s | %9s %6s | %9s %6s | "
      "%9s %6s\n",
      "shape", "n", "k", "rows", "fold us", "TF/s", "nofold us", "TF/s",
      "f16x2 us", "TF/s");
  for (const Shape& sh : kShapes) {
    if (g_quick && sh.n == 262144)
      continue;
    const int ldx = g_packed ? sh.k : hipk::ActStride(sh.k);
    const int ldy = g_packed || sh.n == 262144 ? sh.n : hipk::ActStride(sh.n);
    const std::size_t bytes = static_cast<std::size_t>(sh.n) * sh.k * 210 / 256;
    const int copies = static_cast<int>(
        std::max<std::size_t>(1, (std::size_t{160} << 20) / bytes));
    std::vector<DevQ6> m;
    for (int c = 0; c < copies; ++c)
      m.push_back(MakeQ6(sh.n, sh.k, 50 + c));
    const hipk::Epilogue ep = std::string(sh.name) == "latent_up"
                                  ? hipk::Epilogue::kAdd
                                  : hipk::Epilogue::kStore;
    for (int rows : {4096, 2048, 512, 64, 1}) {
      if ((g_quick && rows < 512) || (rows > kTokens && sh.n == 262144))
        continue;
      const double flop = 2.0 * sh.n * sh.k * rows;
      double us[3] = {0, 0, 0};
      for (int v = 0; v < 3; ++v) {
        const int iters = std::max(copies * 2, rows == 512 ? 10 : 30);
        us[v] = TimeUs(
            [&](int i) {
              hipk::Q6Matrix w = m[i % copies].m;
              if (v == 1)
                w.fold_ok = false;
              hipk::GemmQ6(nullptr, w, x, ldx, y, ldy, rows, ep,
                           v == 2 ? hipk::ActPrecision::kF16x2
                                  : hipk::ActPrecision::kF16);
            },
            iters);
      }
      std::printf(
          "%-11s %6d %5d %4d | %9.1f %6.2f | %9.1f %6.2f | %9.1f %6.2f\n",
          sh.name, sh.n, sh.k, rows, us[0], flop / us[0] / 1e6, us[1],
          flop / us[1] / 1e6, us[2], flop / us[2] / 1e6);
    }
    for (auto& w : m)
      FreeQ6(w);
  }
  (void)hipFree(x);
  (void)hipFree(y);
}

void BenchDense() {
  const int max_rows = 2 * kTokens;
  float* x = DevAlloc<float>(static_cast<std::size_t>(max_rows) *
                             hipk::ActStride(12288));
  Up(x, Activations(max_rows, hipk::ActStride(12288), Dist::kNormal, 3));
  float* y = DevAlloc<float>(std::max(std::size_t{kTokens} * 262144,
                                      std::size_t{2 * kTokens} * 18528));
  HIPC(hipMemset(y, 0,
                 std::max(std::size_t{kTokens} * 262144,
                          std::size_t{2 * kTokens} * 18528) *
                     sizeof(float)));
  std::printf("\n%-11s %6s %5s %4s | %9s %6s | %9s %6s | %9s %6s\n", "shape",
              "n", "k", "rows", "f16 us", "TF/s", "f16x2 us", "TF/s", "gemv us",
              "TF/s");
  for (const Shape& sh : kShapes) {
    if (g_quick && sh.n == 262144)
      continue;
    const int ldx = g_packed ? sh.k : hipk::ActStride(sh.k);
    // Outputs are the next GEMM's (or the residual's) padded activations.
    const int ldy = g_packed || sh.n == 262144 ? sh.n : hipk::ActStride(sh.n);
    const std::size_t bytes =
        static_cast<std::size_t>(sh.n) * hipk::Q8RowStride(sh.k) +
        static_cast<std::size_t>(sh.n) * sh.k / 16;
    const int copies = static_cast<int>(
        std::max<std::size_t>(1, (std::size_t{160} << 20) / bytes));
    std::vector<DevQ8> m;
    for (int c = 0; c < copies; ++c)
      m.push_back(MakeQ8(sh.n, sh.k, 50 + c));
    // As in the model: latent_up adds into the residual.
    const hipk::Epilogue ep = std::string(sh.name) == "latent_up"
                                  ? hipk::Epilogue::kAdd
                                  : hipk::Epilogue::kStore;
    for (int rows : {4096, 2048, 512, 64, 1}) {
      if ((g_quick && rows < 512) || (rows > kTokens && sh.n == 262144))
        continue;
      const double flop = 2.0 * sh.n * sh.k * rows;
      double us[3] = {0, 0, 0};
      for (int v = 0; v < (g_quick ? 1 : 3); ++v) {
        const int iters = std::max(copies * 2, rows == 512 ? 10 : 30);
        us[v] = TimeUs(
            [&](int i) {
              const hipk::Q8Matrix& w = m[i % copies].m;
              if (v == 2)
                hipk::GemvQ8(nullptr, w, x, ldx, y, sh.n, rows,
                             hipk::Epilogue::kStore);
              else
                hipk::GemmQ8(nullptr, w, x, ldx, y, ldy, rows, ep, kModes[v]);
            },
            iters);
      }
      std::printf(
          "%-11s %6d %5d %4d | %9.1f %6.2f | %9.1f %6.2f | %9.1f %6.2f\n",
          sh.name, sh.n, sh.k, rows, us[0], flop / us[0] / 1e6, us[1],
          flop / us[1] / 1e6, us[2], flop / us[2] / 1e6);
    }
    for (auto& w : m)
      FreeQ8(w);
  }
  (void)hipFree(x);
  (void)hipFree(y);
}

/// The production pair (folded scales, F16 latent) on the --route files in
/// turn, timed after the clock settles under load (--sustain).
void BenchMoeSustained(const DevFp4& up, const DevFp4& down, MoeBufs& b) {
  constexpr int kRows = 2 * kTokens;  // the resident pass
  std::vector<std::int32_t*> ids;
  std::vector<void*> scratch;
  for (const std::string& path : g_routes) {
    std::vector<std::int32_t> h(static_cast<std::size_t>(kRows) * kUsed);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr || std::fread(h.data(), 4, h.size(), f) != h.size()) {
      std::printf("cannot read %d tokens from %s\n", kRows, path.c_str());
      return;
    }
    std::fclose(f);
    ids.push_back(DevAlloc<std::int32_t>(h.size()));
    Up(ids.back(), h);
    scratch.push_back(DevAlloc<std::uint8_t>(hipk::MoeGemmScratchBytes()));
  }
  Up(b.wts, RouteWeights(kRows, 12));
  const std::vector<float> lat = Activations(kRows, kLatent, Dist::kNormal, 13);
  std::vector<__half> l16(lat.size());
  for (std::size_t i = 0; i < lat.size(); ++i)
    l16[i] = __float2half(0.05f * lat[i]);  // up's outputs below 10, as real
  auto* lat16 = DevAlloc<__half>(l16.size());
  Up(lat16, l16);
  // Up's exponents packed, as the engine loads them.
  hipk::Mxfp4Experts packed = up.m;
  if (!hipk::TryPackMxfp4E2(nullptr, packed, kExperts))
    std::printf("exponents not packed\n");
  const int n = static_cast<int>(ids.size());
  constexpr auto kFold = hipk::ActPrecision::kF16Fold;
  const auto run_up = [&](int i) {
    hipk::MoeUpGemm(nullptr, packed, reinterpret_cast<const _Float16*>(lat16),
                    ids[i % n], b.h, kRows, scratch[i % n], kFold);
  };
  const auto run_down = [&](int i) {
    hipk::MoeDownGemm(nullptr, down.m, b.h, ids[i % n], b.wts, b.ys, b.out,
                      kRows, scratch[i % n], kFold);
  };
  const auto t0 = std::chrono::steady_clock::now();
  while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(4)) {
    for (int i = 0; i < n; ++i) {
      run_up(i);
      run_down(i);
    }
    HIPC(hipDeviceSynchronize());
  }
  const double flop = 2.0 * kRows * kUsed * kFf * kLatent;
  for (int rep = 0; rep < 3; ++rep) {
    const double tu = TimeUs(run_up, 4 * n), td = TimeUs(run_down, 4 * n);
    std::printf(
        "sustained %d routes: up %8.1f us %6.2f TF/s, down %8.1f us "
        "%6.2f TF/s\n",
        n, tu, flop / tu / 1e6, td, flop / td / 1e6);
  }
}

/// The MoE GEMMs on recorded routing (--route files of int32 [tokens][10]).
void BenchMoeRoutes(const DevFp4& up, const DevFp4& down, MoeBufs& b) {
  std::printf("\n%-24s %4s | %8s %8s %8s %6s | mode\n", "routing", "rows",
              "up us", "down us", "total", "TF/s");
  for (const std::string& path : g_routes) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
      std::printf("cannot open %s\n", path.c_str());
      continue;
    }
    std::vector<std::int32_t> ids(static_cast<std::size_t>(kMoeTokens) * kUsed);
    const std::size_t got = std::fread(ids.data(), 4, ids.size(), f);
    std::fclose(f);
    const int tokens = static_cast<int>(got / kUsed);
    ids.resize(static_cast<std::size_t>(tokens) * kUsed);
    std::vector<int> cnt(kExperts, 0);
    for (int e : ids)
      ++cnt[e];
    const int nexp = static_cast<int>(
        std::count_if(cnt.begin(), cnt.end(), [](int c) { return c > 0; }));
    const int mx = *std::max_element(cnt.begin(), cnt.end());
    Up(b.ids, ids);
    Up(b.wts, RouteWeights(tokens, 12));
    Up(b.lat, Activations(tokens, kLatent, Dist::kNormal, 13));
    for (hipk::ActPrecision p : kMoeModes) {
      if (p == hipk::ActPrecision::kF16x2)
        continue;
      const double tu = TimeUs(
          [&](int) {
            hipk::MoeUpGemm(nullptr, up.m, b.lat, b.ids, b.h, tokens, b.scratch,
                            p);
          },
          10);
      const double td = TimeUs(
          [&](int) {
            hipk::MoeDownGemm(nullptr, down.m, b.h, b.ids, b.wts, b.ys, b.out,
                              tokens, b.scratch, p);
          },
          10);
      const double flop = 2.0 * 2.0 * tokens * kUsed * kFf * kLatent;
      const std::string name = path.substr(path.find_last_of('/') + 1);
      std::printf(
          "%-24s %4d | %8.1f %8.1f %8.1f %6.2f | %s, %d experts, max %d\n",
          name.c_str(), tokens, tu, td, tu + td, flop / (tu + td) / 1e6,
          ModeName(p), nexp, mx);
    }
  }
}

void BenchMoe(const DevFp4& up, const DevFp4& down, MoeBufs& b) {
  if (!g_routes.empty())
    return g_sustain ? BenchMoeSustained(up, down, b)
                     : BenchMoeRoutes(up, down, b);
  std::printf("\n%-8s %4s | %8s %8s %8s %6s %7s | %8s (decode up+down)\n",
              "routing", "rows", "up us", "down us", "total", "TF/s", "GB/s",
              "us");
  for (bool skewed : {false, true}) {
    for (int tokens : {4096, 2048, 1024, 512, 64}) {
      if (g_quick && (skewed || tokens < 2048))
        continue;
      const std::vector<std::int32_t> ids = Routing(tokens, skewed, 11);
      std::vector<bool> touched(kExperts, false);
      for (int e : ids)
        touched[e] = true;
      const int nexp =
          static_cast<int>(std::count(touched.begin(), touched.end(), true));
      Up(b.ids, ids);
      Up(b.wts, RouteWeights(tokens, 12));
      Up(b.lat, Activations(tokens, kLatent, Dist::kNormal, 13));
      for (hipk::ActPrecision p : kMoeModes) {
        if (g_quick && p != hipk::ActPrecision::kF16)
          continue;
        const int iters = 10;
        const double tu = TimeUs(
            [&](int) {
              hipk::MoeUpGemm(nullptr, up.m, b.lat, b.ids, b.h, tokens,
                              b.scratch, p);
            },
            iters);
        const double td = TimeUs(
            [&](int) {
              hipk::MoeDownGemm(nullptr, down.m, b.h, b.ids, b.wts, b.ys, b.out,
                                tokens, b.scratch, p);
            },
            iters);
        const double tdec =
            TimeUs([&](int) { DecodeMoe(up, down, b, tokens); }, 3);
        const double flop = 2.0 * 2.0 * tokens * kUsed * kFf * kLatent;
        const double wbytes =
            2.0 * nexp * static_cast<double>(kFf) * kLatent * 17.0 / 32.0;
        std::printf(
            "%-8s %4d | %8.1f %8.1f %8.1f %6.2f %7.1f | %8.1f  %s, %d "
            "experts\n",
            skewed ? "skewed" : "uniform", tokens, tu, td, tu + td,
            flop / (tu + td) / 1e6, wbytes / (tu + td) / 1e3, tdec, ModeName(p),
            nexp);
      }
    }
  }
}

// ---- attention
// ---------------------------------------------------------------

constexpr int kHeads = 16, kHeadDim = 256, kQDim = kHeads * kHeadDim;
constexpr int kTopK = 2048;      // the indexer's selection width
constexpr int kAttnRows = 2048;  // rows per check / bench launch
constexpr int kAttnCtx = 32768;  // cache keys
const int kAttnBatches[] = {1, 7, 64, 333, 512, 2048};

struct AttnBufs {
  float *q, *out, *ref;
  __half *k, *v;
  std::int32_t *sel, *count;
};

/// The TopK convention: rows whose causal window fits kTopK keys take all of
/// them (dense), the others an ascending random subset of kTopK keys.
void MakeSel(AttnBufs& b, int pos0, int rows, std::uint64_t seed) {
  Rng r(seed);
  std::vector<std::int32_t> sel(static_cast<std::size_t>(rows) * kTopK);
  std::vector<std::int32_t> cnt(rows);
  for (int t = 0; t < rows; ++t) {
    const int keys = pos0 + t + 1;
    std::int32_t* row = sel.data() + static_cast<std::size_t>(t) * kTopK;
    int need = std::min(keys, kTopK), c = 0;
    cnt[t] = need;
    for (int i = 0; i < keys && need > 0; ++i)  // selection sampling
      if (static_cast<double>(r.Uniform()) * (keys - i) < need) {
        row[c++] = i;
        --need;
      }
  }
  Up(b.sel, sel);
  Up(b.count, cnt);
}

template<typename F>
void InBatches(int rows, int bt, F&& f) {
  for (int t0 = 0; t0 < rows; t0 += bt)
    f(t0, std::min(bt, rows - t0));
}

void Prefill(AttnBufs& b, int pos0, bool sparse, int t0, int n, float* out,
             hipk::ActPrecision p) {
  const std::size_t tt = static_cast<std::size_t>(t0);
  hipk::AttentionPrefill(nullptr, b.q + tt * kQDim, kQDim, b.k, b.v, pos0 + t0,
                         n, sparse ? b.sel + tt * kTopK : nullptr,
                         sparse ? b.count + tt : nullptr, kTopK,
                         out + tt * kQDim, p);
}

/// F64 attention of sampled rows; max |out - f64| / max |f64| per kernel.
void AttnF64(AttnBufs& b, int pos0, bool sparse, const std::vector<float>& wmma,
             const std::vector<float>& dec, double& e_wmma, double& e_dec) {
  const std::size_t nkv = static_cast<std::size_t>(kAttnCtx) * kHeadDim;
  std::vector<std::uint16_t> kh(nkv), vh(nkv);
  HIPC(hipMemcpy(kh.data(), b.k, nkv * 2, hipMemcpyDeviceToHost));
  HIPC(hipMemcpy(vh.data(), b.v, nkv * 2, hipMemcpyDeviceToHost));
  const std::vector<float> q =
      Down(b.q, static_cast<std::size_t>(kAttnRows) * kQDim);
  const std::vector<std::int32_t> sel =
      Down(b.sel, static_cast<std::size_t>(kAttnRows) * kTopK);
  const std::vector<std::int32_t> cnt = Down(b.count, kAttnRows);
  double mw = 0, md = 0, mr = 0;
  for (int t : {0, 1, 63, 700, 1500, 2047}) {
    const int n = sparse ? cnt[t] : pos0 + t + 1;
    for (int h = 0; h < kHeads; ++h) {
      std::vector<double> sc(n);
      double m = -1e300;
      for (int j = 0; j < n; ++j) {
        const int key =
            sparse ? sel[static_cast<std::size_t>(t) * kTopK + j] : j;
        double d = 0;
        for (int i = 0; i < kHeadDim; ++i)
          d += static_cast<double>(
                   q[static_cast<std::size_t>(t) * kQDim + h * kHeadDim + i]) *
               HalfToFloat(kh[static_cast<std::size_t>(key) * kHeadDim + i]);
        sc[j] = d / 16.0;
        m = std::max(m, sc[j]);
      }
      double l = 0;
      for (double& v : sc)
        l += v = std::exp(v - m);
      for (int i = 0; i < kHeadDim; ++i) {
        double o = 0;
        for (int j = 0; j < n; ++j) {
          const int key =
              sparse ? sel[static_cast<std::size_t>(t) * kTopK + j] : j;
          o += sc[j] *
               HalfToFloat(vh[static_cast<std::size_t>(key) * kHeadDim + i]);
        }
        o /= l;
        const std::size_t at =
            static_cast<std::size_t>(t) * kQDim + h * kHeadDim + i;
        mr = std::max(mr, std::fabs(o));
        mw = std::max(mw, std::fabs(wmma[at] - o));
        md = std::max(md, std::fabs(dec[at] - o));
      }
    }
  }
  e_wmma = mw / mr;
  e_dec = md / mr;
}

void CheckAttention(AttnBufs& b) {
  struct Case {
    const char* name;
    int pos0;
    bool sparse;
  };
  // dense: positions 0..2047 without a list; sparse: 8192..10239; mixed:
  // 1024..3071, the list crossing from dense (all keys) to kTopK of them.
  const Case cases[] = {
      {"dense", 0, false}, {"sparse", 8192, true}, {"mixed", 1024, true}};
  const int rows = kAttnRows;
  const std::size_t no = static_cast<std::size_t>(rows) * kQDim;
  for (hipk::ActPrecision p : kModes)
    for (const Case& c : cases) {
      MakeSel(b, c.pos0, rows, 31 + c.pos0);
      hipk::Attention(nullptr, b.q, kQDim, b.k, b.v, c.pos0, rows,
                      c.sparse ? b.sel : nullptr, c.sparse ? b.count : nullptr,
                      kTopK, b.ref);
      const std::vector<float> ref = Down(b.ref, no);
      std::vector<float> full;
      bool inv = true;
      for (int bt : kAttnBatches) {
        HIPC(hipMemset(b.out, 0xFF, no * sizeof(float)));
        InBatches(rows, bt, [&](int t0, int n) {
          Prefill(b, c.pos0, c.sparse, t0, n, b.out, p);
        });
        std::vector<float> o = Down(b.out, no);
        if (full.empty())
          full = std::move(o);
        else
          inv = inv && Same(o, full);
      }
      bool dense_same = true;
      if (std::strcmp(c.name, "mixed") == 0) {
        // Rows with whole windows: the list form equals the dense form.
        const int nd = kTopK - c.pos0;
        HIPC(hipMemset(b.out, 0xFF, no * sizeof(float)));
        Prefill(b, c.pos0, false, 0, nd, b.out, p);
        const std::vector<float> d =
            Down(b.out, static_cast<std::size_t>(nd) * kQDim);
        dense_same = std::memcmp(d.data(), full.data(), d.size() * 4) == 0;
        failures += !dense_same;
      }
      failures += !inv;
      const ErrStat e = Compare(full, ref);
      double ew = 0, ed = 0;
      AttnF64(b, c.pos0, c.sparse, full, ref, ew, ed);
      std::printf(
          "check attn %-6s %-5s pos %5d+%d invariance %s%s  vs decode: "
          "|ref|max "
          "%.3g  "
          "abs %.3g  rel %.3g  rms %.3g; vs f64 (6 rows, max abs / max): wmma "
          "%.3g decode %.3g\n",
          c.name, ModeName(p), c.pos0, rows, inv ? "PASS" : "FAIL",
          dense_same ? "" : "  dense-vs-list FAIL", e.ref_max, e.max_abs,
          e.max_rel, e.rms_rel, ew, ed);
    }
}

void BenchAttention(AttnBufs& b) {
  std::printf("\n%-5s %6s %5s | %9s %6s | %9s %6s | %10s %6s\n", "rows", "ctx",
              "keys", "f16 us", "TF/s", "f16x2 us", "TF/s", "decode us",
              "TF/s");
  for (int ctx : {2048, 8192, 32768}) {
    for (int rows : {512, 2048}) {
      const int pos0 = ctx - rows;
      const bool sparse = ctx > kTopK;
      if (sparse)
        MakeSel(b, pos0, rows, 77);
      double keys = 0;
      for (int t = 0; t < rows; ++t)
        keys += std::min(pos0 + t + 1, kTopK);
      const double tp = TimeUs(
          [&](int) {
            Prefill(b, pos0, sparse, 0, rows, b.out, hipk::ActPrecision::kF16);
          },
          5);
      const double tp2 = TimeUs(
          [&](int) {
            Prefill(b, pos0, sparse, 0, rows, b.out,
                    hipk::ActPrecision::kF16x2);
          },
          5);
      const double td = TimeUs(
          [&](int) {
            hipk::Attention(nullptr, b.q, kQDim, b.k, b.v, pos0, rows,
                            sparse ? b.sel : nullptr,
                            sparse ? b.count : nullptr, kTopK, b.ref);
          },
          2);
      const double flop = 4.0 * kHeads * kHeadDim * keys;  // QK + PV
      std::printf("%-5d %6d %5.0f | %9.1f %6.2f | %9.1f %6.2f | %10.1f %6.2f\n",
                  rows, ctx, keys / rows, tp, flop / tp / 1e6, tp2,
                  flop / tp2 / 1e6, td, flop / td / 1e6);
    }
  }
}

}  // namespace

// ---- GDP projection + conv (GemmQ8GdpConv) --------------------------------

constexpr int kGdpCh = 16896, kGdpNorm = 12288, kGdpProj = 18528, kGdpK = 3072,
              kGdpTokens = 4096;

struct ConvBufs {
  DevQ8 w;
  float *x, *cw, *proj, *projr, *conv, *convr, *hist, *histr, *hist0;
};

ConvBufs MakeConv() {
  ConvBufs b{};
  b.w = MakeQ8(kGdpProj, kGdpK, 4242);
  const int ldx = hipk::ActStride(kGdpK);
  b.x = DevAlloc<float>(static_cast<std::size_t>(kGdpTokens) * ldx);
  Up(b.x, Activations(kGdpTokens, ldx, Dist::kNormal, 4243));
  std::vector<float> cw(static_cast<std::size_t>(kGdpCh) * 4), h(3 * kGdpCh);
  Rng r(4244);
  for (auto& v : cw)
    v = 0.4f * r.Normal();
  for (auto& v : h)
    v = 2.0f * r.Normal();
  b.cw = DevAlloc<float>(cw.size());
  Up(b.cw, cw);
  b.hist0 = DevAlloc<float>(h.size());
  Up(b.hist0, h);
  b.hist = DevAlloc<float>(h.size());
  b.histr = DevAlloc<float>(h.size());
  const std::size_t np = static_cast<std::size_t>(kGdpTokens) * kGdpProj;
  const std::size_t nc = static_cast<std::size_t>(kGdpTokens) * kGdpCh;
  b.proj = DevAlloc<float>(np);
  b.projr = DevAlloc<float>(np);
  b.conv = DevAlloc<float>(nc);
  b.convr = DevAlloc<float>(nc);
  return b;
}

void FreeConv(ConvBufs& b) {
  FreeQ8(b.w);
  for (float* p :
       {b.x, b.cw, b.proj, b.projr, b.conv, b.convr, b.hist, b.histr, b.hist0})
    (void)hipFree(p);
}

void FusedConv(ConvBufs& b, int t0, int rows) {
  const int ldx = hipk::ActStride(kGdpK);
  hipk::GemmQ8GdpConv(
      nullptr, b.w.m, b.x + static_cast<std::size_t>(t0) * ldx, ldx,
      b.proj + static_cast<std::size_t>(t0) * kGdpProj, kGdpProj, b.cw, b.hist,
      b.conv + static_cast<std::size_t>(t0) * kGdpCh, kGdpCh, kGdpNorm, rows);
}

void RefConv(ConvBufs& b, int rows) {
  const int ldx = hipk::ActStride(kGdpK);
  hipk::GemmQ8(nullptr, b.w.m, b.x, ldx, b.projr, kGdpProj, rows,
               hipk::Epilogue::kStore);
  hipk::GdpConv(nullptr, b.projr, kGdpProj, b.histr, b.cw, b.convr, kGdpCh,
                rows);
}

/// The fused conv against GemmQ8 + GdpConv: v channels, the raw gate /
/// alpha / beta columns and the history byte-identical, q / k close (their
/// norm sums in another fixed order); passes of 1, 3, 7, 333 and 4096 rows
/// chained through the history byte-identical to one pass.
void CheckConv(ConvBufs& b) {
  const std::size_t nh = 3 * kGdpCh;
  const auto sub = [](const std::vector<float>& v, int ld, int c0, int c1,
                      int rows) {
    std::vector<float> o;
    o.reserve(static_cast<std::size_t>(rows) * (c1 - c0));
    for (int t = 0; t < rows; ++t)
      for (int c = c0; c < c1; ++c)
        o.push_back(v[static_cast<std::size_t>(t) * ld + c]);
    return o;
  };
  for (int rows : {kGdpTokens, 333, 7, 3, 1}) {
    HIPC(hipMemcpy(b.histr, b.hist0, nh * 4, hipMemcpyDeviceToDevice));
    HIPC(hipMemcpy(b.hist, b.hist0, nh * 4, hipMemcpyDeviceToDevice));
    RefConv(b, rows);
    HIPC(hipMemset(b.conv, 0xFF, static_cast<std::size_t>(rows) * kGdpCh * 4));
    FusedConv(b, 0, rows);
    const std::size_t np = static_cast<std::size_t>(rows) * kGdpProj;
    const std::size_t nc = static_cast<std::size_t>(rows) * kGdpCh;
    const std::vector<float> pr = Down(b.projr, np), pf = Down(b.proj, np);
    const std::vector<float> cr = Down(b.convr, nc), cf = Down(b.conv, nc);
    const bool raw = Same(sub(pr, kGdpProj, kGdpCh, kGdpProj, rows),
                          sub(pf, kGdpProj, kGdpCh, kGdpProj, rows));
    const bool vch = Same(sub(cr, kGdpCh, kGdpNorm, kGdpCh, rows),
                          sub(cf, kGdpCh, kGdpNorm, kGdpCh, rows));
    const bool hs = Same(Down(b.histr, nh), Down(b.hist, nh));
    const ErrStat e = Compare(sub(cf, kGdpCh, 0, kGdpNorm, rows),
                              sub(cr, kGdpCh, 0, kGdpNorm, rows));
    const bool qk = e.max_rel < 1e-5;
    if (!vch)
      for (std::size_t i = 0; i < nc; ++i) {
        const int c = static_cast<int>(i % kGdpCh);
        if (c >= kGdpNorm && std::memcmp(&cr[i], &cf[i], 4) != 0) {
          std::printf("  first v diff row %zu ch %d: ref %.9g fused %.9g\n",
                      i / kGdpCh, c, cr[i], cf[i]);
          break;
        }
      }
    failures += !raw + !vch + !hs + !qk;
    std::printf(
        "check gdp_conv %4d rows: raw %s  v %s  hist %s  q/k %s (abs %.3g rel "
        "%.3g)\n",
        rows, raw ? "PASS" : "FAIL", vch ? "PASS" : "FAIL",
        hs ? "PASS" : "FAIL", qk ? "PASS" : "FAIL", e.max_abs, e.max_rel);
  }
  // Row captures (pass rows, ascending) against GdpConvCapture after the
  // plain GEMM, on a whole pass and on a 333-row pass that starts mid-tile.
  for (int rows : {kGdpTokens, 333}) {
    const int sets[2][8] = {{0, 1, 2, 5, 127, 128, 1000, 4095},
                            {0, 1, 2, 3, 130, 255, 256, 332}};
    const int* rs = sets[rows == kGdpTokens ? 0 : 1];
    float* capr = DevAlloc<float>(8 * nh);
    float* capf = DevAlloc<float>(8 * nh);
    hipk::RowCaptures cr{}, cf{};
    cr.n = cf.n = 8;
    for (int i = 0; i < 8; ++i) {
      cr.rows[i] = cf.rows[i] = rs[i];
      cr.dst[i] = capr + i * nh;
      cf.dst[i] = capf + i * nh;
    }
    HIPC(hipMemcpy(b.histr, b.hist0, nh * 4, hipMemcpyDeviceToDevice));
    HIPC(hipMemcpy(b.hist, b.hist0, nh * 4, hipMemcpyDeviceToDevice));
    const int ldx = hipk::ActStride(kGdpK);
    hipk::GemmQ8(nullptr, b.w.m, b.x, ldx, b.projr, kGdpProj, rows,
                 hipk::Epilogue::kStore);
    hipk::GdpConvCapture(nullptr, b.projr, kGdpProj, b.histr, kGdpCh, cr);
    hipk::GemmQ8GdpConv(nullptr, b.w.m, b.x, ldx, b.proj, kGdpProj, b.cw,
                        b.hist, b.conv, kGdpCh, kGdpNorm, rows, &cf);
    const bool same = Same(Down(capr, 8 * nh), Down(capf, 8 * nh));
    failures += !same;
    std::printf("check gdp_conv captures (%4d rows): %s\n", rows,
                same ? "PASS" : "FAIL");
    (void)hipFree(capr);
    (void)hipFree(capf);
  }
  // Chained passes against one pass of kGdpTokens rows.
  const std::size_t nc = static_cast<std::size_t>(kGdpTokens) * kGdpCh;
  HIPC(hipMemcpy(b.hist, b.hist0, nh * 4, hipMemcpyDeviceToDevice));
  FusedConv(b, 0, kGdpTokens);
  const std::vector<float> one = Down(b.conv, nc), hone = Down(b.hist, nh);
  const std::vector<float> gone =
      sub(Down(b.proj, static_cast<std::size_t>(kGdpTokens) * kGdpProj),
          kGdpProj, kGdpCh, kGdpProj, kGdpTokens);
  for (int bt : {1, 3, 7, 333, 2048, 4096}) {
    // (1-row passes over the first 64 rows only: 4096 launches are slow.)
    const int n = bt == 1 ? 64 : kGdpTokens;
    HIPC(hipMemcpy(b.hist, b.hist0, nh * 4, hipMemcpyDeviceToDevice));
    HIPC(hipMemset(b.conv, 0xFF, nc * 4));
    for (int t0 = 0; t0 < n; t0 += bt)
      FusedConv(b, t0, std::min(bt, n - t0));
    const std::vector<float> c = Down(b.conv, nc);
    bool same = std::equal(
        c.begin(), c.begin() + static_cast<std::size_t>(n) * kGdpCh,
        one.begin(),
        [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; });
    if (n == kGdpTokens) {
      same = same && Same(Down(b.hist, nh), hone);
      same =
          same && Same(sub(Down(b.proj, static_cast<std::size_t>(n) * kGdpProj),
                           kGdpProj, kGdpCh, kGdpProj, n),
                       gone);
    }
    failures += !same;
    std::printf("check gdp_conv passes of %4d rows == one pass: %s\n", bt,
                same ? "PASS" : "FAIL");
  }
}

void BenchConv(ConvBufs& b) {
  std::printf("\n%-9s %5s | %9s %9s %9s | %9s\n", "gdp_conv", "rows", "gemm",
              "conv", "sum", "fused us");
  for (int rows : {kGdpTokens, 2048, 512}) {
    const int ldx = hipk::ActStride(kGdpK);
    const double tg = TimeUs(
        [&](int) {
          hipk::GemmQ8(nullptr, b.w.m, b.x, ldx, b.projr, kGdpProj, rows,
                       hipk::Epilogue::kStore);
        },
        10);
    const double tc = TimeUs(
        [&](int) {
          hipk::GdpConv(nullptr, b.projr, kGdpProj, b.histr, b.cw, b.convr,
                        kGdpCh, rows);
        },
        10);
    const double tf = TimeUs([&](int) { FusedConv(b, 0, rows); }, 10);
    std::printf("%-9s %5d | %9.1f %9.1f %9.1f | %9.1f\n", "gdp_conv", rows, tg,
                tc, tg + tc, tf);
  }
}

int main(int argc, char** argv) {
  bool check = true, bench = true, dense = true, moe = true, attn = true,
       conv = false, q6k = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--check-only")
      bench = false;
    else if (a == "--bench-only")
      check = false;
    else if (a == "--dense")
      moe = attn = false;
    else if (a == "--moe")
      dense = attn = false;
    else if (a == "--packed")
      g_packed = true;
    else if (a == "--route" && i + 1 < argc)
      g_routes.push_back(argv[++i]);
    else if (a == "--sustain")
      g_sustain = true;
    else if (a == "--quick")
      g_quick = true;
    else if (a == "--attn")
      dense = moe = false;
    else if (a == "--conv") {
      dense = moe = attn = false;
      conv = true;
    } else if (a == "--q6k") {
      dense = moe = attn = false;
      q6k = true;
    }
  }
  if (bench && q6k)
    BenchDenseQ6();
  if (check && dense) {
    for (const Shape& sh : kShapes)
      CheckDense(sh);
    for (const Shape& sh : kShapes)
      CheckChunkedScales(sh);
    for (const Shape& sh : kShapes)
      CheckHalfInputs(sh);
    CheckEpilogues();
  }
  if (bench && dense)
    BenchDense();
  if (conv) {
    ConvBufs b = MakeConv();
    if (check)
      CheckConv(b);
    if (bench)
      BenchConv(b);
    FreeConv(b);
  }
  if (moe) {
    DevFp4 up = MakeFp4(kFf, kLatent, 121, 21);
    DevFp4 down = MakeFp4(kLatent, kFf, 119, 22);
    MoeBufs b{};
    const std::size_t nh = static_cast<std::size_t>(kMoeTokens) * kUsed * kFf;
    const std::size_t ns =
        static_cast<std::size_t>(kMoeTokens) * kUsed * kLatent;
    b.lat = DevAlloc<float>(static_cast<std::size_t>(kMoeTokens) * kLatent);
    b.h = DevAlloc<float>(nh);
    b.hr = DevAlloc<float>(nh);
    b.hb = DevAlloc<float>(nh);
    b.ys = DevAlloc<float>(ns);
    b.ysr = DevAlloc<float>(ns);
    b.out = DevAlloc<float>(static_cast<std::size_t>(kMoeTokens) * kLatent);
    b.outr = DevAlloc<float>(static_cast<std::size_t>(kMoeTokens) * kLatent);
    b.wts = DevAlloc<float>(static_cast<std::size_t>(kMoeTokens) * kUsed);
    b.ids =
        DevAlloc<std::int32_t>(static_cast<std::size_t>(kMoeTokens) * kUsed);
    HIPC(hipMalloc(&b.scratch, hipk::MoeGemmScratchBytes()));
    if (check) {
      CheckMoe(up, down, b, false);
      CheckMoe(up, down, b, true);
    }
    if (bench)
      BenchMoe(up, down, b);
    FreeFp4(up);
    FreeFp4(down);
    for (void* p :
         {static_cast<void*>(b.lat), static_cast<void*>(b.h),
          static_cast<void*>(b.hr), static_cast<void*>(b.hb),
          static_cast<void*>(b.ys), static_cast<void*>(b.ysr),
          static_cast<void*>(b.out), static_cast<void*>(b.outr),
          static_cast<void*>(b.wts), static_cast<void*>(b.ids), b.scratch})
      (void)hipFree(p);
  }
  if (attn) {
    AttnBufs b{};
    const std::size_t no = static_cast<std::size_t>(kAttnRows) * kQDim;
    const std::size_t nkv = static_cast<std::size_t>(kAttnCtx) * kHeadDim;
    b.q = DevAlloc<float>(no);
    b.out = DevAlloc<float>(no);
    b.ref = DevAlloc<float>(no);
    b.k = DevAlloc<__half>(nkv);
    b.v = DevAlloc<__half>(nkv);
    b.sel = DevAlloc<std::int32_t>(static_cast<std::size_t>(kAttnRows) * kTopK);
    b.count = DevAlloc<std::int32_t>(kAttnRows);
    {
      Rng r(41);
      std::vector<float> q(no);
      for (float& v : q)
        v = 1.5f * r.Normal();
      Up(b.q, q);
      std::vector<std::uint16_t> kv(nkv);
      for (auto& v : kv)
        v = HalfBits(r.Normal());
      HIPC(hipMemcpy(b.k, kv.data(), nkv * 2, hipMemcpyHostToDevice));
      for (auto& v : kv)
        v = HalfBits(r.Normal());
      HIPC(hipMemcpy(b.v, kv.data(), nkv * 2, hipMemcpyHostToDevice));
    }
    if (check)
      CheckAttention(b);
    if (bench)
      BenchAttention(b);
    for (void* p : {static_cast<void*>(b.q), static_cast<void*>(b.out),
                    static_cast<void*>(b.ref), static_cast<void*>(b.k),
                    static_cast<void*>(b.v), static_cast<void*>(b.sel),
                    static_cast<void*>(b.count)})
      (void)hipFree(p);
  }
  HIPC(hipDeviceSynchronize());
  if (check)
    std::printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL CHECKS PASS",
                failures);
  return failures ? 1 : 0;
}
