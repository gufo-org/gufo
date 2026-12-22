// The DFlash2 drafter's int8 WMMA GEMVs (d2::GemvK: Q4_K, Q6_K, Q2_K) against
// a CPU decode of each format, its draft-only Q8_0 -> Q2_K head copy against
// the Q8_0 rows, and its block attention of every shape against a CPU
// softmax. No model: random blocks, activations and caches.
//
//   dflash2_kernels_test
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "src/runtime/speculative/dflash2/dflash2_drafter.hpp"
#include "src/runtime/speculative/dflash2/dflash2_drafter_kernels.hpp"
#include "tests/fixtures/gguf_builder.hpp"

namespace d2 = gufo::speculative::dflash2;

namespace {

int g_fail = 0;
#define REQUIRE(c, ...)                                                   \
  do {                                                                    \
    if (!(c)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #c); \
      std::fprintf(stderr, __VA_ARGS__);                                  \
      std::fprintf(stderr, "\n");                                         \
      ++g_fail;                                                           \
    }                                                                     \
  } while (0)

void Hip(hipError_t e) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(e));
    std::exit(1);
  }
}

float H2F(const std::uint8_t* p) {
  __half h;
  std::memcpy(&h, p, 2);
  return __half2float(h);
}
void F2H(float f, std::uint8_t* p) {
  const __half h = __float2half(f);
  std::memcpy(p, &h, 2);
}

int BlockBytes(int type) {
  return type == 12 ? 144 : type == 14 ? 210 : type == 10 ? 84 : 34;
}

// ggml's dequantization of one 256-value block (Q8_0: 32 values).
void Decode(int type, const std::uint8_t* b, float* y) {
  if (type == 12) {  // Q4_K
    const float d = H2F(b), dmin = H2F(b + 2);
    const std::uint8_t* s = b + 4;
    const std::uint8_t* q = b + 16;
    for (int j = 0; j < 8; ++j) {
      int sc, m;
      if (j < 4) {
        sc = s[j] & 63;
        m = s[j + 4] & 63;
      } else {
        sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
      }
      for (int l = 0; l < 32; ++l) {
        const int byte = q[32 * (j / 2) + l];
        y[32 * j + l] = d * sc * ((j % 2) ? byte >> 4 : byte & 15) - dmin * m;
      }
    }
  } else if (type == 14) {  // Q6_K
    const std::uint8_t* ql = b;
    const std::uint8_t* qh = b + 128;
    const auto* sc = reinterpret_cast<const std::int8_t*>(b + 192);
    const float d = H2F(b + 208);
    for (int n = 0; n < 2; ++n)
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const int h = qh[32 * n + l];
        const int q1 = ((ql[64 * n + l] & 0xF) | ((h & 3) << 4)) - 32;
        const int q2 =
            ((ql[64 * n + l + 32] & 0xF) | (((h >> 2) & 3) << 4)) - 32;
        const int q3 = ((ql[64 * n + l] >> 4) | (((h >> 4) & 3) << 4)) - 32;
        const int q4 =
            ((ql[64 * n + l + 32] >> 4) | (((h >> 6) & 3) << 4)) - 32;
        y[128 * n + l] = d * sc[8 * n + is] * q1;
        y[128 * n + l + 32] = d * sc[8 * n + is + 2] * q2;
        y[128 * n + l + 64] = d * sc[8 * n + is + 4] * q3;
        y[128 * n + l + 96] = d * sc[8 * n + is + 6] * q4;
      }
  } else if (type == 10) {  // Q2_K
    const std::uint8_t* sc = b;
    const std::uint8_t* q = b + 16;
    const float d = H2F(b + 80), dmin = H2F(b + 82);
    for (int v = 0; v < 256; ++v) {
      const int n = v / 128, j = (v % 128) / 32, l = v % 32, g = v / 16;
      const int qv = (q[32 * n + l] >> (2 * j)) & 3;
      y[v] = d * (sc[g] & 15) * qv - dmin * (sc[g] >> 4);
    }
  } else {  // Q8_0
    const float d = H2F(b);
    for (int i = 0; i < 32; ++i)
      y[i] = d * static_cast<std::int8_t>(b[2 + i]);
  }
}

std::vector<std::uint8_t> RandomBlocks(int type, int m, int k,
                                       std::mt19937& rng) {
  const int bb = BlockBytes(type), per = type == 8 ? 32 : 256;
  std::vector<std::uint8_t> w(static_cast<std::size_t>(m) * (k / per) * bb);
  for (auto& x : w)
    x = static_cast<std::uint8_t>(rng());
  std::uniform_real_distribution<float> scale(0.002f, 0.02f);
  for (std::size_t o = 0; o < w.size(); o += bb) {
    if (type == 12 || type == 10) {
      const int at = type == 12 ? 0 : 80;
      F2H(scale(rng), &w[o + at]);
      F2H(scale(rng), &w[o + at + 2]);
    } else {
      F2H(scale(rng), &w[o + (type == 14 ? 208 : 0)]);
    }
  }
  return w;
}

// Row-major Q2_K blocks <-> the drafter's tiled head layout (d2::Q8ToQ2K).
std::vector<std::uint8_t> TileQ2K(const std::vector<std::uint8_t>& w, int m,
                                  int k, bool untile) {
  const int nsb = k / 256;
  std::vector<std::uint8_t> o(w.size());
  for (int r = 0; r < m; ++r)
    for (int sb = 0; sb < nsb; ++sb) {
      const std::size_t row = (static_cast<std::size_t>(r) * nsb + sb) * 84;
      const std::size_t tile =
          (static_cast<std::size_t>(r / 16) * nsb + sb) * 16 * 84;
      const int rr = r % 16;
      auto map = [&](int at) -> std::size_t {  // offset in the tile
        if (at < 16)
          return 1024 + (at / 8) * 128 + rr * 8 + at % 8;
        if (at < 80)
          return ((at - 16) / 32) * 512 + rr * 32 + (at - 16) % 32;
        return 1280 + rr * 4 + (at - 80);
      };
      for (int at = 0; at < 84; ++at) {
        if (untile)
          o[row + at] = w[tile + map(at)];
        else
          o[tile + map(at)] = w[row + at];
      }
    }
  return o;
}

std::vector<float> Dequant(int type, const std::vector<std::uint8_t>& w, int m,
                           int k) {
  const int bb = BlockBytes(type), per = type == 8 ? 32 : 256;
  std::vector<float> y(static_cast<std::size_t>(m) * k);
  for (std::size_t b = 0; b < y.size() / per; ++b)
    Decode(type, &w[b * bb], &y[b * per]);
  return y;
}

double RelErr(const std::vector<float>& a, const std::vector<double>& ref) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    num += (a[i] - ref[i]) * (a[i] - ref[i]);
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / den);
}

struct Scratch {
  void* qa;
  float *qs, *xs, *xs16;
  Scratch() {
    Hip(hipMalloc(&qa, 64 * 9216));
    Hip(hipMalloc(reinterpret_cast<void**>(&qs), 64 * 9216 / 32 * 4));
    Hip(hipMalloc(reinterpret_cast<void**>(&xs), 64 * 9216 / 32 * 4));
    Hip(hipMalloc(reinterpret_cast<void**>(&xs16), 64 * 9216 / 16 * 4));
  }
};

// GemvK of `type` against the CPU product of the decoded weights and the F16
// activations; returns the relative error.
double CheckGemv(int type, int m, int k, int rows, std::mt19937& rng,
                 const Scratch& sc) {
  const auto w = RandomBlocks(type, m, k, rng);
  const auto wf = Dequant(type, w, m, k);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<_Float16> x(static_cast<std::size_t>(rows) * k);
  for (auto& v : x)
    v = static_cast<_Float16>(nd(rng));
  std::vector<double> ref(static_cast<std::size_t>(rows) * m, 0.0);
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < m; ++i) {
      double a = 0;
      for (int c = 0; c < k; ++c)
        a += static_cast<double>(wf[static_cast<std::size_t>(i) * k + c]) *
             static_cast<float>(x[static_cast<std::size_t>(r) * k + c]);
      ref[static_cast<std::size_t>(r) * m + i] = a;
    }
  void* dw;
  _Float16* dx;
  float* dy;
  Hip(hipMalloc(&dw, w.size()));
  Hip(hipMalloc(reinterpret_cast<void**>(&dx), x.size() * 2));
  Hip(hipMalloc(reinterpret_cast<void**>(&dy), ref.size() * 4));
  Hip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
  Hip(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
  if (type == 10) {
    const auto tiled = TileQ2K(w, m, k, false);
    Hip(hipMemcpy(dw, tiled.data(), w.size(), hipMemcpyHostToDevice));
  }
  const void* wp = dw;
  d2::GemvK(nullptr, type, 1, &wp, &m, k, dx, &dy, rows, sc.qa, sc.qs, sc.xs,
            sc.xs16);
  std::vector<float> y(ref.size());
  Hip(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dy);
  return RelErr(y, ref);
}

// d2::Attn against double-precision attention of every block row over the
// pinned rows of positions [0, min(pinned, lo)), the context rows [lo, pos)
// of the ring, lo = max(first, pos - window), and the S::B block rows (their
// K/V rounded to F16 like the cache); returns the largest error relative to
// the row's largest output.
template<class S>
double CheckAttn(int pos, int first, int cap, int window, std::mt19937& rng,
                 int sink = 0, int pinned = 0) {
  constexpr int B = S::B, Q = S::Q, KV = S::KV, D = d2::kHead;
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> q(B * Q), k(B * KV), v(B * KV);
  for (auto& x : q)
    x = nd(rng);
  for (auto& x : k)
    x = nd(rng);
  for (auto& x : v)
    x = nd(rng);
  std::vector<_Float16> kc(static_cast<std::size_t>(cap) * KV),
      vc(static_cast<std::size_t>(cap) * KV);
  for (auto& x : kc)
    x = static_cast<_Float16>(nd(rng));
  for (auto& x : vc)
    x = static_cast<_Float16>(nd(rng));
  const int lo = std::max(first, std::max(0, pos - window));
  const int np = std::min(pinned, lo);
  const int nctx = np + pos - lo, nkeys = nctx + B;
  auto ring_row = [&](int p) {
    return p < sink ? p : sink + (p - sink) % (cap - sink);
  };
  std::vector<double> ref(B * Q);
  for (int h = 0; h < S::H; ++h) {
    const int kvh = h / (S::H / S::KVH);
    for (int r = 0; r < B; ++r) {
      std::vector<double> sc(nkeys);
      double mx = -1e300;
      auto key = [&](int j, int d, bool val) -> double {
        if (j < nctx) {
          const std::size_t c =
              static_cast<std::size_t>(ring_row(j < np ? j : lo + j - np));
          return static_cast<float>((val ? vc : kc)[c * KV + kvh * D + d]);
        }
        const float x = (val ? v : k)[(j - nctx) * KV + kvh * D + d];
        return static_cast<float>(static_cast<_Float16>(x));
      };
      for (int j = 0; j < nkeys; ++j) {
        double a = 0;
        for (int d = 0; d < D; ++d)
          a += q[r * Q + h * D + d] * key(j, d, false);
        sc[j] = a / std::sqrt(static_cast<double>(D));
        mx = std::max(mx, sc[j]);
      }
      double z = 0;
      for (auto& x : sc)
        z += (x = std::exp(x - mx));
      for (int d = 0; d < D; ++d) {
        double o = 0;
        for (int j = 0; j < nkeys; ++j)
          o += sc[j] * key(j, d, true);
        ref[r * Q + h * D + d] = o / z;
      }
    }
  }
  float *dq, *dk, *dv, *ws;
  _Float16 *dkc, *dvc, *out;
  int* dpos;
  Hip(hipMalloc(reinterpret_cast<void**>(&dq), q.size() * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&dk), k.size() * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&dv), v.size() * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&dkc), kc.size() * 2));
  Hip(hipMalloc(reinterpret_cast<void**>(&dvc), vc.size() * 2));
  Hip(hipMalloc(reinterpret_cast<void**>(&out), B * Q * 2));
  Hip(hipMalloc(
      reinterpret_cast<void**>(&ws),
      static_cast<std::size_t>(S::H) * d2::kAttnSplits * B * (D + 2) * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&dpos), 4));
  Hip(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dk, k.data(), k.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dv, v.data(), v.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dkc, kc.data(), kc.size() * 2, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dvc, vc.data(), vc.size() * 2, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dpos, &pos, 4, hipMemcpyHostToDevice));
  d2::AttnArgs a{};
  a.q = dq;
  a.k = dk;
  a.v = dv;
  a.kc = dkc;
  a.vc = dvc;
  a.cap = cap;
  a.pos = dpos;
  a.window = window;
  a.first = first;
  a.sink = sink;
  a.pinned = pinned;
  a.ws = ws;
  a.out16 = out;
  a.nsplits = d2::AttnSplits(nkeys);
  d2::Attn<S>(nullptr, a);
  std::vector<_Float16> y(B * Q);
  Hip(hipMemcpy(y.data(), out, y.size() * 2, hipMemcpyDeviceToHost));
  double err = 0;
  for (int r = 0; r < B; ++r) {
    double big = 0, e = 0;
    for (int i = 0; i < Q; ++i) {
      big = std::max(big, std::fabs(ref[r * Q + i]));
      e = std::max(
          e, std::fabs(static_cast<float>(y[r * Q + i]) - ref[r * Q + i]));
    }
    err = std::max(err, e / big);
  }
  for (void* p : {static_cast<void*>(dq), static_cast<void*>(dk),
                  static_cast<void*>(dv), static_cast<void*>(dkc),
                  static_cast<void*>(dvc), static_cast<void*>(out),
                  static_cast<void*>(ws), static_cast<void*>(dpos)})
    (void)hipFree(p);
  return err;
}

// d2::TopK (16 and kShortlist) of random rows against a CPU sort (larger
// first, then lower id; values rounded to 1/64 for ties). Returns the
// mismatches.
int CheckTopK(int rows, int n, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> x(static_cast<std::size_t>(rows) * n);
  for (auto& v : x)
    v = std::round(nd(rng) * 64.f) / 64.f;  // ties
  float *dx, *ws, *vals;
  int* ids;
  Hip(hipMalloc(reinterpret_cast<void**>(&dx), x.size() * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&ws),
                d2::TopKWorkspace(rows, n) * sizeof(float)));
  Hip(hipMalloc(reinterpret_cast<void**>(&vals),
                static_cast<std::size_t>(rows) * d2::kShortlist * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&ids),
                static_cast<std::size_t>(rows) * d2::kShortlist * 4));
  Hip(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
  int bad = 0;
  for (const int kout : {d2::kTopK, d2::kShortlist}) {
    d2::TopK(nullptr, dx, n, n, rows, ws, vals, ids, kout);
    std::vector<float> v(static_cast<std::size_t>(rows) * kout);
    std::vector<int> id(v.size());
    Hip(hipMemcpy(v.data(), vals, v.size() * 4, hipMemcpyDeviceToHost));
    Hip(hipMemcpy(id.data(), ids, id.size() * 4, hipMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
      std::vector<int> o(static_cast<std::size_t>(n));
      for (int i = 0; i < n; ++i)
        o[i] = i;
      const float* xr = &x[static_cast<std::size_t>(r) * n];
      std::partial_sort(o.begin(), o.begin() + kout, o.end(),
                        [&](int a, int b) {
                          return xr[a] > xr[b] || (xr[a] == xr[b] && a < b);
                        });
      for (int k = 0; k < kout; ++k)
        bad += id[r * kout + k] != o[k] || v[r * kout + k] != xr[o[k]];
    }
  }
  for (void* p : {static_cast<void*>(dx), static_cast<void*>(ws),
                  static_cast<void*>(vals), static_cast<void*>(ids)})
    (void)hipFree(p);
  return bad;
}

// Dflash2Drafter::Admit and RingFirst: the host bookkeeping of a ring with
// pinned rows (Inject sets valid after Admit).
void CheckBookkeeping() {
  using D = gufo::speculative::Dflash2Drafter;
  D::State st{};
  for (auto& c : st.cap)
    c = 80;
  st.sink = 16;
  const auto inject = [&](std::size_t pos0, std::size_t n) {
    D::Admit(st, pos0, n);
    st.valid = pos0 + n;
  };
  inject(0, 10);
  REQUIRE(st.first == 0 && st.sink_valid == 10, "first %zu pinned %zu",
          st.first, st.sink_valid);
  inject(10, 100);
  REQUIRE(st.first == 0 && st.sink_valid == 16, "pinned %zu", st.sink_valid);
  // the ring keeps the last 80 - 16 positions
  REQUIRE(D::RingFirst(st, 0, 110) == 46, "ring first %zu",
          D::RingFirst(st, 0, 110));
  REQUIRE(D::RingFirst(st, 4, 50) == 0, "short context");
  // a restore that loads the pinned rows: the ring restarts, they stay
  st.first = st.valid = 500;
  st.sink_valid = 16;
  inject(500, 20);
  REQUIRE(st.first == 500 && st.sink_valid == 16, "restored first %zu %zu",
          st.first, st.sink_valid);
  REQUIRE(D::RingFirst(st, 0, 520) == 500, "restored ring first");
  // a gap after the pinned rows keeps them
  inject(700, 4);
  REQUIRE(st.first == 700 && st.sink_valid == 16, "gap keeps pinned rows");
  // a restore without them
  st.first = st.valid = 500;
  st.sink_valid = 0;
  inject(500, 20);
  REQUIRE(st.sink_valid == 0, "missing pinned rows stay missing");
  // rewriting early positions invalidates the pinned rows from there
  st.sink_valid = 16;
  inject(5, 3);
  REQUIRE(st.first == 5 && st.sink_valid == 8, "rewrite first %zu pinned %zu",
          st.first, st.sink_valid);
  // no pinned rows: the ring is the whole cap
  D::State plain{};
  for (auto& c : plain.cap)
    c = 80;
  D::Admit(plain, 0, 100);
  plain.valid = 100;
  REQUIRE(plain.sink_valid == 0 && D::RingFirst(plain, 0, 100) == 20,
          "plain ring first %zu", D::RingFirst(plain, 0, 100));
}

// d2::KvStore5 then d2::Attn through a wrapped ring with pinned rows equal the
// same rows in a ring large enough not to wrap, bit for bit: the store and the
// attention map positions to the same rows.
template<class S>
int CheckRingStore(int n, int cap, int sink, int pinned, std::mt19937& rng) {
  constexpr int B = S::B, Q = S::Q, KV = S::KV, D = d2::kHead;
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> rk(static_cast<std::size_t>(n) * KV), rv(rk.size()),
      q(B * Q), k(B * KV), v(B * KV), norm(D, 1.f);
  for (auto* x : {&rk, &rv, &q, &k, &v})
    for (auto& y : *x)
      y = nd(rng);
  const int big = n + 64;
  float *drk, *drv, *dq, *dk, *dv, *dn, *ws;
  _Float16 *kc[2], *vc[2], *out[2];
  int* dpos;
  Hip(hipMalloc(reinterpret_cast<void**>(&drk), rk.size() * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&drv), rv.size() * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&dq), q.size() * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&dk), k.size() * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&dv), v.size() * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&dn), D * 4));
  Hip(hipMalloc(
      reinterpret_cast<void**>(&ws),
      static_cast<std::size_t>(S::H) * d2::kAttnSplits * B * (D + 2) * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&dpos), 4));
  const int caps[2] = {cap, big};
  for (int i = 0; i < 2; ++i) {
    const std::size_t bytes = static_cast<std::size_t>(caps[i]) * KV * 2;
    Hip(hipMalloc(reinterpret_cast<void**>(&kc[i]), bytes));
    Hip(hipMalloc(reinterpret_cast<void**>(&vc[i]), bytes));
    Hip(hipMemset(kc[i], 0, bytes));
    Hip(hipMemset(vc[i], 0, bytes));
    Hip(hipMalloc(reinterpret_cast<void**>(&out[i]), B * Q * 2));
  }
  Hip(hipMemcpy(drk, rk.data(), rk.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMemcpy(drv, rv.data(), rv.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dk, k.data(), k.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dv, v.data(), v.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dn, norm.data(), D * 4, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dpos, &n, 4, hipMemcpyHostToDevice));
  // the ring's last cap - sink positions, the same in both
  const int first = n > cap - sink ? n - (cap - sink) : 0;
  for (int i = 0; i < 2; ++i) {
    // chunks shorter than the ring: a chunk's rows never share a ring row
    for (int p0 = 0; p0 < n; p0 += 16) {
      d2::KvStore5Args ka{};
      ka.k[0] = drk + static_cast<std::size_t>(p0) * KV;
      ka.v[0] = drv + static_cast<std::size_t>(p0) * KV;
      ka.knorm[0] = dn;
      ka.kc[0] = kc[i];
      ka.vc[0] = vc[i];
      ka.cap[0] = caps[i];
      ka.ld = KV;
      ka.pos0 = p0;
      ka.n = std::min(16, n - p0);
      ka.theta = 1e6f;
      ka.eps = 1e-5f;
      ka.layers = 1;
      ka.sink = sink;
      d2::KvStore5<S>(nullptr, ka);
    }
    d2::AttnArgs a{};
    a.q = dq;
    a.k = dk;
    a.v = dv;
    a.kc = kc[i];
    a.vc = vc[i];
    a.cap = caps[i];
    a.pos = dpos;
    a.window = 1 << 30;
    a.first = first;
    a.sink = sink;
    a.pinned = pinned;
    a.ws = ws;
    a.out16 = out[i];
    a.nsplits = d2::AttnSplits(std::min(pinned, first) + n - first + B);
    d2::Attn<S>(nullptr, a);
  }
  std::vector<std::uint16_t> y[2];
  for (int i = 0; i < 2; ++i) {
    y[i].resize(B * Q);
    Hip(hipMemcpy(y[i].data(), out[i], y[i].size() * 2, hipMemcpyDeviceToHost));
  }
  int bad = 0;
  for (std::size_t i = 0; i < y[0].size(); ++i)
    bad += y[0][i] != y[1][i];
  for (void* p : {static_cast<void*>(drk), static_cast<void*>(drv),
                  static_cast<void*>(dq), static_cast<void*>(dk),
                  static_cast<void*>(dv), static_cast<void*>(dn),
                  static_cast<void*>(ws), static_cast<void*>(dpos),
                  static_cast<void*>(kc[0]), static_cast<void*>(kc[1]),
                  static_cast<void*>(vc[0]), static_cast<void*>(vc[1]),
                  static_cast<void*>(out[0]), static_cast<void*>(out[1])})
    (void)hipFree(p);
  return bad;
}

// Dflash2Drafter::Open's GGUF header checks (they run before any weight is
// read): `Open` of a header-only GGUF fails with `want` in the error. A
// header Open accepts gets as far as the missing selector codebooks.
struct Header {
  int embd = 2304, heads = 32, kv_heads = 8, ff = 6912, block = 8;
  std::vector<std::int32_t> layers = {5, 23, 41, 48};
  std::optional<std::string_view> feature;
  std::optional<bool> causal;
  bool mrope = false, mask = true;
};

void CheckHeader(const char* name, const Header& h, std::string_view want) {
  gufo::test_fixture::GgufBuilder b;
  b.AddMetadataString("general.architecture", "dflash");
  b.AddTensor("selector_hidden.weight", {1}, gufo::core::GgmlType::kF32, 0);
  b.AddMetadataUint32("dflash.embedding_length", h.embd);
  b.AddMetadataUint32("dflash.attention.head_count", h.heads);
  b.AddMetadataUint32("dflash.attention.head_count_kv", h.kv_heads);
  b.AddMetadataUint32("dflash.feed_forward_length", h.ff);
  b.AddMetadataUint32("dflash.block_count", 5);
  b.AddMetadataUint32("dflash.block_size", h.block);
  b.AddMetadataUint32("dflash.conv_kernel_size", 2);
  b.AddMetadataUint32("dflash.conv_group_size", 16);
  b.AddMetadataUint32("dflash.selector_rank", 256);
  b.AddMetadataUint32("dflash.selector_top_k", 16);
  b.AddMetadataInt32Array("dflash.target_layers", h.layers);
  if (h.feature)
    b.AddMetadataString("dflash.target_feature", *h.feature);
  if (h.causal)
    b.AddMetadataBool("dflash.attention.causal", *h.causal);
  if (h.mrope)
    b.AddMetadataInt32Array("dflash.rope.dimension_sections", {64, 0, 0, 0});
  if (h.mask)
    b.AddMetadataInt32("tokenizer.ggml.mask_token_id", 100);
  const auto bytes = b.Build(4);
  const auto path = std::filesystem::temp_directory_path() /
                    ("dflash2_header_" + std::string(name) + ".gguf");
  {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  }
  gufo::speculative::Dflash2Drafter::Target t{};
  t.vocab = 256;
  std::string error;
  const auto d =
      gufo::speculative::Dflash2Drafter::Open(path.string(), t, &error);
  std::filesystem::remove(path);
  REQUIRE(d == nullptr && error.find(want) != std::string::npos,
          "header %s: want \"%.*s\", got \"%s\"", name,
          static_cast<int>(want.size()), want.data(), error.c_str());
}

void CheckHeaders() {
  constexpr std::string_view kAccepted = "selector codebooks";
  CheckHeader("inkling", {}, kAccepted);
  CheckHeader("stream_mean", {.feature = "stream_mean"}, kAccepted);
  CheckHeader("non_causal", {.causal = false}, kAccepted);
  CheckHeader("lfm3",
              {.embd = 2048,
               .heads = 16,
               .kv_heads = 4,
               .ff = 6144,
               .block = 16,
               .layers = {3, 7, 11, 19, 23}},
              kAccepted);
  CheckHeader("hc_mixed", {.feature = "hc_mixed"}, "target feature");
  CheckHeader("causal", {.causal = true}, "causal");
  CheckHeader("mrope", {.mrope = true}, "M-RoPE");
  CheckHeader("no_mask", {.mask = false}, "mask_token_id");
  CheckHeader("gqa8", {.embd = 2048, .heads = 16, .kv_heads = 2, .ff = 6144},
              "unsupported DFlash2 shape");
  CheckHeader("features", {.layers = {5, 23, 41}}, "unsupported DFlash2 shape");
}

}  // namespace

int main() {
  CheckHeaders();
  std::mt19937 rng(1234);
  const Scratch sc;
  // int8 activations bound the agreement (one scale per 32 values).
  struct Shape {
    int m, k;
  } shapes[] = {{576, 2304}, {2304, 6912}, {1024, 2304}, {208, 2304}};
  for (const int type : {12, 14, 10})
    for (const auto& s : shapes)
      for (const int rows : {1, 8, 40}) {
        const double e = CheckGemv(type, s.m, s.k, rows, rng, sc);
        std::printf("gemv type %d %dx%d rows %d: rel err %.2e\n", type, s.m,
                    s.k, rows, e);
        REQUIRE(e < 2e-2, "type %d %dx%d rows %d: %.3e", type, s.m, s.k, rows,
                e);
      }

  // The Q2_K head copy: its own decode matches the GEMV, and it stays close
  // enough to the Q8_0 rows to rank candidates (plain rounding of 2-bit
  // values: about a third of each row's norm).
  {
    const int m = 256, k = 2304;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::uint8_t> q8(static_cast<std::size_t>(m) * (k / 32) * 34);
    for (std::size_t o = 0; o < q8.size(); o += 34) {
      F2H(0.01f, &q8[o]);
      for (int i = 0; i < 32; ++i)
        q8[o + 2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            std::max(-127.f, std::min(127.f, std::round(40.f * nd(rng))))));
    }
    void *d8, *d2k;
    Hip(hipMalloc(&d8, q8.size()));
    Hip(hipMalloc(&d2k, static_cast<std::size_t>(m) * (k / 256) * 84));
    Hip(hipMemcpy(d8, q8.data(), q8.size(), hipMemcpyHostToDevice));
    d2::Q8ToQ2K(nullptr, d8, m, k, d2k);
    std::vector<std::uint8_t> q2(static_cast<std::size_t>(m) * (k / 256) * 84);
    Hip(hipMemcpy(q2.data(), d2k, q2.size(), hipMemcpyDeviceToHost));
    const auto a = Dequant(8, q8, m, k),
               b = Dequant(10, TileQ2K(q2, m, k, true), m, k);
    double num = 0, den = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      num += (a[i] - b[i]) * (a[i] - b[i]);
      den += a[i] * a[i];
    }
    const double e = std::sqrt(num / den);
    std::printf("q8 -> q2_k head copy: rel err %.3f\n", e);
    REQUIRE(e < 0.45, "q2_k copy rel err %.3f", e);
    (void)hipFree(d8);
    (void)hipFree(d2k);
  }
  // attention: short context, a ring wrap, the full window, a late first row
  struct At {
    int pos, first, cap;
  } ats[] = {{0, 0, 6144},    {37, 0, 6144},   {700, 0, 6144},
             {5000, 0, 6144}, {7000, 0, 6144}, {7000, 6500, 6144}};
  // Inkling 2 Mini (8 rows, a 2048 window) and LFM3 (16 rows, every
  // position)
  for (const auto& t : ats) {
    const double e =
        CheckAttn<d2::Shape2304x8>(t.pos, t.first, t.cap, 2047, rng);
    std::printf("attn 2304x8 pos %d first %d: max rel err %.2e\n", t.pos,
                t.first, e);
    REQUIRE(e < 5e-3, "attn 2304x8 pos %d first %d: %.3e", t.pos, t.first, e);
  }
  for (const auto& t : ats) {
    const double e =
        CheckAttn<d2::Shape2048x16>(t.pos, t.first, t.cap, 1 << 30, rng);
    std::printf("attn 2048x16 pos %d first %d: max rel err %.2e\n", t.pos,
                t.first, e);
    REQUIRE(e < 5e-3, "attn 2048x16 pos %d first %d: %.3e", t.pos, t.first, e);
  }
  // pinned rows (LFM3: the sequence's start kept beside a smaller ring):
  // ring past them, a restored context (only the pinned rows), partly valid
  // pinned rows, a context still inside the pinned rows
  struct Pin {
    int pos, first, sink, pinned;
  } pins[] = {{9000, 9000 - (6144 - 256), 256, 256},
              {5000, 5000, 256, 256},
              {9000, 9000 - (6144 - 256), 256, 100},
              {200, 0, 256, 200}};
  for (const auto& t : pins) {
    const double e = CheckAttn<d2::Shape2048x16>(t.pos, t.first, 6144, 1 << 30,
                                                 rng, t.sink, t.pinned);
    std::printf("attn 2048x16 pos %d first %d sink %d/%d: max rel err %.2e\n",
                t.pos, t.first, t.pinned, t.sink, e);
    REQUIRE(e < 5e-3, "attn pinned pos %d first %d: %.3e", t.pos, t.first, e);
  }
  CheckBookkeeping();
  // store and attention through a wrapped ring with pinned rows: all valid,
  // partly valid, none (and no pinned rows at all)
  struct Ring {
    int n, cap, sink, pinned;
  } rings[] = {{300, 80, 16, 16},
               {300, 80, 16, 10},
               {300, 80, 16, 0},
               {300, 80, 0, 0},
               {50, 80, 16, 16}};
  for (const auto& t : rings) {
    const int bad =
        CheckRingStore<d2::Shape2048x16>(t.n, t.cap, t.sink, t.pinned, rng);
    std::printf("ring store n %d cap %d sink %d/%d: %d of %d outputs differ\n",
                t.n, t.cap, t.pinned, t.sink, bad, 16 * d2::Shape2048x16::Q);
    REQUIRE(bad == 0, "ring store n %d sink %d/%d: %d differ", t.n, t.pinned,
            t.sink, bad);
  }
  for (const int rows : {1, 8, 24}) {
    const int bad = CheckTopK(rows, 200058, rng);
    std::printf("topk rows %d: %d mismatches\n", rows, bad);
    REQUIRE(bad == 0, "topk rows %d: %d mismatches", rows, bad);
  }
  std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASS\n", g_fail);
  return g_fail ? 1 : 0;
}
