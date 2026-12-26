// The DFlash2 drafters' kernels (rocm/dflash2_kernels.hpp) at each drafter
// Shape: the int8 WMMA GEMVs (d2::GemvK: Q4_K, Q6_K, Q2_K) against a CPU
// decode of each format, the draft-only Q8_0 -> Q2_K head copy against the
// Q8_0 rows, the batched block attention (non-causal and block-causal; four
// and eight query heads per KV head) against a CPU softmax, the top-k
// selection, the target features (stream mean and mixed read), the codebook
// row decode and the sampled selector's exact proposal masses, and the draft
// vocabulary table's scores and merge. No model: random blocks, activations
// and caches.
#include <gufo/ext/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/dflash2_kernels.hpp"
#include "tests/support/parallel_for.hpp"

namespace d2 = gufo::models::qwen4exp::d2;

namespace {

// The widest fc input of any drafter: the GEMV scratch's row capacity.
constexpr int kMaxFeat = [] {
  int m = 0;
  for (const d2::Shape& s : d2::kShapes)
    m = std::max(m, s.feat());
  return m;
}();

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
  return type == 12   ? 144
         : type == 13 ? 176
         : type == 14 ? 210
         : type == 10 ? 84
                      : 34;
}

// ggml's dequantization of one 256-value block (Q8_0: 32 values).
void Decode(int type, const std::uint8_t* b, float* y) {
  if (type == 12 || type == 13) {  // Q4_K; Q5_K: a fifth bit per value
    const float d = H2F(b), dmin = H2F(b + 2);
    const std::uint8_t* s = b + 4;
    const std::uint8_t* fifth = type == 13 ? b + 16 : nullptr;
    const std::uint8_t* q = b + (type == 13 ? 48 : 16);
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
        const int high = fifth != nullptr ? ((fifth[l] >> j) & 1) << 4 : 0;
        y[32 * j + l] =
            d * sc * (((j % 2) ? byte >> 4 : byte & 15) + high) - dmin * m;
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
    if (type == 12 || type == 13 || type == 10) {
      const int at = type == 10 ? 80 : 0;
      F2H(scale(rng), &w[o + at]);
      F2H(scale(rng), &w[o + at + 2]);
    } else {
      F2H(scale(rng), &w[o + (type == 14 ? 208 : 0)]);
    }
  }
  return w;
}

// Row-major Q2_K blocks <-> the drafter's tiled head layout (d2::HeadToQ2K).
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
  gufo::test::ParallelFor(y.size() / per, [&](std::size_t b) {
    Decode(type, &w[b * bb], &y[b * per]);
  });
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
    constexpr std::size_t kRows = d2::kMaxGemvRows;
    Hip(hipMalloc(&qa, kRows * kMaxFeat));
    Hip(hipMalloc(reinterpret_cast<void**>(&qs), kRows * kMaxFeat / 32 * 4));
    Hip(hipMalloc(reinterpret_cast<void**>(&xs), kRows * kMaxFeat / 32 * 4));
    Hip(hipMalloc(reinterpret_cast<void**>(&xs16), kRows * kMaxFeat / 16 * 4));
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
  // The activations widen once, not per product; every output keeps its
  // serial sum, so the reference bits do not depend on the threads.
  std::vector<float> xf(x.size());
  for (std::size_t c = 0; c < x.size(); ++c)
    xf[c] = static_cast<float>(x[c]);
  gufo::test::ParallelFor(static_cast<std::size_t>(m), [&](std::size_t i) {
    const float* wr = &wf[i * k];
    for (int r = 0; r < rows; ++r) {
      const float* xr = &xf[static_cast<std::size_t>(r) * k];
      double a = 0;
      for (int c = 0; c < k; ++c)
        a += static_cast<double>(wr[c]) * xr[c];
      ref[static_cast<std::size_t>(r) * m + i] = a;
    }
  });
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

// GemvK of 64 rows (Q4_K and Q6_K: kMaxGemvRows) in passes of 8, then in
// narrower passes and in wider row-invariant ones, up to whole and partial
// groups of 64 along the grid: every row's outputs must match bitwise
// (Dflash2's context passes, kInjectRows, and its batches with a sampled
// session rely on it). Returns the mismatched outputs.
int CheckGemvPasses(int type, int m, int k, std::mt19937& rng,
                    const Scratch& sc) {
  const int kRows = type == 10 ? 64 : d2::kMaxGemvRows;
  auto w = RandomBlocks(type, m, k, rng);
  if (type == 10)
    w = TileQ2K(w, m, k, false);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<_Float16> x(static_cast<std::size_t>(kRows) * k);
  for (auto& v : x)
    v = static_cast<_Float16>(nd(rng));
  void* dw;
  _Float16* dx;
  float* dy;
  Hip(hipMalloc(&dw, w.size()));
  Hip(hipMalloc(reinterpret_cast<void**>(&dx), x.size() * 2));
  Hip(hipMalloc(reinterpret_cast<void**>(&dy),
                static_cast<std::size_t>(kRows) * m * 4));
  Hip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
  Hip(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
  const void* wp = dw;
  // repeats `passes` until every row is done
  const auto run = [&](std::initializer_list<int> passes) {
    int row = 0;
    while (row < kRows)
      for (int n : passes) {
        n = std::min(n, kRows - row);
        if (n == 0)
          break;
        float* y = dy + static_cast<std::size_t>(row) * m;
        d2::GemvK(nullptr, type, 1, &wp, &m, k,
                  dx + static_cast<std::size_t>(row) * k, &y, n, sc.qa, sc.qs,
                  sc.xs, sc.xs16, false, n > 8);
        row += n;
      }
    std::vector<float> y(static_cast<std::size_t>(kRows) * m);
    Hip(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
    return y;
  };
  const auto whole = run({8});
  int bad = 0;
  for (const auto& passes : {run({1}), run({3, 5}), run({2, 6}), run({14, 18}),
                             run({21, 43}), run({7, 57}), run({16}), run({64})})
    for (std::size_t i = 0; i < whole.size(); ++i)
      bad += std::memcmp(&passes[i], &whole[i], sizeof(float)) != 0;
  if (type != 10)
    for (const auto& passes :
         {run({d2::kMaxGemvRows}), run({100, 412}), run({65, 447}),
          run({200, 57, 255}), run({128, 384})})
      for (std::size_t i = 0; i < whole.size(); ++i)
        bad += std::memcmp(&passes[i], &whole[i], sizeof(float)) != 0;
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dy);
  return bad;
}

// GemvK over rows already quantized as block_q8_1 (d2::QuantizedRows: the
// input of the target's decode projections) against the CPU product of the
// decoded weights and the activations, in one pass and in narrower ones:
// returns the relative error, or 1 when a row's outputs depend on the pass.
double CheckQuantizedRows(int type, int m, int k, std::mt19937& rng,
                          const Scratch& sc) {
  constexpr int kRows = 40;  // three 16-row tiles, the last one partial
  constexpr std::size_t kBlock = 36;  // F16 scale, F16 scale x code sum, codes
  const auto w = RandomBlocks(type, m, k, rng);
  const auto wf = Dequant(type, w, m, k);
  // A longer row stride than its blocks, as a padded row has.
  const std::size_t stride = (static_cast<std::size_t>(k) / 32 + 3) * kBlock;
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> x(static_cast<std::size_t>(kRows) * k);
  for (auto& v : x)
    v = nd(rng);
  std::vector<std::uint8_t> q(kRows * stride, 0x5A);
  for (int r = 0; r < kRows; ++r)
    for (int b = 0; b < k / 32; ++b) {
      const float* v = &x[static_cast<std::size_t>(r) * k + 32 * b];
      float amax = 0.f;
      for (int i = 0; i < 32; ++i)
        amax = std::max(amax, std::fabs(v[i]));
      std::uint8_t* block = &q[r * stride + b * kBlock];
      const float d = amax / 127.f;
      int sum = 0;
      for (int i = 0; i < 32; ++i) {
        const auto code = static_cast<std::int8_t>(std::lround(v[i] / d));
        block[4 + i] = static_cast<std::uint8_t>(code);
        sum += code;
      }
      F2H(d, block);
      F2H(d * static_cast<float>(sum), block + 2);
    }
  std::vector<double> ref(static_cast<std::size_t>(kRows) * m, 0.0);
  for (int r = 0; r < kRows; ++r)
    for (int i = 0; i < m; ++i) {
      double a = 0;
      for (int c = 0; c < k; ++c)
        a += static_cast<double>(wf[static_cast<std::size_t>(i) * k + c]) *
             x[static_cast<std::size_t>(r) * k + c];
      ref[static_cast<std::size_t>(r) * m + i] = a;
    }
  void *dw, *dq;
  float* dy;
  Hip(hipMalloc(&dw, w.size()));
  Hip(hipMalloc(&dq, q.size()));
  Hip(hipMalloc(reinterpret_cast<void**>(&dy), ref.size() * 4));
  Hip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
  Hip(hipMemcpy(dq, q.data(), q.size(), hipMemcpyHostToDevice));
  const void* wp = dw;
  const auto run = [&](std::initializer_list<int> passes) {
    int row = 0;
    while (row < kRows)
      for (int n : passes) {
        n = std::min(n, kRows - row);
        if (n == 0)
          break;
        float* y = dy + static_cast<std::size_t>(row) * m;
        d2::QuantizedRows(nullptr,
                          static_cast<const std::uint8_t*>(dq) + row * stride,
                          stride, n, k, sc.qa, sc.qs, sc.xs);
        d2::GemvK(nullptr, type, 1, &wp, &m, k, nullptr, &y, n, sc.qa, sc.qs,
                  sc.xs, sc.xs16, true, true);
        row += n;
      }
    std::vector<float> y(ref.size());
    Hip(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
    return y;
  };
  const auto whole = run({kRows});
  bool alike = true;
  for (const auto& passes :
       {run({1}), run({3, 5}), run({8}), run({7, 9}), run({16}), run({17, 23})})
    alike = alike &&
            std::memcmp(passes.data(), whole.data(), whole.size() * 4) == 0;
  (void)hipFree(dw);
  (void)hipFree(dq);
  (void)hipFree(dy);
  return alike ? RelErr(whole, ref) : 1.0;
}

// d2::Attn against double-precision attention of every block row over the
// context rows [max(first, pos - window), pos) of the ring and the 8 block
// rows (`causal`: block rows 0..r; their K/V rounded to F16 like the cache);
// returns the largest error relative to the row's largest output.
double CheckAttn(const d2::Shape& sh, int pos, int first, int cap, bool causal,
                 std::mt19937& rng) {
  constexpr int B = d2::kBlock, D = d2::kHead;
  const int Q = sh.q(), KV = sh.kv();
  const int window = 2047;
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
  const int nctx = pos - lo, nkeys = nctx + B;
  std::vector<double> ref(B * Q);
  // One (head, block row) per work item; each writes its own outputs in the
  // serial order.
  gufo::test::ParallelFor(
      static_cast<std::size_t>(sh.heads) * B, [&](std::size_t item) {
        const int h = static_cast<int>(item / B);
        const int kvh = h / (sh.heads / sh.kv_heads);
        const int r = static_cast<int>(item % B);
        // causal: block row r sees the context and block rows 0..r
        const int nk = causal ? nctx + r + 1 : nkeys;
        std::vector<double> sc(nk);
        double mx = -1e300;
        auto key = [&](int j, int d, bool val) -> double {
          if (j < nctx) {
            const std::size_t c = static_cast<std::size_t>((lo + j) % cap);
            return static_cast<float>((val ? vc : kc)[c * KV + kvh * D + d]);
          }
          const float x = (val ? v : k)[(j - nctx) * KV + kvh * D + d];
          return static_cast<float>(static_cast<_Float16>(x));
        };
        for (int j = 0; j < nk; ++j) {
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
          for (int j = 0; j < nk; ++j)
            o += sc[j] * key(j, d, true);
          ref[r * Q + h * D + d] = o / z;
        }
      });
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
      static_cast<std::size_t>(sh.heads) * d2::kAttnSplits * B * (D + 2) * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&dpos), 4));
  Hip(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dk, k.data(), k.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dv, v.data(), v.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dkc, kc.data(), kc.size() * 2, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dvc, vc.data(), vc.size() * 2, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dpos, &pos, 4, hipMemcpyHostToDevice));
  d2::AttnBatch b{};
  b.count = 1;
  d2::AttnArgs& a = b.a[0];
  a.q = dq;
  a.k = dk;
  a.v = dv;
  a.kc = dkc;
  a.vc = dvc;
  a.cap = cap;
  a.pos = dpos;
  a.window = window;
  a.first = first;
  a.ws = ws;
  a.out16 = out;
  a.nsplits = d2::AttnSplits(nkeys);
  a.causal = causal;
  d2::Attn(nullptr, sh, b);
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

// The target features of rows [row0, row0 + n), `hidden` wide, into slot
// `slot` of F16 feature rows: d2::HcMean, the mean of the four streams of
// the residual rows, or d2::MixedFeature, the mixed-read rows themselves.
double CheckFeature(int hidden, bool mixed, std::mt19937& rng) {
  const int E = hidden, F = d2::kFeatures * hidden;
  constexpr int rows = 13, row0 = 3, n = 9, slot = 3;
  const int streams = mixed ? 1 : 4;
  std::normal_distribution<float> nd(0.f, 2.f);
  std::vector<float> res(static_cast<std::size_t>(rows) * streams * E);
  for (auto& v : res)
    v = nd(rng);
  float* dr;
  _Float16* out;
  Hip(hipMalloc(reinterpret_cast<void**>(&dr), res.size() * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&out),
                static_cast<std::size_t>(n) * F * 2));
  Hip(hipMemset(out, 0, static_cast<std::size_t>(n) * F * 2));
  Hip(hipMemcpy(dr, res.data(), res.size() * 4, hipMemcpyHostToDevice));
  if (mixed)
    d2::MixedFeature(nullptr, E, dr, row0, n, out, F, slot);
  else
    d2::HcMean(nullptr, E, dr, row0, n, out, F, slot);
  std::vector<_Float16> y(static_cast<std::size_t>(n) * F);
  Hip(hipMemcpy(y.data(), out, y.size() * 2, hipMemcpyDeviceToHost));
  double err = 0;
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < E; ++c) {
      double m = 0;
      for (int st = 0; st < streams; ++st)
        m += res[(static_cast<std::size_t>(row0 + r) * streams + st) * E + c];
      m /= streams;
      const float g =
          static_cast<float>(y[static_cast<std::size_t>(r) * F + slot * E + c]);
      err = std::max(err, std::fabs(g - m) / (1 + std::fabs(m)));
      // the other slots stay untouched
      if (static_cast<float>(y[static_cast<std::size_t>(r) * F + c]) != 0.f)
        err = 1;
    }
  (void)hipFree(dr);
  (void)hipFree(out);
  return err;
}

// d2::DequantRows256 of Q4_K and Q6_K rows (one superblock each) against
// ggml's decode.
double CheckDequantRows(int type, std::mt19937& rng) {
  const int rows = 50;
  const auto w = RandomBlocks(type, rows, 256, rng);
  const auto ref = Dequant(type, w, rows, 256);
  const std::vector<int> ids = {7, 0, 49, 7, 23};
  void* dw;
  int* di;
  float* dy;
  Hip(hipMalloc(&dw, w.size()));
  Hip(hipMalloc(reinterpret_cast<void**>(&di), ids.size() * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&dy), ids.size() * 256 * 4));
  Hip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
  Hip(hipMemcpy(di, ids.data(), ids.size() * 4, hipMemcpyHostToDevice));
  d2::DequantRows256(nullptr, type, dw, di, static_cast<int>(ids.size()), dy);
  std::vector<float> y(ids.size() * 256);
  Hip(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
  double err = 0;
  for (std::size_t i = 0; i < ids.size(); ++i)
    for (int c = 0; c < 256; ++c) {
      const double r = ref[static_cast<std::size_t>(ids[i]) * 256 + c];
      err = std::max(err, std::fabs(y[i * 256 + c] - r) / (1 + std::fabs(r)));
    }
  (void)hipFree(dw);
  (void)hipFree(di);
  (void)hipFree(dy);
  return err;
}

// d2::Select's sampled proposals: per draft, the 16 masses sum to 2^24,
// the drawn candidate is where the running mass passes u * 2^24, and its
// confidence is its mass; greedy picks are candidates whose confidence, in
// (0, 1], is the head's. The head's confidence ignores the sampling controls:
// the first position, whose scores do not depend on a draw, has the same one
// at every temperature. Returns the violations.
int CheckSelect(std::mt19937& rng) {
  constexpr int K = d2::kTopK, R = d2::kRank, N = 7;
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> uni(0.f, 1.f);
  std::vector<float> vals(N * K), hid(N * R), sf(N * K * R), pf(N * K * R),
      pa(R);
  std::vector<int> ids(N * K);
  for (int j = 0; j < N; ++j)
    for (int c = 0; c < K; ++c) {
      vals[j * K + c] = 20.f - 0.7f * c + 0.5f * nd(rng);
      ids[j * K + c] = 1000 * j + 37 * c + 5;
    }
  for (auto* v : {&hid, &sf, &pf, &pa})
    for (auto& x : *v)
      x = 0.1f * nd(rng);
  auto up = [](const auto& v) {
    void* p;
    Hip(hipMalloc(&p, v.size() * sizeof(v[0])));
    Hip(hipMemcpy(p, v.data(), v.size() * sizeof(v[0]), hipMemcpyHostToDevice));
    return p;
  };
  void *dv = up(vals), *di = up(ids), *dh = up(hid), *ds = up(sf), *dp = up(pf),
       *da = up(pa);
  // The results land in host memory, as the drafter reads them.
  struct Results {
    int tok[N];
    float conf[N], head[N];
    int candidates[N * K];
    unsigned mass[N * K];
  };
  Results* out;
  Hip(hipHostMalloc(reinterpret_cast<void**>(&out), sizeof(Results),
                    hipHostMallocMapped | hipHostMallocCoherent));
  int bad = 0;
  float first = 0.f;
  for (const float temp : {0.f, 0.6f, 1.f, 1.5f}) {
    d2::SelectBatch b{};
    b.count = 1;
    d2::SelectSeq& q = b.seq[0];
    q.vals = static_cast<const float*>(dv);
    q.ids = static_cast<const int*>(di);
    q.hid = static_cast<const float*>(dh);
    q.sf = static_cast<const float*>(ds);
    q.pf = static_cast<const float*>(dp);
    q.pa = static_cast<const float*>(da);
    q.tokens = out->tok;
    q.conf = out->conf;
    q.head = out->head;
    q.candidates = out->candidates;
    q.mass = out->mass;
    q.n = N;
    q.temperature = temp;
    q.top_p = temp == 1.f ? 0.9f : 1.f;
    q.min_p = temp == 1.5f ? 0.05f : 0.f;
    for (float& u : q.u)
      u = uni(rng);
    std::memset(out, 0x5A, sizeof(Results));
    d2::Select(nullptr, 0.f, b);
    Hip(hipStreamSynchronize(nullptr));
    const auto& tok = out->tok;
    const auto& conf = out->conf;
    const auto& mass = out->mass;
    bad += !std::equal(ids.begin(), ids.end(), out->candidates);
    if (temp == 0.f)
      first = out->head[0];
    bad += out->head[0] != first;
    for (int j = 0; j < N; ++j) {
      int pick = -1;
      for (int c = 0; c < K; ++c)
        if (ids[j * K + c] == tok[j])
          pick = c;
      bad += pick < 0;
      if (pick < 0)
        continue;
      if (temp == 0.f) {
        bad += !(conf[j] > 0.f && conf[j] <= 1.f) || conf[j] != out->head[j];
        continue;
      }
      std::uint64_t total = 0, before = 0;
      for (int c = 0; c < K; ++c) {
        if (c < pick)
          before += mass[j * K + c];
        total += mass[j * K + c];
      }
      const auto draw = std::min<std::uint64_t>(
          static_cast<std::uint64_t>(q.u[j] * 16777216.f), 16777215);
      bad += total != (1u << 24);
      bad += !(draw >= before && draw < before + mass[j * K + pick]);
      bad += conf[j] != static_cast<float>(mass[j * K + pick]) / 16777216.f;
    }
  }
  for (void* p : {dv, di, dh, ds, dp, da})
    (void)hipFree(p);
  (void)hipHostFree(out);
  return bad;
}

}  // namespace

// The draft vocabulary's table: exact Q8_0 scores of each session's table
// rows, then the 16 best of a row's shortlist and its table.
// `m` head rows of `k` in Q8_0 (type 8: Gaussian int8 codes, scale 0.01) or
// Q6_K (14: random codes and scales), and their format for the kernels.
std::vector<std::uint8_t> HeadRows(int type, int m, int k, std::mt19937& rng) {
  if (type == 14)
    return RandomBlocks(14, m, k, rng);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<std::uint8_t> q8(static_cast<std::size_t>(m) * (k / 32) * 34);
  for (std::size_t o = 0; o < q8.size(); o += 34) {
    // Below 2^-7: the head also converts to the planar layout.
    F2H(0.005f, &q8[o]);
    for (int i = 0; i < 32; ++i)
      q8[o + 2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(
          std::max(-127.f, std::min(127.f, std::round(40.f * nd(rng))))));
  }
  return q8;
}
d2::RowFormat HeadFormat(int type) {
  return type == 14 ? d2::RowFormat::kQ6_K : d2::RowFormat::kQ8_0;
}

int CheckTable(const d2::Shape& sh, int type, std::mt19937& rng) {
  const int vocab = 2048, k = sh.embd, rows = 5;
  std::normal_distribution<float> nd(0.f, 1.f);
  const std::vector<std::uint8_t> q8 = HeadRows(type, vocab, k, rng);
  const std::vector<float> rowv = Dequant(type, q8, vocab, k);
  std::vector<_Float16> h(static_cast<std::size_t>(rows) * k);
  for (auto& x : h)
    x = static_cast<_Float16>(nd(rng));
  // rows 0..2: session 0 (3 table rows); rows 3..4: session 1 (40 rows)
  std::vector<int> t0 = {1500, 1700, 2000}, t1;
  for (int i = 0; i < 40; ++i)
    t1.push_back(1024 + 13 * i);
  std::vector<float> lv(static_cast<std::size_t>(rows) * d2::kShortlist);
  std::vector<int> li(lv.size());
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < d2::kShortlist; ++c) {
      li[r * d2::kShortlist + c] = (r * 97 + c * 11) % 1024;
      lv[r * d2::kShortlist + c] = 3.f * nd(rng);
    }
  const auto dot = [&](int id, int r) {
    double acc = 0;
    for (int c = 0; c < k; ++c)
      acc += rowv[static_cast<std::size_t>(id) * k + c] *
             static_cast<float>(h[static_cast<std::size_t>(r) * k + c]);
    return acc;
  };
  void *dq8, *dh, *dt0, *dt1, *dtab, *dlv, *dli, *dv, *di;
  Hip(hipMalloc(&dq8, q8.size()));
  Hip(hipMalloc(&dh, h.size() * 2));
  Hip(hipMalloc(&dt0, t0.size() * 4));
  Hip(hipMalloc(&dt1, t1.size() * 4));
  Hip(hipMalloc(&dtab, static_cast<std::size_t>(rows) * d2::kTableRows * 4));
  Hip(hipMalloc(&dlv, lv.size() * 4));
  Hip(hipMalloc(&dli, li.size() * 4));
  Hip(hipMalloc(&dv, rows * d2::kTopK * 4));
  Hip(hipMalloc(&di, rows * d2::kTopK * 4));
  Hip(hipMemcpy(dq8, q8.data(), q8.size(), hipMemcpyHostToDevice));
  Hip(hipMemcpy(dh, h.data(), h.size() * 2, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dt0, t0.data(), t0.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dt1, t1.data(), t1.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dlv, lv.data(), lv.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMemcpy(dli, li.data(), li.size() * 4, hipMemcpyHostToDevice));
  d2::TableBatch tb{};
  tb.seq[0] = {static_cast<const int*>(dt0), 3, 0, 3};
  tb.seq[1] = {static_cast<const int*>(dt1), 40, 3, 2};
  tb.count = 2;
  d2::RescoreTable(nullptr, sh, dq8, HeadFormat(type), false,
                   static_cast<const _Float16*>(dh), tb,
                   static_cast<float*>(dtab));
  d2::Top16OfListTable(nullptr, static_cast<const float*>(dlv),
                       static_cast<const int*>(dli),
                       static_cast<const float*>(dtab), tb, rows,
                       static_cast<float*>(dv), static_cast<int*>(di));
  std::vector<float> tab(static_cast<std::size_t>(rows) * d2::kTableRows),
      gv(rows * d2::kTopK);
  std::vector<int> gi(gv.size());
  Hip(hipMemcpy(tab.data(), dtab, tab.size() * 4, hipMemcpyDeviceToHost));
  int bad = 0;
  if (type == 8 || qwen4exp_mmq_q6_Kp_convertible(dq8, vocab, k) != 0) {
    // The planar head (qwen4exp_mmq_{q8_0p,q6_Kp}_convert) rescores bit for
    // bit.
    void *dp, *dtab_p, *dlist, *dlist_p;
    const std::size_t list = static_cast<std::size_t>(rows) * d2::kShortlist;
    Hip(hipMalloc(&dp, q8.size()));
    Hip(hipMalloc(&dtab_p, tab.size() * 4));
    Hip(hipMalloc(&dlist, list * 4));
    Hip(hipMalloc(&dlist_p, list * 4));
    Hip(hipMemcpy(dp, q8.data(), q8.size(), hipMemcpyHostToDevice));
    if ((type == 8 ? qwen4exp_mmq_q8_0p_convert(dp, vocab, k, nullptr)
                   : qwen4exp_mmq_q6_Kp_convert(dp, vocab, k, nullptr)) != 0)
      ++bad;
    d2::RescoreTable(nullptr, sh, dp, HeadFormat(type), true,
                     static_cast<const _Float16*>(dh), tb,
                     static_cast<float*>(dtab_p));
    d2::Rescore(nullptr, sh, dq8, HeadFormat(type), false,
                static_cast<const _Float16*>(dh), static_cast<const int*>(dli),
                rows, static_cast<float*>(dlist));
    d2::Rescore(nullptr, sh, dp, HeadFormat(type), true,
                static_cast<const _Float16*>(dh), static_cast<const int*>(dli),
                rows, static_cast<float*>(dlist_p));
    std::vector<float> tp(tab.size()), la(list), lb(list);
    Hip(hipMemcpy(tp.data(), dtab_p, tp.size() * 4, hipMemcpyDeviceToHost));
    Hip(hipMemcpy(la.data(), dlist, list * 4, hipMemcpyDeviceToHost));
    Hip(hipMemcpy(lb.data(), dlist_p, list * 4, hipMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
      const std::size_t used = r < 3 ? t0.size() : t1.size();
      for (std::size_t c = 0; c < used; ++c) {
        const std::size_t i = static_cast<std::size_t>(r) * d2::kTableRows + c;
        if (std::memcmp(&tp[i], &tab[i], 4) != 0)
          ++bad;
      }
    }
    if (std::memcmp(la.data(), lb.data(), list * 4) != 0)
      ++bad;
    for (void* q : {dp, dtab_p, dlist, dlist_p})
      Hip(hipFree(q));
  }
  Hip(hipMemcpy(gv.data(), dv, gv.size() * 4, hipMemcpyDeviceToHost));
  Hip(hipMemcpy(gi.data(), di, gi.size() * 4, hipMemcpyDeviceToHost));
  for (int r = 0; r < rows; ++r) {
    const auto& t = r < 3 ? t0 : t1;
    std::vector<std::pair<float, int>> all;
    for (int c = 0; c < d2::kShortlist; ++c)
      all.emplace_back(lv[r * d2::kShortlist + c], li[r * d2::kShortlist + c]);
    for (std::size_t c = 0; c < t.size(); ++c) {
      const double ref = dot(t[c], r);
      const float got = tab[static_cast<std::size_t>(r) * d2::kTableRows + c];
      if (std::fabs(got - ref) > 1e-3 * (1 + std::fabs(ref)))
        ++bad;
      all.emplace_back(got, t[c]);
    }
    std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) {
      return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    for (int j = 0; j < d2::kTopK; ++j)
      if (gi[r * d2::kTopK + j] != all[j].second ||
          gv[r * d2::kTopK + j] != all[j].first)
        ++bad;
  }
  for (void* p : {dq8, dh, dt0, dt1, dtab, dlv, dli, dv, di})
    (void)hipFree(p);
  return bad;
}

int main() {
  std::mt19937 rng(1234);
  const Scratch sc;
  // int8 activations bound the agreement (one scale per 32 values). Every
  // drafter matrix's shape (rows x inputs), each once.
  struct Mat {
    int m, k;
    bool operator==(const Mat&) const = default;
  };
  std::vector<Mat> shapes;
  for (const d2::Shape& d : d2::kShapes)
    for (const Mat t :
         {Mat{d.conv_coef(), d.embd}, Mat{d.ff, d.embd}, Mat{d.embd, d.ff},
          Mat{d.kv(), d.embd}, Mat{d.q(), d.embd}, Mat{d.embd, d.q()},
          Mat{d2::kRank, d.embd}, Mat{d.embd, d.feat()}})
      if (std::find(shapes.begin(), shapes.end(), t) == shapes.end())
        shapes.push_back(t);
  const auto gemv = [&](int type, const std::vector<Mat>& mats) {
    for (const auto& s : mats)
      for (const int rows : {1, 8, 12, 40}) {
        const double e = CheckGemv(type, s.m, s.k, rows, rng, sc);
        std::printf("gemv type %d %dx%d rows %d: rel err %.2e\n", type, s.m,
                    s.k, rows, e);
        REQUIRE(e < 2e-2, "type %d %dx%d rows %d: %.3e", type, s.m, s.k, rows,
                e);
      }
  };
  // Passes of up to 8 rows and row-invariant ones round each row alike.
  const auto passes = [&](int type, const std::vector<Mat>& mats) {
    for (const auto& s : mats) {
      const int bad = CheckGemvPasses(type, s.m, s.k, rng, sc);
      REQUIRE(bad == 0, "type %d %dx%d: %d outputs depend on the pass", type,
              s.m, s.k, bad);
    }
  };
  for (const int type : {12, 14, 10})
    gemv(type, shapes);
  for (const int type : {12, 14, 10})
    passes(type, shapes);
  // The target's decode projections read their stored Q4_K, Q5_K and Q6_K
  // rows through the same GEMV (the linear-attention and attention inputs,
  // the output projections, and an odd count of row tiles and of 256-value
  // blocks): Q5_K, which no drafter stores, and rows the target quantized
  // (block_q8_1), which give the same agreement and each row the same
  // outputs in a pass of any width.
  const std::vector<Mat> target = {
      {12288, 2048}, {9216, 2048}, {2048, 4096}, {272, 2304}};
  gemv(13, target);
  passes(13, target);
  for (const int type : {12, 13, 14})
    for (const auto& s : target) {
      const double e = CheckQuantizedRows(type, s.m, s.k, rng, sc);
      std::printf("gemv type %d %dx%d of Q8_1 rows: rel err %.2e\n", type, s.m,
                  s.k, e);
      REQUIRE(e < 2e-2, "type %d %dx%d of Q8_1 rows: %.3e", type, s.m, s.k, e);
    }

  // The Q2_K head copy, from Q8_0 and from Q6_K head rows: its own decode
  // matches the GEMV, and it stays close enough to the head rows to rank
  // candidates (plain rounding of 2-bit values: about a third of each row's
  // norm).
  for (const int type : {8, 14})
    for (const d2::Shape& d : d2::kShapes) {
      const int m = 256, k = d.embd;
      const std::vector<std::uint8_t> q8 = HeadRows(type, m, k, rng);
      void *d8, *d2k;
      Hip(hipMalloc(&d8, q8.size()));
      Hip(hipMalloc(&d2k, static_cast<std::size_t>(m) * (k / 256) * 84));
      Hip(hipMemcpy(d8, q8.data(), q8.size(), hipMemcpyHostToDevice));
      d2::HeadToQ2K(nullptr, d8, HeadFormat(type), m, k, d2k);
      std::vector<std::uint8_t> q2(static_cast<std::size_t>(m) * (k / 256) *
                                   84);
      Hip(hipMemcpy(q2.data(), d2k, q2.size(), hipMemcpyDeviceToHost));
      const auto a = Dequant(type, q8, m, k),
                 b = Dequant(10, TileQ2K(q2, m, k, true), m, k);
      double num = 0, den = 0;
      for (std::size_t i = 0; i < a.size(); ++i) {
        num += (a[i] - b[i]) * (a[i] - b[i]);
        den += a[i] * a[i];
      }
      const double e = std::sqrt(num / den);
      std::printf("type %d -> q2_k head copy, %d wide: rel err %.3f\n", type, k,
                  e);
      REQUIRE(e < 0.45, "q2_k copy of type %d, %d wide: rel err %.3f", type, k,
              e);
      (void)hipFree(d8);
      (void)hipFree(d2k);
    }
  for (const int type : {8, 14})
    for (const d2::Shape& d : d2::kShapes) {
      const int bad = CheckTable(d, type, rng);
      std::printf("draft vocabulary table, type %d, %d wide: %d mismatches\n",
                  type, d.embd, bad);
      REQUIRE(bad == 0, "table type %d, %d wide: %d mismatches", type, d.embd,
              bad);
    }
  // The anchor row of each embedding format: Q8_0, Q6_K and BF16 rows.
  for (const d2::Shape& d : d2::kShapes)
    for (const int type : {8, 14, 30}) {
      const int vocab = 64, k = d.embd, id = 37;
      std::vector<std::uint8_t> rows;
      std::vector<float> ref(static_cast<std::size_t>(vocab) * k);
      if (type == 30) {
        std::normal_distribution<float> nd(0.f, 1.f);
        rows.resize(ref.size() * 2);
        for (std::size_t i = 0; i < ref.size(); ++i) {
          std::uint32_t bits;
          const float f = nd(rng);
          std::memcpy(&bits, &f, 4);
          const auto b16 = static_cast<std::uint16_t>(bits >> 16);
          std::memcpy(&rows[2 * i], &b16, 2);
          bits = static_cast<std::uint32_t>(b16) << 16;
          std::memcpy(&ref[i], &bits, 4);
        }
      } else {
        rows = HeadRows(type, vocab, k, rng);
        ref = Dequant(type, rows, vocab, k);
      }
      void *drows, *did, *dx;
      Hip(hipMalloc(&drows, rows.size()));
      Hip(hipMalloc(&did, 4));
      Hip(hipMalloc(&dx, static_cast<std::size_t>(k) * 4));
      Hip(hipMemcpy(drows, rows.data(), rows.size(), hipMemcpyHostToDevice));
      Hip(hipMemcpy(did, &id, 4, hipMemcpyHostToDevice));
      d2::EmbedRow(nullptr, d, drows,
                   type == 30 ? d2::RowFormat::kBF16 : HeadFormat(type),
                   static_cast<const int*>(did), static_cast<float*>(dx));
      std::vector<float> x(k);
      Hip(hipMemcpy(x.data(), dx, x.size() * 4, hipMemcpyDeviceToHost));
      int bad = 0;
      for (int c = 0; c < k; ++c)
        bad += x[c] != ref[static_cast<std::size_t>(id) * k + c];
      std::printf("embedding row, type %d, %d wide: %d mismatches\n", type, k,
                  bad);
      REQUIRE(bad == 0, "embedding row type %d, %d wide: %d mismatches", type,
              k, bad);
      for (void* p : {drows, did, dx})
        (void)hipFree(p);
    }
  // attention: short context, a ring wrap, the full window, a late first row
  struct At {
    int pos, first, cap;
  } ats[] = {{0, 0, 6144},    {37, 0, 6144},   {700, 0, 6144},
             {5000, 0, 6144}, {7000, 0, 6144}, {7000, 6500, 6144},
             {9000, 0, 2112}};
  for (const d2::Shape& d : d2::kShapes)
    for (const bool causal : {false, true})
      for (const auto& t : ats) {
        const double e = CheckAttn(d, t.pos, t.first, t.cap, causal, rng);
        std::printf(
            "attn %d/%d heads pos %d first %d causal %d: max rel err "
            "%.2e\n",
            d.heads, d.kv_heads, t.pos, t.first, causal, e);
        REQUIRE(e < 5e-3, "attn %d/%d heads pos %d first %d causal %d: %.3e",
                d.heads, d.kv_heads, t.pos, t.first, causal, e);
      }
  for (const int rows : {1, 8, 24}) {
    const int bad = CheckTopK(rows, 248320, rng);
    std::printf("topk rows %d: %d mismatches\n", rows, bad);
    REQUIRE(bad == 0, "topk rows %d: %d mismatches", rows, bad);
  }
  for (const d2::Shape& d : d2::kShapes)
    for (const bool mixed : {false, true}) {
      const double e = CheckFeature(d.embd, mixed, rng);
      std::printf("%s feature, %d wide: max rel err %.2e\n",
                  mixed ? "mixed" : "stream mean", d.embd, e);
      REQUIRE(e < 2e-3, "%s feature %d wide: %.3e",
              mixed ? "mixed" : "stream mean", d.embd, e);
    }
  for (const int type : {12, 14}) {
    const double e = CheckDequantRows(type, rng);
    std::printf("dequant rows type %d: max rel err %.2e\n", type, e);
    REQUIRE(e < 1e-5, "dequant rows type %d: %.3e", type, e);
  }
  {
    const int bad = CheckSelect(rng);
    std::printf("select: %d violations\n", bad);
    REQUIRE(bad == 0, "select: %d violations", bad);
  }
  std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASS\n", g_fail);
  return g_fail ? 1 : 0;
}
