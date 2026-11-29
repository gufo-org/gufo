// DSpark drafter kernels on random data, no model needed.
//
// Block attention against a double-precision reference. The proposal head's
// sketch route against the dense route, on random
// weights: every row RescoreArgmax rebuilds must equal the dense logit bit
// for bit, every other row keeps its sketched logit, the argmax must match,
// and an infinite margin must reproduce the dense head (token, confidence and
// every logit). No model needed.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "src/models/inkling2/hip/dspark.hpp"

namespace dsp = gufo::models::inkling2::dsp;

namespace {

int failures = 0;

void Ck(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}
void Expect(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}
template<class T>
T* Dev(const std::vector<T>& h) {
  T* p = nullptr;
  Ck(hipMalloc(reinterpret_cast<void**>(&p), h.size() * sizeof(T)), "malloc");
  Ck(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice),
     "upload");
  return p;
}
template<class T>
T* Dev(std::size_t n) {
  T* p = nullptr;
  Ck(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)), "malloc");
  Ck(hipMemset(p, 0, n * sizeof(T)), "memset");
  return p;
}
template<class T>
std::vector<T> Host(const T* d, std::size_t n) {
  std::vector<T> h(n);
  Ck(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost), "download");
  return h;
}
std::uint32_t Bits(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

}  // namespace

int main() {
  // Block attention against a double-precision reference: global and window
  // layers, cache rings that wrap, splits of a few keys and of many.
  {
    struct Case {
      int cap, pos, window, first;
    };
    std::mt19937 g(7);
    std::normal_distribution<float> n01(0.f, 1.f);
    for (const Case c :
         {Case{4096, 0, 0, 0}, Case{4096, 37, 0, 0}, Case{4096, 2000, 0, 0},
          Case{4096, 2000, 0, 900}, Case{1100, 3000, 1024, 0},
          Case{1100, 1050, 1024, 0}}) {
      std::vector<_Float16> hk(static_cast<std::size_t>(c.cap) * 1024),
          hv(hk.size());
      for (auto& x : hk)
        x = static_cast<_Float16>(n01(g));
      for (auto& x : hv)
        x = static_cast<_Float16>(n01(g));
      std::vector<float> hq(8 * 3072), hkb(8 * 1024), hvb(8 * 1024);
      for (auto& x : hq)
        x = 2.f * n01(g);
      for (auto& x : hkb)
        x = static_cast<float>(static_cast<_Float16>(n01(g)));
      for (auto& x : hvb)
        x = static_cast<float>(static_cast<_Float16>(n01(g)));
      auto* kc = Dev(hk);
      auto* vc = Dev(hv);
      auto* q = Dev(hq);
      auto* k = Dev(hkb);
      auto* v = Dev(hvb);
      auto* ws =
          Dev<float>(static_cast<std::size_t>(24) * dsp::kAttnSplits * 8 * 130);
      auto* out = Dev<_Float16>(8 * 3072);
      auto* pos = Dev(std::vector<int>{c.pos});
      const int lo =
          std::max(c.first, c.window ? std::max(0, c.pos - c.window) : 0);
      double worst = 0;
      for (const int ns : {2, 7, dsp::kAttnSplits}) {
        dsp::AttnArgs aa{};
        aa.q = q;
        aa.k = k;
        aa.v = v;
        aa.kc = kc;
        aa.vc = vc;
        aa.cap = c.cap;
        aa.pos = pos;
        aa.window = c.window;
        aa.first = c.first;
        aa.ws = ws;
        aa.out16 = out;
        aa.nsplits = ns;
        dsp::Attn(nullptr, aa);
        Ck(hipDeviceSynchronize(), "attn");
        const auto got = Host(out, 8 * 3072);
        for (int h = 0; h < 24; ++h)
          for (int r = 0; r < 8; ++r) {
            const int kvh = h / 3;
            std::vector<double> sc;
            std::vector<const _Float16*> vr16;
            std::vector<const float*> vr32;
            auto dot16 = [&](const _Float16* kp) {
              double d = 0;
              for (int i = 0; i < 128; ++i)
                d += static_cast<double>(hq[r * 3072 + h * 128 + i]) *
                     static_cast<double>(kp[i]);
              return d / std::sqrt(128.0);
            };
            for (int j = lo; j < c.pos; ++j) {
              const std::size_t row =
                  static_cast<std::size_t>(j % c.cap) * 1024 + kvh * 128;
              sc.push_back(dot16(&hk[row]));
              vr16.push_back(&hv[row]);
            }
            for (int b2 = 0; b2 < 8; ++b2) {
              double d = 0;
              for (int i = 0; i < 128; ++i)
                d += static_cast<double>(hq[r * 3072 + h * 128 + i]) *
                     hkb[b2 * 1024 + kvh * 128 + i];
              sc.push_back(d / std::sqrt(128.0));
              vr32.push_back(&hvb[b2 * 1024 + kvh * 128]);
            }
            const double mx = *std::max_element(sc.begin(), sc.end());
            double z = 0;
            std::vector<double> o(128, 0.0);
            for (std::size_t j = 0; j < sc.size(); ++j) {
              const double p = std::exp(sc[j] - mx);
              z += p;
              for (int i = 0; i < 128; ++i)
                o[i] +=
                    p * (j < vr16.size()
                             ? static_cast<double>(vr16[j][i])
                             : static_cast<double>(vr32[j - vr16.size()][i]));
            }
            for (int i = 0; i < 128; ++i)
              worst = std::max(
                  worst,
                  std::fabs(o[i] / z -
                            static_cast<double>(got[r * 3072 + h * 128 + i])));
          }
      }
      std::printf(
          "attention cap %d pos %d window %d first %d: max error %.2e\n", c.cap,
          c.pos, c.window, c.first, worst);
      Expect(worst < 4e-3, "attention matches the reference");
      for (void* p : {static_cast<void*>(kc), static_cast<void*>(vc),
                      static_cast<void*>(q), static_cast<void*>(k),
                      static_cast<void*>(v), static_cast<void*>(ws),
                      static_cast<void*>(out), static_cast<void*>(pos)})
        (void)hipFree(p);
    }
  }
  constexpr int R = 4096, K = dsp::kEmbd, nb = K / 32;
  std::mt19937 rng(1234);
  std::normal_distribution<float> nd(0.f, 1.f);
  // Q8_0 head rows with per-block scales spread like a real LM head
  std::vector<std::uint8_t> head(static_cast<std::size_t>(R) * nb * 34);
  for (int r = 0; r < R; ++r)
    for (int b = 0; b < nb; ++b) {
      std::uint8_t* blk = &head[(static_cast<std::size_t>(r) * nb + b) * 34];
      const _Float16 d =
          static_cast<_Float16>(0.0004f * std::exp(0.4f * nd(rng)));
      std::memcpy(blk, &d, 2);
      for (int k = 0; k < 32; ++k)
        blk[2 + k] = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            std::lround(std::fmax(-127.f, std::fmin(127.f, 40.f * nd(rng))))));
    }
  std::vector<std::int8_t> pt(static_cast<std::size_t>(256) * R);
  for (auto& v : pt)
    v = static_cast<std::int8_t>(
        std::lround(std::fmax(-127.f, std::fmin(127.f, 30.f * nd(rng)))));
  std::vector<float> ps(R), cb(R);
  for (int r = 0; r < R; ++r) {
    ps[r] = 0.002f * std::exp(0.3f * nd(rng));
    cb[r] = 0.5f * nd(rng);
  }
  auto* d_head = Dev(head);
  auto* d_pt = Dev(pt);
  auto* d_ps = Dev(ps);
  auto* d_cb = Dev(cb);
  void* d_sketch = nullptr;
  Ck(hipMalloc(&d_sketch, dsp::Sketch2Bytes(R)), "malloc");
  dsp::BuildSketch2(nullptr, d_head, R, d_sketch);

  for (const int nrows : {8, 16}) {
    std::vector<_Float16> x(static_cast<std::size_t>(nrows) * K);
    for (auto& v : x)
      v = static_cast<_Float16>(40.f * nd(rng));
    auto* d_x = Dev(x);
    auto* d_qa = Dev<char>(static_cast<std::size_t>(64) * 9216);
    auto* d_qs = Dev<float>(static_cast<std::size_t>(64) * 9216 / 32);
    auto* base_d = Dev<float>(static_cast<std::size_t>(nrows) * R);
    auto* base_s = Dev<float>(static_cast<std::size_t>(nrows) * R);
    dsp::Gemv8(nullptr, d_head, R, K, d_x, base_d, nrows, d_qa, d_qs);
    dsp::SketchGemv(nullptr, d_sketch, R, d_x, base_s, nrows, d_qa, d_qs);
    {
      const auto bd = Host(base_d, static_cast<std::size_t>(nrows) * R);
      const auto bs = Host(base_s, static_cast<std::size_t>(nrows) * R);
      double err = 0, mag = 0;
      for (std::size_t i = 0; i < bd.size(); ++i) {
        err += std::fabs(bd[i] - bs[i]);
        mag += std::fabs(bd[i]);
      }
      std::printf("nrows %d: mean |dense| %.3f, mean sketch error %.3f\n",
                  nrows, mag / bd.size(), err / bd.size());
    }
    for (const int count : {1, 2}) {
      for (const float margin :
           {10.f, 40.f, std::numeric_limits<float>::infinity()}) {
        // rows gr = 1, 1 + count (sessions of one batch share pt)
        std::vector<float> lat(static_cast<std::size_t>(count) * 1024);
        for (auto& v : lat)
          v = std::tanh(nd(rng));
        auto* d_lat = Dev(lat);
        auto* ld = Dev<float>(static_cast<std::size_t>(count) * R);
        auto* ls = Dev<float>(static_cast<std::size_t>(count) * R);
        auto* lra = Dev<float>(static_cast<std::size_t>(count) * R);
        dsp::LrBatch bd{}, bs{};
        bd.count = bs.count = count;
        for (int c = 0; c < count; ++c) {
          const int gr = 1 + c * (nrows > 8 ? 8 : 0) + (nrows > 8 ? 0 : c);
          bd.base[c] = base_d + static_cast<std::size_t>(gr) * R;
          bs.base[c] = base_s + static_cast<std::size_t>(gr) * R;
          bd.lat[c] = bs.lat[c] = d_lat + c * 1024;
          bd.out[c] = ld + static_cast<std::size_t>(c) * R;
          bs.out[c] = ls + static_cast<std::size_t>(c) * R;
          bs.acc[c] = lra + static_cast<std::size_t>(c) * R;
        }
        dsp::LrLogits8Batch(nullptr, d_pt, d_ps, d_cb, bd, R);
        dsp::LrLogits8Batch(nullptr, d_pt, d_ps, d_cb, bs, R);
        const auto dense = Host(ld, static_cast<std::size_t>(count) * R);
        const auto sk = Host(ls, static_cast<std::size_t>(count) * R);
        auto* ws = Dev<float>(3 * 128 + 1);
        auto* wsm = Dev<float>(128);
        auto* tok = Dev<int>(16);
        auto* prev = Dev<int>(2);
        auto* conf = Dev<float>(16);
        for (int c = 0; c < count; ++c) {
          const int gr = 1 + c * (nrows > 8 ? 8 : 0) + (nrows > 8 ? 0 : c);
          float* lc = ld + static_cast<std::size_t>(c) * R;
          dsp::Argmax(nullptr, lc, R, nullptr, ws, tok, 0, prev, conf);
          float* sc = ls + static_cast<std::size_t>(c) * R;
          for (int pass = 0; pass < 2; ++pass) {
            Ck(hipMemcpy(sc, sk.data() + static_cast<std::size_t>(c) * R,
                         R * sizeof(float), hipMemcpyHostToDevice),
               "reset");
            dsp::RescoreArgmax(nullptr, sc, R, d_head, gr, d_qa, d_qs,
                               lra + static_cast<std::size_t>(c) * R, d_ps,
                               d_cb, margin, wsm, nullptr, ws, tok, 1 + pass,
                               prev + 1, conf);
          }
          Ck(hipDeviceSynchronize(), "sync");
          const auto t = Host(tok, 3);
          const auto cf = Host(conf, 3);
          const auto out = Host(sc, R);
          float smax = -INFINITY;
          for (int r = 0; r < R; ++r)
            smax = std::fmax(smax, sk[static_cast<std::size_t>(c) * R + r]);
          int rescored = 0, bad = 0;
          for (int r = 0; r < R; ++r) {
            const float sv = sk[static_cast<std::size_t>(c) * R + r];
            const float dv = dense[static_cast<std::size_t>(c) * R + r];
            const bool in = sv >= smax - margin;
            rescored += in;
            if (Bits(out[r]) != Bits(in ? dv : sv))
              ++bad;
          }
          std::printf(
              "  nrows %d count %d row %d margin %g: %d rescored, %d wrong, "
              "token %d/%d/%d conf %.6f/%.6f\n",
              nrows, count, gr, margin, rescored, bad, t[0], t[1], t[2], cf[0],
              cf[1]);
          Expect(bad == 0, "rescored rows equal the dense logits");
          // random weights: the sketch error reaches ~30, so only wide
          // margins must find the dense argmax
          if (margin >= 40.f)
            Expect(t[1] == t[0], "argmax matches the dense head");
          Expect(t[1] == t[2] && Bits(cf[1]) == Bits(cf[2]),
                 "a second pass agrees");
          if (std::isinf(margin))
            Expect(Bits(cf[1]) == Bits(cf[0]),
                   "infinite margin reproduces the confidence");
        }
        for (void* p : {static_cast<void*>(d_lat), static_cast<void*>(ld),
                        static_cast<void*>(ls), static_cast<void*>(lra),
                        static_cast<void*>(ws), static_cast<void*>(wsm),
                        static_cast<void*>(tok), static_cast<void*>(prev),
                        static_cast<void*>(conf)})
          (void)hipFree(p);
      }
    }
    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_qa),
                    static_cast<void*>(d_qs), static_cast<void*>(base_d),
                    static_cast<void*>(base_s)})
      (void)hipFree(p);
  }
  std::printf(failures ? "FAILED (%d)\n" : "ALL PASS\n", failures);
  return failures ? 1 : 0;
}
