// The DSpark proposal head's sketch route against the dense route, on random
// weights: every row RescoreArgmax rebuilds must equal the dense logit bit
// for bit, every other row keeps its sketched logit, the argmax must match,
// and an infinite margin must reproduce the dense head (token, confidence and
// every logit). No model needed.
#include <hip/hip_runtime.h>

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
