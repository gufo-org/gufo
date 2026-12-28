// Numeric checks for the NemoChonk LoRA low-rank add and squared-ReLU
// kernels: F32/F16 factors and inputs, row pitches, both regimes and the
// matrix tile, against a CPU reference. Random synthetic data, no model.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <gufo/ext/experimental/low_rank.hpp>
#include <initializer_list>
#include <limits>
#include <random>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_lora_kernel.hpp"
#include "tests/support/doctest.hpp"

using namespace gufo::hip;
using namespace gufo::models::nemochonk;

namespace {

void Hip(hipError_t e, const char* what) {
  if (e != hipSuccess)
    FAIL("HIP ", what, ": ", hipGetErrorString(e));
}

template<class T>
T* Dev(std::size_t n) {
  T* p = nullptr;
  Hip(hipMalloc(&p, std::max<std::size_t>(n, 1) * sizeof(T)), "malloc");
  return p;
}

struct Case {
  std::uint32_t in, out, rank, rows;
  bool x_half, a_half, b_half, matrix;
  std::uint32_t x_pad, y_pad;
  float multiplier;
};

// F16 matrix tiles round the intermediate, not just the input factors.
// Track the original FP64 update as well: a large rounding loss must not
// disappear merely because the implementation and reference agree on it.
void RoundRankPasses(std::vector<double>& t) {
  for (std::size_t begin = 0; begin < t.size(); begin += 64) {
    const auto end = std::min(begin + 64, t.size());
    double peak = 0;
    for (auto k = begin; k < end; ++k)
      peak = std::max(peak, std::abs(t[k]));
    if (peak == 0)
      continue;
    const int shift = 14 - std::ilogb(peak);
    for (auto k = begin; k < end; ++k) {
      const auto rounded = static_cast<_Float16>(std::ldexp(t[k], shift));
      t[k] = std::ldexp(static_cast<double>(rounded), -shift);
    }
  }
}

void Run(const Case& c) {
  INFO("in=" << c.in << " out=" << c.out << " rank=" << c.rank
             << " rows=" << c.rows << " matrix=" << c.matrix);
  std::mt19937 rng(1234u + c.in * 3 + c.out + c.rank * 17 + c.rows);
  std::uniform_real_distribution<float> dist(-0.35F, 0.35F);
  const std::uint32_t xp = c.in + c.x_pad;
  const std::uint32_t yp = c.out + c.y_pad;
  std::vector<float> x(static_cast<std::size_t>(c.rows) * xp);
  for (auto& v : x)
    v = dist(rng);
  std::vector<float> a(static_cast<std::size_t>(c.rank) * c.in);
  std::vector<float> b(static_cast<std::size_t>(c.out) * c.rank);
  for (auto& v : a)
    v = dist(rng);
  for (auto& v : b)
    v = dist(rng);
  std::vector<float> y(static_cast<std::size_t>(c.rows) * yp);
  for (auto& v : y)
    v = dist(rng);
  std::vector<float> y0 = y;
  std::vector<__half> xh, ah, bh;
  if (c.x_half) {
    xh.resize(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
      xh[i] = __float2half(x[i]);
    for (std::size_t i = 0; i < x.size(); ++i)
      x[i] = __half2float(xh[i]);
  }
  if (c.a_half) {
    ah.resize(a.size());
    for (std::size_t i = 0; i < a.size(); ++i)
      ah[i] = __float2half(a[i]);
    for (std::size_t i = 0; i < a.size(); ++i)
      a[i] = __half2float(ah[i]);
  }
  if (c.b_half) {
    bh.resize(b.size());
    for (std::size_t i = 0; i < b.size(); ++i)
      bh[i] = __float2half(b[i]);
    for (std::size_t i = 0; i < b.size(); ++i)
      b[i] = __half2float(bh[i]);
  }
  float *dx = nullptr, *da = nullptr, *db = nullptr, *dy = nullptr;
  if (c.x_half) {
    __half* p = Dev<__half>(xh.size());
    Hip(hipMemcpy(p, xh.data(), xh.size() * sizeof(__half),
                  hipMemcpyHostToDevice),
        "copy x");
    dx = reinterpret_cast<float*>(p);
  } else {
    dx = Dev<float>(x.size());
    Hip(hipMemcpy(dx, x.data(), x.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "copy x");
  }
  if (c.a_half) {
    __half* p = Dev<__half>(ah.size());
    Hip(hipMemcpy(p, ah.data(), ah.size() * sizeof(__half),
                  hipMemcpyHostToDevice),
        "copy a");
    da = reinterpret_cast<float*>(p);
  } else {
    da = Dev<float>(a.size());
    Hip(hipMemcpy(da, a.data(), a.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "copy a");
  }
  if (c.b_half) {
    __half* p = Dev<__half>(bh.size());
    Hip(hipMemcpy(p, bh.data(), bh.size() * sizeof(__half),
                  hipMemcpyHostToDevice),
        "copy b");
    db = reinterpret_cast<float*>(p);
  } else {
    db = Dev<float>(b.size());
    Hip(hipMemcpy(db, b.data(), b.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "copy b");
  }
  dy = Dev<float>(y.size());
  Hip(hipMemcpy(dy, y.data(), y.size() * sizeof(float), hipMemcpyHostToDevice),
      "copy y");
  const std::size_t scratch_n =
      std::max<std::size_t>(64, static_cast<std::size_t>(c.rows) * c.rank);
  float* ds = Dev<float>(scratch_n);
  const LowRankFactor fa{
      .half = c.a_half ? reinterpret_cast<const __half*>(da) : nullptr,
      .single = c.a_half ? nullptr : da};
  const LowRankFactor fb{
      .half = c.b_half ? reinterpret_cast<const __half*>(db) : nullptr,
      .single = c.b_half ? nullptr : db};
  const LowRankRegime regime =
      c.matrix ? LowRankRegime::Matrix : LowRankRegime::SmallRows;
  const DeviceLoraFactor factor{fa, fb, 0, c.in, c.out, c.rank};
  const DeviceLoraPlan::Update update{factor, c.multiplier};
  ApplyProjectionLora({&update, 1}, dx, c.x_half, xp, dy, yp, c.rows, regime,
                      {ds, scratch_n}, nullptr);
  Hip(hipDeviceSynchronize(), "sync");
  Hip(hipMemcpy(y.data(), dy, y.size() * sizeof(float), hipMemcpyDeviceToHost),
      "copy y");
  // Compare padded rows to the same packed data through Gufo's own kernels.
  // Skip the intentionally unaligned F16 tile fallback: packing can change
  // the arithmetic regime there. The CPU reference below still checks it.
  const auto bytes = c.x_half ? sizeof(__half) : sizeof(float);
  if (c.x_pad && (xp * bytes) % 16 == 0) {
    auto* packed = Dev<std::uint8_t>(c.rows * c.in * bytes);
    Hip(hipMemcpy2D(packed, c.in * bytes, dx, xp * bytes, c.in * bytes, c.rows,
                    hipMemcpyDeviceToDevice),
        "pack input");
    Hip(hipMemcpy(dy, y0.data(), y0.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "restore y");
    if (c.x_half)
      LaunchLowRankAddFp16(packed, fa, fb, c.multiplier, dy, c.rows, c.in,
                           c.out, c.rank, regime, {ds, scratch_n}, nullptr, 0,
                           yp);
    else
      LaunchLowRankAdd(reinterpret_cast<const float*>(packed), fa, fb,
                       c.multiplier, dy, c.rows, c.in, c.out, c.rank, regime,
                       {ds, scratch_n}, nullptr, 0, yp);
    std::vector<float> reference(y.size());
    Hip(hipMemcpy(reference.data(), dy, y.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "Gufo reference");
    CHECK(std::memcmp(y.data(), reference.data(), y.size() * sizeof(float)) ==
          0);
    Hip(hipFree(packed), "free packed input");
  }
  // For aligned F16 tile cases, x and the factors are already rounded.
  // Model the extra rank-vector conversion on this path only. Other cases
  // keep their previous pointwise reference, including unaligned fallbacks.
  const auto scale = std::abs(c.multiplier);
  const bool half_tile = c.matrix && c.x_half && c.a_half && c.b_half &&
                         TileShape(c.in, c.rank) && (xp * bytes) % 16 == 0 &&
                         scale >= 0x1p-80F && scale <= 0x1p24F;
  double error2 = 0, update2 = 0;
  const double tol = (c.matrix && (c.a_half || c.b_half))
                         ? 2.0e-3
                         : (c.a_half || c.b_half ? 8.0e-4 : 2.0e-4);
  for (std::uint32_t r = 0; r < c.rows; ++r) {
    std::vector<double> t(c.rank, 0.0);
    for (std::uint32_t k = 0; k < c.rank; ++k)
      for (std::uint32_t i = 0; i < c.in; ++i)
        t[k] += double(a[static_cast<std::size_t>(k) * c.in + i]) *
                double(x[static_cast<std::size_t>(r) * xp + i]);
    const auto original = t;
    if (half_tile)
      RoundRankPasses(t);
    for (std::uint32_t o = 0; o < c.out; ++o) {
      double acc = 0.0, exact = 0.0;
      for (std::uint32_t k = 0; k < c.rank; ++k) {
        const double weight = b[static_cast<std::size_t>(o) * c.rank + k];
        acc += weight * t[k];
        exact += weight * original[k];
      }
      const auto at = static_cast<std::size_t>(r) * yp + o;
      const double ref = y0[at] + double(c.multiplier) * acc;
      const double got = y[at];
      const double update = double(c.multiplier) * exact;
      const double diff = (got - y0[at]) - update;
      error2 += diff * diff;
      update2 += update * update;
      const double err = std::abs(got - ref);
      if (!(err <= tol * (1.0 + std::abs(ref)))) {
        FAIL_CHECK("row ", r, ", column ", o, ": expected ", ref, ", got ",
                   got);
        break;
      }
    }
    for (std::uint32_t o = c.out; o < yp; ++o) {
      if (y[static_cast<std::size_t>(r) * yp + o] !=
          y0[static_cast<std::size_t>(r) * yp + o]) {
        FAIL_CHECK("pitch overwrite at row ", r, ", column ", o);
        break;
      }
    }
  }
  CHECK(update2 > 0);
  CHECK(std::sqrt(error2 / update2) < 1e-3);
  (void)hipFree(dx);
  (void)hipFree(da);
  (void)hipFree(db);
  (void)hipFree(dy);
  (void)hipFree(ds);
}

void CheckEmbedding(bool half) {
  const std::uint32_t vocab = 257, out = 320, rank = 5, rows = 7, copies = 3,
                      pitch = copies * out + 5;
  std::mt19937 rng(half ? 55 : 44);
  std::uniform_real_distribution<float> dist(-0.4F, 0.4F);
  std::vector<std::int32_t> ids = {0, 1, 2, 255, 256, 17, 17};
  std::vector<float> a(static_cast<std::size_t>(vocab) * rank);
  std::vector<float> b(static_cast<std::size_t>(out) * rank);
  std::vector<float> y(static_cast<std::size_t>(rows) * pitch);
  for (auto& v : a)
    v = dist(rng);
  for (auto& v : b)
    v = dist(rng);
  for (auto& v : y)
    v = dist(rng);
  const auto y0 = y;
  std::vector<__half> ah, bh;
  if (half) {
    ah.resize(a.size());
    bh.resize(b.size());
    for (std::size_t i = 0; i < a.size(); ++i)
      ah[i] = __float2half(a[i]);
    for (std::size_t i = 0; i < b.size(); ++i)
      bh[i] = __float2half(b[i]);
    for (std::size_t i = 0; i < a.size(); ++i)
      a[i] = __half2float(ah[i]);
    for (std::size_t i = 0; i < b.size(); ++i)
      b[i] = __half2float(bh[i]);
  }
  const auto dev = [](auto& host) {
    using T = typename std::decay_t<decltype(host)>::value_type;
    T* p = Dev<T>(host.size());
    Hip(hipMemcpy(p, host.data(), host.size() * sizeof(T),
                  hipMemcpyHostToDevice),
        "emb copy");
    return p;
  };
  auto* di = dev(ids);
  __half* dah = half ? dev(ah) : nullptr;
  __half* dbh = half ? dev(bh) : nullptr;
  float* daf = half ? nullptr : dev(a);
  float* dbf = half ? nullptr : dev(b);
  float* dy = dev(y);
  const LowRankFactor fa{.half = dah, .single = daf};
  const LowRankFactor fb{.half = dbh, .single = dbf};
  LaunchEmbeddingUpdate(di, fa, fb, 2.0F, dy, rows, out, rank, pitch, copies,
                        nullptr);
  Hip(hipDeviceSynchronize(), "emb sync");
  Hip(hipMemcpy(y.data(), dy, y.size() * sizeof(float), hipMemcpyDeviceToHost),
      "emb back");
  bool bad = false;
  for (std::uint32_t r = 0; r < rows && !bad; ++r) {
    const auto id = static_cast<std::size_t>(ids[r]);
    for (std::uint32_t o = 0; o < out && !bad; ++o) {
      double delta = 0.0;
      for (std::uint32_t k = 0; k < rank; ++k)
        delta += double(a[id * rank + k]) * double(b[o * rank + k]);
      const double ref = y0[r * pitch + o] + 2.0 * delta;
      const double got = y[r * pitch + o];
      if (!std::isfinite(got) ||
          std::abs(got - ref) > 2e-4 * (1.0 + std::abs(ref))) {
        std::fprintf(stderr, "embedding half=%d r=%u o=%u ref=%.8g got=%.8g\n",
                     int(half), r, o, ref, got);
        bad = true;
      }
      for (std::uint32_t c = 1; c < copies && !bad; ++c) {
        const double ref_c = y0[r * pitch + c * out + o] + 2.0 * delta;
        const double copy = y[r * pitch + c * out + o];
        if (!std::isfinite(copy) ||
            std::abs(copy - ref_c) > 2e-4 * (1.0 + std::abs(ref_c))) {
          std::fprintf(stderr, "embedding copy half=%d r=%u c=%u o=%u\n",
                       int(half), r, c, o);
          bad = true;
        }
      }
    }
    for (std::uint32_t o = copies * out; o < pitch && !bad; ++o)
      if (y[r * pitch + o] != y0[r * pitch + o]) {
        std::fprintf(stderr, "embedding pitch overwrite half=%d r=%u o=%u\n",
                     int(half), r, o);
        bad = true;
      }
  }
  CHECK_FALSE(bad);
  (void)hipFree(di);
  (void)hipFree(dy);
  (void)hipFree(daf);
  (void)hipFree(dbf);
  if (half) {
    (void)hipFree(dah);
    (void)hipFree(dbh);
  }
}

// Use the very same entry points as Engine::ExpertSlots. An up row reads
// its token's input, but a down row reads its own slot. Neither uses a map.
template<typename T>
void CheckExpertRows(bool up, unsigned rank) {
  constexpr unsigned rows = 32, used = 10, pairs = rows * used, experts = 13;
  const unsigned in = up ? 768 : 4096, out = up ? 4096 : 768;
  std::mt19937 rng(31 + rank);
  std::uniform_real_distribution<float> rand(-.08F, .08F);
  std::vector<int> ids(pairs);
  for (unsigned p = 0; p < pairs; ++p)
    ids[p] = p % 17 == 0 ? -1 : static_cast<int>((p * 7) % experts);
  std::vector<float> x((up ? rows : pairs) * in), y(pairs * out + 128);
  std::vector<T> a(experts * rank * in), b(experts * out * rank);
  for (auto& v : x)
    v = rand(rng);
  for (auto& v : a)
    v = T(rand(rng));
  for (auto& v : b)
    v = T(rand(rng));
  for (auto& v : y)
    v = rand(rng);
  const auto upload = []<class U>(const std::vector<U>& host) {
    auto* p = Dev<U>(host.size());
    Hip(hipMemcpy(p, host.data(), host.size() * sizeof(U),
                  hipMemcpyHostToDevice),
        "expert upload");
    return p;
  };
  const auto factor = [](const T* p) {
    if constexpr (std::is_same_v<T, __half>)
      return LowRankFactor{.half = p};
    else
      return LowRankFactor{.single = p};
  };
  auto* di = upload(ids);
  auto *da = upload(a), *db = upload(b);
  auto *dx = upload(x), *dy = upload(y);
  const DeviceLoraFactor f{factor(da), factor(db), 0, in, out, rank};
  const DeviceLoraPlan::Update updates[] = {{f, -1.0F}, {f, .25F}};
  if (up)
    ApplyExpertUpLora(updates, dx, dy, di, rows, used, nullptr);
  else
    ApplyExpertDownLora(updates, dx, dy, pairs, di, nullptr);
  std::vector<float> got(y.size());
  Hip(hipMemcpy(got.data(), dy, y.size() * sizeof(float),
                hipMemcpyDeviceToHost),
      "expert download");
  double worst = 0;
  for (unsigned p = 0; p < pairs; ++p) {
    const int e = ids[p];
    const auto offset = p * out;
    if (e < 0) {
      CHECK(std::equal(got.begin() + offset, got.begin() + offset + out,
                       y.begin() + offset));
      continue;
    }
    std::vector<double> t(rank);
    const auto base = (up ? p / used : p) * in;
    for (unsigned k = 0; k < rank; ++k)
      for (unsigned i = 0; i < in; ++i)
        t[k] += double(x[base + i]) * float(a[(e * rank + k) * in + i]);
    for (unsigned o = 0; o < out; ++o) {
      double ref = y[offset + o];
      for (unsigned k = 0; k < rank; ++k)
        ref -= .75 * t[k] * float(b[(e * out + o) * rank + k]);
      const double error = std::abs(got[offset + o] - ref);
      if (!std::isfinite(error)) {
        CHECK(false);
        break;
      }
      worst = std::max(worst, error);
    }
  }
  CHECK(worst < 1e-5);
  CHECK(std::equal(got.begin() + pairs * out, got.end(),
                   y.begin() + pairs * out));
  std::printf("expert %s rank=%u pairs=%u max_abs=%.3g\n", up ? "up" : "down",
              rank, pairs, worst);
  Hip(hipFree(di), "free ids");
  Hip(hipFree(da), "free a");
  Hip(hipFree(db), "free b");
  Hip(hipFree(dx), "free x");
  Hip(hipFree(dy), "free y");
}

void CheckRelu2() {
  const int n = 4096;
  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-20.0F, 20.0F);
  std::vector<float> host(n), got(n);
  for (int i = 0; i < n; ++i)
    host[i] = (i % 7 == 0) ? (i % 14 == 0 ? 10.5F : 16.0F) : dist(rng);
  float* d = Dev<float>(n);
  Hip(hipMemcpy(d, host.data(), n * sizeof(float), hipMemcpyHostToDevice),
      "relu2 copy");
  ApplyRelu2(d, n, n, 1, nullptr);
  Hip(hipMemcpy(got.data(), d, n * sizeof(float), hipMemcpyDeviceToHost),
      "relu2 back");
  for (int i = 0; i < n; ++i) {
    float v = 16.0F * std::tanh(host[i] * (1.0F / 16.0F));
    v = std::max(v, 0.0F);
    v *= v;
    if (!std::isfinite(got[i]) ||
        std::abs(got[i] - v) > 1e-5F * (1.0F + std::abs(v))) {
      FAIL_CHECK("ReLU squared at ", i, ": expected ", v, ", got ", got[i]);
      break;
    }
  }
  (void)hipFree(d);
}

void CheckNonfinite() {
  constexpr int rows = 16, cols = 513;
  std::vector<float> logits(rows * cols);
  logits[cols] = std::numeric_limits<float>::quiet_NaN();
  logits[3 * cols - 1] = -std::numeric_limits<float>::infinity();
  logits.back() = std::numeric_limits<float>::infinity();
  auto* x = Dev<float>(logits.size());
  auto* flags = Dev<std::uint32_t>(rows);
  Hip(hipMemcpy(x, logits.data(), logits.size() * sizeof(float),
                hipMemcpyHostToDevice),
      "logits");
  std::uint32_t got[rows];
  Hip(hipMemset(flags, 0, sizeof(got)), "clear flags");
  CheckLoraLogits(x, flags, rows, cols, nullptr);
  Hip(hipMemcpy(got, flags, sizeof(got), hipMemcpyDeviceToHost), "flags");
  for (int r = 0; r < rows; ++r)
    CHECK(got[r] == ((r == 1 || r == 2 || r == rows - 1) ? UINT32_MAX : 0));
  Hip(hipFree(x), "free logits");
  Hip(hipFree(flags), "free flags");
}

// Optional NMP1 probes (--probes=PATH) from the rank-3 checkpoint. Expected
// deltas are projections of W*x calculated before writing either GGUF factor.
void CheckProbes(const char* path) {
  std::ifstream f(path, std::ios::binary);
  f.exceptions(std::ios::badbit | std::ios::failbit);
  char magic[4];
  f.read(magic, sizeof(magic));
  if (std::memcmp(magic, "NMP1", 4) != 0)
    throw std::runtime_error("invalid probe file");
  constexpr unsigned rows = 8, rank = 3, out = 3072, yp = out + 64;
  const auto read = [&](std::size_t n) {
    std::vector<float> data(n);
    f.read(reinterpret_cast<char*>(data.data()), n * sizeof(float));
    return data;
  };
  const auto upload = []<class T>(const std::vector<T>& data) {
    auto* p = Dev<T>(data.size());
    Hip(hipMemcpy(p, data.data(), data.size() * sizeof(T),
                  hipMemcpyHostToDevice),
        "probe upload");
    return p;
  };
  const auto halves = [](const std::vector<float>& data) {
    std::vector<__half> v(data.size());
    for (std::size_t i = 0; i < v.size(); ++i)
      v[i] = __float2half(data[i]);
    return v;
  };
  double worst[3] = {};
  for (int site = 0; site < 72; ++site) {
    unsigned in;
    f.read(reinterpret_cast<char*>(&in), sizeof(in));
    if (in != 768 && in != 1536 && in != 4096)
      throw std::runtime_error("invalid input size");
    const unsigned xp = in + 64;
    auto a = read(rank * in), b = read(out * rank), x = read(rows * in);
    auto y = read(rows * out), delta = read(rows * out);
    std::vector<float> padded_x(rows * xp, 0), padded_y(rows * yp, 123.0F);
    for (unsigned r = 0; r < rows; ++r) {
      std::copy_n(&x[r * in], in, &padded_x[r * xp]);
      std::copy_n(&y[r * out], out, &padded_y[r * yp]);
    }
    auto *da = upload(a), *db = upload(b), *dx = upload(padded_x);
    auto *ha = upload(halves(a)), *hb = upload(halves(b));
    auto* hx = upload(halves(padded_x));
    for (int mode = 0; mode < 3; ++mode) {
      for (float scale : {0.0F, 0.5F, 1.0F}) {
        auto* dy = upload(padded_y);
        LowRankFactor fa =
            mode ? LowRankFactor{.half = ha} : LowRankFactor{.single = da};
        LowRankFactor fb =
            mode ? LowRankFactor{.half = hb} : LowRankFactor{.single = db};
        const DeviceLoraFactor factor{fa, fb, 0, in, out, rank};
        const DeviceLoraPlan::Update update{factor, scale};
        const void* input = mode == 2 ? static_cast<const void*>(hx) : dx;
        ApplyProjectionLora(
            {&update, 1}, input, mode == 2, xp, dy, yp, rows,
            mode == 2 ? LowRankRegime::Matrix : LowRankRegime::SmallRows, {},
            nullptr);
        std::vector<float> got(rows * yp);
        Hip(hipMemcpy(got.data(), dy, got.size() * sizeof(float),
                      hipMemcpyDeviceToHost),
            "probe outputs");
        Hip(hipFree(dy), "free probe output");
        if (scale == 0)
          CHECK(got == padded_y);
        double err2 = 0.0, norm2 = 0.0;
        for (unsigned r = 0; r < rows; ++r) {
          for (unsigned o = 0; o < out; ++o) {
            const unsigned j = r * out + o;
            const double d = delta[j];
            const double err = double(got[r * yp + o]) - y[j] - scale * d;
            err2 += err * err;
            norm2 += d * d;
          }
          for (unsigned o = out; o < yp; ++o)
            CHECK(got[r * yp + o] == 123.0F);
        }
        const double rel = std::sqrt(err2 / norm2);
        CHECK(rel < (mode ? 0.003 : 0.00001));
        worst[mode] = std::max(worst[mode], rel);
      }
    }
    for (auto* p : {da, db, dx})
      Hip(hipFree(p), "free f32");
    for (auto* p : {ha, hb, hx})
      Hip(hipFree(p), "free f16");
  }
  CHECK(f.peek() == std::char_traits<char>::eof());
  std::printf(
      "72 sites x 8 probes x 3 scales: worst relative delta error "
      "f32=%.6g half-factors=%.6g half-input=%.6g\n",
      worst[0], worst[1], worst[2]);
}

// The updates of projections that read the same rows, launched together,
// against one update at a time. The factors overlap in one random buffer.
template<typename Input, typename FactorA, typename FactorB>
void CheckSlices(LowRankRegime regime, std::uint32_t rows) {
  INFO("rows=" << rows << " matrix=" << (regime == LowRankRegime::Matrix));
  constexpr std::uint32_t in = 768, x_pitch = 832, y_pitch = 3328;
  std::mt19937 rng(77 + rows);
  std::uniform_real_distribution<float> dist(-0.35F, 0.35F);
  const auto random = [&]<typename T>(std::size_t n) {
    std::vector<T> host(n);
    for (auto& v : host)
      if constexpr (std::is_same_v<T, float>)
        v = dist(rng);
      else
        v = __float2half(dist(rng));
    T* p = Dev<T>(n);
    Hip(hipMemcpy(p, host.data(), n * sizeof(T), hipMemcpyHostToDevice),
        "copy slices");
    return p;
  };
  Input* const x =
      random.template operator()<Input>(std::size_t{rows} * x_pitch);
  FactorA* const a = random.template operator()<FactorA>(64 * in + 256);
  FactorB* const b = random.template operator()<FactorB>(1100 * 64 + 256);
  const std::size_t values = std::size_t{rows} * y_pitch;
  float* const y = random.template operator()<float>(values);
  float* const each = Dev<float>(values);
  Hip(hipMemcpy(each, y, values * sizeof(float), hipMemcpyDeviceToDevice),
      "copy outputs");
  constexpr std::size_t scratch_n = std::size_t{16} * 160;
  float* const scratch = Dev<float>(scratch_n);
  const auto update = [&](std::uint32_t out, std::uint32_t rank,
                          std::uint32_t skip, float multiplier) {
    LowRankFactor fa{}, fb{};
    if constexpr (std::is_same_v<FactorA, float>)
      fa.single = a + skip;
    else
      fa.half = a + skip;
    if constexpr (std::is_same_v<FactorB, float>)
      fb.single = b + skip;
    else
      fb.half = b + skip;
    return DeviceLoraPlan::Update{{.a = fa,
                                   .b = fb,
                                   .site = 0,
                                   .inputs = in,
                                   .outputs = out,
                                   .rank = rank},
                                  multiplier};
  };
  // Widths off the 256-output blocks, ranks off the chunks of four, and
  // projections with two adapters or none.
  const std::vector<DeviceLoraPlan::Update> q{update(1100, 32, 0, 1.0F),
                                              update(1100, 5, 64, -0.5F)},
      k{update(256, 3, 16, 2.0F)}, none,
      gate{update(1024, 64, 128, 0.25F), update(1024, 32, 0, 1.0F)},
      beta{update(24, 1, 32, 4.0F)};
  const std::vector<ProjectionSlice> slices{
      {q, 0}, {k, 1100}, {none, 1356}, {gate, 1400}, {beta, 3000}};
  ApplyProjectionLoras(slices, x, std::is_same_v<Input, __half>, x_pitch, y,
                       y_pitch, rows, regime, {scratch, scratch_n}, nullptr);
  for (const auto& [updates, offset] : slices)
    ApplyProjectionLora(updates, x, std::is_same_v<Input, __half>, x_pitch,
                        each + offset, y_pitch, rows, regime,
                        {scratch, scratch_n}, nullptr);
  Hip(hipDeviceSynchronize(), "slices sync");
  std::vector<float> got(values), want(values);
  Hip(hipMemcpy(got.data(), y, values * sizeof(float), hipMemcpyDeviceToHost),
      "slices back");
  Hip(hipMemcpy(want.data(), each, values * sizeof(float),
                hipMemcpyDeviceToHost),
      "updates back");
  CHECK(std::memcmp(got.data(), want.data(), values * sizeof(float)) == 0);
  for (void* p : std::initializer_list<void*>{x, a, b, y, each, scratch})
    (void)hipFree(p);
}

TEST_CASE("NemoChonk LoRA flags nonfinite rows") {
  CheckNonfinite();
}

TEST_CASE("NemoChonk LoRA uses the right expert and token for each slot") {
  for (bool up : {false, true}) {
    CheckExpertRows<__half>(up, 1);
    CheckExpertRows<float>(up, 5);
  }
}

TEST_CASE("NemoChonk LoRA updates padded projections") {
  constexpr std::string_view flag = "--probes=";
  for (const char* arg : gufo::test::Arguments())
    if (std::string_view(arg).starts_with(flag))
      CheckProbes(arg + flag.size());
  // Representative NemoChonk shapes, including padded slices (attn_k/v, the
  // fused projections and the dense FFN) and both factor formats.
  const std::vector<Case> cases = {
      {3072, 4096, 4, 3, false, false, false, false, 0, 0, 2.0F},
      {3072, 4096, 4, 3, true, true, true, false, 4, 8, 2.0F},
      {3072, 768, 4, 5, true, true, true, false, 4, 8, -1.25F},
      {3072, 256, 4, 2, true, true, true, false, 0, 0, 2.0F},
      {3072, 24, 1, 16, false, true, true, false, 0, 18504, 4.0F},
      {3072, 72, 1, 16, false, true, true, true, 0, 18456, 4.0F},
      {3072, 12288, 4, 1, true, true, true, false, 0, 8, 2.0F},
      {12288, 3072, 2, 4, true, true, true, false, 4, 4, 0.5F},
      {1024, 2048, 8, 16, false, true, true, false, 0, 0, 1.0F},
      {1024, 2048, 16, 3, false, true, true, true, 0, 0, 1.0F},
      {1024, 2048, 64, 4, true, true, true, true, 4, 8, 2.0F},
      {3072, 4096, 64, 2, true, true, true, false, 0, 0, 2.0F},
      {3072, 4096, 8, 2, false, true, false, false, 0, 0, 2.0F},
      // Actual rank, split reduction, partial tiles, multiple passes and
      // each of the 1/2/8-wide B loaders on padded activations.
      {4096, 3072, 3, 8, false, true, true, false, 64, 64, 1.0F},
      {768, 3072, 3, 17, true, true, true, true, 64, 64, 0.5F},
      {768, 256, 5, 16, false, true, false, false, 64, 8, -0.5F},
      {768, 257, 65, 17, true, true, true, true, 64, 8, 1.0F},
      {768, 257, 66, 17, false, true, true, true, 64, 8, 1.0F},
      {768, 257, 512, 17, true, true, true, true, 64, 8, 1.0F},
  };
  for (const auto& c : cases)
    Run(c);
}

TEST_CASE("NemoChonk LoRA updates projections of the same rows together") {
  for (const std::uint32_t rows : {1U, 3U, 16U}) {
    CheckSlices<float, __half, __half>(LowRankRegime::SmallRows, rows);
    CheckSlices<float, float, float>(LowRankRegime::SmallRows, rows);
    CheckSlices<__half, __half, float>(LowRankRegime::SmallRows, rows);
    CheckSlices<float, __half, __half>(LowRankRegime::Matrix, rows);
  }
}

TEST_CASE("NemoChonk LoRA rounds updated latents once") {
  std::vector<float> host(768 * 5 + 3);
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> dist(-9.0F, 9.0F);
  for (auto& v : host)
    v = dist(rng);
  host[0] = 1.0F + 0x1p-11F;  // a tie, to even
  host[1] = 1.0F + 0x3p-11F;
  host[2] = 65520.0F;  // to infinity
  host[3] = 0x1p-24F;
  float* const x = Dev<float>(host.size());
  auto* const y = Dev<_Float16>(host.size() + 1);
  Hip(hipMemcpy(x, host.data(), host.size() * sizeof(float),
                hipMemcpyHostToDevice),
      "copy latents");
  Hip(hipMemset(y, 0, (host.size() + 1) * sizeof(_Float16)), "clear halves");
  RoundToHalf(x, y, host.size(), nullptr);
  Hip(hipDeviceSynchronize(), "round sync");
  std::vector<_Float16> got(host.size() + 1);
  Hip(hipMemcpy(got.data(), y, got.size() * sizeof(_Float16),
                hipMemcpyDeviceToHost),
      "halves back");
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < host.size(); ++i)
    wrong += got[i] != static_cast<_Float16>(host[i]);
  CHECK(wrong == 0);
  CHECK(got.back() == _Float16{0});
  (void)hipFree(x);
  (void)hipFree(y);
}

TEST_CASE("NemoChonk LoRA updates all embedding streams") {
  CheckEmbedding(false);
  CheckEmbedding(true);
}

TEST_CASE("NemoChonk LoRA applies the model's squared ReLU") {
  CheckRelu2();
}

}  // namespace
