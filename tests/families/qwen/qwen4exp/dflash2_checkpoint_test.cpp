// A DFlash2 checkpoint's load-time quantization (dflash2_checkpoint.hpp,
// rocm::QuantizeBf16ToQ4K/Q6K): the device quantizers write the bytes of
// ggml's reference quantize_row_q4_K_ref and quantize_row_q6_K_ref (ported
// below from ggml-quants.c in single precision without contraction) for
// random BF16 rows, including all-zero and constant blocks, and the Q4_K_M
// rule picks llama.cpp's Q6_K layers.
//
// With arguments `CHECKPOINT_DIR Q4_K_M.gguf` it also compares every matrix
// of a real checkpoint with the GGUF `llama-quantize ... Q4_K_M` wrote for
// its converted BF16 file, byte for byte.
#include "src/families/qwen/qwen4exp_engine/dflash2_checkpoint.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <random>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace q = gufo::models::qwen4exp;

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

float Bf16(std::uint16_t v) {
  const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}
std::uint16_t ToBf16(float f) {  // truncation: any BF16 value will do
  std::uint32_t bits;
  std::memcpy(&bits, &f, 4);
  return static_cast<std::uint16_t>(bits >> 16);
}
std::uint16_t Half(float f) {
  const __half h = __float2half_rn(f);
  std::uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}
float FromHalf(std::uint16_t b) {
  __half h;
  std::memcpy(&h, &b, 2);
  return __half2float(h);
}

// ggml-quants.c nearest_int: round half to even within 2^22.
int NearestInt(float v) {
  float val = v + 12582912.f;
  int i;
  std::memcpy(&i, &val, sizeof(int));
  return (i & 0x007fffff) - 0x00400000;
}

float MakeQkx2(int n, int nmax, const float* x, const float* weights,
               std::uint8_t* L, float* the_min, std::uint8_t* Laux, float rmin,
               float rdelta, int nstep, bool use_mad) {
  float min = x[0], max = x[0], sum_w = weights[0], sum_x = sum_w * x[0];
  for (int i = 1; i < n; ++i) {
    if (x[i] < min)
      min = x[i];
    if (x[i] > max)
      max = x[i];
    float w = weights[i];
    sum_w += w;
    sum_x += w * x[i];
  }
  if (min > 0)
    min = 0;
  if (max == min) {
    for (int i = 0; i < n; ++i)
      L[i] = 0;
    *the_min = -min;
    return 0.f;
  }
  float iscale = nmax / (max - min);
  float scale = 1 / iscale;
  float best_error = 0;
  for (int i = 0; i < n; ++i) {
    int l = NearestInt(iscale * (x[i] - min));
    L[i] = static_cast<std::uint8_t>(std::max(0, std::min(nmax, l)));
    float diff = scale * L[i] + min - x[i];
    diff = use_mad ? std::fabs(diff) : diff * diff;
    best_error += weights[i] * diff;
  }
  if (nstep < 1) {
    *the_min = -min;
    return scale;
  }
  for (int is = 0; is <= nstep; ++is) {
    iscale = (rmin + rdelta * is + nmax) / (max - min);
    float sum_l = 0, sum_l2 = 0, sum_xl = 0;
    for (int i = 0; i < n; ++i) {
      int l = NearestInt(iscale * (x[i] - min));
      l = std::max(0, std::min(nmax, l));
      Laux[i] = static_cast<std::uint8_t>(l);
      float w = weights[i];
      sum_l += w * l;
      sum_l2 += w * l * l;
      sum_xl += w * l * x[i];
    }
    float D = sum_w * sum_l2 - sum_l * sum_l;
    if (D > 0) {
      float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
      float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
      if (this_min > 0) {
        this_min = 0;
        this_scale = sum_xl / sum_l2;
      }
      float cur_error = 0;
      for (int i = 0; i < n; ++i) {
        float diff = this_scale * Laux[i] + this_min - x[i];
        diff = use_mad ? std::fabs(diff) : diff * diff;
        cur_error += weights[i] * diff;
      }
      if (cur_error < best_error) {
        for (int i = 0; i < n; ++i)
          L[i] = Laux[i];
        best_error = cur_error;
        scale = this_scale;
        min = this_min;
      }
    }
  }
  *the_min = -min;
  return scale;
}

void GetScaleMinK4(int j, const std::uint8_t* q, std::uint8_t* d,
                   std::uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

// quantize_row_q4_K_ref, one 256-value block -> 144 bytes.
void RefQ4K(const float* x, std::uint8_t* y) {
  std::uint8_t L[256], Laux[32];
  float weights[32], mins[8], scales[8];
  float max_scale = 0, max_min = 0;
  for (int j = 0; j < 8; ++j) {
    float sum_x2 = 0;
    for (int l = 0; l < 32; ++l)
      sum_x2 += x[32 * j + l] * x[32 * j + l];
    float av_x = std::sqrt(sum_x2 / 32);
    for (int l = 0; l < 32; ++l)
      weights[l] = av_x + std::fabs(x[32 * j + l]);
    scales[j] = MakeQkx2(32, 15, x + 32 * j, weights, L + 32 * j, &mins[j],
                         Laux, -1.f, 0.1f, 20, false);
    if (scales[j] > max_scale)
      max_scale = scales[j];
    if (mins[j] > max_min)
      max_min = mins[j];
  }
  float inv_scale = max_scale > 0 ? 63.f / max_scale : 0.f;
  float inv_min = max_min > 0 ? 63.f / max_min : 0.f;
  std::uint8_t* sc = y + 4;
  std::memset(sc, 0, 12);
  for (int j = 0; j < 8; ++j) {
    std::uint8_t ls =
        static_cast<std::uint8_t>(NearestInt(inv_scale * scales[j]));
    std::uint8_t lm = static_cast<std::uint8_t>(NearestInt(inv_min * mins[j]));
    ls = std::min<std::uint8_t>(63, ls);
    lm = std::min<std::uint8_t>(63, lm);
    if (j < 4) {
      sc[j] = ls;
      sc[j + 4] = lm;
    } else {
      sc[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
      sc[j - 4] |= ((ls >> 4) << 6);
      sc[j - 0] |= ((lm >> 4) << 6);
    }
  }
  const std::uint16_t d16 = Half(max_scale / 63.f);
  const std::uint16_t dmin16 = Half(max_min / 63.f);
  std::memcpy(y, &d16, 2);
  std::memcpy(y + 2, &dmin16, 2);
  for (int j = 0; j < 8; ++j) {
    std::uint8_t s, m;
    GetScaleMinK4(j, sc, &s, &m);
    const float d = FromHalf(d16) * s;
    if (!d)
      continue;
    const float dm = FromHalf(dmin16) * m;
    for (int ii = 0; ii < 32; ++ii) {
      int l = NearestInt((x[32 * j + ii] + dm) / d);
      L[32 * j + ii] = static_cast<std::uint8_t>(std::max(0, std::min(15, l)));
    }
  }
  std::uint8_t* qs = y + 16;
  for (int j = 0; j < 256; j += 64) {
    for (int l = 0; l < 32; ++l)
      qs[l] = L[j + l] | (L[j + l + 32] << 4);
    qs += 32;
  }
}

float MakeQx(int n, int nmax, const float* x, std::int8_t* L) {
  float max = 0, amax = 0;
  for (int i = 0; i < n; ++i) {
    float ax = std::fabs(x[i]);
    if (ax > amax) {
      amax = ax;
      max = x[i];
    }
  }
  if (amax < 1e-15f) {
    for (int i = 0; i < n; ++i)
      L[i] = 0;
    return 0.f;
  }
  float iscale = -nmax / max;
  float sumlx = 0, suml2 = 0;
  for (int i = 0; i < n; ++i) {
    int l = NearestInt(iscale * x[i]);
    l = std::max(-nmax, std::min(nmax - 1, l));
    L[i] = static_cast<std::int8_t>(l + nmax);
    float w = x[i] * x[i];
    sumlx += w * x[i] * l;
    suml2 += w * l * l;
  }
  float scale = suml2 ? sumlx / suml2 : 0.0f;
  float best = scale * sumlx;
  for (int is = -9; is <= 9; ++is) {
    if (is == 0)
      continue;
    iscale = -(nmax + 0.1f * is) / max;
    sumlx = suml2 = 0;
    for (int i = 0; i < n; ++i) {
      int l = NearestInt(iscale * x[i]);
      l = std::max(-nmax, std::min(nmax - 1, l));
      float w = x[i] * x[i];
      sumlx += w * x[i] * l;
      suml2 += w * l * l;
    }
    if (suml2 > 0 && sumlx * sumlx > best * suml2) {
      for (int i = 0; i < n; ++i) {
        int l = NearestInt(iscale * x[i]);
        L[i] = static_cast<std::int8_t>(nmax +
                                        std::max(-nmax, std::min(nmax - 1, l)));
      }
      scale = sumlx / suml2;
      best = scale * sumlx;
    }
  }
  return scale;
}

// quantize_row_q6_K_ref, one 256-value block -> 210 bytes (ql 128, qh 64,
// scales 16, d).
void RefQ6K(const float* x, std::uint8_t* y) {
  std::int8_t L[256];
  float scales[16];
  float max_scale = 0, max_abs_scale = 0;
  for (int ib = 0; ib < 16; ++ib) {
    const float scale = MakeQx(16, 32, x + 16 * ib, L + 16 * ib);
    scales[ib] = scale;
    const float abs_scale = std::fabs(scale);
    if (abs_scale > max_abs_scale) {
      max_abs_scale = abs_scale;
      max_scale = scale;
    }
  }
  if (max_abs_scale < 1e-15f) {
    std::memset(y, 0, 210);
    return;
  }
  float iscale = -128.f / max_scale;
  const std::uint16_t d16 = Half(1 / iscale);
  std::memcpy(y + 208, &d16, 2);
  auto* ysc = reinterpret_cast<std::int8_t*>(y + 192);
  for (int ib = 0; ib < 16; ++ib)
    ysc[ib] = static_cast<std::int8_t>(
        std::min(127, NearestInt(iscale * scales[ib])));
  for (int j = 0; j < 16; ++j) {
    float d = FromHalf(d16) * ysc[j];
    if (!d)
      continue;
    for (int ii = 0; ii < 16; ++ii) {
      int l = NearestInt(x[16 * j + ii] / d);
      l = std::max(-32, std::min(31, l));
      L[16 * j + ii] = static_cast<std::int8_t>(l + 32);
    }
  }
  std::uint8_t* ql = y;
  std::uint8_t* qh = y + 128;
  for (int j = 0; j < 256; j += 128) {
    for (int l = 0; l < 32; ++l) {
      const std::uint8_t q1 = L[j + l + 0] & 0xF;
      const std::uint8_t q2 = L[j + l + 32] & 0xF;
      const std::uint8_t q3 = L[j + l + 64] & 0xF;
      const std::uint8_t q4 = L[j + l + 96] & 0xF;
      ql[l + 0] = q1 | (q3 << 4);
      ql[l + 32] = q2 | (q4 << 4);
      qh[l] = static_cast<std::uint8_t>(
          (L[j + l] >> 4) | ((L[j + l + 32] >> 4) << 2) |
          ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6));
    }
    ql += 64;
    qh += 32;
  }
}

/// Device bytes of `type` (12 Q4_K, 14 Q6_K) for `bf16`.
std::vector<std::uint8_t> Device(int type, const std::uint16_t* bf16,
                                 std::size_t values) {
  const std::size_t block = type == 12 ? 144 : 210;
  void *src, *dst;
  Hip(hipMalloc(&src, values * 2));
  Hip(hipMalloc(&dst, values / 256 * block));
  Hip(hipMemcpy(src, bf16, values * 2, hipMemcpyHostToDevice));
  if (type == 12)
    q::rocm::QuantizeBf16ToQ4K(src, dst, values, nullptr);
  else
    q::rocm::QuantizeBf16ToQ6K(src, dst, values, nullptr);
  Hip(hipGetLastError());
  std::vector<std::uint8_t> out(values / 256 * block);
  Hip(hipMemcpy(out.data(), dst, out.size(), hipMemcpyDeviceToHost));
  (void)hipFree(src);
  (void)hipFree(dst);
  return out;
}

std::vector<std::uint8_t> Reference(int type, const std::uint16_t* bf16,
                                    std::size_t values) {
  const std::size_t block = type == 12 ? 144 : 210;
  std::vector<std::uint8_t> out(values / 256 * block);
  std::vector<float> x(256);
  for (std::size_t b = 0; b < values / 256; ++b) {
    for (int i = 0; i < 256; ++i)
      x[i] = Bf16(bf16[b * 256 + i]);
    (type == 12 ? RefQ4K : RefQ6K)(x.data(), &out[b * block]);
  }
  return out;
}

std::size_t Mismatched(const std::vector<std::uint8_t>& a,
                       const std::vector<std::uint8_t>& b, std::size_t block) {
  std::size_t bad = 0;
  for (std::size_t o = 0; o < a.size(); o += block)
    bad += std::memcmp(&a[o], &b[o], block) != 0;
  return bad;
}

void Synthetic() {
  std::mt19937 rng(77);
  std::normal_distribution<float> nd(0.f, 0.02f);
  std::student_t_distribution<float> heavy(3.f);
  constexpr std::size_t kBlocks = 4096;
  std::vector<std::uint16_t> v(kBlocks * 256);
  for (std::size_t b = 0; b < kBlocks; ++b) {
    const int kind = static_cast<int>(b % 8);
    for (int i = 0; i < 256; ++i) {
      float x = nd(rng);
      if (kind == 1)
        x = 0.01f * heavy(rng);  // outliers
      else if (kind == 2)
        x = 0.f;  // all zero
      else if (kind == 3)
        x = 0.125f;  // constant
      else if (kind == 4)
        x = std::fabs(x);  // one-sided
      else if (kind == 5 && i % 16 != 0)
        x = 0.f;  // sparse: mostly zero sub-blocks
      else if (kind == 6)
        x *= i < 128 ? 1e-4f : 1.f;  // tiny sub-blocks beside large ones
      v[b * 256 + i] = ToBf16(x);
    }
  }
  for (const int type : {12, 14}) {
    const auto dev = Device(type, v.data(), v.size());
    const auto ref = Reference(type, v.data(), v.size());
    const std::size_t bad = Mismatched(dev, ref, type == 12 ? 144 : 210);
    std::printf("synthetic %s: %zu of %zu blocks differ from ggml\n",
                type == 12 ? "Q4_K" : "Q6_K", bad, kBlocks);
    REQUIRE(bad == 0, "type %d: %zu blocks differ", type, bad);
  }
  // llama.cpp's Q6_K layers of a 5-layer drafter: 2 and 4.
  std::string more;
  for (int i = 0; i < 5; ++i)
    more += q::Dflash2MoreBits(i, 5) ? '1' : '0';
  REQUIRE(more == "00101", "more bits %s", more.c_str());
}

void Checkpoint(const char* dir, const char* gguf) {
  const auto c = q::Dflash2Checkpoint::Open(dir);
  std::string err;
  const auto r = gufo::core::GgufReader::OpenFile(gguf, &err);
  REQUIRE(r != nullptr, "%s", err.c_str());
  if (!r)
    return;
  std::size_t matrices = 0, bad_tensors = 0;
  for (const auto& t : c.tensors) {
    const auto* g = r->FindTensor(t.name);
    REQUIRE(g != nullptr, "%s missing from the GGUF", t.name.c_str());
    if (!g)
      continue;
    const std::size_t values = t.rows * t.cols;
    if (t.type == 0) {
      REQUIRE(g->type == gufo::core::GgmlType::kF32, "%s", t.name.c_str());
      std::vector<float> f(values);
      for (std::size_t i = 0; i < values; ++i)
        f[i] = Bf16(t.bf16[i]);
      REQUIRE(g->size_bytes == values * 4 &&
                  std::memcmp(g->data, f.data(), values * 4) == 0,
              "%s: F32 values differ", t.name.c_str());
      continue;
    }
    ++matrices;
    REQUIRE(static_cast<int>(g->type) == t.type, "%s: type %d, GGUF %d",
            t.name.c_str(), t.type, static_cast<int>(g->type));
    const auto dev = Device(t.type, t.bf16, values);
    const std::vector<std::uint8_t> want(
        static_cast<const std::uint8_t*>(g->data),
        static_cast<const std::uint8_t*>(g->data) + g->size_bytes);
    const std::size_t block = t.type == 12 ? 144 : 210;
    const std::size_t bad =
        dev.size() == want.size() ? Mismatched(dev, want, block) : values;
    if (bad != 0) {
      ++bad_tensors;
      std::fprintf(stderr, "%s (%s): %zu of %zu blocks differ\n",
                   t.name.c_str(), t.type == 12 ? "Q4_K" : "Q6_K", bad,
                   values / 256);
    }
  }
  std::printf("checkpoint: %zu tensors, %zu matrices, %zu differ from %s\n",
              c.tensors.size(), matrices, bad_tensors, gguf);
  REQUIRE(bad_tensors == 0, "%zu matrices differ", bad_tensors);
  REQUIRE(c.tensors.size() == r->GetTensors().size(), "%zu tensors, GGUF %zu",
          c.tensors.size(), r->GetTensors().size());
}

}  // namespace

int main(int argc, char** argv) {
  Synthetic();
  if (argc == 3)
    Checkpoint(argv[1], argv[2]);
  std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASS\n", g_fail);
  return g_fail ? 1 : 0;
}
