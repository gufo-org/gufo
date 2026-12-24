// GPU oracle test for NemoChonk Q6_K kernels: RepackQ6, EmbedQ6, MtpInputQ6,
// GemvQ6, draft-head Q6_K (ColumnEnergy / BuildSignMatrix / GatherGemvQ6*),
// RaBitQ head-screen Q6_K (BuildScreen / ScreenHead with and without LoRA
// delta), prefill WMMA GemmQ6 (kF16 / kF16x2 / Fold=true / Q6ScaleFoldExact /
// XH / YH / GemmQ6GdpConv), and GDP mega-kernels (GdpLayerMega / GdpBatchMega).
// Synthetic random block_q6_K data; no model files needed.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_draft_head.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_head_screen.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_batch.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_gdp.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_misc.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_prefill.hpp"

namespace hipk = gufo::models::nemochonk::hipk;

namespace {

int g_failures = 0;

void CheckHip(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error (%s): %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}
#define HIPC(x) CheckHip((x), #x)

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      ++g_failures;                                                         \
    }                                                                       \
  } while (false)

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
  float Signed() { return Uniform() * 2.0f - 1.0f; }
};

std::uint16_t FloatToHalfBits(float f) {
  const __half h = __float2half(f);
  std::uint16_t b = 0;
  std::memcpy(&b, &h, 2);
  return b;
}

float HalfBitsToFloat(std::uint16_t b) {
  __half h;
  std::memcpy(static_cast<void*>(&h), &b, 2);
  return __half2float(h);
}

// Independent CPU reference dequantization of raw GGML block_q6_K (210 bytes).
std::vector<float> CpuDequantQ6(const std::vector<std::uint8_t>& raw, int n,
                                int k) {
  const int bpr = k / 256;
  std::vector<float> out(static_cast<std::size_t>(n) * k);
  for (int row = 0; row < n; ++row) {
    for (int sb = 0; sb < bpr; ++sb) {
      const std::uint8_t* blk =
          raw.data() + (static_cast<std::size_t>(row) * bpr + sb) * 210;
      const std::uint8_t* ql = blk;
      const std::uint8_t* qh = blk + 128;
      const auto* sc = reinterpret_cast<const std::int8_t*>(blk + 192);
      std::uint16_t dbits = 0;
      std::memcpy(&dbits, blk + 208, 2);
      const float d = HalfBitsToFloat(dbits);
      float* dst = out.data() + static_cast<std::size_t>(row) * k + sb * 256;
      for (int half = 0; half < 2; ++half) {
        const std::uint8_t* qlh = ql + 64 * half;
        const std::uint8_t* qhh = qh + 32 * half;
        const std::int8_t* sch = sc + 8 * half;
        for (int l = 0; l < 32; ++l) {
          const int is = l / 16;
          const int q1 = static_cast<int>((qlh[l + 0] & 0xF) |
                                          (((qhh[l] >> 0) & 3) << 4)) -
                         32;
          const int q2 = static_cast<int>((qlh[l + 32] & 0xF) |
                                          (((qhh[l] >> 2) & 3) << 4)) -
                         32;
          const int q3 =
              static_cast<int>((qlh[l + 0] >> 4) | (((qhh[l] >> 4) & 3) << 4)) -
              32;
          const int q4 = static_cast<int>((qlh[l + 32] >> 4) |
                                          (((qhh[l] >> 6) & 3) << 4)) -
                         32;
          dst[128 * half + l + 0] = (d * static_cast<float>(sch[is + 0])) * q1;
          dst[128 * half + l + 32] = (d * static_cast<float>(sch[is + 2])) * q2;
          dst[128 * half + l + 64] = (d * static_cast<float>(sch[is + 4])) * q3;
          dst[128 * half + l + 96] = (d * static_cast<float>(sch[is + 6])) * q4;
        }
      }
    }
  }
  return out;
}

std::vector<std::uint8_t> MakeRawQ6(int n, int k, std::uint64_t seed,
                                    float d_scale = 0.004f) {
  Rng r(seed);
  const std::size_t blocks = static_cast<std::size_t>(n) * (k / 256);
  std::vector<std::uint8_t> raw(blocks * 210);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = raw.data() + b * 210;
    for (int i = 0; i < 192; ++i)
      blk[i] = static_cast<std::uint8_t>(r.Next() & 0xFFu);
    for (int i = 0; i < 16; ++i) {
      int s = static_cast<int>(r.Next() % 255) - 127;
      if (b == 0 && i == 0)
        s = -128;  // boundary int8 scale
      blk[192 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(s));
    }
    const float dv = std::clamp(
        d_scale * (0.25f + r.Uniform()) * ((r.Next() & 1u) ? 1.0f : -1.0f),
        -65504.0f, 65504.0f);
    const std::uint16_t db = FloatToHalfBits(dv);
    std::memcpy(blk + 208, &db, 2);
  }
  // Inject exact 6-bit boundary values (0 -> -32, 31 -> -1, 32 -> 0, 63 -> +31)
  // across all four quadrants (q1..q4) in superblock 0 so every ql_shift (0, 4)
  // and qh_shift (0, 2, 4, 6) path is verified.
  if (blocks > 0) {
    // q1 (ql[0..31] low, qh bits 0..1) and q3 (ql[0..31] high, qh bits 4..5)
    raw[0] = 0x00;    // q1=0, q3=0 (low)
    raw[128] = 0x00;  // q1=-32, q3=-32
    raw[1] = 0xFF;    // q1=15, q3=15 (low)
    raw[129] = 0xFF;  // q1=+31, q3=+31
    raw[2] = 0xFF;    // q1=15, q3=15 (low)
    raw[130] = 0x11;  // q1=31->-1, q3=31->-1
    raw[3] = 0x00;    // q1=0, q3=0 (low)
    raw[131] = 0x22;  // q1=32->0, q3=32->0
    // q2 (ql[32..63] low, qh bits 2..3) and q4 (ql[32..63] high, qh bits 6..7)
    raw[32 + 0] = 0x00;  // q2=-32, q4=-32 (with qh[0]=0x00)
    raw[32 + 1] = 0xFF;  // q2=+31, q4=+31 (with qh[1]=0xFF)
    raw[32 + 2] = 0xFF;  // q2=31->-1, q4=31->-1
    raw[130] |= 0x44;    // qh[2] bits 2..3=1, bits 6..7=1
    raw[32 + 3] = 0x00;  // q2=32->0, q4=32->0
    raw[131] |= 0x88;    // qh[3] bits 2..3=2, bits 6..7=2
  }
  return raw;
}

struct DevQ6 {
  hipk::Q6Matrix m{};
  std::uint8_t* ql{nullptr};
  std::uint8_t* qh{nullptr};
  std::int8_t* scales{nullptr};
  __half* d{nullptr};

  void Free() {
    (void)hipFree(ql);
    (void)hipFree(qh);
    (void)hipFree(scales);
    (void)hipFree(d);
    ql = qh = nullptr;
    scales = nullptr;
    d = nullptr;
  }
};

DevQ6 UploadQ6(const std::vector<std::uint8_t>& raw, int n, int k) {
  DevQ6 q;
  const int ld_ql = hipk::Q6RowStride(k);
  const auto rn = static_cast<std::size_t>(n);
  HIPC(hipMalloc(&q.ql, rn * ld_ql));
  HIPC(hipMalloc(&q.qh, rn * hipk::Q6QhStride(k)));
  HIPC(hipMalloc(&q.scales, rn * hipk::Q6ScStride(k)));
  HIPC(hipMalloc(&q.d, rn * (k / 256) * sizeof(__half)));
  void* raw_dev = nullptr;
  HIPC(hipMalloc(&raw_dev, raw.size()));
  HIPC(hipMemcpy(raw_dev, raw.data(), raw.size(), hipMemcpyHostToDevice));
  hipk::RepackQ6(nullptr, raw_dev, q.ql, q.qh, q.scales, q.d, raw.size() / 210,
                 k, ld_ql);
  HIPC(hipDeviceSynchronize());
  (void)hipFree(raw_dev);
  q.m = {q.ql, q.qh, q.scales, q.d, n, k, ld_ql};
  return q;
}

float Relu2Cpu(float v) {
  v = 16.0f * std::tanh(v * (1.0f / 16.0f));
  v = std::max(v, 0.0f);
  return v * v;
}

void TestRepackAndEmbed() {
  for (const int k : {768, 3072, 4096}) {
    const int n = 37;
    const auto raw = MakeRawQ6(n, k, 100 + k);
    const auto cpu = CpuDequantQ6(raw, n, k);
    DevQ6 dev = UploadQ6(raw, n, k);

    const std::vector<std::int32_t> ids = {0, 1, 13, 36, 7};
    const int rows = static_cast<int>(ids.size());
    std::int32_t* d_ids = nullptr;
    float* d_out = nullptr;
    HIPC(hipMalloc(&d_ids, rows * sizeof(std::int32_t)));
    HIPC(hipMalloc(&d_out, static_cast<std::size_t>(rows) * 3 * k * 4));
    HIPC(hipMemcpy(d_ids, ids.data(), rows * sizeof(std::int32_t),
                   hipMemcpyHostToDevice));
    hipk::EmbedQ6(nullptr, dev.m, d_ids, rows, d_out, 3);
    HIPC(hipDeviceSynchronize());
    std::vector<float> got(static_cast<std::size_t>(rows) * 3 * k);
    HIPC(hipMemcpy(got.data(), d_out, got.size() * sizeof(float),
                   hipMemcpyDeviceToHost));
    for (int t = 0; t < rows; ++t) {
      for (int c = 0; c < 3; ++c) {
        for (int i = 0; i < k; ++i) {
          const float exp = cpu[static_cast<std::size_t>(ids[t]) * k + i];
          const float act = got[(static_cast<std::size_t>(t) * 3 + c) * k + i];
          if (std::memcmp(&exp, &act, 4) != 0) {
            std::fprintf(stderr, "EmbedQ6 mismatch k=%d t=%d c=%d i=%d\n", k, t,
                         c, i);
            ++g_failures;
            goto next_k;
          }
        }
      }
    }
  next_k:
    (void)hipFree(d_ids);
    (void)hipFree(d_out);
    dev.Free();
  }
}

void TestMtpInputQ6() {
  constexpr int k = 3072, n = 32, rows = 16, ld_hid = 12352;
  const auto raw = MakeRawQ6(n, k, 202);
  const auto cpu = CpuDequantQ6(raw, n, k);
  DevQ6 dev = UploadQ6(raw, n, k);
  Rng r(203);
  std::vector<float> h(rows * k), enorm(k), hnorm(k);
  for (auto& v : h)
    v = r.Signed();
  for (auto& v : enorm)
    v = 0.5f + r.Uniform();
  for (auto& v : hnorm)
    v = 0.5f + r.Uniform();
  const std::vector<std::int32_t> ids = {0, 5,  19, 31, 1, 7,  13, 29,
                                         2, 11, 17, 23, 3, 14, 21, 30};
  std::int32_t* d_ids = nullptr;
  float *d_emb = nullptr, *d_h = nullptr, *d_en = nullptr, *d_hn = nullptr,
        *d_hid = nullptr;
  HIPC(hipMalloc(&d_ids, rows * sizeof(std::int32_t)));
  HIPC(hipMalloc(&d_emb, rows * k * 4));
  HIPC(hipMalloc(&d_h, rows * k * 4));
  HIPC(hipMalloc(&d_en, k * 4));
  HIPC(hipMalloc(&d_hn, k * 4));
  HIPC(hipMalloc(&d_hid, rows * ld_hid * 4));
  HIPC(hipMemcpy(d_ids, ids.data(), rows * 4, hipMemcpyHostToDevice));
  HIPC(hipMemcpy(d_h, h.data(), h.size() * 4, hipMemcpyHostToDevice));
  HIPC(hipMemcpy(d_en, enorm.data(), k * 4, hipMemcpyHostToDevice));
  HIPC(hipMemcpy(d_hn, hnorm.data(), k * 4, hipMemcpyHostToDevice));
  hipk::MtpInputQ6(nullptr, dev.m.ql, dev.m.qh, dev.m.scales, dev.m.d, k,
                   dev.m.ld_ql, d_ids, rows, d_emb, d_h, d_en, d_hn, d_hid,
                   ld_hid, 1e-5f);
  HIPC(hipDeviceSynchronize());
  std::vector<float> got_emb(rows * k), got_hid(rows * ld_hid);
  HIPC(hipMemcpy(got_emb.data(), d_emb, got_emb.size() * 4,
                 hipMemcpyDeviceToHost));
  HIPC(hipMemcpy(got_hid.data(), d_hid, got_hid.size() * 4,
                 hipMemcpyDeviceToHost));
  float max_err = 0.0f;
  for (int t = 0; t < rows; ++t) {
    double ss_e = 0.0, ss_h = 0.0;
    for (int i = 0; i < k; ++i) {
      const float e = cpu[static_cast<std::size_t>(ids[t]) * k + i];
      CHECK(std::memcmp(&e, &got_emb[t * k + i], 4) == 0);
      ss_e += static_cast<double>(e) * e;
      ss_h += static_cast<double>(h[t * k + i]) * h[t * k + i];
    }
    const float se = 1.0f / std::sqrt(static_cast<float>(ss_e / k) + 1e-5f);
    const float sh = 1.0f / std::sqrt(static_cast<float>(ss_h / k) + 1e-5f);
    for (int i = 0; i < k; ++i) {
      const float e = cpu[static_cast<std::size_t>(ids[t]) * k + i];
      max_err = std::max(
          max_err, std::fabs(got_hid[t * ld_hid + i] - e * se * enorm[i]));
      max_err = std::max(max_err, std::fabs(got_hid[t * ld_hid + k + i] -
                                            h[t * k + i] * sh * hnorm[i]));
    }
  }
  CHECK(max_err < 1e-5f);
  // Also test null-ids launch-arg path (MtpIds): single row and multi-row.
  hipk::MtpIds single_arg{{ids[2]}};
  hipk::MtpInputQ6(nullptr, dev.m.ql, dev.m.qh, dev.m.scales, dev.m.d, k,
                   dev.m.ld_ql, nullptr, 1, d_emb, d_h + 2 * k, d_en, d_hn,
                   d_hid, ld_hid, 1e-5f, single_arg);
  HIPC(hipDeviceSynchronize());
  std::vector<float> got_one(k);
  HIPC(hipMemcpy(got_one.data(), d_emb, k * 4, hipMemcpyDeviceToHost));
  for (int i = 0; i < k; ++i) {
    const float e = cpu[static_cast<std::size_t>(ids[2]) * k + i];
    CHECK(std::memcmp(&e, &got_one[i], 4) == 0);
  }
  hipk::MtpIds multi_arg{};
  for (int t = 0; t < rows; ++t)
    multi_arg.id[t] = ids[t];
  hipk::MtpInputQ6(nullptr, dev.m.ql, dev.m.qh, dev.m.scales, dev.m.d, k,
                   dev.m.ld_ql, nullptr, rows, d_emb, d_h, d_en, d_hn, d_hid,
                   ld_hid, 1e-5f, multi_arg);
  HIPC(hipDeviceSynchronize());
  std::vector<float> got_multi(rows * ld_hid);
  HIPC(hipMemcpy(got_multi.data(), d_hid, got_multi.size() * 4,
                 hipMemcpyDeviceToHost));
  CHECK(std::memcmp(got_multi.data(), got_hid.data(), got_multi.size() * 4) ==
        0);
  (void)hipFree(d_ids);
  (void)hipFree(d_emb);
  (void)hipFree(d_h);
  (void)hipFree(d_en);
  (void)hipFree(d_hn);
  (void)hipFree(d_hid);
  dev.Free();
}

void TestGemvQ6() {
  struct Case {
    int n, k;
  };
  const Case cases[] = {
      {193, 768}, {3072, 1536}, {3072, 3072}, {333, 4096}, {128, 12288}};
  for (const auto& c : cases) {
    const int max_rows = 11;
    const auto raw = MakeRawQ6(c.n, c.k, 300 + c.n * 7 + c.k);
    const auto w = CpuDequantQ6(raw, c.n, c.k);
    DevQ6 dev = UploadQ6(raw, c.n, c.k);
    Rng r(400 + c.k);
    const int ldx = hipk::ActStride(c.k);
    std::vector<float> x(static_cast<std::size_t>(max_rows) * ldx, 0.0f);
    for (int t = 0; t < max_rows; ++t)
      for (int i = 0; i < c.k; ++i)
        x[static_cast<std::size_t>(t) * ldx + i] = r.Signed();
    float *d_x = nullptr, *d_y = nullptr;
    HIPC(hipMalloc(&d_x, x.size() * 4));
    HIPC(hipMalloc(&d_y, static_cast<std::size_t>(max_rows) * c.n * 4));
    HIPC(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice));

    // Reference CPU matmul (FP64 accumulation).
    std::vector<float> ref(static_cast<std::size_t>(max_rows) * c.n);
    for (int t = 0; t < max_rows; ++t) {
      for (int row = 0; row < c.n; ++row) {
        double acc = 0.0;
        for (int i = 0; i < c.k; ++i)
          acc +=
              static_cast<double>(w[static_cast<std::size_t>(row) * c.k + i]) *
              static_cast<double>(x[static_cast<std::size_t>(t) * ldx + i]);
        ref[static_cast<std::size_t>(t) * c.n + row] = static_cast<float>(acc);
      }
    }

    // 1-row baseline for bit-exact row invariance check across all batch sizes.
    std::vector<float> row1(static_cast<std::size_t>(max_rows) * c.n);
    for (int t = 0; t < max_rows; ++t) {
      hipk::GemvQ6(nullptr, dev.m, d_x + static_cast<std::size_t>(t) * ldx, ldx,
                   d_y + static_cast<std::size_t>(t) * c.n, c.n, 1,
                   hipk::Epilogue::kStore);
    }
    HIPC(hipDeviceSynchronize());
    HIPC(hipMemcpy(row1.data(), d_y, row1.size() * 4, hipMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (std::size_t i = 0; i < ref.size(); ++i)
      max_err = std::max(max_err, std::fabs(row1[i] - ref[i]));
    CHECK(max_err < 1e-3f);

    for (const int rows : {2, 3, 4, 5, 6, 7, 8, 9, 11}) {
      hipk::GemvQ6(nullptr, dev.m, d_x, ldx, d_y, c.n, rows,
                   hipk::Epilogue::kStore);
      HIPC(hipDeviceSynchronize());
      std::vector<float> got(static_cast<std::size_t>(rows) * c.n);
      HIPC(hipMemcpy(got.data(), d_y, got.size() * 4, hipMemcpyDeviceToHost));
      CHECK(std::memcmp(got.data(), row1.data(), got.size() * 4) == 0);
    }

    // Check kAdd and kRelu2 epilogues across rows = 1, 2, 4 (covering both
    // kTokens <= 2 and >= 3, kK = 3072 exact and k % 512 == 256 tail) +
    // SliceRows.
    for (const int ep_rows : {1, 2, 4}) {
      std::vector<float> bias(static_cast<std::size_t>(ep_rows) * c.n);
      for (auto& v : bias)
        v = r.Signed();
      HIPC(hipMemcpy(d_y, bias.data(), bias.size() * 4, hipMemcpyHostToDevice));
      hipk::GemvQ6(nullptr, dev.m, d_x, ldx, d_y, c.n, ep_rows,
                   hipk::Epilogue::kAdd);
      HIPC(hipDeviceSynchronize());
      std::vector<float> got_add(bias.size());
      HIPC(hipMemcpy(got_add.data(), d_y, got_add.size() * 4,
                     hipMemcpyDeviceToHost));
      for (std::size_t i = 0; i < bias.size(); ++i) {
        const float exp = bias[i] + row1[i];
        CHECK(std::memcmp(&exp, &got_add[i], 4) == 0);
      }

      hipk::GemvQ6(nullptr, dev.m, d_x, ldx, d_y, c.n, ep_rows,
                   hipk::Epilogue::kRelu2);
      HIPC(hipDeviceSynchronize());
      std::vector<float> got_r2(bias.size());
      HIPC(hipMemcpy(got_r2.data(), d_y, got_r2.size() * 4,
                     hipMemcpyDeviceToHost));
      float max_r2 = 0.0f;
      for (std::size_t i = 0; i < bias.size(); ++i)
        max_r2 = std::max(max_r2, std::fabs(got_r2[i] - Relu2Cpu(row1[i])));
      CHECK(max_r2 < 1e-4f);
    }

    // SliceRows bit-exact match.
    const int slice_r0 = 17, slice_n = 64;
    const hipk::Q6Matrix sliced = dev.m.SliceRows(slice_r0, slice_n);
    hipk::GemvQ6(nullptr, sliced, d_x, ldx, d_y, slice_n, 3,
                 hipk::Epilogue::kStore);
    HIPC(hipDeviceSynchronize());
    std::vector<float> got_sl(static_cast<std::size_t>(3) * slice_n);
    HIPC(hipMemcpy(got_sl.data(), d_y, got_sl.size() * 4,
                   hipMemcpyDeviceToHost));
    for (int t = 0; t < 3; ++t)
      CHECK(std::memcmp(got_sl.data() + t * slice_n,
                        row1.data() + t * c.n + slice_r0, slice_n * 4) == 0);

    (void)hipFree(d_x);
    (void)hipFree(d_y);
    dev.Free();
  }
}

void TestDraftHeadAndScreenQ6() {
  constexpr int n = 4096, k = 3072, rows = 16, m_gather = 256;
  auto raw = MakeRawQ6(n, k, 505, 0.002f);
  // Make row 0 all-zero (+0.0f / -0.0f via d = -0.0f on second block) so every
  // selected dim in BuildSignMatrix exercises the >= 0.0f sign-tie rule!
  const int bpr = k / 256;
  for (int sb = 0; sb < bpr; ++sb) {
    std::uint8_t* blk = raw.data() + sb * 210;
    const std::uint16_t dz = (sb & 1) ? 0x8000u : 0x0000u;
    std::memcpy(blk + 208, &dz, 2);
  }
  const auto w = CpuDequantQ6(raw, n, k);
  DevQ6 dev = UploadQ6(raw, n, k);

  // 1. ColumnEnergy (with and without sum) & BuildSignMatrix (with SignRow
  // interleaving) against CPU reference.
  float* d_energy = nullptr;
  HIPC(hipMalloc(&d_energy, 2 * k * 4));
  hipk::ColumnEnergy(nullptr, dev.m, d_energy, d_energy + k);
  HIPC(hipDeviceSynchronize());
  std::vector<float> energy(k), col_sum(k);
  HIPC(hipMemcpy(energy.data(), d_energy, k * 4, hipMemcpyDeviceToHost));
  HIPC(hipMemcpy(col_sum.data(), d_energy + k, k * 4, hipMemcpyDeviceToHost));
  double e_num = 0.0, e_den = 0.0, s_num = 0.0, s_den = 0.0;
  for (int i = 0; i < k; ++i) {
    double e = 0.0, m = 0.0;
    for (int r = 0; r < n; r += 16) {
      const double v = w[static_cast<std::size_t>(r) * k + i];
      e += v * v;
      m += v;
    }
    const double diff = static_cast<double>(energy[i]) - e;
    e_num += diff * diff;
    e_den += e * e;
    const double sdiff = static_cast<double>(col_sum[i]) - m;
    s_num += sdiff * sdiff;
    s_den += m * m;
  }
  const double rel_e = std::sqrt(e_num / std::max(e_den, 1e-30));
  const double rel_s = std::sqrt(s_num / std::max(s_den, 1e-30));
  if (rel_e >= 1e-5 || rel_s >= 1e-5)
    std::fprintf(stderr, "ColumnEnergy rel_err=%.6g sum_rel_err=%.6g\n", rel_e,
                 rel_s);
  CHECK(rel_e < 1e-5);
  CHECK(rel_s < 1e-5);
  // Also verify sum == nullptr path produces bit-identical energy.
  hipk::ColumnEnergy(nullptr, dev.m, d_energy);
  HIPC(hipDeviceSynchronize());
  std::vector<float> energy_nosum(k);
  HIPC(hipMemcpy(energy_nosum.data(), d_energy, k * 4, hipMemcpyDeviceToHost));
  CHECK(std::memcmp(energy.data(), energy_nosum.data(), k * 4) == 0);

  std::vector<std::int32_t> dims(k);
  std::iota(dims.begin(), dims.end(), 0);
  std::stable_sort(dims.begin(), dims.end(),
                   [&](int a, int b) { return energy[a] > energy[b]; });
  dims.resize(hipk::kSignDims);
  std::sort(dims.begin(), dims.end());
  std::int32_t* d_dims = nullptr;
  std::uint32_t* d_bits = nullptr;
  float* d_scale = nullptr;
  HIPC(hipMalloc(&d_dims, dims.size() * 4));
  HIPC(hipMalloc(&d_bits,
                 static_cast<std::size_t>(hipk::kSignDims / 32) * n * 4));
  HIPC(hipMalloc(&d_scale, n * 4));
  HIPC(hipMemcpy(d_dims, dims.data(), dims.size() * 4, hipMemcpyHostToDevice));
  hipk::BuildSignMatrix(nullptr, dev.m, d_dims, d_bits, d_scale);
  HIPC(hipDeviceSynchronize());
  std::vector<std::uint32_t> bits(
      static_cast<std::size_t>(hipk::kSignDims / 32) * n);
  std::vector<float> scale(n);
  HIPC(hipMemcpy(bits.data(), d_bits, bits.size() * 4, hipMemcpyDeviceToHost));
  HIPC(hipMemcpy(scale.data(), d_scale, scale.size() * 4,
                 hipMemcpyDeviceToHost));
  for (int slot : {0, 1, 137, 2048, n - 1}) {
    const int row = hipk::SignRow(slot, n);
    double sum = 0.0;
    for (int wd = 0; wd < hipk::kSignDims / 32; ++wd) {
      std::uint32_t exp_word = 0;
      for (int i = 0; i < 32; ++i) {
        const float v =
            w[static_cast<std::size_t>(row) * k + dims[wd * 32 + i]];
        exp_word |= (v >= 0.0f ? 1u : 0u) << i;
        sum += std::fabs(v);
      }
      CHECK(bits[static_cast<std::size_t>(wd) * n + slot] == exp_word);
    }
    CHECK(std::fabs(scale[slot] - static_cast<float>(sum / hipk::kSignDims)) <
          1e-5f);
  }

  // 2. GatherGemvQ6 & GatherGemvQ6Lanes bit-exact match with GemvQ6.
  Rng r(606);
  std::vector<float> x(rows * k);
  for (auto& v : x)
    v = r.Signed();
  float *d_x = nullptr, *d_full = nullptr, *d_gath = nullptr;
  HIPC(hipMalloc(&d_x, x.size() * 4));
  HIPC(hipMalloc(&d_full, static_cast<std::size_t>(rows) * n * 4));
  HIPC(hipMalloc(&d_gath, static_cast<std::size_t>(rows) * m_gather * 4));
  HIPC(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice));
  hipk::GemvQ6(nullptr, dev.m, d_x, k, d_full, n, rows, hipk::Epilogue::kStore);
  std::vector<std::int32_t> g_ids(rows * m_gather);
  for (auto& id : g_ids)
    id = static_cast<std::int32_t>(r.Next() % n);
  std::int32_t* d_gids = nullptr;
  HIPC(hipMalloc(&d_gids, g_ids.size() * 4));
  HIPC(
      hipMemcpy(d_gids, g_ids.data(), g_ids.size() * 4, hipMemcpyHostToDevice));
  hipk::GatherGemvQ6(nullptr, dev.m, d_gids, m_gather, d_x, d_gath);
  HIPC(hipDeviceSynchronize());
  std::vector<float> full(static_cast<std::size_t>(rows) * n);
  std::vector<float> gath(static_cast<std::size_t>(rows) * m_gather);
  HIPC(hipMemcpy(full.data(), d_full, full.size() * 4, hipMemcpyDeviceToHost));
  HIPC(hipMemcpy(gath.data(), d_gath, m_gather * 4, hipMemcpyDeviceToHost));
  for (int j = 0; j < m_gather; ++j)
    CHECK(std::memcmp(&gath[j], &full[g_ids[j]], 4) == 0);

  hipk::GatherGemvQ6Lanes(nullptr, dev.m, d_gids, m_gather, d_x, k, rows,
                          d_gath);
  HIPC(hipDeviceSynchronize());
  HIPC(hipMemcpy(gath.data(), d_gath, gath.size() * 4, hipMemcpyDeviceToHost));
  for (int l = 0; l < rows; ++l)
    for (int j = 0; j < m_gather; ++j)
      CHECK(std::memcmp(&gath[l * m_gather + j],
                        &full[l * n + g_ids[l * m_gather + j]], 4) == 0);

  // 3. RaBitQ BuildScreen + ScreenHead at margins 0.0, -4.61, -5.30 across
  // rows = 1, 2, 4, 8, 16, both with and without LoRA delta.
  void* d_sketch = nullptr;
  void* d_sc = nullptr;
  float* d_scr = nullptr;
  float* d_delta = nullptr;
  HIPC(hipMalloc(&d_sketch, hipk::ScreenBytes(n, k)));
  HIPC(hipMalloc(&d_sc, hipk::ScreenScratchBytes(n, hipk::kScreenRows)));
  HIPC(hipMalloc(&d_scr, static_cast<std::size_t>(rows) * n * 4));
  HIPC(hipMalloc(&d_delta, static_cast<std::size_t>(rows) * n * 4));
  std::vector<float> cols(k), mean(k);
  for (int i = 0; i < k; ++i) {
    cols[i] = 0.5f + 1.5f * r.Uniform();
    mean[i] = col_sum[i] * cols[i];
  }
  const hipk::ScreenMatrix sm =
      hipk::BuildScreen(nullptr, dev.m, cols.data(), mean.data(), d_sketch);
  CHECK(sm.prefix != nullptr);
  std::vector<float> delta(static_cast<std::size_t>(rows) * n);
  for (auto& v : delta)
    v = 0.25f * r.Signed();
  HIPC(hipMemcpy(d_delta, delta.data(), delta.size() * 4,
                 hipMemcpyHostToDevice));
  for (const bool with_delta : {false, true}) {
    for (const int nr : {1, 2, 4, 8, 16}) {
      for (const float margin : {0.0f, -4.61f, -5.30f}) {
        hipk::ScreenHead(nullptr, dev.m, sm, d_x, k, d_scr, n, nr, d_sc, margin,
                         with_delta ? d_delta : nullptr);
        HIPC(hipDeviceSynchronize());
        std::vector<float> scr(static_cast<std::size_t>(nr) * n);
        HIPC(hipMemcpy(scr.data(), d_scr, scr.size() * 4,
                       hipMemcpyDeviceToHost));
        for (int t = 0; t < nr; ++t) {
          const float* fr = full.data() + static_cast<std::size_t>(t) * n;
          const float* dr = delta.data() + static_cast<std::size_t>(t) * n;
          const float* sr = scr.data() + static_cast<std::size_t>(t) * n;
          auto exact_at = [&](int i) {
            return with_delta ? fr[i] + dr[i] : fr[i];
          };
          int best_i = 0;
          float lmax = exact_at(0);
          for (int i = 1; i < n; ++i) {
            const float v = exact_at(i);
            if (v > lmax) {
              lmax = v;
              best_i = i;
            }
          }
          // True argmax must survive and match bit-for-bit.
          CHECK(std::memcmp(&sr[best_i], &lmax, 4) == 0);
          int kept = 0;
          for (int i = 0; i < n; ++i) {
            const float ev = exact_at(i);
            if (ev >= lmax + margin)
              CHECK(std::memcmp(&sr[i], &ev, 4) == 0);
            if (sr[i] != -std::numeric_limits<float>::infinity()) {
              CHECK(std::memcmp(&sr[i], &ev, 4) == 0);
              ++kept;
            }
          }
          CHECK(kept > 0 && kept < n);
        }
      }
    }
  }

  // 4. ScreenHead edge cases: zero-d row, skewed sparse groups, and large
  // finite d (within RaBitQ's 1e30 energy guard).
  {
    constexpr int en = 512, ek = 3072;
    auto eraw = MakeRawQ6(en, ek, 616, 0.002f);
    const int ebpr = ek / 256;
    // Row 0: d = 0.0f everywhere.
    for (int sb = 0; sb < ebpr; ++sb) {
      const std::uint16_t z = 0;
      std::memcpy(eraw.data() + sb * 210 + 208, &z, 2);
    }
    // Row 1: large finite d = 150.0f with scale = -128 and q = -32 -> |w| =
    // 614,400 (s[0] ~ 3.8e11 < 1e30). Must NOT produce NaN or prune!
    {
      std::uint8_t* blk = eraw.data() + (1 * ebpr) * 210;
      const std::uint16_t big_d = FloatToHalfBits(150.0f);
      std::memcpy(blk + 208, &big_d, 2);
      blk[192] = static_cast<std::uint8_t>(static_cast<std::int8_t>(-128));
      blk[0] = 0x00;
      blk[128] = 0x00;
    }
    // Row 2: skewed half-zero 32-element groups (even sub-scale = 127, odd =
    // 0).
    for (int sb = 0; sb < ebpr; ++sb) {
      std::uint8_t* blk = eraw.data() + (2 * ebpr + sb) * 210;
      for (int i = 0; i < 16; ++i)
        blk[192 + i] = static_cast<std::uint8_t>((i & 1) ? 0 : 127);
    }
    DevQ6 edev = UploadQ6(eraw, en, ek);
    void* esketch = nullptr;
    void* esc = nullptr;
    float *efull = nullptr, *escr = nullptr;
    HIPC(hipMalloc(&esketch, hipk::ScreenBytes(en, ek)));
    HIPC(hipMalloc(&esc, hipk::ScreenScratchBytes(en, hipk::kScreenRows)));
    HIPC(hipMalloc(&efull, 2 * en * 4));
    HIPC(hipMalloc(&escr, 2 * en * 4));
    std::vector<float> ecols(ek, 1.0f), emean(ek, 0.0f);
    const hipk::ScreenMatrix esm =
        hipk::BuildScreen(nullptr, edev.m, ecols.data(), emean.data(), esketch);
    CHECK(esm.prefix != nullptr);
    hipk::GemvQ6(nullptr, edev.m, d_x, k, efull, en, 2, hipk::Epilogue::kStore);
    hipk::ScreenHead(nullptr, edev.m, esm, d_x, k, escr, en, 2, esc, -5.30f);
    HIPC(hipDeviceSynchronize());
    std::vector<float> ef(2 * en), es(2 * en);
    HIPC(hipMemcpy(ef.data(), efull, ef.size() * 4, hipMemcpyDeviceToHost));
    HIPC(hipMemcpy(es.data(), escr, es.size() * 4, hipMemcpyDeviceToHost));
    for (int t = 0; t < 2; ++t) {
      int best_i = 0;
      for (int i = 1; i < en; ++i)
        if (ef[t * en + i] > ef[t * en + best_i])
          best_i = i;
      const float lmax = ef[t * en + best_i];
      CHECK(std::memcmp(&es[t * en + best_i], &ef[t * en + best_i], 4) == 0);
      for (int i = 0; i < en; ++i) {
        if (ef[t * en + i] >= lmax - 5.30f)
          CHECK(std::memcmp(&es[t * en + i], &ef[t * en + i], 4) == 0);
      }
    }
    // Non-finite d (NaN) must disable the screen (return empty ScreenMatrix).
    {
      auto nan_raw = eraw;
      const std::uint16_t nan_d = 0x7E00u;
      std::memcpy(nan_raw.data() + (3 * ebpr) * 210 + 208, &nan_d, 2);
      DevQ6 ndev = UploadQ6(nan_raw, en, ek);
      const hipk::ScreenMatrix nsm = hipk::BuildScreen(
          nullptr, ndev.m, ecols.data(), emean.data(), esketch);
      CHECK(nsm.prefix == nullptr);
      ndev.Free();
    }
    (void)hipFree(esketch);
    (void)hipFree(esc);
    (void)hipFree(efull);
    (void)hipFree(escr);
    edev.Free();
  }

  (void)hipFree(d_energy);
  (void)hipFree(d_dims);
  (void)hipFree(d_bits);
  (void)hipFree(d_scale);
  (void)hipFree(d_x);
  (void)hipFree(d_full);
  (void)hipFree(d_gath);
  (void)hipFree(d_gids);
  (void)hipFree(d_sketch);
  (void)hipFree(d_sc);
  (void)hipFree(d_scr);
  (void)hipFree(d_delta);
  dev.Free();
}

void TestPrefillGemmQ6() {
  // 1. Accuracy, XH/YH, kAdd/kRelu2, kF16x2, non-multiple-of-256 n (n = 608 =
  // 2*256 + 96), and row invariance across batch sizes.
  constexpr int n = 608, k = 3072, total_rows = 263;
  const auto raw = MakeRawQ6(n, k, 707, 0.002f);
  DevQ6 dev = UploadQ6(raw, n, k);
  Rng r(808);
  const int ldx = hipk::ActStride(k);
  std::vector<float> x(static_cast<std::size_t>(total_rows) * ldx, 0.0f);
  std::vector<_Float16> x16(x.size(), static_cast<_Float16>(0.0f));
  for (int t = 0; t < total_rows; ++t) {
    for (int i = 0; i < k; ++i) {
      const float v = r.Signed();
      x[static_cast<std::size_t>(t) * ldx + i] = v;
      x16[static_cast<std::size_t>(t) * ldx + i] = static_cast<_Float16>(v);
    }
  }
  float *d_x = nullptr, *d_y = nullptr, *d_ref = nullptr;
  _Float16 *d_x16 = nullptr, *d_y16 = nullptr;
  HIPC(hipMalloc(&d_x, x.size() * 4));
  HIPC(hipMalloc(&d_x16, x16.size() * 2));
  HIPC(hipMalloc(&d_y, static_cast<std::size_t>(total_rows) * n * 4));
  HIPC(hipMalloc(&d_y16, static_cast<std::size_t>(total_rows) * n * 2));
  HIPC(hipMalloc(&d_ref, static_cast<std::size_t>(total_rows) * n * 4));
  HIPC(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice));
  HIPC(hipMemcpy(d_x16, x16.data(), x16.size() * 2, hipMemcpyHostToDevice));

  hipk::GemvQ6(nullptr, dev.m, d_x, ldx, d_ref, n, total_rows,
               hipk::Epilogue::kStore);
  hipk::GemmQ6(nullptr, dev.m, d_x, ldx, d_y, n, total_rows,
               hipk::Epilogue::kStore, hipk::ActPrecision::kF16);
  HIPC(hipDeviceSynchronize());
  std::vector<float> ref(static_cast<std::size_t>(total_rows) * n);
  std::vector<float> full_f16(ref.size());
  HIPC(hipMemcpy(ref.data(), d_ref, ref.size() * 4, hipMemcpyDeviceToHost));
  HIPC(hipMemcpy(full_f16.data(), d_y, full_f16.size() * 4,
                 hipMemcpyDeviceToHost));

  double f16_num = 0.0, f16_den = 0.0;
  float max_err_f16 = 0.0f;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(full_f16[i]) - ref[i];
    f16_num += d * d;
    f16_den += static_cast<double>(ref[i]) * ref[i];
    max_err_f16 = std::max(max_err_f16, std::fabs(full_f16[i] - ref[i]));
  }
  const double rel_f16 = std::sqrt(f16_num / std::max(f16_den, 1e-30));
  std::printf("  GemmQ6 kF16   rel_err=%.6g max_abs=%.6g\n", rel_f16,
              max_err_f16);
  CHECK(rel_f16 < 1e-3);

  // Bit-identical F16-input (XH=true) vs F32-input (XH=false).
  hipk::GemmQ6(nullptr, dev.m, d_x16, ldx, d_y, n, total_rows,
               hipk::Epilogue::kStore);
  HIPC(hipDeviceSynchronize());
  std::vector<float> got_xh(ref.size());
  HIPC(hipMemcpy(got_xh.data(), d_y, got_xh.size() * 4, hipMemcpyDeviceToHost));
  CHECK(std::memcmp(got_xh.data(), full_f16.data(), got_xh.size() * 4) == 0);

  // Row invariance across batch splits (1, 7, 64, 128, 135) for both XH=false
  // and XH=true, plus Epilogue::kAdd and Epilogue::kRelu2 (YH=false).
  for (const int step : {1, 7, 64, 128, 135}) {
    for (int t0 = 0; t0 < total_rows; t0 += step) {
      const int nr = std::min(step, total_rows - t0);
      hipk::GemmQ6(nullptr, dev.m, d_x + static_cast<std::size_t>(t0) * ldx,
                   ldx, d_y + static_cast<std::size_t>(t0) * n, n, nr,
                   hipk::Epilogue::kStore, hipk::ActPrecision::kF16);
    }
    HIPC(hipDeviceSynchronize());
    std::vector<float> got(ref.size());
    HIPC(hipMemcpy(got.data(), d_y, got.size() * 4, hipMemcpyDeviceToHost));
    CHECK(std::memcmp(got.data(), full_f16.data(), got.size() * 4) == 0);
  }
  {
    std::vector<float> bias(ref.size());
    for (auto& v : bias)
      v = r.Signed();
    for (const bool use_xh : {false, true}) {
      HIPC(hipMemcpy(d_y, bias.data(), bias.size() * 4, hipMemcpyHostToDevice));
      if (use_xh)
        hipk::GemmQ6(nullptr, dev.m, d_x16, ldx, d_y, n, total_rows,
                     hipk::Epilogue::kAdd);
      else
        hipk::GemmQ6(nullptr, dev.m, d_x, ldx, d_y, n, total_rows,
                     hipk::Epilogue::kAdd, hipk::ActPrecision::kF16);
      HIPC(hipDeviceSynchronize());
      std::vector<float> got_add(ref.size());
      HIPC(hipMemcpy(got_add.data(), d_y, got_add.size() * 4,
                     hipMemcpyDeviceToHost));
      for (std::size_t i = 0; i < ref.size(); ++i) {
        const float exp = bias[i] + full_f16[i];
        CHECK(std::memcmp(&exp, &got_add[i], 4) == 0);
      }
      if (use_xh)
        hipk::GemmQ6(nullptr, dev.m, d_x16, ldx, d_y, n, total_rows,
                     hipk::Epilogue::kRelu2);
      else
        hipk::GemmQ6(nullptr, dev.m, d_x, ldx, d_y, n, total_rows,
                     hipk::Epilogue::kRelu2, hipk::ActPrecision::kF16);
      HIPC(hipDeviceSynchronize());
      std::vector<float> got_r2(ref.size());
      HIPC(hipMemcpy(got_r2.data(), d_y, got_r2.size() * 4,
                     hipMemcpyDeviceToHost));
      for (std::size_t i = 0; i < ref.size(); ++i) {
        const float exp = Relu2Cpu(full_f16[i]);
        CHECK(std::fabs(got_r2[i] - exp) < 1e-4f);
      }
    }
  }

  // YH=true (F32->F16 and F16->F16 with kRelu2).
  hipk::GemmQ6(nullptr, dev.m, d_x, ldx, d_y16, n, total_rows);
  HIPC(hipDeviceSynchronize());
  std::vector<_Float16> got_y16(ref.size());
  HIPC(hipMemcpy(got_y16.data(), d_y16, got_y16.size() * 2,
                 hipMemcpyDeviceToHost));
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const _Float16 exp = static_cast<_Float16>(full_f16[i]);
    CHECK(std::memcmp(&exp, &got_y16[i], 2) == 0);
  }
  hipk::GemmQ6(nullptr, dev.m, d_x16, ldx, d_y16, n, total_rows,
               hipk::Epilogue::kRelu2);
  HIPC(hipDeviceSynchronize());
  HIPC(hipMemcpy(got_y16.data(), d_y16, got_y16.size() * 2,
                 hipMemcpyDeviceToHost));
  double r2_num = 0.0, r2_den = 0.0;
  float max_yh_r2 = 0.0f;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const float exp = Relu2Cpu(full_f16[i]);
    const float act = static_cast<float>(got_y16[i]);
    const double d = static_cast<double>(act) - exp;
    r2_num += d * d;
    r2_den += static_cast<double>(exp) * exp;
    max_yh_r2 = std::max(max_yh_r2, std::fabs(act - exp));
  }
  const double rel_r2 = std::sqrt(r2_num / std::max(r2_den, 1e-30));
  std::printf("  GemmQ6 YH r2  rel_err=%.6g max_abs=%.6g\n", rel_r2, max_yh_r2);
  CHECK(rel_r2 < 1e-3);

  // kF16x2 (Split=true) tighter accuracy vs GemvQ6.
  hipk::GemmQ6(nullptr, dev.m, d_x, ldx, d_y, n, total_rows,
               hipk::Epilogue::kStore, hipk::ActPrecision::kF16x2);
  HIPC(hipDeviceSynchronize());
  std::vector<float> got_x2(ref.size());
  HIPC(hipMemcpy(got_x2.data(), d_y, got_x2.size() * 4, hipMemcpyDeviceToHost));
  double x2_num = 0.0, x2_den = 0.0;
  float max_err_x2 = 0.0f;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(got_x2[i]) - ref[i];
    x2_num += d * d;
    x2_den += static_cast<double>(ref[i]) * ref[i];
    max_err_x2 = std::max(max_err_x2, std::fabs(got_x2[i] - ref[i]));
  }
  const double rel_x2 = std::sqrt(x2_num / std::max(x2_den, 1e-30));
  std::printf("  GemmQ6 kF16x2 rel_err=%.6g max_abs=%.6g\n", rel_x2,
              max_err_x2);
  CHECK(rel_x2 < 1e-5);
  // kF16x2 (Split=true, TMW=4) row invariance across tile/tail splits.
  for (const int step : {1, 16, 17, 48, 49, 64, 65}) {
    for (int t0 = 0; t0 < total_rows; t0 += step) {
      const int nr = std::min(step, total_rows - t0);
      hipk::GemmQ6(nullptr, dev.m, d_x + static_cast<std::size_t>(t0) * ldx,
                   ldx, d_y + static_cast<std::size_t>(t0) * n, n, nr,
                   hipk::Epilogue::kStore, hipk::ActPrecision::kF16x2);
    }
    HIPC(hipDeviceSynchronize());
    std::vector<float> got(ref.size());
    HIPC(hipMemcpy(got.data(), d_y, got.size() * 4, hipMemcpyDeviceToHost));
    CHECK(std::memcmp(got.data(), got_x2.data(), got.size() * 4) == 0);
  }

  // 2. Extreme scale guard: zero, min F16 subnormal (2^-24), tiny (1e-4),
  // large (100.0), and max finite F16 (65504.0).
  for (const float extreme_d : {0.0f, 5.9604645e-8f, 1e-4f, 100.0f, 65504.0f}) {
    const auto eraw = MakeRawQ6(256, 768, 909, extreme_d);
    DevQ6 edev = UploadQ6(eraw, 256, 768);
    hipk::GemvQ6(nullptr, edev.m, d_x, ldx, d_ref, 256, 17,
                 hipk::Epilogue::kStore);
    hipk::GemmQ6(nullptr, edev.m, d_x, ldx, d_y, 256, 17,
                 hipk::Epilogue::kStore, hipk::ActPrecision::kF16);
    HIPC(hipDeviceSynchronize());
    std::vector<float> er(17 * 256), eg(17 * 256);
    HIPC(hipMemcpy(er.data(), d_ref, er.size() * 4, hipMemcpyDeviceToHost));
    HIPC(hipMemcpy(eg.data(), d_y, eg.size() * 4, hipMemcpyDeviceToHost));
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < er.size(); ++i) {
      CHECK(std::isfinite(eg[i]));
      const double d = static_cast<double>(eg[i]) - er[i];
      num += d * d;
      den += static_cast<double>(er[i]) * er[i];
    }
    CHECK(std::sqrt(num / std::max(den, 1e-30)) < 1e-3);
    edev.Free();
  }

  // 3. GemmQ6GdpConv (both F16 and F32 inputs) vs GemmQ6 + GdpConv.
  // ch = 12800 crosses kGdpVOff (12288) so both L2-normalized q/k channels
  // [0, 12288) and unnormalized v channels [12288, 12800) are exercised, plus
  // non-conv tail [12800, 13056).
  {
    constexpr int gn = 13056, gk = 512, ch = 12800, norm_ch = 12288,
                  grows = 140;
    const auto graw = MakeRawQ6(gn, gk, 1111, 0.002f);
    DevQ6 gdev = UploadQ6(graw, gn, gk);
    std::vector<float> cw(ch * 4), hist0(3 * ch);
    for (auto& v : cw)
      v = r.Signed();
    for (auto& v : hist0)
      v = r.Signed();
    float *d_cw = nullptr, *d_h1 = nullptr, *d_h2 = nullptr, *d_h3 = nullptr,
          *d_p1 = nullptr, *d_p2 = nullptr, *d_p3 = nullptr, *d_c1 = nullptr,
          *d_c2 = nullptr, *d_c3 = nullptr, *d_cap1 = nullptr,
          *d_cap2 = nullptr;
    HIPC(hipMalloc(&d_cw, cw.size() * 4));
    HIPC(hipMalloc(&d_h1, hist0.size() * 4));
    HIPC(hipMalloc(&d_h2, hist0.size() * 4));
    HIPC(hipMalloc(&d_h3, hist0.size() * 4));
    HIPC(hipMalloc(&d_p1, static_cast<std::size_t>(grows) * gn * 4));
    HIPC(hipMalloc(&d_p2, static_cast<std::size_t>(grows) * gn * 4));
    HIPC(hipMalloc(&d_p3, static_cast<std::size_t>(grows) * gn * 4));
    HIPC(hipMalloc(&d_c1, static_cast<std::size_t>(grows) * ch * 4));
    HIPC(hipMalloc(&d_c2, static_cast<std::size_t>(grows) * ch * 4));
    HIPC(hipMalloc(&d_c3, static_cast<std::size_t>(grows) * ch * 4));
    HIPC(hipMalloc(&d_cap1, static_cast<std::size_t>(3) * ch * 4));
    HIPC(hipMalloc(&d_cap2, static_cast<std::size_t>(3) * ch * 4));
    HIPC(hipMemcpy(d_cw, cw.data(), cw.size() * 4, hipMemcpyHostToDevice));
    HIPC(
        hipMemcpy(d_h1, hist0.data(), hist0.size() * 4, hipMemcpyHostToDevice));
    HIPC(
        hipMemcpy(d_h2, hist0.data(), hist0.size() * 4, hipMemcpyHostToDevice));
    HIPC(
        hipMemcpy(d_h3, hist0.data(), hist0.size() * 4, hipMemcpyHostToDevice));

    hipk::RowCaptures cap1{};
    cap1.n = 1;
    cap1.rows[0] = 69;
    cap1.dst[0] = d_cap1;
    hipk::RowCaptures cap2{};
    cap2.n = 1;
    cap2.rows[0] = 69;
    cap2.dst[0] = d_cap2;

    // Unfused reference: GemmQ6 (F16) -> GdpConvCapture + GdpConv.
    hipk::GemmQ6(nullptr, gdev.m, d_x16, ldx, d_p1, gn, grows,
                 hipk::Epilogue::kStore);
    hipk::GdpConvCapture(nullptr, d_p1, gn, d_h1, ch, cap1);
    hipk::GdpConv(nullptr, d_p1, gn, d_h1, d_cw, d_c1, ch, grows);
    // Fused: GemmQ6GdpConv (F16 input) with capture.
    hipk::GemmQ6GdpConv(nullptr, gdev.m, d_x16, ldx, d_p2, gn, d_cw, d_h2, d_c2,
                        ch, norm_ch, grows, &cap2);
    // Fused: GemmQ6GdpConv (F32 input, matches F16-converted x).
    hipk::GemmQ6GdpConv(nullptr, gdev.m, d_x, ldx, d_p3, gn, d_cw, d_h3, d_c3,
                        ch, norm_ch, grows);
    HIPC(hipDeviceSynchronize());

    std::vector<float> p1(static_cast<std::size_t>(grows) * gn),
        p2(static_cast<std::size_t>(grows) * gn),
        p3(static_cast<std::size_t>(grows) * gn),
        c1(static_cast<std::size_t>(grows) * ch),
        c2(static_cast<std::size_t>(grows) * ch),
        c3(static_cast<std::size_t>(grows) * ch), h1(3 * ch), h2(3 * ch),
        h3(3 * ch), cap1_h(3 * ch), cap2_h(3 * ch);
    HIPC(hipMemcpy(p1.data(), d_p1, p1.size() * 4, hipMemcpyDeviceToHost));
    HIPC(hipMemcpy(p2.data(), d_p2, p2.size() * 4, hipMemcpyDeviceToHost));
    HIPC(hipMemcpy(p3.data(), d_p3, p3.size() * 4, hipMemcpyDeviceToHost));
    HIPC(hipMemcpy(c1.data(), d_c1, c1.size() * 4, hipMemcpyDeviceToHost));
    HIPC(hipMemcpy(c2.data(), d_c2, c2.size() * 4, hipMemcpyDeviceToHost));
    HIPC(hipMemcpy(c3.data(), d_c3, c3.size() * 4, hipMemcpyDeviceToHost));
    HIPC(hipMemcpy(h1.data(), d_h1, h1.size() * 4, hipMemcpyDeviceToHost));
    HIPC(hipMemcpy(h2.data(), d_h2, h2.size() * 4, hipMemcpyDeviceToHost));
    HIPC(hipMemcpy(h3.data(), d_h3, h3.size() * 4, hipMemcpyDeviceToHost));
    HIPC(hipMemcpy(cap1_h.data(), d_cap1, cap1_h.size() * 4,
                   hipMemcpyDeviceToHost));
    HIPC(hipMemcpy(cap2_h.data(), d_cap2, cap2_h.size() * 4,
                   hipMemcpyDeviceToHost));

    // Non-conv tail columns [ch, gn) of proj must match bit-for-bit.
    for (int t = 0; t < grows; ++t) {
      CHECK(std::memcmp(&p1[static_cast<std::size_t>(t) * gn + ch],
                        &p2[static_cast<std::size_t>(t) * gn + ch],
                        (gn - ch) * 4) == 0);
      CHECK(std::memcmp(&p2[static_cast<std::size_t>(t) * gn + ch],
                        &p3[static_cast<std::size_t>(t) * gn + ch],
                        (gn - ch) * 4) == 0);
    }
    // Updated conv history and captured mid-batch history must match
    // bit-for-bit.
    CHECK(std::memcmp(h1.data(), h2.data(), h1.size() * 4) == 0);
    CHECK(std::memcmp(h2.data(), h3.data(), h2.size() * 4) == 0);
    CHECK(std::memcmp(cap1_h.data(), cap2_h.data(), cap1_h.size() * 4) == 0);
    // F16-input and F32-input(kF16) fused conv outputs must match bit-for-bit.
    CHECK(std::memcmp(c2.data(), c3.data(), c2.size() * 4) == 0);
    // Conv outputs vs unfused GdpConv: unnormed channels [norm_ch, ch) match
    // bit-for-bit; normed channels [0, norm_ch) match within L2 norm reduction.
    double c_num = 0.0, c_den = 0.0;
    float max_c_err = 0.0f;
    for (std::size_t i = 0; i < c1.size(); ++i) {
      const double d = static_cast<double>(c1[i]) - c2[i];
      c_num += d * d;
      c_den += static_cast<double>(c1[i]) * c1[i];
      max_c_err = std::max(max_c_err, std::fabs(c1[i] - c2[i]));
    }
    const double rel_c = std::sqrt(c_num / std::max(c_den, 1e-30));
    std::printf("  GemmQ6GdpConv rel_err=%.6g max_abs=%.6g\n", rel_c,
                max_c_err);
    CHECK(rel_c < 1e-5);

    // Boundary row counts (1, 2, 3, 127, 128, 129) vs GemmQ6 + GdpConv.
    for (const int brows : {1, 2, 3, 127, 128, 129}) {
      HIPC(hipMemcpy(d_h1, hist0.data(), hist0.size() * 4,
                     hipMemcpyHostToDevice));
      HIPC(hipMemcpy(d_h2, hist0.data(), hist0.size() * 4,
                     hipMemcpyHostToDevice));
      hipk::GemmQ6(nullptr, gdev.m, d_x16, ldx, d_p1, gn, brows,
                   hipk::Epilogue::kStore);
      hipk::GdpConv(nullptr, d_p1, gn, d_h1, d_cw, d_c1, ch, brows);
      hipk::GemmQ6GdpConv(nullptr, gdev.m, d_x16, ldx, d_p2, gn, d_cw, d_h2,
                          d_c2, ch, norm_ch, brows);
      HIPC(hipDeviceSynchronize());
      HIPC(hipMemcpy(h1.data(), d_h1, h1.size() * 4, hipMemcpyDeviceToHost));
      HIPC(hipMemcpy(h2.data(), d_h2, h2.size() * 4, hipMemcpyDeviceToHost));
      CHECK(std::memcmp(h1.data(), h2.data(), h1.size() * 4) == 0);
      HIPC(hipMemcpy(c1.data(), d_c1, static_cast<std::size_t>(brows) * ch * 4,
                     hipMemcpyDeviceToHost));
      HIPC(hipMemcpy(c2.data(), d_c2, static_cast<std::size_t>(brows) * ch * 4,
                     hipMemcpyDeviceToHost));
      double bn = 0.0, bd = 0.0;
      for (std::size_t i = 0; i < static_cast<std::size_t>(brows) * ch; ++i) {
        const double d = static_cast<double>(c1[i]) - c2[i];
        bn += d * d;
        bd += static_cast<double>(c1[i]) * c1[i];
      }
      CHECK(std::sqrt(bn / std::max(bd, 1e-30)) < 1e-5);
    }

    (void)hipFree(d_cw);
    (void)hipFree(d_h1);
    (void)hipFree(d_h2);
    (void)hipFree(d_h3);
    (void)hipFree(d_p1);
    (void)hipFree(d_p2);
    (void)hipFree(d_p3);
    (void)hipFree(d_c1);
    (void)hipFree(d_c2);
    (void)hipFree(d_c3);
    (void)hipFree(d_cap1);
    (void)hipFree(d_cap2);
    gdev.Free();
  }

  // 4. Q6ScaleFoldExact load-time guard and Fold=true fast path (kF16, XH,
  // YH, kAdd, kRelu2, GemmQ6GdpConv, and bit-exact row invariance).
  {
    CHECK(hipk::Q6ScaleFoldExact(nullptr, dev.m));
    // Boundary checks on Q6ScaleFoldExact:
    //  - Pass: tiny (1e-6), zero (+0.0f and -0.0f), exact min 2^-22, exact max
    //    2047/256, and sc = -128 in range.
    //  - Fail: below 2^-22 (2^-24), above 2047/256 (8.0f -> 8 * 256 * 32 >
    //  65504),
    //    +inf, -inf, NaN, and failure injected in row >= 1 on k = 4096 (where
    //    Q6QhStride(4096) = 1088 and Q6ScStride(4096) = 320 are padded!).
    {
      const auto r_tiny = MakeRawQ6(64, 256, 1201, 1e-6f);
      DevQ6 dt = UploadQ6(r_tiny, 64, 256);
      CHECK(hipk::Q6ScaleFoldExact(nullptr, dt.m));
      dt.Free();

      auto r_zero = MakeRawQ6(64, 256, 1202, 0.0f);
      const std::uint16_t neg0 = 0x8000u;
      std::memcpy(r_zero.data() + 208, &neg0, 2);  // -0.0f
      DevQ6 dz = UploadQ6(r_zero, 64, 256);
      CHECK(hipk::Q6ScaleFoldExact(nullptr, dz.m));
      dz.Free();

      // Exact min boundary 2^-22 (d = 2^-22 subnormal 0x0004, sc = 1) and exact
      // max boundary 2047/256 (d = 7.99609375f, sc = 1) + sc = -128 in range.
      auto r_edge = MakeRawQ6(64, 256, 1206, 0.002f);
      const std::uint16_t d_min = 0x0004u;  // 4 * 2^-24 = 2^-22
      std::memcpy(r_edge.data() + 208, &d_min, 2);
      for (int i = 0; i < 16; ++i)
        r_edge[192 + i] = static_cast<std::uint8_t>(i == 0 ? 1 : 0);
      const std::uint16_t d_max = FloatToHalfBits(2047.0f / 256.0f);
      std::memcpy(r_edge.data() + 210 + 208, &d_max, 2);
      for (int i = 0; i < 16; ++i)
        r_edge[210 + 192 + i] = static_cast<std::uint8_t>(i == 0 ? 1 : 0);
      const std::uint16_t d_m128 = FloatToHalfBits(0.062f);
      std::memcpy(r_edge.data() + 2 * 210 + 208, &d_m128, 2);
      for (int i = 0; i < 16; ++i)
        r_edge[2 * 210 + 192 + i] = static_cast<std::uint8_t>(
            static_cast<std::int8_t>(i == 0 ? -128 : 0));
      DevQ6 de = UploadQ6(r_edge, 64, 256);
      CHECK(hipk::Q6ScaleFoldExact(nullptr, de.m));
      de.Free();

      auto r_low = MakeRawQ6(64, 256, 1203, 0.002f);
      r_low[192] = 1;
      const std::uint16_t d_sub = 0x0001u;  // 2^-24 < 2^-22
      std::memcpy(r_low.data() + 208, &d_sub, 2);
      DevQ6 dl = UploadQ6(r_low, 64, 256);
      CHECK(!hipk::Q6ScaleFoldExact(nullptr, dl.m));
      dl.Free();

      // Exact overflow boundary: 8.0f = 2048/256 -> 8 * 256 * 32 = 65536 >
      // 65504.
      auto r_hi = MakeRawQ6(64, 256, 1204, 0.002f);
      for (int i = 0; i < 16; ++i)
        r_hi[192 + i] = static_cast<std::uint8_t>(i == 0 ? 1 : 0);
      const std::uint16_t d_hi = FloatToHalfBits(8.0f);
      std::memcpy(r_hi.data() + 208, &d_hi, 2);
      DevQ6 dh = UploadQ6(r_hi, 64, 256);
      CHECK(!hipk::Q6ScaleFoldExact(nullptr, dh.m));
      dh.Free();

      for (const std::uint16_t bad_d : {std::uint16_t{0x7C00u},     // +inf
                                        std::uint16_t{0xFC00u},     // -inf
                                        std::uint16_t{0x7E00u}}) {  // NaN
        auto r_bad = MakeRawQ6(64, 256, 1205, 0.002f);
        std::memcpy(r_bad.data() + 208, &bad_d, 2);
        DevQ6 db = UploadQ6(r_bad, 64, 256);
        CHECK(!hipk::Q6ScaleFoldExact(nullptr, db.m));
        db.Free();
      }

      // Padded Q6QhStride / Q6ScStride check at k = 4096: valid passes, then
      // failure injected into row 5 (non-zero row exercises padded ld_sc).
      constexpr int pk = 4096, pn = 32;
      auto r_pad = MakeRawQ6(pn, pk, 1207, 0.001f);
      DevQ6 dp_ok = UploadQ6(r_pad, pn, pk);
      CHECK(hipk::Q6ScaleFoldExact(nullptr, dp_ok.m));
      const int ldx4 = hipk::ActStride(pk);
      std::vector<float> hx4(33 * ldx4, 0.0f);
      for (int t = 0; t < 33; ++t)
        for (int i = 0; i < pk; ++i)
          hx4[static_cast<std::size_t>(t) * ldx4 + i] = r.Signed();
      float *d_x4 = nullptr, *d_r4 = nullptr, *d_y4 = nullptr;
      HIPC(hipMalloc(&d_x4, hx4.size() * 4));
      HIPC(hipMalloc(&d_r4, 33 * pn * 4));
      HIPC(hipMalloc(&d_y4, 33 * pn * 4));
      HIPC(hipMemcpy(d_x4, hx4.data(), hx4.size() * 4, hipMemcpyHostToDevice));
      hipk::GemvQ6(nullptr, dp_ok.m, d_x4, ldx4, d_r4, pn, 33,
                   hipk::Epilogue::kStore);
      for (const bool use_fold : {false, true}) {
        hipk::Q6Matrix m4 = dp_ok.m;
        m4.fold_ok = use_fold;
        hipk::GemmQ6(nullptr, m4, d_x4, ldx4, d_y4, pn, 33,
                     hipk::Epilogue::kStore, hipk::ActPrecision::kF16);
        HIPC(hipDeviceSynchronize());
        std::vector<float> hr4(33 * pn), hy4(33 * pn);
        HIPC(
            hipMemcpy(hr4.data(), d_r4, hr4.size() * 4, hipMemcpyDeviceToHost));
        HIPC(
            hipMemcpy(hy4.data(), d_y4, hy4.size() * 4, hipMemcpyDeviceToHost));
        double n4 = 0.0, d4 = 0.0;
        for (std::size_t i = 0; i < hr4.size(); ++i) {
          const double diff = static_cast<double>(hy4[i]) - hr4[i];
          n4 += diff * diff;
          d4 += static_cast<double>(hr4[i]) * hr4[i];
        }
        CHECK(std::sqrt(n4 / std::max(d4, 1e-30)) < 1e-3);
      }
      // Also verify ColumnEnergy (with sum) at k = 4096 (padded strides).
      float* pen = nullptr;
      HIPC(hipMalloc(&pen, 2 * pk * 4));
      hipk::ColumnEnergy(nullptr, dp_ok.m, pen, pen + pk);
      HIPC(hipDeviceSynchronize());
      std::vector<float> pe(pk), ps(pk);
      HIPC(hipMemcpy(pe.data(), pen, pk * 4, hipMemcpyDeviceToHost));
      HIPC(hipMemcpy(ps.data(), pen + pk, pk * 4, hipMemcpyDeviceToHost));
      const auto pw = CpuDequantQ6(r_pad, pn, pk);
      double pen_n = 0.0, pen_d = 0.0, psm_n = 0.0, psm_d = 0.0;
      for (int i = 0; i < pk; ++i) {
        double e = 0.0, m = 0.0;
        for (int r0 = 0; r0 < pn; r0 += 16) {
          const double v = pw[static_cast<std::size_t>(r0) * pk + i];
          e += v * v;
          m += v;
        }
        const double de = static_cast<double>(pe[i]) - e;
        const double dm = static_cast<double>(ps[i]) - m;
        pen_n += de * de;
        pen_d += e * e;
        psm_n += dm * dm;
        psm_d += m * m;
      }
      CHECK(std::sqrt(pen_n / std::max(pen_d, 1e-30)) < 1e-5);
      CHECK(std::sqrt(psm_n / std::max(psm_d, 1e-30)) < 1e-5);
      (void)hipFree(pen);
      (void)hipFree(d_x4);
      (void)hipFree(d_r4);
      (void)hipFree(d_y4);
      dp_ok.Free();

      // Now inject an out-of-range scale into row 5, superblock 11 (k = 4096).
      const std::size_t bad_blk = 5 * (pk / 256) + 11;
      r_pad[bad_blk * 210 + 192 + 7] = 127;
      const std::uint16_t d_over = FloatToHalfBits(0.1f);  // 12.7 > 7.996
      std::memcpy(r_pad.data() + bad_blk * 210 + 208, &d_over, 2);
      DevQ6 dp_bad = UploadQ6(r_pad, pn, pk);
      CHECK(!hipk::Q6ScaleFoldExact(nullptr, dp_bad.m));
      dp_bad.Free();
    }

    // Fold=true accuracy, XH/YH, kAdd/kRelu2, GemmQ6GdpConv, and row
    // invariance.
    hipk::Q6Matrix fm = dev.m;
    fm.fold_ok = true;
    hipk::GemmQ6(nullptr, fm, d_x, ldx, d_y, n, total_rows,
                 hipk::Epilogue::kStore, hipk::ActPrecision::kF16);
    HIPC(hipDeviceSynchronize());
    std::vector<float> fold_full(ref.size());
    HIPC(hipMemcpy(fold_full.data(), d_y, fold_full.size() * 4,
                   hipMemcpyDeviceToHost));
    double fn = 0.0, fd = 0.0;
    float fmax = 0.0f;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const double d = static_cast<double>(fold_full[i]) - ref[i];
      fn += d * d;
      fd += static_cast<double>(ref[i]) * ref[i];
      fmax = std::max(fmax, std::fabs(fold_full[i] - ref[i]));
    }
    const double rel_fold = std::sqrt(fn / std::max(fd, 1e-30));
    std::printf("  GemmQ6 Fold   rel_err=%.6g max_abs=%.6g\n", rel_fold, fmax);
    CHECK(rel_fold < 1e-3);

    // XH=true matches F32-input bit-for-bit under Fold=true.
    hipk::GemmQ6(nullptr, fm, d_x16, ldx, d_y, n, total_rows,
                 hipk::Epilogue::kStore);
    HIPC(hipDeviceSynchronize());
    std::vector<float> fold_xh(ref.size());
    HIPC(hipMemcpy(fold_xh.data(), d_y, fold_xh.size() * 4,
                   hipMemcpyDeviceToHost));
    CHECK(std::memcmp(fold_xh.data(), fold_full.data(), fold_xh.size() * 4) ==
          0);

    // Fold=true kAdd, kRelu2 (YH=false), and YH=true (kStore & kRelu2).
    {
      std::vector<float> fbias(ref.size());
      for (auto& v : fbias)
        v = r.Signed();
      HIPC(hipMemcpy(d_y, fbias.data(), fbias.size() * 4,
                     hipMemcpyHostToDevice));
      hipk::GemmQ6(nullptr, fm, d_x, ldx, d_y, n, total_rows,
                   hipk::Epilogue::kAdd, hipk::ActPrecision::kF16);
      HIPC(hipDeviceSynchronize());
      std::vector<float> fadd(ref.size());
      HIPC(hipMemcpy(fadd.data(), d_y, fadd.size() * 4, hipMemcpyDeviceToHost));
      for (std::size_t i = 0; i < ref.size(); ++i) {
        const float exp = fbias[i] + fold_full[i];
        CHECK(std::memcmp(&exp, &fadd[i], 4) == 0);
      }
      hipk::GemmQ6(nullptr, fm, d_x16, ldx, d_y, n, total_rows,
                   hipk::Epilogue::kRelu2);
      HIPC(hipDeviceSynchronize());
      std::vector<float> fr2(ref.size());
      HIPC(hipMemcpy(fr2.data(), d_y, fr2.size() * 4, hipMemcpyDeviceToHost));
      for (std::size_t i = 0; i < ref.size(); ++i)
        CHECK(std::fabs(fr2[i] - Relu2Cpu(fold_full[i])) < 1e-4f);

      hipk::GemmQ6(nullptr, fm, d_x, ldx, d_y16, n, total_rows);
      HIPC(hipDeviceSynchronize());
      std::vector<_Float16> fy16(ref.size());
      HIPC(hipMemcpy(fy16.data(), d_y16, fy16.size() * 2,
                     hipMemcpyDeviceToHost));
      for (std::size_t i = 0; i < ref.size(); ++i) {
        const _Float16 exp = static_cast<_Float16>(fold_full[i]);
        CHECK(std::memcmp(&exp, &fy16[i], 2) == 0);
      }
      hipk::GemmQ6(nullptr, fm, d_x16, ldx, d_y16, n, total_rows,
                   hipk::Epilogue::kRelu2);
      HIPC(hipDeviceSynchronize());
      HIPC(hipMemcpy(fy16.data(), d_y16, fy16.size() * 2,
                     hipMemcpyDeviceToHost));
      double yr_n = 0.0, yr_d = 0.0;
      for (std::size_t i = 0; i < ref.size(); ++i) {
        const float exp = Relu2Cpu(fold_full[i]);
        const double d = static_cast<double>(static_cast<float>(fy16[i])) - exp;
        yr_n += d * d;
        yr_d += static_cast<double>(exp) * exp;
      }
      CHECK(std::sqrt(yr_n / std::max(yr_d, 1e-30)) < 1e-3);
    }

    // Fold=true GemmQ6GdpConv (both xh=true and xh=false) vs Fold GemmQ6 +
    // GdpConv.
    {
      constexpr int gn = 13056, gk = 512, ch = 12800, norm_ch = 12288,
                    grows = 67;
      const auto graw = MakeRawQ6(gn, gk, 1212, 0.002f);
      DevQ6 gdev = UploadQ6(graw, gn, gk);
      CHECK(hipk::Q6ScaleFoldExact(nullptr, gdev.m));
      gdev.m.fold_ok = true;
      std::vector<float> cw(ch * 4), hist0(3 * ch);
      for (auto& v : cw)
        v = r.Signed();
      for (auto& v : hist0)
        v = r.Signed();
      float *d_cw = nullptr, *d_h1 = nullptr, *d_h2 = nullptr, *d_h3 = nullptr,
            *d_p1 = nullptr, *d_p2 = nullptr, *d_p3 = nullptr, *d_c1 = nullptr,
            *d_c2 = nullptr, *d_c3 = nullptr;
      HIPC(hipMalloc(&d_cw, cw.size() * 4));
      HIPC(hipMalloc(&d_h1, hist0.size() * 4));
      HIPC(hipMalloc(&d_h2, hist0.size() * 4));
      HIPC(hipMalloc(&d_h3, hist0.size() * 4));
      HIPC(hipMalloc(&d_p1, static_cast<std::size_t>(grows) * gn * 4));
      HIPC(hipMalloc(&d_p2, static_cast<std::size_t>(grows) * gn * 4));
      HIPC(hipMalloc(&d_p3, static_cast<std::size_t>(grows) * gn * 4));
      HIPC(hipMalloc(&d_c1, static_cast<std::size_t>(grows) * ch * 4));
      HIPC(hipMalloc(&d_c2, static_cast<std::size_t>(grows) * ch * 4));
      HIPC(hipMalloc(&d_c3, static_cast<std::size_t>(grows) * ch * 4));
      HIPC(hipMemcpy(d_cw, cw.data(), cw.size() * 4, hipMemcpyHostToDevice));
      HIPC(hipMemcpy(d_h1, hist0.data(), hist0.size() * 4,
                     hipMemcpyHostToDevice));
      HIPC(hipMemcpy(d_h2, hist0.data(), hist0.size() * 4,
                     hipMemcpyHostToDevice));
      HIPC(hipMemcpy(d_h3, hist0.data(), hist0.size() * 4,
                     hipMemcpyHostToDevice));
      hipk::GemmQ6(nullptr, gdev.m, d_x16, ldx, d_p1, gn, grows,
                   hipk::Epilogue::kStore);
      hipk::GdpConv(nullptr, d_p1, gn, d_h1, d_cw, d_c1, ch, grows);
      hipk::GemmQ6GdpConv(nullptr, gdev.m, d_x16, ldx, d_p2, gn, d_cw, d_h2,
                          d_c2, ch, norm_ch, grows);
      hipk::GemmQ6GdpConv(nullptr, gdev.m, d_x, ldx, d_p3, gn, d_cw, d_h3, d_c3,
                          ch, norm_ch, grows);
      HIPC(hipDeviceSynchronize());
      std::vector<float> p1(grows * gn), p2(grows * gn), p3(grows * gn),
          c1(grows * ch), c2(grows * ch), c3(grows * ch), h1(3 * ch),
          h2(3 * ch), h3(3 * ch);
      HIPC(hipMemcpy(p1.data(), d_p1, p1.size() * 4, hipMemcpyDeviceToHost));
      HIPC(hipMemcpy(p2.data(), d_p2, p2.size() * 4, hipMemcpyDeviceToHost));
      HIPC(hipMemcpy(p3.data(), d_p3, p3.size() * 4, hipMemcpyDeviceToHost));
      HIPC(hipMemcpy(c1.data(), d_c1, c1.size() * 4, hipMemcpyDeviceToHost));
      HIPC(hipMemcpy(c2.data(), d_c2, c2.size() * 4, hipMemcpyDeviceToHost));
      HIPC(hipMemcpy(c3.data(), d_c3, c3.size() * 4, hipMemcpyDeviceToHost));
      HIPC(hipMemcpy(h1.data(), d_h1, h1.size() * 4, hipMemcpyDeviceToHost));
      HIPC(hipMemcpy(h2.data(), d_h2, h2.size() * 4, hipMemcpyDeviceToHost));
      HIPC(hipMemcpy(h3.data(), d_h3, h3.size() * 4, hipMemcpyDeviceToHost));
      for (int t = 0; t < grows; ++t) {
        CHECK(std::memcmp(&p1[t * gn + ch], &p2[t * gn + ch], (gn - ch) * 4) ==
              0);
        CHECK(std::memcmp(&p2[t * gn + ch], &p3[t * gn + ch], (gn - ch) * 4) ==
              0);
      }
      CHECK(std::memcmp(h1.data(), h2.data(), h1.size() * 4) == 0);
      CHECK(std::memcmp(h2.data(), h3.data(), h2.size() * 4) == 0);
      CHECK(std::memcmp(c2.data(), c3.data(), c2.size() * 4) == 0);
      double cn = 0.0, cd = 0.0;
      for (std::size_t i = 0; i < c1.size(); ++i) {
        const double d = static_cast<double>(c1[i]) - c2[i];
        cn += d * d;
        cd += static_cast<double>(c1[i]) * c1[i];
      }
      CHECK(std::sqrt(cn / std::max(cd, 1e-30)) < 1e-5);
      for (void* p : {static_cast<void*>(d_cw), static_cast<void*>(d_h1),
                      static_cast<void*>(d_h2), static_cast<void*>(d_h3),
                      static_cast<void*>(d_p1), static_cast<void*>(d_p2),
                      static_cast<void*>(d_p3), static_cast<void*>(d_c1),
                      static_cast<void*>(d_c2), static_cast<void*>(d_c3)})
        (void)hipFree(p);
      gdev.Free();
    }

    // Bit-exact row invariance under Fold=true across batch splits.
    for (const int step : {1, 7, 64, 128, 135}) {
      for (int t0 = 0; t0 < total_rows; t0 += step) {
        const int nr = std::min(step, total_rows - t0);
        hipk::GemmQ6(nullptr, fm, d_x + static_cast<std::size_t>(t0) * ldx, ldx,
                     d_y + static_cast<std::size_t>(t0) * n, n, nr,
                     hipk::Epilogue::kStore, hipk::ActPrecision::kF16);
      }
      HIPC(hipDeviceSynchronize());
      std::vector<float> got(ref.size());
      HIPC(hipMemcpy(got.data(), d_y, got.size() * 4, hipMemcpyDeviceToHost));
      CHECK(std::memcmp(got.data(), fold_full.data(), got.size() * 4) == 0);
    }

    // kF16x2 must ignore fold_ok and match Fold=false kF16x2 bit-for-bit.
    hipk::GemmQ6(nullptr, fm, d_x, ldx, d_y, n, total_rows,
                 hipk::Epilogue::kStore, hipk::ActPrecision::kF16x2);
    HIPC(hipDeviceSynchronize());
    std::vector<float> fold_x2(ref.size());
    HIPC(hipMemcpy(fold_x2.data(), d_y, fold_x2.size() * 4,
                   hipMemcpyDeviceToHost));
    CHECK(std::memcmp(fold_x2.data(), got_x2.data(), fold_x2.size() * 4) == 0);
  }

  (void)hipFree(d_x);
  (void)hipFree(d_x16);
  (void)hipFree(d_y);
  (void)hipFree(d_y16);
  (void)hipFree(d_ref);
  dev.Free();
}

void TestGdpMegaAndBatchQ6() {
  // Exact NemoChonk GDP mixer shapes.
  constexpr int kEmbd = 3072;
  constexpr int kHeads = 24;
  constexpr int kKey = 128;
  constexpr int kVal = 64;
  constexpr int kSteps = 3;
  constexpr int kCh = 16896;
  constexpr int kGateOff = kCh;
  constexpr int kAbOff = kGateOff + kHeads * kVal;              // 18432
  constexpr int kProjRows = kAbOff + kHeads + kSteps * kHeads;  // 18528
  constexpr int kOutK = kHeads * kVal;                          // 1536
  constexpr int kDeltaRow = kSteps * kHeads * kVal;             // 4608
  constexpr int kStateFloats = kHeads * kVal * kKey;            // 196608
  constexpr int kMaxRows = 16;
  constexpr int kLdX = hipk::ActStride(kEmbd);
  constexpr int kLdO = kOutK;
  constexpr float kEps = 1e-5f;

  // Build Q6_K gdp_proj (18528 x 3072), Q6_K gdp_out (3072 x 1536), and Q8_0
  // gdp_out (3072 x 1536) for hybrid tail testing.
  const auto proj_raw = MakeRawQ6(kProjRows, kEmbd, 2001, 0.001f);
  const auto out_raw = MakeRawQ6(kEmbd, kOutK, 2002, 0.001f);
  DevQ6 proj_q6 = UploadQ6(proj_raw, kProjRows, kEmbd);
  DevQ6 out_q6 = UploadQ6(out_raw, kEmbd, kOutK);
  const hipk::QuantMatrix proj_qm = {{}, proj_q6.m, true};
  const hipk::QuantMatrix out_qm = {{}, out_q6.m, true};

  // Q8_0 proj_w and out_w for hybrid (Q6_K+Q8_0 and Q8_0+Q6_K) tail tests.
  const int proj_ldq = hipk::Q8RowStride(kEmbd);
  std::int8_t* d_p8_qs = nullptr;
  __half* d_p8_d = nullptr;
  HIPC(hipMalloc(&d_p8_qs, static_cast<std::size_t>(kProjRows) * proj_ldq));
  HIPC(hipMalloc(&d_p8_d,
                 static_cast<std::size_t>(kProjRows) * (kEmbd / 32) * 2));
  {
    Rng rp8(2004);
    std::vector<std::int8_t> hq(static_cast<std::size_t>(kProjRows) * proj_ldq);
    for (auto& v : hq)
      v = static_cast<std::int8_t>(static_cast<int>(rp8.Next() % 251) - 125);
    std::vector<std::uint16_t> hd(static_cast<std::size_t>(kProjRows) *
                                  (kEmbd / 32));
    for (auto& v : hd) {
      // Realistic BF16-originated Q8_0 scales (bf16 / 127) so PackQ8Tails
      // packs.
      const float raw_max = 0.06f + 0.12f * rp8.Uniform();
      std::uint32_t u = 0;
      std::memcpy(&u, &raw_max, 4);
      u &= 0xFFFF0000u;
      float bf16 = 0.0f;
      std::memcpy(&bf16, &u, 4);
      v = FloatToHalfBits(bf16 / 127.0f);
    }
    HIPC(hipMemcpy(d_p8_qs, hq.data(), hq.size(), hipMemcpyHostToDevice));
    HIPC(hipMemcpy(d_p8_d, hd.data(), hd.size() * 2, hipMemcpyHostToDevice));
  }
  hipk::Q8Matrix proj_q8 = {d_p8_qs, d_p8_d, kProjRows, kEmbd, proj_ldq};
  proj_q8.tail = hipk::PackQ8Tails(nullptr, proj_q8);
  CHECK(proj_q8.tail);
  const hipk::QuantMatrix proj_q8m = {proj_q8, {}, false};

  const int out_ldq = hipk::Q8RowStride(kOutK);
  std::int8_t* d_o8_qs = nullptr;
  __half* d_o8_d = nullptr;
  HIPC(hipMalloc(&d_o8_qs, static_cast<std::size_t>(kEmbd) * out_ldq));
  HIPC(hipMalloc(&d_o8_d, static_cast<std::size_t>(kEmbd) * (kOutK / 32) * 2));
  {
    Rng r8(2003);
    std::vector<std::int8_t> hq(static_cast<std::size_t>(kEmbd) * out_ldq);
    for (auto& v : hq)
      v = static_cast<std::int8_t>(static_cast<int>(r8.Next() % 251) - 125);
    std::vector<std::uint16_t> hd(static_cast<std::size_t>(kEmbd) *
                                  (kOutK / 32));
    for (auto& v : hd)
      v = FloatToHalfBits(0.002f * (0.5f + r8.Uniform()));
    HIPC(hipMemcpy(d_o8_qs, hq.data(), hq.size(), hipMemcpyHostToDevice));
    HIPC(hipMemcpy(d_o8_d, hd.data(), hd.size() * 2, hipMemcpyHostToDevice));
  }
  const hipk::Q8Matrix out_q8 = {d_o8_qs, d_o8_d, kEmbd, kOutK, out_ldq};
  const hipk::QuantMatrix out_q8m = {out_q8, {}, false};

  // Shared parameters and inputs.
  Rng r(2010);
  auto mkvec = [&](std::size_t n, float scale = 1.0f) {
    std::vector<float> v(n);
    for (auto& e : v)
      e = r.Signed() * scale;
    return v;
  };
  const auto h_x = mkvec(static_cast<std::size_t>(kMaxRows) * kLdX, 0.5f);
  const auto h_conv_w = mkvec(static_cast<std::size_t>(kCh) * 4, 0.3f);
  const auto h_a = mkvec(kHeads, 0.2f);
  const auto h_dt = mkvec(kHeads, 0.2f);
  const auto h_norm = mkvec(kHeads * kVal, 0.5f);
  const auto h_mix = mkvec(9, 0.3f);
  const auto h_write = mkvec(3, 0.3f);
  const auto h_hcread = mkvec(3, 0.3f);
  const auto h_hcnorm = mkvec(kEmbd, 0.5f);
  const auto h_streams0 = mkvec(3 * kEmbd, 0.5f);
  const auto h_hist0 = mkvec(3 * kCh, 0.4f);
  const auto h_state0 = mkvec(kStateFloats, 0.2f);
  // Replay log (2 kept rows) for replay tests.
  const auto h_rep_proj = mkvec(2 * kProjRows, 0.3f);
  const auto h_rep_conv = mkvec(2 * kCh, 0.3f);
  const auto h_rep_delta = mkvec(2 * kDeltaRow, 0.1f);
  const auto h_rep_g = mkvec(2 * kHeads, 0.2f);

  auto upload = [](const std::vector<float>& v) {
    float* p = nullptr;
    HIPC(hipMalloc(&p, v.size() * 4));
    HIPC(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
    return p;
  };
  auto alloc_f = [](std::size_t n) {
    float* p = nullptr;
    HIPC(hipMalloc(&p, n * 4));
    return p;
  };
  float* d_x = upload(h_x);
  float* d_cw = upload(h_conv_w);
  float* d_a = upload(h_a);
  float* d_dt = upload(h_dt);
  float* d_norm = upload(h_norm);
  float* d_mix = upload(h_mix);
  float* d_write = upload(h_write);
  float* d_hcread = upload(h_hcread);
  float* d_hcnorm = upload(h_hcnorm);
  float* d_rep_proj = upload(h_rep_proj);
  float* d_rep_conv = upload(h_rep_conv);
  float* d_rep_delta = upload(h_rep_delta);
  float* d_rep_g = upload(h_rep_g);

  const std::size_t sync_bytes =
      std::max({hipk::GdpDecodeSyncBytes(), hipk::GdpMegaSyncBytes(),
                hipk::GdpBatchSyncBytes()});
  unsigned* d_sync = nullptr;
  unsigned* d_gave_up = nullptr;
  HIPC(hipMalloc(&d_sync, sync_bytes));
  HIPC(hipMemset(d_sync, 0, sync_bytes));
  HIPC(hipMalloc(&d_gave_up, sizeof(unsigned)));
  HIPC(hipMemset(d_gave_up, 0, sizeof(unsigned)));
  const hipk::WaitBound waits{d_gave_up};

  auto check_sync_zero = [&]() {
    std::vector<unsigned> sv(sync_bytes / sizeof(unsigned));
    HIPC(hipMemcpy(sv.data(), d_sync, sync_bytes, hipMemcpyDeviceToHost));
    for (unsigned w : sv)
      CHECK(w == 0u);
    unsigned gu = 1u;
    HIPC(hipMemcpy(&gu, d_gave_up, sizeof(unsigned), hipMemcpyDeviceToHost));
    CHECK(gu == 0u);
  };
  auto cmp_dev = [&](const float* a, const float* b, std::size_t n) {
    std::vector<float> ha(n), hb(n);
    HIPC(hipMemcpy(ha.data(), a, n * 4, hipMemcpyDeviceToHost));
    HIPC(hipMemcpy(hb.data(), b, n * 4, hipMemcpyDeviceToHost));
    CHECK(std::memcmp(ha.data(), hb.data(), n * 4) == 0);
  };

  // Buffers for unfused (1) vs mega (2).
  float* d_proj1 = alloc_f(static_cast<std::size_t>(kMaxRows) * kProjRows);
  float* d_proj2 = alloc_f(static_cast<std::size_t>(kMaxRows) * kProjRows);
  float* d_conv1 = alloc_f(static_cast<std::size_t>(kMaxRows) * kCh);
  float* d_conv2 = alloc_f(static_cast<std::size_t>(kMaxRows) * kCh);
  float* d_beta1 =
      alloc_f(static_cast<std::size_t>(kMaxRows) * kSteps * kHeads);
  float* d_beta2 =
      alloc_f(static_cast<std::size_t>(kMaxRows) * kSteps * kHeads);
  float* d_g1 = alloc_f(static_cast<std::size_t>(kMaxRows) * kHeads);
  float* d_g2 = alloc_f(static_cast<std::size_t>(kMaxRows) * kHeads);
  float* d_delta1 = alloc_f(static_cast<std::size_t>(kMaxRows) * kDeltaRow);
  float* d_delta2 = alloc_f(static_cast<std::size_t>(kMaxRows) * kDeltaRow);
  float* d_out1 = alloc_f(static_cast<std::size_t>(kMaxRows) * kLdO);
  float* d_out2 = alloc_f(static_cast<std::size_t>(kMaxRows) * kLdO);
  float* d_y1 = alloc_f(kEmbd);
  float* d_y2 = alloc_f(kEmbd);
  float* d_xf1 = alloc_f(kEmbd);
  float* d_xf2 = alloc_f(kEmbd);
  float* d_streams1 = alloc_f(3 * kEmbd);
  float* d_streams2 = alloc_f(3 * kEmbd);
  float* d_hist1 = alloc_f(3 * kCh);
  float* d_hist2 = alloc_f(3 * kCh);
  float* d_state1 = alloc_f(kStateFloats);
  float* d_state2 = alloc_f(kStateFloats);

  hipk::GdpReplay rep2{};
  rep2.log = {d_rep_proj, d_rep_conv, d_rep_delta, d_rep_g};
  rep2.n = 2;
  rep2.path = 0x10u;  // rows 0, 1

  // 1. GdpLayerMega: rows = 1 with kTail (Q6+Q6 no-replay, Q6+Q6 with-replay,
  //    Q6+Q8 hybrid) and rows = 2..7 (including tree_mode=1 at rows=4 and
  //    GdpRecurBlockLds at rows=7).
  struct MegaCase {
    int rows;
    bool tail;
    bool use_replay;
    bool q8_proj;
    bool q8_out;
    int tree_mode;
  };
  const MegaCase mega_cases[] = {
      {1, true, false, false, false, 0},  {1, true, true, false, false, 0},
      {1, true, false, false, true, 0},   {1, true, true, false, true, 0},
      {1, true, false, true, false, 0},   {1, true, true, true, false, 0},
      {1, false, false, false, false, 0}, {1, false, true, false, false, 0},
      {2, false, false, false, false, 0}, {3, false, true, false, false, 0},
      {4, false, true, false, false, 1},  {5, false, false, false, false, 0},
      {6, false, false, false, false, 0}, {7, false, true, false, false, 0},
  };
  for (const auto& mc : mega_cases) {
    std::printf(
        "  GdpLayerMega rows=%d tail=%d rep=%d q8p=%d q8o=%d tree=%d ... ",
        mc.rows, mc.tail, mc.use_replay, mc.q8_proj, mc.q8_out, mc.tree_mode);
    std::fflush(stdout);
    HIPC(hipMemcpy(d_hist1, h_hist0.data(), h_hist0.size() * 4,
                   hipMemcpyHostToDevice));
    HIPC(hipMemcpy(d_hist2, h_hist0.data(), h_hist0.size() * 4,
                   hipMemcpyHostToDevice));
    HIPC(hipMemcpy(d_state1, h_state0.data(), h_state0.size() * 4,
                   hipMemcpyHostToDevice));
    HIPC(hipMemcpy(d_state2, h_state0.data(), h_state0.size() * 4,
                   hipMemcpyHostToDevice));
    HIPC(hipMemcpy(d_streams1, h_streams0.data(), h_streams0.size() * 4,
                   hipMemcpyHostToDevice));
    HIPC(hipMemcpy(d_streams2, h_streams0.data(), h_streams0.size() * 4,
                   hipMemcpyHostToDevice));
    const bool log = mc.rows > 1;
    const hipk::GdpReplay rep = mc.use_replay ? rep2 : hipk::GdpReplay{};

    // Unfused reference.
    if (mc.q8_proj)
      hipk::GemvQ8(nullptr, proj_q8, d_x, kLdX, d_proj1, kProjRows, mc.rows,
                   hipk::Epilogue::kStore);
    else
      hipk::GemvQ6(nullptr, proj_q6.m, d_x, kLdX, d_proj1, kProjRows, mc.rows,
                   hipk::Epilogue::kStore);
    CHECK(hipk::GdpDecodeFused(
        nullptr, d_proj1, kProjRows, d_hist1, d_cw, d_conv1, kCh, mc.rows,
        mc.tree_mode, kAbOff, kAbOff + kHeads, d_a, d_dt, d_beta1, d_g1,
        d_state1, d_out1, kLdO, d_proj1 + kGateOff, kProjRows, d_norm, kEps,
        d_sync, rep, log ? d_delta1 : nullptr, waits));
    if (mc.tail) {
      if (mc.q8_out)
        hipk::GemvQ8(nullptr, out_q8, d_out1, kLdO, d_y1, kEmbd, 1,
                     hipk::Epilogue::kStore);
      else
        hipk::GemvQ6(nullptr, out_q6.m, d_out1, kLdO, d_y1, kEmbd, 1,
                     hipk::Epilogue::kStore);
      hipk::HcWriteReadDeferred(nullptr, d_streams1, 1, d_mix, d_write, d_y1,
                                d_hcread, d_hcnorm, d_xf1, kEps, kEmbd, kEmbd,
                                false);
    }

    // Fused GdpLayerMega.
    hipk::GdpMegaArgs ma{};
    ma.rows = mc.rows;
    ma.proj_w = mc.q8_proj ? proj_q8m : proj_qm;
    ma.x = d_x;
    ma.ldx = kLdX;
    ma.proj = d_proj2;
    ma.ld_proj = kProjRows;
    ma.hist = d_hist2;
    ma.replay = rep;
    ma.conv_w = d_cw;
    ma.conv = d_conv2;
    ma.tree_mode = mc.tree_mode;
    ma.alpha_off = kAbOff;
    ma.beta_off = kAbOff + kHeads;
    ma.a = d_a;
    ma.dt_bias = d_dt;
    ma.beta = d_beta2;
    ma.g = d_g2;
    ma.state = d_state2;
    ma.out = d_out2;
    ma.ldo = kLdO;
    ma.delta = log ? d_delta2 : nullptr;
    ma.gate = d_proj2 + kGateOff;
    ma.ld_gate = kProjRows;
    ma.norm = d_norm;
    ma.eps = kEps;
    ma.sync = d_sync;
    ma.waits = waits;
    if (mc.tail) {
      ma.out_w = mc.q8_out ? out_q8m : out_qm;
      ma.y = d_y2;
      ma.ldy = kEmbd;
      ma.streams = d_streams2;
      ma.mix = d_mix;
      ma.write = d_write;
      ma.hc_read = d_hcread;
      ma.hc_norm = d_hcnorm;
      ma.xf = d_xf2;
      ma.ldxf = kEmbd;
      ma.hc_eps = kEps;
    }
    const hipk::GdpMegaRan ran = hipk::GdpLayerMega(nullptr, ma);
    CHECK(ran == (mc.tail ? hipk::GdpMegaRan::kAll : hipk::GdpMegaRan::kMixer));
    HIPC(hipDeviceSynchronize());
    check_sync_zero();

    cmp_dev(d_proj1, d_proj2, static_cast<std::size_t>(mc.rows) * kProjRows);
    cmp_dev(d_conv1, d_conv2, static_cast<std::size_t>(mc.rows) * kCh);
    cmp_dev(d_beta1, d_beta2,
            static_cast<std::size_t>(mc.rows) * kSteps * kHeads);
    cmp_dev(d_g1, d_g2, static_cast<std::size_t>(mc.rows) * kHeads);
    cmp_dev(d_out1, d_out2, static_cast<std::size_t>(mc.rows) * kLdO);
    cmp_dev(d_hist1, d_hist2, 3 * kCh);
    cmp_dev(d_state1, d_state2, kStateFloats);
    if (log)
      cmp_dev(d_delta1, d_delta2,
              static_cast<std::size_t>(mc.rows) * kDeltaRow);
    if (mc.tail) {
      cmp_dev(d_y1, d_y2, kEmbd);
      cmp_dev(d_xf1, d_xf2, kEmbd);
    }
    std::printf("ok\n");
    std::fflush(stdout);
  }

  // 2. GdpBatchMega with Q6_K proj_w covering decode (kOne=true, kLog=false)
  //    and verification (kLog=true, replay on L1) across both exact (rows % 8
  //    == 0) and inexact row counts up to kBatchMaxLanes (16).
  constexpr int kMaxLanes = 16;
  float* d_lh1[kMaxLanes]{};
  float* d_lh2[kMaxLanes]{};
  float* d_ls1[kMaxLanes]{};
  float* d_ls2[kMaxLanes]{};
  for (int l = 0; l < kMaxLanes; ++l) {
    d_lh1[l] = alloc_f(3 * kCh);
    d_lh2[l] = alloc_f(3 * kCh);
    d_ls1[l] = alloc_f(kStateFloats);
    d_ls2[l] = alloc_f(kStateFloats);
  }
  struct BatchCase {
    int nlanes;
    int per_lane;
    bool log;
  };
  for (const BatchCase bc :
       {BatchCase{2, 1, false}, BatchCase{4, 1, false}, BatchCase{8, 1, false},
        BatchCase{10, 1, false}, BatchCase{16, 1, false}, BatchCase{1, 1, true},
        BatchCase{4, 2, true}, BatchCase{3, 3, true}, BatchCase{4, 3, true},
        BatchCase{16, 1, true}}) {
    std::printf("  GdpBatchMega lanes=%d per=%d log=%d ... ", bc.nlanes,
                bc.per_lane, bc.log);
    std::fflush(stdout);
    const int brows = bc.nlanes * bc.per_lane;
    for (int l = 0; l < bc.nlanes; ++l) {
      HIPC(hipMemcpy(d_lh1[l], h_hist0.data(), h_hist0.size() * 4,
                     hipMemcpyHostToDevice));
      HIPC(hipMemcpy(d_lh2[l], h_hist0.data(), h_hist0.size() * 4,
                     hipMemcpyHostToDevice));
      HIPC(hipMemcpy(d_ls1[l], h_state0.data(), h_state0.size() * 4,
                     hipMemcpyHostToDevice));
      HIPC(hipMemcpy(d_ls2[l], h_state0.data(), h_state0.size() * 4,
                     hipMemcpyHostToDevice));
    }
    // Unfused reference.
    hipk::GemvQ6(nullptr, proj_q6.m, d_x, kLdX, d_proj1, kProjRows, brows,
                 hipk::Epilogue::kStore);
    for (int l = 0; l < bc.nlanes; ++l) {
      const std::size_t t = static_cast<std::size_t>(l * bc.per_lane);
      const hipk::GdpReplay rep = (bc.log && l == 1) ? rep2 : hipk::GdpReplay{};
      CHECK(hipk::GdpDecodeFused(
          nullptr, d_proj1 + t * kProjRows, kProjRows, d_lh1[l], d_cw,
          d_conv1 + t * kCh, kCh, bc.per_lane, 0, kAbOff, kAbOff + kHeads, d_a,
          d_dt, d_beta1 + t * kSteps * kHeads, d_g1 + t * kHeads, d_ls1[l],
          d_out1 + t * kLdO, kLdO, d_proj1 + t * kProjRows + kGateOff,
          kProjRows, d_norm, kEps, d_sync, rep,
          bc.log ? d_delta1 + t * kDeltaRow : nullptr, waits));
    }
    // Fused GdpBatchMega.
    hipk::GdpBatchArgs ba{};
    ba.rows = brows;
    ba.nlanes = bc.nlanes;
    for (int l = 0; l < bc.nlanes; ++l) {
      ba.lane[l] = {d_lh2[l], d_ls2[l],
                    (bc.log && l == 1) ? rep2 : hipk::GdpReplay{},
                    l * bc.per_lane, bc.per_lane};
    }
    ba.proj_w = proj_qm;
    ba.x = d_x;
    ba.ldx = kLdX;
    ba.proj = d_proj2;
    ba.ld_proj = kProjRows;
    ba.conv_w = d_cw;
    ba.conv = d_conv2;
    ba.alpha_off = kAbOff;
    ba.beta_off = kAbOff + kHeads;
    ba.a = d_a;
    ba.dt_bias = d_dt;
    ba.beta = d_beta2;
    ba.g = d_g2;
    ba.out = d_out2;
    ba.ldo = kLdO;
    ba.gate = d_proj2 + kGateOff;
    ba.ld_gate = kProjRows;
    ba.norm = d_norm;
    ba.eps = kEps;
    ba.delta = bc.log ? d_delta2 : nullptr;
    ba.sync = d_sync;
    ba.waits = waits;
    CHECK(hipk::GdpBatchMega(nullptr, ba));
    HIPC(hipDeviceSynchronize());
    check_sync_zero();

    cmp_dev(d_proj1, d_proj2, static_cast<std::size_t>(brows) * kProjRows);
    cmp_dev(d_conv1, d_conv2, static_cast<std::size_t>(brows) * kCh);
    cmp_dev(d_beta1, d_beta2,
            static_cast<std::size_t>(brows) * kSteps * kHeads);
    cmp_dev(d_g1, d_g2, static_cast<std::size_t>(brows) * kHeads);
    cmp_dev(d_out1, d_out2, static_cast<std::size_t>(brows) * kLdO);
    if (bc.log)
      cmp_dev(d_delta1, d_delta2, static_cast<std::size_t>(brows) * kDeltaRow);
    for (int l = 0; l < bc.nlanes; ++l) {
      cmp_dev(d_lh1[l], d_lh2[l], 3 * kCh);
      cmp_dev(d_ls1[l], d_ls2[l], kStateFloats);
    }
    std::printf("ok\n");
    std::fflush(stdout);
  }

  for (int l = 0; l < kMaxLanes; ++l) {
    (void)hipFree(d_lh1[l]);
    (void)hipFree(d_lh2[l]);
    (void)hipFree(d_ls1[l]);
    (void)hipFree(d_ls2[l]);
  }
  for (void* p :
       {static_cast<void*>(d_x),        static_cast<void*>(d_cw),
        static_cast<void*>(d_a),        static_cast<void*>(d_dt),
        static_cast<void*>(d_norm),     static_cast<void*>(d_mix),
        static_cast<void*>(d_write),    static_cast<void*>(d_hcread),
        static_cast<void*>(d_hcnorm),   static_cast<void*>(d_rep_proj),
        static_cast<void*>(d_rep_conv), static_cast<void*>(d_rep_delta),
        static_cast<void*>(d_rep_g),    static_cast<void*>(d_sync),
        static_cast<void*>(d_gave_up),  static_cast<void*>(d_proj1),
        static_cast<void*>(d_proj2),    static_cast<void*>(d_conv1),
        static_cast<void*>(d_conv2),    static_cast<void*>(d_beta1),
        static_cast<void*>(d_beta2),    static_cast<void*>(d_g1),
        static_cast<void*>(d_g2),       static_cast<void*>(d_delta1),
        static_cast<void*>(d_delta2),   static_cast<void*>(d_out1),
        static_cast<void*>(d_out2),     static_cast<void*>(d_y1),
        static_cast<void*>(d_y2),       static_cast<void*>(d_xf1),
        static_cast<void*>(d_xf2),      static_cast<void*>(d_streams1),
        static_cast<void*>(d_streams2), static_cast<void*>(d_hist1),
        static_cast<void*>(d_hist2),    static_cast<void*>(d_state1),
        static_cast<void*>(d_state2),   static_cast<void*>(d_p8_qs),
        static_cast<void*>(d_p8_d),     static_cast<void*>(d_o8_qs),
        static_cast<void*>(d_o8_d)})
    (void)hipFree(p);
  proj_q6.Free();
  out_q6.Free();
}

}  // namespace

int main() {
  TestRepackAndEmbed();
  TestMtpInputQ6();
  TestGemvQ6();
  TestDraftHeadAndScreenQ6();
  TestPrefillGemmQ6();
  TestGdpMegaAndBatchQ6();
  if (g_failures != 0) {
    std::fprintf(stderr, "nemochonk_nano q6k kernels: %d failure(s)\n",
                 g_failures);
    return 1;
  }
  std::printf("nemochonk_nano q6k kernels: ok\n");
  return 0;
}
