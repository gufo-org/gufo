// Host-only test for the Q8_0-packed weight path (no GPU, no model files).
//
// Checks the packed format helpers in q8.hpp against gufo's own CPU
// oracle (gufo::quant::DequantizeQ8_0 / DotProductQ8_0, the same decode
// formula the device GEMM implements in-kernel): a host-quantized row must
// dequantize through the oracle to the shared decode values, the dot product
// must match, and the packed geometry must be exactly the Q8 GGUF dimension
// convention ([cols, rows]) the loader accepts.
//
// The guard at the end is the regression test for the fp16-scale bug: the
// device kernels decode the block scale through the shared Q8ScaleToFp32 /
// Q8DequantValue, and this test scores two clearly different input pairs
// through that same shared decode. Reading the scale as bf16 instead
// collapses realistic scales toward 1e-27, zeroes every weight, and returns
// identical scores for both pairs while missing the BF16 reference by ~0.2;
// the assertions below fail that build.
#include "src/models/qwen3_reranker/q8.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <span>
#include <vector>

namespace qwen3_reranker = gufo::models::qwen3_reranker;
namespace q8 = qwen3_reranker::q8;

namespace {

int failures = 0;
void Expect(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok)
    ++failures;
}

bool Near(float a, float b, float eps = 1e-6F) {
  return std::fabs(a - b) <= eps;
}

// The shared device/host scale decode must agree bit for bit with the
// long-standing host conversion on every pattern but subnormals (scales are
// never subnormal; the old conversion flushes those to zero while the shared
// one is exact there, and both agree on the +0.0 of an all-zero block).
void CheckScaleEquivalence() {
  bool ok = true;
  for (std::uint32_t u = 0; u < 0x10000U; ++u) {
    const auto h = static_cast<std::uint16_t>(u);
    const float old_v = q8::Fp16BitsToFp32(h);
    const float new_v = q8::Q8ScaleToFp32(h);
    const std::uint32_t exp = (u >> 10) & 0x1FU;
    if (exp == 0U && (u & 0x3FFU) != 0U)
      continue;  // subnormal: exact vs flushed, documented above
    if (std::isnan(old_v) || std::isnan(new_v)) {
      ok = ok && std::isnan(old_v) && std::isnan(new_v);
    } else if (std::isinf(old_v) || std::isinf(new_v)) {
      // inf - inf is NaN, so compare the infinities directly.
      ok = ok && old_v == new_v;
    } else if (!Near(old_v, new_v, 0.0F)) {
      ok = false;
    }
  }
  Expect(ok, "shared Q8ScaleToFp32 matches Fp16BitsToFp32 on all patterns");
}

}  // namespace

int main() {
  // fp16 bit conversions: exact reference values.
  Expect(q8::Fp32ToFp16Bits(1.0F) == 0x3C00, "1.0f encodes as fp16 0x3C00");
  Expect(q8::Fp32ToFp16Bits(-2.0F) == 0xC000, "-2.0f encodes as fp16 0xC000");
  Expect(Near(q8::Fp16BitsToFp32(0x3C00), 1.0F), "fp16 0x3C00 decodes to 1.0f");
  Expect(Near(q8::Fp16BitsToFp32(0xC000), -2.0F),
         "fp16 0xC000 decodes to -2.0f");
  CheckScaleEquivalence();

  // Packed geometry: the exact GGUF [cols, rows] dimensions the loader
  // accepts. Every linear K of this model (1024/2048/3072) is a multiple of
  // 32, matching the quantized route's block-alignment rule.
  Expect(q8::PackedRowBytes(1024) == 1088, "K=1024 packs to 1088 bytes/row");
  Expect(q8::PackedRowBytes(2048) == 2176, "K=2048 packs to 2176 bytes/row");
  Expect(q8::PackedRowBytes(3072) == 3264, "K=3072 packs to 3264 bytes/row");
  Expect(q8::IsPackedShape({1024, 2048}, 2048, 1024),
         "q_proj packed dims accepted");
  Expect(q8::IsPackedShape({2048, 1024}, 1024, 2048),
         "o_proj packed dims accepted");
  Expect(q8::IsPackedShape({3072, 1024}, 1024, 3072),
         "down_proj packed dims accepted");
  Expect(q8::IsPackedShape({1024, 151669}, 151669, 1024),
         "embed_tokens packed dims accepted");
  Expect(!q8::IsPackedShape({2048, 1024}, 2048, 1024),
         "transposed dims are not a packed shape");
  Expect(!q8::IsPackedShape({100, 10}, 10, 100),
         "unaligned cols are not a packed shape");
  Expect(sizeof(::gufo::quant::block_q8_0) == 34,
         "gufo block_q8_0 is 34 bytes");

  // Quantize one block with a known answer, then check gufo's oracle
  // decodes our bytes to the shared decode values.
  alignas(4) float row[32];
  for (int i = 0; i < 32; ++i)
    row[i] = (i - 16) * 0.25F;  // amax = 4.0, d = 4/127
  std::uint8_t blk[q8::kBlockBytes];
  q8::QuantizeRowQ8_0(row, blk, 32);
  const auto d_bits = static_cast<std::uint16_t>(blk[0] | (blk[1] << 8));
  const float d = q8::Q8ScaleToFp32(d_bits);
  Expect(Near(d, 4.0F / 127.0F, 2e-6F), "block scale is amax/127 in fp16");
  float oracle[32];
  ::gufo::quant::DequantizeQ8_0(blk, oracle, 32);
  bool decode_ok = true;
  for (int i = 0; i < 32; ++i) {
    const float want =
        q8::Q8DequantValue(d_bits, static_cast<std::int8_t>(blk[2 + i]));
    if (!Near(oracle[i], want, 1e-7F))
      decode_ok = false;
  }
  Expect(decode_ok,
         "gufo DequantizeQ8_0 matches the shared Q8DequantValue on our "
         "packing");
  bool codes_ok = true;
  for (int i = 0; i < 32; ++i) {
    const int want = static_cast<int>(std::round(row[i] / d));
    const int got = static_cast<std::int8_t>(blk[2 + i]);
    if (want != got)
      codes_ok = false;
  }
  Expect(codes_ok, "codes are round(x/d) clamped to [-127, 127]");

  // Oracle dot product against the manual dot over the same bytes.
  std::vector<float> x(32);
  for (int i = 0; i < 32; ++i)
    x[i] = (i % 7 - 3) * 0.125F;
  const float dot_oracle = ::gufo::quant::DotProductQ8_0(
      blk, std::span<const float>(x.data(), x.size()), 32);
  double dot_manual = 0.0;
  for (int i = 0; i < 32; ++i)
    dot_manual += static_cast<double>(oracle[i]) * x[i];
  Expect(Near(dot_oracle, static_cast<float>(dot_manual), 1e-5F),
         "gufo DotProductQ8_0 matches the manual dot");

  // All-zero block: scale zero, codes zero, oracle decodes exact zeros.
  float zeros[32] = {};
  std::uint8_t zpacked[q8::kBlockBytes];
  q8::QuantizeRowQ8_0(zeros, zpacked, 32);
  bool zero_ok = zpacked[0] == 0 && zpacked[1] == 0;
  for (int i = 0; i < 32; ++i)
    zero_ok = zero_ok && zpacked[2 + i] == 0;
  Expect(zero_ok, "zero block packs as zero scale and zero codes");
  float zdec[32];
  for (float& v : zdec)
    v = 99.0F;
  ::gufo::quant::DequantizeQ8_0(zpacked, zdec, 32);
  bool zdec_ok = true;
  for (float v : zdec)
    zdec_ok = zdec_ok && v == 0.0F;
  Expect(zdec_ok, "zero block dequantizes to exact zeros");

  // Multi-block row: each block carries its own scale.
  float two[64];
  for (int i = 0; i < 32; ++i) {
    two[i] = 0.5F;
    two[32 + i] = -64.0F + i;
  }
  std::uint8_t two_packed[2 * q8::kBlockBytes];
  q8::QuantizeRowQ8_0(two, two_packed, 64);
  float two_dec[64];
  ::gufo::quant::DequantizeQ8_0(two_packed, two_dec, 64);
  const float d0 = q8::Q8ScaleToFp32(
      static_cast<std::uint16_t>(two_packed[0] | (two_packed[1] << 8)));
  const float d1 = q8::Q8ScaleToFp32(
      static_cast<std::uint16_t>(two_packed[34] | (two_packed[35] << 8)));
  Expect(Near(d0, 0.5F / 127.0F, 1e-5F) && Near(d1, 64.0F / 127.0F, 5e-4F),
         "each 32-block carries its own scale");
  bool two_ok = true;
  for (int i = 0; i < 64; ++i) {
    const std::uint8_t* b = two_packed + (i / 32) * q8::kBlockBytes;
    const float dd = (i < 32) ? d0 : d1;
    const float want =
        dd * static_cast<float>(static_cast<std::int8_t>(b[2 + i % 32]));
    if (!Near(two_dec[i], want, 1e-6F))
      two_ok = false;
  }
  Expect(two_ok, "two-block row decodes block by block");

  // Guard: two clearly different pairs scored through the shared decode.
  // Head rows and activations are fixed synthetic vectors at realistic
  // scales (head amax ~0.03, activations ~1); the BF16 reference dots use
  // fp64 accumulation. Tolerance 0.05 is ~6x the worst single-dot error
  // measured on real GGUF rows against the BF16 checkpoint (8.9e-3); a
  // bf16 scale misread scores ~0.0 on both pairs and misses by ~0.2.
  constexpr int kW = 1024;
  float w_yes[kW], w_no[kW], h1[kW], h2[kW];
  for (int i = 0; i < kW; ++i) {
    w_yes[i] = 0.02F * std::sin(i * 0.11F) + 0.008F * std::cos(i * 0.031F);
    w_no[i] = 0.02F * std::cos(i * 0.07F) - 0.008F * std::sin(i * 0.043F);
    h1[i] = std::sin(i * 0.37F) + 0.5F * std::cos(i * 0.11F);
    h2[i] = std::cos(i * 0.23F) - 0.5F * std::sin(i * 0.07F);
  }
  std::uint8_t q_yes[kW / 32 * q8::kBlockBytes],
      q_no[kW / 32 * q8::kBlockBytes];
  q8::QuantizeRowQ8_0(w_yes, q_yes, kW);
  q8::QuantizeRowQ8_0(w_no, q_no, kW);
  // A realistic scale must survive the shared decode: with a bf16 misread
  // every weight underflows toward 1e-25 and this fails by orders of
  // magnitude.
  float wmax = 0.0F;
  for (int b = 0; b < kW / 32; ++b) {
    const std::uint8_t* blk_ptr = q_yes + b * q8::kBlockBytes;
    const auto sbits =
        static_cast<std::uint16_t>(blk_ptr[0] | (blk_ptr[1] << 8));
    for (int i = 0; i < 32; ++i) {
      const float v =
          q8::Q8DequantValue(sbits, static_cast<std::int8_t>(blk_ptr[2 + i]));
      const float a = v < 0 ? -v : v;
      if (a > wmax)
        wmax = a;
    }
  }
  Expect(wmax > 1e-3F, "decoded realistic-scale weights are not degenerate");
  auto margin_q8 = [&](const float* h, const std::uint8_t* qy,
                       const std::uint8_t* qn) {
    float dy = 0.0F, dn = 0.0F;
    for (int b = 0; b < kW / 32; ++b) {
      const std::uint8_t* by = qy + b * q8::kBlockBytes;
      const std::uint8_t* bn = qn + b * q8::kBlockBytes;
      const auto sy = static_cast<std::uint16_t>(by[0] | (by[1] << 8));
      const auto sn = static_cast<std::uint16_t>(bn[0] | (bn[1] << 8));
      for (int i = 0; i < 32; ++i) {
        const int idx = b * 32 + i;
        dy += h[idx] *
              q8::Q8DequantValue(sy, static_cast<std::int8_t>(by[2 + i]));
        dn += h[idx] *
              q8::Q8DequantValue(sn, static_cast<std::int8_t>(bn[2 + i]));
      }
    }
    return dy - dn;
  };
  auto margin_bf16 = [&](const float* h, const float* wy, const float* wn) {
    double dy = 0.0, dn = 0.0;
    for (int i = 0; i < kW; ++i) {
      dy += static_cast<double>(h[i]) * wy[i];
      dn += static_cast<double>(h[i]) * wn[i];
    }
    return static_cast<float>(dy - dn);
  };
  const float m1 = margin_q8(h1, q_yes, q_no);
  const float m2 = margin_q8(h2, q_yes, q_no);
  const float r1 = margin_bf16(h1, w_yes, w_no);
  const float r2 = margin_bf16(h2, w_yes, w_no);
  Expect(std::fabs(m1 - m2) > 1e-6F,
         "distinct inputs produce distinct Q8 scores");
  Expect((m1 - m2 > 0) == (r1 - r2 > 0),
         "Q8 score order tracks the BF16 reference order");
  Expect(std::fabs(m1 - r1) <= 0.05F && std::fabs(m2 - r2) <= 0.05F,
         "Q8 scores track the BF16 reference within 0.05");

  std::printf("RESULT qwen3_reranker_q8_test %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
