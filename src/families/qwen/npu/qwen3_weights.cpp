#include "src/families/qwen/npu/qwen3_weights.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstring>

#include "src/platform/npu/host_ops.hpp"

// Every machine with the NPU has AVX2: this file is compiled for it.

namespace gufo::npu {
namespace {

using host::Bf16ToFloat;
using host::FloatToBf16;

// The codes of 32 values and, in *scale, their bf16 scale: of a few, the one
// with the least squared error. Eight bits hold a code of -127 to 127, three
// (code + 7) / 2 of the odd codes -7 to 7.
template<bool kFew>
__m256i Quantize(const __m256 x[4], float* scale) {
  constexpr int kTries = kFew ? 16 : 8;
  constexpr float kStep = kFew ? 0.035f : 0.03f, kTop = kFew ? 7.0f : 127.0f;
  const __m256 sign = _mm256_set1_ps(-0.0f);
  __m256 m = _mm256_andnot_ps(sign, x[0]);
  for (int i = 1; i < 4; ++i)
    m = _mm256_max_ps(m, _mm256_andnot_ps(sign, x[i]));
  __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
  h = _mm_max_ps(h, _mm_movehl_ps(h, h));
  const float amax = _mm_cvtss_f32(_mm_max_ss(h, _mm_shuffle_ps(h, h, 1)));
  *scale = 0;
  // Below this the scales' reciprocals overflow: as good as zero.
  if (!(amax > 0x1p-100f))
    return _mm256_set1_epi8(kFew ? 4 : 0);
  alignas(32) float scales[kTries], inverses[kTries];
  for (int t = 0; t < kTries; ++t) {
    scales[t] =
        Bf16ToFloat(FloatToBf16(amax * ((1.0f - kStep * float(t)) / kTop)));
    inverses[t] = (kFew ? 0.5f : 1.0f) / scales[t];
  }
  const __m256 low = _mm256_set1_ps(kFew ? 0.0f : -kTop),
               high = _mm256_set1_ps(kTop);
  const auto code = [&](__m256 v, __m256 inverse) {
    v = kFew ? _mm256_fmadd_ps(v, inverse, _mm256_set1_ps(3.5f))
             : _mm256_mul_ps(v, inverse);
    v = _mm256_min_ps(_mm256_max_ps(v, low), high);
    return _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  };
  float least = 0;
  int best = 0;
  for (int t = 0; t < kTries; ++t) {
    // An odd code is twice what its bits say, minus seven.
    const __m256 step = _mm256_set1_ps(kFew ? 2 * scales[t] : scales[t]),
                 offset = _mm256_set1_ps(kFew ? 7 * scales[t] : 0.0f),
                 inverse = _mm256_set1_ps(inverses[t]);
    __m256 sum = _mm256_setzero_ps();
    for (int i = 0; i < 4; ++i) {
      const __m256 at = kFew ? _mm256_add_ps(x[i], offset) : x[i];
      const __m256 e = _mm256_fnmadd_ps(code(x[i], inverse), step, at);
      sum = _mm256_fmadd_ps(e, e, sum);
    }
    __m128 s =
        _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    const float error = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
    if (t == 0 || error < least)
      least = error, best = t;
  }
  *scale = scales[best];
  __m256i c[4];
  for (int i = 0; i < 4; ++i)
    c[i] = _mm256_cvtps_epi32(code(x[i], _mm256_set1_ps(inverses[best])));
  const __m256i bytes = _mm256_packs_epi16(_mm256_packs_epi32(c[0], c[1]),
                                           _mm256_packs_epi32(c[2], c[3]));
  return _mm256_permutevar8x32_epi32(bytes,
                                     _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

// out: [32 columns][8 rows] of eight rows.
void Transpose(const __m256i row[8], std::uint8_t* out) {
  __m256i a[8], b[8], c[8];
  for (int i = 0; i < 4; ++i) {
    a[i] = _mm256_unpacklo_epi8(row[2 * i], row[2 * i + 1]);
    a[4 + i] = _mm256_unpackhi_epi8(row[2 * i], row[2 * i + 1]);
  }
  for (int i = 0; i < 8; i += 4)
    for (int k = 0; k < 2; ++k) {
      b[i + k] = _mm256_unpacklo_epi16(a[i + 2 * k], a[i + 2 * k + 1]);
      b[i + 2 + k] = _mm256_unpackhi_epi16(a[i + 2 * k], a[i + 2 * k + 1]);
    }
  // Two columns in each half of a register: eight apart, sixteen for halves.
  for (int i = 0; i < 4; ++i) {
    c[2 * i] = _mm256_unpacklo_epi32(b[2 * i], b[2 * i + 1]);
    c[2 * i + 1] = _mm256_unpackhi_epi32(b[2 * i], b[2 * i + 1]);
  }
  auto* to = reinterpret_cast<__m256i*>(out);
  for (int i = 0; i < 4; ++i) {
    _mm256_storeu_si256(
        to + i, _mm256_permute2x128_si256(c[2 * i], c[2 * i + 1], 0x20));
    _mm256_storeu_si256(
        to + 4 + i, _mm256_permute2x128_si256(c[2 * i], c[2 * i + 1], 0x31));
  }
}

template<bool kFew>
void PackUnit(const std::uint16_t* const rows[8], int column,
              std::uint8_t* out) {
  alignas(32) std::uint8_t codes[2048];  // [256 columns][8 rows]
  std::uint16_t scales[64];              // [8 blocks][8 rows]
  for (int b = 0; b < 8; ++b) {
    __m256i row[8];
    for (int r = 0; r < 8; ++r) {
      __m256 x[4];
      for (int i = 0; i < 4; ++i)
        x[i] = !rows[r] ? _mm256_setzero_ps()
                        : _mm256_castsi256_ps(_mm256_slli_epi32(
                              _mm256_cvtepu16_epi32(_mm_loadu_si128(
                                  reinterpret_cast<const __m128i*>(
                                      rows[r] + column + 32 * b + 8 * i))),
                              16));
      float scale;
      row[r] = Quantize<kFew>(x, &scale);
      // The kernel's weights are the codes, or 16 of an odd code. It adds to
      // the scales' exponents, which must not run below zero.
      scales[8 * b + r] =
          FloatToBf16(std::max(kFew ? scale / 16 : scale, 0x1p-50f));
    }
    Transpose(row, codes + 256 * b);
  }
  if constexpr (!kFew) {
    std::memcpy(out, codes, sizeof(codes));
    out += sizeof(codes);
  } else {
    // Of eight vectors: two in the upper bits of each byte, and one's upper two
    // bits, one's lower bit and the other's upper, and its lower two. No code's
    // bits leave its byte.
    const auto bits = [](int v) { return _mm256_set1_epi8(char(v)); };
    for (int part = 0; part < 4; ++part, out += 192)
      for (int half = 0; half < 2; ++half) {
        const auto* c =
            reinterpret_cast<const __m256i*>(codes + part * 512 + half * 32);
        auto* to = reinterpret_cast<__m256i*>(out + half * 32);
        const __m256i a = c[12], z = c[14];
        const __m256i last[3] = {
            _mm256_and_si256(_mm256_srli_epi16(a, 1), bits(3)),
            _mm256_or_si256(_mm256_and_si256(a, bits(1)),
                            _mm256_and_si256(_mm256_srli_epi16(z, 1), bits(2))),
            _mm256_and_si256(z, bits(3))};
        for (int p = 0; p < 3; ++p)
          _mm256_storeu_si256(
              to + 2 * p,
              _mm256_or_si256(
                  last[p],
                  _mm256_or_si256(_mm256_slli_epi16(c[4 * p], 5),
                                  _mm256_slli_epi16(c[4 * p + 2], 2))));
      }
  }
  std::memcpy(out, scales, sizeof(scales));
}

}  // namespace

void Qwen3WeightFormat::Pack(const std::uint16_t* const rows[8], int column,
                             std::uint8_t* out) const {
  if (bits == 3)
    PackUnit<true>(rows, column, out);
  else
    PackUnit<false>(rows, column, out);
}

}  // namespace gufo::npu
