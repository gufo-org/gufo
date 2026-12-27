#ifndef GUFO_FAMILIES_QWEN_NPU_CPU_PRODUCT_HPP_
#define GUFO_FAMILIES_QWEN_NPU_CPU_PRODUCT_HPP_

// Matrix products and convolutions in BF16 on the CPU, for sources built with
// AVX-512 BF16.

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "src/families/qwen/npu/cpu_avx512.hpp"
#include "src/families/qwen/npu/cpu_team.hpp"

namespace gufo::npu {

inline constexpr int kVector = 16;          // floats of a register
inline constexpr int kPanel = 3 * kVector;  // outputs of the micro-kernel
inline constexpr int kBlockRows = 8;        // and its rows

using Bf16 = std::uint16_t;

inline void StoreBf16(Bf16* to, __m512 v) {
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(to),
                      __m256i(_mm512_cvtneps_pbh(v)));
}
inline void ToBf16(const float* x, Bf16* y, int n) {
  for (int i = 0; i < n; i += kVector)
    StoreBf16(y + i, _mm512_loadu_ps(x + i));
}

// A matrix product, or several whose results add up: `taps` matrices
// [outputs][inputs], each with its own input rows. Outputs come in panels of
// kPanel, the last one narrower; a panel holds [tap][pair of inputs][output]
// [2].
struct Product {
  int in{}, out{}, taps{};
  int stride{};  // from an input row to the next, `in` unless set
  AlignedArray<Bf16> weights;
  AlignedArray<float> bias;

  template<typename Weight>
  Product(int inputs, int outputs, int tap_count, Weight weight, const float* b)
      : in(inputs),
        out((outputs + kVector - 1) / kVector * kVector),
        taps(tap_count),
        stride(inputs),
        weights(std::size_t(in) * std::size_t(out) * std::size_t(taps)),
        bias(std::size_t(out)) {
    for (int o = 0; o < out; ++o)
      bias.data[o] = b && o < outputs ? b[o] : 0.f;
    Bf16* to = weights.data;
    std::vector<float> row(2 * kPanel);
    for (int p = 0; p < out; p += kPanel) {
      const int width = std::min(kPanel, out - p);
      for (int j = 0; j < taps; ++j)
        for (int i = 0; i < in; i += 2) {
          for (int o = 0; o < width; ++o)
            for (int k = 0; k < 2; ++k)
              row[std::size_t(2 * o + k)] =
                  p + o < outputs ? weight(p + o, i + k, j) : 0.f;
          ToBf16(row.data(), to, 2 * width);
          to += 2 * width;
        }
    }
  }
  [[nodiscard]] int panels() const { return (out + kPanel - 1) / kPanel; }

  // Row r of tap j's input starts at x + offsets[j] + r stride. Hands every
  // result to done(row, output, 16 floats). A row's results do not depend on
  // the rows beside it.
  template<typename Done>
  void Run(const Bf16* x, const std::ptrdiff_t* offsets, int first_row,
           int last_row, int first_panel, int last_panel,
           const Done& done) const {
    for (int p = first_panel; p < last_panel; ++p) {
      const int width = std::min(kPanel, out - p * kPanel);
      switch (width / kVector) {
        case 1:
          Rows<1>(x, offsets, first_row, last_row, p, done);
          break;
        case 2:
          Rows<2>(x, offsets, first_row, last_row, p, done);
          break;
        default:
          Rows<3>(x, offsets, first_row, last_row, p, done);
      }
    }
  }

private:
  template<int kVectors, typename Done>
  void Rows(const Bf16* x, const std::ptrdiff_t* offsets, int row, int last,
            int panel, const Done& done) const {
    for (; row + kBlockRows <= last; row += kBlockRows)
      Kernel<kBlockRows, kVectors>(x, offsets, row, panel, done);
    if (last - row >= 4) {
      Kernel<4, kVectors>(x, offsets, row, panel, done);
      row += 4;
    }
    if (last - row >= 2) {
      Kernel<2, kVectors>(x, offsets, row, panel, done);
      row += 2;
    }
    if (last - row >= 1)
      Kernel<1, kVectors>(x, offsets, row, panel, done);
  }

  template<int kRows, int kVectors, typename Done>
  void Kernel(const Bf16* x, const std::ptrdiff_t* offsets, int row, int panel,
              const Done& done) const {
    const Bf16* w = weights.data + std::size_t(panel) * kPanel *
                                       std::size_t(taps) * std::size_t(in);
    __m512 sum[kRows][kVectors];
    for (int r = 0; r < kRows; ++r)
      for (int v = 0; v < kVectors; ++v)
        sum[r][v] = _mm512_load_ps(bias.data + panel * kPanel + v * kVector);
    for (int j = 0; j < taps; ++j) {
      const Bf16* from = x + offsets[j] + std::ptrdiff_t(row) * stride;
      for (int i = 0; i < in; i += 2) {
        __m512bh c[kVectors];
        for (int v = 0; v < kVectors; ++v)
          c[v] = __m512bh(_mm512_load_si512(w + 32 * v));
        w += 32 * kVectors;
        for (int r = 0; r < kRows; ++r) {
          int pair;
          std::memcpy(&pair, from + r * stride + i, sizeof(pair));
          const __m512bh a = __m512bh(_mm512_set1_epi32(pair));
          for (int v = 0; v < kVectors; ++v)
            sum[r][v] = _mm512_dpbf16_ps(sum[r][v], c[v], a);
        }
      }
    }
    for (int r = 0; r < kRows; ++r)
      for (int v = 0; v < kVectors; ++v)
        done(row + r, panel * kPanel + v * kVector, sum[r][v]);
  }
};

// Thread t's part of a product over `rows` rows: some of the rows when there
// are many of them, of the outputs otherwise.
template<typename Done>
void Multiply(const CpuTeam& team, int t, const Product& p, const Bf16* x,
              const std::ptrdiff_t* offsets, int rows, const Done& done) {
  int first_row = 0, last_row = rows, first = 0, last = p.panels();
  if (rows >= 2 * kBlockRows * team.size()) {
    team.Part(t, rows / kBlockRows, 1, &first_row, &last_row);
    first_row *= kBlockRows;
    last_row = t + 1 == team.size() ? rows : last_row * kBlockRows;
  } else {
    team.Part(t, p.panels(), 1, &first, &last);
  }
  p.Run(x, offsets, first_row, last_row, first, last, done);
}

// 0.5 x (1 + erf(x / sqrt 2)), erf by Abramowitz-Stegun 7.1.26 (absolute error
// below 1.5e-7).
inline __m512 Gelu(__m512 x) {
  const __m512 one = _mm512_set1_ps(1.f), sign = _mm512_set1_ps(-0.f);
  const __m512 z = _mm512_mul_ps(x, _mm512_set1_ps(0.7071067811865476f));
  const __m512 a = _mm512_andnot_ps(sign, z);
  const __m512 t =
      _mm512_div_ps(one, _mm512_fmadd_ps(_mm512_set1_ps(0.3275911f), a, one));
  __m512 p = _mm512_set1_ps(1.061405429f);
  for (const float c :
       {-1.453152027f, 1.421413741f, -0.284496736f, 0.254829592f})
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(c));
  p = _mm512_mul_ps(p, t);
  const __m512 e = Exp(_mm512_sub_ps(_mm512_setzero_ps(), _mm512_mul_ps(a, a)));
  const __m512 erf =
      _mm512_or_ps(_mm512_fnmadd_ps(p, e, one), _mm512_and_ps(z, sign));
  return _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), x),
                       _mm512_add_ps(one, erf));
}

}  // namespace gufo::npu

#endif  // GUFO_FAMILIES_QWEN_NPU_CPU_PRODUCT_HPP_
