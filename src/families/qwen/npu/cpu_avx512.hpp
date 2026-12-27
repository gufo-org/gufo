#ifndef GUFO_FAMILIES_QWEN_NPU_CPU_AVX512_HPP_
#define GUFO_FAMILIES_QWEN_NPU_CPU_AVX512_HPP_

// Vector helpers of the sources built with AVX-512.

#include <immintrin.h>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <new>

namespace gufo::npu {

/// Cache-line aligned, for 512-bit loads. Huge-page advice measured no faster.
template<typename T>
struct AlignedArray {
  T* data{};
  explicit AlignedArray(std::size_t n)
      : data(static_cast<T*>(
            ::operator new(n * sizeof(T), std::align_val_t(64)))) {}
  ~AlignedArray() {
    if (data)
      ::operator delete(data, std::align_val_t(64));
  }
  AlignedArray(AlignedArray&& o) noexcept : data(o.data) { o.data = nullptr; }
  AlignedArray(const AlignedArray&) = delete;
  AlignedArray& operator=(const AlignedArray&) = delete;
  AlignedArray& operator=(AlignedArray&&) = delete;
};

inline __m512 Exp(__m512 x) {
  x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.f)),
                    _mm512_set1_ps(87.f));
  const __m512 n =
      _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)),
                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512 r =
      _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860677e-6f),
                       _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145752f), x));
  __m512 p = _mm512_set1_ps(1.98756912e-4f);
  for (const float c : {1.39304355e-3f, 8.33345205e-3f, 4.16664124e-2f,
                        1.66666672e-1f, 0.5f, 1.f, 1.f})
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
  return _mm512_scalef_ps(p, n);
}

/// x / (1 + e^-x)
inline __m512 Silu(__m512 x) {
  return _mm512_div_ps(
      x, _mm512_add_ps(_mm512_set1_ps(1.f),
                       Exp(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

/// out = x / rms(x) * weight over n values (a multiple of 16).
inline void Norm(const float* x, const float* weight, int n, float eps,
                 float* out) {
  __m512 sum = _mm512_setzero_ps();
  for (int i = 0; i < n; i += 16) {
    const __m512 v = _mm512_loadu_ps(x + i);
    sum = _mm512_fmadd_ps(v, v, sum);
  }
  const __m512 inverse = _mm512_set1_ps(
      1.f / std::sqrt(_mm512_reduce_add_ps(sum) / float(n) + eps));
  for (int i = 0; i < n; i += 16)
    _mm512_storeu_ps(
        out + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), inverse),
                               _mm512_loadu_ps(weight + i)));
}

}  // namespace gufo::npu

#endif  // GUFO_FAMILIES_QWEN_NPU_CPU_AVX512_HPP_
