#ifndef GUFO_MODELS_EMBEDDING_GEMMA2_TESTS_HIP_ORACLE_HPP_
#define GUFO_MODELS_EMBEDDING_GEMMA2_TESTS_HIP_ORACLE_HPP_

// Operands and FP64 arithmetic for the tests of the GPU kernels. Matrices are
// plain row-major ones here and only packed for the kernels.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/embedding_gemma2/hip/packed.hpp"
#include "src/models/embedding_gemma2/hip/projections.hpp"

namespace gufo::models::embedding_gemma2::oracle {

namespace hip = gufo::models::embedding_gemma2::hip;

using Bf16 = std::uint16_t;
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

inline void Check(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}
inline void Ok(hipError_t status) {
  Check(status == hipSuccess, hipGetErrorString(status));
}

inline Bf16 Round(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<Bf16>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}
inline double Load(Bf16 bits) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

template<class T>
class Device {
public:
  explicit Device(const std::vector<T>& host) : size_(host.size()) {
    Ok(hipMalloc(&data_, size_ * sizeof(T)));
    Ok(hipMemcpy(data_, host.data(), size_ * sizeof(T), hipMemcpyHostToDevice));
  }
  ~Device() { (void)hipFree(data_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  T* get() const { return static_cast<T*>(data_); }
  std::vector<T> Read(hipStream_t stream) const {
    Ok(hipGetLastError());
    Ok(hipStreamSynchronize(stream));
    std::vector<T> host(size_);
    Ok(hipMemcpy(host.data(), data_, size_ * sizeof(T), hipMemcpyDeviceToHost));
    return host;
  }

private:
  void* data_{nullptr};
  std::size_t size_;
};

struct Matrix {
  std::uint32_t rows, columns;
  std::vector<Bf16> data;
  double at(std::uint32_t row, std::uint32_t column) const {
    return Load(data[std::size_t{row} * columns + column]);
  }
};

inline Matrix Random(std::uint32_t rows, std::uint32_t columns, float scale,
                     std::mt19937* rng) {
  std::normal_distribution<float> normal(0.0F, scale);
  Matrix m{rows, columns, std::vector<Bf16>(std::size_t{rows} * columns)};
  for (Bf16& x : m.data)
    x = Round(normal(*rng));
  return m;
}

// Packed activations. NaNs behind the last row must not reach the results.
inline std::vector<Bf16> Packed(const Matrix& m) {
  const std::uint32_t rows = hip::PaddedRows(m.rows);
  std::vector<Bf16> packed(std::size_t{rows} * m.columns, Round(kNan));
  for (std::uint32_t r = 0; r < m.rows; ++r)
    for (std::uint32_t c = 0; c < m.columns; ++c)
      packed[hip::PackedIndex(rows, r, c)] =
          m.data[std::size_t{r} * m.columns + c];
  return packed;
}
inline std::vector<Bf16> PackedWeights(const Matrix& m, bool gated = false) {
  std::vector<Bf16> packed(m.data.size());
  hip::PackWeights(m.data.data(), m.rows, m.columns, gated, packed.data());
  return packed;
}

struct Exact {
  double sum{0.0}, magnitude{0.0};
};
inline Exact Dot(const Matrix& input, std::uint32_t row, const Matrix& weight,
                 std::uint32_t channel) {
  Exact e;
  for (std::uint32_t k = 0; k < input.columns; ++k) {
    const double product = input.at(row, k) * weight.at(channel, k);
    e.sum += product;
    e.magnitude += std::abs(product);
  }
  return e;
}

// Half a unit in the last place of a BF16 number.
inline double HalfUnit(double x) {
  return std::ldexp(1.0, std::ilogb(std::max(std::abs(x), 1e-30)) - 8);
}

constexpr double kFloatError = 0x1p-24;
// The rows of one input that are compared: all of a few, some of many.
inline std::uint32_t Step(std::uint32_t rows) {
  return rows > 100 ? 29 : 1;
}

inline double Gelu(double x) {
  return 0.5 * x *
         (1.0 + std::tanh(std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x)));
}

inline std::vector<double> Normalized(const std::vector<double>& x,
                                      const Matrix& weight, double epsilon) {
  double squares = 0.0;
  for (const double v : x)
    squares += v * v;
  const double scale =
      1.0 / std::sqrt(squares / static_cast<double>(x.size()) + epsilon);
  std::vector<double> y(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    y[i] = x[i] * scale * weight.at(0, static_cast<std::uint32_t>(i));
  return y;
}

}  // namespace gufo::models::embedding_gemma2::oracle

#endif  // GUFO_MODELS_EMBEDDING_GEMMA2_TESTS_HIP_ORACLE_HPP_
