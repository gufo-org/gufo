#ifndef GUFO_RUNTIME_QUANT_I4R_ROTATION_HPP_
#define GUFO_RUNTIME_QUANT_I4R_ROTATION_HPP_

#include <cstddef>

namespace gufo::quant {

// I4R128 stores M, a weight matrix in a Hadamard-rotated basis. The weight it
// stands for is W = diag(sv) * Hn * M * Hn * diag(su), where Hn is the
// orthonormal 128-point Sylvester-Hadamard matrix applied blockwise and su/sv
// are per-layer sign vectors. Hn is its own inverse.

inline constexpr std::size_t kI4rBlock = 128;
inline constexpr float kI4rInvSqrtBlock = 0.08838834764831845F;  // 1/sqrt(128)

/// Unnormalised Walsh-Hadamard transform of 128 floats, in place, in Sylvester
/// order: out[i] = sum_j (-1)^popcount(i & j) * in[j].
void Fwht128(float* v) noexcept;
/// Applies Hn to one block, in place.
void RotateBlock128(float* v) noexcept;
/// Applies Hn to each block of `count` floats; `count` is a multiple of 128.
void RotateBlocks(float* data, std::size_t count) noexcept;

/// Reference matvec y = W x for M [n_out x n_in] decoded row-major.
void RotatedGemv(const float* m, std::size_t n_out, std::size_t n_in,
                 const float* x, const float* su, const float* sv, float* y);

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_I4R_ROTATION_HPP_
