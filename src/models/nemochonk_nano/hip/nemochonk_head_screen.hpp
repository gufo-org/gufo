// The screened output head of greedy verification: a Q4 copy of the Q8
// head bounds every logit, and only the rows that can be a row's maximum are
// computed with the Q8 head, in the arithmetic of GemvQ8. Every other logit
// is -inf, so a screened row's argmax (lowest index on ties) and the logits
// of its candidates are those of the full head.
//
// Bound: the Q4 copy w4 of a row w8 satisfies |w8.x - w4.x| <= |w8 - w4| |x|
// (Cauchy-Schwarz); each row stores c >= |w8 - w4| plus a margin for the
// float rounding of both dot products (relative to |w| |x|). The threshold
// is the exact logit of each shard's best screened row (a logit of the row,
// so at most its maximum): a row whose screened value plus c |x| stays below
// it cannot win, and only the others are computed exactly.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace gufo::models::nemochonk::hipk {

/// Q4 copy of a Q8 matrix: per row k / 2 nibble bytes (byte j holds values
/// 2 j (low) and 2 j + 1, each q + 8 for q in [-8, 7]), a scale per 32
/// values, and each row's bound coefficient.
struct ScreenMatrix {
  const std::uint8_t* qs{nullptr};  // [n][k / 2]
  const __half* d{nullptr};         // [n][k / 32]
  const float* c{nullptr};          // [n]
  int n{0};
  int k{0};
};

/// Device bytes of the screen of an n x k matrix.
[[nodiscard]] std::size_t ScreenBytes(int n, int k);

/// The screen of `src` into qs, d and c (ScreenBytes laid out by the caller).
void BuildScreen(hipStream_t s, const Q8Matrix& src, std::uint8_t* qs,
                 __half* d, float* c);

/// Scratch of ScreenHead for up to `rows` rows of an n-row head.
[[nodiscard]] std::size_t ScreenScratchBytes(int n, int rows);

/// logits[t][0..n) for t < rows (row stride ldy): the screened head of rows
/// x[t] (stride ldx) against the Q8 head `w` (same n, k) and its screen.
/// `margin` (<= 0) widens the candidates to every row that can come within
/// it of the row's maximum (0: those that can be the maximum).
void ScreenHead(hipStream_t s, const Q8Matrix& w, const ScreenMatrix& screen,
                const float* x, int ldx, float* logits, int ldy, int rows,
                void* scratch, float margin);

}  // namespace gufo::models::nemochonk::hipk
