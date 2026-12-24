// The screened output head of greedy verification: a two-bit sketch of the Q8
// head bounds every logit, and only the rows that can be a row's maximum are
// computed with the Q8 head, in the arithmetic of GemvQ8. Every other logit
// is -inf, so a screened row's argmax (lowest index on ties) and the logits
// of its candidates are those of the full head.
//
// Codes: values come in groups of 32 with a scale s >= max |w|. With u_j a
// fixed number in [0, 1) that belongs to column j, a value's code is
//   c = floor(1.5 (w / s + 1) + u_j), 0 to 3,
// and stands for w' = s ((c + 0.5 - u_j) / 1.5 - 1), a dithered quantizer
// with the dither subtracted again.
//
// Bound: the input is rounded to 8 bits, x', which costs at most
// |w| |x - x'|. Over the draw of u_j, w - w' is uniform in +-s / 3 whatever w
// is, and independent between columns, so (w - w').x' is a sum of
// independent sub-Gaussian terms: it exceeds
// z sqrt(sum_b s_b^2 |x'_b|^2 / 27) with a probability of at most
// exp(-z^2 / 2), here 2^-50 for a row and an input. The draw depends on
// neither weights nor inputs, and only a row that reaches the threshold can
// be lost. The threshold is the exact logit of each shard's best screened
// row (a logit of the row, so at most its maximum): a row whose bound stays
// below it cannot win, and only the others are computed exactly.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace gufo::models::nemochonk::hipk {

/// Two-bit sketch of a Q8 matrix (BuildScreen).
struct ScreenMatrix {
  const uint4* codes{nullptr};           // [n][k / 64]
  const std::uint16_t* scales{nullptr};  // [n][k / 64], two scale codes each
  const float* norms{nullptr};           // [n]
  std::uint32_t base{0};                 // float bits of scale code 0
  int n{0};
  int k{0};
};

/// Device bytes of the screen of an n x k matrix.
[[nodiscard]] std::size_t ScreenBytes(int n, int k);

/// The screen of `src` in `memory` (ScreenBytes), which must stay allocated;
/// an empty one when the head has a value that is not finite, or only tiny
/// ones. Synchronizes `s`.
[[nodiscard]] ScreenMatrix BuildScreen(hipStream_t s, const Q8Matrix& src,
                                       void* memory);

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
