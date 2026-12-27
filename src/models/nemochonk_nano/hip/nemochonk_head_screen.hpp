// The screened output head of greedy verification: a one-bit sketch of the Q8
// head bounds every logit, a second bit bounds those that are left, and only
// the rows that can still be a row's maximum are computed with the Q8 head,
// in the arithmetic of GemvQ8. Every other logit is -inf, so a screened
// row's argmax (lowest index on ties) and the logits of its candidates are
// those of the full head.
//
// Codes (after RaBitQ): rows and inputs go through the same random rotation
// (signs and Walsh-Hadamard transforms), which keeps every dot product. A
// rotated row v is stored as c, the signs +-1 of its values and, with the
// second bit, +-1 or +-3, and as the scale f = |v|^2 / (c.v): the error
// e = f c - v is then orthogonal to v. The rotated input is rounded at
// random to a few bits, x', without a bias. f c.x' estimates v.x.
//
// Bound: v.x - f c.x' = f c.(x - x') - e.x. Of x only the part across v
// meets e, in a direction the rotation makes uniform on the sphere: e.x is
// sub-Gaussian with a deviation of |e| |x| / sqrt(k - 1). The rounding errors
// are independent and of mean 0: f c.(x - x') is sub-Gaussian with a
// deviation of f |c| delta / 2, delta the step of x'. The sum exceeds z
// deviations with a probability of at most exp(-z^2 / 2), here 2^-50 for a
// row and an input. The draws depend on neither weights nor inputs, and only
// a row that reaches the threshold can be lost. The threshold is the exact
// logit of each shard's best screened row (a logit of the row, so at most
// its maximum): a row whose bound stays below it cannot win.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace gufo::models::nemochonk::hipk {

/// Sketch of a Q8 matrix (BuildScreen).
struct ScreenMatrix {
  const uint4* first{nullptr};           // [n / 256][k / 128][256 rows]
  const std::uint32_t* second{nullptr};  // [n][k / 32]
  const float2* scales{nullptr};         // [n], one-bit and two-bit
  float4 slack{};  // the rows' largest |v - f c| / f and |v| / f (x, y; z, w)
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

/// Most rows of one ScreenHead.
inline constexpr int kScreenRows = 16;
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
