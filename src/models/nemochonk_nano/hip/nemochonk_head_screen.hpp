// The screened output head of greedy verification: a sketch of the Q8 head, one
// bit for two thirds of each row's values, bounds every logit; the bits of the
// others, then a second bit for all of them, bound those that are left, and
// only the rows that can still be a row's maximum are computed with the Q8
// head, in the arithmetic of GemvQ8. Every other logit is -inf, so a screened
// row's argmax (lowest index on ties) and the logits of its candidates are
// those of the full head.
//
// Codes (after RaBitQ): the head's columns are multiplied and the inputs
// divided by fixed scales, and so is the part of each along the head's mean
// row, which keeps every dot product and makes |v| |x|, and so the bounds,
// smaller. Both then go through the same random rotation (signs and
// Walsh-Hadamard transforms), which keeps the products too. A rotated row v is
// stored as c, the signs +-1 of its values (0 for those left out) and, with
// the second bit, +-1 or +-3, and as the scale f = |v|^2 / (c.v): the error
// e = f c - v is then orthogonal to v. The rotated input is rounded at random
// to a few bits, x', without a bias. f c.x' estimates v.x.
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
  /// First 768 sign dims (6 steps) of the 2,048-dim prefix:
  /// [n / 256][6][256 rows], contiguous (24 MiB at n = 262,144) so the draft
  /// shortlist's lead pass stays inside the 32 MiB MALL.
  const uint4* prefix{nullptr};
  /// Remaining 1,280 sign dims (10 steps) of the 2,048-dim prefix:
  /// [n / 256][10][256 rows].
  const uint4* prefix_tail{nullptr};
  /// Remaining 1,024 sign dims, dense row-major: [n][32 words] (128 B/row).
  const std::uint32_t* rest_signs{nullptr};
  /// Second magnitude bits for all 3,072 dims, dense row-major: [n][96 words].
  const std::uint32_t* rest_second{nullptr};
  const float* prefix_scales{nullptr};  // [n]
  const float2* scales{nullptr};        // [n], one-bit and two-bit
  const float* columns{nullptr};        // [k], the inputs' factors
  const float* mean{nullptr};           // [k], the direction scaled apart
  /// The rows' largest |v - f c| / f (x) and |v| / f (y) of the prefix, the
  /// one-bit and the two-bit codes.
  float2 slack[3]{};
  int n{0};
  int k{0};
};

/// Device bytes of the screen of an n x k matrix.
[[nodiscard]] std::size_t ScreenBytes(int n, int k);

/// The screen of `src` in `memory` (ScreenBytes), which must stay allocated;
/// an empty one when the head has a value that is not finite, or only tiny
/// ones. `columns` (host, src.k positive values) are the columns' scales: any
/// give the same logits, and the bounds are tightest near
/// sqrt(rms of the input's value / rms of the column). `mean` (host, src.k)
/// is the direction of the mean row after that scaling, of any length.
/// Synchronizes `s`.
[[nodiscard]] ScreenMatrix BuildScreen(hipStream_t s, const Q8Matrix& src,
                                       const float* columns, const float* mean,
                                       void* memory);

/// Most rows of one ScreenHead.
inline constexpr int kScreenRows = 16;
/// Most rows of one ScreenHead with bounds.
inline constexpr int kBoundRows = 4;
/// Scratch of ScreenHead for up to `rows` rows of an n-row head.
[[nodiscard]] std::size_t ScreenScratchBytes(int n, int rows);

/// logits[t][0..n) for t < rows (row stride ldy): the screened head of rows
/// x[t] (stride ldx) against the Q8 head `w` (same n, k) and its screen.
/// `margin` (<= 0) widens the candidates to every row that can come within
/// it of the row's maximum (0: those that can be the maximum).
/// `bounds` (at most kBoundRows rows): the other logits are upper bounds from
/// both bits, below that margin, in place of -inf. Every one of a row's
/// 262,144 bounds holds at once but with a probability of 2^-32.
void ScreenHead(hipStream_t s, const Q8Matrix& w, const ScreenMatrix& screen,
                const float* x, int ldx, float* logits, int ldy, int rows,
                void* scratch, float margin, const float* delta = nullptr,
                bool bounds = false);

/// Two-stage fused draft shortlist reusing `screen`'s Hadamard-rotated 1-bit
/// codes (0 extra VRAM): scores all `screen.n` rows on the contiguous 768-dim
/// lead (`screen.prefix`, 24 MiB), filters per block at mean + 0.85*std, scores
/// surviving rows on the dense 1,024-dim `screen.rest_signs` (1,792 rotated
/// dims total) via 4-bit v_dot8_i32_iu4, and emits `m` unique candidate row IDs
/// per input into ids[t * ld_ids .. t * ld_ids + m) via fused strided-block
/// top-k. Uses `scratch` (ScreenScratchBytes) with no intermediate score
/// buffer. Bit-identical across batch sizes (each row produces the exact same
/// IDs as rows == 1).
void ScreenDraftShortlist(hipStream_t s, const ScreenMatrix& screen,
                          const float* x, int ldx, int rows, int m,
                          void* scratch, std::int32_t* ids, int ld_ids);

}  // namespace gufo::models::nemochonk::hipk
