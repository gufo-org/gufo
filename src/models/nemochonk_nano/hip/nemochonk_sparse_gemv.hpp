// Decode GEMVs over inputs with many exact zeros (the relu2 hidden of the
// shared expert and of the dense FFN): a column-major copy of the Q8 matrix
// lets every input that is zero for all tokens skip its weights. The result
// is GemvQ8's to the bit: its lane l sums the 16-value halves l, l + 32, ...
// (each half in order, scaled per 32-value block) and WaveSum adds the
// lanes; here the partial sum of each lane slot is computed by its own
// block, a zero input contributes fmaf(q, 0, s) == s, and the same WaveSum
// adds the slots.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace gufo::models::nemochonk::hipk {

struct ColQ8Matrix {
  const std::int8_t* qs{nullptr};  // [k][n]: column i of every row
  const __half* d{nullptr};        // [k / 32][n]
  int n{0};
  int k{0};
};

[[nodiscard]] std::size_t ColQ8Bytes(int n, int k);
/// The column copy of `src` into qs and d (ColQ8Bytes laid out by the
/// caller: qs first, then d).
void BuildColQ8(hipStream_t s, const Q8Matrix& src, std::int8_t* qs, __half* d);

/// Most tokens of one ColGemvQ8 (beyond 4 the dense GemvQ8 measured
/// faster: the skipped columns are those zero for every token).
inline constexpr int kColGemvTokens = 4;
[[nodiscard]] std::size_t ColGemvScratchBytes(int n);

/// y[t][row] = GemvQ8's W x[t] (kStore) for t < rows <= kColGemvTokens.
/// `done`, when given, counts the finished blocks of its last launch and is
/// never reset (Prefetch); the call returns how many it adds.
unsigned ColGemvQ8(hipStream_t s, const ColQ8Matrix& w, const float* x, int ldx,
                   float* y, int ldy, int rows, float* scratch,
                   unsigned* done = nullptr);

}  // namespace gufo::models::nemochonk::hipk
