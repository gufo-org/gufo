// Q8_0 kernels of the Inkling 2 Mini DFlash2 drafter (see ../dflash2.hpp).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::inkling2::q8 {

inline constexpr int kEmbd = 2304, kBlock = 8;

/// x[0] = rms_norm(token_embd[anchor]) * tok_norm (Q8_0 rows), x[1..7] =
/// mask; h = rms_norm(x) * w (F32 and F16).
void Embed(hipStream_t s, const void* token_embd, const float* tok_norm,
           const int* anchor, const float* mask, const float* w, float* x,
           float* h, _Float16* h16, float eps);

/// y[r][m] = W[m] . x[r] for `nrows` (1..64) rows: W Q8_0 [M][K], x F16
/// [nrows][K] (K a multiple of 32, M of 16). `qa` ([ntiles][K/32][2][16] v4i)
/// and `qs` ([ntiles][K/32][16] float) are device quantization scratch.
void Gemv8(hipStream_t s, const void* w, int m, int k, const _Float16* x,
           float* y, int nrows, void* qa, float* qs);
/// Gemv8 of n (<= 3) matrices on input already in qa/qs (QuantQ8).
void QuantQ8(hipStream_t s, const _Float16* x, int nrows, int k, void* qa,
             float* qs);
void Gemv8NQ(hipStream_t s, int n, const void* const* w, const int* m, int k,
             float* const* y, int nrows, const void* qa, const float* qs);

/// dst[i] = F16(src[i]), i < n.
void ToHalf(hipStream_t s, const float* src, std::size_t n, _Float16* dst);

}  // namespace gufo::models::inkling2::q8
