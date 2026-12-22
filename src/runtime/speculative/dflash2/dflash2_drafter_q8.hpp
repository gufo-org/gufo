// Q8_0 kernels of the DFlash2 drafter (dflash2_drafter.hpp).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::speculative::dflash2::q8 {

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

/// Rows ids[t] (t < t_count) of a Q8_0, Q4_K or Q6_K (ggml type) matrix with
/// k columns, dequantised to F32 rows of ldo floats.
void EmbedRows(hipStream_t s, int type, const void* w, int k, const int* ids,
               int t_count, float* out, int ldo);

/// dst[i] = F16(src[i]), i < n.
void ToHalf(hipStream_t s, const float* src, std::size_t n, _Float16* dst);

}  // namespace gufo::speculative::dflash2::q8
