// SPDX-License-Identifier: MIT
// Raw-pointer C ABI for DeepSeek's HIP quantized matrix-vector kernels.
// Functions return zero on success and nonzero on failure. Device pointers
// remain caller-owned; every operation uses the supplied HIP stream.

#pragma once

#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// One-time init. Sets the current HIP device and triggers lazy population
// of the device-info singleton. Safe to call repeatedly.
//
//   device: HIP device ordinal (0 for the primary GPU).
// Returns 0 on success.
int ds41_mmq_init(int device);
void ds41_mmq_cleanup(void);

// Set the thread-local stream that the internal cuda pool uses for
// hipMallocAsync / hipFreeAsync.  Defaults to hipStreamPerThread.
// Use the graph capture stream so pool
// allocations land on the captured stream and don't invalidate capture.
// Pass NULL to reset to hipStreamPerThread.
void ds41_pool_set_stream(hipStream_t stream);
/* Frees the buffers the MMQ pool keeps for reuse. */
void ds41_pool_release_cached(void);

// V4.1 Flash matvecs (mmvq, N <= 8) over a weight type chosen at run time
// (ggml type codes), with FP32 activations and outputs and K a multiple of
// 256. Dense: out [N, M] = X [N, K] @ W^T. MoE: ids [n_tokens, n_expert_used]
// select the experts of W, out [token * n_expert_used + slot, M].
int ds41_mmq_dense_vec_typed(int type, const void* W, const float* X_f32,
                             float* out_f32, int M, int N, int K,
                             hipStream_t stream);
// `groups` matvecs in one launch: X [N, groups, K], W the groups' [M, K]
// blocks back to back, out [N, groups, M]. N <= 8.
int ds41_mmq_grouped_vec_typed(int type, const void* W, const float* X_f32,
                               float* out_f32, int M, int N, int K, int groups,
                               hipStream_t stream);
int ds41_mmq_moe_vec_typed(int type, const void* W, const float* X_f32,
                           const int32_t* ids, float* out_f32, int M, int K,
                           int n_tokens, int n_experts, int n_expert_used,
                           hipStream_t stream);

// Test hook: counts[0] and counts[1] are the vendored SWAR byte helpers'
// mismatches against CUDA's definitions and, for __vsub4, against the
// saturating subtraction over its callers' values (both 0). 0 on success.
int ds41_mmq_check_sign_helpers(unsigned int counts[2]);

#ifdef __cplusplus
} // extern "C"
#endif
