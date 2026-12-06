// SPDX-License-Identifier: MIT
// ds41_mmq.hip.cpp - host wrapper around llama.cpp's vendored mul_mat_vec_q
// (mmvq) kernels.
//
// Implements the public ds41_mmq_* entry points: single-token and small-batch
// matrix-vector products for every weight type the V4.1 graph accepts.
// Batched projections run on the model's own FP16 matrix-core kernels.
//
#include "ds41_mmq.h"

#include "common.hip.hpp"
#include "quantize.hip.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

// ----------------------------------------------------------------------------
// Init
// ----------------------------------------------------------------------------

extern "C" int ds41_mmq_init(int device) {
    if (device < 0) {
        fprintf(stderr, "ds41_mmq_init: invalid device %d\n", device);
        return -1;
    }
    ds41_ggml_hip_set_device(device);
    // Trigger lazy population of the device-info singleton.
    const auto & info = ds41_ggml_hip_info();
    if (info.device_count == 0) {
        fprintf(stderr, "ds41_mmq_init: no HIP devices found\n");
        return -1;
    }
    if (device >= info.device_count) {
        fprintf(stderr, "ds41_mmq_init: device %d out of range (have %d)\n",
                device, info.device_count);
        return -1;
    }

    return 0;
}

extern "C" void ds41_mmq_cleanup(void) {
    (void)hipDeviceSynchronize();
    ds41_pool_release_cached();
    (void)hipDeviceSynchronize();
}

namespace {

ds41_ggml_hip_context * get_ctx_for_device(int device) {
    static ds41_ggml_hip_context * cached[DS41_GGML_HIP_MAX_DEVICES] = {};
    if (device < 0 || device >= DS41_GGML_HIP_MAX_DEVICES) return nullptr;
    if (!cached[device]) {
        cached[device] = new ds41_ggml_hip_context(device);
    }
    return cached[device];
}

} // anonymous namespace

// ----------------------------------------------------------------------------
// MMVQ entry points.
//
// mmvq is upstream's matrix-vector matmul family, optimised for the
// n_tokens <= MMVQ_MAX_BATCH_SIZE=8 regime. It consumes the
// canonical block_q8_1 layout (via ds41_quantize_row_q8_1_hip).
//
// The single-W _moe_vec entries cover:
//   - the down matmul at decode (treating [n_tokens=1, n_expert_used=6]
//     as [n_tokens=6, n_expert_used=1])
//   - dense attention projections at decode (n_tokens=1, no MoE)
//   - the small batches of the dense projections
// ----------------------------------------------------------------------------

#include "mmvq.hip.hpp"

namespace {

template <ggml_type type>
int ds41_mmq_moe_vec_impl(
        const char    * tag,
        const void    * W,
        const float   * X_f32,
        const int32_t * ids,
        float         * out_f32,
        int             M,
        int             K,
        int             n_tokens,
        int             n_experts,
        int             n_expert_used,
        hipStream_t    stream) {

    if (!W || !X_f32 || !ids || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || K <= 0 || n_tokens <= 0 || n_experts <= 0 || n_expert_used <= 0) {
        fprintf(stderr, "%s: bad shape M=%d K=%d ntok=%d nexp=%d nused=%d\n",
                tag, M, K, n_tokens, n_experts, n_expert_used);
        return -1;
    }
    if (K % 256 != 0) {
        fprintf(stderr, "%s: K=%d must be a multiple of 256\n", tag, K);
        return -1;
    }
    if (n_expert_used > n_experts) {
        fprintf(stderr, "%s: n_expert_used=%d > n_experts=%d\n", tag, n_expert_used, n_experts);
        return -1;
    }
    // mmvq's per-arch batch cap. ncols_dst as computed below is
    // max(n_tokens, n_expert_used) depending on which dim we route into.
    // We follow upstream's convention: ne_y = n_tokens, ne_dst = n_expert_used.
    // So ncols_dst = n_tokens and nchannels_dst = n_expert_used.
    // FD Inc2a: n_tokens beyond the per-launch column cap no longer rejects;
    // the launch loop below splits the column dim into capped chunks.

    const int dev = ds41_ggml_hip_get_device();
    ds41_ggml_hip_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get HIP context for device %d\n", tag, dev);
        return -1;
    }

    // Route the pool's hipMallocAsync / hipFreeAsync through the same
    // stream the caller uses for kernel launches so allocations do not
    // invalidate graph capture.
    ds41_pool_set_stream(stream);

    // 1. Quantize X into CANONICAL Q8_1 (NOT the MMQ-interleaved variant).
    //    Layout: [ne13=1, ne12=n_tokens, ne11=1, ne10_padded blocks].
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const size_t nbytes_q8_1 =
        (size_t)n_tokens * ne10_padded * sizeof(block_q8_1) / QK8_1;
    ds41_ggml_hip_pool_alloc<char> src1_q8_1_pool;
    src1_q8_1_pool.alloc(ctx->pool(), nbytes_q8_1);
    char* src1_q8_1_ptr = src1_q8_1_pool.get();

    // s11 = stride between rows of an src1 channel in source-float units.
    //       Logical src1 [K, ne11=1, ne12=n_tokens, ne13=1] - K innermost.
    // s12 = stride between channels = K * ne11 = K.
    // s13 = stride between samples = K * ne11 * ne12 = K * n_tokens.
    ds41_quantize_row_q8_1_hip(
        X_f32, /*ids=*/nullptr, (void *)src1_q8_1_ptr,
        type, /*ne00=*/K,
        /*s11=*/(int64_t)K, /*s12=*/(int64_t)K, /*s13=*/(int64_t)K * n_tokens,
        /*ne0=*/ne10_padded, /*ne1=*/1, /*ne2=*/n_tokens, /*ne3=*/1,
        stream);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "%s: ds41_quantize_row_q8_1_hip failed: %s\n",
                tag, hipGetErrorString(err));
        return -2;
    }

    // 2. mmvq stride setup. Mirror upstream's ds41_ggml_hip_mul_mat_vec_q
    //    dispatch (mmvq.cu:1101-1136).
    //
    //    For MoE (ids != nullptr): per the dispatch math at line 1121-1130,
    //      ncols_dst          = ne2  = n_tokens
    //      nchannels_y        = ne11 = 1
    //      nchannels_dst      = ne1  = n_expert_used
    //      stride_col_y       = s12  = ne11 * (ne10_padded / QK8_1)
    //      stride_col_dst     = s2   = n_expert_used * M (token stride in dst)
    //      stride_channel_y   = s11  = ne10_padded / QK8_1
    //      stride_channel_dst = s1   = M (channel/slot stride in dst)
    //      ids_stride         = stride between rows of ids[] tensor
    //
    //    FD Inc2a stride fix: stride_col_dst was previously M, same as the
    //    channel stride.  That was invisible while every caller degenerated
    //    one dim (gate/up at n_tokens=1: col index always 0; down at
    //    n_expert_used=1: channel index always 0, and 1 * M == M keeps it
    //    bit-identical here).  At n_tokens >= 2 with n_expert_used > 1 the
    //    multi-token MoE kernel writes dst[chan*s1 + col*s2 + row], and
    //    equal strides collide (token=0,slot=1) with (token=1,slot=0).
    //    s2 = n_expert_used * M yields the row-major
    //    [token * n_expert_used + slot, M] layout the swiglu consumer
    //    expects.
    const int64_t blck      = ggml_blck_size(type);
    const int64_t s01_row   = (int64_t)K / blck;            // weight row stride in blocks
    const int64_t s02_chan  = (int64_t)M * s01_row;         // expert-stack stride
    const int64_t s11_y     = ne10_padded / QK8_1;          // src1 channel stride in blocks
    const int64_t s12_y     = (int64_t)1 * s11_y;           // ne11 * s11
    const int64_t s1_dst    = (int64_t)M;                   // dst channel (slot) stride
    const int64_t s2_dst    = (int64_t)n_expert_used * M;   // dst col (token) stride

    // ids_stride: stride between rows of the ids tensor in int32 elements.
    // Caller passes ids[t * n_expert_used + s], so stride between tokens
    // is n_expert_used.
    const int ids_stride = n_expert_used;

    ds41_ggml_hip_mm_fusion_args_device fusion = {};

    /* mmvq stores every (token, slot) output, zeroing non-finite values. */

    // FD Inc2a: one mmvq launch serves at most col_cap columns -- the moe
    // kernel runs one warp per column (block.y = ncols_dst) under
    // __launch_bounds__ baked per COMPILED arch + type
    // (get_mmvq_mmid_max_batch_for_device).  The runtime device cc can
    // exceed the compiled arch (CUDA_ARCH= builds run default-arch PTX on
    // newer GPUs), so the host cap MUST be looked up at the compiled arch:
    // asking the runtime cc says 8 where the compiled bounds say 7 (e.g.
    // Q2_K builds at turing_plus -> 7*warp_size threads) and the launch
    // dies with cudaErrorInvalidValue.  Wider batches run as
    // ceil(n_tokens / col_cap) launches; every per-column stride (vy, ids,
    // dst) is uniform, so a chunk is plain pointer offsets.  The single
    // quantize above already covers all columns.
    const int cc      = ds41_ggml_hip_info().devices[dev].cc;
    const int col_cap = ds41_get_mmvq_mmid_max_batch(type, ds41_ggml_hip_highest_compiled_arch(cc));

    for (int c0 = 0; c0 < n_tokens; c0 += col_cap) {
        const int ncols = (n_tokens - c0 < col_cap) ? (n_tokens - c0) : col_cap;
        mul_mat_vec_q_switch_type(
            /*vx=*/W, /*type_x=*/type,
            /*vy=*/(const void *)(src1_q8_1_ptr + (size_t)c0 * s12_y * sizeof(block_q8_1)),
            /*ids=*/ids + (size_t)c0 * ids_stride, /*fusion=*/fusion,
            /*dst=*/out_f32 + (int64_t)c0 * s2_dst,
            /*ncols_x=*/K, /*nrows_x=*/M, /*ncols_dst=*/ncols,
            /*stride_row_x=*/(int)s01_row,
            /*stride_col_y=*/(int)s12_y,
            /*stride_col_dst=*/(int)s2_dst,
            /*nchannels_x=*/n_experts,
            /*nchannels_y=*/1,
            /*nchannels_dst=*/n_expert_used,
            /*stride_channel_x=*/(int)s02_chan,
            /*stride_channel_y=*/(int)s11_y,
            /*stride_channel_dst=*/(int)s1_dst,
            /*nsamples_x=*/1, /*nsamples_dst=*/1,
            /*stride_sample_x=*/0, /*stride_sample_y=*/0, /*stride_sample_dst=*/0,
            /*ids_stride=*/ids_stride, stream);

        err = hipGetLastError();
        if (err != hipSuccess) {
            fprintf(stderr, "%s: mul_mat_vec_q_switch_type launch failed: %s (cols %d..%d cap %d)\n",
                    tag, hipGetErrorString(err), c0, c0 + ncols - 1, col_cap);
            return -3;
        }
    }

    return 0;
}

template <ggml_type type>
int ds41_mmq_dense_vec_impl(
        const char  * tag,
        const void  * W,
        const float * X_f32,
        float       * out_f32,
        int           M,
        int           N,
        int           K,
        hipStream_t  stream,
        /* ds41: `groups` independent matvecs in one launch. X is
         * [N, groups, K], W holds the groups' [M, K] blocks back to back and
         * out is [N, groups, M]. */
        int           groups = 1) {

    if (!W || !X_f32 || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || N <= 0 || K <= 0) {
        fprintf(stderr, "%s: bad shape M=%d N=%d K=%d\n", tag, M, N, K);
        return -1;
    }
    if (K % 256 != 0) {
        fprintf(stderr, "%s: K=%d must be a multiple of 256\n", tag, K);
        return -1;
    }
    if (N > MMVQ_MAX_BATCH_SIZE) {
        fprintf(stderr, "%s: N=%d exceeds MMVQ_MAX_BATCH_SIZE=%d\n",
                tag, N, MMVQ_MAX_BATCH_SIZE);
        return -1;
    }

    const int dev = ds41_ggml_hip_get_device();
    ds41_ggml_hip_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get HIP context for device %d\n", tag, dev);
        return -1;
    }

    // Route the pool's hipMallocAsync through the caller-supplied stream
    // for graph capture compatibility.  See ds41_mmq_moe_vec_impl.
    ds41_pool_set_stream(stream);

    // Dense: no MoE, ids=null. Layout [K, N, 1, 1] for src1.
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = (size_t)groups * N * ne10_padded *
                                sizeof(block_q8_1) / QK8_1;
    ds41_ggml_hip_pool_alloc<char> src1_q8_1(ctx->pool(), nbytes_q8_1);

    // Dense src1 layout: K innermost, N next; ne11=N, ne12=1, ne13=1.
    ds41_quantize_row_q8_1_hip(
        X_f32, /*ids=*/nullptr, (void *)src1_q8_1.get(),
        type, /*ne00=*/K,
        /*s11=*/(int64_t)K * groups, /*s12=*/(int64_t)K, /*s13=*/(int64_t)K * N * groups,
        /*ne0=*/ne10_padded, /*ne1=*/N, /*ne2=*/groups, /*ne3=*/1,
        stream);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "%s: ds41_quantize_row_q8_1_hip failed: %s\n",
                tag, hipGetErrorString(err));
        return -2;
    }

    // Dense (no ids): per upstream dispatch (mmvq.cu:1121-1127),
    //   ncols_dst          = ne1  = N
    //   nchannels_y        = ne12 = 1
    //   nchannels_dst      = ne2  = 1
    //   stride_col_y       = s11  = ne10_padded / QK8_1
    //   stride_channel_y   = s12  = N * (ne10_padded / QK8_1)
    const int64_t blck      = ggml_blck_size(type);
    const int64_t s01_row   = (int64_t)K / blck;
    const int64_t s11_y     = ne10_padded / QK8_1;
    const int64_t s12_y     = (int64_t)N * s11_y;
    const int64_t s1_dst    = (int64_t)M * groups;

    ds41_ggml_hip_mm_fusion_args_device fusion = {};

    /* mmvq stores every output, zeroing non-finite values; no clear or
     * sanitize pass. */
    mul_mat_vec_q_switch_type(
        /*vx=*/W, /*type_x=*/type,
        /*vy=*/(const void *)src1_q8_1.get(),
        /*ids=*/nullptr, /*fusion=*/fusion,
        /*dst=*/out_f32,
        /*ncols_x=*/K, /*nrows_x=*/M, /*ncols_dst=*/N,
        /*stride_row_x=*/(int)s01_row,
        /*stride_col_y=*/(int)s11_y,
        /*stride_col_dst=*/(int)s1_dst,
        /*nchannels_x=*/groups,
        /*nchannels_y=*/groups,
        /*nchannels_dst=*/groups,
        /*stride_channel_x=*/(int)(s01_row * M),
        /*stride_channel_y=*/(int)s12_y,
        /*stride_channel_dst=*/M,
        /*nsamples_x=*/1, /*nsamples_dst=*/1,
        /*stride_sample_x=*/0, /*stride_sample_y=*/0, /*stride_sample_dst=*/0,
        /*ids_stride=*/0, stream);

    err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "%s: mul_mat_vec_q_switch_type (dense) launch failed: %s\n",
                tag, hipGetErrorString(err));
        return -3;
    }
    return 0;
}

} // anonymous namespace

// V4.1 Flash: per-tensor weight types chosen at load time. mmvq dispatches on
// the type at run time; the template parameter only selects the activation
// quantization layout, which is the canonical Q8_1 for every type here.
#define DS41_MMQ_TYPED_CASES(X) \
  X(GGML_TYPE_Q8_0)             \
  X(GGML_TYPE_Q5_K)             \
  X(GGML_TYPE_Q6_K)             \
  X(GGML_TYPE_IQ1_S)            \
  X(GGML_TYPE_IQ1_M)            \
  X(GGML_TYPE_IQ2_XXS)          \
  X(GGML_TYPE_IQ2_XS)           \
  X(GGML_TYPE_IQ2_S)            \
  X(GGML_TYPE_IQ3_XXS)          \
  X(GGML_TYPE_IQ3_S)            \
  X(GGML_TYPE_IQ4_NL)           \
  X(GGML_TYPE_Q2_K)             \
  X(GGML_TYPE_Q4_K)             \
  X(GGML_TYPE_MXFP4)

extern "C" int ds41_mmq_dense_vec_typed(int type, const void* W, const float* X,
                                        float* out, int M, int N, int K,
                                        hipStream_t stream) {
  switch ((ggml_type)type) {
#define DS41_CASE(T) \
  case T:            \
    return ds41_mmq_dense_vec_impl<T>("ds41_mmq_dense_vec_typed", W, X, out, M, N, K, stream);
    DS41_MMQ_TYPED_CASES(DS41_CASE)
#undef DS41_CASE
    default:
      fprintf(stderr, "ds41_mmq_dense_vec_typed: unsupported type %d\n", type);
      return -1;
  }
}

extern "C" int ds41_mmq_grouped_vec_typed(int type, const void* W, const float* X,
                                          float* out, int M, int N, int K,
                                          int groups, hipStream_t stream) {
  if (groups <= 0) return -1;
  switch ((ggml_type)type) {
#define DS41_CASE(T)                                                                     \
  case T:                                                                                \
    return ds41_mmq_dense_vec_impl<T>("ds41_mmq_grouped_vec_typed", W, X, out, M, N, K, \
                                      stream, groups);
    DS41_MMQ_TYPED_CASES(DS41_CASE)
#undef DS41_CASE
    default:
      fprintf(stderr, "ds41_mmq_grouped_vec_typed: unsupported type %d\n", type);
      return -1;
  }
}

extern "C" int ds41_mmq_moe_vec_typed(int type, const void* W, const float* X,
                                      const int32_t* ids, float* out, int M,
                                      int K, int n_tokens, int n_experts,
                                      int n_expert_used, hipStream_t stream) {
  switch ((ggml_type)type) {
#define DS41_CASE(T)                                                                  \
  case T:                                                                             \
    return ds41_mmq_moe_vec_impl<T>("ds41_mmq_moe_vec_typed", W, X, ids, out, M, K, \
                                    n_tokens, n_experts, n_expert_used, stream);
    DS41_MMQ_TYPED_CASES(DS41_CASE)
#undef DS41_CASE
    default:
      fprintf(stderr, "ds41_mmq_moe_vec_typed: unsupported type %d\n", type);
      return -1;
  }
}

// Exhaustive check of the vendored SWAR byte helpers (vendors/hip.h).
// counts[0]: __vcmpne4 and __vsub4 against CUDA's per-byte definitions
// (compare, wrapping subtract) over all 65,536 byte pairs, a different pair
// in each lane so a carry or borrow into a neighbouring lane shows up.
// counts[1]: the wrapping __vsub4 against the saturating __vsubss4 it
// replaced, over every value its callers pass: IQ2/IQ3 grid bytes with
// all-zero or all-one sign masks, and IQ1 grid nibbles times 8 minus their
// 7 or 9 bias. Both must be 0.
namespace {

__device__ unsigned int ds41_check_lane(unsigned int t, unsigned int lane) {
  return (t * (2u * lane + 1u) + 37u * lane) & 0xffffu;
}

__global__ void ds41_check_sign_helpers_kernel(unsigned int* counts) {
  const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < 65536u) {
    unsigned int a = 0, b = 0, ne = 0, sub = 0;
    for (unsigned int lane = 0; lane < 4; ++lane) {
      const unsigned int pair = ds41_check_lane(t, lane);
      const unsigned int x = pair & 0xffu, y = pair >> 8;
      a |= x << (8 * lane);
      b |= y << (8 * lane);
      ne |= (x != y ? 0xffu : 0u) << (8 * lane);
      sub |= ((x - y) & 0xffu) << (8 * lane);
    }
    if (__vcmpne4(a, b) != ne || (unsigned int)__vsub4((int)a, (int)b) != sub)
      atomicAdd(&counts[0], 1u);
  }
  // Grid words: IQ2_XXS 256, IQ2_XS 512, IQ2_S 1024 (two words each),
  // IQ3_XXS 256, IQ3_S 512, IQ1 2048.
  const auto masked = [&](unsigned int g) {
    for (unsigned int m = 0; m < 16; ++m) {
      unsigned int mask = 0;
      for (unsigned int lane = 0; lane < 4; ++lane)
        mask |= (m >> lane & 1u ? 0xffu : 0u) << (8 * lane);
      const int x = (int)(g ^ mask);
      if (__vsub4(x, (int)mask) != __vsubss4(x, (int)mask))
        atomicAdd(&counts[1], 1u);
    }
  };
  if (t < 256) {
    masked((unsigned int)iq2xxs_grid[t]);
    masked((unsigned int)(iq2xxs_grid[t] >> 32));
    masked(iq3xxs_grid[t]);
  }
  if (t < 512) {
    masked((unsigned int)iq2xs_grid[t]);
    masked((unsigned int)(iq2xs_grid[t] >> 32));
    masked(iq3s_grid[t]);
  }
  if (t < 1024) {
    masked((unsigned int)iq2s_grid[t]);
    masked((unsigned int)(iq2s_grid[t] >> 32));
  }
  if (t < NGRID_IQ1S) {
    const int grid = (int)iq1s_grid_gpu[t];
    for (const int bias : {0x09090909, 0x07070707})
      for (const int shift : {0, 4}) {
        const int x = ((grid >> shift) & 0x0F0F0F0F) << 3;
        if (__vsub4(x, bias) != __vsubss4(x, bias))
          atomicAdd(&counts[1], 1u);
      }
  }
}

}  // namespace

extern "C" int ds41_mmq_check_sign_helpers(unsigned int counts[2]) {
  unsigned int* d = nullptr;
  if (hipMalloc(&d, 2 * sizeof(unsigned int)) != hipSuccess)
    return -1;
  int rc = hipMemset(d, 0, 2 * sizeof(unsigned int)) == hipSuccess ? 0 : -1;
  if (rc == 0) {
    ds41_check_sign_helpers_kernel<<<65536 / 256, 256>>>(d);
    rc = hipGetLastError() == hipSuccess &&
                 hipMemcpy(counts, d, 2 * sizeof(unsigned int),
                           hipMemcpyDeviceToHost) == hipSuccess
             ? 0
             : -1;
  }
  (void)hipFree(d);
  return rc;
}
