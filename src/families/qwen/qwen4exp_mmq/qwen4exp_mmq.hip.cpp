// SPDX-License-Identifier: MIT
// HIP adapters for the llama.cpp-derived quantized kernels. See VENDOR.md.
#include "qwen4exp_mmq_prelude.h"
namespace qwen4exp_mmq {
#include "qwen4exp_mmq.h"
#include "common.hpp"
#include "mmq.hpp"
#include "mmvq.hpp"
#include "quantize.hpp"
#include "mmid.hpp"
// Launch hints set by the calling executor immediately before a routed
// launch on the same thread. Thread-local, so executors of different models
// sharing this tier in one process never see each other's hints.
static thread_local int g_routed_max_expert_rows = 0;
static thread_local int g_routed_tile_cols = 0;
// Decode and short verification on the 2048 x 512 Qwen4 trunk.
// Gate/up share activation loads. A half-wave covers one down row.
template<bool gate>
static __global__ void nv_short(const block_nvfp4* a, const block_nvfp4* b,
    const float* as, const float* bs, const block_q8_1* x, const int32_t* ids,
    float* out, int experts) {
  constexpr int M = gate ? 512 : 2048, K = gate ? 2048 : 512;
  constexpr int width = gate ? 32 : 16;
  const int slot = blockIdx.y, id = ids[slot];
  // Interleave slots by stripe so repeated experts hit the same cache lines.
  const int block = blockIdx.x + blockIdx.z * gridDim.x;
  const int row0 = (block * (blockDim.x / width) + threadIdx.x / width);
  const int lane = threadIdx.x % width;
  if (uint32_t(id) >= uint32_t(experts)) {
    if (!lane) out[slot * M + row0] = 0;
    return;
  }
  x += (gate ? slot / 8 : slot) * (K / 32);
  float g = 0, u = 0;
#pragma unroll
  for (int j = lane; j < K / 32; j += width) {
    const int i = (id * M + row0) * (K / 64) + j / 2;
    g += vec_dot_nvfp4_q8_1(a, x + (j & ~1), i, 4 * (j & 1));
    if constexpr (gate)
      u += vec_dot_nvfp4_q8_1(b, x + (j & ~1), i, 4 * (j & 1));
  }
  float v = warp_reduce_sum<width>(g) * as[id];
  if constexpr (gate) {
    const float up = warp_reduce_sum<width>(u) * bs[id];
    v = v / (1.0f + __expf(-v)) * up;
  }
  if (!lane) out[slot * M + row0] = v;
}

extern "C" int qwen4exp_nv_short(const void* gate, const void* up,
    const float* gs, const float* us, const float* x, const void* ready,
    const int32_t* ids, float* out, void* scratch, int slots, int experts,
    hipStream_t stream) {
  if (!gs || (up && !us) || !scratch || slots % 8) return -1;
  const int k = up ? 2048 : 512, n = up ? slots / 8 : slots;
  if (!ready) {
    quantize_row_q8_1_hip(x, nullptr, scratch, GGML_TYPE_NVFP4, k, k, k, k*n,
                          k, 1, n, 1, stream);
    if (hipGetLastError() != hipSuccess) return -2;
    ready = scratch;
  }
  const int z = slots > 8 ? 8 : 1;
  const auto* a = static_cast<const block_nvfp4*>(gate);
  const auto* b = static_cast<const block_nvfp4*>(up);
  const auto* q = static_cast<const block_q8_1*>(ready);
  if (up)
    nv_short<true><<<dim3(128/z,slots,z),128,0,stream>>>(
        a,b,gs,us,q,ids,out,experts);
  else
    nv_short<false><<<dim3(1024/z,slots,z),32,0,stream>>>(
        a,b,gs,us,q,ids,out,experts);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

static int prepare_decode_kernels();

// The matrix kernels scatter into token/slot order. Apply the FP32 globals
// here, before SiLU for gate/up and before the router reduction for down.
template<bool gated>
static __global__ void nvfp4_scale_slots(float* out, const float* up,
    const int32_t* ids, const float* scale, const float* up_scale,
    int rows, int experts) {
  // Prefill can exceed the 65535-block limit on grid.y.
  const int slot = blockIdx.x;
  const int row = blockIdx.y * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const int i = slot * rows + row;
  const int id = ids[slot];
  if (uint32_t(id) >= uint32_t(experts)) {
    out[i] = 0.0f;
    return;
  }
  const float v = out[i] * scale[id];
  if constexpr (gated) {
    out[i] = (v / (1.0f + __expf(-v))) * (up[i] * up_scale[id]);
  } else {
    out[i] = v;
  }
}

extern "C" int qwen4exp_nvfp4_scale(float* out, const float* up,
    const int32_t* ids, const float* scale, const float* up_scale,
    int rows, int slots, int experts, hipStream_t stream) {
  if (!out || !ids || !scale || bool(up) != bool(up_scale) ||
      rows <= 0 || slots <= 0 || rows > 65535 * 256 || slots > INT32_MAX / rows) return -1;
  const dim3 grid(slots, (rows + 255) / 256);
  if (up)
    nvfp4_scale_slots<true><<<grid, 256, 0, stream>>>(
        out, up, ids, scale, up_scale, rows, experts);
  else
    nvfp4_scale_slots<false><<<grid, 256, 0, stream>>>(
        out, up, ids, scale, up_scale, rows, experts);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qwen4exp_mmq_init(int device) {
    if (device < 0) {
        fprintf(stderr, "qwen4exp_mmq_init: invalid device %d\n", device);
        return -1;
    }
    ggml_hip_set_device(device);

    const auto & info = ggml_hip_info();
    if (info.device_count == 0) {
        fprintf(stderr, "qwen4exp_mmq_init: no HIP devices found\n");
        return -1;
    }
    if (device >= info.device_count) {
        fprintf(stderr, "qwen4exp_mmq_init: device %d out of range (have %d)\n",
                device, info.device_count);
        return -1;
    }

    return prepare_decode_kernels();
}

extern "C" void qwen4exp_mmq_set_routed_max_expert_rows(int rows) {
    g_routed_max_expert_rows = rows > 0 ? rows : 0;
}

extern "C" void qwen4exp_mmq_set_routed_tile_cols(int cols) {
    g_routed_tile_cols = cols > 0 ? cols : 0;
}

extern "C" int qwen4exp_mmq_routed_tile_cols_for_counts(
        const unsigned int *counts, int n_experts) {

    if (!counts || n_experts <= 0) return 0;
    constexpr int kPanel = 16;
    int best_cols = 0;
    long long best_cost = 0;
    for (int w = 16; w <= 80; w += 16) {
        long long cost = 0;
        for (int e = 0; e < n_experts; e++) {
            const unsigned int c = counts[e];
            if (c == 0u) continue;
            cost += (long long)((c + (unsigned int)w - 1u) / (unsigned int)w) *
                    (long long)(w + kPanel);
        }
        if (best_cols == 0 || cost < best_cost) {
            best_cols = w;
            best_cost = cost;
        }
    }
    return best_cols;
}

__global__ static void qwen4exp_mmq_sanitize_f32_kernel(float *p, uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = p[i];
    if (!isfinite(v)) p[i] = 0.0f;
}

static void qwen4exp_mmq_sanitize_f32(float *p, uint64_t n, hipStream_t stream) {
    if (!p || n == 0) return;
    qwen4exp_mmq_sanitize_f32_kernel<<<(unsigned)((n + 255u) / 256u), 256, 0, stream>>>(p, n);
}

ggml_backend_hip_context * get_ctx_for_device(int device) {
    static std::unique_ptr<ggml_backend_hip_context> cached[GGML_HIP_MAX_DEVICES];
    if (device < 0 || device >= GGML_HIP_MAX_DEVICES) return nullptr;
    if (!cached[device]) {
        cached[device] = std::make_unique<ggml_backend_hip_context>(device);
    }
    return cached[device].get();
}

template <ggml_type type>
int qwen4exp_mmq_dense_impl(
        const char  * tag,
        const void  * W,
        const float * X_f32,
        float       * out_f32,
        int           M,
        int           N,
        int           K,
        hipStream_t  stream) {

    if (!W || !X_f32 || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (K <= 0 || M <= 0 || N <= 0) {
        fprintf(stderr, "%s: bad shape M=%d N=%d K=%d\n", tag, M, N, K);
        return -1;
    }
    if (K % 32 != 0) {

        fprintf(stderr, "%s: K=%d must be a multiple of 32\n", tag, K);
        return -1;
    }

    const int dev = ggml_hip_get_device();
    const int cc  = ggml_hip_info().devices[dev].cc;

    ggml_backend_hip_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get HIP context for device %d\n", tag, dev);
        return -1;
    }

    const int64_t ne00         = K;
    const int64_t ne10_padded  = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const int64_t ne11         = N;
    const int64_t ne12         = 1;
    const int64_t ne13         = 1;

    const size_t y_block_size = sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = 4 * QK8_1;
    const size_t nbytes_src1_q8_1 =
        ne13 * ne12 * ne11 * ne10_padded * y_block_size /
            y_values_per_block +
        get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);

    ggml_hip_pool_alloc<char> src1_q8_1_pool(qwen4exp_pool_for_stream(ctx->device, stream), nbytes_src1_q8_1);
    char *src1_q8_1 = src1_q8_1_pool.get();

        quantize_mmq_q8_1_hip(
            X_f32, nullptr, (void *)src1_q8_1,
            type, K, (int64_t)K, 0, 0,
            ne10_padded, ne11, ne12, ne13,
            stream);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "%s: quantize failed: %s\n", tag, hipGetErrorString(err));
        return -2;
    }

    const int64_t blck   = ggml_blck_size(type);
    const int64_t s01    = (int64_t)K / blck;
    const int64_t s1     = (int64_t)M;
    const int64_t s12    = ne11 * ne10_padded * y_block_size /
                           (y_values_per_block * sizeof(int));
    const int64_t s13    = ne12 * s12;

    const bool use_stream_k = false;

    mmq_args args = {
        (const char *)W,
        type,
        (const int *)src1_q8_1,
        nullptr,
        nullptr,
        out_f32,
        ne00,    (int64_t)M,    ne11,
        s01,ne11,          s1,
        1,   1,
        0, s12, 0,
        1,    1,
        0, s13, 0,
        use_stream_k,
        ne11,
    };
    const bool inline_sanitize =
        type == GGML_TYPE_Q8_0 && !use_stream_k;
    args.sanitize_output = inline_sanitize;

    mul_mat_q_case<type>(*ctx, args, stream);

    err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "%s: mul_mat_q_case launch failed: %s\n", tag, hipGetErrorString(err));
        return -3;
    }
    if (!inline_sanitize) {
        qwen4exp_mmq_sanitize_f32(out_f32, (uint64_t)M * (uint64_t)N, stream);
    }
    return 0;
}

extern "C" int qwen4exp_mmq_q8_0_dense(
        const void * W, const float * X, float * out,
        int M, int N, int K, hipStream_t stream) {
    return qwen4exp_mmq_dense_impl<GGML_TYPE_Q8_0>("qwen4exp_mmq_q8_0_dense", W, X, out, M, N, K, stream);
}

template <ggml_type type>
int qwen4exp_mmq_moe_impl(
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
        hipStream_t    stream,
        const void * W_b = nullptr, float *out_b = nullptr) {

    if (!W || !X_f32 || !ids || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || K <= 0 || n_tokens <= 0 || n_experts <= 0 || n_expert_used <= 0) {
        fprintf(stderr, "%s: bad shape M=%d K=%d ntok=%d nexp=%d nused=%d\n",
                tag, M, K, n_tokens, n_experts, n_expert_used);
        return -1;
    }
    if (K % 32 != 0) {
        fprintf(stderr, "%s: K=%d must be a multiple of 32\n", tag, K);
        return -1;
    }
    if (n_expert_used > n_experts) {
        fprintf(stderr, "%s: n_expert_used=%d > n_experts=%d\n", tag, n_expert_used, n_experts);
        return -1;
    }

    const int dev = ggml_hip_get_device();
    const int cc  = ggml_hip_info().devices[dev].cc;

    ggml_backend_hip_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get HIP context for device %d\n", tag, dev);
        return -1;
    }

    const int64_t ne_get_rows  = (int64_t)n_tokens * n_expert_used;
    const int64_t ne00         = K;
    const int64_t ne10_padded  = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const int64_t ne11         = 1;
    const int64_t ne12         = n_tokens;
    const int64_t blck         = ggml_blck_size(type);
    const int64_t s01          = (int64_t)K / blck;
    const int64_t s02          = (int64_t)M * s01;

    ggml_hip_pool_alloc<int32_t> ids_src1(qwen4exp_pool_for_stream(ctx->device, stream), ne_get_rows);
    ggml_hip_pool_alloc<int32_t> ids_dst(qwen4exp_pool_for_stream(ctx->device, stream), ne_get_rows);
    ggml_hip_pool_alloc<int32_t> expert_bounds(qwen4exp_pool_for_stream(ctx->device, stream), n_experts + 1);

    hipMemsetAsync(ids_src1.get(), 0, ne_get_rows * sizeof(int32_t), stream);
    hipMemsetAsync(ids_dst.get(),  0, ne_get_rows * sizeof(int32_t), stream);

    const int si1  = n_expert_used;
    const int sis1 = 1;

    ggml_hip_launch_mm_ids_helper(
        ids, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
        n_experts, n_tokens, n_expert_used, (int)ne11, si1, sis1, stream);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "%s: mm_ids_helper failed: %s\n", tag, hipGetErrorString(err));
        return -2;
    }

    const size_t y_block_size = sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = 4 * QK8_1;
    const size_t nbytes_src1_q8_1 =
        ne_get_rows * ne10_padded * y_block_size / y_values_per_block +
        get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);
    ggml_hip_pool_alloc<char> src1_q8_1(qwen4exp_pool_for_stream(ctx->device, stream), nbytes_src1_q8_1);

    const int64_t s11_src = (int64_t)K;
    const int64_t s12_src = (int64_t)K * ne11;
    const int64_t s13_src = (int64_t)K * ne11 * ne12;

        quantize_mmq_q8_1_hip(
            X_f32, ids_src1.get(), (void *)src1_q8_1.get(),
            type, K, s11_src, s12_src, s13_src,
            ne10_padded, ne_get_rows, 1, 1,
            stream);

    err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "%s: MMQ activation quantize failed: %s\n",
                tag, hipGetErrorString(err));
        return -3;
    }

    const int64_t s1            = (int64_t)M;

    const int64_t s12_mmq = ne11 * ne10_padded * y_block_size /
                            (y_values_per_block * sizeof(int));
    const int64_t s13_mmq = ne12 * s12_mmq;

    const bool use_stream_k = false;

    mmq_args args = {
        (const char *)W,
        type,
        (const int *)src1_q8_1.get(),
        ids_dst.get(),
        expert_bounds.get(),
        out_f32,
        ne00,
        (int64_t)M,
        ne_get_rows,
        s01,
        ne_get_rows,
        s1,
        (int64_t)n_experts,
        (int64_t)n_experts,
        s02,
        s12_mmq,
        (int64_t)0,
        1,
        1,
        0,
        s13_mmq,
        0,
        use_stream_k,
        W_b ? n_tokens : ne_get_rows,
        nullptr,
        0,
    };

    args.ncols_grid_max =
        g_routed_max_expert_rows > 0 &&
        (int64_t)g_routed_max_expert_rows < ne_get_rows
            ? (int64_t)g_routed_max_expert_rows
            : 0;
    args.mmq_x_request = g_routed_tile_cols;

    mul_mat_q_case<type>(*ctx, args, stream);
    if (W_b) {
        args.x = static_cast<const char *>(W_b);
        args.dst = out_b;
        mul_mat_q_case<type>(*ctx, args, stream);
    }

    err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "%s: mul_mat_q_case (moe) launch failed: %s\n", tag, hipGetErrorString(err));
        return -4;
    }

    return 0;
}

static int moe_vector_projection(int weight_type, const void* W,
                                 const float* X_f32, const int32_t* ids,
                                 float* out_f32, int M, int K, int n_tokens,
                                 int n_experts, int n_expert_used,
                                 hipStream_t stream, const void* W_b,
                                 float* out_b, bool gated,
                                 const void* X_q8 = nullptr,
                                 int32_t* routes = nullptr) {
  constexpr const char* tag = "qwen4exp_mmq_moe_vec";
  const auto type = static_cast<ggml_type>(weight_type);
  if (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K &&
      type != GGML_TYPE_NVFP4 && type != GGML_TYPE_Q5_1 && type != GGML_TYPE_Q6_K &&
      type != GGML_TYPE_Q8_0) {
    fprintf(stderr, "%s: unsupported weight type %d\n", tag, weight_type);
    return -1;
  }

  if (!W || !(X_f32 || X_q8) || !ids || !out_f32 ||
      (gated ? !W_b : bool(W_b) != bool(out_b))) {
    fprintf(stderr, "%s: null pointer\n", tag);
    return -1;
  }
  if (M <= 0 || K <= 0 || n_tokens <= 0 || n_experts <= 0 ||
      n_expert_used <= 0) {
    fprintf(stderr, "%s: bad shape M=%d K=%d ntok=%d nexp=%d nused=%d\n", tag,
            M, K, n_tokens, n_experts, n_expert_used);
    return -1;
  }
  if (K % ggml_blck_size(type) != 0) {
    fprintf(stderr, "%s: K=%d is not a whole weight block\n", tag, K);
    return -1;
  }
  if (n_expert_used > n_experts) {
    fprintf(stderr, "%s: n_expert_used=%d > n_experts=%d\n", tag, n_expert_used,
            n_experts);
    return -1;
  }
  const int max_gated_rows =
      type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? MMVQ_MAX_ROUTED_BATCH
      : type == GGML_TYPE_Q8_0                         ? MMVQ_MAX_Q8_0_GATED_BATCH
                                                       : MMVQ_MAX_BATCH_SIZE;
  // Over MMVQ_MAX_BATCH_SIZE rows Q8_0 keeps the grouped launch's groups.
  const bool split_groups = n_tokens > MMVQ_MAX_BATCH_SIZE &&
                            type != GGML_TYPE_Q8_0;
  if (gated && (n_tokens > max_gated_rows || n_expert_used > 32 ||
                (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K &&
                 type != GGML_TYPE_Q6_K && type != GGML_TYPE_Q8_0))) {
    fprintf(stderr,
            "%s: gated vector exceeds its format's row or expert limit\n",
            tag);
    return -1;
  }

  const int dev = ggml_hip_get_device();
  ggml_backend_hip_context* ctx = get_ctx_for_device(dev);
  if (!ctx) {
    fprintf(stderr, "%s: failed to get HIP context for device %d\n", tag, dev);
    return -1;
  }

  const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
  const size_t nbytes_q8_1 =
      (size_t)n_tokens * ne10_padded * sizeof(block_q8_1) / QK8_1;
  // The down projection's slot rows are quantized in expert order, so the
  // slots that share an expert read its weights in the same block.
  const bool by_expert =
      !gated && !W_b && !X_q8 &&
      (type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q8_0 ||
       type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) &&
      qwen4exp_mmq_moe_down_view(K) && n_expert_used == 1 && n_tokens > 1;
  // Over MMVQ_MAX_BATCH_SIZE tokens, gate/up keeps two counters (multi- and
  // single-token expert groups) and room for every slot in each list.
  const size_t group_bytes =
      routes ? 0
      : by_expert ? (3 * size_t(n_tokens) + 1) * sizeof(int32_t)
      : gated && n_tokens > 1
          ? (split_groups
                 ? 2 * sizeof(int32_t) + 2 * size_t(n_tokens) * n_expert_used *
                                             sizeof(MoeBatchGroup)
                 : size_t(mmvq_moe_group_ints(n_tokens, n_expert_used)) *
                       sizeof(int32_t))
          : 0;
  // A caller-quantized input (the same rows quantize_row_q8_1 writes) only
  // needs the pool for the gated route's expert groups.
  const size_t input_bytes = X_q8 ? 0 : nbytes_q8_1;
  ggml_hip_pool_alloc<char> src1_q8_1_pool;
  char* src1_q8_1_ptr = nullptr;
  if (input_bytes + group_bytes > 0) {
    src1_q8_1_pool.alloc(qwen4exp_pool_for_stream(ctx->device, stream), input_bytes + group_bytes);
    src1_q8_1_ptr = src1_q8_1_pool.get();
  }
  hipError_t err = hipSuccess;
  // A caller's routes (RouterBatch): the gate/up groups, or the down
  // projection's slot order and runs, already written from the ids.
  int32_t* const sorted_ids =
      by_expert ? (routes ? routes
                          : reinterpret_cast<int32_t*>(src1_q8_1_ptr +
                                                       input_bytes))
                : nullptr;
  int32_t* const slot_of_rank = by_expert ? sorted_ids + n_tokens : nullptr;
  int32_t* const down_runs = by_expert ? slot_of_rank + n_tokens : nullptr;
  // Both K-quant down kernels use the same slot order and run boundaries.
  // Leave caller-provided routes and forced benchmark paths untouched.
  const bool fuse_runs =
      by_expert && !routes &&
      (type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) && K == 512 &&
      M == 2048 && n_tokens >= 16 && n_tokens <= 64 && g_moe_down_route == -1 &&
      ggml_hip_info().devices[dev].cc == GGML_HIP_CC_OFFSET_AMD + 0x1151 &&
      ggml_hip_info().devices[dev].warp_size == 32;
  if (by_expert) {
    quantize_row_q8_1_by_expert_hip(X_f32, ids, (void*)src1_q8_1_ptr,
                                    sorted_ids, slot_of_rank, K, K,
                                    ne10_padded, n_tokens, stream,
                                    fuse_runs ? down_runs : nullptr);
    err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr, "%s: quantize_row_q8_1_by_expert_hip failed: %s\n", tag,
              hipGetErrorString(err));
      return -2;
    }
  } else if (!X_q8) {
    quantize_row_q8_1_hip(X_f32, nullptr, (void*)src1_q8_1_ptr, type, K,
                          (int64_t)K, (int64_t)K, (int64_t)K * n_tokens,
                          ne10_padded, 1, n_tokens, 1, stream);

    err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr, "%s: quantize_row_q8_1_hip failed: %s\n", tag,
              hipGetErrorString(err));
      return -2;
    }
  }
  const auto* input = reinterpret_cast<const block_q8_1*>(
      X_q8 ? X_q8 : static_cast<const void*>(src1_q8_1_ptr));
  int32_t* groups =
      routes ? routes
             : reinterpret_cast<int32_t*>(src1_q8_1_ptr + input_bytes);

  const int input_stride = ne10_padded / QK8_1;
  if (gated) {
    if (split_groups && !routes &&
        hipMemsetAsync(groups, 0, 2 * sizeof(int32_t), stream) != hipSuccess)
      return -2;
    mul_mat_vec_moe_gated(W, W_b, type, input, ids, groups, out_f32, K, M,
                          n_tokens, n_expert_used, input_stride, stream, {},
                          routes != nullptr);
    err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr, "%s: gated vector launch failed: %s\n", tag,
              hipGetErrorString(err));
      return -3;
    }
    return 0;
  }
  // Gate and up share one Q8 input. Each projection covers every slot in
  // one grid; the kernel retains the per-format number of waves per block.
  if (by_expert &&
      mul_mat_vec_moe_down_runs_dispatch(W, type, input, sorted_ids,
                                         slot_of_rank, down_runs, out_f32, K,
                                         M, n_tokens, input_stride, stream,
                                         routes != nullptr || fuse_runs)) {
    err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr, "%s: down run launch failed: %s\n", tag,
              hipGetErrorString(err));
      return -3;
    }
    return 0;
  }
  for (int projection = 0; projection < (W_b ? 2 : 1); ++projection) {
    const void* weights = projection == 0 ? W : W_b;
    float* output = projection == 0 ? out_f32 : out_b;
    mul_mat_vec_moe_dispatch(weights, type, input,
                             by_expert ? sorted_ids : ids, output, K, M,
                             n_tokens, n_expert_used, input_stride, stream,
                             slot_of_rank);

    err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr, "%s: mul_mat_vec_moe_dispatch launch failed: %s\n", tag,
              hipGetErrorString(err));
      return -3;
    }
  }

  return 0;
}

extern "C" int qwen4exp_mmq_moe_vec(int weight_type, const void* W,
                               const float* X_f32, const int32_t* ids,
                               float* out_f32, int M, int K, int n_tokens,
                               int n_experts, int n_expert_used,
                               hipStream_t stream, const void* W_b,
                               float* out_b) {
  return moe_vector_projection(weight_type, W, X_f32, ids, out_f32, M, K,
                               n_tokens, n_experts, n_expert_used, stream, W_b,
                               out_b, false);
}

extern "C" int qwen4exp_mmq_moe_down_vec_route(
    int weight_type, const void* W, const float* X_f32, const int32_t* ids,
    float* out_f32, int M, int K, int n_tokens, int n_experts, int route,
    hipStream_t stream) {
  const int saved = g_moe_down_route;
  g_moe_down_route = route;
  const int rc = moe_vector_projection(weight_type, W, X_f32, ids, out_f32, M,
                                       K, n_tokens, n_experts, 1, stream,
                                       nullptr, nullptr, false);
  g_moe_down_route = saved;
  return rc;
}

extern "C" int qwen4exp_mmq_q4_K_dense_vec_preq(const void* W, const void* X_q8,
                                           float* out_f32, int M, int N, int K,
                                           hipStream_t stream) {
  if (!W || !X_q8 || !out_f32 || M <= 0 || N <= 0 || N > 8 || K <= 0 ||
      K % QK_K != 0) {
    fprintf(stderr,
            "qwen4exp_mmq_q4_K_dense_vec_preq: bad arguments M=%d N=%d K=%d\n", M,
            N, K);
    return -1;
  }
  const int input_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  mul_mat_vec_q4k_dense_dispatch(W, static_cast<const block_q8_1*>(X_q8),
                                 out_f32, K, M, N, input_stride, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qwen4exp_mmq_q6_K_dense_vec_preq(const void* W, const void* X_q8,
                                           float* out_f32, int M, int N, int K,
                                           hipStream_t stream) {
  if (!W || !X_q8 || !out_f32 || M <= 0 || N <= 0 || N > 8 || K <= 0 ||
      K % QK_K != 0) {
    fprintf(stderr,
            "qwen4exp_mmq_q6_K_dense_vec_preq: bad arguments M=%d N=%d K=%d\n", M,
            N, K);
    return -1;
  }
  const int input_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  mul_mat_vec_q6k_dense_dispatch(W, static_cast<const block_q8_1*>(X_q8),
                                 out_f32, K, M, N, input_stride, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qwen4exp_mmq_q6_K_head_rows(void) { return kQ6KHeadWmmaTokens; }

extern "C" int qwen4exp_mmq_q6_K_head_wmma_preq(const void* W, const void* X_q8,
                                              float* out_f32, int M, int N,
                                              int K, hipStream_t stream) {
  if (!W || !X_q8 || !out_f32 || M <= 0 || N <= 0 ||
      N > kQ6KHeadWmmaTokens || K <= 0 || K % QK_K != 0) {
    fprintf(stderr,
            "qwen4exp_mmq_q6_K_head_wmma_preq: bad arguments M=%d N=%d K=%d\n",
            M, N, K);
    return -1;
  }
  const int input_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  mul_mat_q6k_head_wmma_dispatch(W, static_cast<const block_q8_1*>(X_q8),
                                 out_f32, K, M, N, input_stride, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qwen4exp_mmq_q4_K_sketch_vec_preq(
    const void* codes, const void* scales, const float* row_scales,
    const void* W, const void* X_q8, float* out_f32, uint32_t* counters, int M,
    int K, float margin, hipStream_t stream) {
  if (!codes || !scales || !row_scales || !W || !X_q8 || !out_f32 ||
      !counters || M <= 0 || K <= 0 || K % QK_K != 0 || K > 3072) {
    fprintf(stderr, "qwen4exp_mmq_q4_K_sketch_vec_preq: bad arguments M=%d K=%d\n",
            M, K);
    return -1;
  }
  mul_mat_vec_q4k_sketch_dispatch(codes, scales, row_scales, W,
                                  static_cast<const block_q8_1*>(X_q8), out_f32,
                                  counters, K, M, margin, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qwen4exp_mmq_q4_K_sketch_rows_preq(
    const void* codes, const void* scales, const float* row_scales,
    const void* W, const void* X_q8, float* out_f32, uint32_t* counters, int M,
    int N, int K, int out_stride, float margin, hipStream_t stream) {
  if (!codes || !scales || !row_scales || !W || !X_q8 || !out_f32 ||
      !counters || M <= 0 || K <= 0 || K % QK_K != 0 || K > 3072 || N <= 0 ||
      N > kMmvqSketchMaxRows || out_stride < M) {
    fprintf(stderr,
            "qwen4exp_mmq_q4_K_sketch_rows_preq: bad arguments M=%d N=%d K=%d\n",
            M, N, K);
    return -1;
  }
  const int input_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  mul_mat_vec_q4k_sketch_rows_dispatch(
      codes, scales, row_scales, W, static_cast<const block_q8_1*>(X_q8),
      out_f32, counters, K, M, N, input_stride, out_stride, margin, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qwen4exp_mmq_q4_K_sketch_counters(void) {
  return 2 + kMmvqSketchMaxRows;
}

extern "C" int qwen4exp_mmq_moe_gated_vec(int weight_type, const void* gate,
                                     const void* up, const float* x,
                                     const int32_t* ids, float* out, int m,
                                     int k, int tokens, int experts,
                                     int experts_used, hipStream_t stream) {
  return moe_vector_projection(weight_type, gate, x, ids, out, m, k, tokens,
                               experts, experts_used, stream, up, nullptr,
                               true);
}

extern "C" int qwen4exp_mmq_moe_gated_vec_preq(int weight_type, const void* gate,
                                          const void* up, const void* x_q8,
                                          const int32_t* ids, float* out,
                                          int m, int k, int tokens, int experts,
                                          int experts_used,
                                          hipStream_t stream) {
  return moe_vector_projection(weight_type, gate, nullptr, ids, out, m, k,
                               tokens, experts, experts_used, stream, up,
                               nullptr, true, x_q8);
}

extern "C" int qwen4exp_mmq_moe_gated_vec_routed(
    int weight_type, const void* gate, const void* up, const float* x,
    const void* x_q8, const int32_t* ids, int32_t* groups, float* out, int m,
    int k, int tokens, int experts, int experts_used, hipStream_t stream) {
  const bool narrow = tokens >= 4 && tokens <= MMVQ_MAX_BATCH_SIZE &&
                      m == 512 && k == 2048 && experts_used == 8 &&
                      (weight_type == GGML_TYPE_Q4_K ||
                       weight_type == GGML_TYPE_Q5_K);
  if (narrow) {
    const auto& device = ggml_hip_info().devices[ggml_hip_get_device()];
    if (device.cc != GGML_HIP_CC_OFFSET_AMD + 0x1151 || device.warp_size != 32)
      return -1;
  }
  if (!groups || (tokens <= MMVQ_MAX_BATCH_SIZE && !narrow)) {
    fprintf(stderr, "qwen4exp_mmq_moe_gated_vec_routed: bad arguments\n");
    return -1;
  }
  return moe_vector_projection(weight_type, gate, x, ids, out, m, k, tokens,
                               experts, experts_used, stream, up, nullptr,
                               true, x_q8, groups);
}

extern "C" int qwen4exp_mmq_moe_down_vec_routed(
    int weight_type, const void* W, const float* x, const int32_t* ids,
    int32_t* order, float* out, int m, int k, int slots, int experts,
    hipStream_t stream) {
  if (!order || slots <= 1 || slots > kMoeDownMaxSlots) {
    fprintf(stderr, "qwen4exp_mmq_moe_down_vec_routed: bad arguments\n");
    return -1;
  }
  return moe_vector_projection(weight_type, W, x, ids, out, m, k, slots,
                               experts, 1, stream, nullptr, nullptr, false,
                               nullptr, order);
}

extern "C" int qwen4exp_mmq_moe_gated_down_vec(
    int gate_type, const void* gate, const void* up, const void* x_q8,
    const int32_t* ids, float* gate_out, int down_type, const void* down,
    float* down_out, int m, int k, int experts, int experts_used,
    uint32_t* counters, hipStream_t stream) {
  constexpr const char* tag = "qwen4exp_mmq_moe_gated_down_vec";
  const auto gtype = static_cast<ggml_type>(gate_type);
  const auto dtype = static_cast<ggml_type>(down_type);
  if (!gate || !up || !x_q8 || !ids || !gate_out || !down || !down_out ||
      !counters || m <= 0 || k <= 0 || experts_used <= 1 ||
      experts_used > 32 || experts_used > experts ||
      !qwen4exp_mmq_moe_down_view(m) || k % ggml_blck_size(gtype) != 0 ||
      m % ggml_blck_size(dtype) != 0 ||
      (gtype != GGML_TYPE_Q4_K && gtype != GGML_TYPE_Q5_K &&
       gtype != GGML_TYPE_Q6_K && gtype != GGML_TYPE_Q8_0) ||
      (dtype != GGML_TYPE_Q5_1 && dtype != GGML_TYPE_Q8_0 &&
       dtype != GGML_TYPE_Q5_K && dtype != GGML_TYPE_Q6_K)) {
    fprintf(stderr, "%s: unsupported arguments\n", tag);
    return -1;
  }
  const int dev = ggml_hip_get_device();
  ggml_backend_hip_context* ctx = get_ctx_for_device(dev);
  if (!ctx) {
    fprintf(stderr, "%s: failed to get HIP context for device %d\n", tag, dev);
    return -1;
  }
  // The down projection's slot rows in expert order (see
  // moe_vector_projection's by_expert route), written by the gated launch.
  const size_t q8_bytes =
      size_t(experts_used) * (m / QK8_1) * sizeof(block_q8_1);
  ggml_hip_pool_alloc<char> pool(qwen4exp_pool_for_stream(ctx->device, stream),
                                 q8_bytes + 2 * size_t(experts_used) *
                                                sizeof(int32_t));
  auto* y = reinterpret_cast<block_q8_1*>(pool.get());
  auto* sorted_ids = reinterpret_cast<int32_t*>(pool.get() + q8_bytes);
  int32_t* slot_of_rank = sorted_ids + experts_used;
  MoeDownQ8 down_q8;
  down_q8.y = y;
  down_q8.sorted_ids = sorted_ids;
  down_q8.slot_of_rank = slot_of_rank;
  down_q8.counters = counters;
  down_q8.y_stride = m / QK8_1;
  const int input_stride = GGML_PAD(k, MATRIX_ROW_PADDING) / QK8_1;
  mul_mat_vec_moe_gated(gate, up, gtype, static_cast<const block_q8_1*>(x_q8),
                        ids, nullptr, gate_out, k, m, 1, experts_used,
                        input_stride, stream, down_q8);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "%s: gated launch failed: %s\n", tag,
            hipGetErrorString(err));
    return -3;
  }
  mul_mat_vec_moe_dispatch(down, dtype, y, sorted_ids, down_out, m, k,
                           experts_used, 1, down_q8.y_stride, stream,
                           slot_of_rank);
  err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "%s: down launch failed: %s\n", tag,
            hipGetErrorString(err));
    return -3;
  }
  return 0;
}

extern "C" int qwen4exp_mmq_q8_0_moe_raw(const void* W, const float* X,
                                    const int32_t* ids, float* out, int M,
                                    int K, int n_tokens, int n_experts,
                                    int n_expert_used, hipStream_t stream) {
  return qwen4exp_mmq_moe_impl<GGML_TYPE_Q8_0>(
      "qwen4exp_mmq_q8_0_moe_raw", W, X, ids, out, M, K, n_tokens, n_experts,
      n_expert_used, stream, nullptr, nullptr);
}

extern "C" int qwen4exp_mmq_q4_K_moe_raw(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        hipStream_t stream) {
    return qwen4exp_mmq_moe_impl<GGML_TYPE_Q4_K>("qwen4exp_mmq_q4_K_moe_raw", W, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream,
                                            nullptr, nullptr);
}

extern "C" int qwen4exp_mmq_nvfp4_moe_raw(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        hipStream_t stream) {
    return qwen4exp_mmq_moe_impl<GGML_TYPE_NVFP4>("qwen4exp_mmq_nvfp4_moe_raw", W, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream,
                                            nullptr, nullptr);
}

extern "C" int qwen4exp_mmq_q5_1_moe_raw(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        hipStream_t stream) {
    return qwen4exp_mmq_moe_impl<GGML_TYPE_Q5_1>("qwen4exp_mmq_q5_1_moe_raw", W, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream,
                                            nullptr, nullptr);
}

extern "C" int qwen4exp_mmq_q5_K_moe_raw(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        hipStream_t stream) {
    return qwen4exp_mmq_moe_impl<GGML_TYPE_Q5_K>("qwen4exp_mmq_q5_K_moe_raw", W, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream,
                                            nullptr, nullptr);
}

extern "C" int qwen4exp_mmq_q6_K_moe_raw(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        hipStream_t stream) {
    return qwen4exp_mmq_moe_impl<GGML_TYPE_Q6_K>("qwen4exp_mmq_q6_K_moe_raw", W, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream,
                                            nullptr, nullptr);
}

extern "C" int qwen4exp_mmq_q4_K_moe_pair_unique(
    const void * W_a, const void * W_b, const float * X, const int32_t * ids,
    float * out_a, float * out_b, int M, int K, int n_tokens, int n_experts,
    int n_expert_used, hipStream_t stream) {
    if (!W_b || !out_b) return -1;
    return qwen4exp_mmq_moe_impl<GGML_TYPE_Q4_K>("qwen4exp_mmq_q4_K_moe_pair_unique",
        W_a, X, ids, out_a, M, K, n_tokens, n_experts, n_expert_used, stream,
        W_b, out_b);
}

extern "C" size_t qwen4exp_mmq_q8_1_bytes(int N, int K) {
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    return (size_t)N * ne10_padded * sizeof(block_q8_1) / QK8_1;
}

extern "C" int qwen4exp_mmq_quantize_q8_1(
        const float * X_f32, void * X_q8, int N, int K, hipStream_t stream) {
    if (!X_f32 || !X_q8 || N <= 0 || K <= 0 || K % 32 != 0) {
        fprintf(stderr, "qwen4exp_mmq_quantize_q8_1: bad arguments N=%d K=%d\n", N, K);
        return -1;
    }
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    quantize_row_q8_1_hip(
        X_f32, nullptr, X_q8, GGML_TYPE_Q8_0, K,
        (int64_t)K, (int64_t)K * N, (int64_t)K * N,
        ne10_padded, N, 1, 1, stream);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

// The HC down projections ([rank, 4 x hidden]: Flash-Next's 320 x 10240,
// Qwen4-35B-A3B's 256 x 8192) have too few waves to hide their long K loads.
// Fetch two iterations together, retaining the MMVQ sum order.
template<int tokens, int rows, int cols, bool grouped = false>
__launch_bounds__(32) __global__ static void qwen4exp_q8_hc_down_kernel(
        const block_q8_0* __restrict__ weights,
        const block_q8_1* __restrict__ input, float* __restrict__ output) {
    constexpr int blocks = cols / QK8_0;
    constexpr int prefetch = 2;
    static_assert(blocks % (8 * prefetch) == 0, "whole prefetch groups");
    if constexpr (grouped) {
        input += size_t(blockIdx.y) * tokens * blocks;
        output += size_t(blockIdx.y) * tokens * rows;
    }
    const int lane = threadIdx.x;
    const int part = (lane & 3) * 2;
    float sum[tokens] = {};
    for (int first = lane / 4; first < blocks; first += 8 * prefetch) {
        int v[prefetch][2], u[prefetch][tokens][2];
        half dw[prefetch], dx[prefetch][tokens];
#pragma unroll
        for (int j = 0; j < prefetch; ++j) {
            const int kb = first + 8 * j;
            const auto& w = weights[blockIdx.x * blocks + kb];
            dw[j] = w.d;
#pragma unroll
            for (int i = 0; i < 2; ++i)
                v[j][i] = get_int_b2(w.qs, part + i);
#pragma unroll
            for (int t = 0; t < tokens; ++t) {
                const auto& x = input[t * blocks + kb];
                dx[j][t] = __low2half(x.ds);
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    u[j][t][i] = get_int_b4(x.qs, part + i);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < prefetch; ++j) {
#pragma unroll
            for (int t = 0; t < tokens; ++t) {
                int dot = ggml_hip_dp4a(v[j][0], u[j][t][0], 0);
                dot = ggml_hip_dp4a(v[j][1], u[j][t][1], dot);
                if constexpr (tokens == 1) {
                    const float scale =
                        __fmul_rn(__half2float(dw[j]), __half2float(dx[j][t]));
                    const float product = __fmul_rn(scale, static_cast<float>(dot));
                    sum[t] = __fadd_rn(sum[t], product);
                } else {
                    // Preserve the batched MMVQ weight-dot rounding and
                    // input-scale FMA; reassociating the scales changes logits.
                    const float product =
                        __fmul_rn(__half2float(dw[j]), static_cast<float>(dot));
                    sum[t] = __fmaf_rn(__half2float(dx[j][t]), product, sum[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
        sum[t] = warp_reduce_sum<32>(sum[t]);
        if (lane == 0) output[t * rows + blockIdx.x] = sum[t];
    }
}

// The HC down shapes with the dedicated kernel: [rank, 4 x hidden].
static bool is_hc_down(int M, int K) {
    return (M == 320 && K == 10240) || (M == 256 && K == 8192);
}

template<int rows, int cols, int tokens = 1>
static int prepare_hc_down() {
    hipFuncAttributes attributes{};
    if (hipFuncGetAttributes(
            &attributes,
            reinterpret_cast<const void*>(
                qwen4exp_q8_hc_down_kernel<tokens, rows, cols, false>)) != hipSuccess)
        return -2;
    if constexpr (tokens < MMVQ_MAX_BATCH_SIZE)
        return prepare_hc_down<rows, cols, tokens + 1>();
    return 0;
}

static int prepare_decode_kernels() {
    // Resolving the first scalar HC function can leave a ~30 ms GPU idle
    // gap after prefill. Load the AR/MTP functions before serving, without
    // trial launches, temporary activations, or changes to session state.
    auto status = prepare_hc_down<320, 10240>();
    if (status == 0)
        status = prepare_hc_down<256, 8192>();
    return status == 0 ? prepare_q8_decode() : status;
}

template<int rows, int cols, int tokens = 1>
static void launch_q8_hc_down(const void* weights, const void* input,
                              float* output, int n, hipStream_t stream) {
    if (n == tokens) {
        qwen4exp_q8_hc_down_kernel<tokens, rows, cols><<<rows, 32, 0, stream>>>(
            static_cast<const block_q8_0*>(weights),
            static_cast<const block_q8_1*>(input), output);
    } else if constexpr (tokens < MMVQ_MAX_BATCH_SIZE) {
        launch_q8_hc_down<rows, cols, tokens + 1>(weights, input, output, n,
                                                  stream);
    }
}

template<int rows, int cols>
static void launch_q8_hc_down_grouped(const void* weights, const void* input,
                                      float* output, int n, hipStream_t stream) {
    qwen4exp_q8_hc_down_kernel<8, rows, cols, true><<<dim3(rows, n / 8), 32, 0, stream>>>(
        static_cast<const block_q8_0*>(weights),
        static_cast<const block_q8_1*>(input), output);
}

extern "C" int qwen4exp_mmq_q8_0_dense_vec_preq(const void* W, const void* W_gate,
                                           const void* X_q8, float* out_f32,
                                           int M, int N, int K,
                                           hipStream_t stream) {
  // Ungated projections of at least 256 rows take the integer matrix tiles,
  // which keep the vector kernel's per-row arithmetic at every batch width.
  const bool matrix_shape = !W_gate && M >= 256 && K % 32 == 0;
  const bool wide_matrix = matrix_shape && N <= 48;
  const bool grouped_matrix = matrix_shape && N > 48 && N % 32 == 0;
  if (!W || !X_q8 || !out_f32 || M <= 0 || N <= 0 || K <= 0 || K % 32 != 0 ||
      (N > 32 && !wide_matrix && !grouped_matrix &&
       (!is_hc_down(M, K) || N % 8 != 0)) ||
      (N > 32 && W_gate)) {
    fprintf(stderr,
            "qwen4exp_mmq_q8_0_dense_vec_preq: bad arguments M=%d N=%d K=%d\n", M, N,
            K);
    return -1;
  }
  if (N <= MMVQ_MAX_BATCH_SIZE && is_hc_down(M, K) && W_gate == nullptr) {
    if (M == 320)
      launch_q8_hc_down<320, 10240>(W, X_q8, out_f32, N, stream);
    else
      launch_q8_hc_down<256, 8192>(W, X_q8, out_f32, N, stream);
    return hipGetLastError() == hipSuccess ? 0 : -3;
  }
  if (N > 48 && N % 8 == 0 && is_hc_down(M, K)) {
    if (M == 320)
      launch_q8_hc_down_grouped<320, 10240>(W, X_q8, out_f32, N, stream);
    else
      launch_q8_hc_down_grouped<256, 8192>(W, X_q8, out_f32, N, stream);
    return hipGetLastError() == hipSuccess ? 0 : -3;
  }
  const int input_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  mul_mat_vec_q8_dispatch(W, W_gate, static_cast<const block_q8_1*>(X_q8),
                          out_f32, K, M, N, input_stride, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}
template void mul_mat_q_case<GGML_TYPE_Q8_0>(
    ggml_backend_hip_context&, const mmq_args&, hipStream_t);
template void mul_mat_q_case<GGML_TYPE_Q4_K>(
    ggml_backend_hip_context&, const mmq_args&, hipStream_t);
template void mul_mat_q_case<GGML_TYPE_NVFP4>(
    ggml_backend_hip_context&, const mmq_args&, hipStream_t);

template void mul_mat_q_case<GGML_TYPE_Q5_1>(
    ggml_backend_hip_context&, const mmq_args&, hipStream_t);
template void mul_mat_q_case<GGML_TYPE_Q5_K>(
    ggml_backend_hip_context&, const mmq_args&, hipStream_t);
template void mul_mat_q_case<GGML_TYPE_Q6_K>(
    ggml_backend_hip_context&, const mmq_args&, hipStream_t);
} // namespace qwen4exp_mmq
