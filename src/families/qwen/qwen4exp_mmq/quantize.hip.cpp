#include "qwen4exp_mmq_prelude.h"
namespace qwen4exp_mmq {
#include "quantize.hpp"
#include "moe_route.hpp"
#include <cstdint>

__launch_bounds__(HIP_QUANTIZE_BLOCK_SIZE, 1)
static __global__ void quantize_q8_1(
        const float * __restrict__ x, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const uint32_t ne1, const uint3 ne2) {
    const int64_t i0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i3 = fastdiv(blockIdx.z, ne2);
    const int64_t i2 = blockIdx.z - i3*ne2.z;
    const int64_t i1 = blockIdx.y;

    const int64_t & i00 = i0;
    const int64_t & i01 = i1;
    const int64_t & i02 = i2;
    const int64_t & i03 = i3;

    const int64_t i_cont = ((i3*ne2.z + i2) * ne1 + i1) * ne0 + i0;

    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib  = i_cont / QK8_1; // block index
    const int64_t iqs = i_cont % QK8_1; // quant index

    const float xi = i0 < ne00 ? x[i03*s03 + i02*s02 + i01*s01 + i00] : 0.0f;
    float amax = fabsf(xi);

    amax = warp_reduce_max<QK8_1>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    // block_q8_1's sum is d*sum(qs), the sum of the values the dot products
    // consume, as ggml's CPU quantize_row_q8_1 stores it. The sum of the
    // unquantized x would leave the Q4_1/Q5_1 min term and the Q4_K/Q5_K MMQ
    // mins with m*sum(x - d*q), a rounding bias shared by every output row.
    const int sumq = warp_reduce_sum<QK8_1>((int) q);

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    y[ib].ds = make_half2(d, d*sumq);
}

// One extra block builds the runs directly from the router IDs. It must not
// read another block's results: it owns both order arrays, while the other
// blocks compute their own destination ranks and write only the Q8 rows.
static __device__ void quantize_down_runs(
        const int32_t * ids, int32_t * sorted_ids, int32_t * slot_of_rank,
        int32_t * runs, unsigned slots) {
    constexpr unsigned max_slots = 64;
    static_assert(HIP_QUANTIZE_BLOCK_SIZE == 4 * max_slots);
    __shared__ int32_t raw[max_slots];
    __shared__ int32_t lengths[max_slots];
    __shared__ int wave_counts[2];
    const unsigned t = threadIdx.x;
    const unsigned slot = t / 4;
    if (t < slots)
        raw[t] = ids[t];
    __syncthreads();

    // Four lanes per slot. Each byte counts at most 64 items, so these
    // additions reduce rank, offset within the expert and size without carry.
    const int32_t id = slot < slots ? raw[slot] : 0;
    unsigned counts = 0;
    for (unsigned j = t % 4; j < slots; j += 4) {
        const bool same = raw[j] == id;
        const bool prior = same && j < slot;
        counts += (raw[j] < id || prior) + (unsigned(prior) << 8) +
                  (unsigned(same) << 16);
    }
    counts += __shfl_xor(counts, 1);
    counts += __shfl_xor(counts, 2);
    if (t % 4 == 0 && slot < slots) {
        const unsigned rank = counts & 255;
        const unsigned prior = (counts >> 8) & 255;
        const unsigned size = counts >> 16;
        sorted_ids[rank] = id;
        slot_of_rank[rank] = slot;
        lengths[rank] = prior % kMoeDownRun ? 0 : min(unsigned(kMoeDownRun), size - prior);
    }
    __syncthreads();

    // Compact the leaders in rank order, including runs crossing wave 32.
    const unsigned lane = t % 32;
    const int length = t < slots ? lengths[t] : 0;
    const uint32_t leaders = static_cast<uint32_t>(__ballot(length != 0));
    if (t < max_slots && lane == 0)
        wave_counts[t / 32] = __popc(leaders);
    __syncthreads();
    if (t == 0)
        runs[0] = wave_counts[0] + wave_counts[1];
    if (length != 0) {
        const int before = __popc(leaders & ((1u << lane) - 1));
        runs[1 + before + (t >= 32 ? wave_counts[0] : 0)] = t | (length << 16);
    }
}

// quantize_q8_1 for one-expert slot rows (the decode down projection's
// view). Slot i1 is written at its rank among the slots ordered by expert
// and then slot, so slots that share an expert are adjacent; the first
// column block also records each rank's expert and source slot. Every row
// keeps quantize_q8_1's values; only its position changes.
template<bool build_runs>
__launch_bounds__(HIP_QUANTIZE_BLOCK_SIZE, 1)
static __global__ void quantize_q8_1_by_expert(
        const float * __restrict__ x, const int32_t * __restrict__ ids,
        void * __restrict__ vy, int32_t * __restrict__ sorted_ids,
        int32_t * __restrict__ slot_of_rank, const int64_t ne00,
        const int64_t s01, const int64_t ne0, const int slots,
        int32_t * __restrict__ runs) {
    if (build_runs && blockIdx.y == 0) {
        quantize_down_runs(ids, sorted_ids, slot_of_rank, runs, slots);
        return;
    }
    const int i1 = blockIdx.y - build_runs;
    const int lane = threadIdx.x % 32;
    const int32_t expert = ids[i1];
    int rank = 0;
    for (int base = 0; base < slots; base += 32) {
        const int j = base + lane;
        const int32_t other = j < slots ? ids[j] : 0;
        rank += __popc(static_cast<uint32_t>(__ballot(
            j < slots && (other < expert || (other == expert && j < i1)))));
    }

    if (!build_runs && blockIdx.x == 0 && threadIdx.x == 0) {
        sorted_ids[rank] = expert;
        slot_of_rank[rank] = i1;
    }

    block_q8_1 * y = (block_q8_1 *) vy;
    for (int64_t i0 = (int64_t)blockDim.x * blockIdx.x + threadIdx.x; i0 < ne0;
         i0 += (int64_t)blockDim.x * gridDim.x) {
        const int64_t i_cont = (int64_t)rank * ne0 + i0;
        const int64_t ib  = i_cont / QK8_1; // block index
        const int64_t iqs = i_cont % QK8_1; // quant index

        const float xi = i0 < ne00 ? x[i1*s01 + i0] : 0.0f;
        float amax = fabsf(xi);

        amax = warp_reduce_max<QK8_1>(amax);

        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

        // block_q8_1's sum is d*sum(qs), the sum of the values the dot products
        // consume, as ggml's CPU quantize_row_q8_1 stores it. The sum of the
        // unquantized x would leave the Q4_1/Q5_1 min term and the Q4_K/Q5_K MMQ
        // mins with m*sum(x - d*q), a rounding bias shared by every output row.
        const int sumq = warp_reduce_sum<QK8_1>((int) q);

        y[ib].qs[iqs] = q;

        if (iqs == 0) {
            y[ib].ds = make_half2(d, d*sumq);
        }
    }
}

// kRows: a row's blocks lie together instead of one block of every row.
template <mmq_q8_1_ds_layout ds_layout, bool kRows = false>
static __global__ void quantize_mmq_q8_1(
        const float * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i1 = blockIdx.x;
    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;

    const int64_t i00 = i0;
    const int64_t i01 = ids ? ids[i1] : i1;
    const int64_t i02 = i2;
    const int64_t i03 = i3;

    const float4 * x4 = (const float4 *) x;

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t ib0 = blockIdx.z*((int64_t)gridDim.x*gridDim.y*blockDim.x/QK8_1); // first block of channel
    const int64_t ib  = kRows ? blockIdx.x*(ne0 / (4*QK8_1)) + i0 / (4*QK8_1)
                              : ib0 + (i0 / (4*QK8_1))*ne1 + blockIdx.x;            // block index in channel
    const int64_t iqs = i0 % (4*QK8_1);                                             // quant index in block

    // Load 4 floats per thread and calculate max. abs. value between them:
    const float4 xi = i0 < ne00 ? x4[(i03*s03 + i02*s02 + i01*s01 + i00)/4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // Exchange max. abs. value between vals_per_scale/4 threads.
#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, offset, WARP_SIZE));
    }

    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = 1.0f / d_inv;

    float sum;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        // d*sum(q) of the quantized values, as in quantize_q8_1.
        int sumq = q.x + q.y + q.z + q.w;

        // Calculate sums across vals_per_sum/4 threads.
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            sumq += __shfl_xor(sumq, offset, WARP_SIZE);
        }
        sum = d*sumq;
    }

    // Write back 4 int8 values as a single 32 bit value for better memory bandwidth:
    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs/4] = q;

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 != 0 || iqs >= 96) {
            return;
        }

        y[ib].d2s6[2 + iqs/16] = sum;

        if (iqs % 64 != 0) {
            return;
        }

        y[ib].d2s6[iqs/64] = d;

        return;
    }

    if (iqs % 32 != 0) {
        return;
    }

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
        y[ib].ds4[iqs/32] = make_half2(d, sum);
    } else {
        y[ib].d4[iqs/32]  = d;
    }
}

void quantize_row_q8_1_hip(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, hipStream_t stream) {
    GGML_ASSERT(!ids);
    GGML_ASSERT(ne0 % QK8_1 == 0);

    const uint3 ne2_fastdiv = init_fastdiv_values(ne2);

    const int64_t block_num_x = (ne0 + HIP_QUANTIZE_BLOCK_SIZE - 1) / HIP_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(block_num_x, ne1, ne2*ne3);
    const dim3 block_size(HIP_QUANTIZE_BLOCK_SIZE, 1, 1);
    quantize_q8_1<<<num_blocks, block_size, 0, stream>>>(x, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
    GGML_UNUSED(type_src0);
}

void quantize_row_q8_1_by_expert_hip(
        const float * x, const int32_t * ids, void * vy, int32_t * sorted_ids,
        int32_t * slot_of_rank, const int64_t ne00, const int64_t s01,
        const int64_t ne0, const int slots, hipStream_t stream, int32_t * runs) {
    GGML_ASSERT(ne0 % QK8_1 == 0 && slots > 0);
    if (runs) {
        GGML_ASSERT(ne00 == 512 && s01 == 512 && ne0 == 512 && slots >= 16 && slots <= 64);
        quantize_q8_1_by_expert<true><<<dim3(1, slots + 1), HIP_QUANTIZE_BLOCK_SIZE, 0, stream>>>(
            x, ids, vy, sorted_ids, slot_of_rank, 512, 512, 512, slots, runs);
        return;
    }
    const int64_t block_num_x = ne0 <= 1024 ? 1 : (ne0 + HIP_QUANTIZE_BLOCK_SIZE - 1) / HIP_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(block_num_x, slots, 1);
    const dim3 block_size(HIP_QUANTIZE_BLOCK_SIZE, 1, 1);
    quantize_q8_1_by_expert<false><<<num_blocks, block_size, 0, stream>>>(
        x, ids, vy, sorted_ids, slot_of_rank, ne00, s01, ne0, slots, nullptr);
}

void quantize_mmq_q8_1_hip(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, hipStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % (4*QK8_1) == 0);

    // ne1 tends to assume the highest values, therefore use it as the "x" dimension of the HIP grid:
    const int64_t block_num_y = (ne0 + 4*HIP_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*HIP_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(HIP_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

void quantize_mmq_q8_1_rows_hip(const float * x, void * vy, const int64_t ne0, const int64_t ne1, hipStream_t stream) {
    GGML_ASSERT(ne0 % (4*QK8_1) == 0);
    const int64_t block_num_y = (ne0 + 4*HIP_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*HIP_QUANTIZE_BLOCK_SIZE_MMQ);
    quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4, true>
        <<<dim3(ne1, block_num_y, 1), dim3(HIP_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1), 0, stream>>>(
            x, nullptr, vy, ne0, ne0, ne0, ne0, ne0, ne1, 1);
}

}  // namespace qwen4exp_mmq
