#pragma once

// RDNA 4 (gfx12) and TP=2 (k=256) bit-exact MMVQ decode kernels.
// Included from mmvq.hip.cpp inside namespace qwen4exp_mmq.

static bool is_rdna4_wave32() {
  const auto& device = ggml_hip_info().devices[ggml_hip_get_device()];
  return GGML_HIP_CC_IS_RDNA4(device.cc) && device.warp_size == 32;
}

// Multi-row-per-wave Q8_0 GEMV for RDNA 4 (gfx1201): keeps wave count within
// a single dispatch round, reuses the Q8_1 input across `rpw` rows in
// registers, and uses native 64-bit unaligned loads while preserving the exact
// lane mapping, rounding, and FMA order of mul_mat_vec_q8_ahead (bit-exact).
template<int wpb, int rpw, int steps>
__launch_bounds__(32 * wpb) static __global__
    void mul_mat_vec_q8_rpw(const void* __restrict__ weights,
                            const block_q8_1* __restrict__ input,
                            float* __restrict__ output, const uint32_t nrows_x,
                            const uint32_t ncols_x) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const uint32_t row0 = static_cast<uint32_t>((blockIdx.x * wpb + wave) * rpw);
  if (row0 >= nrows_x)
    return;
  const int blocks_per_row = static_cast<int>(ncols_x / QK8_0);
  const auto* base = static_cast<const block_q8_0*>(weights);
  const int kqs = 2 * (lane & 3);
  float sum[rpw] = {};
  for (int kb = lane >> 2; kb < blocks_per_row; kb += steps * 8) {
    int u[steps][2];
    half d1[steps];
#pragma unroll
    for (int s = 0; s < steps; ++s) {
      const block_q8_1* y = input + kb + s * 8;
      __builtin_memcpy(u[s], y->qs + 4 * kqs, 8);
      d1[s] = __low2half(y->ds);
    }
    int v[rpw][steps][2];
    half d0[rpw][steps];
#pragma unroll
    for (int r = 0; r < rpw; ++r) {
      const block_q8_0* bx =
          base + static_cast<size_t>(row0 + r) * blocks_per_row;
#pragma unroll
      for (int s = 0; s < steps; ++s) {
        const block_q8_0* w = bx + kb + s * 8;
        __builtin_memcpy(v[r][s], w->qs + 4 * kqs, 8);
        d0[r][s] = w->d;
      }
    }
#pragma unroll
    for (int r = 0; r < rpw; ++r) {
#pragma unroll
      for (int s = 0; s < steps; ++s) {
        int sumi = ggml_hip_dp4a(v[r][s][0], u[s][0], 0);
        sumi = ggml_hip_dp4a(v[r][s][1], u[s][1], sumi);
        const float p =
            Q8Materialize(__half2float(d0[r][s]) * static_cast<float>(sumi));
        sum[r] = Q8Materialize(__builtin_fmaf(p, __half2float(d1[s]), sum[r]));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < rpw; ++r) {
    const float val = warp_reduce_sum<32>(sum[r]);
    if (lane == 0)
      output[row0 + r] = val;
  }
}

// Multi-token (2..8) ungated Q8_0 GEMV with `wpb` waves/block and `rpw`
// rows/wave: avoids launching 2048-4608 single-wave blocks while keeping
// bit-identical per-row sums and scatter reductions.
template<int ncols_dst, int wpb, int rpw>
__launch_bounds__(32 * wpb) static __global__
    void mul_mat_vec_q8_multi_rpw(const void* __restrict__ weights,
                                  const block_q8_1* __restrict__ input,
                                  float* __restrict__ output,
                                  const uint32_t ncols_x,
                                  const uint32_t nrows_x,
                                  const uint32_t stride_col_y) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const uint32_t row0 = static_cast<uint32_t>((blockIdx.x * wpb + wave) * rpw);
  if (row0 >= nrows_x)
    return;
  const int blocks_per_row = static_cast<int>(ncols_x / QK8_0);
  const auto* base = static_cast<const block_q8_0*>(weights);
  const int kqs = 2 * (lane & 3);
  float sum[rpw][ncols_dst] = {};
  for (int kb = lane >> 2; kb < blocks_per_row; kb += 8) {
    int v[rpw][2];
    half d0[rpw];
#pragma unroll
    for (int r = 0; r < rpw; ++r) {
      const block_q8_0* w =
          base + static_cast<size_t>(row0 + r) * blocks_per_row + kb;
      __builtin_memcpy(v[r], w->qs + 4 * kqs, 8);
      d0[r] = w->d;
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
      const block_q8_1* y = input + j * stride_col_y + kb;
      int u[2];
      __builtin_memcpy(u, y->qs + 4 * kqs, 8);
      const float d1 = __low2float(y->ds);
#pragma unroll
      for (int r = 0; r < rpw; ++r) {
        int sumi = ggml_hip_dp4a(v[r][0], u[0], 0);
        sumi = ggml_hip_dp4a(v[r][1], u[1], sumi);
        const float p =
            Q8Materialize(__half2float(d0[r]) * static_cast<float>(sumi));
        sum[r][j] = Q8Materialize(__builtin_fmaf(p, d1, sum[r][j]));
      }
    }
  }
  constexpr int shift = 5 - ScatterLevels(ncols_dst);
  const int token = lane >> shift;
  const bool store = (lane & ((1 << shift) - 1)) == 0 && token < ncols_dst;
#pragma unroll
  for (int r = 0; r < rpw; ++r) {
    const float val = scatter_reduce_sum(sum[r], lane);
    if (store)
      output[token * nrows_x + row0 + r] = val;
  }
}

// Grouped Q5_K down projection for TP=2 k=256 (1 superblock/row) over
// RouterFused's packed slot masks: two 16-lane half-waves per wave32 (zero
// idle lanes), branchless 6-bit scale decode, decodes each expert's weights
// once per unique expert and reuses them across every slot bit in the mask.
template<int rph>
__launch_bounds__(128) static __global__
    void mul_mat_vec_q5k_down_masks_k256(const void* __restrict__ weights,
                                         const block_q8_1* __restrict__ input,
                                         const int32_t* __restrict__ runs,
                                         float* __restrict__ dst,
                                         const uint32_t rows,
                                         const uint32_t input_stride) {
  const int half = threadIdx.x >> 4;
  const int lane16 = threadIdx.x & 15;
  const uint32_t row0 =
      static_cast<uint32_t>(blockIdx.x * blockDim.y + threadIdx.y) *
          (2u * rph) +
      static_cast<uint32_t>(half * rph);
  if (row0 >= rows)
    return;
  const int bq8_off = 2 * (lane16 >> 2);
  const int q8_sub = lane16 & 3;
  const int j = bq8_off >> 1;
  const int count = runs[0];
  for (int entry = blockIdx.y; entry < count; entry += gridDim.y) {
    const int4 rec = reinterpret_cast<const int4*>(runs)[1 + entry];
    const int expert = rec.x;
    const int rank0 = rec.y;
    unsigned long long remaining =
        uint32_t(rec.z) | (uint64_t(uint32_t(rec.w)) << 32);
    if (expert < 0) {
      if (lane16 < rph && row0 + lane16 < rows)
        dst[static_cast<size_t>(rank0) * rows + row0 + lane16] = 0.0f;
      continue;
    }
    const block_q5_K* base =
        static_cast<const block_q5_K*>(weights) +
        static_cast<size_t>(static_cast<uint32_t>(expert)) * rows;
    int vl0[rph], vl1[rph], vh0[rph], vh1[rph];
    uint16_t aux[rph][2];
    half2 dmh[rph];
#pragma unroll
    for (int r = 0; r < rph; ++r) {
      const uint32_t row = min(row0 + r, rows - 1);
      const block_q5_K* b = base + row;
      const int* ql =
          reinterpret_cast<const int*>(b->qs + 16 * bq8_off + 4 * q8_sub);
      const int* qh = reinterpret_cast<const int*>(b->qh + 4 * q8_sub);
      vl0[r] = ql[0];
      vl1[r] = ql[4];
      vh0[r] = qh[0] >> bq8_off;
      vh1[r] = qh[4] >> bq8_off;
      qk_scale_pair_6bit(b->scales, j, aux[r]);
      dmh[r] = b->dm;
    }
    while (remaining != 0) {
      const int rank = __ffsll(remaining) - 1;
      remaining &= remaining - 1;
      const block_q8_1* y = input + static_cast<size_t>(rank) * input_stride;
      int u0[QR5_K], u1[QR5_K];
      float d8[QR5_K];
#pragma unroll
      for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1* yi = y + bq8_off + i;
        d8[i] = __low2float(yi->ds);
        const int* q8 = reinterpret_cast<const int*>(yi->qs) + q8_sub;
        u0[i] = q8[0];
        u1[i] = q8[4];
      }
      float tmp[rph];
#pragma unroll
      for (int r = 0; r < rph; ++r) {
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux[r]);
        const uint8_t* m = sc + 2;
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
          const int vl0i = (vl0[r] >> (4 * i)) & 0x0F0F0F0F;
          const int vl1i = (vl1[r] >> (4 * i)) & 0x0F0F0F0F;
          const int vh0i = ((vh0[r] >> i) << 4) & 0x10101010;
          const int vh1i = ((vh1[r] >> i) << 4) & 0x10101010;
          const int dot1 = ggml_hip_dp4a(vl0i | vh0i, u0[i],
                                         ggml_hip_dp4a(vl1i | vh1i, u1[i], 0));
          const int dot2 = ggml_hip_dp4a(0x01010101, u0[i],
                                         ggml_hip_dp4a(0x01010101, u1[i], 0));
          sumf_d += d8[i] * (dot1 * sc[i]);
          sumf_m += d8[i] * (dot2 * m[i]);
        }
        const float2 dmf = __half22float2(dmh[r]);
        const float val = (dmf.x * sumf_d - dmf.y * sumf_m) + 0.0f;
        tmp[r] = warp_reduce_sum<16>(val);
      }
      if (lane16 < rph && row0 + lane16 < rows) {
        const float value = tmp[lane16];
        dst[static_cast<size_t>(rank) * rows + row0 + lane16] =
            isfinite(value) ? value : 0.0f;
      }
    }
  }
}

// Specialized Q5_K MoE down projection for k == 256 (1 superblock/row, TP=2):
// splits each wave32 into two 16-lane half-waves so zero lanes are idle, reuses
// the 8-block Q8_1 input across rph rows, uses branchless 6-bit scale decoding,
// and runs 8 waves/block with bit-identical results to mul_mat_vec_q_moe<Q5_K>.
template<int rph, int max_wpb>
__launch_bounds__(32 * max_wpb) static __global__
    void mul_mat_vec_q5k_down_k256(const void* __restrict__ weights,
                                   const block_q8_1* __restrict__ vy,
                                   const int32_t* __restrict__ ids,
                                   float* __restrict__ dst,
                                   const uint32_t nrows_x,
                                   const uint32_t stride_col_y,
                                   const uint32_t ncols_dst,
                                   const int32_t* __restrict__ dst_slots) {
  const uint32_t token_idx = blockIdx.z * blockDim.y + threadIdx.y;
  if (token_idx >= ncols_dst)
    return;
  const int half = threadIdx.x >> 4;
  const int lane16 = threadIdx.x & 15;
  const uint32_t row0 =
      static_cast<uint32_t>(blockIdx.x) * (2u * rph) + half * rph;
  const int32_t id_raw = ids[token_idx];
  const uint32_t dst_token = dst_slots ? dst_slots[token_idx] : token_idx;
  if (id_raw < 0) {
    if (lane16 < rph && row0 + lane16 < nrows_x)
      dst[dst_token * nrows_x + row0 + lane16] = 0.0f;
    return;
  }
  const block_q5_K* base =
      static_cast<const block_q5_K*>(weights) +
      static_cast<size_t>(static_cast<uint32_t>(id_raw)) * nrows_x;
  const block_q8_1* y = vy + token_idx * stride_col_y;
  const int bq8_off = 2 * (lane16 >> 2);
  const int q8_sub = lane16 & 3;
  const int j = bq8_off >> 1;

  int u0[QR5_K], u1[QR5_K];
  float d8[QR5_K];
#pragma unroll
  for (int i = 0; i < QR5_K; ++i) {
    const block_q8_1* yi = y + bq8_off + i;
    d8[i] = __low2float(yi->ds);
    const int* q8 = reinterpret_cast<const int*>(yi->qs) + q8_sub;
    u0[i] = q8[0];
    u1[i] = q8[4];
  }

  int vl0[rph], vl1[rph], vh0[rph], vh1[rph];
  uint16_t aux[rph][2];
  half2 dmh[rph];
#pragma unroll
  for (int r = 0; r < rph; ++r) {
    const uint32_t row = min(row0 + r, nrows_x - 1);
    const block_q5_K* b = base + row;
    const int* ql =
        reinterpret_cast<const int*>(b->qs + 16 * bq8_off + 4 * q8_sub);
    const int* qh = reinterpret_cast<const int*>(b->qh + 4 * q8_sub);
    vl0[r] = ql[0];
    vl1[r] = ql[4];
    vh0[r] = qh[0] >> bq8_off;
    vh1[r] = qh[4] >> bq8_off;
    qk_scale_pair_6bit(b->scales, j, aux[r]);
    dmh[r] = b->dm;
  }

  float tmp[rph];
#pragma unroll
  for (int r = 0; r < rph; ++r) {
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux[r]);
    const uint8_t* m = sc + 2;
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
      const int vl0i = (vl0[r] >> (4 * i)) & 0x0F0F0F0F;
      const int vl1i = (vl1[r] >> (4 * i)) & 0x0F0F0F0F;
      const int vh0i = ((vh0[r] >> i) << 4) & 0x10101010;
      const int vh1i = ((vh1[r] >> i) << 4) & 0x10101010;
      const int dot1 = ggml_hip_dp4a(vl0i | vh0i, u0[i],
                                     ggml_hip_dp4a(vl1i | vh1i, u1[i], 0));
      const int dot2 = ggml_hip_dp4a(0x01010101, u0[i],
                                     ggml_hip_dp4a(0x01010101, u1[i], 0));
      sumf_d += d8[i] * (dot1 * sc[i]);
      sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dmf = __half22float2(dmh[r]);
    const float val = (dmf.x * sumf_d - dmf.y * sumf_m) + 0.0f;
    tmp[r] = warp_reduce_sum<16>(val);
  }
  if (lane16 < rph && row0 + lane16 < nrows_x) {
    const float value = tmp[lane16];
    dst[dst_token * nrows_x + row0 + lane16] = isfinite(value) ? value : 0.0f;
  }
}

// One-token MoE gate+up+SwiGLU(+optional Q8_1 quantization) in 32-row blocks:
// wpg waves compute 32 rows of gate and wpg waves compute 32 rows of up in
// parallel, exchange via LDS, and wave 0 writes SwiGLU and (when requested)
// quantizes the 32-row Q8_1 block directly in registers -- eliminating the
// per-block __threadfence(), 16-way atomic barrier, and global re-read.
template<ggml_type type, int wpg = 8>
__launch_bounds__(64 * wpg) static __global__
    void mul_mat_vec_moe_gated_fused32(
        const void* __restrict__ gate_weights,
        const void* __restrict__ up_weights, const void* __restrict__ vy,
        const int32_t* __restrict__ ids, float* __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_channel_x,
        const uint32_t experts_used, MoeDownQ8 down_q8) {
  constexpr int qk = ggml_hip_type_traits<type>::qk;
  constexpr int qi = ggml_hip_type_traits<type>::qi;
  constexpr int vdr = get_vdr_mmvq(type);
  constexpr int blocks_per_iter = vdr * 32 / qi;
  constexpr int rpw = QK8_1 / wpg;
  constexpr vec_dot_q_hip_t vec_dot_q_hip = get_vec_dot_q_hip(type);

  const int lane = threadIdx.x;
  const int wave = threadIdx.y;
  const bool is_up = wave >= wpg;
  const int w_local = is_up ? wave - wpg : wave;
  const uint32_t group = blockIdx.x;
  const uint32_t channel_dst = blockIdx.y;
  const int32_t id_raw = ids[channel_dst];
  const bool invalid_id = id_raw < 0;
  const uint32_t channel_x = invalid_id ? 0u : static_cast<uint32_t>(id_raw);
  const void* vx = is_up ? up_weights : gate_weights;
  const uint32_t row0 = group * QK8_1 + static_cast<uint32_t>(w_local * rpw);
  const int blocks_per_row_x = static_cast<int>(ncols_x / qk);
  const block_q8_1* y = static_cast<const block_q8_1*>(vy);

  uint32_t row_offsets[rpw];
#pragma unroll
  for (int r = 0; r < rpw; ++r) {
    row_offsets[r] = channel_x * stride_channel_x + (row0 + r) * stride_row_x;
  }
  float tmp[rpw] = {};
  for (int kbx = lane / (qi / vdr); !invalid_id && kbx < blocks_per_row_x;
       kbx += blocks_per_iter) {
    const int kby = kbx * (qk / QK8_1);
    const int kqs = vdr * (lane % (qi / vdr));
#pragma unroll
    for (int r = 0; r < rpw; ++r) {
      tmp[r] += vec_dot_q_hip(vx, &y[kby], row_offsets[r] + kbx, kqs);
    }
  }
  __shared__ float values[2][QK8_1];
#pragma unroll
  for (int r = 0; r < rpw; ++r) {
    const float v = warp_reduce_sum<32>(tmp[r]);
    if (lane == 0) {
      values[is_up][w_local * rpw + r] = isfinite(v) ? v : 0.0f;
    }
  }
  __syncthreads();
  if (wave != 0)
    return;
  const float g = values[0][lane];
  const float u = values[1][lane];
  const float xi = (g * (1.0f / (1.0f + __expf(-g)))) * u;
  dst[channel_dst * nrows_x + group * QK8_1 + lane] = xi;
  if (down_q8.y == nullptr)
    return;
  const int slots = static_cast<int>(experts_used);
  const int32_t expert = id_raw;
  int rank = 0;
  for (int base = 0; base < slots; base += 32) {
    const int j = base + lane;
    const int32_t other = j < slots ? ids[j] : 0;
    rank += __popc(static_cast<uint32_t>(__ballot(
        j < slots && (other < expert ||
                      (other == expert && j < static_cast<int>(channel_dst))))));
  }
  if (group == 0 && lane == 0) {
    down_q8.sorted_ids[rank] = expert;
    down_q8.slot_of_rank[rank] = static_cast<int32_t>(channel_dst);
  }
  float amax = warp_reduce_max<QK8_1>(fabsf(xi));
  const float d = amax / 127.0f;
  const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
  const int sumq = warp_reduce_sum<QK8_1>(static_cast<int>(q));
  block_q8_1& yb = down_q8.y[rank * down_q8.y_stride + group];
  yb.qs[lane] = q;
  if (lane == 0)
    yb.ds = make_half2(d, d * sumq);
}

struct ShexpFusedState {
  unsigned taken[2];
  unsigned done;
  unsigned exited;
  float mid[512];
};

__device__ __forceinline__ unsigned shexp_take(unsigned* c, unsigned* item) {
  __syncthreads();
  if (threadIdx.x == 0)
    *item = atomicAdd(c, 1u);
  __syncthreads();
  return *item;
}

__device__ __forceinline__ void shexp_done(unsigned* c) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0)
    __hip_atomic_fetch_add(c, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void shexp_wait(unsigned* c, unsigned count) {
  if (threadIdx.x == 0) {
    while (__hip_atomic_load(c, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) <
           count) {
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

// Single-launch fused Q8_0 shared expert (gate + up + SwiGLU + LDS Q8_1 + down)
// for 1 decode token, hidden=2048, inter=256 (TP=2) or 512 (1x).
template<int kInter, int kGateTiles>
__launch_bounds__(256) static __global__
    void mul_mat_vec_q8_shexp_fused(const block_q8_0* __restrict__ gate,
                                    const block_q8_0* __restrict__ up,
                                    const block_q8_0* __restrict__ down,
                                    const block_q8_1* __restrict__ x_q8,
                                    float* __restrict__ out,
                                    ShexpFusedState* __restrict__ st) {
  constexpr int kHidden = 2048;
  constexpr int kHiddenBlocks = kHidden / QK8_0;
  constexpr int kInterBlocks = kInter / QK8_0;
  constexpr int kDownSteps = kInterBlocks / 8;
  constexpr int kRowsPerTile = kInter / kGateTiles;
  constexpr int kRpwGate = kRowsPerTile / 4;
  static_assert((kRowsPerTile == 8 && kRpwGate == 2) ||
                (kRowsPerTile == 4 && kRpwGate == 1));
  static_assert(kInterBlocks % 8 == 0);

  __shared__ unsigned item;
  __shared__ float vals[2][kRowsPerTile];
  __shared__ block_q8_1 mid_s[kInterBlocks];

  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int part = (lane & 3) * 2;

  for (unsigned tile; (tile = shexp_take(&st->taken[0], &item)) < kGateTiles;) {
    const bool is_up = wave >= 4;
    const int wl = wave & 3;
    const int row0 = static_cast<int>(tile) * kRowsPerTile + wl * kRpwGate;
    const block_q8_0* W = (is_up ? up : gate) + row0 * kHiddenBlocks;
    float sum[kRpwGate] = {};
    for (int kb = lane >> 2; kb < kHiddenBlocks; kb += 16) {
      int u[2][2];
      __half dx[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const block_q8_1& x = x_q8[kb + 8 * j];
        dx[j] = __low2half(x.ds);
        __builtin_memcpy(u[j], x.qs + 4 * part, 8);
      }
#pragma unroll
      for (int r = 0; r < kRpwGate; ++r) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const block_q8_0& wb = W[r * kHiddenBlocks + kb + 8 * j];
          int v[2];
          __builtin_memcpy(v, wb.qs + 4 * part, 8);
          int dot = ggml_hip_dp4a(v[0], u[j][0], 0);
          dot = ggml_hip_dp4a(v[1], u[j][1], dot);
          const float dw = __half2float(wb.d);
          const float dxf = __half2float(dx[j]);
          // Match mul_mat_vec_q8<1, true>: gate rounds dx * dot first, up
          // rounds dw * dot first (bit-exact parity with unfused path).
          const float p =
              Q8Materialize((is_up ? dw : dxf) * static_cast<float>(dot));
          sum[r] = Q8Materialize(__builtin_fmaf(p, is_up ? dxf : dw, sum[r]));
        }
      }
    }
#pragma unroll
    for (int r = 0; r < kRpwGate; ++r) {
      const float val = warp_reduce_sum<32>(sum[r]);
      if (lane == 0)
        vals[is_up][wl * kRpwGate + r] = val;
    }
    __syncthreads();
    if (threadIdx.x < kRowsPerTile) {
      const float g = vals[0][threadIdx.x];
      const float u = vals[1][threadIdx.x];
      st->mid[tile * kRowsPerTile + threadIdx.x] =
          u * ggml_hip_op_silu_single(g);
    }
    shexp_done(&st->done);
  }

  bool mid_ready = false;
  for (unsigned unit; (unit = shexp_take(&st->taken[1], &item)) < 64u;) {
    const int kb0 = lane >> 2;
    const int kqs = (lane & 3) * 2;
    const int row0 = static_cast<int>(unit) * 32 + wave * 4;
    int v[4][2];
    __half dw[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const block_q8_0& wb = down[(row0 + r) * kInterBlocks + kb0];
      __builtin_memcpy(v[r], wb.qs + 4 * kqs, 8);
      dw[r] = wb.d;
    }
    if (!mid_ready) {
      shexp_wait(&st->done, kGateTiles);
      for (int k = threadIdx.x; k < kInter; k += 256) {
        const float mv = st->mid[k];
        const float amax = warp_reduce_max<32>(fabsf(mv));
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(mv / d);
        const int sumq = warp_reduce_sum<32>(static_cast<int>(q));
        block_q8_1& b = mid_s[k >> 5];
        b.qs[k & 31] = q;
        if ((k & 31) == 0)
          b.ds = make_half2(d, d * sumq);
      }
      __syncthreads();
      mid_ready = true;
    }
    float sum[4] = {};
#pragma unroll
    for (int step = 0; step < kDownSteps; ++step) {
      const int kb = kb0 + step * 8;
      if (step != 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const block_q8_0& wb = down[(row0 + r) * kInterBlocks + kb];
          __builtin_memcpy(v[r], wb.qs + 4 * kqs, 8);
          dw[r] = wb.d;
        }
      }
      int u[2];
      __builtin_memcpy(u, mid_s[kb].qs + 4 * kqs, 8);
      const float dx = __low2float(mid_s[kb].ds);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        int dot = ggml_hip_dp4a(v[r][0], u[0], 0);
        dot = ggml_hip_dp4a(v[r][1], u[1], dot);
        const float p =
            Q8Materialize(__half2float(dw[r]) * static_cast<float>(dot));
        sum[r] = Q8Materialize(__builtin_fmaf(p, dx, sum[r]));
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float val = warp_reduce_sum<32>(sum[r]);
      if (lane == 0)
        out[row0 + r] = val;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
    __hip_atomic_store(&st->taken[0], 0u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&st->taken[1], 0u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&st->done, 0u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&st->exited, 0u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
  }
}

size_t mul_mat_vec_q8_shexp_fused_state_bytes() {
  return sizeof(ShexpFusedState);
}

bool mul_mat_vec_q8_shexp_fused_dispatch(const void* gate, const void* up,
                                         const void* down,
                                         const block_q8_1* input, float* output,
                                         void* state, int hidden, int inter,
                                         hipStream_t stream) {
  if (hidden != 2048 || !is_rdna4_wave32())
    return false;
  auto* st = static_cast<ShexpFusedState*>(state);
  if (inter == 256) {
    // 64 gate tiles x 64 blocks: all 64 CUs active with zero spin-waiting
    // blocks so side_stream_ overlap does not contend with routed MoE.
    mul_mat_vec_q8_shexp_fused<256, 64><<<64, 256, 0, stream>>>(
        static_cast<const block_q8_0*>(gate),
        static_cast<const block_q8_0*>(up),
        static_cast<const block_q8_0*>(down), input, output, st);
    return true;
  }
  if (inter == 512) {
    mul_mat_vec_q8_shexp_fused<512, 64><<<64, 256, 0, stream>>>(
        static_cast<const block_q8_0*>(gate),
        static_cast<const block_q8_0*>(up),
        static_cast<const block_q8_0*>(down), input, output, st);
    return true;
  }
  return false;
}

template<int tokens>
static bool launch_q8_rdna4_rpw(const void* weights, const block_q8_1* input,
                                float* output, int k, int rows,
                                int input_stride, hipStream_t stream) {
  if (!is_rdna4_wave32())
    return false;
  if constexpr (tokens == 1) {
    if (rows >= 4096 && rows % 64 == 0 && k == 256) {
      mul_mat_vec_q8_rpw<8, 8, 1><<<rows / 64, 256, 0, stream>>>(
          weights, input, output, rows, k);
      return true;
    }
    if (rows >= 512 && rows % 16 == 0 && k == 256) {
      mul_mat_vec_q8_rpw<4, 4, 1><<<rows / 16, 128, 0, stream>>>(
          weights, input, output, rows, k);
      return true;
    }
    if (rows >= 1024 && rows % 16 == 0 && k % (32 * 8 * 2) == 0) {
      mul_mat_vec_q8_rpw<4, 4, 2><<<rows / 16, 128, 0, stream>>>(
          weights, input, output, rows, k);
      return true;
    }
  } else {
    if (rows >= 512 && rows % 16 == 0 && k == 256) {
      mul_mat_vec_q8_multi_rpw<tokens, 4, 4><<<rows / 16, 128, 0, stream>>>(
          weights, input, output, k, rows, input_stride);
      return true;
    }
    if (rows >= 512 && rows % 8 == 0 && k % 256 == 0) {
      mul_mat_vec_q8_multi_rpw<tokens, 4, 2><<<rows / 8, 128, 0, stream>>>(
          weights, input, output, k, rows, input_stride);
      return true;
    }
  }
  return false;
}

static bool launch_moe_gated_fused32(const void* gate, const void* up,
                                     ggml_type type, const block_q8_1* input,
                                     const int32_t* ids, float* output, int k,
                                     int rows, int row_stride, int experts_used,
                                     hipStream_t stream, MoeDownQ8 down_q8) {
  if (rows % QK8_1 != 0 || experts_used > 32 || !is_rdna4_wave32())
    return false;
  const dim3 fgrid(rows / QK8_1, experts_used);
  const dim3 fblock(32, 16);
  if (type == GGML_TYPE_Q4_K) {
    mul_mat_vec_moe_gated_fused32<GGML_TYPE_Q4_K, 8>
        <<<fgrid, fblock, 0, stream>>>(gate, up, input, ids, output, k, rows,
                                       row_stride, rows * row_stride,
                                       experts_used, down_q8);
    return true;
  }
  if (type == GGML_TYPE_Q5_K) {
    mul_mat_vec_moe_gated_fused32<GGML_TYPE_Q5_K, 8>
        <<<fgrid, fblock, 0, stream>>>(gate, up, input, ids, output, k, rows,
                                       row_stride, rows * row_stride,
                                       experts_used, down_q8);
    return true;
  }
  if (type == GGML_TYPE_Q8_0) {
    mul_mat_vec_moe_gated_fused32<GGML_TYPE_Q8_0, 8>
        <<<fgrid, fblock, 0, stream>>>(gate, up, input, ids, output, k, rows,
                                       row_stride, rows * row_stride,
                                       experts_used, down_q8);
    return true;
  }
  if (type == GGML_TYPE_Q6_K) {
    mul_mat_vec_moe_gated_fused32<GGML_TYPE_Q6_K, 8>
        <<<fgrid, fblock, 0, stream>>>(gate, up, input, ids, output, k, rows,
                                       row_stride, rows * row_stride,
                                       experts_used, down_q8);
    return true;
  }
  return false;
}

extern "C" int qwen4exp_mmq_moe_down_vec_masks_k(
    int type, const void* w, const float* x, void* scratch,
    const int32_t* groups, float* out, int k, int slots, hipStream_t stream) {
  if ((type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q6_K) ||
      (k != 512 && k != 256) || slots < 32 || slots > 64 || slots % 8 != 0 ||
      !is_gfx1151_wave32())
    return -1;
  if (qwen4exp_mmq_quantize_q8_1(x, scratch, slots, k, stream) != 0)
    return -2;
  const auto* q = static_cast<const block_q8_1*>(scratch);
  const int input_stride = static_cast<int>(
      GGML_PAD(static_cast<int64_t>(k), MATRIX_ROW_PADDING) / QK8_1);
  if (k == 256) {
    if (type == GGML_TYPE_Q5_K) {
      mul_mat_vec_q5k_down_masks_k256<2>
          <<<dim3(2048 / 16, slots), dim3(32, 4), 0, stream>>>(
              w, q, groups, out, 2048, static_cast<uint32_t>(input_stride));
    } else {
      mul_mat_vec_moe_down_runs<GGML_TYPE_Q6_K, 8, 1, 0, false, true>
          <<<dim3(128, slots), dim3(32, 2), 0, stream>>>(
              w, q, nullptr, nullptr, groups, out, 256, 2048, input_stride);
    }
  } else if (type == GGML_TYPE_Q5_K) {
    mul_mat_vec_moe_down_runs<GGML_TYPE_Q5_K, 4, 1, 2, true, true>
        <<<dim3(256, slots), dim3(32, 2), 0, stream>>>(
            w, q, nullptr, nullptr, groups, out, 512, 2048, input_stride);
  } else {
    mul_mat_vec_moe_down_runs<GGML_TYPE_Q6_K, 8, 2, 0, false, true>
        <<<dim3(128, slots), dim3(32, 2), 0, stream>>>(
            w, q, nullptr, nullptr, groups, out, 512, 2048, input_stride);
  }
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qwen4exp_mmq_moe_down_vec_masks(
    int type, const void* w, const float* x, void* scratch,
    const int32_t* groups, float* out, int slots, hipStream_t stream) {
  return qwen4exp_mmq_moe_down_vec_masks_k(type, w, x, scratch, groups, out,
                                           512, slots, stream);
}
