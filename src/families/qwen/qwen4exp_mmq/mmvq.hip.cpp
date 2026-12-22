#include "qwen4exp_mmq_prelude.h"
namespace qwen4exp_mmq {
#include "qwen4exp_mmq.h"
#include "mmvq.hpp"
#include "unary.hpp"
#include "vecdotq.hpp"
#include "q8_planar.hpp"

// Each wave handles up to eight dense inputs for one weight row on gfx1151.
// `scatter` reduces the inputs' sums together and stores them from one lane
// each (same bits as reducing each sum on every lane and storing from lane 0).
// `planar` weights are a planar Q8_0 head (q8_planar.hpp).
template<int ncols_dst, bool has_gate, int token_waves = 1, bool ragged = false,
         bool scatter = false, bool planar = false>
__launch_bounds__(32 * token_waves, 1) static __global__
    void mul_mat_vec_q8(const void* __restrict__ weights,
                        const void* __restrict__ gate,
                        const block_q8_1* __restrict__ input,
                        float* __restrict__ output, const uint32_t ncols_x,
                        const uint32_t nrows_x, const uint32_t stride_col_y,
                        const uint32_t valid_tokens = ncols_dst) {
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = token_waves > 1 ? threadIdx.x % 32 : threadIdx.x;
  const int first_token = token_waves > 1 ? threadIdx.x / 32 * ncols_dst : 0;
  const int row = blockIdx.x;
  const int blocks_per_row = ncols_x / QK8_0;
  const int row_offset = row * blocks_per_row;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum[ncols_dst] = {};
  float gate_sum[ncols_dst] = {};
  qwen4exp_q8p::Row planar_row{};
  // A planar head's scales sit apart from its codes: each lane loads its
  // next block's scale an iteration ahead, after the codes (loads complete
  // in order).
  std::uint16_t planar_next = 0;
  if constexpr (planar) {
    planar_row = qwen4exp_q8p::RowOf(weights, row, blocks_per_row);
    planar_next = qwen4exp_q8p::ScaleBits(
        planar_row, min(lane / (qi / vdr), blocks_per_row - 1));
  }
  // A planar head's loads leave room for several blocks in flight.
#pragma unroll(planar ? (ncols_dst == 2 ? 4 : ncols_dst <= 4 ? 8 : ncols_dst <= 6 ? 4 : 2) : 1)
  for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
       kbx += blocks_per_iter) {
    // A planar block's codes and scale, once for every input.
    int planar_v[vdr];
    half planar_d;
    if constexpr (planar) {
      qwen4exp_q8p::CodePair(planar_row, kbx, kqs, planar_v);
      planar_d = qwen4exp_q8p::Scale(planar_next);
      planar_next = qwen4exp_q8p::ScaleBits(
          planar_row, min(kbx + blocks_per_iter, blocks_per_row - 1));
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
      // The last wave may contain fewer than eight inputs. Its inactive
      // columns reuse a valid row; their results are never stored.
      const int token =
          ragged ? min(first_token + j, int(valid_tokens) - 1) : first_token + j;
      if constexpr (planar) {
        static_assert(!has_gate);
        const block_q8_1* y = input + token * stride_col_y + kbx;
        int u[vdr];
#pragma unroll
        for (int i = 0; i < vdr; ++i)
          u[i] = get_int_b4(y->qs, kqs + i);
        // vec_dot_q8_0_q8_1 as it compiles: d0 * sumi, then one fma with
        // d1 into the sum, spelled out (uncontracted) so that unrolling
        // keeps it.
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < vdr; ++i)
          sumi = ggml_hip_dp4a(planar_v[i], u[i], sumi);
        const float p =
            __fmul_rn(__half2float(planar_d), static_cast<float>(sumi));
        sum[j] = __builtin_fmaf(p, __low2float(y->ds), sum[j]);
      } else {
        sum[j] += vec_dot_q8_0_q8_1(
            weights, input + token * stride_col_y + kbx,
            row_offset + kbx, kqs);
      }
      if constexpr (has_gate) {
        gate_sum[j] += vec_dot_q8_0_q8_1(
            gate, input + token * stride_col_y + kbx, row_offset + kbx, kqs);
      }
    }
  }
  if constexpr (scatter) {
    static_assert(token_waves == 1 && !ragged);
    constexpr int shift = 5 - ScatterLevels(ncols_dst);
    // Both reductions run on the full wave; only the stores are per lane.
    float value = scatter_reduce_sum(sum, lane);
    float gate_value = 0.0f;
    if constexpr (has_gate)
      gate_value = scatter_reduce_sum(gate_sum, lane);
    const int token = lane >> shift;
    if ((lane & ((1 << shift) - 1)) == 0 && token < ncols_dst) {
      if constexpr (has_gate)
        value *= ggml_hip_op_silu_single(gate_value);
      output[token * nrows_x + row] = value;
    }
    return;
  }
#pragma unroll
  for (int j = 0; j < ncols_dst; ++j) {
    sum[j] = warp_reduce_sum<32>(sum[j]);
    if constexpr (has_gate)
      gate_sum[j] = warp_reduce_sum<32>(gate_sum[j]);
    if (lane == 0 && (token_waves == 1 || first_token + j < valid_tokens)) {
      float value = sum[j];
      if constexpr (has_gate)
        value *= ggml_hip_op_silu_single(gate_sum[j]);
      output[(first_token + j) * nrows_x + row] = value;
    }
  }
}

__device__ __forceinline__ float Q8Materialize(float v) {
  asm volatile("" : "+v"(v));
  return v;
}

// mul_mat_vec_q8 for one input (the draft block's 4-row HC inject at K 10240,
// and decode rows): a wave is a row's whole latency chain, so each lane
// loads `steps` of its blocks before the first product. The lane's
// blocks, products and order are the one-row kernel's, spelled out as it
// compiles them: d0 * sumi, then one fma with d1 into the sum.
template<int steps, bool planar = false>
__launch_bounds__(32, 1) static __global__
    void mul_mat_vec_q8_ahead(const void* __restrict__ weights,
                              const block_q8_1* __restrict__ input,
                              float* __restrict__ output,
                              const uint32_t ncols_x) {
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int blocks_per_row = ncols_x / QK8_0;
  const block_q8_0* bx =
      static_cast<const block_q8_0*>(weights) + row * blocks_per_row;
  const int kqs = vdr * (lane % (qi / vdr));
  qwen4exp_q8p::Row planar_row{};
  // A planar head's scales: an iteration ahead, as mul_mat_vec_q8 loads them.
  std::uint16_t planar_next[steps] = {};
  if constexpr (planar) {
    planar_row = qwen4exp_q8p::RowOf(weights, row, blocks_per_row);
#pragma unroll
    for (int s = 0; s < steps; ++s)
      planar_next[s] = qwen4exp_q8p::ScaleBits(
          planar_row,
          min(lane / (qi / vdr) + s * blocks_per_iter, blocks_per_row - 1));
  }
  float sum = 0.0f;
  for (int kb = lane / (qi / vdr); kb < blocks_per_row;
       kb += steps * blocks_per_iter) {
    int v[steps][vdr];
    int u[steps][vdr];
    half d0[steps];
    half d1[steps];
#pragma unroll
    for (int s = 0; s < steps; ++s) {
      if constexpr (planar) {
        const block_q8_1* y = input + kb + s * blocks_per_iter;
        qwen4exp_q8p::CodePair(planar_row, kb + s * blocks_per_iter, kqs,
                               v[s]);
        d0[s] = qwen4exp_q8p::Scale(planar_next[s]);
#pragma unroll
        for (int i = 0; i < vdr; ++i)
          u[s][i] = get_int_b4(y->qs, kqs + i);
        d1[s] = __low2half(y->ds);
      } else {
        const block_q8_0* w = bx + kb + s * blocks_per_iter;
        const block_q8_1* y = input + kb + s * blocks_per_iter;
#pragma unroll
        for (int i = 0; i < vdr; ++i) {
          v[s][i] = get_int_b2(w->qs, kqs + i);
          u[s][i] = get_int_b4(y->qs, kqs + i);
        }
        d0[s] = w->d;
        d1[s] = __low2half(y->ds);
      }
    }
    if constexpr (planar) {
#pragma unroll
      for (int s = 0; s < steps; ++s)
        planar_next[s] = qwen4exp_q8p::ScaleBits(
            planar_row, min(kb + (steps + s) * blocks_per_iter,
                            blocks_per_row - 1));
    }
#pragma unroll
    for (int s = 0; s < steps; ++s) {
      int sumi = 0;
#pragma unroll
      for (int i = 0; i < vdr; ++i)
        sumi = ggml_hip_dp4a(v[s][i], u[s][i], sumi);
      const float p =
          Q8Materialize(__half2float(d0[s]) * static_cast<float>(sumi));
      sum = Q8Materialize(__builtin_fmaf(p, __half2float(d1[s]), sum));
    }
  }
  sum = warp_reduce_sum<32>(sum);
  if (lane == 0)
    output[row] = sum;
}

// Two waves per shared-expert row: independent gate and up loads can run
// alongside the routed projection. Only the reduced gate crosses LDS.
template<int tokens>
__launch_bounds__(128, 1) static __global__
    void mul_mat_q8_gate_pair(const void* __restrict__ up,
                              const void* __restrict__ gate,
                              const block_q8_1* __restrict__ input,
                              float* __restrict__ output) {
  constexpr int rows = 512;
  constexpr int blocks = 2048 / QK8_0;
  const int pair = threadIdx.x / 64;
  const int lane = threadIdx.x % 32;
  const int row = blockIdx.x * 2 + pair;
  const bool gating = (threadIdx.x & 32) != 0;
  const auto* w = static_cast<const block_q8_0*>(gating ? gate : up) + row * blocks;
  float sums[tokens] = {};
#pragma unroll 1
  for (int i = lane / 4; i < blocks; i += 8) {
    const int p = 2 * (lane % 4);
    const int a = get_int_b2(w[i].qs, p);
    const int b = get_int_b2(w[i].qs, p + 1);
    const float d = __half2float(w[i].d);
#pragma unroll
    for (int j = 0; j < tokens; ++j) {
      const auto* x = input + j * blocks + i;
      const int dot = ggml_hip_dp4a(b, get_int_b4(x->qs, p + 1),
                                     ggml_hip_dp4a(a, get_int_b4(x->qs, p), 0));
      const float scale = __low2float(x->ds);
      // The gated vector kernel rounds the gate's input scale first,
      // but the up projection's weight scale first. Keep both FMA chains.
      const float prod = Q8Materialize((gating ? scale : d) * float(dot));
      sums[j] = Q8Materialize(__builtin_fmaf(prod, gating ? d : scale, sums[j]));
    }
  }
  constexpr int shift = 5 - ScatterLevels(tokens);
  __shared__ float gates[2][tokens];
  const float value = scatter_reduce_sum(sums, lane);
  const int token = lane >> shift;
  const bool store = (lane & ((1 << shift) - 1)) == 0 && token < tokens;
  if (gating && store)
    gates[pair][token] = value;
  __syncthreads();
  if (!gating && store)
    output[token * rows + row] = value * ggml_hip_op_silu_single(gates[pair][token]);
}

// Integer matrix products reuse each Q8 weight across up to 48 inputs.
// Keep four separate K8 sums per wave: merging them into a K32 integer sum
// would change the scalar kernel's rounded products, FMA chain and reduction.
// A K8 product fills half of a K16 tile, so a `packed` last tile of up to
// eight inputs takes two parts per product: columns 0-7 hold parts 0 and 2
// of its inputs, columns 8-15 parts 1 and 3 (the same sums, at half the
// products and conversions of a full tile).
// With `biased` sums each product starts at 1.5 * 2^23, so its integer bits
// read as the float 1.5 * 2^23 + dot (|dot| <= 2^17 < 2^22). One fma with
// the exact -d0 * 1.5 * 2^23 (d0 has 11 significant bits) then rounds
// d0 * dot once, as d0 * float(dot) does, without the conversion. Two plain
// tiles keep the conversion: their multiplies already pair (VOPD).
template<int token_tiles, bool ragged, bool grouped = false,
         bool packed = false, bool planar = false>
__launch_bounds__(256) static __global__ void mul_mat_q8_decode_batch(
    const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ input, float* __restrict__ output,
    int k, int rows, int input_stride, int tokens) {
  if constexpr (grouped) {
    input += std::size_t{blockIdx.y} * token_tiles * 16 * input_stride;
    output += std::size_t{blockIdx.y} * token_tiles * 16 * rows;
  }
  using Int4 = __attribute__((ext_vector_type(4))) int;
  using Int8 = __attribute__((ext_vector_type(8))) int;
  __shared__ float partial[16 * 16 * 32];
  const int wave = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int sub = lane % 16;
  const int half = lane / 16;
  const int first_row = blockIdx.x * 16;
  const int blocks = k / QK8_0;
  static_assert(!packed || !ragged);
  float acc[token_tiles > 0 ? token_tiles : 1][4][8]{};
  float acc_packed[2][8]{};
  // A planar head's unpacking takes the VALU slots the conversion's paired
  // multiplies would: it always takes the bias.
  constexpr bool biased = token_tiles != 2 || packed || planar;
  constexpr int kBias = 0x4B400000;  // 1.5 * 2^23
  constexpr Int8 start = biased ? Int8{kBias, kBias, kBias, kBias, kBias,
                                       kBias, kBias, kBias}
                                : Int8{};
  // d0 * dot from a product: see `biased` above
  const auto scaled = [](float d0, int dot, float bias) {
    return biased ? __fmaf_rn(d0, __int_as_float(dot), bias)
                  : __fmul_rn(d0, float(dot));
  };
  const int odd = sub / 8;  // a packed column's part parity
  const int packed_token = min(token_tiles * 16 + sub % 8, tokens - 1);
  // A planar head (passed as `weights`) keeps its scales apart from its
  // codes: each wave loads its next block's scale an iteration ahead.
  qwen4exp_q8p::Row planar_row{};
  std::uint16_t planar_next = 0;
  if constexpr (planar) {
    planar_row = qwen4exp_q8p::RowOf(weights, min(first_row + sub, rows - 1),
                                     blocks);
    planar_next = qwen4exp_q8p::ScaleBits(planar_row, min(wave, blocks - 1));
  }
  for (int kb = wave; kb < blocks; kb += 8) {
    int planar_codes[8];
    float planar_scale = 0.0f;
    // A planar head preloads every tile's inputs before its weights: the
    // compiler would otherwise sink later tiles' loads below the first
    // tile's products, waiting on memory once per tile.
    int planar_x[planar && token_tiles > 0 ? token_tiles : 1][8];
    float planar_xs[planar && token_tiles > 0 ? token_tiles : 1];
    int planar_px[planar && packed ? 4 : 1];
    float planar_pxs = 0.0f;
    if constexpr (planar && packed) {
      const auto* x = input + packed_token * input_stride + kb;
      planar_pxs = __low2float(x->ds);
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        const int part = 2 * pair + odd;
        planar_px[2 * pair] = get_int_b4(x->qs, 2 * part);
        planar_px[2 * pair + 1] = get_int_b4(x->qs, 2 * part + 1);
      }
    }
    if constexpr (planar) {
#pragma unroll
      for (int tile = 0; tile < token_tiles; ++tile) {
        const int token = ragged && tile == token_tiles - 1
                              ? min(tile * 16 + sub, tokens - 1)
                              : tile * 16 + sub;
        const auto* x = input + token * input_stride + kb;
        planar_xs[tile] = __low2float(x->ds);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          planar_x[tile][j] = get_int_b4(x->qs, j);
      }
    }
    if constexpr (planar) {
      // Both halves of the wave read the same 16 rows: one loads the upper
      // nibbles, the other the lower, and they swap them.
      const auto& row = planar_row;
      const std::uint16_t scale_bits = planar_next;
      const uint4 mine =
          *reinterpret_cast<const uint4*>(qwen4exp_q8p::HiAt(row, kb) + 128 * half);
      // Issued after the codes: loads complete in order.
      planar_next = qwen4exp_q8p::ScaleBits(row, min(kb + 8, blocks - 1));
      const uint32_t own[4] = {mine.x, mine.y, mine.z, mine.w};
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const uint32_t other = static_cast<uint32_t>(
            __builtin_amdgcn_permlanex16(static_cast<int>(own[m]),
                                         static_cast<int>(own[m]), 0x76543210,
                                         static_cast<int>(0xFEDCBA98), false,
                                         false));
        const uint32_t hi = half ? other : own[m];
        const uint32_t lo = half ? own[m] : other;
        planar_codes[m] = qwen4exp_q8p::Codes(hi, lo, false);
        planar_codes[4 + m] = qwen4exp_q8p::Codes(hi, lo, true);
      }
      planar_scale = __half2float(qwen4exp_q8p::Scale(scale_bits));
      if constexpr (token_tiles >= 2)
        __builtin_amdgcn_sched_barrier(0);
    }
    const auto* w = weights + min(first_row + sub, rows - 1) * blocks + kb;
    const float scale = planar ? planar_scale : __half2float(w->d);
    float scales[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      scales[i] = __shfl(scale, 2 * i + half, 32);
    float bias[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      bias[i] = __fmul_rn(scales[i], -12582912.0f);
    Int4 codes[4];
#pragma unroll
    for (int part = 0; part < 4; ++part)
      codes[part] = planar ? Int4{planar_codes[2 * part],
                                  planar_codes[2 * part + 1], 0, 0}
                           : Int4{get_int_b2(w->qs, 2 * part),
                                  get_int_b2(w->qs, 2 * part + 1), 0, 0};
#pragma unroll
    for (int tile = 0; tile < token_tiles; ++tile) {
      const int token = ragged && tile == token_tiles - 1
                            ? min(tile * 16 + sub, tokens - 1)
                            : tile * 16 + sub;
      const auto* x = input + token * input_stride + kb;
      const float x_scale = planar ? planar_xs[planar ? tile : 0]
                                   : __low2float(x->ds);
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        const Int4 values =
            planar ? Int4{planar_x[planar ? tile : 0][2 * part],
                          planar_x[planar ? tile : 0][2 * part + 1], 0, 0}
                   : Int4{get_int_b4(x->qs, 2 * part),
                          get_int_b4(x->qs, 2 * part + 1), 0, 0};
        Int8 dots = start;
        dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, codes[part], true, values, dots, false);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc[tile][part][i] =
              __fmaf_rn(x_scale, scaled(scales[i], dots[i], bias[i]),
                        acc[tile][part][i]);
      }
    }
    if constexpr (packed) {
      const auto* x = input + packed_token * input_stride + kb;
      const float x_scale = planar ? planar_pxs : __low2float(x->ds);
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        const int part = 2 * pair + odd;
        const Int4 two_parts = {codes[2 * pair][0], codes[2 * pair][1],
                                codes[2 * pair + 1][0],
                                codes[2 * pair + 1][1]};
        const int a0 = planar ? planar_px[planar && packed ? 2 * pair : 0]
                              : get_int_b4(x->qs, 2 * part);
        const int a1 = planar ? planar_px[planar && packed ? 2 * pair + 1 : 0]
                              : get_int_b4(x->qs, 2 * part + 1);
        const Int4 values = odd ? Int4{0, 0, a0, a1} : Int4{a0, a1, 0, 0};
        Int8 dots = start;
        dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, two_parts, true, values, dots, false);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc_packed[pair][i] =
              __fmaf_rn(x_scale, scaled(scales[i], dots[i], bias[i]),
                        acc_packed[pair][i]);
      }
    }
  }
  // Reuse the 32 KiB transpose for each token tile. One thread reduces each
  // output in the original lane-zero tree, avoiding duplicate wave sums.
#pragma unroll
  for (int tile = 0; tile < token_tiles + packed; ++tile) {
    if (tile < token_tiles) {
#pragma unroll
      for (int part = 0; part < 4; ++part) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int out = sub * 16 + 2 * i + half;
          const int swizzle = (out ^ (out >> 4)) & 31;
          partial[out * 32 + ((wave * 4 + part) ^ swizzle)] =
              acc[tile][part][i];
        }
      }
    } else {
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int out = sub % 8 * 16 + 2 * i + half;
          const int swizzle = (out ^ (out >> 4)) & 31;
          partial[out * 32 + ((wave * 4 + 2 * pair + odd) ^ swizzle)] =
              acc_packed[pair][i];
        }
      }
    }
    __syncthreads();
    const int out = threadIdx.x;
    const int swizzle = (out ^ (out >> 4)) & 31;
    float sums[32];
#pragma unroll
    for (int i = 0; i < 32; ++i)
      sums[i] = partial[out * 32 + (i ^ swizzle)];
#pragma unroll
    for (int delta = 16; delta; delta /= 2) {
#pragma unroll
      for (int i = 0; i < delta; ++i)
        sums[i] = __fadd_rn(sums[i], sums[i + delta]);
    }
    const int row = first_row + out % 16;
    const int token = tile * 16 + out / 16;
    if (row < rows && ((!ragged && !packed) || token < tokens))
      output[token * rows + row] = sums[0];
    __syncthreads();
  }
}

typedef float (*vec_dot_q_hip_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_hip_t get_vec_dot_q_hip(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        // The routed experts of Unsloth's low-bit Qwen4-35B-A3B files.
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

template<ggml_type type, int c_rows_per_block, bool gated = false>
__launch_bounds__(mmvq_moe_max_batch(type) * (gated ? 64 : 32),
                  1) static __global__
    void mul_mat_vec_q_moe(const void* __restrict__ weights,
                           const void* __restrict__ vy,
                           const int32_t* __restrict__ ids,
                           float* __restrict__ dst, const uint32_t ncols_x,
                           const uint32_t nrows_x, const uint32_t stride_row_x,
                           const uint32_t stride_col_y,
                           const uint32_t stride_col_dst,
                           const uint32_t stride_channel_x,
                           const uint32_t stride_channel_dst,
                           const uint32_t ncols_dst, const uint32_t ids_stride,
                           const void* __restrict__ up_weights = nullptr,
                           const int32_t* __restrict__ dst_slots = nullptr,
                           MoeDownQ8 down_q8 = {}) {
  constexpr int qk = ggml_hip_type_traits<type>::qk;
  constexpr int qi = ggml_hip_type_traits<type>::qi;
  constexpr int vdr = get_vdr_mmvq(type);
  constexpr int warp_size = 32;

  constexpr vec_dot_q_hip_t vec_dot_q_hip = get_vec_dot_q_hip(type);

  const bool is_up = gated && threadIdx.y != 0;
  const uint32_t token_idx =
      gated ? 0 : blockIdx.z * blockDim.y + threadIdx.y;
  const void* vx = is_up ? up_weights : weights;
  const int row0 = c_rows_per_block * blockIdx.x;
  const int blocks_per_row_x = ncols_x / qk;
  constexpr int blocks_per_iter = vdr * warp_size / qi;

  const uint32_t channel_dst = blockIdx.y;

  if (token_idx >= ncols_dst) {
    return;
  }

  // Inactive experts still write zero to every output row. The expert ID
  // and its validity are uniform within a wave.
  const int32_t id_raw = ids[channel_dst + token_idx * ids_stride];
  const bool invalid_id = id_raw < 0;
  // Expert-ordered slot rows store to their source slot; the load is issued
  // with the expert's, not after the dot product.
  const uint32_t dst_token = dst_slots ? dst_slots[token_idx] : token_idx;
  const uint32_t channel_x = invalid_id ? 0u : (uint32_t)id_raw;

  const block_q8_1* y = ((const block_q8_1*)vy) + token_idx * stride_col_y;
  uint32_t row_offsets[c_rows_per_block];
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        // A ragged tile reads the last valid row again for its unused lane.
        // Keep the bounds check out of the quantized dot-product loop.
        const uint32_t row = min(uint32_t(row0 + i), nrows_x - 1);
        row_offsets[i] = channel_x*stride_channel_x + row*stride_row_x;
    }

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); !invalid_id && kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_hip(vx, &y[kby], row_offsets[i] + kbx, kqs);
        }
    }

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
    }

    if constexpr (gated) {
      // Separate waves preserve each projection's original dot-product
      // grouping. Combining two accumulators in one wave lets fast-math
      // reassociate their shared input scales.
      __shared__ float values[2][c_rows_per_block];
      if (threadIdx.x < c_rows_per_block) {
        const float value = tmp[threadIdx.x];
        values[is_up][threadIdx.x] = isfinite(value) ? value : 0.0f;
      }
      __syncthreads();
      if (!is_up && threadIdx.x < c_rows_per_block &&
          uint32_t(row0 + threadIdx.x) < nrows_x) {
        const float g = values[0][threadIdx.x];
        const float u = values[1][threadIdx.x];
        dst[channel_dst * stride_channel_dst + row0 + threadIdx.x] =
            (g * (1.0f / (1.0f + __expf(-g)))) * u;
      }
      if (down_q8.y == nullptr) {
        return;
      }
      // The block that completes a 32-row group quantizes it, with
      // quantize_q8_1_by_expert's arithmetic on the stored SwiGLU values.
      static_assert(QK8_1 % c_rows_per_block == 0);
      constexpr uint32_t kArrivals = QK8_1 / c_rows_per_block;
      const uint32_t group = row0 / QK8_1;
      const uint32_t groups = nrows_x / QK8_1;
      uint32_t* counter = down_q8.counters + channel_dst * groups + group;
      __shared__ bool last;
      __threadfence();
      __syncthreads();
      if (threadIdx.x == 0 && threadIdx.y == 0) {
        last = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL,
                                      __HIP_MEMORY_SCOPE_AGENT) ==
               kArrivals - 1;
      }
      __syncthreads();
      if (!last || is_up) {
        return;
      }
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
      const int lane = threadIdx.x;
      const int slots = static_cast<int>(ids_stride);
      const int32_t expert = id_raw;
      int rank = 0;
      for (int base = 0; base < slots; base += 32) {
        const int j = base + lane;
        const int32_t other = j < slots ? ids[j] : 0;
        rank += __popc(static_cast<uint32_t>(__ballot(
            j < slots && (other < expert ||
                          (other == expert && j < int(channel_dst))))));
      }
      if (group == 0 && lane == 0) {
        down_q8.sorted_ids[rank] = expert;
        down_q8.slot_of_rank[rank] = channel_dst;
      }
      const float xi =
          dst[channel_dst * stride_channel_dst + group * QK8_1 + lane];
      float amax = fabsf(xi);
      amax = warp_reduce_max<QK8_1>(amax);
      const float d = amax / 127.0f;
      const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
      const int sumq = warp_reduce_sum<QK8_1>((int)q);
      block_q8_1& yb = down_q8.y[rank * down_q8.y_stride + group];
      yb.qs[lane] = q;
      if (lane == 0) {
        yb.ds = make_half2(d, d * sumq);
        __hip_atomic_store(counter, 0u, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
      }
      return;
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        const float value = tmp[threadIdx.x];
        dst[channel_dst*stride_channel_dst + dst_token*stride_col_dst + row0 + threadIdx.x] =
            isfinite(value) ? value : 0.0f;
    }
}

// The down projection's expert-ordered slot rows (moe_vector_projection's
// by_expert route) as runs: one entry per run of at most kMoeDownRun ranks
// that share an expert, `rank | (length << 16)`, after a count. One block
// covers every rank; entries keep rank order.

static __global__ void group_moe_down_runs(const int32_t* __restrict__ sorted_ids,
                                           int32_t* __restrict__ runs,
                                           int slots) {
  __shared__ int32_t ids[kMoeDownMaxSlots];
  __shared__ int wave_counts[kMoeDownMaxSlots / 32];
  const int rank = threadIdx.x;
  if (rank < slots)
    ids[rank] = sorted_ids[rank];
  __syncthreads();
  const int length = rank < slots ? moe_down_run_length(ids, rank, slots) : 0;
  const int lane = rank % 32;
  const int wave = rank / 32;
  const uint32_t member = static_cast<uint32_t>(__ballot(length != 0));
  if (lane == 0)
    wave_counts[wave] = __popc(member);
  __syncthreads();
  if (rank == 0) {
    int count = 0;
    for (int w = 0; w < static_cast<int>(blockDim.x) / 32; ++w)
      count += wave_counts[w];
    runs[0] = count;
  }
  if (length == 0)
    return;
  int index = __popc(member & ((uint32_t{1} << lane) - 1));
  for (int w = 0; w < wave; ++w)
    index += wave_counts[w];
  runs[1 + index] = rank | (length << 16);
}

static bool is_gfx1151_wave32() {
  const auto& device = ggml_hip_info().devices[ggml_hip_get_device()];
  return device.cc == GGML_HIP_CC_OFFSET_AMD + 0x1151 && device.warp_size == 32;
}

// Four packed bytes per word. q + 96 is in [96,159], so no carry;
// flipping each sign bit then gives the signed byte q - 32.
template<class T>
__device__ __forceinline__ T q6_signed_codes(T codes) {
  return (codes + 0x60606060u) ^ 0x80808080u;
}

// One Q5_K or Q6_K weight row's share of a lane in vec_dot_*_q8_1, decoded
// once for every input of a run. accumulate() loads the input as
// vec_dot_*_q8_1 does and spells out the rounding sequence that
// mul_mat_vec_q_moe's `tmp += vec_dot_*_q8_1(...)` compiles to under
// fast-math (left to the compiler, the unrolled run reassociates it).
template<ggml_type type> struct MoeDownFragment;

template<> struct MoeDownFragment<GGML_TYPE_Q6_K> {
  static constexpr int qi = QI6_K;
  static constexpr int vdr = VDR_Q6_K_Q8_1_MMVQ;
  int vl;
  int vh;
  int8_t scales[4 * (QR6_K - 1) + 1];
  float d;

  __device__ __forceinline__ void load(const void* __restrict__ vbq, int kbx,
                                       int iqs) {
    const block_q6_K* bq6_K = static_cast<const block_q6_K*>(vbq) + kbx;
    const int scale_offset =
        (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    vl = get_int_b2(bq6_K->ql, iqs);
    vh = get_int_b2(bq6_K->qh,
                    (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >>
         vh_shift;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i)
      scales[4 * i] = bq6_K->scales[scale_offset + 4 * i];
    d = bq6_K->d;
  }

  // tmp + d * (d8[0] * p0 + d8[1] * p1) as mul_mat_vec_q_moe<Q6_K>
  // compiles it: d8[0] * p0 rounded, the second product fused, then the
  // scale fused into the running sum.
  template<bool packed = false>
  __device__ __forceinline__ float accumulate(
      float tmp, const block_q8_1* __restrict__ bq8_1, int iqs) const {
    const int bq8_offset =
        2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    float p[QR6_K];
    float d8[QR6_K];
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
      const int u = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
      d8[i] = __low2float(bq8_1[bq8_offset + 2 * i].ds);
      const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
      const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
      const int vi = packed ? static_cast<int>(q6_signed_codes(
                                  static_cast<unsigned>(vil | vih)))
                            : __vsubss4((vil | vih), 0x20202020);
      p[i] = static_cast<float>(ggml_hip_dp4a(vi, u, 0) * scales[4 * i]);
    }
    float sumf = __fmul_rn(d8[0], p[0]);
    sumf = __builtin_fmaf(p[1], d8[1], sumf);
    return __builtin_fmaf(sumf, d, tmp);
  }
};

// One lane's Q8_1 operands for all weight rows of a Q5_K down tile.
struct MoeDownQ5Input {
  half2 ds[QR5_K];
  int u0[QR5_K];
  int u1[QR5_K];

  __device__ __forceinline__ void load(const block_q8_1* row, int iqs) {
    const int offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
      const block_q8_1* block = row + offset + i;
      ds[i] = block->ds;
      const int* q8 = (const int*)block->qs + ((iqs / 2) % 4);
      u0[i] = q8[0];
      u1[i] = q8[4];
    }
  }
};

template<> struct MoeDownFragment<GGML_TYPE_Q5_K> {
  static constexpr int qi = QI5_K;
  static constexpr int vdr = VDR_Q5_K_Q8_1_MMVQ;
  int vl[2];
  int vh[2];
  uint16_t aux[2];
  half2 dm;

  __device__ __forceinline__ void load(const void* __restrict__ vbq, int kbx,
                                       int iqs) {
    const block_q5_K* bq5_K = static_cast<const block_q5_K*>(vbq) + kbx;
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    const int* ql =
        (const int*)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = (const int*)(bq5_K->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
    const uint16_t* scales = (const uint16_t*)bq5_K->scales;
    const int j = bq8_offset / 2;
    if (j < 2) {
      aux[0] = scales[j + 0] & 0x3f3f;
      aux[1] = scales[j + 2] & 0x3f3f;
    } else {
      aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
      aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
    }
    dm = bq5_K->dm;
  }

  // tmp + (dm.x * sumf_d - dm.y * sumf_m) as mul_mat_vec_q_moe<Q5_K>
  // compiles it: each sum's first product rounded and the second fused,
  // then dm.x * sumf_d and -dm.y * sumf_m fused into the running sum in turn.
  __device__ __forceinline__ float accumulate(float tmp,
                                              const MoeDownQ5Input& x) const {
    const uint8_t* sc = (const uint8_t*)aux;
    const uint8_t* m = sc + 2;
    float pd[QR5_K];
    float pm[QR5_K];
    float d8[QR5_K];
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
      d8[i] = __low2float(x.ds[i]);
      const int u0 = x.u0[i];
      const int u1 = x.u1[i];
      const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
      const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
      const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
      const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
      const int dot1 = ggml_hip_dp4a(vl0i | vh0i, u0,
                                     ggml_hip_dp4a(vl1i | vh1i, u1, 0));
      const int dot2 = ggml_hip_dp4a(0x01010101, u0,
                                     ggml_hip_dp4a(0x01010101, u1, 0));
      pd[i] = static_cast<float>(dot1 * sc[i]);
      pm[i] = static_cast<float>(dot2 * m[i]);
    }
    float sumf_d = __fmul_rn(d8[0], pd[0]);
    sumf_d = __builtin_fmaf(d8[1], pd[1], sumf_d);
    float sumf_m = __fmul_rn(d8[0], pm[0]);
    sumf_m = __builtin_fmaf(d8[1], pm[1], sumf_m);
    const float2 dmf = __half22float2(dm);
    tmp = __builtin_fmaf(sumf_d, dmf.x, tmp);
    return __builtin_fmaf(-sumf_m, dmf.y, tmp);
  }
};

// The down projection over expert runs (group_moe_down_runs): a wave decodes
// its `wave_rows` weight rows once per run and walks the run's slots. Each
// slot keeps mul_mat_vec_q_moe's arithmetic: the lane's vec_dot partials in
// kbx order from zero, one 32-lane reduction, nonfinite sums stored as zero.
// Inactive slots (negative expert ids, ranked first) are stored as zero.
template<ggml_type type, int wave_rows, int iters, int stage = 0,
         bool pipeline_q5 = false, bool masks = false>
__launch_bounds__(256) static __global__
    void mul_mat_vec_moe_down_runs(const void* __restrict__ weights,
                                   const block_q8_1* __restrict__ input,
                                   const int32_t* __restrict__ sorted_ids,
                                   const int32_t* __restrict__ slot_of_rank,
                                   const int32_t* __restrict__ runs,
                                   float* __restrict__ dst, int k, int rows,
                                   int input_stride) {
  using Fragment = MoeDownFragment<type>;
  constexpr int qk = ggml_hip_type_traits<type>::qk;
  constexpr int qi = Fragment::qi;
  constexpr int vdr = Fragment::vdr;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * wave_rows;
  // Staged: each wave copies its rows (contiguous in memory) into LDS with
  // wide coalesced loads, then the fragments read from LDS. Only the load
  // path changes; the arithmetic is the same.
  using Block = std::conditional_t<type == GGML_TYPE_Q5_K, block_q5_K, block_q6_K>;
  constexpr int kStageBlocks = iters * blocks_per_iter;
  constexpr int kStageBytes = wave_rows * kStageBlocks * (int)sizeof(Block);
  constexpr int kStageWords =
      kStageBytes % 16 == 0 ? 16 : (kStageBytes % 8 == 0 ? 8 : 4);
  // stage = waves per block when staged, 0 otherwise.
  __shared__ __align__(16) char stage_buf[stage ? stage : 1][stage ? kStageBytes : 1];
  if (!stage && row0 >= rows)
    return;
  const int blocks_per_row = k / qk;
  const int kqs = vdr * (lane % (qi / vdr));
  const int count = runs[0];
  for (int entry = blockIdx.y; entry < count; entry += gridDim.y) {
    int rank0, length, expert;
    unsigned long long remaining = 0;
    if constexpr (masks) {
      const int4 rec = reinterpret_cast<const int4*>(runs)[1 + entry];
      expert = rec.x;
      rank0 = rec.y;
      remaining = uint32_t(rec.z) | (uint64_t(uint32_t(rec.w)) << 32);
      length = expert < 0 ? 1 : __popcll(remaining);
    } else {
      const int packed = runs[1 + entry];
      rank0 = packed & 0xFFFF;
      length = packed >> 16;
      expert = sorted_ids[rank0];
    }
    if (expert < 0) {
      for (int s = 0; s < length; ++s) {
        if (lane < wave_rows && row0 + lane < rows)
          dst[(masks ? rank0 : slot_of_rank[rank0 + s]) * rows + row0 + lane] = 0.0f;
      }
      continue;
    }
    // Overlap the first slot's input reads with staging the weights. Only
    // the one-iteration tile has all its K operands in this one fragment.
    MoeDownQ5Input x;
    if constexpr (pipeline_q5) {
      static_assert(type == GGML_TYPE_Q5_K && iters == 1 && stage);
      const int kby = lane / (qi / vdr) * (qk / QK8_1);
      x.load(input + rank0 * input_stride + kby, kqs);
      __builtin_amdgcn_sched_barrier(0);
    }
    Fragment w[iters][wave_rows];
    if constexpr (stage) {
      const int valid = max(0, min(wave_rows, rows - row0));
      char* buf = stage_buf[threadIdx.y];
      if (valid > 0) {
        const char* src = static_cast<const char*>(weights) +
                          (size_t)(expert * rows + row0) * blocks_per_row *
                              sizeof(Block);
        const int bytes = valid * kStageBlocks * (int)sizeof(Block);
        if constexpr (pipeline_q5) {
          // Only full tiles use this path. Issue all 88 vectors before
          // waiting on any of them; the last 24 never cross the tile.
          static_assert(kStageBytes == 88 * sizeof(int4));
          const auto* from = reinterpret_cast<const int4*>(src);
          auto* to = reinterpret_cast<int4*>(buf);
          const int4 a = from[lane];
          const int4 b = from[lane + 32];
          int4 c;
          if (lane < 24)
            c = from[lane + 64];
          __builtin_amdgcn_sched_barrier(0);
          to[lane] = a;
          to[lane + 32] = b;
          if (lane < 24)
            to[lane + 64] = c;
        } else if constexpr (kStageWords == 16) {
          for (int o = lane * 16; o < bytes; o += 32 * 16)
            *reinterpret_cast<int4*>(buf + o) =
                *reinterpret_cast<const int4*>(src + o);
        } else if constexpr (kStageWords == 8) {
          for (int o = lane * 8; o < bytes; o += 32 * 8)
            *reinterpret_cast<int2*>(buf + o) =
                *reinterpret_cast<const int2*>(src + o);
        } else {
          for (int o = lane * 4; o < bytes; o += 32 * 4)
            *reinterpret_cast<int*>(buf + o) =
                *reinterpret_cast<const int*>(src + o);
        }
      }
      __syncthreads();
      if (valid > 0) {
#pragma unroll
        for (int it = 0; it < iters; ++it) {
          const int kbx = lane / (qi / vdr) + it * blocks_per_iter;
#pragma unroll
          for (int r = 0; r < wave_rows; ++r)
            w[it][r].load(buf, min(r, valid - 1) * kStageBlocks + kbx, kqs);
        }
      }
      __syncthreads();
      if (valid <= 0)
        continue;
    } else {
#pragma unroll
      for (int it = 0; it < iters; ++it) {
        const int kbx = lane / (qi / vdr) + it * blocks_per_iter;
#pragma unroll
        for (int r = 0; r < wave_rows; ++r) {
          // A ragged tile reads the last valid row again for its unused lane.
          const int row = min(row0 + r, rows - 1);
          w[it][r].load(weights, (expert * rows + row) * blocks_per_row + kbx,
                        kqs);
        }
      }
    }
    for (int s = 0; s < length; ++s) {
      const int rank = masks ? __ffsll(remaining) - 1 : rank0 + s;
      if constexpr (masks)
        remaining &= remaining - 1;
      const block_q8_1* y = input + rank * input_stride;
      // The per-slot kernel's first step fuses into a literal +0.0f.
      float tmp[wave_rows];
#pragma unroll
      for (int r = 0; r < wave_rows; ++r)
        tmp[r] = Q8Materialize(0.0f);
#pragma unroll
      for (int it = 0; it < iters; ++it) {
        const int kbx = lane / (qi / vdr) + it * blocks_per_iter;
        const int kby = kbx * (qk / QK8_1);
        if constexpr (type == GGML_TYPE_Q5_K) {
          if (!pipeline_q5 || s != 0)
            x.load(&y[kby], kqs);
        }
#pragma unroll
        for (int r = 0; r < wave_rows; ++r) {
          if constexpr (type == GGML_TYPE_Q5_K)
            tmp[r] = w[it][r].accumulate(tmp[r], x);
          else if constexpr (wave_rows == 8 && !stage)
            tmp[r] = w[it][r].template accumulate<true>(tmp[r], &y[kby], kqs);
          else
            tmp[r] = w[it][r].accumulate(tmp[r], &y[kby], kqs);
        }
      }
#pragma unroll
      for (int r = 0; r < wave_rows; ++r)
        tmp[r] = warp_reduce_sum<32>(tmp[r]);
      if (lane < wave_rows && row0 + lane < rows) {
        const float value = tmp[lane];
        dst[(masks ? rank : slot_of_rank[rank]) * rows + row0 + lane] =
            isfinite(value) ? value : 0.0f;
      }
    }
  }
}

constexpr int kMoeDownWidth = 512;  // K of the rows the runs take

template<ggml_type type, int wave_rows, int waves, bool stage = false>
static void launch_moe_down_runs(const void* weights, const block_q8_1* input,
                                 const int32_t* sorted_ids,
                                 const int32_t* slot_of_rank,
                                 int32_t* runs, float* output, int k,
                                 int rows, int slots, int input_stride,
                                 int grid_y, hipStream_t stream,
                                 bool runs_ready) {
  if (!runs_ready)
    group_moe_down_runs<<<1, (slots + 31) / 32 * 32, 0, stream>>>(
        sorted_ids, runs, slots);
  constexpr int qi = MoeDownFragment<type>::qi;
  constexpr int vdr = MoeDownFragment<type>::vdr;
  // One width, so one pass count per type: two passes over Q5_K rows spill.
  constexpr int iters = kMoeDownWidth / ggml_hip_type_traits<type>::qk /
                        (vdr * 32 / qi);
  static_assert(iters * (vdr * 32 / qi) * ggml_hip_type_traits<type>::qk ==
                kMoeDownWidth);
  GGML_ASSERT(k == kMoeDownWidth);
  const dim3 grid((rows + wave_rows * waves - 1) / (wave_rows * waves),
                  grid_y);
  const dim3 block(32, waves);
  mul_mat_vec_moe_down_runs<type, wave_rows, iters, stage ? waves : 0>
      <<<grid, block, 0, stream>>>(weights, input, sorted_ids, slot_of_rank,
                                   runs, output, k, rows, input_stride);
}

// Experiment knob (tests/benches): -1 picks the route, 0 forces the per-slot
// kernel, otherwise (staged << 12) | (wave_rows << 8) | (waves << 4) |
// grid_y_shift. Eight-row waves are for Q6_K only: they spill on Q5_K.
int g_moe_down_route = -1;

bool mul_mat_vec_moe_down_runs_dispatch(
    const void* weights, ggml_type type, const block_q8_1* input,
    const int32_t* sorted_ids, const int32_t* slot_of_rank, int32_t* runs,
    float* output, int k, int rows, int slots, int input_stride,
    hipStream_t stream, bool runs_ready) {
  if ((type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q6_K) ||
      k != kMoeDownWidth || slots > kMoeDownMaxSlots || slots >= (1 << 16))
    return false;
  int route = g_moe_down_route;
  if (route == 0)
    return false;
  if (route < 0) {
    // Below 16 slots the per-slot kernel is as fast. Q5_K benefits from
    // staging through LDS. For short Q6_K runs, two waves of eight rows
    // amortize the input loads without staging the weights.
    if (slots < 16)
      return false;
    if (type == GGML_TYPE_Q5_K && runs_ready && rows == 2048 && slots <= 64 &&
        input_stride == 512 / QK8_1 && is_gfx1151_wave32()) {
      constexpr int wave_rows = 4;
      constexpr int waves = 2;
      const dim3 grid(rows / (wave_rows * waves), slots);
      mul_mat_vec_moe_down_runs<GGML_TYPE_Q5_K, wave_rows, 1, waves, true>
          <<<grid, dim3(32, waves), 0, stream>>>(weights, input, sorted_ids,
                                                 slot_of_rank, runs, output, k,
                                                 rows, input_stride);
      return true;
    }
    if (type == GGML_TYPE_Q5_K)
      route = (1 << 12) | (4 << 8) | (2 << 4);
    else if (rows == 2048 && slots <= 64 && is_gfx1151_wave32())
      route = (8 << 8) | (2 << 4);
    else
      route = (4 << 8) | (8 << 4);
  }
  const bool staged = (route >> 12) & 1;
  const int wave_rows = (route >> 8) & 0xF;
  const int waves = (route >> 4) & 0xF;
  const int shift = route & 0xF;
  const int grid_y = std::max(1, std::min(slots, 64) >> shift);
#define MOE_DOWN_RUNS(T, R, W)                                              \
  if (type == T && wave_rows == R && waves == W) {                          \
    if (staged)                                                             \
      launch_moe_down_runs<T, R, W, true>(weights, input, sorted_ids,       \
                                          slot_of_rank, runs, output, k,    \
                                          rows, slots, input_stride,        \
                                          grid_y, stream, runs_ready);      \
    else                                                                    \
      launch_moe_down_runs<T, R, W>(weights, input, sorted_ids,             \
                                    slot_of_rank, runs, output, k, rows,    \
                                    slots, input_stride, grid_y, stream,    \
                                    runs_ready);                            \
    return true;                                                            \
  }
  MOE_DOWN_RUNS(GGML_TYPE_Q6_K, 4, 2)
  MOE_DOWN_RUNS(GGML_TYPE_Q6_K, 4, 8)
  MOE_DOWN_RUNS(GGML_TYPE_Q6_K, 8, 2)
  MOE_DOWN_RUNS(GGML_TYPE_Q5_K, 4, 2)
  MOE_DOWN_RUNS(GGML_TYPE_Q5_K, 4, 8)
#undef MOE_DOWN_RUNS
  GGML_ABORT("unsupported down run route");
}

// Keep activations in slot order and walk the masks RouterFused already
// computed. Each wave reuses its weight fragments for all matching slots.
extern "C" int qwen4exp_mmq_moe_down_vec_masks(
    int type, const void* w, const float* x, void* scratch, const int32_t* groups,
    float* out, int slots, hipStream_t stream) {
  if ((type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q6_K) || slots < 32 ||
      slots > 64 || slots % 8 != 0 || !is_gfx1151_wave32())
    return -1;
  if (qwen4exp_mmq_quantize_q8_1(x, scratch, slots, 512, stream) != 0)
    return -2;
  const auto* q = static_cast<const block_q8_1*>(scratch);
  if (type == GGML_TYPE_Q5_K)
    mul_mat_vec_moe_down_runs<GGML_TYPE_Q5_K, 4, 1, 2, true, true>
        <<<dim3(256, slots), dim3(32, 2), 0, stream>>>(
            w, q, nullptr, nullptr, groups, out, 512, 2048, 512 / QK8_1);
  else
    mul_mat_vec_moe_down_runs<GGML_TYPE_Q6_K, 8, 2, 0, false, true>
        <<<dim3(128, slots), dim3(32, 2), 0, stream>>>(
            w, q, nullptr, nullptr, groups, out, 512, 2048, 512 / QK8_1);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

// Keep one anchor per expert and a slot mask for each token. Duplicate
// experts share their weights; inactive slots still get explicit zeroes.
// Two anchor lists follow the groups, each a count and then its anchors in
// ascending order: list 0 holds the inactive slots and the groups the first
// launch computes, list 1 (split launches only) the groups with one active
// token. One block of at most kMoeGroupAnchors threads covers every anchor.
constexpr int kMoeGroupAnchors = 256;

static __global__ void group_moe_slots(const int32_t* ids, int32_t* groups,
                                       int tokens, int experts_used,
                                       bool split) {
  const int anchors = tokens * experts_used;
  const int anchor = threadIdx.x;
  // The scans below read the routing from LDS, not one dependent global
  // load per step.
  __shared__ int32_t routed[kMoeGroupAnchors];
  if (anchor < anchors)
    routed[anchor] = ids[anchor];
  __syncthreads();
  int list = -1;
  if (anchor < anchors) {
    const int expert = routed[anchor];
    int32_t* group = groups + anchor * (tokens + 1);
    group[0] = -1;
    if (expert < 0) {
      group[0] = -2;
      list = 0;
    } else {
      bool leader = true;
#pragma unroll 8
      for (int i = 0; i < anchor; ++i)
        leader &= routed[i] != expert;
      if (leader) {
        group[0] = expert;
        int active = 0;
        for (int t = 0; t < tokens; ++t) {
          uint32_t slots = 0;
          for (int j = 0; j < experts_used; ++j)
            if (routed[t * experts_used + j] == expert)
              slots |= uint32_t{1} << j;
          group[t + 1] = static_cast<int32_t>(slots);
          active += slots != 0;
        }
        list = split && active == 1 ? 1 : 0;
      }
    }
  }
  // Each list keeps its anchors in ascending order: a rank is the members
  // in lower lanes of this wave plus the members of lower waves.
  __shared__ int wave_counts[2][kMoeGroupAnchors / 32];
  const int lane = anchor % 32;
  const int wave = anchor / 32;
  const uint32_t member[2] = {static_cast<uint32_t>(__ballot(list == 0)),
                              static_cast<uint32_t>(__ballot(list == 1))};
  if (lane == 0) {
    wave_counts[0][wave] = __popc(member[0]);
    wave_counts[1][wave] = __popc(member[1]);
  }
  __syncthreads();
  int32_t* lists = groups + anchors * (tokens + 1);
  const int waves = blockDim.x / 32;
  if (anchor == 0) {
    int counts[2] = {};
    for (int w = 0; w < waves; ++w) {
      counts[0] += wave_counts[0][w];
      counts[1] += wave_counts[1][w];
    }
    lists[0] = counts[0];
    lists[anchors + 1] = counts[1];
  }
  if (list < 0)
    return;
  int rank = __popc(member[list] & ((uint32_t{1} << lane) - 1));
  for (int w = 0; w < wave; ++w)
    rank += wave_counts[list][w];
  lists[list * (anchors + 1) + 1 + rank] = anchor;
}


// At most 3 * 10 slots on the tuned shapes, one ballot per wave.
// Wider batches amortize a separate grouping launch.
constexpr int kVoteTokens = 3;

template<ggml_type type, int tokens, bool single_request = false,
         bool reuse = false, bool coupled = false>
__launch_bounds__(64) static __global__
    void mul_mat_vec_moe_grouped(const void* __restrict__ gate,
                                 const void* __restrict__ up,
                                 const block_q8_1* __restrict__ input,
                                 const int32_t* __restrict__ groups,
                                 const int32_t* __restrict__ list,
                                 float* __restrict__ output, int k, int rows,
                                 int experts_used, int input_stride) {
  constexpr int qk = ggml_hip_type_traits<type>::qk;
  constexpr int qi = ggml_hip_type_traits<type>::qi;
  constexpr int vdr = get_vdr_mmvq(type);
  constexpr int blocks_per_iter = vdr * 32 / qi;
  constexpr auto dot = get_vec_dot_q_hip(type);
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const bool is_up = tid >= 32;
  const int row0 = blockIdx.x * 2;
  if constexpr (coupled) {
    static_assert(reuse && !single_request);
    k = 2048;
    rows = 512;
    experts_used = 8;
  }
  constexpr bool vote = reuse && tokens <= kVoteTokens;
  const int listed = list != nullptr ? list[0] : static_cast<int>(gridDim.y);
  for (int entry = blockIdx.y; entry < listed; entry += gridDim.y) {
  const int anchor = list != nullptr ? list[1 + entry] : entry;
  // The vote path receives raw IDs, not the precomputed group records.
  const int32_t* group = groups + anchor * (vote ? 1 : tokens + 1);
  const int expert = group[0];
  if (expert < 0) {
    if (!single_request && (vote || expert == -2) && tid < 2 && row0 + tid < rows)
      output[anchor * rows + row0 + tid] = 0.0f;
    continue;
  }

  constexpr bool split = type == GGML_TYPE_Q4_K && tokens >= 3 && !reuse;
  constexpr int columns = single_request ? 1 : tokens;
  int token = 0;
  if constexpr (split) {
    int active = 0;
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
      if (group[t + 1] != 0) {
        ++active;
        token = t;
      }
    }
    if (single_request ? active != 1 : active <= 1)
      continue;
  }
  const void* weights = is_up ? up : gate;
  const int blocks_per_row = k / qk;
  uint32_t slots[columns];
  if constexpr (vote) {
    const int count = tokens * experts_used;
    const int id = groups[min(lane, count - 1)];
    const uint32_t matches = __ballot(lane < count && id == expert);
    // Only the first occurrence owns the output, including duplicate slots.
    if (__ffs(matches) != anchor + 1)
      return;
#pragma unroll
    for (int t = 0; t < tokens; ++t)
      slots[t] = (matches >> (t * experts_used)) & ((1u << experts_used) - 1);
  } else {
#pragma unroll
    for (int t = 0; t < columns; ++t)
      slots[t] = static_cast<uint32_t>(group[(single_request ? token : t) + 1]);
  }
  float sum[columns][2] = {};
  for (int kb = lane / (qi / vdr); kb < blocks_per_row; kb += blocks_per_iter) {
    const int kqs = vdr * (lane % (qi / vdr));
    if constexpr (reuse || (split && !single_request)) {
      // The unsplit list includes experts used by just one token. Load
      // both rows once, outside the per-token branches, even for Q5_K.
      using Fragment = std::conditional_t<type == GGML_TYPE_Q4_K,
                                          Q4MoeFragment, Q5MoeFragment<coupled>>;
      // Normally each wave takes two adjacent rows of one projection. At
      // 512 x 2048 it takes both projections of one row instead: Accumulate
      // fixes both FMA chains, so they can share the input without LDS.
      const int first = coupled ? row0 + tid / 32 : row0;
      const int second = coupled ? first : min(row0 + 1, rows - 1);
      const Fragment w0(coupled ? gate : weights,
                        (expert * rows + first) * blocks_per_row + kb, kqs);
      const Fragment w1(coupled ? up : weights,
                        (expert * rows + second) * blocks_per_row + kb, kqs);
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
        const auto* x = input + t * input_stride + kb * (qk / QK8_1);
        if constexpr (reuse) {
          sum[t][0] = w0.Accumulate(sum[t][0], x, kqs);
          sum[t][1] = w1.Accumulate(sum[t][1], x, kqs);
        } else {
          sum[t][0] += w0.Dot(x, kqs);
          sum[t][1] += w1.Dot(x, kqs);
        }
      }
    } else if constexpr (type == GGML_TYPE_Q5_K && !single_request) {
      // Each row's fragment is decoded once for every token of the group.
      const Q5MoeFragment<false> w0(
          weights, (expert * rows + row0) * blocks_per_row + kb, kqs);
      const Q5MoeFragment<false> w1(
          weights, (expert * rows + min(row0 + 1, rows - 1)) * blocks_per_row + kb,
          kqs);
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
        const auto* x = input + t * input_stride + kb * (qk / QK8_1);
        sum[t][0] += w0.Dot(x, kqs);
        sum[t][1] += w1.Dot(x, kqs);
      }
    } else if constexpr (type == GGML_TYPE_Q8_0 && !single_request) {
      // Each row's weights are loaded once for every token of the group
      // (vec_dot_q8_0_q8_1's integer dot and scales per token).
      int v[2][vdr];
      float d0[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const block_q8_0* b = static_cast<const block_q8_0*>(weights) +
                              (expert * rows + min(row0 + r, rows - 1)) *
                                  blocks_per_row +
                              kb;
#pragma unroll
        for (int i = 0; i < vdr; ++i)
          v[r][i] = get_int_b2(b->qs, kqs + i);
        d0[r] = b->d;
      }
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
        const block_q8_1* x = input + t * input_stride + kb * (qk / QK8_1);
        int u[vdr];
#pragma unroll
        for (int i = 0; i < vdr; ++i)
          u[i] = get_int_b4(x->qs, kqs + i);
        const float d1 = __low2half(x->ds);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          int sumi = 0;
#pragma unroll
          for (int i = 0; i < vdr; ++i)
            sumi = ggml_hip_dp4a(v[r][i], u[i], sumi);
          // The rounding the generic route compiles to: the row scale
          // times the integer sum, then one FMA with the input scale.
          sum[t][r] =
              __builtin_fmaf(d0[r] * static_cast<float>(sumi), d1, sum[t][r]);
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
#pragma unroll
        for (int r = 0; r < 2; ++r)
          sum[t][r] += dot(
              weights,
              input + (single_request ? token : t) * input_stride +
                  kb * (qk / QK8_1),
              (expert * rows + min(row0 + r, rows - 1)) * blocks_per_row + kb,
              kqs);
      }
    }
  }

  if constexpr (coupled) {
    // One entry per block (the list can only shorten the anchor grid).
    const int row = row0 + tid / 32;
#pragma unroll
    for (int t = 0; t < columns; ++t) {
      if (slots[t] == 0)
        continue;
      const float gate_sum = warp_reduce_sum<32>(sum[t][0]);
      const float up_sum = warp_reduce_sum<32>(sum[t][1]);
      if (lane == 0) {
        const float g = isfinite(gate_sum) ? gate_sum : 0.0f;
        const float u = isfinite(up_sum) ? up_sum : 0.0f;
        const float value = (g * (1.0f / (1.0f + __expf(-g)))) * u;
        for (uint32_t bits = slots[t]; bits; bits &= bits - 1) {
          const int slot = __ffs(static_cast<int>(bits)) - 1;
          output[(t * experts_used + slot) * rows + row] = value;
        }
      }
    }
    return;
  }
  // Other shapes keep the two projections in separate waves.
  __shared__ float values[columns][2][2];
#pragma unroll
  for (int t = 0; t < columns; ++t) {
    if (slots[t] == 0)
      continue;
#pragma unroll
    for (int r = 0; r < 2; ++r)
      sum[t][r] = warp_reduce_sum<32>(sum[t][r]);
    if (lane < 2)
      values[t][is_up][lane] = isfinite(sum[t][lane]) ? sum[t][lane] : 0.0f;
  }
  __syncthreads();
  if (!is_up && lane < 2 && row0 + lane < rows) {
#pragma unroll
    for (int t = 0; t < columns; ++t) {
      if (slots[t] == 0)
        continue;
      const float g = values[t][0][lane];
      const float u = values[t][1][lane];
      uint32_t bits = slots[t];
      while (bits) {
        const int slot = __ffs(static_cast<int>(bits)) - 1;
        output[((single_request ? token : t) * experts_used + slot) * rows +
               row0 + lane] =
            (g * (1.0f / (1.0f + __expf(-g)))) * u;
        bits &= bits - 1;
      }
    }
  }
  // The next listed group rewrites values.
  __syncthreads();
  }
}

// Group equal experts across the complete request batch. Each distinct token
// appears once; its mask retains duplicate output slots. Experts shared by
// 2..8 tokens append a multi-token group, experts one token uses append a
// single-token group. The append order affects scheduling only: no two groups
// write the same output element.
static __global__ void group_moe_batch_split(const int32_t* ids,
                                             int32_t* storage, int tokens,
                                             int experts_used) {
  const int anchor = blockIdx.x * blockDim.x + threadIdx.x;
  if (anchor >= tokens * experts_used)
    return;
  moe_batch_split_anchor(ids, storage, tokens, experts_used, anchor);
}


template<ggml_type type, int tokens = 2>
static void launch_moe_grouped(const void* gate, const void* up,
                               const block_q8_1* input, const int32_t* groups,
                               float* output, int k, int rows, int n_tokens,
                               int experts_used, int input_stride,
                               hipStream_t stream, bool reuse = false) {
  if (n_tokens == tokens) {
    const int anchors = tokens * experts_used;
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
      if (reuse) {
        const dim3 grid((rows + 1) / 2, anchors);
        const auto* list = tokens <= kVoteTokens ? nullptr
                                                 : groups + anchors * (tokens + 1);
        if (k == 2048 && rows == 512 && experts_used == 8) {
          mul_mat_vec_moe_grouped<type, tokens, false, true, true>
              <<<grid, 64, 0, stream>>>(gate, up, input, groups, list, output,
                                        k, rows, experts_used, input_stride);
        } else {
          mul_mat_vec_moe_grouped<type, tokens, false, true>
              <<<grid, 64, 0, stream>>>(gate, up, input, groups, list, output,
                                        k, rows, experts_used, input_stride);
        }
        return;
      }
    }
    // Q4_K splits groups across two launches from three tokens on, so most
    // of a block row per slot would only read a group header and exit. Block
    // rows walk each launch's anchor list instead: forty, since each walks its
    // groups in turn (with two, ~20 each; 8-row verification gate/up 468 ->
    // 443 us). Two tokens keep one block row per slot.
    constexpr bool split = type == GGML_TYPE_Q4_K && tokens >= 3;
    // Q8_0 block rows walk list 0 (the leaders and inactive slots) as well:
    // most anchors of a wide batch repeat an expert and would only exit.
    constexpr bool listed = split || (type == GGML_TYPE_Q8_0 && tokens >= 3);
    constexpr int kListRows = 40;
    const int32_t* lists = listed ? groups + anchors * (tokens + 1) : nullptr;
    const dim3 grid((rows + 1) / 2,
                    listed ? std::min(kListRows, anchors) : anchors);
    mul_mat_vec_moe_grouped<type, tokens><<<grid, 64, 0, stream>>>(
        gate, up, input, groups, lists, output, k, rows, experts_used,
        input_stride);
    if constexpr (split) {
      mul_mat_vec_moe_grouped<type, tokens, true><<<grid, 64, 0, stream>>>(
          gate, up, input, groups, lists + anchors + 1, output, k, rows,
          experts_used, input_stride);
    }
  } else if constexpr (tokens < (type == GGML_TYPE_Q8_0
                                     ? MMVQ_MAX_Q8_0_GATED_BATCH
                                     : MMVQ_MAX_BATCH_SIZE)) {
    launch_moe_grouped<type, tokens + 1>(gate, up, input, groups, output, k,
                                         rows, n_tokens, experts_used,
                                         input_stride, stream, reuse);
  } else {
    GGML_ABORT("invalid gated vector batch width");
  }
}

template <int tokens, bool planar = false>
static void launch_q8(const void* weights, const void* gate, const block_q8_1* input,
                      float* output, int k, int rows, int input_stride, hipStream_t stream) {
    if constexpr (planar) {
      // The ungated routes below, over a planar head. One row's lane
      // arithmetic does not depend on how many of its steps load ahead: a
      // planar head loads a whole K 2560 or 2048 row at once.
      if (tokens == 1 && k == 32 * 8 * 10) {
        mul_mat_vec_q8_ahead<10, true><<<rows, 32, 0, stream>>>(
            weights, input, output, k);
      } else if (tokens == 1 && k == 32 * 8 * 8) {
        mul_mat_vec_q8_ahead<8, true><<<rows, 32, 0, stream>>>(
            weights, input, output, k);
      } else if (tokens == 1 && rows <= 64 && k % (32 * 8 * 20) == 0) {
        mul_mat_vec_q8_ahead<20, true><<<rows, 32, 0, stream>>>(
            weights, input, output, k);
      } else if (tokens == 1 && k % (32 * 8 * 5) == 0) {
        mul_mat_vec_q8_ahead<5, true><<<rows, 32, 0, stream>>>(
            weights, input, output, k);
      } else if (tokens == 1 && k % (32 * 8 * 4) == 0) {
        mul_mat_vec_q8_ahead<4, true><<<rows, 32, 0, stream>>>(
            weights, input, output, k);
      } else if (tokens > 1) {
        mul_mat_vec_q8<tokens, false, 1, false, true, true>
            <<<rows, 32, 0, stream>>>(weights, nullptr, input, output, k, rows,
                                      input_stride);
      } else {
        mul_mat_vec_q8<tokens, false, 1, false, false, true>
            <<<rows, 32, 0, stream>>>(weights, nullptr, input, output, k, rows,
                                      input_stride);
      }
      return;
    }
    if constexpr (tokens == 2 || tokens == 3) {
        if (gate && k == 2048 && rows == 512 && input_stride == 64 &&
            is_gfx1151_wave32()) {
            mul_mat_q8_gate_pair<tokens><<<rows / 2, 128, 0, stream>>>(
                weights, gate, input, output);
            return;
        }
    }
    if (gate && tokens > 1) {
        mul_mat_vec_q8<tokens, true, 1, false, true><<<rows, 32, 0, stream>>>(
            weights, gate, input, output, k, rows, input_stride);
    } else if (gate) {
        mul_mat_vec_q8<tokens, true><<<rows, 32, 0, stream>>>(
            weights, gate, input, output, k, rows, input_stride);
    } else if (tokens == 1 && rows <= 64 && k % (32 * 8 * 20) == 0) {
        // Few rows cannot hide a lane's load latency behind other waves.
        mul_mat_vec_q8_ahead<20><<<rows, 32, 0, stream>>>(weights, input,
                                                          output, k);
    } else if (tokens == 1 && k % (32 * 8 * 5) == 0) {
        // One decode row: five (K 2560) or four (K 6144) of a lane's
        // iterations in flight. The plain loop leaves these row counts
        // waiting on single loads, also from the MALL prefetch.
        mul_mat_vec_q8_ahead<5><<<rows, 32, 0, stream>>>(weights, input,
                                                         output, k);
    } else if (tokens == 1 && k % (32 * 8 * 4) == 0) {
        mul_mat_vec_q8_ahead<4><<<rows, 32, 0, stream>>>(weights, input,
                                                         output, k);
    } else if (tokens > 1) {
        mul_mat_vec_q8<tokens, false, 1, false, true><<<rows, 32, 0, stream>>>(
            weights, nullptr, input, output, k, rows, input_stride);
    } else {
        mul_mat_vec_q8<tokens, false><<<rows, 32, 0, stream>>>(
            weights, nullptr, input, output, k, rows, input_stride);
    }
}

template<int waves, bool has_gate = false>
static void launch_q8_batch(const void* weights, const void* gate,
                            const block_q8_1* input, float* output, int k,
                            int rows, int tokens, int input_stride,
                            hipStream_t stream) {
  if (tokens % 8 != 0) {
    mul_mat_vec_q8<8, has_gate, waves, true>
        <<<rows, 32 * waves, 0, stream>>>(weights, gate, input, output, k, rows,
                                          input_stride, tokens);
  } else {
    mul_mat_vec_q8<8, has_gate, waves><<<rows, 32 * waves, 0, stream>>>(
        weights, gate, input, output, k, rows, input_stride, tokens);
  }
}

template<int token_tiles, bool planar = false>
static void launch_q8_matrix(const void* weights, const block_q8_1* input,
                             float* output, int k, int rows, int tokens,
                             int input_stride, hipStream_t stream) {
  if (tokens > 16 * token_tiles)
    mul_mat_q8_decode_batch<token_tiles, false, false, true, planar>
        <<<(rows + 15) / 16, 256, 0, stream>>>(
            static_cast<const block_q8_0*>(weights), input, output, k, rows,
            input_stride, tokens);
  else if (tokens == 16 * token_tiles)
    mul_mat_q8_decode_batch<token_tiles, false, false, false, planar>
        <<<(rows + 15) / 16, 256, 0, stream>>>(
            static_cast<const block_q8_0*>(weights), input, output, k, rows,
            input_stride, tokens);
  else
    mul_mat_q8_decode_batch<token_tiles, true, false, false, planar>
        <<<(rows + 15) / 16, 256, 0, stream>>>(
            static_cast<const block_q8_0*>(weights), input, output, k, rows,
            input_stride, tokens);
}

int prepare_q8_decode() {
  hipFuncAttributes attributes{};
  return hipFuncGetAttributes(
             &attributes,
             reinterpret_cast<const void*>(mul_mat_vec_q8<1, false>)) ==
                 hipSuccess
             ? 0
             : -2;
}

// Q4_K dense projection (the MTP draft head) of 1..8 rows: each wave reads a
// weight row once and keeps the routed-expert Q4MoeFragment dot, its
// accumulation (Accumulate) and the 32-lane reduction per input, so a row's
// logits do not depend on the batch width.
template<int ncols_dst>
__launch_bounds__(32, 1) static __global__
    void mul_mat_vec_q4k_dense(const void* __restrict__ weights,
                               const block_q8_1* __restrict__ input,
                               float* __restrict__ output,
                               const uint32_t ncols_x, const uint32_t nrows_x,
                               const uint32_t stride_col_y) {
  constexpr int qi = QI4_K;
  constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int blocks_per_row = ncols_x / QK_K;
  const int row_offset = row * blocks_per_row;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum[ncols_dst] = {};
  for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
       kbx += blocks_per_iter) {
    const int kby = kbx * (QK_K / QK8_1);
    const Q4MoeFragment w(weights, row_offset + kbx, kqs);
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j)
      sum[j] = w.Accumulate(sum[j], input + j * stride_col_y + kby, kqs);
  }
#pragma unroll
  for (int j = 0; j < ncols_dst; ++j) {
    sum[j] = warp_reduce_sum<32>(sum[j]);
    if (lane == 0)
      output[j * nrows_x + row] = sum[j];
  }
}

template<int tokens>
static void launch_q4k(const void* weights, const block_q8_1* input,
                       float* output, int k, int rows, int input_stride,
                       hipStream_t stream) {
  mul_mat_vec_q4k_dense<tokens><<<rows, 32, 0, stream>>>(
      weights, input, output, k, rows, input_stride);
}

void mul_mat_vec_q4k_dense_dispatch(const void* weights,
                                    const block_q8_1* input, float* output,
                                    int k, int rows, int tokens,
                                    int input_stride, hipStream_t stream) {
  GGML_ASSERT(k % QK_K == 0 && rows > 0 && tokens >= 1 && tokens <= 8);
  switch (tokens) {
    case 1:
      launch_q4k<1>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 2:
      launch_q4k<2>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 3:
      launch_q4k<3>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 4:
      launch_q4k<4>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 5:
      launch_q4k<5>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 6:
      launch_q4k<6>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 7:
      launch_q4k<7>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 8:
      launch_q4k<8>(weights, input, output, k, rows, input_stride, stream);
      break;
  }
}

// Q6_K dense projection (an output head kept in its GGUF format) of 1..8
// rows: upstream's vec_dot_q6_K_q8_1 per lane and one 32-lane reduction per
// input, so a row's logits do not depend on the batch width. A wave takes
// `wave_rows` adjacent weight rows and loads each input once for all of
// them: past one input the head is bound by input loads, not by weights.
template<int ncols_dst, int wave_rows>
__launch_bounds__(32, 1) static __global__
    void mul_mat_vec_q6k_dense(const void* __restrict__ weights,
                               const block_q8_1* __restrict__ input,
                               float* __restrict__ output,
                               const uint32_t ncols_x, const uint32_t nrows_x,
                               const uint32_t stride_col_y) {
  constexpr int qi = QI6_K;
  constexpr int vdr = VDR_Q6_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int row0 = blockIdx.x * wave_rows;
  const int blocks_per_row = ncols_x / QK_K;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum[wave_rows][ncols_dst] = {};
  // vec_dot_q6_K_q8_1 with the weight decode hoisted out of the input loop:
  // each input keeps its products, sum order and final scale.
  const int iqs = kqs;
  const int bq8_offset =
      2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
  const int scale_offset =
      (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
  const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
  for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
       kbx += blocks_per_iter) {
    const int kby = kbx * (QK_K / QK8_1);
    int vi[wave_rows][QR6_K];
    int sc[wave_rows][QR6_K];
    float d[wave_rows];
#pragma unroll
    for (int r = 0; r < wave_rows; ++r) {
      // Rows past the end decode the last row; their sums are not stored.
      const int row = min(row0 + r, static_cast<int>(nrows_x) - 1);
      const block_q6_K* bq6_K = static_cast<const block_q6_K*>(weights) +
                                row * blocks_per_row + kbx;
      const int vl = get_int_b2(bq6_K->ql, iqs);
      const int vh =
          get_int_b2(bq6_K->qh,
                     (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >>
          vh_shift;
      d[r] = bq6_K->d;
#pragma unroll
      for (int i = 0; i < QR6_K; ++i) {
        sc[r][i] = bq6_K->scales[scale_offset + 4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        vi[r][i] = __vsubss4((vil | vih), 0x20202020);
      }
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
      const block_q8_1* bq8_1 = input + j * stride_col_y + kby;
      int u[QR6_K];
      float d8[QR6_K];
#pragma unroll
      for (int i = 0; i < QR6_K; ++i) {
        u[i] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + 2 * i].ds);
      }
#pragma unroll
      for (int r = 0; r < wave_rows; ++r) {
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
          sumf += d8[i] * (ggml_hip_dp4a(vi[r][i], u[i], 0) * sc[r][i]);
        }
        sum[r][j] += d[r] * sumf;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < wave_rows; ++r) {
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
      sum[r][j] = warp_reduce_sum<32>(sum[r][j]);
      if (lane == 0 && row0 + r < static_cast<int>(nrows_x))
        output[j * nrows_x + row0 + r] = sum[r][j];
    }
  }
}

template<int tokens, int wave_rows>
static void launch_q6k_rows(const void* weights, const block_q8_1* input,
                            float* output, int k, int rows, int input_stride,
                            hipStream_t stream) {
  mul_mat_vec_q6k_dense<tokens, wave_rows>
      <<<(rows + wave_rows - 1) / wave_rows, 32, 0, stream>>>(
          weights, input, output, k, rows, input_stride);
}

template<int tokens>
static void launch_q6k(const void* weights, const block_q8_1* input,
                       float* output, int k, int rows, int input_stride,
                       hipStream_t stream) {
  // Two rows per wave from two inputs on: C4/C8 verification steps of 3-6
  // rows per session ran 2-5% faster in the cost audit; four or eight rows
  // per wave gained less.
  if constexpr (tokens == 1)
    launch_q6k_rows<1, 1>(weights, input, output, k, rows, input_stride, stream);
  else
    launch_q6k_rows<tokens, 2>(weights, input, output, k, rows, input_stride,
                               stream);
}

void mul_mat_vec_q6k_dense_dispatch(const void* weights,
                                    const block_q8_1* input, float* output,
                                    int k, int rows, int tokens,
                                    int input_stride, hipStream_t stream) {
  GGML_ASSERT(k % QK_K == 0 && rows > 0 && tokens >= 1 && tokens <= 8);
  switch (tokens) {
    case 1: launch_q6k<1>(weights, input, output, k, rows, input_stride, stream); break;
    case 2: launch_q6k<2>(weights, input, output, k, rows, input_stride, stream); break;
    case 3: launch_q6k<3>(weights, input, output, k, rows, input_stride, stream); break;
    case 4: launch_q6k<4>(weights, input, output, k, rows, input_stride, stream); break;
    case 5: launch_q6k<5>(weights, input, output, k, rows, input_stride, stream); break;
    case 6: launch_q6k<6>(weights, input, output, k, rows, input_stride, stream); break;
    case 7: launch_q6k<7>(weights, input, output, k, rows, input_stride, stream); break;
    default: launch_q6k<8>(weights, input, output, k, rows, input_stride, stream); break;
  }
}

// Q6_K output head on int8 WMMA for 1..64 caller-quantized rows, after
// Loom's head_q6_k_wmma: one weight pass for a whole verification batch at
// about the DRAM roof. A workgroup of two waves owns 32 head rows. Per half
// super-block, each thread loads half a row's low bits (32 B) and the row's
// high bits (32 B) with 8-byte loads, decodes 64 int8 weights into an LDS
// tile and the row's eight sub-block scales d * sc into LDS; then each wave
// runs one v_wmma_i32_16x16x16_iu8 per 16-value sub-block and 16-input
// group (inputs as the M operand, its 16 head rows as the N operand). The
// integer dot of a sub-block is exact and the float update per input and
// head row is fixed, acc += float(dot) * (d8 * d * sc) in sub-block order,
// so no logit depends on the other inputs of the launch: every batch width
// gives an input its one-input logits bit for bit.
constexpr int kHeadWmmaRows = 32;                 // head rows per workgroup
constexpr int kHeadWmmaStride = 128 / 4 + 4;      // ints per LDS weight row

__device__ __forceinline__ uint2 head_load8(const uint8_t* p) {
  uint2 v;
  __builtin_memcpy(&v, p, sizeof(v));  // 2-byte aligned: one 8-byte load
  return v;
}

template<int groups>
__launch_bounds__(64 * groups) static __global__
    void mul_mat_q6k_head_wmma(const void* __restrict__ weights,
                               const block_q8_1* __restrict__ input,
                               float* __restrict__ output, const int k,
                               const int rows, const int input_stride,
                               const int tokens) {
  using Int4 = __attribute__((ext_vector_type(4))) int;
  using Int8 = __attribute__((ext_vector_type(8))) int;
  __shared__ int lds_w[kHeadWmmaRows * kHeadWmmaStride];
  __shared__ float lds_s[kHeadWmmaRows * 8];
  const int t = threadIdx.x;
  // Waves 2g and 2g + 1 take 16-input group g over the workgroup's two
  // 16-row halves; threads 0..63 load and decode the shared weight tile.
  const int wave = t / 32 % 2;
  const int group = t / 64;
  const bool loader = t < 64;
  const int lane = t % 32;
  const int sub = lane % 16;
  const int half = lane / 16;
  const int row_base = blockIdx.x * kHeadWmmaRows;
  const int halves = 2 * (k / QK_K);
  constexpr int kBlockBytes = 210;  // sizeof(block_q6_K)
  // Loader role: half `part` of LDS row `lrow`.
  const int lrow = t / 2;
  const int part = t % 2;
  const uint8_t* wrow =
      static_cast<const uint8_t*>(weights) +
      static_cast<std::size_t>(min(row_base + lrow, rows - 1)) *
          (k / QK_K) * kBlockBytes;
  // Compute role: the wave's 16 head rows as the N operand.
  const int crow = wave * 16 + sub;
  const block_q8_1* xrow =
      input + min(group * 16 + sub, tokens - 1) * input_stride;
  float acc[8] = {};
  // Weight registers of two half super-blocks: each set is refilled two
  // halves ahead, so two halves' DRAM latency hides behind the WMMAs.
  struct HalfRegs {
    uint2 ql[4], qh[4], sc8;
    __half dh;
  };
  const auto load_half = [&](HalfRegs& r, int step) {
    const uint8_t* blk = wrow + (step / 2) * kBlockBytes;
    const int h = step % 2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      r.ql[j] = head_load8(blk + h * 64 + part * 32 + 8 * j);
      r.qh[j] = head_load8(blk + 128 + h * 32 + 8 * j);
    }
    r.sc8 = head_load8(blk + 192 + h * 8);
    __builtin_memcpy(&r.dh, blk + 208, sizeof(r.dh));
  };
  const auto run_half = [&](HalfRegs& r, int step) {
    // Quarter `part` takes the low nibbles, quarter part + 2 the high
    // ones; values 128h + 32q + l, l = 0..31.
    if (loader) {
      int* dst = lds_w + lrow * kHeadWmmaStride;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int lw =
            static_cast<int>(j % 2 ? r.ql[j / 2].y : r.ql[j / 2].x);
        const int hw =
            static_cast<int>(j % 2 ? r.qh[j / 2].y : r.qh[j / 2].x);
        const int lo = lw & 0x0F0F0F0F;
        const int hi = (lw >> 4) & 0x0F0F0F0F;
        const int hb_lo = ((hw >> (2 * part)) & 0x03030303) << 4;
        const int hb_hi = ((hw >> (2 * part + 4)) & 0x03030303) << 4;
        dst[part * 8 + j] = __vsubss4(lo | hb_lo, 0x20202020);
        dst[(part + 2) * 8 + j] = __vsubss4(hi | hb_hi, 0x20202020);
      }
      const float d = __half2float(r.dh);
      const int s4 = static_cast<int>(part ? r.sc8.y : r.sc8.x);
#pragma unroll
      for (int g = 0; g < 4; ++g)
        lds_s[lrow * 8 + part * 4 + g] =
            d * static_cast<float>(static_cast<int8_t>(s4 >> (8 * g)));
    }
    __syncthreads();
    if (loader && step + 2 < halves)
      load_half(r, step + 2);
    const int kb0 = step * 4;  // Q8_1 blocks of 32 per half super-block
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const int* wsrc = lds_w + crow * kHeadWmmaStride + 4 * g;
      const Int4 w = {wsrc[0], wsrc[1], wsrc[2], wsrc[3]};
      const float ds = lds_s[crow * 8 + g];
      const int q0 = (g % 2) * 4;
      const block_q8_1* x = xrow + kb0 + g / 2;
      const Int4 a = {get_int_b4(x->qs, q0), get_int_b4(x->qs, q0 + 1),
                      get_int_b4(x->qs, q0 + 2), get_int_b4(x->qs, q0 + 3)};
      const float d8_own = __low2float(x->ds);
      const Int8 dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
          true, a, true, w, Int8{}, false);
      // Pairs of inputs past the launch's last skip their scale exchange
      // and update (uniform: `tokens` is the launch's).
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (group * 16 + 2 * i >= tokens)
          break;
        const float d8 = __shfl(d8_own, 2 * i + half, 32);
        acc[i] = __fmaf_rn(static_cast<float>(dots[i]), __fmul_rn(d8, ds),
                           acc[i]);
      }
    }
    __syncthreads();
  };
  HalfRegs even, odd;
  if (loader) {
    load_half(even, 0);
    load_half(odd, 1);
  }
  // halves = 2 * k / QK_K is even.
  for (int step = 0; step < halves; step += 2) {
    run_half(even, step);
    run_half(odd, step + 1);
  }
  const int row = row_base + crow;
  if (row >= rows)
    return;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int token = group * 16 + 2 * i + half;
    if (token < tokens)
      output[static_cast<std::size_t>(token) * rows + row] = acc[i];
  }
}

// A single wave owns 16 output rows and up to 16 inputs. Both half-waves
// read the same packed rows directly, avoiding the LDS tile and barriers.
// Keep the original WMMA operands and one ordered FMA per 16 weights.
__launch_bounds__(32) static __global__
    void mul_mat_q6k_head_wave(const void* __restrict__ weights,
                               const block_q8_1* __restrict__ input,
                               float* __restrict__ output, int k, int rows,
                               int input_stride, int tokens) {
  using Int4 = __attribute__((ext_vector_type(4))) int;
  using Int8 = __attribute__((ext_vector_type(8))) int;
  using UInt4 = __attribute__((ext_vector_type(4))) unsigned;
  const int sub = threadIdx.x % 16;
  const int half = threadIdx.x / 16;
  const int row = blockIdx.x * 16 + sub;
  const auto* w = static_cast<const uint8_t*>(weights) +
                  static_cast<std::size_t>(min(row, rows - 1)) * (k / QK_K) *
                      sizeof(block_q6_K);
  const auto* x = input + min(sub, tokens - 1) * input_stride;
  float acc[8] = {};
#pragma unroll 1
  for (int b = 0; b < k / QK_K; ++b) {
    const auto* block = w + b * sizeof(block_q6_K);
    __half dh;
    __builtin_memcpy(&dh, block + 208, sizeof(dh));
    const float d = __half2float(dh);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint2 scales = head_load8(block + 192 + h * 8);
      UInt4 low[4], high[2];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        __builtin_memcpy(&low[i], block + h * 64 + i * 16, 16);
#pragma unroll
      for (int i = 0; i < 2; ++i)
        __builtin_memcpy(&high[i], block + 128 + h * 32 + i * 16, 16);
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const UInt4 lo = (low[g % 4] >> (4 * (g / 4))) & 0x0f0f0f0fu;
        const UInt4 hi = (high[g % 2] >> (2 * (g / 2))) & 0x03030303u;
        const UInt4 codes = q6_signed_codes(lo | (hi << 4));
        const auto& y = x[b * 8 + h * 4 + g / 2];
        Int4 a;
        __builtin_memcpy(&a, y.qs + (g % 2) * 16, 16);
        const auto sc = (g < 4 ? scales.x : scales.y) >> (8 * (g % 4));
        const float ds = d * static_cast<int8_t>(sc);
        const float d8 = __low2float(y.ds);
        const Int8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, a, true, __builtin_bit_cast(Int4, codes), Int8{}, false);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          const float prod = __fmul_rn(__shfl(d8, 2 * p + half, 32), ds);
          acc[p] = __fmaf_rn(static_cast<float>(dot[p]), prod, acc[p]);
        }
      }
    }
  }
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int token = 2 * p + half;
    if (row < rows && token < tokens)
      output[static_cast<std::size_t>(token) * rows + row] = acc[p];
  }
}

// For narrow K2048 batches, share decoded weights across one to three
// inputs. Each wave reads its rows one at a time, coalesced
// as the dp4a head reads them: lane l takes values 64l..64l+63, the tiled
// kernel's sub-blocks g = 4 (l % 2) + s of half super-block l / 2, and forms
// each input's exact integer dots and scale products d8 * (d * sc) as it
// forms them. Lane p of wave 0 then updates the accumulator of input
// p / rows, row p % rows over the row's 128 sub-blocks in that order (half
// super-block, then g), so the logits equal the tiled kernel's bit for bit
// and every width keeps the verification head's numbers.
constexpr int kHeadChainK = 2048;  // 32 lanes x 64 values

template<int inputs, int kRows, int waves>
__launch_bounds__(32 * waves) static __global__
    void mul_mat_q6k_head_chain(const void* __restrict__ weights,
                                const block_q8_1* __restrict__ input,
                                float* __restrict__ output, const int rows,
                                const int input_stride) {
  constexpr int kHeadChainPairs = inputs * kRows;
  static_assert(kHeadChainPairs <= 32 && kRows % waves == 0);
  constexpr int kSubs = kHeadChainK / 16;
  __shared__ int lds_dot[kSubs][kHeadChainPairs + 1];
  __shared__ float lds_prod[kSubs][kHeadChainPairs + 1];
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  const int row_base = blockIdx.x * kRows;
  constexpr int kBlockBytes = 210;  // sizeof(block_q6_K)
  constexpr int kBlocks = kHeadChainK / QK_K;
  const int step = lane / 2;  // half super-block
  const int h = step % 2;
  const int upper = lane % 2;
  // The lane's inputs: four sub-blocks of 16 values each, fixed for every
  // row.
  int xi[inputs][4][4];
  float d8[inputs][4];
#pragma unroll
  for (int t = 0; t < inputs; ++t) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int g = 4 * upper + s;
      const block_q8_1* x = input + t * input_stride + step * 4 + g / 2;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        xi[t][s][i] = get_int_b4(x->qs, (g % 2) * 4 + i);
      d8[t][s] = __low2float(x->ds);
    }
  }
  constexpr int kWaveRows = kRows / waves;
  for (int rr = 0; rr < kWaveRows; ++rr) {
    const int r = wave * kWaveRows + rr;
    const uint8_t* blk =
        static_cast<const uint8_t*>(weights) +
        (static_cast<std::size_t>(min(row_base + r, rows - 1)) * kBlocks +
         step / 2) *
            kBlockBytes;
    // Lanes 2j and 2j + 1 read the same half and take quarters 0-1 and 2-3.
    uint2 ql[4], qh[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      ql[j] = head_load8(blk + h * 64 + 32 * (j / 2) + 8 * (j % 2) +
                         16 * 0);
      qh[j] = head_load8(blk + 128 + h * 32 + 8 * j);
    }
    uint2 ql_hi[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      ql_hi[j] = head_load8(blk + h * 64 + 32 * (j / 2) + 16 + 8 * (j % 2));
    const uint2 sc8 = head_load8(blk + 192 + h * 8);
    __half dh;
    __builtin_memcpy(&dh, blk + 208, sizeof(dh));
    const float d = __half2float(dh);
    const int s4 = static_cast<int>(upper ? sc8.y : sc8.x);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int g = 4 * upper + s;
      const int q = g / 2;   // quarter: 2 upper + s / 2
      const int lh = g % 2;  // positions 16 lh.. of the quarter
      int w[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        // Low-bit bytes (q % 2) * 32 + 16 lh + 4i, high-bit bytes 16 lh + 4i.
        const uint2 lv = lh ? ql_hi[(q % 2) * 2 + i / 2]
                            : ql[(q % 2) * 2 + i / 2];
        const int lw = static_cast<int>(i % 2 ? lv.y : lv.x);
        const uint2 hv = qh[lh * 2 + i / 2];
        const int hw = static_cast<int>(i % 2 ? hv.y : hv.x);
        const int nib = q / 2 ? (lw >> 4) & 0x0F0F0F0F : lw & 0x0F0F0F0F;
        const int hb = ((hw >> (2 * q)) & 0x03030303) << 4;
        w[i] = __vsubss4(nib | hb, 0x20202020);
      }
      const float ds =
          d * static_cast<float>(static_cast<int8_t>(s4 >> (8 * s)));
#pragma unroll
      for (int t = 0; t < inputs; ++t) {
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          sum = ggml_hip_dp4a(w[i], xi[t][s][i], sum);
        lds_dot[4 * lane + s][t * kRows + r] = sum;
        lds_prod[4 * lane + s][t * kRows + r] = __fmul_rn(d8[t][s], ds);
      }
    }
  }
  __syncthreads();
  if (wave != 0 || lane >= kHeadChainPairs)
    return;
  float acc = 0.0f;
#pragma unroll 16
  for (int i = 0; i < kSubs; ++i)
    acc = __fmaf_rn(static_cast<float>(lds_dot[i][lane]), lds_prod[i][lane],
                    acc);
  const int t = lane / kRows;
  const int row = row_base + lane % kRows;
  if (row < rows)
    output[static_cast<std::size_t>(t) * rows + row] = acc;
}

void mul_mat_q6k_head_wmma_dispatch(const void* weights,
                                    const block_q8_1* input, float* output,
                                    int k, int rows, int tokens,
                                    int input_stride, hipStream_t stream) {
  GGML_ASSERT(k % QK_K == 0 && rows > 0 && tokens >= 1 &&
              tokens <= kQ6KHeadWmmaTokens);
  const dim3 grid((rows + kHeadWmmaRows - 1) / kHeadWmmaRows);
  if (k == kHeadChainK && tokens == 1)
    mul_mat_q6k_head_chain<1, 32, 8><<<(rows + 31) / 32, 256, 0, stream>>>(
        weights, input, output, rows, input_stride);
  else if (k == kHeadChainK && tokens == 2)
    mul_mat_q6k_head_chain<2, 16, 8><<<(rows + 15) / 16, 256, 0, stream>>>(
        weights, input, output, rows, input_stride);
  else if (k == kHeadChainK && tokens == 3 &&
           input_stride == kHeadChainK / QK8_1 && is_gfx1151_wave32())
    mul_mat_q6k_head_chain<3, 8, 4><<<(rows + 7) / 8, 128, 0, stream>>>(
        weights, input, output, rows, input_stride);
  else if (tokens <= 16 && k == kHeadChainK && is_gfx1151_wave32())
    mul_mat_q6k_head_wave<<<(rows + 15) / 16, 32, 0, stream>>>(
        weights, input, output, k, rows, input_stride, tokens);
  else if (tokens <= 16)
    mul_mat_q6k_head_wmma<1><<<grid, 64, 0, stream>>>(
        weights, input, output, k, rows, input_stride, tokens);
  else
    mul_mat_q6k_head_wmma<2><<<grid, 128, 0, stream>>>(
        weights, input, output, k, rows, input_stride, tokens);
}

// The ordered unsigned image of a float: larger floats map to larger words,
// and 0 lies below every finite value.
static __device__ __forceinline__ uint32_t sketch_order(float v) {
  const uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
}

static __device__ __forceinline__ float sketch_unorder(uint32_t word) {
  return __uint_as_float((word & 0x80000000u) != 0 ? word & 0x7FFFFFFFu
                                                   : ~word);
}

constexpr int kSketchGroups = 3;  // 32-weight groups per lane, K <= 3072
constexpr int kSketchRowsPerWave = 2;
constexpr int kSketchWaves = 16;

// Approximate logits of one row from the two-bit sketch (SketchQ4K): each
// lane holds its groups' Q8_1 inputs, and the block's largest logit goes to
// *max_word as sketch_order bits.
template<int waves, int fixed_groups = 0>
__launch_bounds__(32 * waves) static __global__ void mul_mat_vec_sketch2(
    const uint2* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ row_scales, const block_q8_1* __restrict__ input,
    float* __restrict__ output, uint32_t* __restrict__ max_word, int group_count,
    int rows) {
  constexpr int steps = fixed_groups ? fixed_groups / 32 : kSketchGroups;
  static_assert(fixed_groups % 32 == 0);
  const int groups = fixed_groups ? fixed_groups : group_count;
  __shared__ float block_max[waves];
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  int xq[steps][8];
  float xd[steps], xs[steps];
#pragma unroll
  for (int g = 0; g < steps; ++g) {
    const int gi = lane + 32 * g;
    const block_q8_1& x = input[gi < groups ? gi : 0];
    __builtin_memcpy(xq[g], x.qs, sizeof(xq[g]));
    xd[g] = __low2float(x.ds);
    xs[g] = __high2float(x.ds);
  }
  float best = -INFINITY;
  const int row0 = (blockIdx.x * waves + wave) * kSketchRowsPerWave;
#pragma unroll
  for (int r = 0; r < kSketchRowsPerWave; ++r) {
    const int row = row0 + r;
    if (row >= rows)
      break;
    float acc = 0.0f;
    const float row_scale = row_scales[row];
#pragma unroll
    for (int g = 0; g < steps; ++g) {
      const int gi = lane + 32 * g;
      if (gi < groups) {
        const uint2 c = codes[static_cast<size_t>(row) * groups + gi];
        const float dw =
            row_scale *
            exp2f(-0.0625f *
                  static_cast<float>(
                      scales[static_cast<size_t>(row) * groups + gi]));
        int isum = 0;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          isum = __builtin_amdgcn_sudot4(false, (c.x >> (2 * s)) & 0x03030303,
                                         true, xq[g][s], isum, false);
          isum = __builtin_amdgcn_sudot4(false, (c.y >> (2 * s)) & 0x03030303,
                                         true, xq[g][4 + s], isum, false);
        }
        acc += dw * (xd[g] * static_cast<float>(isum) - 1.5f * xs[g]);
      }
    }
    acc = warp_reduce_sum<32>(acc);
    if (lane == 0)
      output[row] = acc;
    best = fmaxf(best, acc);
  }
  if (lane == 0)
    block_max[wave] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = block_max[0];
    for (int w = 1; w < waves; ++w)
      m = fmaxf(m, block_max[w]);
    if (m > -INFINITY)
      atomicMax(max_word, sketch_order(m));
  }
}

// mul_mat_vec_q4k_dense<1> again for the rows whose sketch logit lies within
// `margin` of the largest: one wave per 32 rows, each candidate row with
// that kernel's loop and reduction. The last block clears the counters.
__launch_bounds__(32, 1) static __global__ void mul_mat_vec_q4k_rescore(
    const void* __restrict__ weights, const block_q8_1* __restrict__ input,
    float* __restrict__ output, uint32_t* __restrict__ max_word,
    uint32_t* __restrict__ exited, const uint32_t ncols_x,
    const uint32_t nrows_x, const float margin) {
  constexpr int qi = QI4_K;
  constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const float threshold =
      sketch_unorder(__hip_atomic_load(max_word, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT)) -
      margin;
  const int base = blockIdx.x * 32;
  const bool candidate = base + lane < static_cast<int>(nrows_x) &&
                         output[base + lane] >= threshold;
  uint32_t pending = static_cast<uint32_t>(__ballot(candidate));
  const int blocks_per_row = ncols_x / QK_K;
  const int kqs = vdr * (lane % (qi / vdr));
  while (pending != 0) {
    const int row = base + __builtin_ctz(pending);
    pending &= pending - 1;
    const int row_offset = row * blocks_per_row;
    float sum = 0.0f;
    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
         kbx += blocks_per_iter) {
      const int kby = kbx * (QK_K / QK8_1);
      const Q4MoeFragment w(weights, row_offset + kbx, kqs);
      sum = w.Accumulate(sum, input + kby, kqs);
    }
    sum = warp_reduce_sum<32>(sum);
    if (lane == 0)
      output[row] = sum;
  }
  if (lane == 0 &&
      __hip_atomic_fetch_add(exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
    __hip_atomic_store(max_word, 0u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(exited, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}

// mul_mat_vec_sketch2 for `inputs` rows, `steps` groups per lane: one pass
// over the sketch for every row, each row's logits formed exactly as the
// one-row kernel forms them, and row t's largest logit in max_words[t].
template<int inputs, int steps>
__launch_bounds__(32 * kSketchWaves) static __global__
    void mul_mat_vec_sketch2_rows(const uint2* __restrict__ codes,
                                  const uint8_t* __restrict__ scales,
                                  const float* __restrict__ row_scales,
                                  const block_q8_1* __restrict__ input,
                                  float* __restrict__ output,
                                  uint32_t* __restrict__ max_words,
                                  int group_count, int rows, int input_stride,
                                  int output_stride) {
  // Two full groups per lane need no partial-group checks.
  const int groups = steps == 2 ? 64 : group_count;
  __shared__ float block_max[kSketchWaves][inputs];
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  int xq[inputs][steps][8];
  float xd[inputs][steps], xs[inputs][steps];
#pragma unroll
  for (int t = 0; t < inputs; ++t) {
#pragma unroll
    for (int g = 0; g < steps; ++g) {
      const int gi = lane + 32 * g;
      const block_q8_1& x = input[t * input_stride + (gi < groups ? gi : 0)];
      __builtin_memcpy(xq[t][g], x.qs, sizeof(xq[t][g]));
      xd[t][g] = __low2float(x.ds);
      xs[t][g] = __high2float(x.ds);
    }
  }
  float best[inputs];
#pragma unroll
  for (int t = 0; t < inputs; ++t)
    best[t] = -INFINITY;
  const int row0 = (blockIdx.x * kSketchWaves + wave) * kSketchRowsPerWave;
#pragma unroll
  for (int r = 0; r < kSketchRowsPerWave; ++r) {
    const int row = row0 + r;
    if (row >= rows)
      break;
    float acc[inputs] = {};
    const float row_scale = row_scales[row];
#pragma unroll
    for (int g = 0; g < steps; ++g) {
      const int gi = lane + 32 * g;
      if (gi >= groups)
        break;
      const uint2 c = codes[static_cast<size_t>(row) * groups + gi];
      const float dw =
          row_scale *
          exp2f(-0.0625f *
                static_cast<float>(scales[static_cast<size_t>(row) * groups + gi]));
#pragma unroll
      for (int t = 0; t < inputs; ++t) {
        int isum = 0;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          isum = __builtin_amdgcn_sudot4(false, (c.x >> (2 * s)) & 0x03030303,
                                         true, xq[t][g][s], isum, false);
          isum = __builtin_amdgcn_sudot4(false, (c.y >> (2 * s)) & 0x03030303,
                                         true, xq[t][g][4 + s], isum, false);
        }
        acc[t] += dw * (xd[t][g] * static_cast<float>(isum) - 1.5f * xs[t][g]);
      }
    }
#pragma unroll
    for (int t = 0; t < inputs; ++t) {
      acc[t] = warp_reduce_sum<32>(acc[t]);
      if (lane == 0)
        output[static_cast<size_t>(t) * output_stride + row] = acc[t];
      best[t] = fmaxf(best[t], acc[t]);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < inputs; ++t)
      block_max[wave][t] = best[t];
  }
  __syncthreads();
  if (threadIdx.x < inputs) {
    const int t = threadIdx.x;
    float m = block_max[0][t];
    for (int w = 1; w < kSketchWaves; ++w)
      m = fmaxf(m, block_max[w][t]);
    if (m > -INFINITY)
      atomicMax(max_words + t, sketch_order(m));
  }
}

// mul_mat_vec_q4k_rescore for row blockIdx.y of several: its candidates
// against its own largest sketch logit. The last block clears every row's
// word and the exit counter.
__launch_bounds__(32, 1) static __global__ void mul_mat_vec_q4k_rescore_rows(
    const void* __restrict__ weights, const block_q8_1* __restrict__ input,
    float* __restrict__ output, uint32_t* __restrict__ max_words,
    uint32_t* __restrict__ exited, const uint32_t ncols_x,
    const uint32_t nrows_x, const float margin, const int input_stride,
    const int output_stride) {
  constexpr int qi = QI4_K;
  constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int t = blockIdx.y;
  input += t * input_stride;
  output += static_cast<size_t>(t) * output_stride;
  const float threshold =
      sketch_unorder(__hip_atomic_load(max_words + t, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT)) -
      margin;
  const int base = blockIdx.x * 32;
  const bool candidate = base + lane < static_cast<int>(nrows_x) &&
                         output[base + lane] >= threshold;
  uint32_t pending = static_cast<uint32_t>(__ballot(candidate));
  const int blocks_per_row = ncols_x / QK_K;
  const int kqs = vdr * (lane % (qi / vdr));
  while (pending != 0) {
    const int row = base + __builtin_ctz(pending);
    pending &= pending - 1;
    const int row_offset = row * blocks_per_row;
    float sum = 0.0f;
    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
         kbx += blocks_per_iter) {
      const int kby = kbx * (QK_K / QK8_1);
      const Q4MoeFragment w(weights, row_offset + kbx, kqs);
      sum = w.Accumulate(sum, input + kby, kqs);
    }
    sum = warp_reduce_sum<32>(sum);
    if (lane == 0)
      output[row] = sum;
  }
  if (lane == 0 &&
      __hip_atomic_fetch_add(exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) ==
          gridDim.x * gridDim.y - 1) {
    for (unsigned r = 0; r < gridDim.y; ++r)
      __hip_atomic_store(max_words + r, 0u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(exited, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}

void mul_mat_vec_q4k_sketch_rows_dispatch(
    const void* codes, const void* scales, const float* row_scales,
    const void* weights, const block_q8_1* input, float* output,
    uint32_t* counters, int k, int rows, int tokens, int input_stride,
    int output_stride, float margin, hipStream_t stream) {
  const int groups = k / 32;
  GGML_ASSERT(k % QK_K == 0 && groups <= 32 * kSketchGroups && tokens >= 1 &&
              tokens <= kMmvqSketchMaxRows);
  constexpr int rows_per_block = kSketchRowsPerWave * kSketchWaves;
  const int blocks = (rows + rows_per_block - 1) / rows_per_block;
  uint32_t* max_words = counters + 2;
  // Up to four rows per sketch pass keep their inputs in registers.
  for (int t0 = 0; t0 < tokens; t0 += 4) {
    const int n = min(4, tokens - t0);
    const auto launch = [&](auto width) {
      constexpr int kInputs = decltype(width)::value;
      const auto run = [&](auto kernel) {
        kernel<<<blocks, 32 * kSketchWaves, 0, stream>>>(
            static_cast<const uint2*>(codes),
            static_cast<const uint8_t*>(scales), row_scales,
            input + t0 * input_stride,
            output + static_cast<size_t>(t0) * output_stride, max_words + t0,
            groups, rows, input_stride, output_stride);
      };
      if (groups == 64)
        run(mul_mat_vec_sketch2_rows<kInputs, 2>);
      else
        run(mul_mat_vec_sketch2_rows<kInputs, kSketchGroups>);
    };
    switch (n) {
      case 1: launch(std::integral_constant<int, 1>{}); break;
      case 2: launch(std::integral_constant<int, 2>{}); break;
      case 3: launch(std::integral_constant<int, 3>{}); break;
      default: launch(std::integral_constant<int, 4>{}); break;
    }
  }
  mul_mat_vec_q4k_rescore_rows<<<dim3((rows + 31) / 32, tokens), 32, 0,
                                 stream>>>(weights, input, output, max_words,
                                           counters + 1, k, rows, margin,
                                           input_stride, output_stride);
}

void mul_mat_vec_q4k_sketch_dispatch(const void* codes, const void* scales,
                                     const float* row_scales,
                                     const void* weights,
                                     const block_q8_1* input, float* output,
                                     uint32_t* counters, int k, int rows,
                                     float margin, hipStream_t stream) {
  const int groups = k / 32;
  GGML_ASSERT(k % QK_K == 0 && groups <= 32 * kSketchGroups);
  const auto* words = static_cast<const uint2*>(codes);
  const auto* bytes = static_cast<const uint8_t*>(scales);
  // Two full groups per lane: no third input load or partial-group checks.
  if (groups == 64 && is_gfx1151_wave32()) {
    constexpr int waves = 8;
    constexpr int block_rows = kSketchRowsPerWave * waves;
    mul_mat_vec_sketch2<waves, 64><<<(rows + block_rows - 1) / block_rows,
                                      32 * waves, 0, stream>>>(
        words, bytes, row_scales, input, output, counters, groups, rows);
  } else {
    constexpr int block_rows = kSketchRowsPerWave * kSketchWaves;
    mul_mat_vec_sketch2<kSketchWaves>
        <<<(rows + block_rows - 1) / block_rows, 32 * kSketchWaves, 0, stream>>>(
            words, bytes, row_scales, input, output, counters, groups, rows);
  }
  mul_mat_vec_q4k_rescore<<<(rows + 31) / 32, 32, 0, stream>>>(
      weights, input, output, counters, counters + 1, k, rows, margin);
}

void mul_mat_vec_q8_dispatch(const void* weights, const void* gate,
                             const block_q8_1* input, float* output, int k,
                             int rows, int tokens, int input_stride,
                             hipStream_t stream) {
  // Every ungated projection of at least 256 rows (k is a multiple of QK8_0)
  // keeps the eight-row vector arithmetic in the integer matrix tiles.
  const bool matrix_shape = rows >= 256 && k % QK8_0 == 0;
  if (!gate && matrix_shape && tokens > 48 && tokens % 32 == 0) {
    // Independent 32-row tiles retain the cache-invariant arithmetic.
    // Put the tile loop in the grid instead of launching once per tile.
    mul_mat_q8_decode_batch<2, false, true>
        <<<dim3((rows + 15) / 16, tokens / 32), 256, 0, stream>>>(
            static_cast<const block_q8_0*>(weights), input, output, k, rows,
            input_stride, 32);
    return;
  }
  if (!gate && matrix_shape && tokens >= 9 && tokens <= 48) {
    // 17-24 and 33-40 inputs: full tiles and a packed one
    if (tokens <= 24)
      launch_q8_matrix<1>(weights, input, output, k, rows, tokens, input_stride,
                           stream);
    else if (tokens <= 40)
      launch_q8_matrix<2>(weights, input, output, k, rows, tokens, input_stride,
                           stream);
    else
      launch_q8_matrix<3>(weights, input, output, k, rows, tokens, input_stride,
                           stream);
    return;
  }
  GGML_ASSERT(k % QK8_0 == 0 && rows > 0);
  if (tokens > 8) {
    GGML_ASSERT(tokens <= 32);
    // Each wave retains the eight-row arithmetic. Adjacent waves work
    // on the same weight row, reusing cache lines across requests.
    if (gate) {
      if (tokens <= 16) {
        launch_q8_batch<2, true>(weights, gate, input, output, k, rows, tokens,
                                 input_stride, stream);
      } else if (tokens <= 24) {
        launch_q8_batch<3, true>(weights, gate, input, output, k, rows, tokens,
                                 input_stride, stream);
      } else {
        launch_q8_batch<4, true>(weights, gate, input, output, k, rows, tokens,
                                 input_stride, stream);
      }
    } else {
      if (tokens <= 16) {
        launch_q8_batch<2, false>(weights, nullptr, input, output, k, rows,
                                  tokens, input_stride, stream);
      } else if (tokens <= 24) {
        launch_q8_batch<3, false>(weights, nullptr, input, output, k, rows,
                                  tokens, input_stride, stream);
      } else {
        launch_q8_batch<4, false>(weights, nullptr, input, output, k, rows,
                                  tokens, input_stride, stream);
      }
    }
    return;
  }
  switch (tokens) {
    case 1:
      launch_q8<1>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 2:
      launch_q8<2>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 3:
      launch_q8<3>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 4:
      launch_q8<4>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 5:
      launch_q8<5>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 6:
      launch_q8<6>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 7:
      launch_q8<7>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 8:
      launch_q8<8>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    default:
      GGML_ABORT("invalid vector batch width");
  }
}

void mul_mat_vec_q8p_dispatch(const void* weights, const block_q8_1* input,
                              float* output, int k, int rows, int tokens,
                              int input_stride, hipStream_t stream) {
  // mul_mat_vec_q8_dispatch's ungated routes of a matrix shape (every head).
  GGML_ASSERT(rows >= 256 && k % 256 == 0 && tokens > 0);
  if (tokens > 48 && tokens % 32 == 0) {
    mul_mat_q8_decode_batch<2, false, true, false, true>
        <<<dim3((rows + 15) / 16, tokens / 32), 256, 0, stream>>>(
            static_cast<const block_q8_0*>(weights), input, output, k, rows,
            input_stride, 32);
    return;
  }
  if (tokens >= 2 && tokens <= 8 && qwen4exp_q8p::Parts(k / QK8_0) > 1) {
    // Two to eight inputs of a spread-scale head: one packed tile.
    mul_mat_q8_decode_batch<0, false, false, true, true>
        <<<(rows + 15) / 16, 256, 0, stream>>>(
            static_cast<const block_q8_0*>(weights), input, output, k, rows,
            input_stride, tokens);
    return;
  }
  if (tokens >= 9 && tokens <= 48) {
    if (tokens <= 24)
      launch_q8_matrix<1, true>(weights, input, output, k, rows, tokens,
                                input_stride, stream);
    else if (tokens <= 40)
      launch_q8_matrix<2, true>(weights, input, output, k, rows, tokens,
                                input_stride, stream);
    else
      launch_q8_matrix<3, true>(weights, input, output, k, rows, tokens,
                                input_stride, stream);
    return;
  }
  switch (tokens) {
    case 1:
      launch_q8<1, true>(weights, nullptr, input, output, k, rows,
                         input_stride, stream);
      break;
    case 2:
      launch_q8<2, true>(weights, nullptr, input, output, k, rows,
                         input_stride, stream);
      break;
    case 3:
      launch_q8<3, true>(weights, nullptr, input, output, k, rows,
                         input_stride, stream);
      break;
    case 4:
      launch_q8<4, true>(weights, nullptr, input, output, k, rows,
                         input_stride, stream);
      break;
    case 5:
      launch_q8<5, true>(weights, nullptr, input, output, k, rows,
                         input_stride, stream);
      break;
    case 6:
      launch_q8<6, true>(weights, nullptr, input, output, k, rows,
                         input_stride, stream);
      break;
    case 7:
      launch_q8<7, true>(weights, nullptr, input, output, k, rows,
                         input_stride, stream);
      break;
    case 8:
      launch_q8<8, true>(weights, nullptr, input, output, k, rows,
                         input_stride, stream);
      break;
    default:
      GGML_ABORT("invalid planar head width");
  }
}

template<ggml_type type, int rows_per_wave = 2>
static void launch_moe(const void* weights, const block_q8_1* input,
                       const int32_t* ids, float* output, int k, int rows,
                       int tokens, int experts_used, int input_stride,
                       hipStream_t stream,
                       const int32_t* dst_slots = nullptr) {
  GGML_ASSERT(k % ggml_blck_size(type) == 0 && rows > 0);
  GGML_ASSERT(tokens > 0);
  const int block_tokens = std::min(tokens, mmvq_moe_max_batch(type));
  const int row_stride = k / ggml_blck_size(type);
  mul_mat_vec_q_moe<type, rows_per_wave>
      <<<dim3((rows + rows_per_wave - 1) / rows_per_wave, experts_used,
              (tokens + block_tokens - 1) / block_tokens),
         dim3(32, block_tokens), 0, stream>>>(
          weights, input, ids, output, k, rows, row_stride, input_stride,
          rows * experts_used, rows * row_stride, rows, tokens, experts_used,
          nullptr, dst_slots);
}

void mul_mat_vec_moe_dispatch(const void* weights, ggml_type type,
                             const block_q8_1* input, const int32_t* ids, float* output,
                             int k, int rows, int tokens, int experts_used,
                             int input_stride, hipStream_t stream,
                             const int32_t* dst_slots) {
    // dst_slots (expert-ordered slot rows) is only used by the down view.
    const bool down_view = qwen4exp_mmq_moe_down_view(k) && experts_used == 1 &&
                           tokens > 1;
    GGML_ASSERT(!dst_slots ||
                (down_view &&
                 (type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q8_0 ||
                  type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K)));
    switch (type) {
        case GGML_TYPE_Q5_1:
          // Down projection slots have independent inputs. Wider row tiles
          // reuse each short input without changing its dot-product sum.
          if (down_view) {
            if (tokens > 20) {
              launch_moe<GGML_TYPE_Q5_1, 8>(
                  weights, input, ids, output, k, rows, tokens, experts_used,
                  input_stride, stream, dst_slots);
            } else {
              launch_moe<GGML_TYPE_Q5_1, 4>(
                  weights, input, ids, output, k, rows, tokens, experts_used,
                  input_stride, stream, dst_slots);
            }
            break;
          }
            launch_moe<GGML_TYPE_Q5_1>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
          // Down projection slots have independent inputs. Four rows (eight
          // past 64 slots: paired multi-session chunks, DFlash2 blocks) reuse
          // each short input across more weights without changing its sum.
          if (down_view) {
            if (tokens > 64) {
              launch_moe<GGML_TYPE_Q8_0, 8>(weights, input, ids, output, k,
                                            rows, tokens, experts_used,
                                            input_stride, stream, dst_slots);
              break;
            }
            launch_moe<GGML_TYPE_Q8_0, 4>(weights, input, ids, output, k, rows,
                                          tokens, experts_used, input_stride,
                                          stream, dst_slots);
            break;
          }
            launch_moe<GGML_TYPE_Q8_0>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            launch_moe<GGML_TYPE_Q4_K>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
          if (down_view) {
            launch_moe<GGML_TYPE_Q5_K, 4>(weights, input, ids, output, k, rows,
                                          tokens, experts_used, input_stride,
                                          stream, dst_slots);
            break;
          }
            launch_moe<GGML_TYPE_Q5_K>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
          // The model file's Q6_K down projections (Qwen4-35B-A3B).
          if (down_view) {
            launch_moe<GGML_TYPE_Q6_K, 4>(weights, input, ids, output, k, rows,
                                          tokens, experts_used, input_stride,
                                          stream, dst_slots);
            break;
          }
          launch_moe<GGML_TYPE_Q6_K>(weights, input, ids, output, k, rows,
                                     tokens, experts_used, input_stride, stream);
          break;
        case GGML_TYPE_IQ2_XXS:
          launch_moe<GGML_TYPE_IQ2_XXS>(weights, input, ids, output, k, rows,
                                        tokens, experts_used, input_stride,
                                        stream);
          break;
        case GGML_TYPE_IQ2_XS:
          launch_moe<GGML_TYPE_IQ2_XS>(weights, input, ids, output, k, rows,
                                       tokens, experts_used, input_stride,
                                       stream);
          break;
        case GGML_TYPE_IQ2_S:
          launch_moe<GGML_TYPE_IQ2_S>(weights, input, ids, output, k, rows,
                                      tokens, experts_used, input_stride,
                                      stream);
          break;
        case GGML_TYPE_IQ3_XXS:
          launch_moe<GGML_TYPE_IQ3_XXS>(weights, input, ids, output, k, rows,
                                        tokens, experts_used, input_stride,
                                        stream);
          break;
        case GGML_TYPE_IQ3_S:
          launch_moe<GGML_TYPE_IQ3_S>(weights, input, ids, output, k, rows,
                                      tokens, experts_used, input_stride,
                                      stream);
          break;
        case GGML_TYPE_IQ4_XS:
          launch_moe<GGML_TYPE_IQ4_XS>(weights, input, ids, output, k, rows,
                                       tokens, experts_used, input_stride,
                                       stream);
          break;
        default: GGML_ABORT("unsupported vector weight format");
    }
}

void mul_mat_vec_moe_gated(const void* gate, const void* up, ggml_type type,
                           const block_q8_1* input, const int32_t* ids,
                           int32_t* groups, float* output, int k, int rows,
                           int tokens, int experts_used, int input_stride,
                           hipStream_t stream, MoeDownQ8 down_q8,
                           bool groups_ready) {
  GGML_ASSERT(down_q8.y == nullptr ||
              (tokens == 1 && rows % QK8_1 == 0 && down_q8.counters &&
               down_q8.sorted_ids && down_q8.slot_of_rank &&
               experts_used <= 32));
  GGML_ASSERT(tokens > 0 && tokens <= MMVQ_MAX_ROUTED_BATCH);
  // Q8_0 experts group up to MMVQ_MAX_Q8_0_GATED_BATCH rows in the grouped
  // launch: a slot's dot and reduction do not depend on the batch width.
  const bool q8_wide = type == GGML_TYPE_Q8_0 && tokens > MMVQ_MAX_BATCH_SIZE &&
                       tokens <= MMVQ_MAX_Q8_0_GATED_BATCH;
  if (tokens > MMVQ_MAX_BATCH_SIZE && !q8_wide) {
    GGML_ASSERT((type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) && groups &&
                experts_used <= 32);
    if (!groups_ready)
      group_moe_batch_split<<<(tokens * experts_used + 127) / 128, 128, 0,
                              stream>>>(ids, groups, tokens, experts_used);
    mul_mat_vec_moe_batch_wave32_split(gate, up, input, groups, output, k, rows,
                                       tokens, experts_used, input_stride,
                                       stream, type == GGML_TYPE_Q5_K);
    return;
  }
  if (tokens > 1) {
    GGML_ASSERT(groups && experts_used <= 32);
    const int anchors = tokens * experts_used;
    GGML_ASSERT(anchors <= kMoeGroupAnchors);
    const bool reuse =
        (((type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) &&
          k == 2048 && rows == 512 && experts_used == 8) ||
         (type == GGML_TYPE_Q4_K && k == 2560 && rows == 640 &&
          experts_used == 10 && tokens >= 3)) &&
        is_gfx1151_wave32();
    const bool vote = reuse && tokens <= kVoteTokens;
    const int32_t* routing = vote ? ids : groups;
    // RouterBatch supplies split records, not the slot masks used by wide Q8_0.
    if (!vote && (!groups_ready || q8_wide))
      group_moe_slots<<<1, (anchors + 31) / 32 * 32, 0, stream>>>(
          ids, groups, tokens, experts_used,
          type == GGML_TYPE_Q4_K && tokens >= 3 && !reuse);
    if (type == GGML_TYPE_Q4_K) {
      launch_moe_grouped<GGML_TYPE_Q4_K>(gate, up, input, routing, output, k,
                                         rows, tokens, experts_used,
                                         input_stride, stream, reuse);
    } else if (type == GGML_TYPE_Q8_0) {
      launch_moe_grouped<GGML_TYPE_Q8_0>(gate, up, input, groups, output, k,
                                         rows, tokens, experts_used,
                                         input_stride, stream);
    } else if (type == GGML_TYPE_Q6_K) {
      launch_moe_grouped<GGML_TYPE_Q6_K>(gate, up, input, groups, output, k,
                                         rows, tokens, experts_used,
                                         input_stride, stream);
    } else if (type == GGML_TYPE_IQ2_XXS) {
      launch_moe_grouped<GGML_TYPE_IQ2_XXS>(gate, up, input, groups, output,
                                            k, rows, tokens, experts_used,
                                            input_stride, stream);
    } else if (type == GGML_TYPE_IQ2_XS) {
      launch_moe_grouped<GGML_TYPE_IQ2_XS>(gate, up, input, groups, output, k,
                                           rows, tokens, experts_used,
                                           input_stride, stream);
    } else if (type == GGML_TYPE_IQ2_S) {
      launch_moe_grouped<GGML_TYPE_IQ2_S>(gate, up, input, groups, output, k,
                                          rows, tokens, experts_used,
                                          input_stride, stream);
    } else if (type == GGML_TYPE_IQ3_XXS) {
      launch_moe_grouped<GGML_TYPE_IQ3_XXS>(gate, up, input, groups, output,
                                            k, rows, tokens, experts_used,
                                            input_stride, stream);
    } else if (type == GGML_TYPE_IQ3_S) {
      launch_moe_grouped<GGML_TYPE_IQ3_S>(gate, up, input, groups, output, k,
                                          rows, tokens, experts_used,
                                          input_stride, stream);
    } else if (type == GGML_TYPE_IQ4_XS) {
      launch_moe_grouped<GGML_TYPE_IQ4_XS>(gate, up, input, groups, output, k,
                                           rows, tokens, experts_used,
                                           input_stride, stream);
    } else {
      GGML_ASSERT(type == GGML_TYPE_Q5_K);
      launch_moe_grouped<GGML_TYPE_Q5_K>(gate, up, input, routing, output, k,
                                         rows, tokens, experts_used,
                                         input_stride, stream, reuse);
    }
    return;
  }
  const int row_stride = k / ggml_blck_size(type);
  const dim3 grid((rows + 1) / 2, experts_used);
  const dim3 block(32, 2);
  if (type == GGML_TYPE_Q4_K) {
    mul_mat_vec_q_moe<GGML_TYPE_Q4_K, 2, true><<<grid, block, 0, stream>>>(
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up,
        nullptr, down_q8);
  } else if (type == GGML_TYPE_Q8_0) {
    mul_mat_vec_q_moe<GGML_TYPE_Q8_0, 2, true><<<grid, block, 0, stream>>>(
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up,
        nullptr, down_q8);
  } else if (type == GGML_TYPE_Q6_K) {
    mul_mat_vec_q_moe<GGML_TYPE_Q6_K, 2, true><<<grid, block, 0, stream>>>(
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up,
        nullptr, down_q8);
  } else if (type == GGML_TYPE_IQ2_XXS) {
    mul_mat_vec_q_moe<GGML_TYPE_IQ2_XXS, 2, true><<<grid, block, 0, stream>>>(
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up,
        nullptr, down_q8);
  } else if (type == GGML_TYPE_IQ2_XS) {
    mul_mat_vec_q_moe<GGML_TYPE_IQ2_XS, 2, true><<<grid, block, 0, stream>>>(
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up,
        nullptr, down_q8);
  } else if (type == GGML_TYPE_IQ2_S) {
    mul_mat_vec_q_moe<GGML_TYPE_IQ2_S, 2, true><<<grid, block, 0, stream>>>(
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up,
        nullptr, down_q8);
  } else if (type == GGML_TYPE_IQ3_XXS) {
    mul_mat_vec_q_moe<GGML_TYPE_IQ3_XXS, 2, true><<<grid, block, 0, stream>>>(
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up,
        nullptr, down_q8);
  } else if (type == GGML_TYPE_IQ3_S) {
    mul_mat_vec_q_moe<GGML_TYPE_IQ3_S, 2, true><<<grid, block, 0, stream>>>(
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up,
        nullptr, down_q8);
  } else if (type == GGML_TYPE_IQ4_XS) {
    mul_mat_vec_q_moe<GGML_TYPE_IQ4_XS, 2, true><<<grid, block, 0, stream>>>(
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up,
        nullptr, down_q8);
  } else {
    GGML_ASSERT(type == GGML_TYPE_Q5_K);
    mul_mat_vec_q_moe<GGML_TYPE_Q5_K, 2, true><<<grid, block, 0, stream>>>(
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up,
        nullptr, down_q8);
  }
}

}  // namespace qwen4exp_mmq
