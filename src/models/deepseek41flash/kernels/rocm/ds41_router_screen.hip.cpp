/* Routes the tokens of a decode pass. A four-bit sketch of the router, a
 * quarter of its BF16 bytes, bounds every expert's choice, so that only the
 * rows of the few experts that can still be routed (39 of 384 on average) are
 * read.
 *
 * Codes. As in ds41_head_screen.hip.cpp, with 16 levels: weights come in blocks
 * of 32 with a scale s >= max |w|, u_j in [0, 1) belongs to column j, and
 *   c = floor(7.5 (w / s + 1) + u_j), 0 to 15,
 * stands for w' = s ((c + 0.5 - u_j) / 7.5 - 1).
 *
 * Bound. Over the draw of u_j, w - w' is uniform in +-s / 15 whatever w is, and
 * independent between columns. A row's error (w - w').x is then a sum of
 * independent terms, each sub-Gaussian with variance (s x_j)^2 / 675, so it
 * exceeds z sqrt(sum_b s_b^2 |x_b|^2 / 675) with a probability of at most
 * exp(-z^2 / 2): 2^-50 for a row and an input at kDeviations.
 *
 * kRounding covers the float sums of the exact logit and of the sketch's, under
 * 2e-3 of sqrt(sum_b s_b^2 |x_b|^2) together, and kMargin the float choices
 * made from both. */
#include "ds41_router_screen.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "ds41_dither.hpp"
#include "ds41_expert_plan.hpp"
#include "ds41_gemv_tasks.hpp"
#include "ds41_launch.hpp"
#include "ds41_v41.h"
#include "ds41_wave.hpp"

namespace {

constexpr uint32_t kDim = 5120, kBlock = 32, kLanes = 32;
constexpr uint32_t kBlocks = kDim / kBlock;
constexpr uint32_t kSteps = kBlocks / kLanes;  // blocks of a lane
constexpr uint32_t kMaxTokens = DS41_V41_ROUTER_SKETCH_TOKENS;

/* A row is a wave's: 8 bytes of scale codes for each lane, then kSteps times
 * 16 bytes of weight codes for each lane. What a launch's workgroups tell each
 * other follows the rows; the counts are zero between launches. */
constexpr uint32_t kScaleBytes = kLanes * 8, kCodeBytes = 16;
constexpr uint32_t kRowBytes = kScaleBytes + kSteps * kLanes * kCodeBytes;

struct Sketch {
  uint8_t* rows;
  float* least;         // [token][expert]: the least its choice can be
  uint32_t* bounded;    // [token]: workgroups whose bounds are stored
  uint32_t* threshold;  // [token]: see threshold_word; 0 while unknown
  uint32_t* computed;   // [token]: workgroups whose logits are stored
  uint32_t* routed;     // tokens whose routes are stored
  __host__ __device__ Sketch(void* sketch, uint32_t n_experts)
      : rows(static_cast<uint8_t*>(sketch)),
        least(reinterpret_cast<float*>(rows + (uint64_t)n_experts * kRowBytes)),
        bounded(reinterpret_cast<uint32_t*>(least + kMaxTokens * n_experts)),
        threshold(bounded + kMaxTokens),
        computed(threshold + kMaxTokens),
        routed(computed + kMaxTokens) {}
};

/* What selects the experts, before their bias. */
__device__ __forceinline__ float route_score(float logit) {
  return sqrtf(logit > 20.0f ? logit : log1pf(expf(logit)));
}

constexpr float kDeviations = 8.3256f;  // sqrt(100 ln 2)
constexpr float kRounding = 4e-3f;
constexpr float kSlack = kDeviations * 0.0384901f + kRounding;
constexpr float kMargin = 2e-5f;
constexpr float kStep = 2.0f / 15.0f;

/* A scale's code is its float bits in steps of 1/64 octave, rounded up. */
constexpr uint32_t kScaleBase = 0x21800000u;  // 2^-60
constexpr int kScaleShift = 17, kScaleBits = 12;
constexpr uint32_t kNoScale = (1u << kScaleBits) - 1;  // bounds nothing

__device__ __forceinline__ uint32_t scale_code(float s) {
  if (!(s < 8.0f))
    return kNoScale;
  const uint32_t bits = __float_as_uint(s);
  return bits <= kScaleBase
             ? 0
             : (bits - kScaleBase + (1u << kScaleShift) - 1) >> kScaleShift;
}
__device__ __forceinline__ float scale_of(uint32_t code) {
  return code == kNoScale ? NAN
                          : __uint_as_float(kScaleBase + (code << kScaleShift));
}

/* One row a workgroup, a block a thread. */
__global__ void __launch_bounds__(256)
    sketch_kernel(const uint16_t* w, uint8_t* rows) {
  __shared__ uint32_t codes[kSteps][kLanes];
  const uint32_t t = threadIdx.x, lane = t % kLanes, step = t / kLanes;
  uint8_t* const row = rows + (uint64_t)blockIdx.x * kRowBytes;
  if (t < kBlocks) {
    const uint16_t* const from =
        w + (uint64_t)blockIdx.x * kDim + (uint64_t)t * kBlock;
    float v[kBlock], most = 0.0f;
    bool finite = true;
    for (uint32_t i = 0; i < kBlock; i++) {
      v[i] = __uint_as_float((uint32_t)from[i] << 16);
      finite = finite && isfinite(v[i]);
      most = fmaxf(most, fabsf(v[i]));
    }
    const uint32_t scale = finite ? scale_code(most) : kNoScale;
    codes[step][lane] = scale;
    const float s = scale == kNoScale ? 0.0f : scale_of(scale);
    uint32_t words[4] = {};
    for (uint32_t i = 0; i < kBlock; i++) {
      const float c = s > 0.0f ? floorf(7.5f * (v[i] / s + 1.0f) +
                                        ds41_weight_dither(t * kBlock + i))
                               : 0.0f;
      const auto code = (uint32_t)fminf(fmaxf(c, 0.0f), 15.0f);
      words[i / 8] |= code << (8 * (i % 4) + 4 * (i % 8 / 4));
    }
    reinterpret_cast<uint4*>(row + kScaleBytes)[t] =
        make_uint4(words[0], words[1], words[2], words[3]);
  }
  __syncthreads();
  if (t < kLanes) {
    uint64_t all = 0;
    for (uint32_t p = 0; p < kSteps; p++)
      all |= (uint64_t)codes[p][t] << (kScaleBits * p);
    reinterpret_cast<uint64_t*>(row)[t] = all;
  }
}

constexpr uint32_t kThreads = kRouteMaxExperts, kRows = kThreads / kLanes;

/* An argument in a register from here on. A wait empties the scalar cache, and
 * the compiler loads an argument only where it is used: each one used behind
 * the wait was a round trip to memory there. */
template<typename T>
__device__ __forceinline__ T held(T argument) {
  asm volatile("" : "+s"(argument));
  return argument;
}
template<typename T>
__device__ __forceinline__ T* held(T* global) {
  auto at = reinterpret_cast<uintptr_t>(global);
  asm volatile("" : "+s"(at));
  return (T*)(__attribute__((address_space(1))) T*)at;
}

/* Counts this workgroup in once all its stores are done. True for the last of
 * `of`, which then sees what the others stored and starts the count anew. */
__device__ __forceinline__ bool last_in(uint32_t* count, uint32_t of) {
  __shared__ bool last;
  __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
  __syncthreads();
  if (threadIdx.x == 0) {
    last = __hip_atomic_fetch_add(count, 1u, __ATOMIC_ACQ_REL,
                                  __HIP_MEMORY_SCOPE_AGENT) == of - 1;
    if (last)
      __hip_atomic_store(count, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  if (!last)
    return false;
  __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
  return true;
}

/* A threshold in a word that is never 0, the value of one still unknown. */
__device__ __forceinline__ uint32_t threshold_word(float t) {
  return __float_as_uint(t) + 1;
}
__device__ __forceinline__ float word_threshold(uint32_t word) {
  return __uint_as_float(word - 1);
}

/* The smallest of the least choices that fewer than `picks` exceed, in thread
 * 0: what a routed expert's choice reaches. One that is not a number counts as
 * none, and a value that two experts share is exceeded by neither. */
__device__ __forceinline__ float take_threshold(const float* least,
                                                uint32_t n_experts,
                                                uint32_t picks) {
  __shared__ float4 all[kRouteMaxExperts / 4];
  __shared__ float waves[kRows];
  const uint32_t e = threadIdx.x;
  const float l = e < n_experts ? __hip_atomic_load(least + e, __ATOMIC_RELAXED,
                                                    __HIP_MEMORY_SCOPE_AGENT)
                                : -INFINITY;
  const float own = l > -INFINITY ? l : -INFINITY;
  reinterpret_cast<float*>(all)[e] = own;
  __syncthreads();
  uint32_t above = 0;
#pragma unroll 4
  for (uint32_t o = 0; o < (n_experts + 3) / 4; o++) {
    const float4 v = all[o];
    above += (v.x > own) + (v.y > own) + (v.z > own) + (v.w > own);
  }
  float t = e < n_experts && above < picks ? own : INFINITY;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    t = fminf(t, ds41_xor_lane(t, o));
  if (e % kLanes == 0)
    waves[e / kLanes] = t;
  __syncthreads();
  if (e == 0)
#pragma nounroll
    for (uint32_t i = 1; i < kRows; i++)
      t = fminf(t, waves[i]);
  return t;
}

/* Routes one token, an expert a thread: those that reach the threshold are
 * packed in any order, and each counts the ones before it. */
__device__ __forceinline__ void pick(float logit, float bias, float threshold,
                                     uint32_t token, const ds41_routes& to) {
  __shared__ float choices[kRouteMaxExperts];
  __shared__ uint32_t experts[kRouteMaxExperts];
  __shared__ uint32_t packed;
  __shared__ float best_score[kRouteMaxK];
  __shared__ uint32_t best[kRouteMaxK];
  const uint32_t e = threadIdx.x;
  const float softplus = logit > 20.0f ? logit : log1pf(expf(logit));
  const float score = sqrtf(softplus), choice = score + bias;
  const bool live = logit > -INFINITY && !(choice < threshold);
  const uint32_t picks = to.ranked ? to.ranks : to.k;
  if (e == 0)
    packed = 0;
  if (e < kRouteMaxK) {
    best_score[e] = 0.0f;
    best[e] = 0xffffffffu;  // none
  }
  __syncthreads();
  if (live) {
    const uint32_t at = __hip_atomic_fetch_add(&packed, 1u, __ATOMIC_RELAXED,
                                               __HIP_MEMORY_SCOPE_WORKGROUP);
    choices[at] = choice;
    experts[at] = e;
  }
  __syncthreads();
  if (live) {
    const uint32_t n = packed;
    uint32_t rank = 0;
#pragma nounroll
    for (uint32_t o = 0; o < n; o++)
      rank += route_better(choices[o], experts[o], choice, e);
    if (rank < picks) {
      best[rank] = e;
      best_score[rank] = score;
    }
  }
  __syncthreads();
  if (e != 0)
    return;
  int32_t* const ids = to.ids + token * to.k;
  float* const weights = to.weights + token * to.k;
  /* In the order and form of route_kernel: -ffast-math rounds others its own
   * way. */
  float sum = 0.0f;
#pragma nounroll
  for (uint32_t s = 0; s < to.k; s++)
    sum += best_score[s];
#pragma nounroll
  for (uint32_t s = 0; s < to.k; s++) {
    ids[s] = (int32_t)best[s];
    weights[s] = best_score[s] / (sum + 1.0e-20f) * to.scale;
  }
  if (to.ranked)
#pragma nounroll
    for (uint32_t s = 0; s < to.ranks; s++)
      to.ranked[token * to.ranks + s] = (int32_t)best[s];
  land_routes(to.landed);
}

/* The router, the routes and the experts' plan of up to kMaxTokens tokens in
 * one launch. A workgroup takes the token blockIdx.y and a row a wave: it
 * bounds their choices, and with the threshold that the last of the token's
 * workgroups to do so takes, computes the rows which can reach it. The last to
 * end that routes the token, and the last token's plans the experts.
 *
 * As launches of their own these steps took longer: each began with a wait and
 * with code that was in no cache. A workgroup waits for others of its token
 * here, so all of them must fit on the device at once: 32 of 16 waves and 31
 * KiB at most, where 80 do. The queue places a launch's workgroups in order,
 * hence the first unfinished token's before any later one's, and it finishes.
 */
__global__ void __launch_bounds__(kThreads)
    screened_route_kernel(Sketch sketch, const uint16_t* w, const float* x,
                          const float* bias, uint32_t n_experts, ds41_routes to,
                          ds41_launch_steps steps, ds41_read_meter meter) {
  typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
  typedef uint32_t u32x32 __attribute__((ext_vector_type(32)));
  constexpr uint32_t kFours = kDim / 4;  // of activations
  constexpr uint32_t kStepFours = kFours / kSteps;
  constexpr uint32_t kLoads = (kFours + kThreads - 1) / kThreads;
  static_assert(4 * kSteps <= 32 && kBlocks <= kThreads);
  __shared__ float4 xs[kFours];
  __shared__ float2 parts[kBlocks];
  __shared__ uint32_t word;
  const uint32_t e = threadIdx.x, lane = e % kLanes, wave = e / kLanes;
  const uint32_t token = blockIdx.y, row = blockIdx.x * kRows + wave;
  const bool in = row < n_experts;
  if (token == 0)
    ds41_meter_add(meter);
  /* The codes and biases do not depend on the launch waited for. */
  const ds41_gemv_tasks::OnceRead codes(
      sketch.rows + (uint64_t)min(row, n_experts - 1) * kRowBytes);
  const uint64_t scales =
      (uint64_t)codes.Word(lane * 8 + 4) << 32 | codes.Word(lane * 8);
  u32x32 c{};
#pragma unroll
  for (uint32_t p = 0; p < kSteps; p++) {
    const uint4 four =
        codes.Words4(kScaleBytes + (p * kLanes + lane) * kCodeBytes);
    c[4 * p] = four.x;
    c[4 * p + 1] = four.y;
    c[4 * p + 2] = four.z;
    c[4 * p + 3] = four.w;
  }
  const float row_bias = in ? bias[row] : 0.0f,
              own_bias = e < n_experts ? bias[e] : 0.0f;
  const uint32_t groups = held(gridDim.x), tokens = held(gridDim.y);
  to = {held(to.logits), held(to.ids),    held(to.weights),
        held(to.k),      held(to.scale),  held(to.ranked),
        held(to.ranks),  held(to.landed), held(to.plan)};
  steps.post = held(steps.post);
  ds41_steps_wait(steps);

  /* The k-th four of block b of a step lies at k * 32 + b: a wave's lanes then
   * read banks of their own. */
  x += (uint64_t)token * kDim;
  float* const logits = to.logits + (uint64_t)token * n_experts;
  float* const least = sketch.least + (uint64_t)token * n_experts;
  /* The last loads wrap around to fours that others store too: a load of only
   * some threads goes through scratch memory, each behind the one before. */
  const auto four_of = [&](uint32_t s) __device__ {
    const uint32_t at = s * kThreads + e;
    return at < kFours ? at : at - kFours;
  };
  float4 v[kLoads];
#pragma unroll
  for (uint32_t s = 0; s < kLoads; s++) {
    const uint32_t at = four_of(s);
    v[s] = reinterpret_cast<const float4*>(
        x)[at / kStepFours * kStepFours + at % 32 * 8 + at % kStepFours / 32];
  }
#pragma unroll
  for (uint32_t s = 0; s < kLoads; s++)
    xs[four_of(s)] = v[s];
  __syncthreads();

  /* A block's sums of ((0.5 - u_j) / 7.5 - 1) x_j and x_j^2. */
  if (e < kBlocks) {
    float2 part = make_float2(0.0f, 0.0f);
#pragma nounroll
    for (uint32_t h = 0; h < 8; h++) {
      const float4 f = xs[wave * kStepFours + h * 32 + lane];
      const float four[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
      for (uint32_t i = 0; i < 4; i++) {
        part.x += ((0.5f - ds41_weight_dither(e * kBlock + h * 4 + i)) * kStep -
                   1.0f) *
                  four[i];
        part.y += four[i] * four[i];
      }
    }
    parts[e] = part;
  }
  float sum = 0.0f, squares = 0.0f;
#pragma nounroll
  for (uint32_t p = 0; p < kSteps; p++) {
    const uint32_t words[4] = {c[4 * p], c[4 * p + 1], c[4 * p + 2],
                               c[4 * p + 3]};
    float dot = 0.0f;
#pragma unroll
    for (uint32_t h = 0; h < 8; h++) {
      const float4 f = xs[p * kStepFours + h * 32 + lane];
      const uint32_t four = words[h / 2] >> 4 * (h % 2) & 0x0F0F0F0Fu;
      dot += (float)(four & 0xFFu) * f.x + (float)(four >> 8 & 0xFFu) * f.y +
             (float)(four >> 16 & 0xFFu) * f.z + (float)(four >> 24) * f.w;
    }
    sum += scale_of((uint32_t)(scales >> kScaleBits * p) & kNoScale) *
           (kStep * dot);
  }
  __syncthreads();
#pragma nounroll
  for (uint32_t p = 0; p < kSteps; p++) {
    const float s = scale_of((uint32_t)(scales >> kScaleBits * p) & kNoScale);
    const float2 part = parts[p * kLanes + lane];
    sum += s * part.x;
    squares += s * s * part.y;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sum += ds41_xor_lane(sum, o);
    squares += ds41_xor_lane(squares, o);
  }
  const float reach = kSlack * sqrtf(squares);
  float ends[2] = {sum + reach, sum - reach};
#pragma nounroll
  for (uint32_t i = 0; i < 2; i++)
    ends[i] = route_score(ends[i]) + row_bias;
  const float most = ends[0] + kMargin;
  if (lane == 0 && in)
    least[row] = ends[1] - kMargin;

  uint32_t* const known = sketch.threshold + token;
  if (last_in(sketch.bounded + token, groups)) {
    const float t =
        take_threshold(least, n_experts, to.ranked ? to.ranks : to.k);
    if (e == 0) {
      word = threshold_word(t);
      __hip_atomic_store(known, word, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_AGENT);
    }
  } else if (e == 0) {
    uint32_t now = 0;
    while (now == 0)
      now =
          __hip_atomic_load(known, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    word = now;
  }
  __syncthreads();
  const float threshold = word_threshold(word);

  /* The other experts' logit is the least choice. A bound that is not a number
   * rules nothing out. */
  float acc = -INFINITY;
  if (in && !(most < threshold)) {
    /* All of a lane's weights load before the first product; the products keep
     * matmul_bf16_vec8_kernel's order. */
    constexpr uint32_t kIters = kDim / 8 / kLanes;
    const auto* const r =
        reinterpret_cast<const u32x4*>(w + (uint64_t)row * kDim);
    u32x4 pre[kIters];
#pragma unroll
    for (uint32_t j = 0; j < kIters; j++)
      pre[j] = __builtin_nontemporal_load(r + lane + j * kLanes);
    acc = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kIters; j++) {
      const uint32_t at =
          j / 4 * kStepFours + lane % 4 * 64 + j % 4 * 8 + lane / 4;
      const float4 a = xs[at], b = xs[at + 32];
      const float eight[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (uint32_t i = 0; i < 8; i++) {
        const uint32_t two = pre[j][i / 2];
        acc = fmaf(__uint_as_float(i % 2 ? two & 0xffff0000u : two << 16),
                   eight[i], acc);
      }
    }
    acc = ds41_wave_sum(acc);
  }
  if (lane == 0 && in)
    logits[row] = acc;

  if (!last_in(sketch.computed + token, groups))
    return;
  /* Every workgroup of the token has its threshold by now. */
  if (e == 0)
    __hip_atomic_store(known, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  pick(e < n_experts ? __hip_atomic_load(logits + e, __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_AGENT)
                     : -INFINITY,
       own_bias, threshold, token, to);
  if (tokens > 1 && !last_in(sketch.routed, tokens))
    return;
  if (to.plan) {
    __syncthreads();
    ds41_plan_experts(to.ids, tokens * to.k, to.plan);
  }
  ds41_steps_post(steps);
}

int launch_ok(const char* what) {
  const hipError_t rc = hipGetLastError();
  if (rc == hipSuccess)
    return 0;
  std::fprintf(stderr, "ds41_router_screen: %s: %s\n", what,
               hipGetErrorString(rc));
  return 1;
}

}  // namespace

extern "C" uint64_t ds41_v41_router_sketch_bytes(uint32_t n_experts,
                                                 uint32_t dim) {
  if (dim != kDim || n_experts == 0 || n_experts > kRouteMaxExperts)
    return 0;
  const Sketch sketch(nullptr, n_experts);
  return (reinterpret_cast<uintptr_t>(sketch.routed + 1) + 255) / 256 * 256;
}

extern "C" uint64_t ds41_v41_router_sketch_read(uint32_t n_experts) {
  return (uint64_t)n_experts * kRowBytes;
}

extern "C" int ds41_v41_router_sketch(const uint16_t* w, uint32_t n_experts,
                                      uint32_t dim, void* sketch) {
  const uint64_t bytes = ds41_v41_router_sketch_bytes(n_experts, dim);
  if (bytes == 0 || hipMemset(sketch, 0, bytes) != hipSuccess)
    return 1;
  sketch_kernel<<<n_experts, 256>>>(w, static_cast<uint8_t*>(sketch));
  return launch_ok("router sketch");
}

int ds41_router_screen_route(void* sketch, const uint16_t* w, const float* x,
                             const float* bias, uint32_t n_experts, uint32_t n,
                             const ds41_routes& to, hipStream_t stream,
                             ds41_v41_ticket* ticket,
                             const ds41_v41_ticket* after) {
  const Sketch of(sketch, n_experts);
  const dim3 grid((n_experts + kRows - 1) / kRows, n);
  const ds41_read_meter meter = ds41_meter_launch(grid.x, kRows * kRowBytes);
  if (ticket)
    (void)ds41_launch_ticket(
        ticket, 1, screened_route_kernel, grid, dim3(kThreads), of, w, x, bias,
        n_experts, to,
        ds41_launch_steps{after ? after->done : nullptr,
                          after ? after->count : 0, ticket->done},
        meter);
  else
    screened_route_kernel<<<grid, kThreads, 0, stream>>>(
        of, w, x, bias, n_experts, to, ds41_launch_steps{}, meter);
  return launch_ok("router");
}
