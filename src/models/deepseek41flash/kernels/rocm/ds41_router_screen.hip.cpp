/* Bounds every expert's router logit from a four-bit sketch of the router, a
 * quarter of its BF16 bytes, so that a decode pass reads the rows of the few
 * experts that can still be routed (39 of 384 on average) and no others.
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
#include "ds41_gemv_tasks.hpp"
#include "ds41_launch.hpp"
#include "ds41_v41.h"
#include "ds41_wave.hpp"

namespace {

using namespace ds41_router_screen;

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

constexpr uint32_t kThreads = 128, kRows = kThreads / kLanes;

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

/* A wave bounds one row for the token blockIdx.y, whose last workgroup takes
 * the threshold: the picks-th largest of the least choices. */
__global__ void __launch_bounds__(kThreads)
    bounds_kernel(View view, const float4* x, const float* bias,
                  uint32_t n_experts, uint32_t picks, ds41_launch_steps steps,
                  ds41_read_meter meter) {
  constexpr uint32_t kFours = kDim / 4;  // of activations
  constexpr uint32_t kStepFours = kFours / kSteps;
  constexpr uint32_t kLoads = kFours / kThreads;
  static_assert(kStepFours == 2 * kThreads && kMaxExperts == 4 * kThreads);
  if (blockIdx.y == 0)
    ds41_meter_add(meter);
  __shared__ float4 xs[kFours];
  __shared__ float2 parts[kRows][kBlocks];
  __shared__ bool last;
  const uint32_t token = blockIdx.y, lane = threadIdx.x % kLanes,
                 wave = threadIdx.x / kLanes, row = blockIdx.x * kRows + wave;
  /* The codes do not depend on the launch waited for. */
  const ds41_gemv_tasks::OnceRead sketch(view.rows + (uint64_t)row * kRowBytes);
  const uint32_t scales[2] = {sketch.Word(lane * 8), sketch.Word(lane * 8 + 4)};
  uint4 c[kSteps];
#pragma unroll
  for (uint32_t p = 0; p < kSteps; p++)
    c[p] = sketch.Words4(kScaleBytes + (p * kLanes + lane) * kCodeBytes);
  ds41_steps_wait(steps);

  /* The k-th four of block b of a step lies at k * 32 + b: a wave's lanes then
   * read banks of their own. */
  x += token * kFours;
  float4 v[kLoads];
#pragma unroll
  for (uint32_t s = 0; s < kLoads; s++) {
    const uint32_t at = s * kThreads + threadIdx.x;
    v[s] = x[at / kStepFours * kStepFours + at % 32 * 8 + at % kStepFours / 32];
  }
#pragma unroll
  for (uint32_t s = 0; s < kLoads; s++)
    xs[s * kThreads + threadIdx.x] = v[s];
  /* A block's sums of ((0.5 - u_j) / 7.5 - 1) x_j and x_j^2, in the four waves'
   * parts. */
#pragma unroll
  for (uint32_t p = 0; p < kSteps; p++) {
    float2 part = make_float2(0.0f, 0.0f);
#pragma unroll
    for (uint32_t h = 0; h < 2; h++) {
      const float4 f = v[2 * p + h];
      const float four[4] = {f.x, f.y, f.z, f.w};
      const uint32_t first =
          4 * (p * kStepFours + lane * 8 + h * (kThreads / 32) + wave);
#pragma unroll
      for (uint32_t i = 0; i < 4; i++) {
        part.x +=
            ((0.5f - ds41_weight_dither(first + i)) * kStep - 1.0f) * four[i];
        part.y += four[i] * four[i];
      }
    }
    parts[wave][p * kLanes + lane] = part;
  }
  __syncthreads();
  float sum = 0.0f, squares = 0.0f;
  const uint64_t packed = (uint64_t)scales[1] << 32 | scales[0];
#pragma unroll
  for (uint32_t p = 0; p < kSteps; p++) {
    const uint32_t words[4] = {c[p].x, c[p].y, c[p].z, c[p].w};
    float dot = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < 8; k++) {
      const float4 f = xs[p * kStepFours + k * 32 + lane];
      const uint32_t four = words[k / 2] >> 4 * (k % 2) & 0x0F0F0F0Fu;
      dot += (float)(four & 0xFFu) * f.x + (float)(four >> 8 & 0xFFu) * f.y +
             (float)(four >> 16 & 0xFFu) * f.z + (float)(four >> 24) * f.w;
    }
    float2 whole = make_float2(0.0f, 0.0f);
#pragma unroll
    for (uint32_t r = 0; r < kRows; r++) {
      const float2 part = parts[r][p * kLanes + lane];
      whole.x += part.x;
      whole.y += part.y;
    }
    const float s = scale_of((uint32_t)(packed >> kScaleBits * p) & kNoScale);
    sum += s * (kStep * dot + whole.x);
    squares += s * s * whole.y;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sum += ds41_xor_lane(sum, o);
    squares += ds41_xor_lane(squares, o);
  }
  if (lane == 0 && row < n_experts) {
    const float reach = kSlack * sqrtf(squares);
    const uint64_t at = (uint64_t)token * n_experts + row;
    view.upper[at] = route_score(sum + reach) + bias[row] + kMargin;
    view.lower[at] = route_score(sum - reach) + bias[row] - kMargin;
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    last = atomicAdd(view.done + token, 1u) == gridDim.x - 1u;
    if (last)
      view.done[token] = 0;
  }
  __syncthreads();
  if (!last)
    return;
  __threadfence();
  /* Each wave's largest, and of these the threshold: the smallest that fewer
   * than `picks` exceed. A value that two experts share counts once, which can
   * only lower it. */
  constexpr uint32_t kEach = kMaxExperts / kThreads;
  float own[kEach];
#pragma unroll
  for (uint32_t j = 0; j < kEach; j++) {
    const uint32_t e = j * kThreads + threadIdx.x;
    const float least =
        e < n_experts
            ? __hip_atomic_load(view.lower + (uint64_t)token * n_experts + e,
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
            : -INFINITY;
    own[j] = least > -INFINITY ? least : -INFINITY;
  }
  auto* const largest = reinterpret_cast<float*>(xs);
  for (uint32_t s = 0; s < picks; s++) {
    float v = fmaxf(fmaxf(own[0], own[1]), fmaxf(own[2], own[3]));
    v = ds41_wave_max(v);
    if (lane == 0)
      largest[wave * picks + s] = v;
#pragma unroll
    for (uint32_t j = 0; j < kEach; j++)
      own[j] = own[j] == v ? -INFINITY : own[j];
  }
  __syncthreads();
  if (wave == 0) {
    float threshold = INFINITY;
    for (uint32_t i = lane; i < kRows * picks; i += kLanes) {
      uint32_t above = 0;
      for (uint32_t o = 0; o < kRows * picks; o++)
        above += largest[o] > largest[i];
      if (above < picks)
        threshold = fminf(threshold, largest[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      threshold = fminf(threshold, ds41_xor_lane(threshold, o));
    if (lane == 0)
      view.threshold[token] = threshold;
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
  if (dim != kDim || n_experts == 0 || n_experts > kMaxExperts ||
      n_experts % kRows != 0)
    return 0;
  const View view(nullptr, n_experts);
  return (reinterpret_cast<uintptr_t>(view.done + kMaxTokens) + 255) / 256 *
         256;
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

int ds41_router_screen_bounds(const View& view, const float* x,
                              const float* bias, uint32_t n_experts,
                              uint32_t picks, uint32_t n, hipStream_t stream,
                              ds41_v41_ticket* ticket,
                              const ds41_v41_ticket* after) {
  const dim3 grid(n_experts / kRows, n);
  const ds41_read_meter meter = ds41_meter_launch(grid.x, kRows * kRowBytes);
  const auto* fours = reinterpret_cast<const float4*>(x);
  if (ticket)
    (void)ds41_launch_ticket(
        ticket, n, bounds_kernel, grid, dim3(kThreads), view, fours, bias,
        n_experts, picks,
        ds41_launch_steps{after ? after->done : nullptr,
                          after ? after->count : 0, ticket->done},
        meter);
  else
    bounds_kernel<<<grid, kThreads, 0, stream>>>(
        view, fours, bias, n_experts, picks, ds41_launch_steps{}, meter);
  return launch_ok("router bounds");
}
