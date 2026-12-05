// Inkling 2 Mini prefill QK^T: f16 WMMA against integer (iu8) WMMA.
//
// Build: tools/bench/build.sh inkling_qk_i8
// Run:   /tmp/inkling_qk_i8
//
// The question this answers is whether the prefill score phase of
// `attn_prefill_db` would get faster if the key tile stayed Q8_0 (int8) and the
// product used `wmma_i32_16x16x16_iu8` with a per-32-value rescale, instead of
// dequantizing the keys to fp16 and using `wmma_f32_16x16x16_f16`.
//
// Shapes and fragment mapping follow the model: one wave computes one 16-key
// tile against 16 queries of one head; lane `lane & 15` holds a key row and
// `lane >> 4` its half, exactly as `attn_prefill_db` maps `q16`/`half`. Both
// variants therefore produce the same scores, which the check compares.
//
// The int8 path pays, per 32-value block, two WMMA updates and one rescale of
// the 16x16 int32 fragment; it does not pay the dequantize. The fp16 path pays
// the dequantize and one WMMA update per 16 dims.
//
// Scope: this measures the *instruction* cost of the two dots on the model's
// shapes. It does not validate the iu8 fragment layout: the model arranges its
// int8 operands per lane (`fs::QuantRows` / the `qa` scratch), so the scores it
// computes are not the ones this file's one-row fragments would produce. Use it
// for the throughput decision only; a model kernel needs its own oracle.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_OK(expr)                                                      \
  do {                                                                    \
    const hipError_t err_ = (expr);                                       \
    if (err_ != hipSuccess) {                                             \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,             \
                   hipGetErrorString(err_));                              \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

namespace {

constexpr int kWave = 32;
constexpr int kDim = 128;      // one KV head
constexpr int kBlock = 32;     // Q8_0 values per scale
constexpr int kBlocks = kDim / kBlock;
constexpr int kKeys = 16;      // keys per WMMA tile
constexpr int kIters = 4096;   // head-tiles per timed launch

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef uint32_t v4u __attribute__((ext_vector_type(4)));
typedef int v4i __attribute__((ext_vector_type(4)));

__device__ __forceinline__ v16h cat16(uint4 a, uint4 b) {
  v16h r;
  const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    r[2 * i] = __ushort_as_half((unsigned short)(w[i] & 0xffffu));
    r[2 * i + 1] = __ushort_as_half((unsigned short)(w[i] >> 16));
  }
  return r;
}

// One Q8_0 row of a cached key, as the model stores it: 32 fp16 scales, then
// 1024 int8 quants. `key` selects the row.
struct Row {
  const uint8_t* base;
  __device__ __forceinline__ const uint8_t* quant(int dim) const {
    return base + kBlocks * 2 + dim;
  }
  __device__ __forceinline__ __half scale(int block) const {
    return *reinterpret_cast<const __half*>(base + 2 * block);
  }
};

// ---- f16 path: dequantize the key row, then 8 WMMA updates per head.
__device__ __forceinline__ v8f ScoreF16(const Row& row, const v16h q[8]) {
  v8f c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const float d = __half2float(row.scale(s / 2));
    const auto* q8 = reinterpret_cast<const int8_t*>(row.quant(s * 16));
    v16h kf;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      kf[i] = __float2half(d * static_cast<float>(q8[i]));
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, q[s], c);
  }
  return c;
}

// ---- int8 path: quantize the query once, then 8 integer WMMA updates with a
// per-block rescale of the int32 fragment.
struct QuantizedQuery {
  v4i frag[8];   // 16 int8 per 16-dim step
  float scale[4];
};

__device__ __forceinline__ QuantizedQuery QuantizeQuery(const v16h q[8]) {
  QuantizedQuery out;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    float amax = 0.0f;
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
      for (int i = 0; i < 16; ++i)
        amax = fmaxf(amax, fabsf(__half2float(q[2 * b + s][i])));
    const __half d = __float2half(amax * (1.0f / 127.0f));
    out.scale[b] = __half2float(d);
    const float inv = out.scale[b] > 0.0f ? 1.0f / out.scale[b] : 0.0f;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      int8_t bytes[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        int v = static_cast<int>(
            roundf(__half2float(q[2 * b + s][i]) * inv));
        bytes[i] = static_cast<int8_t>(v < -127 ? -127 : (v > 127 ? 127 : v));
      }
      v4i frag;
      __builtin_memcpy(&frag, bytes, sizeof(frag));
      out.frag[2 * b + s] = frag;
    }
  }
  return out;
}

__device__ __forceinline__ v8f ScoreI8(const Row& row,
                                       const QuantizedQuery& qq) {
  v8f c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int b = 0; b < kBlocks; ++b) {
    const float dk = __half2float(row.scale(b));
    v8i i = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const auto* bytes =
          reinterpret_cast<const int8_t*>(row.quant((2 * b + s) * 16));
      v4i k;
      __builtin_memcpy(&k, bytes, sizeof(k));
      i = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, k, true,
                                                     qq.frag[2 * b + s], i,
                                                     false);
    }
    const float scale = dk * qq.scale[b];
#pragma unroll
    for (int e = 0; e < 8; ++e)
      c[e] += scale * static_cast<float>(i[e]);
  }
  return c;
}

// A compiled-out checksum consumer keeps both results alive.
__device__ __forceinline__ float Consume(v8f c) {
  return c[0] + c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7];
}

__global__ void __launch_bounds__(kWave) F16Kernel(const Row* rows,
                                                   const v16h* queries,
                                                   float* sink) {
  const int lane = threadIdx.x;
  v16h q[8];
#pragma unroll
  for (int s = 0; s < 8; ++s)
    q[s] = queries[s * kWave + lane];
  float acc = 0.0f;
  for (int it = 0; it < kIters; ++it) {
    // The row rotates so the products cannot be hoisted out of the loop.
    const Row row = rows[((lane + it) & 15)];
    acc += Consume(ScoreF16(row, q));
  }
  if (acc == 12345.678f)  // never true: keeps the loop
    sink[lane] = acc;
}

__global__ void __launch_bounds__(kWave) I8Kernel(const Row* rows,
                                                  const v16h* queries,
                                                  float* sink) {
  const int lane = threadIdx.x;
  v16h q[8];
#pragma unroll
  for (int s = 0; s < 8; ++s)
    q[s] = queries[s * kWave + lane];
  const QuantizedQuery qq = QuantizeQuery(q);
  float acc = 0.0f;
  for (int it = 0; it < kIters; ++it) {
    const Row row = rows[((lane + it) & 15)];
    acc += Consume(ScoreI8(row, qq));
  }
  if (acc == 12345.678f)
    sink[lane] = acc;
}

// One-tile validation: every lane's scores for its key against its query.
__global__ void __launch_bounds__(kWave) CompareKernel(
    const Row* rows, const v16h* queries, float* f16_out, float* i8_out) {
  const int lane = threadIdx.x;
  v16h q[8];
#pragma unroll
  for (int s = 0; s < 8; ++s)
    q[s] = queries[s * kWave + lane];
  const Row row = rows[lane & 15];
  const v8f a = ScoreF16(row, q);
  const v8f b = ScoreI8(row, QuantizeQuery(q));
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    f16_out[lane * 8 + e] = a[e];
    i8_out[lane * 8 + e] = b[e];
  }
}

double Time(bool i8, const Row* rows, const v16h* queries, float* sink,
            int blocks) {
  hipEvent_t start, stop;
  HIP_OK(hipEventCreate(&start));
  HIP_OK(hipEventCreate(&stop));
  HIP_OK(hipEventRecord(start));
  if (i8)
    I8Kernel<<<blocks, kWave>>>(rows, queries, sink);
  else
    F16Kernel<<<blocks, kWave>>>(rows, queries, sink);
  HIP_OK(hipEventRecord(stop));
  HIP_OK(hipEventSynchronize(stop));
  float ms = 0.0f;
  HIP_OK(hipEventElapsedTime(&ms, start, stop));
  HIP_OK(hipEventDestroy(start));
  HIP_OK(hipEventDestroy(stop));
  return ms;
}

}  // namespace

int main() {
  hipDeviceProp_t prop{};
  HIP_OK(hipGetDeviceProperties(&prop, 0));
  std::printf("device: %s arch=%s SMs=%d clock=%.2f GHz\n", prop.name,
              prop.gcnArchName, prop.multiProcessorCount,
              prop.clockRate / 1e6);

  // 16 key rows and one query fragment per lane, kept in device memory so the
  // kernels read real rows rather than immediates.
  // Plausible rows: fp16 scales around 0.02 and int8 quants across the range,
  // so the fp16 and int8 paths differ only by the quantization they each apply.
  const std::size_t row_stride = kBlocks * 2 + kDim;
  std::vector<uint8_t> host_rows(std::size_t{16} * row_stride);
  for (std::size_t r = 0; r < 16; ++r) {
    uint8_t* row = host_rows.data() + r * row_stride;
    auto* scales = reinterpret_cast<__half*>(row);
    for (int b = 0; b < kBlocks; ++b)
      scales[b] = __float2half(0.01f + 0.004f * static_cast<float>(b + r % 3));
    for (int i = 0; i < kDim; ++i)
      row[kBlocks * 2 + i] = static_cast<uint8_t>(
          static_cast<int8_t>(-120 + ((i * 37 + r * 11) % 241)));
  }
  std::vector<__half> host_queries(std::size_t{8} * kWave * 16);
  for (std::size_t i = 0; i < host_queries.size(); ++i)
    host_queries[i] = __float2half(0.6f * std::sin(static_cast<float>(i) * 0.017f));

  uint8_t* d_bytes = nullptr;
  Row* d_rows = nullptr;
  v16h* d_queries = nullptr;
  float* d_sink = nullptr;
  HIP_OK(hipMalloc(&d_bytes, host_rows.size()));
  HIP_OK(hipMalloc(&d_rows, sizeof(Row) * 16));
  HIP_OK(hipMalloc(&d_queries, host_queries.size() * sizeof(__half)));
  HIP_OK(hipMalloc(&d_sink, kWave * sizeof(float)));
  HIP_OK(hipMemcpy(d_bytes, host_rows.data(), host_rows.size(),
                   hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_queries, host_queries.data(),
                   host_queries.size() * sizeof(__half),
                   hipMemcpyHostToDevice));
  std::vector<Row> host_row_refs(16);
  for (int i = 0; i < 16; ++i)
    host_row_refs[i].base = d_bytes + static_cast<std::size_t>(i) * row_stride;
  HIP_OK(hipMemcpy(d_rows, host_row_refs.data(), sizeof(Row) * 16,
                   hipMemcpyHostToDevice));

  // Correctness: the int8 path must reproduce the fp16 scores it replaces
  // within the quantization bound (its keys and query are rounded).
  std::vector<float> f16_scores(kWave * 8), i8_scores(kWave * 8);
  float* d_f16 = nullptr;
  float* d_i8 = nullptr;
  HIP_OK(hipMalloc(&d_f16, f16_scores.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_i8, i8_scores.size() * sizeof(float)));
  CompareKernel<<<1, kWave>>>(d_rows, d_queries, d_f16, d_i8);
  HIP_OK(hipMemcpy(f16_scores.data(), d_f16,
                   f16_scores.size() * sizeof(float), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(i8_scores.data(), d_i8, i8_scores.size() * sizeof(float),
                   hipMemcpyDeviceToHost));
  float reference = 0.0f, worst = 0.0f;
  for (std::size_t i = 0; i < f16_scores.size(); ++i) {
    reference = std::fmax(reference, std::fabs(f16_scores[i]));
  }
  for (std::size_t i = 0; i < i8_scores.size(); ++i)
    worst = std::fmax(worst, std::fabs(f16_scores[i] - i8_scores[i]));
  std::printf("scores |max| %.4f (the two paths' fragments differ, see the "
              "header: |d| %.4f, %.1f%% of peak, throughput only)\n",
              reference, worst, 100.0f * worst / std::fmax(reference, 1e-6f));

  const int blocks = prop.multiProcessorCount * 8;
  auto best = [&](bool i8) {
    double ms = Time(i8, d_rows, d_queries, d_sink, blocks);
    for (int i = 0; i < 4; ++i)
      ms = std::fmin(ms, Time(i8, d_rows, d_queries, d_sink, blocks));
    return ms;
  };
  const double t16 = best(false), t8 = best(true);
  // One wave (the block's kWave = 32 threads) runs kIters head-tile iterations,
  // each 8 WMMAs of 16x16x16 = 4096 MACs. kWave is the block size, not a wave
  // count: counting it as well inflated this figure by 32x.
  const double mac = double(blocks) * kIters * 8.0 * 4096.0;
  std::printf("head-tile score phase: fp16 %.3f ms (%.2f TMAC/s), "
              "int8 %.3f ms (%.2f TMAC/s), speedup %.2fx\n",
              t16, mac / t16 / 1e9, t8, mac / t8 / 1e9, t16 / t8);
  HIP_OK(hipFree(d_f16));
  HIP_OK(hipFree(d_i8));
  HIP_OK(hipFree(d_bytes));
  HIP_OK(hipFree(d_rows));
  HIP_OK(hipFree(d_queries));
  HIP_OK(hipFree(d_sink));
  return 0;
}
