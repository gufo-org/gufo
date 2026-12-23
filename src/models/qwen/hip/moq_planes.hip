#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <exception>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/platform/pages.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <memory>

#include "src/families/qwen/hip_common/quant_ops.hpp"
#include "src/models/qwen/hip/detail/moq_planes.hpp"

namespace gufo::hip {
namespace {

constexpr std::size_t kBlock = 32;
constexpr std::size_t kBlockBytes = 18;  // F16 scale + 32 four-bit indices
constexpr int kThreads = 256;

__constant__ float kGrid[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                1,    13,   25,  38,  53,  69,  89,  113};

__device__ std::uint8_t NearestIndex(float scaled) {
  int lo = 0;
  int hi = 15;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (scaled > 0.5F * (kGrid[mid] + kGrid[mid + 1]))
      lo = mid + 1;
    else
      hi = mid;
  }
  return static_cast<std::uint8_t>(lo);
}

// Round-to-nearest IQ4_NL of 32 values: the value of largest magnitude sets
// the scale onto the grid's end, refitted by least squares for the chosen
// points. Writes the block and leaves its dequantized values in `fit`.
__device__ void QuantizeBlock(const float* x, std::uint8_t* out, float* fit) {
#pragma clang fp contract(off)
  float peak = 0.0F;
#pragma unroll
  for (std::size_t i = 0; i < kBlock; ++i)
    if (fabsf(x[i]) > fabsf(peak))
      peak = x[i];
  std::uint8_t q[kBlock] = {};
  float d = peak / kGrid[0];
  if (d != 0.0F) {
#pragma unroll
    for (std::size_t i = 0; i < kBlock; ++i)
      q[i] = NearestIndex(x[i] / d);
    float num = 0.0F;
    float den = 0.0F;
#pragma unroll
    for (std::size_t i = 0; i < kBlock; ++i) {
      num += kGrid[q[i]] * x[i];
      den += kGrid[q[i]] * kGrid[q[i]];
    }
    if (num != 0.0F && den > 0.0F) {
      d = num / den;
#pragma unroll
      for (std::size_t i = 0; i < kBlock; ++i)
        q[i] = NearestIndex(x[i] / d);
    }
  }
  const auto scale = static_cast<_Float16>(d);
  std::uint16_t bits;
  __builtin_memcpy(&bits, &scale, sizeof(bits));
  out[0] = static_cast<std::uint8_t>(bits & 0xFFU);
  out[1] = static_cast<std::uint8_t>(bits >> 8);
#pragma unroll
  for (std::size_t j = 0; j < kBlock / 2; ++j)
    out[2 + j] = static_cast<std::uint8_t>(q[j] | (q[j + kBlock / 2] << 4));
  const float stored = static_cast<float>(scale);
#pragma unroll
  for (std::size_t i = 0; i < kBlock; ++i)
    fit[i] = stored * kGrid[q[i]];
}

__device__ float Half(const std::uint8_t* p) {
  const std::uint16_t bits =
      static_cast<std::uint16_t>(p[0] | (static_cast<unsigned>(p[1]) << 8));
  _Float16 h;
  __builtin_memcpy(&h, &bits, sizeof(h));
  return static_cast<float>(h);
}

// The value of element `i` of 32-value block `b` of a reference tensor.
template<core::GgmlType kType>
__device__ float ReferenceValue(const std::uint8_t* tensor, std::size_t b,
                                std::size_t i) {
  if constexpr (kType == core::GgmlType::kQ8_0) {
    const std::uint8_t* p = tensor + b * 34;
    return Half(p) * static_cast<float>(static_cast<std::int8_t>(p[2 + i]));
  } else if constexpr (kType == core::GgmlType::kBF16) {
    const std::uint8_t* p = tensor + (b * kBlock + i) * 2;
    return __uint_as_float((static_cast<std::uint32_t>(p[0]) |
                            (static_cast<std::uint32_t>(p[1]) << 8))
                           << 16);
  } else if constexpr (kType == core::GgmlType::kF16) {
    return Half(tensor + (b * kBlock + i) * 2);
  } else {
    return reinterpret_cast<const float*>(tensor)[b * kBlock + i];
  }
}

// One thread per 32-value block: the reference block minus the base block,
// quantized to IQ4_NL. The base is read as the decode kernels read it.
template<core::GgmlType kType>
__global__ __launch_bounds__(kThreads) void ResidualKernel(
    const std::uint8_t* __restrict__ reference, core::GgmlType base_type,
    const void* __restrict__ base, std::size_t blocks,
    std::uint8_t* __restrict__ residual) {
#pragma clang fp contract(off)
  const std::size_t b =
      static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (b >= blocks)
    return;
  float x[kBlock];
#pragma unroll
  for (std::size_t h = 0; h < 2; ++h) {
    QuantSub16 sub;
    DecodeQuantSub16(base_type, base, 2 * b + h, sub);
#pragma unroll
    for (std::size_t j = 0; j < 16; ++j) {
      const float value = sub.scale * static_cast<float>(sub.q[j]) - sub.offset;
      x[16 * h + j] = ReferenceValue<kType>(reference, b, 16 * h + j) - value;
    }
  }
  float fit[kBlock];
  QuantizeBlock(x, residual + b * kBlockBytes, fit);
}

bool LaunchResidual(core::GgmlType reference_type, const void* reference,
                    core::GgmlType base_type, const void* base,
                    std::size_t blocks, void* residual, hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>((blocks + kThreads - 1) / kThreads));
  const auto* ref = static_cast<const std::uint8_t*>(reference);
  auto* out = static_cast<std::uint8_t*>(residual);
  switch (reference_type) {
    case core::GgmlType::kQ8_0:
      ResidualKernel<core::GgmlType::kQ8_0>
          <<<grid, kThreads, 0, stream>>>(ref, base_type, base, blocks, out);
      break;
    case core::GgmlType::kBF16:
      ResidualKernel<core::GgmlType::kBF16>
          <<<grid, kThreads, 0, stream>>>(ref, base_type, base, blocks, out);
      break;
    case core::GgmlType::kF16:
      ResidualKernel<core::GgmlType::kF16>
          <<<grid, kThreads, 0, stream>>>(ref, base_type, base, blocks, out);
      break;
    case core::GgmlType::kF32:
      ResidualKernel<core::GgmlType::kF32>
          <<<grid, kThreads, 0, stream>>>(ref, base_type, base, blocks, out);
      break;
    default:
      return false;
  }
  return hipGetLastError() == hipSuccess;
}

bool AcceptedBase(core::GgmlType type) {
  switch (type) {
    case core::GgmlType::kQ8_0:
    case core::GgmlType::kQ6_K:
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ3_K:
    case core::GgmlType::kIQ4_NL:
    case core::GgmlType::kIQ4_XS:
    case core::GgmlType::kIQ3_S:
      return true;
    default:
      return false;
  }
}

bool AcceptedReference(core::GgmlType type) {
  return type == core::GgmlType::kQ8_0 || type == core::GgmlType::kBF16 ||
         type == core::GgmlType::kF16 || type == core::GgmlType::kF32;
}

void* Allocate(std::size_t bytes, const void* host_key,
               std::vector<QwenGpuWeightRegion>& regions) {
  void* device = nullptr;
  if (AllocateDevice(&device, bytes) != hipSuccess)
    return nullptr;
  QwenGpuWeightRegion region;
  region.host_data = host_key != nullptr ? host_key : device;
  region.device_data = device;
  region.size = bytes;
  region.owns_device_allocation = true;
  regions.push_back(region);
  return device;
}

// Splits the projections on the device: each source tensor is copied into
// one device staging buffer, sized for the largest, and split from there into
// its two planes.
class Splitter {
public:
  explicit Splitter(std::vector<QwenGpuWeightRegion>& regions)
      : regions_(regions) {}
  Splitter(const Splitter&) = delete;
  Splitter& operator=(const Splitter&) = delete;
  ~Splitter() {
    if (staging_ != nullptr)
      (void)hipFree(staging_);
    for (void* chunk : chunks_)
      if (chunk != nullptr)
        (void)hipHostFree(chunk);
  }

  // Copies `bytes` of the read-only mapping at `host` to `device` much as the
  // whole-file upload does: sixteen workers each stage 4 MiB chunks (small, so
  // a projection keeps them all busy) through their own pinned buffer, and the
  // mapping's pages are dropped as they go.
  // A hipMemcpy straight from the mapping would pin its pages instead.
  bool CopyMapped(const void* host, std::size_t bytes, void* device) {
    constexpr std::size_t kChunkBytes = 4ULL << 20;
    constexpr std::size_t kWorkers = 16;
    if (chunks_.empty())
      chunks_.assign(kWorkers, nullptr);
    auto* dst = static_cast<std::uint8_t*>(device);
    // Norms and other small tensors take one chunk on this thread.
    if (bytes <= kChunkBytes || !platform::CanVisitMappedChunks()) {
      platform::PrefaultMappedRange(host, bytes);
      if (chunks_[0] == nullptr &&
          hipHostMalloc(&chunks_[0], kChunkBytes) != hipSuccess)
        return false;
      for (std::size_t offset = 0; offset < bytes; offset += kChunkBytes) {
        const std::size_t size = std::min(kChunkBytes, bytes - offset);
        std::memcpy(chunks_[0], static_cast<const std::uint8_t*>(host) + offset,
                    size);
        if (hipMemcpy(dst + offset, chunks_[0], size, hipMemcpyHostToDevice) !=
            hipSuccess)
          return false;
      }
      return true;
    }
    // The visit runs over whole pages around the tensor.
    constexpr std::uintptr_t kPage = 4096;
    const auto address = reinterpret_cast<std::uintptr_t>(host);
    const std::uintptr_t start = address & ~(kPage - 1);
    const std::size_t lead = address - start;
    const std::size_t span = (lead + bytes + kPage - 1) & ~(kPage - 1);
    std::atomic<bool> ok{true};
    try {
      platform::VisitMappedChunks(
          reinterpret_cast<const void*>(start), span, kChunkBytes, kWorkers,
          [&](std::size_t worker, std::size_t offset, const void* chunk,
              std::size_t size) {
            const std::size_t first = std::max(offset, lead);
            const std::size_t last = std::min(offset + size, lead + bytes);
            if (first >= last)
              return true;
            if (chunks_[worker] == nullptr &&
                hipHostMalloc(&chunks_[worker], kChunkBytes) != hipSuccess) {
              ok = false;
              return false;
            }
            std::memcpy(
                chunks_[worker],
                static_cast<const std::uint8_t*>(chunk) + (first - offset),
                last - first);
            if (hipMemcpy(dst + (first - lead), chunks_[worker], last - first,
                          hipMemcpyHostToDevice) != hipSuccess) {
              ok = false;
              return false;
            }
            return true;
          });
    } catch (...) {
      return false;
    }
    return ok;
  }

  bool Reserve(std::size_t bytes) {
    if (bytes <= staging_bytes_)
      return true;
    if (staging_ != nullptr)
      (void)hipFree(staging_);
    staging_ = nullptr;
    staging_bytes_ = 0;
    if (AllocateDevice(&staging_, bytes) != hipSuccess)
      return false;
    staging_bytes_ = bytes;
    return true;
  }

  // The residual of one projection: `base` is the 4-bit tensor in device
  // memory, `reference` the same tensor in the higher-precision GGUF mapping.
  // Leaves `residual` empty when both store the same format, which for these
  // files means the same values.
  bool Residual(const models::QwenTensorRef& base,
                const models::QwenTensorRef& reference,
                models::QwenTensorRef& residual, std::string* error_msg) {
    residual = {};
    if (base.empty())
      return true;
    const std::size_t n = base.num_elements;
    if (reference.num_elements != n || n % kBlock != 0) {
      if (error_msg != nullptr)
        *error_msg = "--moq: the 8-bit model does not match the 4-bit model";
      return false;
    }
    if (base.type == reference.type)
      return true;
    if (!AcceptedBase(base.type) || !AcceptedReference(reference.type)) {
      if (error_msg != nullptr)
        *error_msg =
            "--moq: unsupported tensor formats for the residual plane";
      return false;
    }
    const std::size_t blocks = n / kBlock;
    const std::size_t reference_bytes = reference.EncodedSizeBytes();
    const std::size_t bytes = blocks * kBlockBytes;
    void* device = Allocate(bytes, nullptr, regions_);
    if (device == nullptr || !Reserve(reference_bytes)) {
      if (error_msg != nullptr)
        *error_msg = "Mixture of Quants: out of device memory for the residual";
      return false;
    }
    if (!CopyMapped(reference.data, reference_bytes, staging_) ||
        !LaunchResidual(reference.type, staging_, base.type, base.data, blocks,
                        device, nullptr) ||
        hipDeviceSynchronize() != hipSuccess) {
      if (error_msg != nullptr)
        *error_msg = "Mixture of Quants: cannot build a residual plane";
      return false;
    }
    platform::ReleaseMappedPages(reference.data, reference_bytes);
    residual.data = device;
    residual.type = core::GgmlType::kIQ4_NL;
    residual.num_elements = n;
    residual.available_bytes = bytes;
    return true;
  }

private:
  std::vector<QwenGpuWeightRegion>& regions_;
  void* staging_{nullptr};
  std::size_t staging_bytes_{0};
  std::vector<void*> chunks_;  // pinned, one per copy worker
};

constexpr int kMarginThreads = 1024;

// One block per row: the top two logits, then the softmax normaliser over the
// logits within 30 of the top (each further one adds under e^-30).
__global__ __launch_bounds__(kMarginThreads) void MarginKernel(
    const float* __restrict__ logits, std::size_t n, float* __restrict__ out) {
  logits += static_cast<std::size_t>(blockIdx.x) * n;
  out += blockIdx.x;
  __shared__ float top[kMarginThreads];
  __shared__ float second[kMarginThreads];
  const unsigned t = threadIdx.x;
  float a = -INFINITY;
  float b = -INFINITY;
  for (std::size_t i = t; i < n; i += kMarginThreads) {
    const float v = logits[i];
    if (v > a) {
      b = a;
      a = v;
    } else if (v > b) {
      b = v;
    }
  }
  top[t] = a;
  second[t] = b;
  __syncthreads();
  for (unsigned stride = kMarginThreads / 2; stride > 0; stride /= 2) {
    if (t < stride) {
      const float a2 = top[t + stride];
      const float b2 = second[t + stride];
      const float a1 = top[t];
      top[t] = fmaxf(a1, a2);
      second[t] = fmaxf(fminf(a1, a2), fmaxf(second[t], b2));
    }
    __syncthreads();
  }
  const float l1 = top[0];
  const float l2 = second[0];
  __syncthreads();
  float z = 0.0F;
  for (std::size_t i = t; i < n; i += kMarginThreads) {
    const float v = logits[i];
    if (v > l1 - 30.0F)
      z += expf(v - l1);
  }
  top[t] = z;
  __syncthreads();
  for (unsigned stride = kMarginThreads / 2; stride > 0; stride /= 2) {
    if (t < stride)
      top[t] += top[t + stride];
    __syncthreads();
  }
  if (t == 0)
    *out = (1.0F - expf(l2 - l1)) / top[0];
}

}  // namespace

bool LaunchMoqResidual(core::GgmlType reference_type, const void* reference,
                       core::GgmlType base_type, const void* base,
                       std::size_t blocks, void* residual, hipStream_t stream) {
  return LaunchResidual(reference_type, reference, base_type, base, blocks,
                        residual, stream);
}

bool LaunchMoqMargins(const float* logits, std::size_t rows, std::size_t vocab,
                      float* margins, hipStream_t stream) {
  if (rows == 0)
    return true;
  MarginKernel<<<static_cast<unsigned>(rows), kMarginThreads, 0, stream>>>(
      logits, vocab, margins);
  return hipGetLastError() == hipSuccess;
}

namespace {

using Field = models::QwenTensorRef models::QwenLayerWeights::*;
constexpr Field kProjections[] = {&models::QwenLayerWeights::attn_q,
                                  &models::QwenLayerWeights::attn_k,
                                  &models::QwenLayerWeights::attn_v,
                                  &models::QwenLayerWeights::attn_output,
                                  &models::QwenLayerWeights::attn_qkv,
                                  &models::QwenLayerWeights::attn_gate,
                                  &models::QwenLayerWeights::ssm_alpha,
                                  &models::QwenLayerWeights::ssm_beta,
                                  &models::QwenLayerWeights::ssm_out,
                                  &models::QwenLayerWeights::ffn_gate,
                                  &models::QwenLayerWeights::ffn_up,
                                  &models::QwenLayerWeights::ffn_down};

bool BuildResidual(const models::QwenModelWeights& base,
                   const models::QwenModelWeights& reference,
                   models::QwenModelWeights& residual,
                   std::vector<QwenGpuWeightRegion>& regions,
                   std::string* error_msg) {
  const auto& a = base.config;
  const auto& b = reference.config;
  if (a.hidden_size != b.hidden_size || a.num_layers != b.num_layers ||
      a.vocab_size != b.vocab_size ||
      a.intermediate_size != b.intermediate_size ||
      base.layers.size() != reference.layers.size()) {
    if (error_msg != nullptr)
      *error_msg = "--moq: the 8-bit model is not the same model";
    return false;
  }
  residual = {};
  residual.config = base.config;
  residual.layers.resize(base.layers.size());
  Splitter splitter(regions);
  if (!splitter.Residual(base.token_embd, reference.token_embd,
                         residual.token_embd, error_msg) ||
      !splitter.Residual(base.output, reference.output, residual.output,
                         error_msg))
    return false;
  for (std::size_t l = 0; l < base.layers.size(); ++l) {
    residual.layers[l].is_full_attention = base.layers[l].is_full_attention;
    for (const Field field : kProjections)
      if (!splitter.Residual(base.layers[l].*field,
                             reference.layers[l].*field,
                             residual.layers[l].*field, error_msg))
        return false;
  }
  if (residual.output.empty() && residual.layers.front().ffn_down.empty()) {
    if (error_msg != nullptr)
      *error_msg = "--moq: the model is already 8-bit; serve the 4-bit model";
    return false;
  }
  return true;
}

}  // namespace

bool BuildMixtureOfQuantsResidual(const models::QwenModelWeights& base,
                                  const models::QwenModelWeights& reference,
                                  models::QwenModelWeights& residual,
                                  std::vector<QwenGpuWeightRegion>& regions,
                                  std::string* error_msg) {
  // Reading the mapping can throw (a page that cannot be read); the caller
  // releases `regions` on failure, as for the whole-file upload.
  try {
    return BuildResidual(base, reference, residual, regions, error_msg);
  } catch (const std::exception& e) {
    if (error_msg != nullptr)
      *error_msg = std::string("Mixture of Quants: ") + e.what();
    return false;
  }
}

}  // namespace gufo::hip
