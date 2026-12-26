#include "src/models/nemochonk_nano/vision/nemochonk_vision_encoder.hpp"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/host_allocations.hpp>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gufo::models::nemochonk::vision {
namespace {

using Bf16 = hip_bfloat16;

constexpr unsigned kHidden = 2048;
constexpr unsigned kHeads = 16;
constexpr unsigned kHeadDim = kHidden / kHeads;  // 128
constexpr unsigned kFfn = 6144;
constexpr unsigned kLayers = 30;
constexpr unsigned kPatchDim = 3 * kPatchSize * kPatchSize;  // 588
constexpr unsigned kMergeDim = kHidden * kSpatialMerge * kSpatialMerge;
constexpr unsigned kOut = kOutputWidth;
/// Rotary pairs of a head: the first half follow the patch row, the second
/// its column.
constexpr unsigned kPairs = kHeadDim / 2;
/// Patches per side of the largest image (1540 / 14).
constexpr unsigned kMaxPatchSide = kMaxImageSize / kPatchSize;
constexpr float kEps = 1e-5F;
constexpr unsigned kThreads = 256;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    (void)hipGetLastError();
    throw std::runtime_error(std::string("nemochonk vision: ") + what + ": " +
                             hipGetErrorString(e));
  }
}
void CheckBlas(hipblasStatus_t s, const char* what) {
  if (s != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("nemochonk vision hipBLAS ") + what +
                             ": " + std::to_string(static_cast<int>(s)));
}
unsigned Blocks(std::size_t n) {
  return static_cast<unsigned>((n + kThreads - 1) / kThreads);
}

std::uint16_t ToBf16Bits(float x) {
  const auto bits = std::bit_cast<std::uint32_t>(x);
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U)
    return static_cast<std::uint16_t>((bits >> 16) | 0x40U);
  return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16) & 1U)) >>
                                    16);
}

/// A device buffer freed with the object.
struct Buffer {
  void* data{nullptr};
  Buffer() = default;
  explicit Buffer(std::size_t bytes) {
    if (bytes != 0)
      Check(gufo::hip::AllocateDevice(&data, bytes), "scratch");
  }
  ~Buffer() {
    if (data != nullptr)
      (void)hipFree(data);
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& o) noexcept : data(std::exchange(o.data, nullptr)) {}
  Buffer& operator=(Buffer&& o) noexcept {
    std::swap(data, o.data);
    return *this;
  }
  template<class T>
  [[nodiscard]] T* As() const {
    return static_cast<T*>(data);
  }
};

__device__ __forceinline__ float Round(float x) {
  return static_cast<float>(Bf16(x));
}
__device__ __forceinline__ float F(Bf16 x) {
  return static_cast<float>(x);
}

/// Sum over the block (kThreads threads).
__device__ float BlockSum(float v, float* scratch) {
  for (int o = 16; o > 0; o /= 2)
    v += __shfl_xor(v, o, 32);
  const unsigned wave = threadIdx.x / 32;
  const unsigned lane = threadIdx.x % 32;
  if (lane == 0)
    scratch[wave] = v;
  __syncthreads();
  float s = 0.0F;
  for (unsigned w = 0; w < kThreads / 32; ++w)
    s += scratch[w];
  __syncthreads();
  return s;
}

/// pack_image_patches: patch (r, c) of the image holds its 14x14 pixels in
/// the conv weight's (channel, row, column) order, as BF16 (`.to(dtype)`).
__global__ void Patchify(const float* chw, Bf16* patches, unsigned width,
                         unsigned height, unsigned grid_w, unsigned count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{count} * kPatchDim)
    return;
  const unsigned patch = static_cast<unsigned>(i / kPatchDim);
  const unsigned e = static_cast<unsigned>(i % kPatchDim);
  const unsigned ch = e / (kPatchSize * kPatchSize);
  const unsigned py = e / kPatchSize % kPatchSize;
  const unsigned px = e % kPatchSize;
  const unsigned y = patch / grid_w * kPatchSize + py;
  const unsigned x = patch % grid_w * kPatchSize + px;
  patches[i] = Bf16(chw[(std::size_t{ch} * height + y) * width + x]);
}

/// vLLM's RMSNorm (rms_norm kernel): x * rsqrt(mean(x^2) + eps) in FP32,
/// rounded to BF16, times the BF16 weight (rounded).
__global__ void RmsNorm(const Bf16* x, const float* w, Bf16* out,
                        unsigned width) {
  __shared__ float scratch[kThreads / 32];
  const Bf16* row = x + std::size_t{blockIdx.x} * width;
  float s = 0.0F;
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    const float v = F(row[j]);
    s += v * v;
  }
  const float scale =
      rsqrtf(BlockSum(s, scratch) / static_cast<float>(width) + kEps);
  Bf16* o = out + std::size_t{blockIdx.x} * width;
  for (unsigned j = threadIdx.x; j < width; j += kThreads)
    o[j] = Bf16(Round(F(row[j]) * scale) * w[j]);
}

/// The fused wqkv output [count][3 * 2048] split into head-major q, k
/// [head][padded][128] and transposed v [head][128][padded], q and k rotated
/// (apply_rotary_emb_vit: complex pairs (2j, 2j + 1) times freqs_cis of the
/// patch's (row, column), in FP32, rounded to BF16).
__global__ void QkvRope(const Bf16* qkv, const float2* rope_rows,
                        const float2* rope_cols, Bf16* q, Bf16* k, Bf16* vt,
                        unsigned count, unsigned padded, unsigned grid_w) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{count} * (kHidden / 2))
    return;
  const unsigned token = static_cast<unsigned>(i / (kHidden / 2));
  const unsigned pair_all = static_cast<unsigned>(i % (kHidden / 2));
  const unsigned head = pair_all / kPairs;
  const unsigned pair = pair_all % kPairs;
  const unsigned r = token / grid_w;
  const unsigned c = token % grid_w;
  // freqs_cis[r, c]: the row frequencies first, then the column ones.
  const float2 cs = pair < kPairs / 2
                        ? rope_rows[r * (kPairs / 2) + pair]
                        : rope_cols[c * (kPairs / 2) + (pair - kPairs / 2)];
  const Bf16* row = qkv + std::size_t{token} * 3 * kHidden;
  const unsigned d = head * kHeadDim + 2 * pair;
  const float q0 = F(row[d]), q1 = F(row[d + 1]);
  const float k0 = F(row[kHidden + d]), k1 = F(row[kHidden + d + 1]);
  const std::size_t t =
      (std::size_t{head} * padded + token) * kHeadDim + 2 * pair;
  q[t] = Bf16(q0 * cs.x - q1 * cs.y);
  q[t + 1] = Bf16(q0 * cs.y + q1 * cs.x);
  k[t] = Bf16(k0 * cs.x - k1 * cs.y);
  k[t + 1] = Bf16(k0 * cs.y + k1 * cs.x);
  const std::size_t v0 = (std::size_t{head} * kHeadDim + 2 * pair) * padded;
  vt[v0 + token] = row[2 * kHidden + d];
  vt[v0 + padded + token] = row[2 * kHidden + d + 1];
}

using Bf16x16 = __attribute__((__vector_size__(16 * sizeof(short)))) short;
using Float8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;
constexpr unsigned kDimSteps = kHeadDim / 16;
constexpr unsigned kAttnWaves = 8;
constexpr unsigned kAttnQueries = 16 * kAttnWaves;
constexpr unsigned kKeyTile = 32;

__device__ __forceinline__ Bf16x16 LoadBf16x16(const Bf16* p) {
  union {
    Bf16x16 h;
    uint4 u[2];
  } v;
  v.u[0] = *reinterpret_cast<const uint4*>(p);
  v.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return v.h;
}

__device__ __forceinline__ unsigned Bf16Bits(float x) {
  const unsigned bits = __float_as_uint(x);
  const unsigned rounded = (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
  return x != x ? (bits >> 16) | 0x40U : rounded;
}

/// Bidirectional attention over one image's patches with an online softmax
/// (as the encoder's flash attention): each wave owns 16 queries of one head
/// and walks 32-key tiles staged in LDS by the block (64-key tiles spill).
/// The 1/sqrt(128) scale folds into the exp2 argument's FMA. BF16 scores on the
/// matrix cores, FP32 softmax, BF16 probabilities times V in FP32, BF16 out.
/// The wave computes S^T = K Q^T and O^T = V^T P^T (wave32
/// v_wmma_f32_16x16x16_bf16: A holds row L%16 and 16 contiguous k, B column
/// L%16 and 16 contiguous k, accumulator element i is row 2i + L/16, column
/// L%16), so lane L keeps query L%16's softmax state; the half-waves swap
/// their probabilities for the B operand. Keys past `count` are masked; the
/// padded rows of k and columns of vt must be finite.
__global__ void __launch_bounds__(32 * kAttnWaves)
    Attention(const Bf16* q, const Bf16* k, const Bf16* vt, Bf16* out,
              unsigned count, unsigned padded) {
  constexpr float kLog2e = 1.4426950408889634F;
  const float c = kLog2e / sqrtf(static_cast<float>(kHeadDim));
  constexpr unsigned kBlocks = kKeyTile / 16;
  constexpr unsigned kKPitch = kHeadDim + 8;
  constexpr unsigned kVPitch = kKeyTile + 8;
  __shared__ __align__(16) Bf16 k_lds[kKeyTile][kKPitch];
  __shared__ __align__(16) Bf16 v_lds[kHeadDim][kVPitch];
  const unsigned lane = threadIdx.x % 32;
  const unsigned wave = threadIdx.x / 32;
  const unsigned head = blockIdx.y;
  const unsigned q0 = (blockIdx.x * kAttnWaves + wave) * 16;
  const unsigned row = lane % 16;
  const unsigned half = lane / 16;
  const Bf16* qh = q + std::size_t{head} * padded * kHeadDim;
  const Bf16* kh = k + std::size_t{head} * padded * kHeadDim;
  const Bf16* vh = vt + std::size_t{head} * kHeadDim * padded;
  Bf16x16 query[kDimSteps];
#pragma unroll
  for (unsigned s = 0; s < kDimSteps; ++s)
    query[s] = LoadBf16x16(qh + std::size_t{q0 + row} * kHeadDim + s * 16);
  Float8 acc[kDimSteps] = {};
  float m = -INFINITY, l = 0.0F;
  for (unsigned key0 = 0; key0 < count; key0 += kKeyTile) {
    __syncthreads();
    for (unsigned i = threadIdx.x; i < kKeyTile * kHeadDim / 8;
         i += 32 * kAttnWaves) {
      const unsigned kr = i / (kHeadDim / 8);
      const unsigned kc = i % (kHeadDim / 8) * 8;
      *reinterpret_cast<uint4*>(&k_lds[kr][kc]) =
          *reinterpret_cast<const uint4*>(kh +
                                          std::size_t{key0 + kr} * kHeadDim +
                                          kc);
      const unsigned vr = i / (kKeyTile / 8);
      const unsigned vc = i % (kKeyTile / 8) * 8;
      *reinterpret_cast<uint4*>(&v_lds[vr][vc]) =
          *reinterpret_cast<const uint4*>(vh + std::size_t{vr} * padded +
                                          key0 + vc);
    }
    __syncthreads();
    Float8 score[kBlocks] = {};
#pragma unroll
    for (unsigned b = 0; b < kBlocks; ++b) {
#pragma unroll
      for (unsigned s = 0; s < kDimSteps; ++s)
        score[b] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            LoadBf16x16(&k_lds[b * 16 + row][s * 16]), query[s], score[b]);
    }
    float maximum = -INFINITY;
    const bool tail = key0 + kKeyTile > count;
#pragma unroll
    for (unsigned b = 0; b < kBlocks; ++b) {
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        if (tail && key0 + b * 16 + 2 * i + half >= count)
          score[b][i] = -INFINITY;
        maximum = fmaxf(maximum, score[b][i]);
      }
    }
    // Unscaled: the scale is positive, so the maximum is the same key's.
    maximum = fmaxf(maximum, __shfl_xor(maximum, 16, 32));
    const float next = fmaxf(m, maximum);
    const float alpha = exp2f((m - next) * c);
    const float shift = next * c;
    float sum = 0.0F;
#pragma unroll
    for (unsigned b = 0; b < kBlocks; ++b) {
      unsigned mine[4];
#pragma unroll
      for (unsigned t = 0; t < 4; ++t) {
        const float p0 = exp2f(fmaf(score[b][2 * t], c, -shift));
        const float p1 = exp2f(fmaf(score[b][2 * t + 1], c, -shift));
        sum += p0;
        sum += p1;
        mine[t] = Bf16Bits(p0) | Bf16Bits(p1) << 16;
      }
      union {
        Bf16x16 h;
        unsigned u[8];
      } probs;
#pragma unroll
      for (unsigned t = 0; t < 4; ++t) {
        const unsigned other = __builtin_amdgcn_permlanex16(
            mine[t], mine[t], 0x76543210, 0xfedcba98, false, false);
        const unsigned even = half == 0 ? mine[t] : other;
        const unsigned odd = half == 0 ? other : mine[t];
        probs.u[2 * t] = __builtin_amdgcn_perm(odd, even, 0x05040100);
        probs.u[2 * t + 1] = __builtin_amdgcn_perm(odd, even, 0x07060302);
      }
#pragma unroll
      for (unsigned d = 0; d < kDimSteps; ++d) {
        if (b == 0) {
#pragma unroll
          for (unsigned i = 0; i < 8; ++i)
            acc[d][i] *= alpha;
        }
        acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            LoadBf16x16(&v_lds[d * 16 + row][b * 16]), probs.h, acc[d]);
      }
    }
    sum += __shfl_xor(sum, 16, 32);
    l = l * alpha + sum;
    m = next;
  }
  const unsigned token = q0 + row;
  if (token >= count)
    return;
  const float inv = 1.0F / l;
  Bf16* const o = out + std::size_t{token} * kHidden + head * kHeadDim;
#pragma unroll
  for (unsigned c = 0; c < kDimSteps; ++c) {
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
      o[c * 16 + 2 * i + half] = Bf16(acc[c][i] * inv);
  }
}

/// The block's residual h = x + r (BF16), then RmsNorm of h into `out`, as
/// the two separate kernels compute them. `out` may be `r`: each thread
/// reads its elements of r before it writes them.
__global__ void AddRmsNorm(Bf16* x, const Bf16* r, const float* w, Bf16* out,
                           unsigned width) {
  __shared__ float scratch[kThreads / 32];
  Bf16* row = x + std::size_t{blockIdx.x} * width;
  const Bf16* res = r + std::size_t{blockIdx.x} * width;
  float s = 0.0F;
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    const Bf16 h = Bf16(F(row[j]) + F(res[j]));
    row[j] = h;
    const float v = F(h);
    s += v * v;
  }
  const float scale =
      rsqrtf(BlockSum(s, scratch) / static_cast<float>(width) + kEps);
  Bf16* o = out + std::size_t{blockIdx.x} * width;
  for (unsigned j = threadIdx.x; j < width; j += kThreads)
    o[j] = Bf16(Round(F(row[j]) * scale) * w[j]);
}

/// SiluAndMul of the fused gate/up output [count][2 * 6144]: silu(g) * u in
/// FP32, rounded once.
__global__ void SiluMul(const Bf16* gu, Bf16* out, unsigned count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{count} * kFfn)
    return;
  const std::size_t t = i / kFfn;
  const std::size_t j = i % kFfn;
  const float g = F(gu[t * 2 * kFfn + j]);
  const float u = F(gu[t * 2 * kFfn + kFfn + j]);
  out[i] = Bf16(g / (1.0F + expf(-g)) * u);
}

/// _merge_patches_by_index: merged token (bi, bj) holds channel d of patch
/// (2 bi + i, 2 bj + j) at column 4 d + 2 i + j (F.unfold's order).
__global__ void Merge(const Bf16* x, Bf16* out, unsigned grid_w,
                      unsigned merged_w, unsigned merged) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{merged} * kMergeDim)
    return;
  const unsigned token = static_cast<unsigned>(i / kMergeDim);
  const unsigned col = static_cast<unsigned>(i % kMergeDim);
  const unsigned d = col / 4;
  const unsigned tap = col % 4;
  const unsigned y = token / merged_w * 2 + tap / 2;
  const unsigned x0 = token % merged_w * 2 + tap % 2;
  out[i] = x[(std::size_t{y} * grid_w + x0) * kHidden + d];
}

/// nn.GELU(approximate="tanh") of a BF16 tensor (computed in FP32).
__global__ void GeluTanh(Bf16* x, std::size_t n) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const float v = F(x[i]);
  const float inner = 0.7978845608028654F * (v + 0.044715F * v * v * v);
  x[i] = Bf16(0.5F * v * (1.0F + tanhf(inner)));
}

__global__ void Widen(const Bf16* x, float* out, std::size_t n) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = F(x[i]);
}

/// The scratch one Encode of a grid uses (Encode and ScratchBytes agree).
struct Scratch {
  unsigned count;   // patches
  unsigned merged;  // output rows
  unsigned padded;  // patches padded to whole query tiles
  std::size_t pixels, hidden, norm, wide, qkv_split, attn, merge;
  explicit Scratch(const ImageGrid& g)
      : count(static_cast<unsigned>(g.patches())),
        merged(static_cast<unsigned>(g.embeddings())),
        padded((count + kAttnQueries - 1) / kAttnQueries * kAttnQueries),
        pixels(std::size_t{3} * g.width() * g.height() * sizeof(float)),
        hidden(std::size_t{count} * kHidden * sizeof(Bf16)),
        // ffn input, attention output, merger input
        norm(std::max(std::size_t{count} * kFfn,
                      std::size_t{merged} * kMergeDim) *
             sizeof(Bf16)),
        // fused qkv or gate/up output; the adapter's rows
        wide(std::max(std::size_t{count} * 2 * kFfn,
                      std::size_t{merged} * 2 * kOut) *
             sizeof(Bf16)),
        qkv_split(std::size_t{3} * kHeads * padded * kHeadDim * sizeof(Bf16)),
        attn(std::size_t{count} * kHidden * sizeof(Bf16)),
        merge(std::size_t{merged} * kHidden * sizeof(Bf16)) {}
  [[nodiscard]] std::size_t Bytes() const {
    return pixels + hidden + norm + wide + qkv_split + attn + merge;
  }
};

}  // namespace

struct VisionEncoder::Impl {
  std::shared_ptr<const core::GgufReader> reader;
  std::once_flag identity_once;
  std::string identity;
  std::mutex upload_mutex;
  bool uploaded{false};
  std::size_t bytes{0};
  // BF16 device weights; the patch conv and merger, widened to F32 in the
  // GGUF, come back to BF16 (their checkpoint dtype, exactly).
  struct Layer {
    const Bf16* qkv;  // [6144][2048]: wq, wk, wv
    const Bf16* wo;
    const Bf16* gate_up;  // [12288][2048]: w1, w3
    const Bf16* down;
    const float* ln1;
    const float* ln2;
  };
  std::vector<Layer> layers;
  const Bf16* patch{nullptr};
  const float* ln_pre{nullptr};
  const float* pre_mm_norm{nullptr};
  const Bf16* merger{nullptr};
  const Bf16* w_in{nullptr};
  const Bf16* w_out{nullptr};
  const float2* rope_rows{nullptr};  // [110][32] (cos, sin)
  const float2* rope_cols{nullptr};
  std::vector<void*> allocations;
  std::unique_ptr<gufo::hip::WeightUpload> file_upload;  // while uploading
  hipblasHandle_t blas{nullptr};
  // hipBLASLt runs these shapes at 33-41 TFLOPS where hipblasGemmEx's Tensile
  // kernels reach 20-27. Each (rows, out, in) takes the heuristic's first
  // algorithm that needs no workspace: deterministic for a hipBLASLt build,
  // so an image's rows do not change between processes (timing the
  // candidates, as embedding_gemma2 does, gains about 10% more but picks by
  // noise). hipblasGemmEx remains for a shape with no such algorithm.
  struct LtPlan {
    hipblasLtMatmulDesc_t op{nullptr};
    hipblasLtMatrixLayout_t w{nullptr}, x{nullptr}, y{nullptr};
    hipblasLtMatmulAlgo_t algo{};
    bool usable{false};
    LtPlan() = default;
    LtPlan(const LtPlan&) = delete;
    LtPlan& operator=(const LtPlan&) = delete;
    ~LtPlan() {
      for (hipblasLtMatrixLayout_t l : {y, x, w})
        if (l != nullptr)
          (void)hipblasLtMatrixLayoutDestroy(l);
      if (op != nullptr)
        (void)hipblasLtMatmulDescDestroy(op);
    }
  };
  hipblasLtHandle_t lt{nullptr};
  std::map<std::tuple<unsigned, unsigned, unsigned>, std::unique_ptr<LtPlan>>
      plans;
  hipStream_t stream{nullptr};  // Encode's

  ~Impl() {
    file_upload.reset();  // its queued copies write the allocations
    plans.clear();
    if (lt != nullptr)
      (void)hipblasLtDestroy(lt);
    if (blas != nullptr)
      (void)hipblasDestroy(blas);
    for (void* p : allocations)
      (void)hipFree(p);
  }

  bool counting{false};  // Upload only adds up what it would take
  std::size_t heap_bytes{0};  // of the allocations, with the runtime's rounding

  void* Alloc(std::size_t n) {
    heap_bytes += gufo::hip::DeviceHeapBytes(n);
    if (counting)
      return nullptr;
    void* p = nullptr;
    Check(gufo::hip::AllocateDevice(&p, n), "weights");
    allocations.push_back(p);
    bytes += n;
    return p;
  }
  /// Queues a tensor's file bytes. HIP keeps the pages of a pageable copy
  /// registered with the GPU after the copy: migrating or reclaiming the
  /// file's pages would then evict every GPU queue of the process.
  void UploadFile(const std::string& name, void* dst, std::size_t n) {
    if (counting)
      return;
    std::string error;
    if (!file_upload->CopyMapped(reader->FindTensor(name)->data, n, dst,
                                 &error))
      throw std::runtime_error("nemochonk vision: upload: " + error);
  }
  /// Copies computed host values, for the same reason through a staging
  /// buffer that compaction leaves alone.
  void UploadHost(void* dst, const void* src, std::size_t n) {
    if (counting)
      return;
    gufo::hip::HostAllocations storage;
    void* staging = nullptr;
    Check(storage.Allocate(&staging, n, hipHostMallocNonCoherent), "upload staging");
    std::memcpy(staging, src, n);
    Check(hipMemcpy(dst, staging, n, hipMemcpyHostToDevice), "upload");
  }
  /// Uploads the concatenation of BF16 tensors (rows of the same width).
  const Bf16* UploadBf16(std::initializer_list<std::string> names) {
    std::size_t n = 0;
    for (const auto& name : names)
      n += reader->FindTensor(name)->ElementCount() * 2;
    auto* dst = static_cast<std::uint8_t*>(Alloc(n));
    std::size_t at = 0;
    for (const auto& name : names) {
      const std::size_t b = reader->FindTensor(name)->ElementCount() * 2;
      UploadFile(name, dst + at, b);
      at += b;
    }
    return reinterpret_cast<const Bf16*>(dst);
  }
  /// An F32 tensor of BF16 values (the GGUF widened them) back to BF16.
  const Bf16* NarrowF32(const std::string& name) {
    const auto* t = reader->FindTensor(name);
    const auto* src = static_cast<const float*>(t->data);
    std::vector<std::uint16_t> b(t->ElementCount());
    for (std::size_t i = 0; i < b.size(); ++i)
      b[i] = ToBf16Bits(src[i]);
    void* dst = Alloc(b.size() * 2);
    UploadHost(dst, b.data(), b.size() * 2);
    return static_cast<const Bf16*>(dst);
  }
  const float* UploadF32(const std::string& name) {
    const std::size_t b = reader->FindTensor(name)->ElementCount() * 4;
    void* dst = Alloc(b);
    UploadFile(name, dst, b);
    return static_cast<const float*>(dst);
  }

  void Upload() {
    const std::lock_guard lock(upload_mutex);
    if (uploaded)
      return;
    std::string error;
    file_upload =
        gufo::hip::WeightUpload::Create(reader->GetMappedRegions(), &error);
    if (!file_upload)
      throw std::runtime_error("nemochonk vision: upload: " + error);
    CheckBlas(hipblasCreate(&blas), "create");
    if (hipblasLtCreate(&lt) != HIPBLAS_STATUS_SUCCESS)
      lt = nullptr;
    TakeWeights();
    if (!file_upload->Finish(&error))
      throw std::runtime_error("nemochonk vision: upload: " + error);
    file_upload.reset();
    uploaded = true;
  }

  /// Allocates and fills every weight; with `counting`, neither.
  void TakeWeights() {
    for (unsigned il = 0; il < kLayers; ++il) {
      const std::string p = "v.blk." + std::to_string(il) + ".";
      Layer L{};
      L.qkv = UploadBf16({p + "attn_q.weight", p + "attn_k.weight",
                          p + "attn_v.weight"});
      L.wo = UploadBf16({p + "attn_out.weight"});
      L.gate_up = UploadBf16({p + "ffn_gate.weight", p + "ffn_up.weight"});
      L.down = UploadBf16({p + "ffn_down.weight"});
      L.ln1 = UploadF32(p + "ln1.weight");
      L.ln2 = UploadF32(p + "ln2.weight");
      layers.push_back(L);
    }
    patch = NarrowF32("v.patch_embd.weight");
    ln_pre = UploadF32("v.pre_ln.weight");
    pre_mm_norm = UploadF32("mm.input_norm.weight");
    merger = NarrowF32("mm.patch_merger.weight");
    w_in = UploadBf16({"mm.1.weight"});
    w_out = UploadBf16({"mm.2.weight"});
    // precompute_freqs_cis_2d on the CPU in FP32: freqs = 1 / theta^(2m /
    // 128); rows take freqs[0::2], columns freqs[1::2]; torch.polar.
    std::vector<float> freqs(kPairs);
    for (unsigned m = 0; m < kPairs; ++m)
      freqs[m] = 1.0F / std::pow(10000.0F, static_cast<float>(2 * m) /
                                               static_cast<float>(kHeadDim));
    std::vector<float2> rows(kMaxPatchSide * (kPairs / 2)),
        cols(kMaxPatchSide * (kPairs / 2));
    for (unsigned p = 0; p < kMaxPatchSide; ++p) {
      for (unsigned j = 0; j < kPairs / 2; ++j) {
        const float ar = static_cast<float>(p) * freqs[2 * j];
        const float ac = static_cast<float>(p) * freqs[2 * j + 1];
        rows[p * (kPairs / 2) + j] = {std::cos(ar), std::sin(ar)};
        cols[p * (kPairs / 2) + j] = {std::cos(ac), std::sin(ac)};
      }
    }
    void* r = Alloc(rows.size() * sizeof(float2));
    void* c = Alloc(cols.size() * sizeof(float2));
    UploadHost(r, rows.data(), rows.size() * sizeof(float2));
    UploadHost(c, cols.data(), cols.size() * sizeof(float2));
    rope_rows = static_cast<const float2*>(r);
    rope_cols = static_cast<const float2*>(c);
  }

  const LtPlan& Plan(unsigned rows, unsigned out, unsigned in) {
    auto& slot = plans[{rows, out, in}];
    if (slot != nullptr)
      return *slot;
    slot = std::make_unique<LtPlan>();
    LtPlan& p = *slot;
    const hipblasOperation_t transpose = HIPBLAS_OP_T;
    hipblasLtMatmulPreference_t pref = nullptr;
    if (lt == nullptr ||
        hipblasLtMatmulDescCreate(&p.op, HIPBLAS_COMPUTE_32F, HIP_R_32F) !=
            HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatmulDescSetAttribute(p.op, HIPBLASLT_MATMUL_DESC_TRANSA,
                                        &transpose, sizeof(transpose)) !=
            HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&p.w, HIP_R_16BF, in, out, in) !=
            HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&p.x, HIP_R_16BF, in, rows, in) !=
            HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&p.y, HIP_R_16BF, out, rows, out) !=
            HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS)
      return p;
    constexpr int kCandidates = 16;
    hipblasLtMatmulHeuristicResult_t found[kCandidates]{};
    int count = 0;
    const hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
        lt, p.op, p.w, p.x, p.y, p.y, pref, kCandidates, found, &count);
    (void)hipblasLtMatmulPreferenceDestroy(pref);
    for (int i = 0; st == HIPBLAS_STATUS_SUCCESS && i < count; ++i) {
      if (found[i].state == HIPBLAS_STATUS_SUCCESS &&
          found[i].workspaceSize == 0) {
        p.algo = found[i].algo;
        p.usable = true;
        break;
      }
    }
    return p;
  }

  /// y[rows][out] = x[rows][in] W^T, BF16 in and out, FP32 accumulation.
  void Gemm(const Bf16* w, const Bf16* x, Bf16* y, unsigned rows, unsigned out,
            unsigned in) {
    const float alpha = 1.0F, beta = 0.0F;
    if (const LtPlan& p = Plan(rows, out, in); p.usable) {
      CheckBlas(hipblasLtMatmul(lt, p.op, &alpha, w, p.w, x, p.x, &beta, y,
                                p.y, y, p.y, &p.algo, nullptr, 0, stream),
                "lt gemm");
      return;
    }
    CheckBlas(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                            static_cast<int>(out), static_cast<int>(rows),
                            static_cast<int>(in), &alpha, w, HIP_R_16BF,
                            static_cast<int>(in), x, HIP_R_16BF,
                            static_cast<int>(in), &beta, y, HIP_R_16BF,
                            static_cast<int>(out), HIPBLAS_COMPUTE_32F,
                            HIPBLAS_GEMM_DEFAULT),
              "gemm");
  }
};

VisionEncoder::VisionEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
VisionEncoder::~VisionEncoder() = default;

std::unique_ptr<VisionEncoder> VisionEncoder::Open(const std::string& path,
                                                   std::string* error) {
  const auto fail = [&](const std::string& why) {
    if (error != nullptr)
      *error = why;
    return std::unique_ptr<VisionEncoder>();
  };
  auto impl = std::make_unique<Impl>();
  std::string why;
  impl->reader = core::GgufReader::OpenFile(path, &why);
  if (!impl->reader)
    return fail("cannot open " + path + ": " + why);
  const auto& r = *impl->reader;
  if (r.GetMetadataString("general.architecture") != "clip" ||
      r.GetMetadataString("clip.projector_type") != "pixtral" ||
      r.GetMetadataBool("clip.has_vision_encoder") != true)
    return fail(path + " is not a Pixtral (clip) vision projector");
  const auto expect = [&](std::string_view key, std::uint64_t value) {
    return r.GetMetadataUint64(key) == value;
  };
  if (!expect("clip.vision.projection_dim", kOut) ||
      !expect("clip.vision.embedding_length", kHidden) ||
      !expect("clip.vision.feed_forward_length", kFfn) ||
      !expect("clip.vision.block_count", kLayers) ||
      !expect("clip.vision.attention.head_count", kHeads) ||
      !expect("clip.vision.patch_size", kPatchSize) ||
      !expect("clip.vision.image_size", kMaxImageSize) ||
      !expect("clip.vision.spatial_merge_size", kSpatialMerge) ||
      r.GetMetadataBool("clip.use_silu") != true)
    return fail(path + " is not NemoChonk Nano's vision projector");
  const auto eps = r.GetMetadataFloat32("clip.vision.attention.layer_norm_epsilon");
  const auto theta = r.GetMetadataFloat32("clip.rope.freq_base");
  if (!eps || std::abs(*eps - kEps) > 1e-9F || theta != 10000.0F)
    return fail(path + ": unexpected epsilon or RoPE base");
  const auto require = [&](const std::string& name,
                           std::initializer_list<std::uint64_t> shape,
                           core::GgmlType type) {
    const auto* t = r.FindTensor(name);
    if (t == nullptr || t->type != type ||
        t->dimensions != std::vector<std::uint64_t>(shape) ||
        t->data == nullptr) {
      why = "invalid vision tensor " + name;
      return false;
    }
    return true;
  };
  constexpr auto kF32 = core::GgmlType::kF32;
  constexpr auto kBF16 = core::GgmlType::kBF16;
  bool ok = true;
  for (unsigned il = 0; il < kLayers && ok; ++il) {
    const std::string p = "v.blk." + std::to_string(il) + ".";
    ok = require(p + "attn_q.weight", {kHidden, kHidden}, kBF16) &&
         require(p + "attn_k.weight", {kHidden, kHidden}, kBF16) &&
         require(p + "attn_v.weight", {kHidden, kHidden}, kBF16) &&
         require(p + "attn_out.weight", {kHidden, kHidden}, kBF16) &&
         require(p + "ffn_gate.weight", {kHidden, kFfn}, kBF16) &&
         require(p + "ffn_up.weight", {kHidden, kFfn}, kBF16) &&
         require(p + "ffn_down.weight", {kFfn, kHidden}, kBF16) &&
         require(p + "ln1.weight", {kHidden}, kF32) &&
         require(p + "ln2.weight", {kHidden}, kF32);
  }
  ok = ok &&
       require("v.patch_embd.weight", {kPatchSize, kPatchSize, 3, kHidden},
               kF32) &&
       require("v.pre_ln.weight", {kHidden}, kF32) &&
       require("mm.input_norm.weight", {kHidden}, kF32) &&
       require("mm.patch_merger.weight", {kMergeDim, kHidden}, kF32) &&
       require("mm.1.weight", {kHidden, kOut}, kBF16) &&
       require("mm.2.weight", {kOut, kOut}, kBF16);
  if (!ok)
    return fail(path + ": " + why);
  // A projector with biases or other extra tensors is another model.
  for (const auto& t : r.GetTensors())
    if (t.name.find(".bias") != std::string::npos)
      return fail(path + ": unexpected tensor " + std::string(t.name));
  return std::unique_ptr<VisionEncoder>(new VisionEncoder(std::move(impl)));
}

void VisionEncoder::Upload() {
  impl_->Upload();
}

const std::string& VisionEncoder::identity() const {
  std::call_once(impl_->identity_once, [&] {
    impl_->identity = core::GgufIdentityHex(*impl_->reader);
  });
  return impl_->identity;
}

std::size_t VisionEncoder::HeapBytes() const {
  Impl counter;
  counter.reader = impl_->reader;
  counter.counting = true;
  counter.TakeWeights();
  return counter.heap_bytes;
}

std::size_t VisionEncoder::weight_bytes() const {
  // Before the upload: the tensors' BF16 bytes and the RoPE tables.
  std::size_t n = 0;
  for (const auto& t : impl_->reader->GetTensors())
    if (t.name != "v.token_embd.img_break")
      n += t.ElementCount() * (t.type == core::GgmlType::kF32 &&
                                       t.name != "v.patch_embd.weight" &&
                                       t.name != "mm.patch_merger.weight"
                                   ? 4
                                   : 2);
  return n + 2 * kMaxPatchSide * (kPairs / 2) * sizeof(float2);
}

std::size_t VisionEncoder::ScratchBytes(const ImageGrid& grid) {
  return Scratch(grid).Bytes();
}

void VisionEncoder::Encode(std::span<const float> pixels, const ImageGrid& grid,
                           float* out, hipStream_t stream) {
  if (grid.cols <= 0 || grid.rows <= 0 || grid.cols > kMaxGridSide ||
      grid.rows > kMaxGridSide ||
      pixels.size() !=
          std::size_t{3} * static_cast<std::size_t>(grid.width()) *
              static_cast<std::size_t>(grid.height()))
    throw std::invalid_argument("nemochonk vision: pixels do not match grid");
  impl_->Upload();
  Impl& im = *impl_;
  CheckBlas(hipblasSetStream(im.blas, stream), "stream");
  im.stream = stream;
  const Scratch sz(grid);
  const unsigned n = sz.count;
  const unsigned merged = sz.merged;
  const unsigned padded = sz.padded;
  const unsigned grid_w = static_cast<unsigned>(grid.cols) * kSpatialMerge;
  Buffer px(sz.pixels), hidden(sz.hidden), norm(sz.norm), wide(sz.wide),
      split(sz.qkv_split), attn(sz.attn), merge(sz.merge);
  im.UploadHost(px.data, pixels.data(), sz.pixels);
  // The padded k rows and vt columns are read (masked): keep them zero.
  Check(hipMemsetAsync(split.data, 0, sz.qkv_split, stream), "split");
  auto* const h = hidden.As<Bf16>();
  auto* const nb = norm.As<Bf16>();
  auto* const wb = wide.As<Bf16>();
  auto* const ab = attn.As<Bf16>();
  auto* const q = split.As<Bf16>();
  auto* const k = q + std::size_t{kHeads} * padded * kHeadDim;
  auto* const vt = k + std::size_t{kHeads} * padded * kHeadDim;
  // patch_conv as a linear map of the packed patches, then ln_pre.
  Patchify<<<Blocks(std::size_t{n} * kPatchDim), kThreads, 0, stream>>>(
      px.As<float>(), nb, static_cast<unsigned>(grid.width()),
      static_cast<unsigned>(grid.height()), grid_w, n);
  im.Gemm(im.patch, nb, ab, n, kHidden, kPatchDim);
  RmsNorm<<<n, kThreads, 0, stream>>>(ab, im.ln_pre, h, kHidden);
  RmsNorm<<<n, kThreads, 0, stream>>>(h, im.layers.front().ln1, nb, kHidden);
  for (std::size_t il = 0; il < im.layers.size(); ++il) {
    const auto& L = im.layers[il];
    // nb holds attention_norm(h).
    im.Gemm(L.qkv, nb, wb, n, 3 * kHidden, kHidden);
    QkvRope<<<Blocks(std::size_t{n} * (kHidden / 2)), kThreads, 0, stream>>>(
        wb, im.rope_rows, im.rope_cols, q, k, vt, n, padded, grid_w);
    Attention<<<dim3(padded / kAttnQueries, kHeads), 32 * kAttnWaves, 0,
                stream>>>(q, k, vt, ab, n, padded);
    im.Gemm(L.wo, ab, nb, n, kHidden, kHidden);
    AddRmsNorm<<<n, kThreads, 0, stream>>>(h, nb, L.ln2, nb, kHidden);
    im.Gemm(L.gate_up, nb, wb, n, 2 * kFfn, kHidden);
    SiluMul<<<Blocks(std::size_t{n} * kFfn), kThreads, 0, stream>>>(wb, nb, n);
    im.Gemm(L.down, nb, ab, n, kHidden, kFfn);
    // The next block's attention_norm, after the last pre_mm_projector_norm.
    const float* next = il + 1 < im.layers.size() ? im.layers[il + 1].ln1
                                                   : im.pre_mm_norm;
    AddRmsNorm<<<n, kThreads, 0, stream>>>(h, ab, next, nb, kHidden);
  }
  // The patch merger, the adapter.
  Merge<<<Blocks(std::size_t{merged} * kMergeDim), kThreads, 0, stream>>>(
      nb, ab, grid_w, static_cast<unsigned>(grid.cols), merged);
  im.Gemm(im.merger, ab, merge.As<Bf16>(), merged, kHidden, kMergeDim);
  im.Gemm(im.w_in, merge.As<Bf16>(), wb, merged, kOut, kHidden);
  GeluTanh<<<Blocks(std::size_t{merged} * kOut), kThreads, 0, stream>>>(
      wb, std::size_t{merged} * kOut);
  Bf16* const y = wb + std::size_t{merged} * kOut;
  im.Gemm(im.w_out, wb, y, merged, kOut, kOut);
  Widen<<<Blocks(std::size_t{merged} * kOut), kThreads, 0, stream>>>(
      y, out, std::size_t{merged} * kOut);
  Check(hipGetLastError(), "encode");
  Check(hipStreamSynchronize(stream), "encode");
}

}  // namespace gufo::models::nemochonk::vision
