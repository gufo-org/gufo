#ifndef GUFO_MODELS_QWEN_IMAGE_21_HIP_RUNTIME_HPP_
#define GUFO_MODELS_QWEN_IMAGE_21_HIP_RUNTIME_HPP_

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>

#include <array>
#include <future>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/eager/blas.hpp"
#include "src/models/qwen_image_21/lora.hpp"
#include "src/models/qwen_image_21/model.hpp"
#include "src/models/qwen_image_21/weights.hpp"

namespace gufo::hip {
class WeightUpload;
}

namespace gufo::models::qwen_image_21::hip {

void Check(hipError_t status);

// Model-private operators; callers supply validated dimensions and buffers.
bool DenseShape(int channels, int inner);
// Pads to whole 16-row fragments. Columns must be a multiple of 16.
void PackDense16(const std::uint16_t* input, std::uint16_t* output, int rows,
                 int cols, hipStream_t stream);
// The last tile of a projection reads up to 1.5 KiB past its packed input.
bool DenseBf16(const std::uint16_t* weights, const std::uint16_t* input,
               std::uint16_t* output, int rows, int channels, int inner,
               hipStream_t stream);
// Projection of 4096 channels into the value blocks of 128-wide heads;
// `stride` counts 16-row blocks per head.
void DenseValues(const std::uint16_t* weights, const std::uint16_t* input,
                 std::uint16_t* output, int stride, int rows, int channels,
                 hipStream_t stream);
// All inputs and the output use PackDense16 layout.
bool DenseSwiGlu(const std::uint16_t* gate, const std::uint16_t* up,
                 const std::uint16_t* input, std::uint16_t* output, int rows,
                 int channels, int inner, hipStream_t stream);
/// kHalf pads the right and bottom edges only, kDouble repeats every pixel.
enum class Sampling { kSame, kHalf, kDouble };
/// Square 1x1 and 3x3 kernels of the VAE.
bool ConvolutionShape(int channels, int outputs, int kernel);
int ConvolutionColumns(int channels, int kernel);
// Orders trained weights by tap; PackDense16 of the result, with
// ConvolutionColumns columns, is what Convolve reads.
void OrderConvolution(const std::uint16_t* weights, std::uint16_t* output,
                      int outputs, int channels, int kernel,
                      hipStream_t stream);
/// Values of an image in the blocks that 3x3 kernels read.
constexpr std::size_t ImageBlockValues(int height, int width, int channels) {
  return (static_cast<std::size_t>(height) + 2) * (width + 2) *
         ((channels + 15) / 16 * 16);
}
// `gamma` applies the RMS norm and SiLU as well.
bool PackImage(const std::uint16_t* input, const std::uint16_t* gamma,
               std::uint16_t* output, int height, int width, int channels,
               hipStream_t stream);
/// Rows that 1x1 kernels read at least; smaller images need spare rows.
constexpr int kConvolveRows = 64;
// `input` holds image blocks for 3x3 kernels and plain rows for 1x1 kernels.
// `bias` and `residual` are optional.
bool Convolve(const std::uint16_t* input, const std::uint16_t* weights,
              const std::uint16_t* bias, const std::uint16_t* residual,
              std::uint16_t* output, int height, int width, int channels,
              int outputs, int kernel, Sampling sampling, hipStream_t stream);
using qwen::eager::Gemm;
// weight[rows x cols] += scale * up[rows x rank] * down[rank x cols]; FP32,
// row-major.
void LoraLowRank(hipblasHandle_t blas, float* weight, const float* up,
                 const float* down, int rows, int cols, int rank, float scale);
// weight += scale * diff for `count` FP32 values.
void LoraDiff(float* weight, const float* diff, std::size_t count, float scale,
              hipStream_t stream);
// ComfyUI DoRA on the output axis; norms are of `weight` before this update.
void LoraDora(float* weight, const float* delta, const float* magnitude,
              int rows, int cols, float strength, hipStream_t stream);
// Per-block FP64 partial sums of |current[i] - reference[i]| and |reference[i]|
// stored as [block * 2 + 0] and [block * 2 + 1].
void RelativeL1Partials(const std::uint16_t* current,
                        const std::uint16_t* reference, double* partials,
                        std::size_t count, int blocks, hipStream_t stream);

struct Matrix {
  std::shared_ptr<void> owner;
  std::uint16_t* data{nullptr};
  int rows{0};
  int cols{0};
  bool packed{false};
  std::size_t size() const { return static_cast<std::size_t>(rows) * cols; }
  Matrix Slice(int start, int count) const;
  Matrix Reshape(int r, int c) const;
};

struct ConvOptions {
  /// RMS norm and SiLU ahead of a 3x3 kernel.
  std::string norm{};
  /// Added to the output.
  Matrix residual{};
  Sampling sampling{Sampling::kSame};
};

enum class Norm { kLayer, kRms, kZeroRms, kVae };
enum class Activation { kSilu, kGeluTanh, kGelu, kIdentity };
void NormalizeRows(const std::uint16_t* input, std::uint16_t* output,
                   const std::uint16_t* weight, const std::uint16_t* bias,
                   int rows, int cols, Norm kind, float epsilon,
                   hipStream_t stream, bool silu = false);
// The rotated channel pairs: (2i, 2i + 1) in the diffusion transformer, and
// (i, i + 64) with every operation rounded to BF16 in the text encoder.
enum class RotaryPairs { kAdjacent, kSplit };
// Writes query or key blocks of 128-wide heads: `stride` counts blocks per
// head, `pitch` values per block.
void NormalizeRotary128(const std::uint16_t* input, std::uint16_t* output,
                        const std::uint16_t* weight, const float* frequencies,
                        int rows, int heads, int stride, int pitch,
                        float epsilon, RotaryPairs pairs, hipStream_t stream);
// Splits fused QKV rows of 16 x 72 channels into the blocks of Attention72.
void RotaryHeads72(const std::uint16_t* input, std::uint16_t* queries,
                   std::uint16_t* keys, const float* frequencies, int rows,
                   hipStream_t stream);

class Runtime {
public:
  explicit Runtime(const Weights& weights);
  ~Runtime();
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;
  Matrix New(int rows, int cols, bool weight = false);
  /// PackDense16 layout, or head blocks in the layout of attention.hpp; keys
  /// count the columns of their values too.
  Matrix NewPacked(int rows, int cols, bool weight = false);
  Matrix Upload(std::span<const float> values, int rows, int cols);
  /// FP32 rotary tables; logical storage uses two BF16-sized slots per float.
  Matrix UploadFloat(std::span<const float> values, int rows, int cols);
  /// Key counts for HeadAttention.
  Matrix UploadLimits(std::span<const int> limits);
  Matrix Weight(std::string_view name);
  /// Replace the adapter terms by target name. Weights whose terms change
  /// are dropped and rebuild from the checkpoint originals on next use. Returns
  /// the names to rebuild for the switch: every target whose terms change or
  /// that is not resident, and the dropped weights that lost their terms.
  std::vector<std::string> SetLoras(
      std::map<std::string, std::vector<LoraTerm>, std::less<>> terms);
  /// Start to read every missing weight of these groups, in the order in which
  /// a request uses them. Weight() then waits for the ones it needs, so the
  /// model runs while its later weights still arrive. False when the files
  /// cannot be streamed; Weight() then reads the mapping.
  bool Stream(std::span<const std::string_view> prefixes);
  /// Whether weights of Stream are still on their way.
  bool Streaming() const;
  Matrix Linear(const Matrix& x, const std::string& name);
  Matrix Normalize(const Matrix& x, Norm kind, const std::string& weight = {},
                   float epsilon = 1e-6F);
  Matrix Activate(const Matrix& x, Activation activation);
  Matrix GatedLinear(const Matrix& x, const std::string& gate,
                     const std::string& up);
  Matrix Add(const Matrix& a, const Matrix& b);
  Matrix Subtract(const Matrix& a, const Matrix& b);
  float RelativeL1Distance(const Matrix& current, const Matrix& reference);
  Matrix ModulationFactors(const Matrix& mod, bool gates);
  /// Packed LayerNorm(x) * mod for one row of modulation factors.
  Matrix NormalizeModulate(const Matrix& x, const Matrix& mod, int part);
  /// Activations and what the next projections read of them.
  struct Hidden {
    Matrix values, input;
  };
  /// residual + x * gates, and NormalizeModulate of that.
  Hidden AddModulated(const Matrix& x, const Matrix& gates, int gate,
                      const Matrix& residual, const Matrix& mod, int part);
  /// One head as wide as its rows.
  Matrix Attention(const Matrix& q, const Matrix& k, const Matrix& v);
  Matrix Concat(std::span<const Matrix> matrices);
  /// At least `rows` rows; the added ones hold arbitrary values.
  Matrix Pad(const Matrix& x, int rows);
  struct HeadNames {
    std::string q, k, v, q_norm, k_norm;
  };
  /// Project 4096-wide rows to normalized, rotated queries and keys and to
  /// values, stored from `row` (a multiple of 16) of the NewPacked buffers.
  void ProjectHeads(const Matrix& x, const HeadNames& names,
                    const Matrix& frequencies, RotaryPairs pairs,
                    const Matrix& queries, const Matrix& keys, int row);
  /// Leading rows of a key/value buffer.
  struct KeyRows {
    Matrix keys;
    int rows{0};
  };
  /// Packed attention of queries [start, start + count), `start` a multiple of
  /// 16, over the concatenated spans. Query i sees its first `limits` keys.
  Matrix HeadAttention(const Matrix& queries, int start, int count,
                       std::span<const KeyRows> spans,
                       const Matrix& limits = {});
  /// Attention of the vision encoder over fused QKV rows.
  Matrix VisionAttention(const Matrix& qkv, const Matrix& frequencies);
  std::size_t CachedBytes() const;
  /// Bytes of a weight group that are not resident yet.
  std::size_t MissingBytes(std::string_view prefix) const;
  Matrix Columns(const Matrix& x, int start, int count);
  /// Rows of a weight that stays in its file: a prompt needs few of them.
  Matrix Embed(std::string_view name, std::span<const std::uint32_t> ids);
  Matrix ReplaceRows(const Matrix& x, const Matrix& values,
                     std::span<const int> positions, bool add);
  Matrix Conv(const Matrix& x, int height, int width, const std::string& name,
              const ConvOptions& options = {});
  Matrix DownShortcut(const Matrix& x, int height, int width, int out_channels,
                      int temporal, int spatial);
  Matrix UpShortcut(const Matrix& x, int height, int width, int out_channels,
                    int temporal);
  Matrix Euler(const Matrix& x, const Matrix& velocity, float dt);
  Matrix Guidance(const Matrix& positive, const Matrix& negative, float scale);
  Matrix NoiseMix(const Matrix& noise, const Matrix& image, float sigma);
  /// Inpainting after a step: rows whose `mask` (rows x 1) is 1 keep
  /// `latent`; rows at 0 take NoiseMix(noise, image, sigma).
  Matrix MaskBlend(const Matrix& latent, const Matrix& noise,
                   const Matrix& image, const Matrix& mask, float sigma);
  Matrix LatentScale(const Matrix& x, std::span<const float> mean,
                     std::span<const float> stddev, bool encode);
  Matrix VisionPosition(const Matrix& x, int height, int width);
  std::vector<float> Download(const Matrix& matrix);
  /// RGBA bytes to pixels in [-1, 1] and back.
  Matrix UploadPixels(std::span<const std::uint8_t> rgba);
  std::vector<std::uint8_t> DownloadPixels(const Matrix& pixels);
  void Observe(const Observer& observer, std::string_view name,
               const Matrix& matrix);
  void Synchronize();
  /// Drop a resident weight component (e.g. the text encoder after the
  /// prompts are encoded); it reloads on next use. Also trims the pool.
  void Evict(std::string_view prefix);
  /// Wait for every weight of Stream.
  void FinishUploads();
  /// Release the upload threads and buffers, and drop what is still on its way.
  void EndUploads();
  /// Return cached pool blocks to HIP. Freed tensors otherwise stay cached
  /// (up to 8 GB) and push the next phase into shared (host) memory. Weights on
  /// their way keep arriving.
  void Trim();
  /// Bounds the freed blocks kept for reuse (default 8 GB). Shrinking it
  /// needs an idle stream.
  void SetCacheLimit(std::size_t bytes);
  std::size_t WeightBytes() const { return weight_bytes_; }
  hipStream_t stream() const { return stream_; }

private:
  struct Pool;
  struct WeightStream;
  std::shared_ptr<Pool> pool_;
  const Weights& weights_;
  hipStream_t stream_{nullptr};
  hipblasHandle_t blas_{nullptr};
  Gemm gemm_;
  std::future<void> gemm_loaded_;
  std::map<std::string, Matrix, std::less<>> device_weights_;
  std::map<std::string, std::vector<LoraTerm>, std::less<>> loras_;
  std::vector<std::string_view> prefetched_groups_;
  // Kept between consecutive groups, until EndUploads or Trim.
  std::unique_ptr<WeightStream> loading_;
  Matrix packed_source_, packed_input_;
  std::size_t weight_bytes_{0};
  // Pinned buffers for weight uploads; see Runtime::UploadMapped.
  std::array<void*, 2> staging_{};
  std::array<hipEvent_t, 2> staging_done_{};
  /// Device buffers for one weight: `m` in BF16, plus `raw` for F32 sources.
  struct StagedWeight {
    Matrix m, raw;
  };
  Matrix Raw(std::size_t bytes, bool weight = false);
  Gemm& LoadedGemm();
  Matrix PackedInput(const Matrix& x);
  void CopyToDevice(void* device, const void* host, std::size_t bytes);
  void UploadMapped(void* device, const void* host, std::size_t bytes);
  StagedWeight Stage(const qwen_image_21::Weight& w);
  void StageBatches();
  void StoreBatch();
  bool UploadMissing(std::string_view prefix);
  Matrix Store(std::string_view name, const qwen_image_21::Weight& w,
               StagedWeight target);
  void MergeLoras(Matrix& weight, std::span<const LoraTerm> terms);
  void Matmul(const Matrix& x, const Matrix& w, Matrix& output,
              const Matrix* bias = nullptr, bool convolution = false);
};

}  // namespace gufo::models::qwen_image_21::hip
#endif
