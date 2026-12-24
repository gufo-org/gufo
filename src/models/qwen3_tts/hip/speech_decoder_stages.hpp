#ifndef GUFO_MODELS_QWEN3_TTS_HIP_SPEECH_DECODER_STAGES_HPP_
#define GUFO_MODELS_QWEN3_TTS_HIP_SPEECH_DECODER_STAGES_HPP_

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen3_tts::hip {

// The stages of the speech decoder. Each one is a matrix product with the
// element-wise work up to the next product, in a single dispatch.
//
// Activations are planar: the samples of a channel are contiguous. The input of
// a dilated convolution is also split by `time % dilation`, so that the taps of
// any output are neighbours in memory.

/// Where the sample `time` of a channel is: `channel * stride +
/// time % dilation * phase + time / dilation + offset`. The `offset` samples in
/// front are the causal history.
struct PlaneLayout {
  int stride{0};
  int phase{0};
  int dilation{1};
  int offset{0};
};

struct Plane {
  float* data{nullptr};
  PlaneLayout layout;
};

/// What a product stage does with its sums, after adding the bias if any.
enum class Finish : int {
  /// output = sum
  kStore,
  /// output = the sums of the first half of the columns + those of the second
  kAddHalves,
  /// output = SiLU(first half) * second half
  kSwiGlu,
  /// Queries, keys and values: rotates the first two, stores rows by time
  kRotary,
  /// output = sum * scale + residual
  kResidual,
  /// output[2 * time + column % 2] = sum, for channel column / 2
  kUpsample,
  /// output = GELU(sum)
  kGelu,
  /// residual = sum, if stored; output = SnakeBeta(sum)
  kSnake,
  /// residual += sum; output = SnakeBeta(residual)
  kResidualSnake,
};

struct ProductStage {
  const float* weights{nullptr};  // from LaunchTileWeights
  const float* bias{nullptr};
  /// kResidual: a factor per channel. Snake finishes: LaunchSnakeFactors.
  const float* factors{nullptr};
  /// The first tap of the first output. The second half of the columns reads
  /// `half_input` floats further.
  const float* input{nullptr};
  float* output{nullptr};
  float* residual{nullptr};
  int columns{0};
  int channels{0};
  int rows{0};
  int input_stride{0};
  int input_phase{0};
  int input_dilation{1};
  int half_input{0};
  Finish finish{Finish::kStore};
  PlaneLayout layout;  // of the output
  int residual_stride{0};
  // kRotary: `output` receives the queries, all three from the same position.
  const float* angles{nullptr};  // LaunchRotaryAngles
  float* keys{nullptr};
  float* values{nullptr};
};

/// Floats of the tiled weights of `columns` outputs.
[[nodiscard]] std::size_t TiledWeightsSize(int taps, int channels, int columns);

/// Floats behind the last tiled weights that `LaunchProduct` reads without
/// using them, as it loads up to two groups ahead.
inline constexpr std::size_t kTiledWeightsMargin = 2048;

/// Rearranges `weights[column][channel][tap]`, or `[channel][column]` with
/// `channels_first` and a single tap.
void LaunchTileWeights(const float* weights, float* tiled, int taps,
                       int channels, int columns, bool channels_first,
                       hipStream_t stream);

/// Runs a stage with `taps` weights per channel and column. Every sum is one
/// chain of fused multiply-adds in the order of rocBLAS's FP32 GEMM, so the
/// result does not depend on how the rows are split into calls.
void LaunchProduct(const ProductStage& stage, int taps, hipStream_t stream);

/// `decoded[code][column]` of one codebook of 2048 x 256.
void LaunchDecodeCodebook(const float* embedding_sum,
                          const float* cluster_usage, float* decoded,
                          hipStream_t stream);

/// The entries of `codes[frame][group]`: that of the first group in channels
/// 0-255 of `output`, the sum of the others in channels 256-511.
void LaunchLookUpCodes(const std::uint32_t* codes, const float* codebooks,
                       const Plane& output, int frames, hipStream_t stream);

/// SnakeBeta's pairs of exp(alpha) and exp(beta) + 1e-9.
void LaunchSnakeFactors(const float* alpha, const float* beta, float* factors,
                        int channels, hipStream_t stream);

/// `angles[position][pair]`: the cosine and sine of 32 rotary pairs.
void LaunchRotaryAngles(float* angles, int positions, float theta,
                        hipStream_t stream);

/// RMSNorm over 512 channels.
void LaunchPlanarRmsNorm(const Plane& input, const float* weight,
                         const Plane& output, int rows, float epsilon,
                         hipStream_t stream);

/// Attention of `rows` queries from `position` over the last `window` keys.
/// Queries, keys and values are `[time][16 heads][64]`.
void LaunchWindowAttention(const float* query, const float* key,
                           const float* value, const Plane& output, int rows,
                           int position, int window, hipStream_t stream);

/// Depthwise 7-tap convolution of 1024 channels, then LayerNorm.
void LaunchDepthwiseNorm(const Plane& input, const float* weights,
                         const float* bias, const float* norm_weight,
                         const float* norm_bias, const Plane& output, int rows,
                         float epsilon, hipStream_t stream);

/// Overlaps the products of a transposed convolution with `2 * rate` taps, of
/// `length` inputs and one before them, into `residual`; output = SnakeBeta of
/// it.
void LaunchOverlapSnake(const Plane& products, const float* bias,
                        const float* factors, const Plane& residual,
                        const Plane& output, int channels, int length, int rate,
                        hipStream_t stream);

/// The last convolution: 7 taps, `channels` inputs, one output.
void LaunchMixdown(const Plane& input, const float* weights, const float* bias,
                   float* samples, int channels, int rows, hipStream_t stream);

/// The causal history of one plane.
struct HistoryPart {
  Plane plane;
  int kept{0};  // where it is in the stored history: a multiple of 1024
  int channels{0};
  int length{0};  // samples of the current pass
};

struct HistoryParts {
  HistoryPart parts[24];
  int count{0};
};

/// Copies all histories in front of their planes, zeros without `kept`.
void LaunchRestoreHistory(const HistoryParts& parts, const float* kept,
                          hipStream_t stream);
/// Keeps the last samples of all planes for the next pass.
void LaunchKeepHistory(const HistoryParts& parts, float* kept,
                       hipStream_t stream);

}  // namespace gufo::models::qwen3_tts::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_MODELS_QWEN3_TTS_HIP_SPEECH_DECODER_STAGES_HPP_
