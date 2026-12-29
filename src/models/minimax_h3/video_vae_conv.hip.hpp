#ifndef GUFO_MODELS_MINIMAX_H3_VIDEO_VAE_CONV_HIP_HPP_
#define GUFO_MODELS_MINIMAX_H3_VIDEO_VAE_CONV_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

// FP32 convolutions of the VisualVAE encoder over [frame][y][x][channel]
// activations. 3x3 kernels go through Winograd's F(4x4, 3x3), which needs a
// quarter of the products, unless they have a stride.
//
// Time is causal: output frame t sees input frames t * time_stride - 2 to
// t * time_stride, and frames before the first are zeros.
//
// Each convolution can also apply the group normalization and SiLU before it,
// add its output to a residual, and collect the statistics that the next
// normalization needs, so that activations cross memory as rarely as possible.
namespace gufo::minimax_h3::video_vae_conv {

constexpr int kNormGroups = 32;

struct Shape {
  int inputs{0};         // Multiple of 4, or padded to one with zeros.
  int outputs{0};        // Multiple of 4.
  int kernel{3};         // 3 (x3) or 1 (x1).
  int taps{1};           // Temporal taps: 3, or 1 for only the current frame.
  bool winograd{false};  // Only for planes of whole 4x4 blocks.

  // Channels of the activations it reads.
  [[nodiscard]] constexpr int terms() const { return (inputs + 3) / 4 * 4; }
};

struct Weights {
  // [frequency or kernel position][outputs / 128][input][tap, newest first]
  // [outputs % 128]
  const float* packed{nullptr};
  const float* bias{nullptr};
  Shape shape;
};

[[nodiscard]] std::size_t PackedWeightBytes(const Shape& shape);
// `weight` is [outputs][inputs][taps][kernel][kernel] row-major.
void LaunchPackWeights(const float* weight, const Shape& shape, float* packed,
                       hipStream_t stream);

struct Plane {
  int frames{1};
  int height{0};
  int width{0};
};

struct Convolution {
  const Weights* weights{nullptr};
  Plane plane{};
  int time_stride{1};
  // A stride of 2 pads only the bottom and right, as the encoder does. Edges
  // reflect.
  int stride{1};
  const float* input{nullptr};
  // From LaunchNormalization, or null to read the input as it is.
  const float* factors{nullptr};
  float* output{nullptr};
  // Adds to the output instead of replacing it.
  bool accumulate{false};
  // Null collects none.
  float2* statistics{nullptr};
};

// Much of the scratch stays in the 32 MiB last-level cache, but larger launches
// gain more than a smaller scratch would.
inline constexpr std::size_t kScratchBytes = 96ULL << 20U;

[[nodiscard]] Plane OutputPlane(const Convolution& convolution);
[[nodiscard]] std::size_t StatisticsElements(const Convolution& convolution);
void LaunchConvolution(const Convolution& convolution, float* scratch,
                       hipStream_t stream);

// Turns the statistics of a convolution's output into the factors
// [frame][scale, shift][channel] of a group normalization and its affine map,
// every frame on its own.
void LaunchNormalization(const Convolution& source, const float* weight,
                         const float* bias, float epsilon, float* factors,
                         hipStream_t stream);

}  // namespace gufo::minimax_h3::video_vae_conv

#endif  // GUFO_MODELS_MINIMAX_H3_VIDEO_VAE_CONV_HIP_HPP_
