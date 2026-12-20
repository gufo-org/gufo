// Image preprocessing of NemoChonk Nano's Pixtral vision encoder, as
// mistral-common 2.0.0rc1 does it (ImageEncoder, transform_image), the
// version Mistral's vLLM fork requires:
//   - the image is scaled to fit max_image_size (1540) on its longer side and
//     covered by a grid of 28-pixel cells (patch 14, spatial merge 2), each
//     cell one image token;
//   - the RGB image is resized to that grid with OpenCV's cv2.resize
//     (INTER_AREA) on float32 samples in [0, 255];
//   - samples are divided by 255 and normalized with the CLIP mean and std,
//     each step in float32, into planar CHW.
// Transparency is composited over white (mistral-common's _convert_to_rgb and
// vLLM's convert_image_mode).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace gufo::models::nemochonk::vision {

/// From the checkpoint's params.json (vision_encoder) and tekken.json (image).
inline constexpr int kPatchSize = 14;
inline constexpr int kSpatialMerge = 2;
inline constexpr int kCellPixels = kPatchSize * kSpatialMerge;  // one token
inline constexpr int kMaxImageSize = 1540;
/// Tokens per side of the largest image (1540 / 28).
inline constexpr int kMaxGridSide = kMaxImageSize / kCellPixels;

/// mistral-common's DATASET_MEAN and DATASET_STD (RGB), as float32.
inline constexpr float kMean[3] = {0.48145466F, 0.4578275F, 0.40821073F};
inline constexpr float kStd[3] = {0.26862954F, 0.26130258F, 0.27577711F};

/// The image's token grid: `cols` [IMG] tokens per row, `rows` rows.
struct ImageGrid {
  int cols{0};
  int rows{0};
  /// Pixels of the resized image.
  [[nodiscard]] int width() const { return cols * kCellPixels; }
  [[nodiscard]] int height() const { return rows * kCellPixels; }
  /// Patches the encoder runs (before the 2x2 merge).
  [[nodiscard]] std::size_t patches() const {
    return std::size_t{4} * static_cast<std::size_t>(cols) *
           static_cast<std::size_t>(rows);
  }
  /// Image rows the encoder outputs, one per [IMG] token.
  [[nodiscard]] std::size_t embeddings() const {
    return static_cast<std::size_t>(cols) * static_cast<std::size_t>(rows);
  }
  /// Prompt tokens: each row's [IMG]s then [IMG_BREAK], the last [IMG_END].
  [[nodiscard]] std::size_t tokens() const {
    return static_cast<std::size_t>(cols + 1) * static_cast<std::size_t>(rows);
  }
  friend bool operator==(const ImageGrid&, const ImageGrid&) = default;
};

/// A decoded image: packed RGB8 in display orientation.
struct RgbImage {
  int width{0};
  int height{0};
  std::vector<std::uint8_t> rgb;
};

/// PNG, JPEG or WebP through Gufo's decoder (EXIF orientation applied, as
/// vLLM's exif_transpose). A PNG with transparency is composited over white
/// from its RGBA decode. Throws std::invalid_argument on invalid input.
[[nodiscard]] RgbImage DecodeImage(std::span<const std::uint8_t> bytes);

/// ImageEncoder._image_to_num_tokens: a w x h image scaled to fit
/// kMaxImageSize (Python's round, half to even), then the cells covering it.
[[nodiscard]] ImageGrid PlanGrid(int width, int height);

/// Packed RGB8 composited from packed, unpremultiplied RGBA8 over white with
/// Pillow's arithmetic (Image.paste with the alpha mask over a white RGBA
/// canvas, then convert("RGB")).
[[nodiscard]] std::vector<std::uint8_t> CompositeOnWhite(
    std::span<const std::uint8_t> rgba, std::size_t pixels);

/// cv2.resize(src, (dw, dh), interpolation=cv2.INTER_AREA) of a packed
/// float32 image with `channels` channels: block means for integer
/// downscales, area weights for other downscales, OpenCV's two-tap area
/// interpolation when either axis grows, a copy at the same size.
[[nodiscard]] std::vector<float> ResizeArea(std::span<const float> src,
                                            int src_width, int src_height,
                                            int channels, int dst_width,
                                            int dst_height);

/// The encoder's input for packed RGB8 pixels: planar [3][h][w] float32 of
/// the image resized to `grid` and normalized (transform_image).
[[nodiscard]] std::vector<float> Preprocess(std::span<const std::uint8_t> rgb,
                                            int width, int height,
                                            const ImageGrid& grid);

}  // namespace gufo::models::nemochonk::vision
