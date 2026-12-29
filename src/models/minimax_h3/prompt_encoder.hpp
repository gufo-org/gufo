#ifndef GUFO_MODELS_MINIMAX_H3_PROMPT_ENCODER_HPP_
#define GUFO_MODELS_MINIMAX_H3_PROMPT_ENCODER_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/minimax_h3/h3_references.hpp"
#include "src/models/minimax_h3/runtime.hpp"
#include "src/models/minimax_h3/tokenizer.hpp"
#include "src/models/minimax_h3/vision_tower.hpp"

namespace gufo::minimax_h3 {

inline constexpr std::size_t kPromptEncoderLayers = 50;
inline constexpr std::size_t kPromptEncoderHiddenSize = 5120;
inline constexpr std::size_t kPromptEncoderIntermediateSize = 25600;
inline constexpr std::size_t kPromptEncoderQueryHeads = 64;
inline constexpr std::size_t kPromptEncoderKeyValueHeads = 8;
inline constexpr std::size_t kPromptEncoderHeadDimension = 128;
inline constexpr std::size_t kPromptEncoderVocabularySize = 151936;
// The released text encoder's max_position_embeddings.
inline constexpr std::size_t kPromptEncoderMaximumTokens = 262144;

struct PromptEncoderOptions {
  std::size_t layer_count{kPromptEncoderLayers};
  bool vision_inputs{false};
  bool deepstack_inputs{false};
};

struct PromptEncoderLayerTelemetry {
  std::size_t layer{0};
  std::uint64_t weight_bytes{0};
  double load_ms{0.0};
  double prefetch_wait_ms{0.0};
  double submit_ms{0.0};
  double gpu_ms{0.0};
  std::uint64_t dispatches{0};
};

struct PromptEncoderTelemetry {
  std::vector<PromptEncoderLayerTelemetry> layers;
  std::uint64_t embedding_weight_bytes{0};
  std::uint64_t activation_bytes{0};
  std::uint64_t peak_device_bytes{0};
  std::uint64_t total_dispatches{0};
};

struct PromptEmbedding {
  std::size_t tokens{0};
  std::size_t width{0};
  std::vector<std::uint16_t> values;
  // Per-row modality tags for the DiT AdaLN table (1 = text, 0 = video).
  // Empty means "all text" (the text-only path is unchanged); FL2VA
  // presentation fills it: label and prompt rows are 1, vision blocks
  // including both marker rows are 0.
  std::vector<std::uint8_t> tags;
};

// What precedes the prompt: labels, and pictures as the vision tower sees them.
// Every label is tokenized on its own, as in the released pipeline.
struct PromptPiece {
  std::string label;
  // Patches of the picture that follows the label, or 0.
  int grid_h{0};
  int grid_w{0};
  // One moment of a video rather than an image.
  bool video{false};
};

// The labels and pictures of ordered references, host-side and testable: the
// token sequence, per-row modality tags, the rows of the pictures, and the
// interleaved-mRoPE (t,h,w) positions of every row. A picture advances the
// positions by max(h, w) merged rows (transformers' Qwen3VL).
struct PromptPresentation {
  std::vector<std::uint32_t> ids;
  std::vector<std::uint8_t> tags;         // 1 = text (label/prompt), 0 = vision
  std::vector<std::uint32_t> image_rows;  // rows receiving tower embeddings
  std::vector<std::int32_t> rope_positions;  // [rows][3] (t, h, w)
};
[[nodiscard]] bool BuildPresentation(const Tokenizer& tokenizer,
                                     std::string_view prompt,
                                     std::span<const PromptPiece> pieces,
                                     PromptPresentation* output,
                                     std::string* error = nullptr);

// FL2VA keyframes: "<Picture i>: " and the picture, in packed order.
[[nodiscard]] std::vector<PromptPiece> KeyframePieces(
    std::span<const KeyframeVision> keyframes);
// Ref2VA references in request order, with the visions of each (none for
// sound, one for an image, one per sampled pair of frames for a video) in the
// same order.
[[nodiscard]] bool ReferencePieces(std::span<const Reference> references,
                                   std::span<const int> video_frames,
                                   std::span<const KeyframeVision> visions,
                                   std::vector<PromptPiece>* pieces,
                                   std::string* error = nullptr);

[[nodiscard]] bool EncodePromptLayer50(const ModelInventory& inventory,
                                       std::span<const std::uint32_t> token_ids,
                                       const PromptEncoderOptions& options,
                                       const CancellationToken* cancellation,
                                       PromptEmbedding* output,
                                       PromptEncoderTelemetry* telemetry,
                                       std::string* error = nullptr);

// The prompt behind its labels and pictures (BuildPresentation), without a
// chat template. The rows of the pictures, `visions` in the order of the
// pieces that have one, receive the tower's embeddings; its deepstack taps add
// into language layers 0-2.
[[nodiscard]] bool EncodePromptMultimodal(
    const ModelInventory& inventory, const Tokenizer& tokenizer,
    std::string_view prompt, std::span<const PromptPiece> pieces,
    std::span<const KeyframeVision> visions,
    const CancellationToken* cancellation, PromptEmbedding* output,
    PromptEncoderTelemetry* telemetry, std::string* error = nullptr);

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_PROMPT_ENCODER_HPP_
