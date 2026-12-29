#include "src/models/minimax_h3/prompt_encoder.hpp"

#include <cmath>
#include <string>
#include <utility>

#include "src/families/qwen/control_tokens/control_tokens.hpp"

namespace gufo::minimax_h3 {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

}  // namespace

bool BuildPresentation(const Tokenizer& tokenizer, std::string_view prompt,
                       std::span<const PromptPiece> pieces,
                       PromptPresentation* output, std::string* error) {
  if (output == nullptr || pieces.empty()) {
    SetError(error, "MiniMax H3 presentation requires keyframes or references");
    return false;
  }
  std::uint32_t vision_start = 0;
  std::uint32_t vision_end = 0;
  std::uint32_t image_pad = 0;
  std::uint32_t video_pad = 0;
  if (!tokenizer.AddedTokenId(tokenization::kVisionStart, &vision_start) ||
      !tokenizer.AddedTokenId(tokenization::kVisionEnd, &vision_end) ||
      !tokenizer.AddedTokenId(tokenization::kImagePad, &image_pad) ||
      !tokenizer.AddedTokenId(tokenization::kVideoPad, &video_pad)) {
    SetError(error, "MiniMax H3 tokenizer lacks the Qwen vision markers");
    return false;
  }
  *output = {};
  std::int32_t position = 0;
  const auto push_text = [&](std::string_view text, std::uint8_t tag) -> bool {
    std::vector<std::uint32_t> encoded;
    if (!tokenizer.Encode(text, false, &encoded, error) || encoded.empty()) {
      if (error != nullptr && error->empty()) {
        SetError(error, "MiniMax H3 presentation text is empty");
      }
      return false;
    }
    for (const std::uint32_t id : encoded) {
      output->ids.push_back(id);
      output->tags.push_back(tag);
      output->rope_positions.push_back(position);
      output->rope_positions.push_back(position);
      output->rope_positions.push_back(position);
      ++position;
    }
    return true;
  };
  const auto push_marker = [&](std::uint32_t id) {
    output->ids.push_back(id);
    output->tags.push_back(0);  // vision blocks (markers included) are rows 0
    output->rope_positions.push_back(position);
    output->rope_positions.push_back(position);
    output->rope_positions.push_back(position);
    ++position;
  };
  for (const PromptPiece& piece : pieces) {
    const int grid_h = piece.grid_h;
    const int grid_w = piece.grid_w;
    if (!push_text(piece.label, 1)) {
      return false;
    }
    if (grid_h == 0 && grid_w == 0) {
      continue;
    }
    if (grid_h < 2 || grid_w < 2 || grid_h % 2 != 0 || grid_w % 2 != 0) {
      SetError(error, "MiniMax H3 vision grid must be even");
      return false;
    }
    const auto half_h = static_cast<std::int32_t>(grid_h / 2);
    const auto half_w = static_cast<std::int32_t>(grid_w / 2);
    push_marker(vision_start);
    const std::int32_t block_start = position;
    for (std::int32_t y = 0; y < half_h; ++y) {
      for (std::int32_t x = 0; x < half_w; ++x) {
        output->image_rows.push_back(
            static_cast<std::uint32_t>(output->ids.size()));
        output->ids.push_back(piece.video ? video_pad : image_pad);
        output->tags.push_back(0);
        output->rope_positions.push_back(block_start);
        output->rope_positions.push_back(block_start + y);
        output->rope_positions.push_back(block_start + x);
      }
    }
    position += half_h > half_w ? half_h : half_w;
    push_marker(vision_end);
  }
  if (!push_text(prompt.empty() ? " " : prompt, 1)) {
    return false;
  }
  return true;
}

std::vector<PromptPiece> KeyframePieces(
    std::span<const KeyframeVision> keyframes) {
  std::vector<PromptPiece> pieces;
  for (const KeyframeVision& keyframe : keyframes) {
    pieces.push_back(
        {.label = "<Picture " + std::to_string(pieces.size() + 1) + ">: ",
         .grid_h = keyframe.grid_h,
         .grid_w = keyframe.grid_w});
  }
  return pieces;
}

bool ReferencePieces(std::span<const Reference> references,
                     std::span<const int> video_frames,
                     std::span<const KeyframeVision> visions,
                     std::vector<PromptPiece>* pieces, std::string* error) {
  pieces->clear();
  int pictures = 0;
  int videos = 0;
  int sounds = 0;
  std::size_t next = 0;
  const auto push = [&](std::string label, bool video) {
    if (next < visions.size()) {
      pieces->push_back({.label = std::move(label),
                         .grid_h = visions[next].grid_h,
                         .grid_w = visions[next].grid_w,
                         .video = video});
    }
    ++next;
  };
  for (const Reference& reference : references) {
    // The sound of a video is presented, as it is packed, before its pictures.
    if (reference.HasSound()) {
      pieces->push_back(
          {.label = "<Audio " + std::to_string(++sounds) + ">: "});
    }
    if (reference.kind == ReferenceKind::kImage) {
      push("<Picture " + std::to_string(++pictures) + ">: ", false);
    } else if (reference.kind == ReferenceKind::kVideo) {
      const std::size_t index = videos++;
      if (index >= video_frames.size()) {
        break;
      }
      pieces->push_back({.label = "<Video " + std::to_string(videos) + ">: "});
      for (const double seconds :
           SampleReferenceVideo(video_frames[index]).seconds) {
        // One decimal, ties to even like Python: the times are multiples of a
        // quarter second, so the first is 0.2.
        const auto tenths = static_cast<int>(std::nearbyint(seconds * 10.0));
        push("<" + std::to_string(tenths / 10) + "." +
                 std::to_string(tenths % 10) + " seconds>",
             true);
      }
    }
  }
  if (next != visions.size() ||
      static_cast<std::size_t>(videos) != video_frames.size()) {
    SetError(error, "MiniMax H3 reference pictures do not match the files");
    return false;
  }
  return true;
}

#if !defined(ENGINE_ENABLE_HIP)
bool EncodePromptLayer50(const ModelInventory&, std::span<const std::uint32_t>,
                         const PromptEncoderOptions&, const CancellationToken*,
                         PromptEmbedding*, PromptEncoderTelemetry*,
                         std::string* error) {
  if (error != nullptr) {
    *error = "MiniMax H3 prompt encoder requires ENGINE_ENABLE_HIP";
  }
  return false;
}

bool EncodePromptMultimodal(const ModelInventory&, const Tokenizer&,
                            std::string_view, std::span<const PromptPiece>,
                            std::span<const KeyframeVision>,
                            const CancellationToken*, PromptEmbedding*,
                            PromptEncoderTelemetry*, std::string* error) {
  if (error != nullptr) {
    *error = "MiniMax H3 prompt encoder requires ENGINE_ENABLE_HIP";
  }
  return false;
}
#endif

}  // namespace gufo::minimax_h3
