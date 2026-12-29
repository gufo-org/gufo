#ifndef GUFO_MODELS_MINIMAX_H3_REFERENCE_CONDITIONING_HPP_
#define GUFO_MODELS_MINIMAX_H3_REFERENCE_CONDITIONING_HPP_

#include <functional>
#include <span>
#include <string>
#include <vector>

#include "src/models/minimax_h3/h3_references.hpp"
#include "src/models/minimax_h3/prompt_encoder.hpp"
#include "src/models/minimax_h3/runtime.hpp"
#include "src/models/minimax_h3/sampling.hpp"
#include "src/models/minimax_h3/vision_tower.hpp"

namespace gufo::minimax_h3 {

// What the transformer gets of one Ref2VA reference.
struct ReferenceLatent {
  ReferenceShape shape;
  // Normalized VisualVAE latent [24][frames][height][width]; empty for sound.
  std::vector<float> visual;
  // Normalized AudioVAE rows [2 * frames][32]; empty without sound.
  std::vector<float> sound;
};

struct EncodedReferences {
  // For the prompt encoder.
  std::vector<PromptPiece> pieces;
  std::vector<KeyframeVision> visions;
  // For the transformer, in request order.
  std::vector<ReferenceLatent> latents;
};

// Decodes the references for a generation of `target_frames` and encodes them
// with both VAEs; without `with_latents` only the prompt encoder's part.
// `done` hears how many are complete.
[[nodiscard]] bool EncodeReferences(const ModelInventory& inventory,
                                    std::span<const Reference> references,
                                    int target_frames, bool with_latents,
                                    const CancellationToken* cancellation,
                                    const std::function<void(int)>& done,
                                    EncodedReferences* output,
                                    std::string* error = nullptr);

// Elements of the noise that each picture or video takes, in packed order.
[[nodiscard]] std::vector<std::size_t> ReferenceNoiseElements(
    std::span<const ReferenceLatent> latents);

// The condition rows of the packed sequence: pictures and videos lightly
// noised, sounds as they are.
[[nodiscard]] bool BuildReferenceRows(std::span<const ReferenceLatent> latents,
                                      std::span<const std::vector<float>> noise,
                                      std::vector<float>* visual_rows,
                                      std::vector<float>* sound_rows,
                                      std::string* error = nullptr);

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_REFERENCE_CONDITIONING_HPP_
