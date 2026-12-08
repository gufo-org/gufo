#ifndef GUFO_MODELS_QWEN3_TTS_SPEAKER_BLEND_HPP_
#define GUFO_MODELS_QWEN3_TTS_SPEAKER_BLEND_HPP_

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen3_tts {

/// Maximum number of voices allowed in one weighted speaker blend expression.
inline constexpr std::size_t kMaxVoiceBlendTerms = 8;

/// One component of a weighted voice blend specification (`name[:weight]`).
struct VoiceBlendTerm {
  std::string name;
  float weight{1.0F};
};

/// Speaker embedding vector paired with a positive blend weight.
struct WeightedSpeakerEmbedding {
  std::span<const float> embedding;
  float weight{1.0F};
};

/// Parses a weighted voice blend specification of the form
/// `voice1[:weight1]+voice2[:weight2][+...]` (2 to `kMaxVoiceBlendTerms`
/// components, positive finite weights) and normalizes weights to sum to 1.
/// Returns false when `spec` is not a valid blend expression.
[[nodiscard]] bool ParseVoiceBlend(std::string_view spec,
                                   std::vector<VoiceBlendTerm>* terms,
                                   std::string* error = nullptr);

/// Blends two or more speaker embeddings on the embedding hypersphere:
/// - For two embeddings, performs exact geodesic spherical linear interpolation
///   (SLERP) while linearly interpolating their L2 norms, preserving the
///   speaker manifold radius.
/// - For three or more embeddings, computes the weighted spherical centroid on
///   the unit hypersphere scaled by the weighted average L2 norm.
/// Output values are rounded to BF16 to match the Qwen3-TTS talker embedding
/// precision.
[[nodiscard]] bool BlendSpeakerEmbeddings(
    std::span<const WeightedSpeakerEmbedding> inputs,
    std::vector<float>* output, std::string* error = nullptr);

}  // namespace gufo::models::qwen3_tts

#endif  // GUFO_MODELS_QWEN3_TTS_SPEAKER_BLEND_HPP_
