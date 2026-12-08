#include "src/models/qwen3_tts/speaker_blend.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::qwen3_tts {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

float RoundBfloat16(float value) noexcept {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7F800000U) != 0x7F800000U) {
    bits += 0x7FFFU + ((bits >> 16U) & 1U);
  }
  return std::bit_cast<float>(bits & 0xFFFF0000U);
}

bool ValidComponentName(std::string_view name) noexcept {
  if (name.empty()) {
    return false;
  }
  for (const unsigned char ch : name) {
    if (ch <= 0x20U || ch == 0x7FU || ch == '+' || ch == ':') {
      return false;
    }
  }
  return true;
}

bool ParsePositiveWeight(std::string_view text, double* out) noexcept {
  if (text.empty()) {
    return false;
  }
  for (const unsigned char ch : text) {
    if (std::isspace(ch) != 0) {
      return false;
    }
  }
  double value = 0.0;
  const char* begin = text.data();
  const char* end = text.data() + text.size();
  const auto [ptr, ec] = std::from_chars(begin, end, value);
  if (ec != std::errc{} || ptr != end || !std::isfinite(value) ||
      value <= 0.0) {
    return false;
  }
  *out = value;
  return true;
}

double ComputeNorm(std::span<const float> values) noexcept {
  double sum_sq = 0.0;
  for (const float v : values) {
    const double d = static_cast<double>(v);
    sum_sq += d * d;
  }
  return std::sqrt(sum_sq);
}

}  // namespace

bool ParseVoiceBlend(std::string_view spec, std::vector<VoiceBlendTerm>* terms,
                     std::string* error) {
  if (terms == nullptr) {
    SetError(error, "Qwen3-TTS voice blend output must not be null");
    return false;
  }
  terms->clear();
  if (spec.find('+') == std::string_view::npos) {
    SetError(error, "Qwen3-TTS voice blend requires '+' between voices");
    return false;
  }

  std::vector<VoiceBlendTerm> parsed;
  std::vector<double> raw_weights;
  double total_weight = 0.0;
  std::size_t start = 0;
  while (true) {
    const std::size_t plus = spec.find('+', start);
    const std::string_view part = plus == std::string_view::npos
                                      ? spec.substr(start)
                                      : spec.substr(start, plus - start);
    if (part.empty()) {
      SetError(error, "Qwen3-TTS voice blend contains an empty component");
      return false;
    }
    if (parsed.size() >= kMaxVoiceBlendTerms) {
      SetError(error, "Qwen3-TTS voice blend exceeds maximum component count");
      return false;
    }
    const std::size_t colon = part.find(':');
    const std::string_view name =
        colon == std::string_view::npos ? part : part.substr(0, colon);
    if (!ValidComponentName(name)) {
      SetError(error, "Qwen3-TTS voice blend has an invalid voice name");
      return false;
    }
    double weight = 1.0;
    if (colon != std::string_view::npos) {
      const std::string_view weight_text = part.substr(colon + 1);
      if (!ParsePositiveWeight(weight_text, &weight)) {
        SetError(error,
                 "Qwen3-TTS voice blend weights must be finite positive "
                 "numbers");
        return false;
      }
    }
    parsed.push_back({.name = std::string(name), .weight = 0.0F});
    raw_weights.push_back(weight);
    total_weight += weight;
    if (plus == std::string_view::npos) {
      break;
    }
    start = plus + 1;
  }

  if (parsed.size() < 2 || !std::isfinite(total_weight) ||
      total_weight <= 0.0) {
    SetError(error, "Qwen3-TTS voice blend requires at least two voices");
    return false;
  }
  for (std::size_t i = 0; i < parsed.size(); ++i) {
    parsed[i].weight = static_cast<float>(raw_weights[i] / total_weight);
  }
  *terms = std::move(parsed);
  return true;
}

bool BlendSpeakerEmbeddings(std::span<const WeightedSpeakerEmbedding> inputs,
                            std::vector<float>* output, std::string* error) {
  if (output == nullptr) {
    SetError(error, "Qwen3-TTS blended speaker output must not be null");
    return false;
  }
  output->clear();
  if (inputs.empty()) {
    SetError(error, "Qwen3-TTS speaker blend requires at least one embedding");
    return false;
  }
  const std::size_t dim = inputs.front().embedding.size();
  if (dim == 0) {
    SetError(error, "Qwen3-TTS speaker embedding must not be empty");
    return false;
  }

  std::vector<double> norms(inputs.size());
  std::vector<double> weights(inputs.size());
  double total_weight = 0.0;
  std::size_t dominant = 0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i].embedding.size() != dim) {
      SetError(error, "Qwen3-TTS speaker blend embedding dimensions differ");
      return false;
    }
    const double w = static_cast<double>(inputs[i].weight);
    if (!std::isfinite(w) || w <= 0.0) {
      SetError(error, "Qwen3-TTS speaker blend weight must be finite positive");
      return false;
    }
    const double n = ComputeNorm(inputs[i].embedding);
    if (!std::isfinite(n) || n <= 1e-12) {
      SetError(error, "Qwen3-TTS speaker embedding has non-positive norm");
      return false;
    }
    norms[i] = n;
    weights[i] = w;
    total_weight += w;
    if (w > weights[dominant]) {
      dominant = i;
    }
  }
  if (!std::isfinite(total_weight) || total_weight <= 0.0) {
    SetError(error, "Qwen3-TTS speaker blend total weight must be positive");
    return false;
  }
  for (double& w : weights) {
    w /= total_weight;
  }

  if (inputs.size() == 1) {
    output->assign(inputs.front().embedding.begin(),
                   inputs.front().embedding.end());
    return true;
  }

  output->resize(dim);

  // Exact geodesic SLERP on the hypersphere for two embeddings.
  if (inputs.size() == 2) {
    const auto e0 = inputs[0].embedding;
    const auto e1 = inputs[1].embedding;
    const double inv0 = 1.0 / norms[0];
    const double inv1 = 1.0 / norms[1];
    double dot = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
      dot += (static_cast<double>(e0[d]) * inv0) *
             (static_cast<double>(e1[d]) * inv1);
    }
    dot = std::clamp(dot, -1.0, 1.0);
    const double t = weights[1];
    const double target_norm = weights[0] * norms[0] + weights[1] * norms[1];

    if (dot > 0.9995) {
      // Nearly collinear: normalized linear interpolation avoids sin(0)/0.
      std::vector<double> unit(dim);
      double unit_norm_sq = 0.0;
      for (std::size_t d = 0; d < dim; ++d) {
        const double u = weights[0] * (static_cast<double>(e0[d]) * inv0) +
                         weights[1] * (static_cast<double>(e1[d]) * inv1);
        unit[d] = u;
        unit_norm_sq += u * u;
      }
      const double scale =
          target_norm / std::max(1e-12, std::sqrt(unit_norm_sq));
      for (std::size_t d = 0; d < dim; ++d) {
        (*output)[d] = RoundBfloat16(static_cast<float>(unit[d] * scale));
      }
      return true;
    }

    if (dot > -0.9995) {
      const double omega = std::acos(dot);
      const double inv_sin = 1.0 / std::sin(omega);
      const double coeff0 = std::sin((1.0 - t) * omega) * inv_sin * inv0;
      const double coeff1 = std::sin(t * omega) * inv_sin * inv1;
      for (std::size_t d = 0; d < dim; ++d) {
        const double blended =
            target_norm * (coeff0 * static_cast<double>(e0[d]) +
                           coeff1 * static_cast<double>(e1[d]));
        (*output)[d] = RoundBfloat16(static_cast<float>(blended));
      }
      return true;
    }
    // Nearly antipodal: fall through to weighted spherical centroid.
  }

  // Three or more embeddings (or nearly antipodal pair): normalized weighted
  // sum on the unit hypersphere scaled to the weighted average L2 norm.
  std::vector<double> acc(dim, 0.0);
  double target_norm = 0.0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const double coeff = weights[i] / norms[i];
    target_norm += weights[i] * norms[i];
    const auto emb = inputs[i].embedding;
    for (std::size_t d = 0; d < dim; ++d) {
      acc[d] += coeff * static_cast<double>(emb[d]);
    }
  }
  double acc_norm_sq = 0.0;
  for (const double v : acc) {
    acc_norm_sq += v * v;
  }
  const double acc_norm = std::sqrt(acc_norm_sq);
  if (acc_norm <= 1e-12) {
    const auto fallback = inputs[dominant].embedding;
    const double scale = target_norm / norms[dominant];
    for (std::size_t d = 0; d < dim; ++d) {
      (*output)[d] = RoundBfloat16(
          static_cast<float>(static_cast<double>(fallback[d]) * scale));
    }
    return true;
  }
  const double scale = target_norm / acc_norm;
  for (std::size_t d = 0; d < dim; ++d) {
    (*output)[d] = RoundBfloat16(static_cast<float>(acc[d] * scale));
  }
  return true;
}

}  // namespace gufo::models::qwen3_tts
