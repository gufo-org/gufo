#include "src/families/qwen/qwen4exp_model/model_traits.hpp"

#include "src/families/qwen/draft_vocab/draft_vocab.hpp"

namespace gufo::models::qwen4exp {

bool ModelTraits::AcceptsConfig(const Config& config,
                                std::string* error) const {
  if (config.MatchGeometry() == geometry()) {
    return true;
  }
  if (error != nullptr) {
    *error = "unsupported " + std::string(display_name()) + " kernel geometry";
  }
  return false;
}

bool ModelTraits::AcceptsWeights(const ModelWeights&, const MtpWeights*,
                                 std::string*) const {
  return true;
}

std::optional<sampling::TextSamplingDefaults> ModelTraits::SamplingDefaults()
    const {
  return sampling::PresetDefaults(sampling::TextModelPreset::kQwen38);
}

std::string ModelTraits::ResolveMtpPath(const core::GgufReader& reader,
                                        const std::string& model_path,
                                        const std::string& requested) const {
  if (!requested.empty())
    return requested;
  const auto blocks = reader.GetMetadataUint32("qwen4exp.block_count");
  const auto nextn =
      reader.GetMetadataUint32("qwen4exp.nextn_predict_layers").value_or(0);
  if (!blocks || nextn != 1 || *blocks == 0)
    return {};
  const std::string name =
      "blk." + std::to_string(*blocks - 1) + ".nextn.eh_proj.weight";
  return reader.FindTensor(name) != nullptr ? model_path : std::string{};
}

std::uint32_t ModelTraits::DraftVocabPrefix() const noexcept {
  return speculative::kDraftVocabPrefix;
}

DraftExtensionTokens ModelTraits::DraftExtension(
    const tokenization::QwenTokenizer&, std::uint32_t, std::uint32_t) const {
  return {};
}

float ModelTraits::MtpAloneDropProbability() const noexcept {
  return 0.0F;
}

const MtpSurvival* ModelTraits::mtp_survival() const noexcept {
  return nullptr;
}

std::optional<std::uint64_t> ModelTraits::MemoryNeedError(
    const MemorySetup& /*setup*/) const noexcept {
  return std::nullopt;
}

LoraSites ModelTraits::TextLoraSites() const noexcept {
  return {};
}

}  // namespace gufo::models::qwen4exp
