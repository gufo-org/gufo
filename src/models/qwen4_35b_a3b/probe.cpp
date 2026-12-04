#include "src/models/qwen4_35b_a3b/probe.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <filesystem>
#include <optional>
#include <string>

namespace gufo::models::qwen4_35b_a3b {

bool ProbeQwen4Gguf(const core::GgufReader& reader) {
  const auto architecture =
      reader.GetMetadataString("general.architecture").value_or("");
  // Qwen3.8 Flash-Next shares the `qwen4exp` architecture at a 2560-wide
  // stream; this engine runs only Qwen4-35B-A3B's 2048-wide one.
  if (architecture != "qwen4exp" ||
      reader.GetMetadataUint32("qwen4exp.embedding_length") !=
          std::optional<std::uint32_t>{2048}) {
    return false;
  }
  const auto block_count = reader.GetMetadataUint32("qwen4exp.block_count");
  const auto nextn_layers =
      reader.GetMetadataUint32("qwen4exp.nextn_predict_layers").value_or(0);
  if (!block_count || nextn_layers >= *block_count) {
    return false;
  }
  const auto trunk_layers = *block_count - nextn_layers;
  // Check only canonical weights bound by ModelWeights::Bind. Appended MTP
  // layers and unrelated tensors are not loaded as part of the trunk.
  static constexpr std::array<core::GgmlType, 6> kExpertFormats = {
      core::GgmlType::kQ4_K, core::GgmlType::kQ5_K, core::GgmlType::kQ6_K,
      core::GgmlType::kQ5_1, core::GgmlType::kQ8_0, core::GgmlType::kIQ4_XS};
  for (const auto& tensor : reader.GetTensors()) {
    auto name = tensor.name;
    if (!name.starts_with("blk.")) {
      continue;
    }
    name.remove_prefix(4);
    std::uint32_t layer = 0;
    const auto [end, error] =
        std::from_chars(name.data(), name.data() + name.size(), layer);
    if (error != std::errc{} || layer >= trunk_layers ||
        (name.starts_with('0') && end != name.data() + 1)) {
      continue;
    }
    name.remove_prefix(end - name.data());
    if (name != ".ffn_gate_exps.weight" && name != ".ffn_up_exps.weight" &&
        name != ".ffn_down_exps.weight") {
      continue;
    }
    if (std::find(kExpertFormats.begin(), kExpertFormats.end(), tensor.type) ==
        kExpertFormats.end()) {
      return false;
    }
  }
  return true;
}

std::optional<sampling::TextSamplingDefaults> Qwen4SamplingDefaults() {
  return sampling::PresetDefaults(sampling::TextModelPreset::kQwen38);
}

std::optional<sampling::TextSamplingDefaults> Qwen4SamplingDefaults(
    const core::GgufReader&) {
  return Qwen4SamplingDefaults();
}

std::string ResolveMtpPath(const core::GgufReader& reader,
                           const std::string& model_path,
                           const std::string& requested) {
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

bool ProbeQwen4(std::string_view model_root) {
  try {
    std::filesystem::path p(model_root);
    if (!std::filesystem::exists(p)) {
      return false;
    }
    if (std::filesystem::is_regular_file(p)) {
      std::string err;
      auto reader = core::GgufReader::OpenFile(p.string(), &err);
      if (!reader)
        return false;
      return ProbeQwen4Gguf(*reader);
    }
    return false;
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::qwen4_35b_a3b
