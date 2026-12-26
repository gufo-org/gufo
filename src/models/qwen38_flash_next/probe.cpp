#include "src/models/qwen38_flash_next/probe.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <filesystem>
#include <gufo/ext/experimental/tensor_format.hpp>
#include <string>

#include "src/models/qwen38_flash_next/traits.hpp"

namespace gufo::models::qwen38_flash_next {

bool ProbeFlashNextGguf(const core::GgufReader& reader) {
  const auto architecture =
      reader.GetMetadataString("general.architecture").value_or("");
  if (architecture != "qwen4exp") {
    return false;
  }
  // Qwen4-35B-A3B shares the architecture at a 2048-wide stream and has its
  // own extension (src/models/qwen4_35b_a3b); claim only this model's width.
  const auto width = reader.GetMetadataUint32("qwen4exp.embedding_length");
  if (width.has_value() && *width != 2560) {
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
  static constexpr std::array<core::GgmlType, 5> kExpertFormats = {
      core::GgmlType::kQ4_K, core::GgmlType::kQ5_K, core::GgmlType::kQ6_K,
      core::GgmlType::kQ5_1, core::GgmlType::kQ8_0};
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
            kExpertFormats.end() &&
        quant::FindTensorFormat(
            reader, static_cast<std::uint32_t>(tensor.type)) == nullptr) {
      return false;
    }
  }
  return true;
}

std::optional<sampling::TextSamplingDefaults> FlashNextSamplingDefaults() {
  return Traits().SamplingDefaults();
}

std::optional<sampling::TextSamplingDefaults> FlashNextSamplingDefaults(
    const core::GgufReader&) {
  return FlashNextSamplingDefaults();
}

bool ProbeFlashNext(std::string_view model_root) {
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
      return ProbeFlashNextGguf(*reader);
    }
    return false;
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::qwen38_flash_next
