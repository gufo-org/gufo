#ifndef GUFO_CORE_DIAGNOSTICS_ARTIFACT_VALIDATOR_HPP_
#define GUFO_CORE_DIAGNOSTICS_ARTIFACT_VALIDATOR_HPP_

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::diagnostics {

struct ValidationResult {
  bool is_valid{true};
  std::string fingerprint_id;
  std::string schema_version{"1.0.0"};
  std::vector<std::string> errors;
  std::vector<std::string> warnings;

  [[nodiscard]] std::string ToJson() const;
  [[nodiscard]] std::string ToHuman() const;
};

[[nodiscard]] ValidationResult ValidateArtifactContent(
    std::string_view content);

[[nodiscard]] ValidationResult ValidateArtifactFile(
    const std::filesystem::path& file_path);

}  // namespace gufo::diagnostics

#endif  // GUFO_CORE_DIAGNOSTICS_ARTIFACT_VALIDATOR_HPP_
