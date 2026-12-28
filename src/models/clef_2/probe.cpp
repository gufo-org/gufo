#include "src/models/clef_2/probe.hpp"

#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <optional>
#include <string>

namespace gufo::models::clef_2 {

bool Probe(std::string_view model_path) {
  std::error_code error;
  if (!std::filesystem::is_regular_file(std::filesystem::path(model_path),
                                        error))
    return false;
  std::string ignored;
  const auto reader =
      core::GgufReader::OpenFile(std::string(model_path), &ignored);
  return reader != nullptr &&
         reader->GetMetadataString("general.architecture").value_or("") ==
             "clef2" &&
         reader->GetMetadataUint32("clef2.embedding_length") ==
             std::optional<std::uint32_t>{2048} &&
         reader->HasTensor("decision.proj_memory.weight");
}

}  // namespace gufo::models::clef_2
