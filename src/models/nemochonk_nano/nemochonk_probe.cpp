#include "src/models/nemochonk_nano/nemochonk_probe.hpp"

#include <filesystem>

#include "src/models/nemochonk_nano/nemochonk_weights.hpp"

namespace gufo::models::nemochonk {

bool ProbeNemoChonkGguf(const core::GgufReader& reader, std::string* reason) {
  // Binding is the probe: a file this accepts is a file the loader accepts.
  return TrunkWeights::Bind(reader, reason).has_value();
}

bool ProbeNemoChonkGguf(const core::GgufReader& reader) {
  return ProbeNemoChonkGguf(reader, nullptr);
}

bool ProbeNemoChonk(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    if (!std::filesystem::is_regular_file(path))
      return false;
    std::string error;
    const auto reader = core::GgufReader::OpenFile(path, &error);
    return reader && ProbeNemoChonkGguf(*reader);
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::nemochonk
