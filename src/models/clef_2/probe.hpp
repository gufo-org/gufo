// Host-only (no GPU) check of a model file.
#pragma once

#include <string_view>

namespace gufo::models::clef_2 {

/// True for a GGUF of Cloudflare's Clef-2: its own architecture name, the
/// backbone's width and the decision head inside the file.
[[nodiscard]] bool Probe(std::string_view model_path);

}  // namespace gufo::models::clef_2
