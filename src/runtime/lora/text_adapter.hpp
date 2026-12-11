#pragma once

#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::lora {

enum class TextLayout { Dense, ExpertStack, Embedding };

// Names match the GGUF exactly. Aliases for the same logical operation share
// its site ID. Embeddings use vocabulary size as the input dimension.
struct TextSite {
  std::string name;
  std::uint32_t id;
  TextLayout layout;
  std::uint64_t inputs, outputs;
  std::uint64_t experts{1};
};

struct TextPair {
  std::size_t
      declaration;  // Index of the exact named site validated by the binder.
  std::uint32_t rank;
  std::vector<float> a, b;
};

struct TextAdapter {
  std::string fingerprint, task_name, prompt_prefix;
  float alpha{};
  std::vector<TextPair> pairs;
};

TextAdapter ReadTextAdapter(
    const std::filesystem::path& path, std::string_view architecture,
    std::span<const TextSite> sites,
    std::size_t staging_budget = std::numeric_limits<std::size_t>::max(),
    std::span<const std::string_view> unsupported_metadata = {});

}  // namespace gufo::lora
