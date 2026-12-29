#pragma once

#include <cstddef>
#include <filesystem>
#include <gufo/ext/experimental/text_lora.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <limits>
#include <span>
#include <string_view>

namespace gufo::models::nemochonk {
// Model-local adapter reader. It accepts standard GGUF factors that carry
// trailing unit dimensions, without changing the core reader.
lora::TextAdapter ReadLoraAdapter(
    const std::filesystem::path& path, std::string_view architecture,
    std::span<const lora::TextSite> sites,
    const core::GgufReader* base = nullptr,
    std::size_t staging_budget = std::numeric_limits<std::size_t>::max(),
    std::span<const std::string_view> unsupported_metadata = {});
}  // namespace gufo::models::nemochonk
