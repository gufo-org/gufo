#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_STREAMING_OPTIONS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_STREAMING_OPTIONS_HPP_

#include <cstdint>
#include <gufo/ext/options.hpp>
#include <stdexcept>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"

namespace gufo::models::qwen4exp {

/// Applies the provider options declared by qwen4exp model extensions to
/// `options`; an option that was not given keeps its default. Throws
/// std::invalid_argument for values out of range.
inline void ApplyProviderOptions(const ext::ParsedOptions& given,
                                 ModelOptions& options) {
  using ext::FindOption;
  if (const auto* stream = FindOption<bool>(given, "--stream-experts")) {
    options.stream_experts = *stream;
  }
  if (const auto* bytes =
          FindOption<std::int64_t>(given, "--expert-cache-bytes")) {
    if (*bytes <= 0) {
      throw std::invalid_argument("--expert-cache-bytes must be positive");
    }
    options.expert_cache_bytes = static_cast<std::uint64_t>(*bytes);
  }
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_STREAMING_OPTIONS_HPP_
