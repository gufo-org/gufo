#ifndef GUFO_SERVER_TEXT_DEFAULTS_HPP_
#define GUFO_SERVER_TEXT_DEFAULTS_HPP_

#include <cstddef>
#include <optional>

#include "gufo/ext/text.hpp"
#include "src/families/qwen/text/chat_template.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/runtime/sampling/sampling.hpp"
#include "src/runtime/sampling/text_sampling_defaults.hpp"

namespace gufo::server {

using ChatRequest = ext::ChatRequest;

/// Output that starts as content, after a reasoning block the prompt closed
/// or with no reasoning at all.
[[nodiscard]] constexpr bool IsContent(ext::InitialOutputState initial) {
  return initial == ext::InitialOutputState::kContent ||
         initial == ext::InitialOutputState::kContentAfterReasoning;
}

/// What a request without its own sampling options gets.
struct SamplingDefaults {
  /// Zero means generate until EOS or the remaining context is exhausted.
  std::size_t max_tokens{0};
  sampling::SamplingConfig sampling;
  /// Provider defaults; unset leaves unsupplied controls at `sampling`.
  std::optional<sampling::TextSamplingDefaults> provider;
  sampling::SamplingOverrides supplied{sampling::SamplingOverrides::All()};

  [[nodiscard]] sampling::SamplingConfig Resolve(
      std::optional<bool> thinking) const {
    return sampling::ResolveTextSampling(provider, thinking, sampling,
                                         supplied);
  }
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_TEXT_DEFAULTS_HPP_
