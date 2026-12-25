#ifndef GUFO_SERVER_REASONING_ABI_HPP_
#define GUFO_SERVER_REASONING_ABI_HPP_

#include <gufo/chat_request.h>

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "src/runtime/model/reasoning.hpp"

namespace gufo::server {

// Each enum value as the C ABI names it; -Wswitch flags a value added to the
// C++ enum without one.
inline GufoChatEffort ToC(ReasoningEffort effort) {
  switch (effort) {
    case ReasoningEffort::kMinimal:
      return GUFO_CHAT_EFFORT_MINIMAL;
    case ReasoningEffort::kLow:
      return GUFO_CHAT_EFFORT_LOW;
    case ReasoningEffort::kMedium:
      return GUFO_CHAT_EFFORT_MEDIUM;
    case ReasoningEffort::kHigh:
      return GUFO_CHAT_EFFORT_HIGH;
    case ReasoningEffort::kXHigh:
      return GUFO_CHAT_EFFORT_XHIGH;
    case ReasoningEffort::kMax:
      return GUFO_CHAT_EFFORT_MAX;
  }
  throw std::logic_error("unknown reasoning effort");
}

inline GufoChatReasoning ToC(const ReasoningOptions& options) {
  const auto flag = [](const std::optional<bool>& value) -> std::int32_t {
    return value ? static_cast<std::int32_t>(*value) : GUFO_CHAT_UNSET;
  };
  return {
      .enabled = flag(options.enabled),
      .effort = options.effort ? static_cast<std::int32_t>(ToC(*options.effort))
                               : GUFO_CHAT_UNSET,
      .preserve_thinking = flag(options.preserve_thinking),
      .has_budget = static_cast<std::uint8_t>(options.budget_tokens ? 1 : 0),
      .budget_tokens = options.budget_tokens.value_or(0),
  };
}

}  // namespace gufo::server

#endif  // GUFO_SERVER_REASONING_ABI_HPP_
