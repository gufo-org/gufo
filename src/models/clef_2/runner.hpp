#pragma once

#include <cstdint>
#include <gufo/ext/decision.hpp>
#include <memory>
#include <string>

namespace gufo::models::clef_2 {

/// What the official implementation accepts by default.
inline constexpr std::uint32_t kDefaultContext = 16384;

/// Loads the backbone, the head and, with a projector, the vision tower.
[[nodiscard]] std::unique_ptr<ext::DecisionRunner> CreateRunner(
    const ext::DecisionRunnerOptions& options, std::string* error);

}  // namespace gufo::models::clef_2
