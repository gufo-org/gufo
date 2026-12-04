#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "gufo/ext/text.hpp"
#include "src/models/qwen4_35b_a3b/rope_scaling.hpp"

namespace gufo::models::qwen4_35b_a3b {

[[nodiscard]] std::size_t Qwen4BenchContext(
    const ext::TextBenchOptions& options);

[[nodiscard]] bool ResolveQwen4BenchYarn(const ext::TextBenchOptions& options,
                                         std::uint32_t native,
                                         std::optional<RopeScaling>* scaling,
                                         std::string* error);

}  // namespace gufo::models::qwen4_35b_a3b

namespace gufo::cli {
using models::qwen4_35b_a3b::Qwen4BenchContext;
using models::qwen4_35b_a3b::ResolveQwen4BenchYarn;
}  // namespace gufo::cli
