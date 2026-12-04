#pragma once

#include <cstdint>
#include <gufo/ext/continuation.hpp>
#include <string_view>
#include <vector>

#include "src/families/qwen/qwen4exp_model/model_traits.hpp"

namespace gufo::models::qwen4exp {

bool IsSha256Hex(std::string_view value) noexcept;

/// The disk-cache identity of `traits`' model: its continuation tags, state
/// ABI and official chat template, then the artifacts and settings.
std::vector<std::uint8_t> Qwen4expCompatibilityIdentity(
    const ModelTraits& traits, std::string_view artifact_fingerprint,
    std::string_view mtp_fingerprint, bool has_mtp, std::uint32_t max_context,
    std::uint32_t max_draft_tokens, std::uint32_t decode_concurrency,
    std::string_view position_policy,
    std::string_view artifact_scheme = ext::kGgufIdentityScheme,
    std::string_view draft_scheme = ext::kGgufIdentityScheme);

std::vector<std::uint8_t> Qwen4expProcessIdentity(
    const void* model, std::uint32_t max_context, bool use_mtp,
    std::uint32_t max_draft_tokens, std::uint32_t decode_concurrency);

}  // namespace gufo::models::qwen4exp
