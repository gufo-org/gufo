#include "src/families/qwen/qwen4exp_engine/continuation_identity.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>

#include "gufo/ext/continuation.hpp"
#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/text/chat_template.hpp"

namespace gufo::models::qwen4exp {

namespace {

/// Exact, locale-independent IEEE-754 identity spelling. -0 is canonicalized
/// so a caller's sign of zero cannot split an otherwise identical cache key.
std::string FloatBits(float value) {
  if (value == 0.0F)
    value = 0.0F;
  char buffer[9];
  std::snprintf(buffer, sizeof(buffer), "%08x",
                std::bit_cast<std::uint32_t>(value));
  return buffer;
}

}  // namespace

bool IsSha256Hex(std::string_view value) noexcept {
  return value.size() == 64 && std::ranges::all_of(value, [](char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

std::vector<std::uint8_t> Qwen4expCompatibilityIdentity(
    const ModelTraits& traits, std::string_view artifact_fingerprint,
    std::string_view mtp_fingerprint, bool has_mtp, std::uint32_t max_context,
    std::uint32_t max_draft_tokens, std::uint32_t decode_concurrency,
    float cache_router_bonus, std::uint32_t cache_router_bonus_core,
    std::uint32_t cache_router_bonus_skip_layers, float cache_prior_bias,
    std::string_view position_policy, std::string_view artifact_scheme,
    std::string_view draft_scheme, std::string_view dflash2_fingerprint,
    std::string_view dflash2_scheme) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(std::string(traits.display_name()) +
                                " disk cache requires an artifact fingerprint");
  }
  if (has_mtp && !IsSha256Hex(mtp_fingerprint)) {
    throw std::invalid_argument(
        std::string(traits.display_name()) +
        " MTP disk cache requires a draft artifact fingerprint");
  }
  if (!dflash2_fingerprint.empty() &&
      (has_mtp || !IsSha256Hex(dflash2_fingerprint))) {
    throw std::invalid_argument(
        std::string(traits.display_name()) +
        " DFlash2 disk cache requires a drafter fingerprint");
  }
  const ContinuationTags tags = traits.continuation_tags();
  const std::string_view template_sha256 =
      traits.chat_dialect() == tokenization::QwenChatDialect::kQwen4
          ? tokenization::QwenChatTemplate::OfficialQwen4TemplateSha256()
          : tokenization::QwenChatTemplate::OfficialTemplateSha256();
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v2\n"
           << "model_kind=" << tags.model_kind << '\n'
           << "artifact_id=" << artifact_scheme << ':' << artifact_fingerprint
           << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "chat_template=" << tags.chat_template << '\n'
           << "chat_template_reference_sha256=" << template_sha256 << '\n'
           << "state_abi=" << traits.state_abi() << '\n'
           << "payload_layout=qfn-rocm-session-snapshot-v"
           << Session::kSnapshotPayloadVersion << '\n'
           << "context_tokens=" << max_context << '\n'
           << "position_policy=" << position_policy << '\n'
           << "cache_router_bonus_bits=" << FloatBits(cache_router_bonus)
           << '\n'
           << "cache_router_bonus_core=" << cache_router_bonus_core << '\n'
           << "cache_router_bonus_skip_layers="
           << cache_router_bonus_skip_layers << '\n'
           << "cache_prior_bias_bits=" << FloatBits(cache_prior_bias) << '\n'
           << "adapters=none\n";
  if (has_mtp) {
    identity << "draft_backend=qfn-mtp-v1\n"
             << "draft_artifact_id=" << draft_scheme << ':' << mtp_fingerprint
             << '\n'
             << "draft_max_tokens=" << max_draft_tokens << '\n'
             << "draft_cost_concurrency=" << decode_concurrency << '\n';
  } else if (!dflash2_fingerprint.empty()) {
    identity << "draft_backend=qfn-dflash2-v1\n"
             << "draft_artifact_id=" << dflash2_scheme << ':'
             << dflash2_fingerprint << '\n'
             << "draft_max_tokens=" << max_draft_tokens << '\n'
             << "draft_cost_concurrency=" << decode_concurrency << '\n';
  }
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

std::vector<std::uint8_t> Qwen4expProcessIdentity(
    const void* model, std::uint32_t max_context, bool use_mtp,
    std::uint32_t max_draft_tokens, std::uint32_t decode_concurrency,
    float cache_router_bonus, std::uint32_t cache_router_bonus_core,
    std::uint32_t cache_router_bonus_skip_layers, float cache_prior_bias) {
  std::ostringstream identity;
  identity << "schema=gufo-process-text-continuation-v1\n"
           << "model_instance=" << model << '\n'
           << "context_tokens=" << max_context << '\n'
           << "mtp=" << use_mtp << '\n'
           << "draft_max_tokens=" << max_draft_tokens << '\n'
           << "draft_cost_concurrency=" << decode_concurrency << '\n'
           << "cache_router_bonus_bits=" << FloatBits(cache_router_bonus)
           << '\n'
           << "cache_router_bonus_core=" << cache_router_bonus_core << '\n'
           << "cache_router_bonus_skip_layers="
           << cache_router_bonus_skip_layers << '\n'
           << "cache_prior_bias_bits=" << FloatBits(cache_prior_bias) << '\n';
  const auto canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

}  // namespace gufo::models::qwen4exp
