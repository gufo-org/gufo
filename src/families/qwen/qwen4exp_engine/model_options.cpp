#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"

namespace gufo::models::qwen4exp {
namespace {

void AssignError(std::string* error_msg, std::string_view message) {
  if (error_msg != nullptr)
    *error_msg = message;
}

}  // namespace

bool ValidateModelOptions(const ModelOptions& options, std::string* error_msg) {
  if (options.decode_concurrency == 0 || options.decode_concurrency > 8) {
    AssignError(error_msg, "decode concurrency must be between one and eight");
    return false;
  }
  if (options.max_draft_tokens == 0) {
    AssignError(error_msg, "draft token limit must be positive");
    return false;
  }
  if (!options.mtp_model_path.empty() && !options.dflash_model_path.empty()) {
    AssignError(error_msg, "MTP and DFlash2 drafters are exclusive");
    return false;
  }
  if (options.reserved_sessions == 0) {
    AssignError(error_msg, "reserved session count must be positive");
    return false;
  }
  if ((!options.mtp_model_path.empty() || !options.dflash_model_path.empty()) &&
      options.max_draft_tokens > kMaxMtpDraftTokens) {
    AssignError(error_msg, std::string(options.traits->display_name()) +
                               " MTP supports at most seven draft tokens");
    return false;
  }
  if (!std::isfinite(options.memory_budget_gb) ||
      options.memory_budget_gb < 0.0) {
    AssignError(error_msg,
                "memory budget must be a finite, non-negative GiB value");
    return false;
  }
  if (!std::isfinite(options.cache_prior_bias) ||
      options.cache_prior_bias < 0.0F) {
    AssignError(error_msg, "cache prior bias must be finite and non-negative");
    return false;
  }
  if (!std::isfinite(options.cache_router_bonus)) {
    AssignError(error_msg, "cache router bonus must be finite");
    return false;
  }
  if (!std::isfinite(options.mtp_verify_acceptance_floor) ||
      options.mtp_verify_acceptance_floor < 0.0F ||
      options.mtp_verify_acceptance_floor > 1.0F) {
    AssignError(error_msg,
                "MTP verification acceptance floor must be finite and in "
                "[0, 1]");
    return false;
  }
  if (options.shadow_prefetch_streak > 32) {
    AssignError(error_msg, "shadow prefetch streak must be at most 32");
    return false;
  }
  if (options.shadow_prefetch_max_rank > 31) {
    AssignError(error_msg, "shadow prefetch max rank must be at most 31");
    return false;
  }
  if (options.prefetch_layers_ahead == 0 ||
      options.prefetch_layers_ahead > 64) {
    AssignError(error_msg, "prefetch layers ahead must be between 1 and 64");
    return false;
  }
  if (options.cache_policy != "lru" && options.cache_policy != "hotness" &&
      options.cache_policy != "decayed") {
    AssignError(error_msg, "cache policy must be lru, hotness, or decayed");
    return false;
  }
  return true;
}

std::optional<ModelOptions> ParseModelOptions(
    const ext::ParsedOptions& parsed, const ModelOptionDefaults& defaults,
    std::string* error_msg) {
  const auto fail =
      [&](std::string_view message) -> std::optional<ModelOptions> {
    AssignError(error_msg, message);
    return std::nullopt;
  };
  ModelOptions options;
  options.cache_slot_profile = defaults.cache_slot_profile;
  options.ple_shelf_bytes = defaults.ple_shelf_bytes;
  options.prompt_lookup = defaults.prompt_lookup;
  options.reserve_vision_session_bytes = defaults.reserve_vision_session_bytes;
  options.prefetch_layers_ahead = defaults.prefetch_layers_ahead;

  if (const auto* value = ext::FindOption<double>(parsed, "--memory-budget-gb");
      value != nullptr) {
    if (!std::isfinite(*value) || *value < 0.0) {
      return fail(
          "--memory-budget-gb must be a finite, non-negative number of "
          "GiB");
    }
    options.memory_budget_gb = *value;
  }
  if (const auto* value = ext::FindOption<bool>(parsed, "--ssd-stats");
      value != nullptr) {
    options.ssd_stats = *value;
  }
  if (const auto* value = ext::FindOption<double>(parsed, "--cache-prior-bias");
      value != nullptr) {
    if (!std::isfinite(*value) || *value < 0.0 ||
        *value > std::numeric_limits<float>::max()) {
      return fail("--cache-prior-bias must be a finite, non-negative number");
    }
    options.cache_prior_bias = static_cast<float>(*value);
  }
  if (const auto* value =
          ext::FindOption<std::string>(parsed, "--cache-policy");
      value != nullptr) {
    options.cache_policy = *value;
  }
  if (const auto* value =
          ext::FindOption<std::string>(parsed, "--cache-slot-profile");
      value != nullptr) {
    options.cache_slot_profile = *value;
  }
  if (const auto* value =
          ext::FindOption<double>(parsed, "--cache-router-bonus");
      value != nullptr) {
    if (!std::isfinite(*value) ||
        std::abs(*value) > std::numeric_limits<float>::max()) {
      return fail("--cache-router-bonus must be finite");
    }
    options.cache_router_bonus = static_cast<float>(*value);
  }
  const auto uint_option = [&](std::string_view name, std::uint64_t maximum,
                               std::uint32_t* out) -> bool {
    const auto* value = ext::FindOption<std::int64_t>(parsed, name);
    if (value == nullptr) {
      return true;
    }
    if (*value < 0 || static_cast<std::uint64_t>(*value) > maximum) {
      AssignError(error_msg, std::string(name) + " is out of range");
      return false;
    }
    *out = static_cast<std::uint32_t>(*value);
    return true;
  };
  if (!uint_option("--cache-router-bonus-core",
                   std::numeric_limits<std::uint32_t>::max(),
                   &options.cache_router_bonus_core) ||
      !uint_option("--cache-router-bonus-skip-layers",
                   std::numeric_limits<std::uint32_t>::max(),
                   &options.cache_router_bonus_skip_layers) ||
      !uint_option("--shadow-prefetch-streak", 32,
                   &options.shadow_prefetch_streak) ||
      !uint_option("--shadow-prefetch-max-rank", 31,
                   &options.shadow_prefetch_max_rank)) {
    return std::nullopt;
  }
  if (const auto* value =
          ext::FindOption<double>(parsed, "--mtp-verify-acceptance-floor");
      value != nullptr) {
    if (!std::isfinite(*value) || *value < 0.0 || *value > 1.0) {
      return fail("--mtp-verify-acceptance-floor must be finite and in [0, 1]");
    }
    options.mtp_verify_acceptance_floor = static_cast<float>(*value);
  }
  if (defaults.dflash && options.mtp_verify_acceptance_floor != 0.0F) {
    std::cerr << "--mtp-verify-acceptance-floor applies to --speculative mtp; "
                 "ignoring it for dflash2\n";
    options.mtp_verify_acceptance_floor = 0.0F;
  }
  if (const auto* value =
          ext::FindOption<std::int64_t>(parsed, "--ple-shelf-mib");
      value != nullptr) {
    if (*value < 0) {
      return fail("--ple-shelf-mib must be non-negative");
    }
    const auto mib = static_cast<std::uint64_t>(*value);
    if (mib > std::numeric_limits<std::size_t>::max() / (1024 * 1024)) {
      return fail("--ple-shelf-mib is too large");
    }
    options.ple_shelf_bytes = static_cast<std::size_t>(mib) * 1024 * 1024;
  }
  if (const auto* value =
          ext::FindOption<std::int64_t>(parsed, "--prefetch-layers-ahead");
      value != nullptr) {
    if (*value < 1 || *value > 64) {
      return fail("--prefetch-layers-ahead must be between 1 and 64");
    }
    options.prefetch_layers_ahead = static_cast<std::uint32_t>(*value);
  }
  if (const auto* value =
          ext::FindOption<std::string>(parsed, "--dump-routing");
      value != nullptr) {
    options.dump_routing_path = *value;
  }
  if (const auto* value = ext::FindOption<bool>(parsed, "--prompt-lookup");
      value != nullptr) {
    options.prompt_lookup = *value;
  }
  if (!ValidateModelOptions(options, error_msg)) {
    return std::nullopt;
  }
  return options;
}

}  // namespace gufo::models::qwen4exp
