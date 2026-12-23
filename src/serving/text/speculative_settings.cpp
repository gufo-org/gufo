#include "src/serving/text/speculative_settings.hpp"

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::server {
namespace {

/// The host's settings for a backend no provider declares.
ext::TextSpeculativeDefaults HostDefaults(std::string_view backend) {
  ext::TextSpeculativeDefaults defaults{.backend = std::string(backend)};
  if (backend == "dflash2") {
    defaults.draft_policies = {"fixed", "adaptive"};
  }
  return defaults;
}

ext::TextSpeculativeDefaults DefaultsFor(const ext::TextProvider& provider,
                                         std::string_view backend) {
  const auto found = std::ranges::find(provider.speculative_defaults, backend,
                                       &ext::TextSpeculativeDefaults::backend);
  return found != provider.speculative_defaults.end() ? *found
                                                      : HostDefaults(backend);
}

bool Accepts(const ext::TextSpeculativeDefaults& defaults,
             std::string_view policy) {
  return std::ranges::find(defaults.draft_policies, policy) !=
         defaults.draft_policies.end();
}

void CheckRange(std::uint32_t max_draft_tokens,
                std::uint32_t min_draft_tokens) {
  if (min_draft_tokens > max_draft_tokens) {
    throw std::invalid_argument("min-draft-tokens cannot exceed draft-tokens");
  }
}

}  // namespace

SpeculativeSettings ResolveSpeculativeSettings(
    const ext::TextProvider& provider, std::string_view backend,
    const SpeculativeFlags& flags) {
  const auto defaults =
      backend.empty() ? HostDefaults(backend) : DefaultsFor(provider, backend);
  SpeculativeSettings settings{
      .max_draft_tokens =
          flags.max_draft_tokens.value_or(defaults.max_draft_tokens),
      .min_draft_tokens =
          flags.min_draft_tokens.value_or(defaults.min_draft_tokens),
      .draft_policy = flags.draft_policy.value_or(defaults.draft_policy),
  };
  if (flags.draft_policy &&
      (backend.empty() || !Accepts(defaults, *flags.draft_policy))) {
    throw std::invalid_argument(
        "provider " + provider.id + " does not support --draft-policy " +
        *flags.draft_policy + " for --speculative " + std::string(backend));
  }
  CheckRange(settings.max_draft_tokens, settings.min_draft_tokens);
  return settings;
}

std::string ImpliedSpeculativeBackend(const std::string& mtp_model_path,
                                      const std::string& dflash_model_path,
                                      const std::string& dspark_model_path) {
  if (!dspark_model_path.empty())
    return "dspark";
  if (!dflash_model_path.empty())
    return "dflash2";
  if (!mtp_model_path.empty())
    return "mtp";
  return "";
}

ext::TextSpeculativeConfig SpeculativeConfigFor(
    std::string_view backend, const std::string& mtp_model_path,
    const std::string& dflash_model_path,
    const std::string& dspark_model_path) {
  ext::TextSpeculativeConfig config;
  if (backend.empty() || backend == "off") {
    config.off = backend == "off";
    return config;
  }
  if (backend == "mtp") {
    config.backend = ext::TextSpeculativeBackend::kMtp;
    config.draft_model_path = mtp_model_path;
  } else if (backend == "dflash2") {
    config.backend = ext::TextSpeculativeBackend::kDFlash;
    config.draft_model_path = dflash_model_path;
  } else if (backend == "dspark") {
    config.backend = ext::TextSpeculativeBackend::kDSpark;
    config.draft_model_path = dspark_model_path;
  } else {
    throw std::invalid_argument("speculative backend '" + std::string(backend) +
                                "' is not supported");
  }
  return config;
}

std::string DefaultMtpModelPath(std::string_view backend,
                                const core::GgufReader& reader,
                                const std::string& model_path,
                                const std::string& mtp_model_path) {
  if (backend != "mtp" || !mtp_model_path.empty())
    return mtp_model_path;
  const auto architecture = reader.GetMetadataString("general.architecture");
  if (!architecture || architecture->empty())
    return mtp_model_path;
  const std::string prefix = std::string(*architecture) + ".";
  const auto blocks = reader.GetMetadataUint32(prefix + "block_count");
  const auto nextn =
      reader.GetMetadataUint32(prefix + "nextn_predict_layers").value_or(0);
  if (!blocks || nextn == 0 || nextn >= *blocks)
    return mtp_model_path;
  // The MTP blocks are the last `nextn` blocks of the checkpoint.
  const std::string first_head =
      "blk." + std::to_string(*blocks - nextn) + ".nextn.eh_proj.weight";
  return reader.FindTensor(first_head) != nullptr ? model_path : mtp_model_path;
}

std::string DefaultMtpModelPathForFile(std::string_view backend,
                                       const std::string& model_path,
                                       const std::string& mtp_model_path) {
  if (backend != "mtp" || !mtp_model_path.empty())
    return mtp_model_path;
  std::error_code ec;
  if (!std::filesystem::is_regular_file(model_path, ec))
    return mtp_model_path;
  const auto reader = core::GgufReader::OpenFile(model_path);
  if (!reader)
    return mtp_model_path;
  return DefaultMtpModelPath(backend, *reader, model_path, mtp_model_path);
}

void RequireDraftModel(std::string_view backend,
                       const std::string& mtp_model_path,
                       const std::string& dflash_model_path,
                       const std::string& dspark_model_path) {
  const auto config = SpeculativeConfigFor(
      backend, mtp_model_path, dflash_model_path, dspark_model_path);
  if (config.backend == ext::TextSpeculativeBackend::kDisabled ||
      !config.draft_model_path.empty()) {
    return;
  }
  if (backend == "mtp") {
    throw std::invalid_argument(
        "MTP requires --mtp-model PATH: this GGUF carries no MTP block of "
        "its own. Pass the model's separate MTP draft GGUF.");
  }
  throw std::invalid_argument(backend == "dflash2"
                                  ? "DFlash2 requires --dflash-model"
                                  : "DSpark requires --dspark-model");
}

void ApplySpeculativeSettings(const SpeculativeSettings& settings,
                              ext::TextSpeculativeConfig* config) {
  config->max_draft_tokens = settings.max_draft_tokens;
  config->min_draft_tokens = settings.min_draft_tokens;
  config->draft_policy = settings.draft_policy;
  if (config->backend == ext::TextSpeculativeBackend::kDFlash) {
    config->dflash_policy =
        ext::ParseTextDFlashDraftPolicy(settings.draft_policy);
  }
}

std::string SpeculationLogFields(const ext::TextSpeculativeConfig& config,
                                 std::optional<std::uint32_t> runner_limit) {
  std::string backend = "off";
  switch (config.backend) {
    case ext::TextSpeculativeBackend::kDFlash:
      backend = "dflash2";
      break;
    case ext::TextSpeculativeBackend::kDSpark:
      backend = "dspark";
      break;
    case ext::TextSpeculativeBackend::kMtp:
      backend = "mtp";
      break;
    case ext::TextSpeculativeBackend::kDisabled:
      if (runner_limit.value_or(0) != 0)
        backend = "package";
      break;
  }
  return "speculative=" + backend + " draft_limit=" +
         std::to_string(runner_limit.value_or(config.max_draft_tokens)) +
         (config.draft_policy.empty() ? std::string()
                                      : " draft_policy=" + config.draft_policy);
}

}  // namespace gufo::server
