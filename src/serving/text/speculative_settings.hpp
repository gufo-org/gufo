#ifndef GUFO_SERVING_TEXT_SPECULATIVE_SETTINGS_HPP_
#define GUFO_SERVING_TEXT_SPECULATIVE_SETTINGS_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "gufo/ext/registry.hpp"
#include "gufo/ext/text.hpp"

namespace gufo::core {
class GgufReader;
}  // namespace gufo::core

namespace gufo::server {

/// The draft settings given on the command line; unset ones take the selected
/// provider's `TextSpeculativeDefaults`.
struct SpeculativeFlags {
  std::optional<std::uint32_t> max_draft_tokens;
  std::optional<std::uint32_t> min_draft_tokens;
  std::optional<std::string> draft_policy;
};

struct SpeculativeSettings {
  std::uint32_t max_draft_tokens{7};
  std::uint32_t min_draft_tokens{1};
  std::string draft_policy;
};

/// The settings `provider` runs `backend` with. Throws std::invalid_argument
/// when it does not accept the given policy or the minimum exceeds the limit.
/// An empty backend (no speculation) resolves to the host's values.
SpeculativeSettings ResolveSpeculativeSettings(
    const ext::TextProvider& provider, std::string_view backend,
    const SpeculativeFlags& flags);

/// The backend a draft model given without `--speculative` selects: "dspark"
/// for `--dspark-model`, else "dflash2" for `--dflash-model`, else "mtp" for
/// `--mtp-model`, else none ("").
std::string ImpliedSpeculativeBackend(const std::string& mtp_model_path,
                                      const std::string& dflash_model_path,
                                      const std::string& dspark_model_path);

/// The configuration a runner loads with for `backend` ("" or "off" disables
/// speculation), drafting from the model the backend's own option names; the
/// draft settings stay the host's until `ApplySpeculativeSettings`. Throws
/// std::invalid_argument for an unknown backend. An empty draft model is kept
/// for every backend: the runner rejects it unless its checkpoint carries its
/// own draft, as `gufo serve` leaves it to the runner.
ext::TextSpeculativeConfig SpeculativeConfigFor(
    std::string_view backend, const std::string& mtp_model_path,
    const std::string& dflash_model_path, const std::string& dspark_model_path);

/// The `--mtp-model` a provider's own drivers get for `backend`: the one given,
/// or, for "mtp" without one, `model_path` itself when its GGUF carries its own
/// MTP block (`<arch>.nextn_predict_layers` set and the first `nextn.eh_proj`
/// tensor present), as `gufo serve` binds it. Otherwise the given (empty) path.
std::string DefaultMtpModelPath(std::string_view backend,
                                const core::GgufReader& reader,
                                const std::string& model_path,
                                const std::string& mtp_model_path);

// The same default for a model given by path, as `gufo serve` has no reader
// open yet: a path that is not a readable GGUF file keeps `mtp_model_path`.
std::string DefaultMtpModelPathForFile(std::string_view backend,
                                       const std::string& model_path,
                                       const std::string& mtp_model_path);

/// Throws std::invalid_argument when `backend` has no draft model. A provider's
/// own drivers read the draft model from the command line, so they require it.
void RequireDraftModel(std::string_view backend,
                       const std::string& mtp_model_path,
                       const std::string& dflash_model_path,
                       const std::string& dspark_model_path);

/// Stores `settings` in `config`, including the DFlash2 policy they name.
void ApplySpeculativeSettings(const SpeculativeSettings& settings,
                              ext::TextSpeculativeConfig* config);

/// The load log's speculation fields, `speculative=... draft_limit=...`, for a
/// model loaded with `config`. `runner_limit` is the runner's own
/// `TextRunnerDescriptor::draft_limit`: with no backend selected, a runner that
/// drafts with the drafter its model package brings reads `package`.
std::string SpeculationLogFields(const ext::TextSpeculativeConfig& config,
                                 std::optional<std::uint32_t> runner_limit);

}  // namespace gufo::server

#endif  // GUFO_SERVING_TEXT_SPECULATIVE_SETTINGS_HPP_
