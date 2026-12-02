#ifndef GUFO_SERVING_LAUNCH_PROVIDER_OPTION_SELECTION_HPP_
#define GUFO_SERVING_LAUNCH_PROVIDER_OPTION_SELECTION_HPP_

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>

#include "gufo/ext/options.hpp"
#include "gufo/ext/registry.hpp"

namespace gufo::server {

/// The explicit provider option `values` given to `command`, for the provider
/// `provider_id`. Throws std::invalid_argument when a given option belongs to
/// another provider or another command. Header-only, so the CLI's option
/// parser can share it without linking the serving libraries.
inline ext::ParsedOptions SelectProviderOptions(
    const ext::Registry& registry, std::string_view command,
    const ext::ParsedOptions& values, std::string_view provider_id) {
  if (values.empty()) {
    return {};
  }
  const auto providers = registry.Providers();
  const auto found =
      std::ranges::find(providers, provider_id, &ext::ProviderInfo::id);
  if (found == providers.end()) {
    throw std::invalid_argument("provider " + std::string(provider_id) +
                                " does not support " + values.begin()->first +
                                " for " + std::string(command));
  }
  ext::ValidateSelectedOptions(registry, command, *found, values);
  return values;
}

}  // namespace gufo::server

#endif  // GUFO_SERVING_LAUNCH_PROVIDER_OPTION_SELECTION_HPP_
