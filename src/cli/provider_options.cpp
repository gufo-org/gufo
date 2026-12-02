#include "src/cli/provider_options.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "src/serving/launch/provider_option_selection.hpp"

namespace gufo::cli {
namespace {

std::string_view ValueHint(ext::OptionType type) {
  switch (type) {
    case ext::OptionType::kInteger:
      return "N";
    case ext::OptionType::kNumber:
      return "X";
    case ext::OptionType::kPath:
      return "PATH";
    default:
      return "VALUE";
  }
}

}  // namespace

std::vector<ProviderOptions::Described> ProviderOptions::Describe() const {
  std::vector<Described> described;
  for (const auto& [name, declared] : declared_) {
    std::string providers;
    for (const auto& id : declared.providers) {
      providers += (providers.empty() ? "" : ", ") + id;
    }
    const bool boolean = declared.type == ext::OptionType::kBoolean;
    described.push_back(
        {.name = name,
         .boolean = boolean,
         .value_hint = boolean ? "" : std::string(ValueHint(declared.type)),
         .description = declared.help.empty()
                            ? "(" + providers + ")"
                            : declared.help + " (" + providers + ")"});
  }
  return described;
}

ProviderOptions::ProviderOptions(const ext::Registry& registry,
                                 std::string command,
                                 ext::Capability capability)
    : registry_(registry), command_(std::move(command)) {
  // Options for another capability belong to its own command path.
  for (const auto& provider : registry_.Providers()) {
    if (!provider.available || provider.capability != capability) {
      continue;
    }
    for (const auto& option : provider.options) {
      if (!ext::OptionApplies(option, command_)) {
        continue;
      }
      auto& declared = declared_[option.name];
      declared.type = option.type;
      if (declared.help.empty()) {
        declared.help = option.help;
      }
      declared.providers.push_back(provider.id);
    }
  }
}

const ext::ParsedOptions& ProviderOptions::Parse() {
  const std::vector<std::string_view> tokens(tokens_.begin(), tokens_.end());
  values_ = ext::ParseOptions(registry_, command_, tokens);
  return values_;
}

ext::ParsedOptions ProviderOptions::Select(std::string_view provider_id) const {
  return server::SelectProviderOptions(registry_, command_, values_,
                                       provider_id);
}

}  // namespace gufo::cli
