#include "src/serving/program/model/cpp/provider_options.hpp"

#include <cstdint>
#include <utility>

#include "src/serving/launch/provider_option_selection.hpp"

namespace gufo::cli {
namespace {

static_assert(static_cast<int>(ext::Capability::kObjectGeneration) ==
              GUFO_CLI_OBJECT_GENERATION_CAPABILITY);
static_assert(static_cast<int>(ext::OptionType::kPath) == GUFO_CLI_OPTION_PATH);

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

}  // namespace

void ReportProviderOptions(const ext::Registry& registry,
                           std::string_view command, void* context,
                           GufoCliProviderOptionFn add) {
  for (const auto& provider : registry.Providers()) {
    for (const auto& option : provider.options) {
      if (!ext::OptionApplies(option, command))
        continue;
      const GufoCliProviderOption declared{
          .provider = Bytes(provider.id),
          .capability = static_cast<GufoCliCapability>(provider.capability),
          .available = provider.available,
          .name = Bytes(option.name),
          .kind = static_cast<GufoCliOptionType>(option.type),
          .help = Bytes(option.help),
      };
      add(context, &declared);
    }
  }
}

ProviderOptions::ProviderOptions(const ext::Registry& registry,
                                 std::string command)
    : registry_(registry), command_(std::move(command)) {}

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
