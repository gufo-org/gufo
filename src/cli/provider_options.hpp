#ifndef GUFO_CLI_PROVIDER_OPTIONS_HPP_
#define GUFO_CLI_PROVIDER_OPTIONS_HPP_

#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/options.hpp"
#include "gufo/ext/registry.hpp"
#include "src/cli/arg_parser.hpp"

namespace gufo::cli {

/// The options providers declare in their manifests for one command, from
/// parsing to delivery to the selected provider.
///
/// Options no core parser owns are registered on the command's parser, listed
/// under "Provider options" and parsed by `ext::ParseOptions`; the selected
/// provider must declare every one given. Declared spellings the command's
/// parser already owns (`--mtp-model`, ...) keep their core handling and are
/// not delivered.
class ProviderOptions {
public:
  /// One declared option as the help lists it.
  struct Described {
    std::string name;
    bool boolean = false;
    std::string value_hint;
    /// The help text and the declaring providers.
    std::string description;
  };

  ProviderOptions(
      const ext::Registry& registry, std::string command,
      ext::Capability capability = ext::Capability::kTextGeneration);
  ProviderOptions(const ProviderOptions&) = delete;
  ProviderOptions& operator=(const ProviderOptions&) = delete;

  /// Registers the declared options on `parser`; call after the core options.
  void Register(ArgParser& parser);
  /// Every declared option in name order, for a parser outside C++ that
  /// skips the spellings it owns and hands back the captured tokens.
  [[nodiscard]] std::vector<Described> Describe() const;
  /// Parses the captured values after `parser.Parse`. Throws
  /// std::invalid_argument for type errors and repeated options. Returns only
  /// explicit provider values, for commands that select a provider separately.
  const ext::ParsedOptions& Parse();
  /// The explicit values for `provider_id`. Throws std::invalid_argument when
  /// a given option belongs to another provider or another command.
  [[nodiscard]] ext::ParsedOptions Select(std::string_view provider_id) const;
  /// The provider option tokens `parser.Parse` captured, as `ext::ParseOptions`
  /// reads them, and the command they were declared for.
  [[nodiscard]] const std::vector<std::string>& tokens() const {
    return tokens_;
  }
  [[nodiscard]] const std::string& command() const { return command_; }

private:
  struct Declared {
    ext::OptionType type;
    std::string help;
    std::vector<std::string> providers;
  };

  const ext::Registry& registry_;
  std::string command_;
  std::map<std::string, Declared, std::less<>> declared_;
  std::vector<std::string> tokens_;
  ext::ParsedOptions values_;
};

}  // namespace gufo::cli

#endif  // GUFO_CLI_PROVIDER_OPTIONS_HPP_
