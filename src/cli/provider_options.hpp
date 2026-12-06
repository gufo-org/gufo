#ifndef GUFO_CLI_PROVIDER_OPTIONS_HPP_
#define GUFO_CLI_PROVIDER_OPTIONS_HPP_

#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/options.hpp"
#include "gufo/ext/registry.hpp"

namespace gufo::cli {

/// The options providers declare in their manifests for one command, from
/// parsing to delivery to the selected provider.
///
/// The Rust command line (src/cli/dispatch) lists the options no core option
/// owns under "Provider options" and hands back the tokens given, which
/// `ext::ParseOptions` parses; the selected provider must declare every one
/// given. Declared spellings a command already owns (`--mtp-model`, ...) keep
/// their core handling and are not delivered.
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

  /// Every declared option in name order, for the command line parser, which
  /// skips the spellings it owns and hands back the captured tokens.
  [[nodiscard]] std::vector<Described> Describe() const;
  /// The tokens the command line captured: a bare boolean is `--name`, every
  /// other value `--name=value`.
  void SetTokens(std::vector<std::string> tokens) {
    tokens_ = std::move(tokens);
  }
  /// Parses the tokens. Throws std::invalid_argument for type errors and
  /// repeated options. Returns only explicit provider values, for commands
  /// that select a provider separately.
  const ext::ParsedOptions& Parse();
  /// The explicit values for `provider_id`. Throws std::invalid_argument when
  /// a given option belongs to another provider or another command.
  [[nodiscard]] ext::ParsedOptions Select(std::string_view provider_id) const;
  /// The provider option tokens, as `ext::ParseOptions` reads them, and the
  /// command they were declared for.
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
