#ifndef GUFO_CLI_PROVIDER_OPTIONS_HPP_
#define GUFO_CLI_PROVIDER_OPTIONS_HPP_

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/cli.h"
#include "gufo/ext/options.hpp"
#include "gufo/ext/registry.hpp"

namespace gufo::cli {

/// Reports each declaration of every provider that applies to `command`
/// (`GufoCliHost::provider_options`). The Rust command line
/// (src/cli/dispatch/src/provider.rs) selects and describes them.
void ReportProviderOptions(const ext::Registry& registry,
                           std::string_view command, void* context,
                           GufoCliProviderOptionFn add);

/// The provider options given for one command, from the tokens to delivery to
/// the selected provider.
///
/// The Rust command line lists the options no core option owns under
/// "Provider options" and hands back the tokens given, which
/// `ext::ParseOptions` parses; the selected provider must declare every one
/// given. Declared spellings a command already owns (`--mtp-model`, ...) keep
/// their core handling and are not delivered.
class ProviderOptions {
public:
  ProviderOptions(const ext::Registry& registry, std::string command);
  ProviderOptions(const ProviderOptions&) = delete;
  ProviderOptions& operator=(const ProviderOptions&) = delete;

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
  const ext::Registry& registry_;
  std::string command_;
  std::vector<std::string> tokens_;
  ext::ParsedOptions values_;
};

}  // namespace gufo::cli

#endif  // GUFO_CLI_PROVIDER_OPTIONS_HPP_
