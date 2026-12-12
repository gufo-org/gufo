#ifndef GUFO_CLI_SPEAK_HPP_
#define GUFO_CLI_SPEAK_HPP_

#include <string>
#include <vector>

#include "gufo/ext/tts.hpp"

namespace gufo::cli {

/// `gufo speak` after its command line was read (src/cli/dispatch):
/// validates the options and runs the speech model's driver; returns the
/// exit code.
[[nodiscard]] int RunSpeak(ext::SpeakOptions o,
                           const std::vector<std::string>& positionals);

}  // namespace gufo::cli

#endif  // GUFO_CLI_SPEAK_HPP_
