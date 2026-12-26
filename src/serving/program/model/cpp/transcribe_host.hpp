#ifndef GUFO_CLI_TRANSCRIBE_HPP_
#define GUFO_CLI_TRANSCRIBE_HPP_

#include "gufo/cli.h"

namespace gufo::cli {

/// The model side of `gufo transcribe`, which src/cli/dispatch runs.
extern const GufoCliTranscribeHost kTranscribeHost;

}  // namespace gufo::cli

#endif  // GUFO_CLI_TRANSCRIBE_HPP_
