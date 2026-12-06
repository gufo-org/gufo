#ifndef GUFO_CLI_SERVE_SERVE_REQUEST_HPP_
#define GUFO_CLI_SERVE_SERVE_REQUEST_HPP_

#include "gufo/cli.h"
#include "src/serving/launch/serve_launch.hpp"

// `gufo serve` after the Rust command line (src/cli/dispatch/src/serve)
// parsed it: the request becomes the src/serving/launch configuration.

namespace gufo::cli {

/// The `ServeConfig` of `request`. Values the command line left unset keep
/// the configuration's defaults; without `--host` and `--port`, nonempty
/// `HOST` and a whole-integer `PORT` apply; strings reach C++ in the native
/// encoding, as the arguments do.
server::ServeConfig ServeConfigOf(const GufoCliServeRequest& request);

}  // namespace gufo::cli

#endif  // GUFO_CLI_SERVE_SERVE_REQUEST_HPP_
