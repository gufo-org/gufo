#ifndef GUFO_CLI_SERVE_SERVE_REQUEST_HPP_
#define GUFO_CLI_SERVE_SERVE_REQUEST_HPP_

#include <cstdint>

#include "gufo/cli.h"
#include "src/serving/launch/serve_launch.hpp"

// `gufo serve` after the Rust command line (src/cli/dispatch/src/serve)
// parsed it: the request becomes the src/serving/launch configuration.

namespace gufo::cli {

/// The `ServeConfig` of `request`. Values the command line left unset keep
/// the configuration's defaults; strings reach C++ in the native encoding, as
/// the arguments do.
server::ServeConfig ServeConfigOf(const GufoCliServeRequest& request);

/// `GufoCliHost::open_server` and `close_server`. An exception ends the
/// process through std::terminate, which the serve process handlers report,
/// instead of unwinding through Rust.
GufoCliServer* OpenServer(GufoCliRegistry* registry,
                          const GufoCliServeRequest* request,
                          GufoServedModel* served, std::int32_t* exit_code,
                          bool* print_usage) noexcept;
void CloseServer(GufoCliServer* server) noexcept;

/// `GufoCliHost::peers` of the gufo program.
const GufoCliPeersHost& PeersHost() noexcept;

}  // namespace gufo::cli

#endif  // GUFO_CLI_SERVE_SERVE_REQUEST_HPP_
