#ifndef GUFO_SERVING_LAUNCH_SERVE_HOST_HPP_
#define GUFO_SERVING_LAUNCH_SERVE_HOST_HPP_

// A ServeLaunchContext as the GufoServeHost a Rust launcher calls. It lives
// for one launch: construct it, pass `host()` to the launcher, then call
// `Rethrow()`.
#include <gufo/serve_host.h>

#include <optional>

#include "gufo/ext/options.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"

namespace gufo::server {

class ServeHost {
public:
  explicit ServeHost(ServeLaunchContext& context) : context_(context) {}
  ServeHost(const ServeHost&) = delete;
  ServeHost& operator=(const ServeHost&) = delete;

  /// Valid while this object stays where it is.
  [[nodiscard]] GufoServeHost host();

  /// The parsed provider options, for the runner; empty before the launcher
  /// parsed them.
  ext::ParsedOptions TakeProviderOptions();

  /// Rethrows the first exception of a callback.
  void Rethrow() const { failure.Rethrow(); }

  /// Also guards the launcher's own callbacks.
  core::ffi::CallbackFailure failure;

private:
  ServeLaunchContext& context_;
  std::optional<ext::ParsedOptions> provider_options_;
  std::optional<ModelLoadLog> load_log_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_LAUNCH_SERVE_HOST_HPP_
