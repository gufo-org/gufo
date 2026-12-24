#ifndef GUFO_SERVING_LAUNCH_SERVE_HOST_HPP_
#define GUFO_SERVING_LAUNCH_SERVE_HOST_HPP_

// A ServeLaunchContext as the GufoServeHost a Rust launcher calls. It lives
// for one launch: construct it, pass `host()` to the launcher, then call
// `Rethrow()`.
#include <gufo/serve_host.h>

#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>

#include "gufo/ext/options.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"

namespace gufo::server {

/// Loads and keeps a model's runner. True with the runner's own model name in
/// `text`, which may be empty, or false with the reason.
using OpenServeRunner =
    std::function<bool(const std::filesystem::path& model,
                       ext::ParsedOptions options, std::string* text)>;

class ServeHost {
public:
  /// `hardware_queues` finds the hardware queues the model's provider asks for,
  /// 0 for the default. It runs once, right before the server options are set
  /// up, and not after a provider option error: the first HIP call fixes the
  /// queue count, so the provider has to be known by then.
  ServeHost(ServeLaunchContext& context, OpenServeRunner open,
            std::function<std::uint32_t()> hardware_queues = {})
      : context_(context),
        open_(std::move(open)),
        hardware_queues_(std::move(hardware_queues)) {}
  ServeHost(const ServeHost&) = delete;
  ServeHost& operator=(const ServeHost&) = delete;

  /// Valid while this object stays where it is.
  [[nodiscard]] GufoServeHost host();

  /// The parsed provider options, empty when the launcher parsed none. Valid
  /// until the runner opens, which takes them.
  [[nodiscard]] const ext::ParsedOptions& provider_options() const;

  /// Rethrows the first exception of a callback other than one the launcher
  /// was told about.
  void Rethrow() const { failure.Rethrow(); }

  /// The result of a launcher that started no service. Rethrows what the
  /// launcher left to the host.
  [[nodiscard]] ServeResult Stopped(std::int32_t exit_code) const;

  core::ffi::CallbackFailure failure;

private:
  GufoServeOpen Open(GufoServeBytes model, std::string* text);

  ServeLaunchContext& context_;
  OpenServeRunner open_;
  std::function<std::uint32_t()> hardware_queues_;
  std::exception_ptr load_error_;
  std::optional<ext::ParsedOptions> provider_options_;
  std::optional<ModelLoadLog> load_log_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_LAUNCH_SERVE_HOST_HPP_
