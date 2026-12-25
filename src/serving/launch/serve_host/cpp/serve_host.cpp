#include "src/serving/launch/serve_host/cpp/serve_host.hpp"

#include <iostream>
#include <stdexcept>
#include <utility>

namespace gufo::server {

GufoServeHost ServeHost::host() {
  using core::ffi::Call;
  return {
      .context = this,
      .parse_provider_options = [](void* context) noexcept -> bool {
        return Call<ServeHost>(context, false, [](ServeHost& self) {
          self.provider_options_ = self.context_.ParseProviderOptions();
          return self.provider_options_.has_value();
        });
      },
      .prepare_server = [](void* context,
                           GufoServeBytes subcommand) noexcept -> bool {
        return Call<ServeHost>(context, false, [&](ServeHost& self) {
          return self.context_.PrepareServerOptions(
              ServeText(subcommand),
              self.hardware_queues_ ? self.hardware_queues_() : 0);
        });
      },
      .check_only = [](void* context) noexcept -> bool {
        return static_cast<ServeHost*>(context)->context_.check_only();
      },
      .print_error =
          [](void* context, GufoServeBytes line) noexcept {
            Call<ServeHost>(context, [&](ServeHost&) {
              std::cerr << ServeText(line) << '\n';
            });
          },
      .load_started =
          [](void* context, GufoServeBytes kind,
             GufoServeBytes artifact) noexcept {
            Call<ServeHost>(context, [&](ServeHost& self) {
              self.load_log_.emplace(std::string(ServeText(kind)),
                                     ServePathOf(artifact));
            });
          },
      .open_runner = [](void* context, GufoServeBytes model,
                        GufoServeWriteFn write,
                        void* write_ctx) noexcept -> GufoServeOpen {
        return Call<ServeHost>(context, GUFO_SERVE_REFUSED,
                               [&](ServeHost& self) {
                                 std::string text;
                                 const auto opened = self.Open(model, &text);
                                 const auto bytes = ServeBytes(text);
                                 write(write_ctx, bytes.data, bytes.len);
                                 return opened;
                               });
      },
      .load_completed =
          [](void* context, GufoServeBytes details, bool gpu_loaded) noexcept {
            Call<ServeHost>(context, [&](ServeHost& self) {
              if (self.load_log_)
                self.load_log_->Complete(ServeText(details), gpu_loaded);
            });
          },
  };
}

const ext::ParsedOptions& ServeHost::provider_options() const {
  static const ext::ParsedOptions kNone;
  return provider_options_ ? *provider_options_ : kNone;
}

GufoServeOpen ServeHost::Open(GufoServeBytes model, std::string* text) {
  auto options = std::exchange(provider_options_, std::nullopt);
  try {
    const bool opened =
        open_(ServePathOf(model),
              options ? std::move(*options) : ext::ParsedOptions{}, text);
    return opened ? GUFO_SERVE_OPENED : GUFO_SERVE_REFUSED;
  } catch (const std::exception& error) {
    load_error_ = std::current_exception();
    *text = error.what();
    return GUFO_SERVE_THREW;
  }
}

ServeResult ServeHost::Stopped(std::int32_t exit_code) const {
  Rethrow();
  if (exit_code == GUFO_SERVE_EXIT_RETHROW) {
    if (load_error_)
      std::rethrow_exception(load_error_);
    throw std::logic_error("Rust serve launch failed internally");
  }
  if (exit_code == GUFO_SERVE_EXIT_USAGE_HELP)
    return ServeResult{.exit_code = 2, .print_usage = true};
  return ServeResult{.exit_code = exit_code};
}

}  // namespace gufo::server
