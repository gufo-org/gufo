#include "src/serving/launch/serve_host/cpp/serve_host.hpp"

#include <iostream>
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
          return self.context_.PrepareServerOptions(ServeText(subcommand));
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
      .load_completed =
          [](void* context, GufoServeBytes details) noexcept {
            Call<ServeHost>(context, [&](ServeHost& self) {
              if (self.load_log_)
                self.load_log_->Complete(ServeText(details));
            });
          },
  };
}

ext::ParsedOptions ServeHost::TakeProviderOptions() {
  auto options = std::exchange(provider_options_, std::nullopt);
  return options ? std::move(*options) : ext::ParsedOptions{};
}

}  // namespace gufo::server
