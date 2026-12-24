// The model behind `gufo decide`: Rust reads the requests, keeps the decision
// service and answers (src/cli/dispatch/src/decide.rs).
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/cli.h"
#include "gufo/ext/options.hpp"
#include "src/cli/cli_host.hpp"
#include "src/serving/api/model_service_host.hpp"
#include "src/serving/decision/cpp/decision_service.hpp"

void Decide(GufoCliRegistry* registry, const GufoCliDecideRequest* request,
            void* context, GufoCliDecisionRunFn run,
            GufoCliDecisionErrorFn error) noexcept {
  const auto fail = [&](const std::string& message, std::int32_t status) {
    error(
        context,
        {reinterpret_cast<const std::uint8_t*>(message.data()), message.size()},
        status);
  };
  int refused = 2;
  try {
    const auto tokens = gufo::cli::Strings(request->provider_options,
                                           request->provider_option_count);
    const std::vector<std::string_view> views(tokens.begin(), tokens.end());
    auto options = gufo::ext::ParseOptions(registry->registry, "decide", views);
    refused = 1;
    std::string text;
    const auto runner = gufo::server::OpenDecisionRunner(
        {.model_root = gufo::cli::Native(request->model),
         .projector_path = gufo::cli::Native(request->mmproj),
         .maximum_context_tokens = request->context,
         .provider_options = std::move(options)},
        &text);
    gufo::cli::FlushOutput();
    if (runner) {
      const auto table = gufo::server::DecisionHost(runner.get());
      run(context, &table);
    } else {
      fail(text, 1);
    }
  } catch (const std::invalid_argument& exception) {
    fail(exception.what(), refused);
  } catch (const std::exception& exception) {
    fail(exception.what(), 1);
  }
  gufo::cli::FlushOutput();
}
