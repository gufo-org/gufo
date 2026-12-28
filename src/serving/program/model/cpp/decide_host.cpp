// The model behind `gufo decide`: Rust reads the requests, keeps the decision
// service and answers (src/cli/src/decide.rs).
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/cli.h"
#include "gufo/ext/options.hpp"
#include "src/runtime/diagnostics/kfd_refusal.hpp"
#include "src/serving/api/model_service_host.hpp"
#include "src/serving/decision/cpp/decision_runner.hpp"
#include "src/serving/program/model/cpp/cli_host.hpp"

void Decide(GufoCliRegistry* registry, const GufoCliDecideRequest* request,
            void* context, GufoCliDecisionRunFn run, GufoCliOut out) noexcept {
  int refused = 2;
  try {
    const auto tokens = gufo::cli::Strings(request->provider_options,
                                           request->provider_option_count);
    const std::vector<std::string_view> views(tokens.begin(), tokens.end());
    auto options = gufo::ext::ParseOptions(registry->registry, "decide", views);
    refused = 1;
    gufo::diagnostics::LogKfdMapRefusal();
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
      gufo::cli::Fail(out, 1, text);
    }
  } catch (const std::invalid_argument& exception) {
    gufo::cli::Fail(out, refused, exception.what());
  } catch (const std::exception& exception) {
    gufo::cli::Fail(out, 1, exception.what());
  }
  gufo::cli::FlushOutput();
}
