#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/cli.h"
#include "gufo/ext/options.hpp"
#include "src/cli/cli_host.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/serving/decision/cpp/decision_service.hpp"

struct GufoCliDecisionService {
  std::shared_ptr<gufo::server::DecisionService> service;
};

namespace {

std::string_view View(GufoCliBytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

GufoCliBytes Bytes(const std::string& text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

void Report(void* context, GufoCliDecisionResultFn result,
            const std::string& output, const std::string& error,
            std::int32_t status) {
  if (result != nullptr)
    result(context, Bytes(output), Bytes(error), status);
}

void ReportTimed(void* context, GufoCliDecisionResultWithTimingFn result,
                 const std::string& output, const std::string& error,
                 std::int32_t status, double milliseconds, bool report_timing) {
  if (result != nullptr)
    result(context, Bytes(output), Bytes(error), status, milliseconds,
           report_timing);
}

}  // namespace

// Creates the engine service and parses its provider options. Request input,
// JSONL framing, timing and process exit policy stay in the Rust command.
GufoCliDecisionService* DecideCreate(GufoCliRegistry* registry,
                                     const GufoCliDecideRequest* request,
                                     void* context,
                                     GufoCliDecisionResultFn result) noexcept {
  gufo::ext::ParsedOptions provider_options;
  try {
    std::vector<std::string> tokens;
    for (std::size_t i = 0; i < request->provider_option_count; ++i)
      tokens.push_back(gufo::cli::Native(request->provider_options[i]));
    std::vector<std::string_view> views;
    views.reserve(tokens.size());
    for (const auto& token : tokens)
      views.push_back(token);
    provider_options =
        gufo::ext::ParseOptions(registry->registry, "decide", views);
  } catch (const std::invalid_argument& exception) {
    Report(context, result, {}, exception.what(), 2);
    gufo::cli::FlushOutput();
    return nullptr;
  } catch (const std::exception& exception) {
    Report(context, result, {}, exception.what(), 1);
    gufo::cli::FlushOutput();
    return nullptr;
  }

  std::string error;
  try {
    auto service = gufo::server::CreateDecisionService(
        {.model_root = gufo::cli::Native(request->model),
         .projector_path = gufo::cli::Native(request->mmproj),
         .maximum_context_tokens = request->context,
         .provider_options = std::move(provider_options)},
        {}, &error);
    if (!service) {
      Report(context, result, {}, error, 1);
      gufo::cli::FlushOutput();
      return nullptr;
    }
    gufo::cli::FlushOutput();
    return new GufoCliDecisionService{std::move(service)};
  } catch (const std::exception& exception) {
    Report(context, result, {}, exception.what(), 1);
    gufo::cli::FlushOutput();
    return nullptr;
  }
}

// Parses and answers one JSON body through the loaded engine service.
void Decide(GufoCliDecisionService* service, GufoCliBytes body, void* context,
            GufoCliDecisionResultWithTimingFn result) noexcept {
  const auto begin = std::chrono::steady_clock::now();
  double milliseconds = 0.0;
  bool report_timing = false;
  try {
    const auto request = gufo::json::parse(std::string(View(body)));
    const auto answer = service->service->decide(request);
    milliseconds = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - begin)
                       .count();
    report_timing = true;
    const auto dumped = answer.dump();
    gufo::cli::FlushOutput();
    ReportTimed(context, result, dumped, {}, 0, milliseconds, report_timing);
  } catch (const std::invalid_argument& exception) {
    gufo::cli::FlushOutput();
    ReportTimed(context, result, {}, exception.what(), 2, milliseconds,
                report_timing);
  } catch (const std::exception& exception) {
    gufo::cli::FlushOutput();
    ReportTimed(context, result, {}, exception.what(), 1, milliseconds,
                report_timing);
  }
}

void DecideClose(GufoCliDecisionService* service) noexcept {
  delete service;
  gufo::cli::FlushOutput();
}
