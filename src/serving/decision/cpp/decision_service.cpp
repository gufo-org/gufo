#include "src/serving/decision/cpp/decision_service.hpp"

#include <stdexcept>
#include <utility>

#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {
namespace {

GufoDecisionService* NewService(const std::string& runner_name,
                                const std::string& model_id,
                                const std::vector<std::string>& aliases) {
  const auto names = ServedNameBytes(model_id, aliases);
  return gufo_decision_service_new(names.data(), names.size(),
                                   ServeBytes(runner_name));
}

}  // namespace

DecisionService::DecisionService(GufoDecisionService* service,
                                 std::unique_ptr<ext::DecisionRunner> runner)
    : runner_(std::move(runner)),
      service_(service),
      multimodal_(runner_->Multimodal()) {
  if (!service_)
    throw std::logic_error("Rust decision service failed to start");
}

DecisionService::DecisionService(std::unique_ptr<ext::DecisionRunner> runner,
                                 const std::string& runner_name,
                                 const std::string& model_id,
                                 const std::vector<std::string>& model_aliases)
    : DecisionService(NewService(runner_name, model_id, model_aliases),
                      std::move(runner)) {}

std::string DecisionService::model_id() const {
  ServeSink sink;
  sink.Check(
      gufo_decision_service_model_id(service_.get(), ServeSink::Write, &sink));
  return std::move(sink.items.at(0));
}

std::vector<std::string> DecisionService::model_aliases() const {
  ServeSink sink;
  sink.Check(
      gufo_decision_service_aliases(service_.get(), ServeSink::Write, &sink));
  return std::move(sink.items);
}

bool DecisionService::serves_model(std::string_view name) const {
  return gufo_decision_service_serves(service_.get(), ServeBytes(name));
}

json::Value DecisionService::decide(const json::Value& request) const {
  struct State {
    ext::DecisionRunner& runner;
    const json::Value& request;
    json::Value answer;
    core::ffi::CallbackFailure failure;
  } state{*runner_, request, {}, {}};
  const bool called = gufo_decision_service_run(
      service_.get(),
      [](void* context) noexcept {
        core::ffi::Call<State>(context, [](State& state) {
          state.answer = state.runner.Decide(state.request);
        });
      },
      &state);
  state.failure.Rethrow();
  if (!called)
    throw std::logic_error("Rust decision service failed internally");
  return std::move(state.answer);
}

std::unique_ptr<ext::DecisionRunner> OpenDecisionRunner(
    const ext::DecisionRunnerOptions& options, std::string* text) {
  const auto* provider = ext::ProbeDecisionProvider(options.model_root);
  if (provider == nullptr) {
    *text = "no decision provider claims " + options.model_root;
    return nullptr;
  }
  if (provider->resolve && !provider->resolve(options.model_root, text))
    return nullptr;
  if (provider->create == nullptr) {
    *text =
        "decision provider " + provider->id + " is not available in this build";
    return nullptr;
  }
  auto runner = provider->create(options, text);
  if (runner) {
    *text = runner->ModelId();
    if (text->empty())
      *text = provider->id;
  }
  return runner;
}

std::shared_ptr<DecisionService> CreateDecisionService(
    const ext::DecisionRunnerOptions& options,
    const std::string& served_model_name, std::string* error) {
  std::string text;
  auto runner = OpenDecisionRunner(options, &text);
  if (!runner) {
    *error = std::move(text);
    return nullptr;
  }
  return std::make_shared<DecisionService>(std::move(runner), text,
                                           served_model_name);
}

}  // namespace gufo::server
