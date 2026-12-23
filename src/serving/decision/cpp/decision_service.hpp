#ifndef GUFO_SERVING_DECISION_DECISION_SERVICE_HPP_
#define GUFO_SERVING_DECISION_DECISION_SERVICE_HPP_

#include <gufo/decision.h>

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/decision.hpp"
#include "src/formats/json/cpp/json.hpp"

namespace gufo::server {

/// Serves one decision model: its runner, and the Rust service
/// (gufo-decision) that holds its names and gives requests their turns.
class DecisionService {
public:
  /// Takes a service from gufo_decision_launch.
  DecisionService(GufoDecisionService* service,
                  std::unique_ptr<ext::DecisionRunner> runner);
  /// `runner_name` is the primary name when `model_id` is empty.
  DecisionService(std::unique_ptr<ext::DecisionRunner> runner,
                  const std::string& runner_name,
                  const std::string& model_id = {},
                  const std::vector<std::string>& model_aliases = {});

  [[nodiscard]] std::string model_id() const;
  /// Additional IDs accepted from requests; `model_id` stays primary in
  /// listings and responses (#957).
  [[nodiscard]] std::vector<std::string> model_aliases() const;
  /// True for the primary ID or a configured alias.
  [[nodiscard]] bool serves_model(std::string_view name) const;
  [[nodiscard]] bool multimodal() const { return multimodal_; }

  /// The Rust service and the model, which the HTTP route uses.
  [[nodiscard]] const GufoDecisionService* service() const noexcept {
    return service_.get();
  }
  [[nodiscard]] ext::DecisionRunner* runner() const noexcept {
    return runner_.get();
  }

  /// Answers one request once no other runs. Throws std::invalid_argument
  /// for rejected requests.
  [[nodiscard]] json::Value decide(const json::Value& request) const;

private:
  struct Free {
    void operator()(GufoDecisionService* service) const noexcept {
      gufo_decision_service_free(service);
    }
  };
  std::unique_ptr<ext::DecisionRunner> runner_;
  std::unique_ptr<GufoDecisionService, Free> service_;
  bool multimodal_;
};

/// Resolves the decision provider for options.model_root and loads its
/// runner. `text` receives the runner's name, or the reason when no provider
/// claims the model or loading fails.
std::unique_ptr<ext::DecisionRunner> OpenDecisionRunner(
    const ext::DecisionRunnerOptions& options, std::string* text);

/// The service of `gufo decide`. Null with an error when the runner does not
/// open.
std::shared_ptr<DecisionService> CreateDecisionService(
    const ext::DecisionRunnerOptions& options,
    const std::string& served_model_name, std::string* error);

}  // namespace gufo::server

#endif  // GUFO_SERVING_DECISION_DECISION_SERVICE_HPP_
