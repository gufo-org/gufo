// What a client gets when one of the model calls that prepare a request
// raises: every call, on every route that makes it, with every type of
// exception the routes tell apart.

#include <map>

#include "src/runtime/model/prompt_too_long.hpp"
#include "tests/serving/text/inference_backend_golden_support.hpp"
#include "tests/serving/text/inference_backend_test_support.hpp"

namespace {

/// Raises in the call that `Raise` names, once `skip` such calls passed.
class RaisingRunner final : public ScriptedRunner {
public:
  using ScriptedRunner::ScriptedRunner;

  /// The first PreparePrompt of a request gives none, so the request prepares
  /// again as its reply is read.
  bool prepares_late{false};

  void Raise(std::string_view call, std::size_t skip,
             std::function<void()> raise) {
    const std::lock_guard lock(mutex_);
    prepared_ = false;
    call_ = call;
    skip_ = skip;
    raise_ = std::move(raise);
    raised_ = false;
  }
  [[nodiscard]] bool raised() const {
    const std::lock_guard lock(mutex_);
    return raised_;
  }

  [[nodiscard]] std::string UnsupportedReason(
      const gufo::ext::ChatRequest& request,
      const gufo::sampling::SamplingConfig& sampling) const override {
    Enter("UnsupportedReason");
    return ScriptedRunner::UnsupportedReason(request, sampling);
  }
  [[nodiscard]] gufo::sampling::JsonConstraint::ToolFormat ToolFormat()
      const override {
    Enter("ToolFormat");
    return ScriptedRunner::ToolFormat();
  }
  [[nodiscard]] bool EnforcesToolArguments(
      const gufo::ext::ChatRequest& request) const override {
    Enter("EnforcesToolArguments");
    return ScriptedRunner::EnforcesToolArguments(request);
  }
  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    Enter("Tokenize");
    return ScriptedRunner::Tokenize(text);
  }
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeControl(
      std::string_view) const override {
    Enter("TokenizeControl");
    return {90};
  }
  [[nodiscard]] std::optional<gufo::ext::TextPreparedPrompt> PreparePrompt(
      const gufo::ext::ChatRequest& request) const override {
    Enter("PreparePrompt");
    if (prepares_late && !prepared_.exchange(true))
      return std::nullopt;
    return ScriptedRunner::PreparePrompt(request);
  }
  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const gufo::ext::ChatRequest& request) const override {
    Enter("CountPromptTokens");
    return ScriptedRunner::CountPromptTokens(request);
  }
  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const gufo::ext::ChatRequest&) const override {
    Enter("RenderPrompt");
    return "rendered";
  }
  [[nodiscard]] Phase InitialOutputState(
      const gufo::ext::ChatRequest& request) const override {
    Enter("InitialOutputState");
    return ScriptedRunner::InitialOutputState(request);
  }

private:
  void Enter(std::string_view call) const {
    std::function<void()> raise;
    {
      const std::lock_guard lock(mutex_);
      if (call != call_ || raised_ || skip_-- != 0) {
        return;
      }
      raised_ = true;
      raise = raise_;
    }
    raise();
  }

  mutable std::mutex mutex_;
  std::string call_;
  mutable std::size_t skip_{0};
  std::function<void()> raise_;
  mutable bool raised_{false};
  mutable std::atomic<bool> prepared_{false};
};

struct Route {
  std::string_view name, path, body;
};

#define GUFO_MESSAGES R"("messages":[{"role":"user","content":"1 2"}])"
#define GUFO_SCHEMA R"({"type":"object","properties":{}})"
#define GUFO_CHAT                                                              \
  R"({"model":"scripted",)" GUFO_MESSAGES                                      \
  R"(,"max_tokens":1,"thinking_budget_tokens":3,"tools":[{"type":"function",)" \
  R"("function":{"name":"f","parameters":)" GUFO_SCHEMA "}}]"
#define GUFO_RESPONSES                                                  \
  R"({"model":"scripted","input":"1 2","max_output_tokens":1,"tools":)" \
  R"([{"type":"function","name":"f","parameters":)" GUFO_SCHEMA "}]"
#define GUFO_ANTHROPIC                                                       \
  R"({"model":"scripted",)" GUFO_MESSAGES                                    \
  R"(,"max_tokens":2000,"thinking":{"type":"enabled","budget_tokens":1024})" \
  R"(,"tools":[{"name":"f","input_schema":)" GUFO_SCHEMA "}]"
#define GUFO_COMPLETION R"({"model":"scripted","prompt":"1 2","max_tokens":1)"

constexpr std::array<Route, 14> kRoutes{{
    {"chat", "/v1/chat/completions", GUFO_CHAT "}"},
    {"chat stream", "/v1/chat/completions", GUFO_CHAT R"(,"stream":true})"},
    {"completions", "/v1/completions", GUFO_COMPLETION "}"},
    {"completions stream", "/v1/completions",
     GUFO_COMPLETION R"(,"stream":true})"},
    {"responses", "/v1/responses", GUFO_RESPONSES "}"},
    {"responses stream", "/v1/responses", GUFO_RESPONSES R"(,"stream":true})"},
    {"messages", "/v1/messages", GUFO_ANTHROPIC "}"},
    {"messages stream", "/v1/messages", GUFO_ANTHROPIC R"(,"stream":true})"},
    {"completion", "/completion", R"({"prompt":"1 2","n_predict":1})"},
    {"count chat", "/v1/chat/completions/input_tokens", GUFO_CHAT "}"},
    {"count responses", "/v1/responses/input_tokens", GUFO_RESPONSES "}"},
    {"count messages", "/v1/messages/count_tokens", GUFO_ANTHROPIC "}"},
    {"apply-template", "/apply-template", GUFO_CHAT "}"},
    {"tokenize", "/tokenize", R"({"content":"1 2"})"},
}};

struct Exception {
  std::string_view name;
  std::function<void()> raise;
};

const std::vector<Exception> kExceptions{
    {"TextGenerationError, retryable",
     [] {
       throw TextGenerationError(TextGenerationErrorCode::kMemoryPressure,
                                 "from the model");
     }},
    {"TextGenerationError, final",
     [] {
       throw TextGenerationError(
           TextGenerationErrorCode::kToolChoiceUnsatisfied, "from the model");
     }},
    {"PromptTooLong",
     [] { throw gufo::core::PromptTooLong(9, 8, "from the model"); }},
    {"length_error", [] { throw std::length_error("from the model"); }},
    {"invalid_argument", [] { throw std::invalid_argument("from the model"); }},
    {"runtime_error", [] { throw std::runtime_error("from the model"); }},
    {"int", [] { throw 1; }},
};

/// Status, Retry-After and error of a reply, or of a broken stream's end.
std::string Outcome(const Reply& reply) {
  std::string outcome = std::to_string(reply.status);
  if (const auto retry = reply.header("Retry-After"); !retry.empty())
    outcome += " retry " + retry;
  auto body = gufo::json::Value::object();
  if (reply.header("Content-Type") == "text/event-stream") {
    outcome += " stream";
    if (const auto events = reply.events(); !events.empty())
      body = events.back();
  } else {
    body = reply.json();
  }
  if (const auto* response = body.find("response"))
    body = gufo::json::Value(*response);
  const auto* error = body.find("error");
  return outcome +
         (error != nullptr && !error->is_null() ? " " + error->dump() : " ok");
}

TEST_CASE("ExceptionsOfThePreparingCallsReachEveryRoute") {
  struct Call {
    std::string_view name;
    std::size_t skip{0};
    bool late{false};
  };
  // The routes ask for the initial state first, and again with the prompt.
  const std::vector<Call> calls{
      {"UnsupportedReason"},
      {"ToolFormat"},
      {"EnforcesToolArguments"},
      {"Tokenize"},
      {"TokenizeControl"},
      {"PreparePrompt"},
      {"CountPromptTokens"},
      {"RenderPrompt"},
      {"InitialOutputState"},
      {"InitialOutputState", 1},
      {"UnsupportedReason", 1, true},
      {"PreparePrompt", 1, true},
      {"InitialOutputState", 2, true},
      {"TokenizeControl", 0, true},
  };
  std::ostringstream actual;
  for (const auto& [call, skip, late] : calls) {
    actual << "=== " << call
           << (skip == 0   ? ""
               : skip == 1 ? ", second call"
                           : ", third call")
           << (late ? ", prompt prepared late" : "") << '\n';
    for (const auto& exception : kExceptions) {
      Serve serve;
      const auto runner = std::make_shared<RaisingRunner>(serve.control);
      serve.runner = runner;
      runner->initial = Phase::kReasoning;
      runner->prepares_late = late;
      serve.control->structured_output = true;
      serve.control->max_context = 4096;
      serve.control->stop_after = 2;
      serve.Start();
      // Routes with one outcome share a line, in the order of the table.
      std::vector<std::pair<std::string, std::string>> outcomes;
      for (const auto& route : kRoutes) {
        runner->Raise(call, skip, exception.raise);
        const auto reply = serve.Post(route.path, route.body);
        if (!runner->raised())
          continue;
        const auto outcome = Outcome(reply);
        const auto known = std::ranges::find(
            outcomes, outcome, &std::pair<std::string, std::string>::first);
        if (known == outcomes.end())
          outcomes.emplace_back(outcome, route.name);
        else
          known->second += ", " + std::string(route.name);
      }
      actual << exception.name << '\n';
      for (const auto& [outcome, routes] : outcomes)
        actual << "  " << routes << "\n    " << outcome << '\n';
      // Nothing of the failed requests stays behind.
      runner->Raise("none", 0, {});
      CHECK(serve.Post("/v1/completions", kRoutes[2].body).status == 200);
      CHECK(gufo::server::testing::RequestsProcessing() == 0);
      CHECK(gufo::server::testing::RequestsDeferred() == 0);
    }
  }
  CheckGolden("inference_backend_raise.golden", actual.str());
}

}  // namespace
