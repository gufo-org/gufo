// Clients that leave before their request reaches the scheduler: while the
// model prepares the prompt, and between that and the submission.

#include <semaphore>

#include "tests/serving/text/inference_backend_golden_support.hpp"
#include "tests/serving/text/inference_backend_test_support.hpp"

namespace {

/// Holds the request of label 2 in one of the calls that prepare it.
class HoldingRunner final : public ScriptedRunner {
public:
  enum class Call : std::uint8_t {
    kPrompt,
    /// The prompt again, as a request that got none first waits for its reply.
    kLatePrompt,
    /// The last call before a chat is submitted.
    kToolArguments,
  };

  using ScriptedRunner::ScriptedRunner;

  Call hold{Call::kPrompt};
  mutable std::binary_semaphore entered{0};
  mutable std::binary_semaphore released{0};

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    if (hold == Call::kPrompt)
      Hold(text);
    return ScriptedRunner::Tokenize(text);
  }
  [[nodiscard]] std::optional<gufo::ext::TextPreparedPrompt> PreparePrompt(
      const gufo::ext::ChatRequest& request) const override {
    if (hold == Call::kLatePrompt) {
      const auto& text = request.messages.back().content;
      if (text.starts_with('2') && !asked_.exchange(true))
        return std::nullopt;
      Hold(text);
    }
    return ScriptedRunner::PreparePrompt(request);
  }
  [[nodiscard]] bool EnforcesToolArguments(
      const gufo::ext::ChatRequest& request) const override {
    if (hold == Call::kToolArguments)
      Hold(request.messages.back().content);
    return ScriptedRunner::EnforcesToolArguments(request);
  }

private:
  void Hold(std::string_view text) const {
    if (!text.starts_with('2') || held_.exchange(true))
      return;
    entered.release();
    (void)released.try_acquire_for(kTestTimeout);
  }

  mutable std::atomic<bool> asked_{false};
  mutable std::atomic<bool> held_{false};
};

/// Sends a request whose reply nobody reads.
gufo::net::Socket Send(Serve& serve, const TextRoute& route,
                       std::string_view prompt, std::size_t max_tokens,
                       bool stream) {
  const auto request =
      Serve::Request(route.path, TextBody(route, prompt, max_tokens, stream));
  const auto socket = serve.http->Connect();
  CHECK(gufo::net::SendNoSignal(socket, request.data(), request.size()) ==
        static_cast<std::ptrdiff_t>(request.size()));
  return socket;
}

std::size_t Disconnected(const CapturedLog& log) {
  std::size_t count = 0;
  std::istringstream lines(log.text());
  for (std::string line; std::getline(lines, line);)
    if (line.find(" event=completed ") != std::string::npos &&
        line.find(" outcome=disconnected") != std::string::npos)
      ++count;
  return count;
}

void CheckNeverRuns(HoldingRunner::Call hold, const TextRoute& route,
                    bool stream) {
  using gufo::server::testing::RequestsDeferred;
  using gufo::server::testing::RequestsProcessing;
  CAPTURE(static_cast<int>(hold));
  CAPTURE(route.path);
  CAPTURE(stream);
  const CapturedLog log;
  Serve serve;
  const auto runner = std::make_shared<HoldingRunner>(serve.control);
  runner->hold = hold;
  serve.runner = runner;
  // Another request keeps the only session, so the one that is held cannot
  // run before the server sees that its client left.
  serve.control->max_context = 1U << 20U;
  serve.control->advance_delay_us = 100;
  serve.Start();
  const auto running = Send(serve, route, "1", 1U << 19U, stream);
  CHECK(Eventually([&] { return Prefilled(*serve.control, 1); }));
  const auto leaving = Send(serve, route, "2", 2, stream);
  REQUIRE(runner->entered.try_acquire_for(kTestTimeout));
  CHECK(RequestsDeferred() == 0);
  gufo::net::CloseSocket(leaving);
  runner->released.release();
  CHECK(Eventually([&] { return Disconnected(log) == 1; }));
  CHECK(RequestsDeferred() == 0);
  CHECK(RequestsProcessing() == 1);
  gufo::net::CloseSocket(running);
  CHECK(Eventually([&] { return Disconnected(log) == 2; }));
  // The next request gets the session and its own output.
  const auto reply = serve.Post(route.path, TextBody(route, "5", 2));
  CHECK(reply.status == 200);
  CHECK(reply.body.find("500501") != std::string::npos);
  CHECK(!Prefilled(*serve.control, 2));
}

TEST_CASE("AClientThatLeavesWhileItsPromptIsPreparedNeverRuns") {
  for (const auto& route : kTextRoutes)
    for (const bool stream : {false, true})
      CheckNeverRuns(HoldingRunner::Call::kPrompt, route, stream);
}

TEST_CASE("AClientThatLeavesAPromptPreparedLateNeverRuns") {
  for (const auto& route : kTextRoutes)
    if (route.path != "/v1/completions")
      for (const bool stream : {false, true})
        CheckNeverRuns(HoldingRunner::Call::kLatePrompt, route, stream);
}

TEST_CASE("AClientThatLeavesBeforeTheSubmissionNeverRuns") {
  for (const auto& route : kTextRoutes)
    if (route.path != "/v1/completions")
      for (const bool stream : {false, true})
        CheckNeverRuns(HoldingRunner::Call::kToolArguments, route, stream);
}

// Its options are checked when it is submitted, which it never is.
TEST_CASE("ACancelledCompletionIsNotRefusedForItsOptions") {
  Serve serve;
  serve.Start();
  gufo::sampling::SamplingConfig sampling;
  sampling.temperature = -1;
  const auto result =
      serve.backend->complete("1", 3, sampling, [] { return true; });
  CHECK(result.cancelled);
  CHECK(result.text.empty());
  CHECK_THROWS_AS(serve.backend->complete("1", 3, sampling),
                  std::invalid_argument);
}

}  // namespace
