// How failures of the scheduler and the model reach a client.

#include "src/runtime/model/prompt_too_long.hpp"
#include "tests/serving/text/inference_backend_test_support.hpp"

namespace {

using Code = TextGenerationErrorCode;

struct Failure {
  Code code;
  int status;
  std::string_view name;
  bool retryable;
};

constexpr std::array<Failure, 11> kFailures{{
    {Code::kQueueFull, 429, "queue_full", true},
    {Code::kClientQueueFull, 429, "client_queue_full", true},
    {Code::kDeadlineExceeded, 408, "deadline_exceeded", true},
    {Code::kOutputLimit, 503, "output_limit", false},
    {Code::kOutputBackpressure, 503, "output_backpressure", true},
    {Code::kSchedulerStopping, 503, "scheduler_stopping", true},
    {Code::kToolChoiceUnsatisfied, 502, "tool_choice_unsatisfied", false},
    {Code::kInsufficientMemory, 503, "insufficient_memory", true},
    {Code::kDeviceLost, 503, "device_lost", false},
    {Code::kInsufficientMemoryPermanent, 507, "insufficient_memory_permanent",
     false},
    {Code::kMemoryPressure, 503, "memory_pressure", true},
}};

const Failure& Expected(Code code) {
  return *std::ranges::find(kFailures, code, &Failure::code);
}

/// The error object of a reply, or of the event that ends a broken stream.
gufo::json::Value ErrorOf(const Reply& reply) {
  auto body = reply.header("Content-Type") == "text/event-stream"
                  ? reply.events().back()
                  : reply.json();
  // Responses ends a stream with `response.failed`.
  if (const auto* response = body.find("response"))
    body = gufo::json::Value(*response);
  const auto* error = body.find("error");
  REQUIRE_MESSAGE(error != nullptr, reply.body);
  return *error;
}

void CheckRefused(const Reply& reply, const Failure& expected) {
  CAPTURE(expected.name);
  CAPTURE(reply.body);
  CHECK(reply.status == expected.status);
  CHECK(ErrorOf(reply).member_str("code") == expected.name);
  CHECK((reply.header("Retry-After") == "1") == expected.retryable);
}

Reply Complete(Serve& serve, std::string_view prompt, std::size_t max_tokens,
               std::string_view headers = {}) {
  const auto& route = kTextRoutes[1];
  return serve.Post(route.path, TextBody(route, prompt, max_tokens), headers);
}

TEST_CASE("ModelFailuresKeepTheirStatusAndCode") {
  Serve serve;
  std::function<void()> fail;
  // Prompts of label 1 fail while prefilling, others while tokenizing.
  serve.control->before_prefill = [&](TextRunnerToken label) {
    if (label == 1 && fail)
      fail();
  };
  serve.Start();
  const auto& route = kTextRoutes[0];
  for (const auto& expected : kFailures) {
    fail = [&] { throw TextGenerationError(expected.code, "from the model"); };
    const auto prefill = serve.Post(route.path, TextBody(route, "1", 1));
    CheckRefused(prefill, expected);
    CHECK(ErrorOf(prefill).member_str("message") == "from the model");
    serve.runner->prepare = fail;
    CheckRefused(serve.Post(route.path, TextBody(route, "2", 1)), expected);
    serve.runner->prepare = nullptr;
  }
  fail = nullptr;
  CHECK(serve.Post(route.path, TextBody(route, "1", 1)).status == 200);
}

TEST_CASE("OtherModelExceptionsAreClassified") {
  Serve serve;
  std::function<void()> fail;
  serve.control->before_prefill = [&](TextRunnerToken) {
    if (fail)
      fail();
  };
  serve.Start();
  struct Case {
    std::function<void()> raise;
    /// While the prompt is prepared; a failure of the engine is always 500.
    int status;
    std::string_view code;
  };
  const std::vector<Case> cases{
      {[] { throw std::runtime_error("broke"); }, 500, "server_exception"},
      {[] { throw std::invalid_argument("broke"); }, 400, "invalid_prompt"},
      {[] { throw gufo::core::PromptTooLong(9, 8, "broke"); }, 400,
       "context_length_exceeded"},
      {[] { throw 1; }, 500, "server_exception"},
  };
  for (const auto& route : std::span(kTextRoutes).first(2)) {
    for (const auto& expected : cases) {
      for (const bool stream : {false, true}) {
        CAPTURE(route.path);
        CAPTURE(expected.code);
        CAPTURE(stream);
        const auto body = TextBody(route, "1", 1, stream);
        // An exception without a message cuts a stream that began.
        if (!stream || &expected != &cases.back()) {
          fail = expected.raise;
          const auto engine = serve.Post(route.path, body);
          // The stream begins when the request is admitted.
          CHECK(engine.status == (stream ? 200 : 500));
          CHECK(ErrorOf(engine).member_str("code") ==
                (stream ? "generation_failed" : "server_exception"));
          CHECK(engine.header("Retry-After").empty());
        }
        fail = nullptr;
        serve.runner->prepare = expected.raise;
        const auto prompt = serve.Post(route.path, body);
        CHECK(prompt.status == expected.status);
        CHECK(ErrorOf(prompt).member_str("code") == expected.code);
        serve.runner->prepare = nullptr;
      }
    }
  }
}

TEST_CASE("FailuresInDecodeEndTheStreamWithTheirCode") {
  Serve serve;
  serve.runner->before_advance = [](TextRunnerToken label, const auto&) {
    if (label == 1)
      throw TextGenerationError(Code::kMemoryPressure, "from the model");
    if (label == 2)
      throw std::runtime_error("broke");
  };
  serve.Start();
  struct Case {
    std::string_view prompt, code, message;
  };
  for (const auto& route : kTextRoutes) {
    for (const auto& [prompt, code, message] :
         {Case{"1", "memory_pressure", "from the model"},
          Case{"2", "generation_failed", "broke"}}) {
      CAPTURE(route.path);
      CAPTURE(code);
      const auto reply =
          serve.Post(route.path, TextBody(route, prompt, 3, true));
      // The first token has left, so the status has too.
      CHECK(reply.status == 200);
      const auto error = ErrorOf(reply);
      CHECK(error.member_str("message") == message);
      if (route.path.starts_with("/v1/c"))
        CHECK(error.member_str("code") == code);
      else if (route.path == "/v1/responses")
        CHECK(error.member_str("code") == "server_error");
    }
    CHECK(serve.Post(route.path, TextBody(route, "3", 3, true))
              .body.find("error\":{") == std::string::npos);
  }
}

TEST_CASE("PromptsLongerThanTheContextAreTheClientsError") {
  Serve serve;
  serve.control->max_context = 4;
  serve.Start();
  for (const auto& route : kTextRoutes) {
    CAPTURE(route.path);
    const auto reply = serve.Post(route.path, TextBody(route, "1 2 3 4", 1));
    CHECK(reply.status == 400);
    const auto message = ErrorOf(reply).member_str("message");
    if (route.path == "/v1/messages")
      CHECK(message == "prompt is too long: 4 tokens > 3 maximum");
    else
      CHECK(message ==
            "prompt has 4 tokens but the context is 4; increase --context or "
            "shorten the conversation");
    CHECK(serve.Post(route.path, TextBody(route, "1 2 3", 1)).status == 200);
  }
}

TEST_CASE("ABackendRefusesOptionsThatNoRouteChecked") {
  Serve serve;
  serve.control->max_context = 4;
  serve.Start();
  struct Case {
    gufo::sampling::SamplingConfig sampling;
    std::vector<std::string> stops;
    std::string message;
  };
  const std::vector<Case> cases{
      {{.top_p = 2.0F}, {}, "sampling top-p must be in [0, 1]"},
      {{.logprobs = 21}, {}, "logprobs must be between 0 and 20"},
      {{}, {""}, "stop sequences must contain 1 to 4096 UTF-8 bytes"},
      {{},
       std::vector<std::string>(65, "x"),
       "too many stop sequences (maximum 64)"},
  };
  for (const auto& [sampling, stops, message] : cases) {
    CAPTURE(message);
    const auto start = [&](std::string_view prompt) {
      (void)serve.backend->start_complete(prompt, 1, sampling, {}, false, false,
                                          "anonymous", stops);
    };
    CHECK_THROWS_WITH_AS(start("1"), message.c_str(), std::invalid_argument);
    CHECK_THROWS_WITH_AS((void)serve.backend->complete("1", 1, sampling, {}, {},
                                                       "anonymous", stops),
                         message.c_str(), std::invalid_argument);
    // A prompt that does not fit is refused for that alone.
    CHECK_THROWS_AS(start("1 2 3 4"), gufo::core::PromptTooLong);
  }
  CHECK(!Prefilled(*serve.control, 1));
  CHECK(Complete(serve, "1", 1).status == 200);
}

TEST_CASE("FullQueuesRefuseByServerAndByClient") {
  Serve serve;
  serve.control->block_advance_label = 1;
  serve.Start({.policy = {.max_pending_requests = 2,
                          .max_pending_requests_per_client = 1}});
  const std::string_view other = "X-Forwarded-For: 10.0.0.2\r\n";
  const std::string_view third = "X-Forwarded-For: 10.0.0.3\r\n";
  std::vector<std::future<Reply>> accepted;
  const auto wait = [&](std::string_view prompt, std::string_view headers) {
    accepted.push_back(
        std::async(std::launch::async, [&serve, prompt, headers] {
          return Complete(serve, prompt, 2, headers);
        }));
  };
  wait("1", {});
  serve.control->WaitForAdvance(1);
  wait("2", {});
  CHECK(Eventually(
      [] { return gufo::server::testing::RequestsDeferred() == 1; }));
  CheckRefused(Complete(serve, "3", 1), Expected(Code::kClientQueueFull));
  wait("4", other);
  CHECK(Eventually(
      [] { return gufo::server::testing::RequestsDeferred() == 2; }));
  CheckRefused(Complete(serve, "5", 1, third), Expected(Code::kQueueFull));
  serve.control->ReleaseAdvance();
  for (auto& reply : accepted)
    CHECK(reply.get().status == 200);
  CHECK(!Prefilled(*serve.control, 3));
  CHECK(!Prefilled(*serve.control, 5));
}

TEST_CASE("SlowRequestsMissTheirDeadline") {
  constexpr std::chrono::milliseconds kTimeout{20};
  Serve serve;
  // The request began before its prefill, so this passes its deadline.
  serve.control->before_prefill = [&](TextRunnerToken label) {
    if (label == 1)
      std::this_thread::sleep_for(kTimeout);
  };
  serve.Start({.policy = {.request_timeout = kTimeout}});
  CheckRefused(Complete(serve, "1", 1), Expected(Code::kDeadlineExceeded));
}

TEST_CASE("OutputPastItsLimitsFails") {
  Serve serve;
  serve.control->output_pieces = {"four", "four"};
  serve.Start({.policy = {.max_output_bytes_per_request = 7}});
  CHECK(Complete(serve, "1", 1).status == 200);
  CheckRefused(Complete(serve, "1", 2), Expected(Code::kOutputLimit));

  Serve buffered;
  buffered.control->output_pieces = {"four", "four"};
  buffered.Start({.policy = {.max_buffered_output_bytes_per_request = 3}});
  // Only a stream buffers its pieces.
  CHECK(Complete(buffered, "1", 2).status == 200);
  const auto& route = kTextRoutes[1];
  const auto reply = buffered.Post(route.path, TextBody(route, "1", 2, true));
  CHECK(ErrorOf(reply).member_str("code") == "output_backpressure");
}

TEST_CASE("RefusalsForMemoryNameTheirSizes") {
  Serve serve;
  serve.control->prompt_state_bytes_per_token = 16;
  serve.control->prompt_admission_budget_bytes = 64;
  serve.Start();
  const auto refused = Complete(serve, "1 2 3 4 5", 1);
  CheckRefused(refused, Expected(Code::kInsufficientMemory));
  const auto error = ErrorOf(refused);
  CHECK(error.member_size("required_bytes") == 80);
  CHECK(error.member_size("remaining_bytes") == 64);
  CHECK(Complete(serve, "1 2 3 4", 1).status == 200);
}

TEST_CASE("SharedStateThatRunsOutStopsTheYoungerRequest") {
  Serve serve;
  serve.control->max_context = 32768;
  // Two sessions share the state of one full context.
  serve.control->shared_full_sessions = 1;
  serve.control->block_advance_label = 1;
  serve.Start({.sessions = 2});
  auto older = std::async(std::launch::async,
                          [&] { return Complete(serve, "1", 32000); });
  serve.control->WaitForAdvance(1);
  auto younger = std::async(std::launch::async,
                            [&] { return Complete(serve, "2", 32000); });
  CHECK(Eventually(
      [] { return gufo::server::testing::RequestsDeferred() == 1; }));
  serve.control->ReleaseAdvance();
  CheckRefused(younger.get(), Expected(Code::kMemoryPressure));
  const auto finished = older.get();
  CHECK(finished.status == 200);
  CHECK(finished.json().find("usage")->member_size("completion_tokens") ==
        32000);
}

TEST_CASE("ALostDeviceFailsEveryLaterRequest") {
  Serve serve;
  serve.control->throw_advance_label = 1;
  serve.Start();
  CHECK(serve.Get("/health").status == 200);
  serve.control->device_usable = false;
  const auto lost = gufo::server::testing::DeviceLostTotal();
  CheckRefused(Complete(serve, "1", 2), Expected(Code::kDeviceLost));
  CHECK(gufo::server::testing::DeviceLostTotal() == lost + 1);
  CheckRefused(Complete(serve, "2", 1), Expected(Code::kDeviceLost));
  CHECK(!Prefilled(*serve.control, 2));
  CHECK(serve.Get("/health").status == 503);
}

}  // namespace
