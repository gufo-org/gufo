#include "tests/serving/text/text_generation_scheduler_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("TestIdlePrefillUsesBulkWorkUnit") {
  auto control = std::make_shared<FakeControl>();
  auto scheduler = MakeScheduler(control, 1, 2);

  const auto result = scheduler->Submit({7, 70, 71, 72, 73}, 2, 0.0F).Wait();

  const auto events = control->Events();
  Expect(events.front().kind == EventKind::kPrefill &&
             events.front().label == 7 && events.front().count == 5,
         "decode-idle prefill consumes the complete prompt");
  Expect(result.prefill_chunks == 1 && result.prefill_tokens == 5,
         "decode-idle prefill metrics report one bulk work unit");
  Expect(result.active_decode_prefill_chunks == 0,
         "decode-idle prefill is not counted as active-decode work");
  Expect(result.requested_logical_concurrency == 1 &&
             result.physical_execution_width == 1 &&
             result.execution_plan == "serial-c1",
         "C=1 telemetry reports immediate serial dispatch");
}

TEST_CASE("TestRunnerCanSkipUnusedFinalAdvance") {
  auto control = std::make_shared<FakeControl>();
  control->final_token_advance_required = false;
  auto scheduler = MakeScheduler(control, 1);

  const auto result = scheduler->Submit({7}, 2, 0.0F).Wait();
  Expect(result.tokens == ExpectedTokens(7, 2),
         "skipped final advance preserves emitted tokens");

  std::size_t advances = 0;
  for (const auto& event : control->Events()) {
    if (event.kind == EventKind::kAdvance && event.label == 7) {
      ++advances;
    }
  }
  Expect(advances == 1,
         "runner skips the unused frontier computation after the final token");
}

// A retained frontier covers a capped reply in both decode modes, so the next
// turn continues the same executed history and prefills only its own tokens.
TEST_CASE("TestRetainedCappedReplyExecutesFinalToken") {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->final_token_advance_required = false;
    control->multi_token_decode = multi;
    control->snapshots = true;
    auto scheduler = MakeScheduler(control, 1);

    const auto capped = scheduler->Submit({7, 70}, 2, 0.0F).Wait();
    Expect(capped.tokens == ExpectedTokens(7, 2) &&
               capped.finish_reason == Finish::kLength,
           "a capped request emits its complete token budget");
    std::size_t advances = 0;
    for (const auto& event : control->Events()) {
      if (event.kind == EventKind::kAdvance && event.label == 7) {
        ++advances;
      }
    }
    Expect(advances == 2,
           "a retained capped request executes each emitted token once");

    const auto next = scheduler->Submit({7, 70, 700, 701, 71}, 1, 0.0F).Wait();
    Expect(next.cache_hit && next.cached_prompt_tokens == 4 &&
               next.prefill_tokens == 1,
           "the next turn reuses the complete capped reply");
  }
}

TEST_CASE("TestRunnerCanReuseExactIncrementalText") {
  auto control = std::make_shared<FakeControl>();
  control->incremental_text_is_exact = true;
  auto scheduler = MakeScheduler(control, 1);

  const auto result = scheduler->Submit({7}, 2, 0.0F).Wait();
  Expect(result.text == "700701",
         "exact incremental pieces form the final response text");
  Expect(control->decode_calls.load(std::memory_order_relaxed) == 0,
         "exact incremental text avoids duplicate final decoding");
}

// An armed `--trace` records each finished request under the HTTP request id
// bound where it was submitted: the prompt as the runner decodes it, the
// effective limits and sampling, the cache outcome and the raw output.
TEST_CASE("TestGenerationTraceRecordsPromptAndOutput") {
  namespace fs = std::filesystem;
  using gufo::server::Trace;
  auto control = std::make_shared<FakeControl>();
  control->incremental_text_is_exact = true;
  auto scheduler = MakeScheduler(control, 1);
  (void)scheduler->Submit({7}, 2, 0.0F).Wait();
  Expect(control->decode_calls.load(std::memory_order_relaxed) == 0,
         "an unarmed trace decodes no prompt");

  const auto path = fs::temp_directory_path() /
                    ("gufo-scheduler-trace-" +
                     std::to_string(gufo::platform::ProcessId()) + ".jsonl");
  fs::remove(path);
  Expect(!Trace::Open(path.string()).has_value(), "trace file opens");
  gufo::sampling::SamplingConfig sampling;
  sampling.temperature = 0.7F;
  sampling.top_k = 4;
  sampling.seed = 9;
  TextGenerationScheduler::Result result;
  {
    const Trace::RequestScope scope("r42");
    result = scheduler->Submit({7, 8}, 2, sampling).Wait();
  }
  Expect(control->decode_calls.load(std::memory_order_relaxed) == 1,
         "an armed trace decodes the prompt once");
  control->throw_advance_label = 9;
  bool failed = false;
  {
    const Trace::RequestScope scope("r43");
    try {
      (void)scheduler->Submit({9}, 2, sampling).Wait();
    } catch (const std::runtime_error&) {
      failed = true;
    }
  }
  control->throw_advance_label = std::nullopt;
  control->eos_after = 0;
  {
    const Trace::RequestScope scope("r44");
    (void)scheduler->Submit({5}, 2, sampling).Wait();
  }
  control->throw_held_text_label = 6;
  try {
    (void)scheduler->Submit({6}, 2, sampling).Wait();
    failed = false;
  } catch (const std::runtime_error&) {
  }
  Trace::Close();
  Expect(failed, "the injected runner failures reach the consumer");

  std::vector<gufo::json::Value> records;
  {
    std::ifstream input(path);
    for (std::string line; std::getline(input, line);) {
      records.push_back(gufo::json::parse(line));
    }
  }
  fs::remove(path);
  Expect(records.size() == 4, "one generation record per request");
  const auto& record = records.front();
  Expect(record.member_str("event") == "generation" &&
             record.member_str("request") == "r42",
         "the record names the bound HTTP request");
  Expect(record.member_str("prompt") == "7,8",
         "the prompt is recorded as the runner decodes it");
  Expect(!result.text.empty() && record.member_str("output") == result.text,
         "the output is the generated text before transport parsing");
  Expect(record.member_size("max_tokens") == 2 &&
             record.member_size("prompt_tokens") == 2 &&
             record.member_size("generated_tokens") == result.tokens.size(),
         "the record carries the effective limits and counts");
  const auto* recorded_sampling = record.find("sampling");
  Expect(recorded_sampling != nullptr &&
             recorded_sampling->find("temperature")->as_double() == 0.7 &&
             recorded_sampling->member_size("top_k") == 4 &&
             recorded_sampling->member_size("seed") == 9 &&
             !recorded_sampling->find("constrained")->as_bool(),
         "the record carries the effective sampling");
  Expect(record.member_str("cache") == "miss" &&
             record.member_str("finish") == "length" &&
             record.find("error") == nullptr,
         "the record carries the cache outcome and finish");
  Expect(record.find("stop_token") == nullptr,
         "a response cut by its limit has no stop token");
  Expect(records[2].member_str("finish") == "stop" &&
             records[2].member_size("stop_token") == 77,
         "a stopped one records which token ended it");
  Expect(records[3].member_str("error") == "injected held text failure" &&
             records[3].find("stop_token") == nullptr,
         "one that fails after its stop token records the failure alone");
  const auto& failure = records[1];
  Expect(failure.member_str("request") == "r43" &&
             failure.member_str("prompt") == "9" &&
             failure.member_str("error") == "injected scheduler runner failure",
         "a failed request still records its prompt and the failure");
}

TEST_CASE("TestMultiTokenDecodePublishesDraftMetricsAndDisablesPrefixReuse") {
  auto control = std::make_shared<FakeControl>();
  control->incremental_prefill = false;
  control->multi_token_decode = true;
  control->prefix_reuse = false;
  auto scheduler = MakeScheduler(control, 1);

  const auto first = scheduler->Submit({7}, 5, 0.0F).Wait();
  Expect(first.tokens == ExpectedTokens(7, 5),
         "multi-token decode preserves the generated trajectory");
  Expect(first.draft_rounds == 2 && first.draft_tokens == 7 &&
             first.draft_accepted_tokens == 5,
         "multi-token decode reports accumulated draft statistics");
  Expect(!first.cache_hit,
         "multi-token state starts without continuation reuse");
  control->WaitForInvalidations(1);

  const auto second = scheduler->Submit({7, 70}, 2, 0.0F).Wait();
  Expect(!second.cache_hit,
         "runner-disabled prefix reuse cannot retain speculative state");
}

// #1774: a runner without multi-token decode takes multi-token steps only for
// constrained requests decoding alone; others keep one-token steps.
TEST_CASE("TestConstrainedMultiTokenDecodeRoutesConstrainedRequests") {
  auto control = std::make_shared<FakeControl>();
  control->structured_output = true;
  control->constrained_multi_token_decode = true;
  // The fake decodes 100, 101, ... after prompt {1}: spell "{}".
  control->constraint_pieces = {{100, "{"}, {101, "}"}};
  auto scheduler = MakeScheduler(control, 1);
  gufo::sampling::SamplingConfig constrained;
  constrained.constraint = scheduler->runner().BindConstraint(
      gufo::sampling::JsonConstraint::Compile(
          gufo::json::parse(
              R"({"type":"object","properties":{},"additionalProperties":false})"),
          false));

  const auto greedy = scheduler->Submit({1}, 2, constrained).Wait();
  Expect(greedy.tokens == ExpectedTokens(1, 2),
         "constrained multi-token steps keep the trajectory");
  Expect(greedy.draft_rounds == 1,
         "a greedy constrained request decodes through DecodeStep");

  const auto plain = scheduler->Submit({1}, 2, 0.0F).Wait();
  Expect(plain.tokens == ExpectedTokens(1, 2) && plain.draft_rounds == 0,
         "an unconstrained request keeps one-token steps");

  auto sampled = constrained;
  sampled.temperature = 0.7F;
  sampled.seed = 3;
  const auto drawn = scheduler->Submit({1}, 2, sampled).Wait();
  Expect(drawn.tokens == ExpectedTokens(1, 2) && drawn.draft_rounds == 1,
         "a sampled constrained request decodes through DecodeStep");
  sampled.constraint = nullptr;
  const auto free = scheduler->Submit({1}, 2, sampled).Wait();
  Expect(free.tokens == ExpectedTokens(1, 2) && free.draft_rounds == 0,
         "a sampled unconstrained request keeps one-token steps");
}

// Constrained requests' multi-token steps publish their previewed first
// tokens, then wait for their prompt snapshots; the plain batched step that
// resumes them together advances those tokens without publishing them again.
TEST_CASE("TestPreviewedTokensJoinPlainBatch") {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->structured_output = true;
  control->constrained_multi_token_decode = true;
  control->preview_first_token = true;
  control->supports_batched_advance = true;
  control->constraint_pieces = {{100, "{"}, {101, "}"}, {200, "{"}, {201, "}"}};
  // Both complete-prompt captures (after the previews) wait for the test.
  std::counting_semaphore<2> entered(0), release(0);
  std::atomic<unsigned> held{0};
  control->snapshot_callback = [&] {
    if (control->previews.load() != 0 && held.fetch_add(1) < 2) {
      entered.release();
      release.acquire();
    }
  };
  auto scheduler = MakeScheduler(control, 2, 2);
  gufo::sampling::SamplingConfig constrained;
  constrained.constraint = scheduler->runner().BindConstraint(
      gufo::sampling::JsonConstraint::Compile(
          gufo::json::parse(
              R"({"type":"object","properties":{},"additionalProperties":false})"),
          false));

  auto a = scheduler->Submit({1, 10}, 2, constrained);
  auto b = scheduler->Submit({2, 20}, 2, constrained);
  Expect(entered.try_acquire_for(kTestTimeout) &&
             entered.try_acquire_for(kTestTimeout),
         "both captures start after their previews");
  release.release(2);
  const auto ra = a.Wait();
  const auto rb = b.Wait();
  Expect(ra.tokens == ExpectedTokens(1, 2) && rb.tokens == ExpectedTokens(2, 2),
         "each previewed token is published once");
}

// As above, with a previewed stop: the preview already published its terminal
// logprobs, so the plain batch completes the request without publishing them
// again.
TEST_CASE("TestPreviewedStopsJoinPlainBatch") {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->structured_output = true;
  control->constrained_multi_token_decode = true;
  control->preview_first_token = true;
  control->supports_batched_advance = true;
  control->stop_after = 0;
  std::counting_semaphore<2> entered(0), release(0);
  std::atomic<unsigned> held{0};
  control->snapshot_callback = [&] {
    if (control->previews.load() != 0 && held.fetch_add(1) < 2) {
      entered.release();
      release.acquire();
    }
  };
  auto scheduler = MakeScheduler(control, 2, 2);
  gufo::sampling::SamplingConfig constrained;
  constrained.logprobs = 2;
  constrained.constraint = scheduler->runner().BindConstraint(
      gufo::sampling::JsonConstraint::Compile(
          gufo::json::parse(
              R"({"type":"object","properties":{},"additionalProperties":false})"),
          false));

  auto a = scheduler->Submit({1, 10}, 2, constrained);
  auto b = scheduler->Submit({2, 20}, 2, constrained);
  Expect(entered.try_acquire_for(kTestTimeout) &&
             entered.try_acquire_for(kTestTimeout),
         "both captures start after their previewed stops");
  release.release(2);
  const auto ra = a.Wait();
  const auto rb = b.Wait();
  Expect(ra.tokens.empty() && rb.tokens.empty() &&
             ra.finish_reason == Finish::kStop &&
             rb.finish_reason == Finish::kStop && ra.stop_token == 77u &&
             rb.stop_token == 77u,
         "previewed stops end their requests and are named");
  Expect(ra.logprobs.size() == 1 && rb.logprobs.size() == 1,
         "each previewed stop publishes its terminal logprobs once");
}

TEST_CASE("TestRequestTotalsDoNotNeedAConsumer") {
  namespace metrics = gufo::server::testing;
  const auto wait_terminal =
      [](const TextGenerationScheduler::Request& request) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (request.phase() != TextRequestPhase::kTerminal) {
          Expect(std::chrono::steady_clock::now() < deadline,
                 "request reaches terminal without a consumer");
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
      };
  {
    auto control = std::make_shared<FakeControl>();
    control->snapshots = true;
    auto scheduler = MakeScheduler(control, 1);
    gufo::server::RecordServerMetrics(
        scheduler->Submit({1, 10}, 1, 0.0F).Wait());
    const auto cached_before = metrics::TotalCachedPromptTokens();
    // Never waited on, like a stream whose first write fails.
    auto abandoned = scheduler->Submit({1, 10, 100, 11}, 1, 0.0F);
    wait_terminal(abandoned);
    Expect(metrics::TotalCachedPromptTokens() - cached_before == 3,
           "a finished request counts before anyone reads it");
    abandoned = {};
    const auto consumed = scheduler->Submit({1, 10, 100, 11}, 1, 0.0F).Wait();
    gufo::server::RecordServerMetrics(consumed);
    Expect(metrics::TotalCachedPromptTokens() - cached_before ==
               3 + consumed.cached_prompt_tokens,
           "reading the result does not count it again");
  }
  {
    auto control = std::make_shared<FakeControl>();
    control->incremental_prefill = false;
    control->multi_token_decode = true;
    control->prefix_reuse = false;
    auto scheduler = MakeScheduler(control, 1);
    const auto rounds_before = metrics::TotalDraftRounds();
    const auto drafts_before = metrics::TotalDraftTokens();
    const auto accepted_before = metrics::TotalDraftAcceptedTokens();
    auto request = scheduler->Submit({7}, 5, 0.0F);
    wait_terminal(request);
    Expect(metrics::TotalDraftRounds() - rounds_before == 2 &&
               metrics::TotalDraftTokens() - drafts_before == 7 &&
               metrics::TotalDraftAcceptedTokens() - accepted_before == 5,
           "draft totals count once without a consumer");
  }
}

TEST_CASE("TestMultiTokenRunnerCanSwitchToBatchedExecution") {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->prefix_reuse = false;
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2);

  auto request_a = scheduler->Submit({1, 10}, 4, 0.0F);
  control->WaitForPrefill(1);
  auto request_b = scheduler->Submit({2, 20}, 4, 0.0F);
  control->ReleasePrefill();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, 4) &&
             result_b.tokens == ExpectedTokens(2, 4),
         "batched speculative-capable requests preserve both trajectories");
  Expect(result_a.execution_plan == "batched-w2" &&
             result_b.execution_plan == "batched-w2",
         "speculative-capable requests can use the physical W2 plan");
  Expect(result_a.draft_rounds == 0 && result_b.draft_rounds == 0 &&
             result_a.draft_tokens == 0 && result_b.draft_tokens == 0,
         "target batching bypasses per-request draft steps");
  Expect(control->batch_preparations.load(std::memory_order_relaxed) >= 2,
         "both resident states are prepared before target batching");
}

TEST_CASE("TestBatchFailureIsolation") {
  for (const bool speculative : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = speculative;
    control->batched_multi_token_decode = speculative;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    control->throw_advance_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    auto failed = scheduler->Submit({1}, 12, 0.0F);
    control->WaitForPrefill(1);
    auto healthy = scheduler->Submit({2}, 12, 0.0F);
    control->ReleasePrefill();
    bool threw = false;
    try {
      (void)failed.Wait();
    } catch (const std::exception&) {
      threw = true;
    }
    Expect(threw, "failed batch member reports its error");
    const auto result = healthy.Wait();
    Expect(result.tokens == ExpectedTokens(2, 12),
           "a failing batch member must not fail or corrupt a healthy peer");
  }
}

// The client leaves during the batch step in which its row fails: it asked to
// stop, so the request ends as cancelled, not with the model's error.
TEST_CASE("TestClientLeavesDuringAFailingStep") {
  for (const bool speculative : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = speculative;
    control->batched_multi_token_decode = speculative;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    control->block_advance_label = 1;
    control->throw_advance_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    auto leaving = scheduler->Submit({1}, 12, 0.0F);
    control->WaitForPrefill(1);
    auto peer = scheduler->Submit({2}, 12, 0.0F);
    control->ReleasePrefill();
    control->WaitForAdvance(1);
    leaving.Cancel();
    control->ReleaseAdvance();
    Expect(leaving.Wait().cancelled, "the request ends as cancelled");
    Expect(peer.Wait().tokens == ExpectedTokens(2, 12),
           "its peer keeps its trajectory");
  }
}

// The client already has the previewed token. If the model then decodes
// another one, the reply would not fit what was sent, so the request fails.
TEST_CASE("TestTokenThatDiffersFromItsPreviewFailsTheRequest") {
  class WrongPreview final : public FakeRunner {
  public:
    using FakeRunner::FakeRunner;
    std::optional<TextDecodeSelection> PreviewFirstToken(
        TextRunnerState& state,
        gufo::sampling::SamplerState& sampler) const override {
      auto preview = FakeRunner::PreviewFirstToken(state, sampler);
      if (preview && RequireFakeState(state).label == 1)
        ++preview->token;
      return preview;
    }
  };
  auto control = std::make_shared<FakeControl>();
  control->preview_first_token = true;
  control->snapshots = true;
  control->multi_token_decode = true;
  TextGenerationScheduler scheduler(
      std::make_shared<TextRunnerPool>(std::make_shared<WrongPreview>(control),
                                       2),
      {});
  bool failed = false;
  try {
    (void)scheduler.Submit({1, 10}, 3, 0.0F).Wait();
  } catch (const std::exception&) {
    failed = true;
  }
  Expect(control->previews.load() == 1, "the first token is previewed");
  Expect(failed, "the request fails");
  Expect(
      scheduler.Submit({2, 20}, 3, 0.0F).Wait().tokens == ExpectedTokens(2, 3),
      "a request whose preview holds is served");
}

TEST_CASE("TestBatchCompletionFailureIsolation") {
  auto control = std::make_shared<FakeControl>();
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  control->throw_held_text_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  auto failed = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForPrefill(1);
  auto healthy = scheduler->Submit({2}, 4, 0.0F);
  control->ReleasePrefill();
  bool reported = false;
  try {
    (void)failed.Wait();
  } catch (const std::runtime_error& error) {
    reported = std::string_view(error.what()) == "injected held text failure";
  }
  Expect(reported, "a batch reports its own completion error");
  const auto result = healthy.Wait();
  Expect(result.tokens == ExpectedTokens(2, 4) &&
             result.execution_plan == "batched-w2",
         "a batch peer finishes after another lane's completion error");
}

// Publishing a decoded token can throw, here from the text of its logprobs.
// Only the request it belongs to may fail.
TEST_CASE("TestBatchPublicationFailureIsolation") {
  class ThrowingRunner final : public FakeRunner {
  public:
    using FakeRunner::FakeRunner;
    std::string Decode(std::span<const TextRunnerToken> tokens) const override {
      if (tokens.size() == 1 && tokens.front() == ExpectedTokens(1, 1).front())
        throw std::runtime_error("injected decode failure");
      return FakeRunner::Decode(tokens);
    }
  };
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->batched_multi_token_decode = true;
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  auto scheduler = std::make_unique<TextGenerationScheduler>(
      std::make_shared<TextRunnerPool>(
          std::make_shared<ThrowingRunner>(control), 2),
      TextSchedulerPolicy{});
  gufo::sampling::SamplingConfig sampling;
  sampling.logprobs = 1;
  auto failed = scheduler->Submit({1}, 12, sampling);
  control->WaitForPrefill(1);
  auto healthy = scheduler->Submit({2}, 12, 0.0F);
  control->ReleasePrefill();
  bool reported = false;
  try {
    (void)failed.Wait();
  } catch (const std::runtime_error& error) {
    reported = std::string_view(error.what()) == "injected decode failure";
  }
  Expect(reported, "a batch member reports its own publication error");
  const auto result = healthy.Wait();
  Expect(result.tokens == ExpectedTokens(2, 12) &&
             result.execution_plan == "batched-w2",
         "a batch peer finishes after another member's publication error");
}

TEST_CASE("TestBatchDeviceLossFailsSuccessfulPeers") {
  for (const bool speculative : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = speculative;
    control->batched_multi_token_decode = speculative;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    // A later failed lane must be classified before the earlier successful
    // lane commits and releases its state on the same unusable context.
    control->throw_advance_label = 2;
    control->device_usable = false;
    auto scheduler = MakeScheduler(control, 2);
    // AR gives the first decoder one advance before admitting the peer;
    // multi-token batching assembles the initial cohort before decoding.
    const std::size_t max_tokens = speculative ? 1 : 2;
    auto first = scheduler->Submit({1}, max_tokens, 0.0F);
    control->WaitForPrefill(1);
    auto second = scheduler->Submit({2}, max_tokens, 0.0F);
    control->ReleasePrefill();
    for (auto* request : {&first, &second}) {
      bool lost = false;
      try {
        (void)request->Wait();
      } catch (const TextGenerationError& error) {
        lost = error.code() == TextGenerationErrorCode::kDeviceLost;
      }
      Expect(lost,
             "device loss fails the entire batch before committing peers");
    }
    Expect(control->device_probes == 1 && scheduler->device_lost(),
           "batch loss probes once and remains sticky");
  }
}

double SlotSample(std::string_view family, std::size_t slot) {
  return std::stod(gufo::server::testing::Sample(
      std::string(family) + "{slot=\"" + std::to_string(slot) + "\"}"));
}

struct SlotTotals {
  double prompt_tokens{0.0};
  double prefill_seconds{0.0};
  double generated_tokens{0.0};
  double decode_seconds{0.0};
};

SlotTotals SlotSamples(std::size_t slot) {
  return {SlotSample("gufo_slot_prompt_tokens_total", slot),
          SlotSample("gufo_slot_prefill_seconds_total", slot),
          SlotSample("gufo_slot_generated_tokens_total", slot),
          SlotSample("gufo_slot_decode_seconds_total", slot)};
}

bool NearlyEqual(double left, double right) {
  return std::abs(left - right) <=
         1e-9 * std::max({1.0, std::abs(left), std::abs(right)});
}

TEST_CASE("TestModelOwnedBatchMetrics") {
  constexpr auto rows = "gufo_decode_submission_rows";
  const auto before = gufo::server::testing::HistogramSum(rows);
  for (const std::size_t actual_width : {1U, 2U}) {
    namespace metrics = gufo::server::testing;
    const auto prompt_before = metrics::TotalPromptTokens();
    const auto generated_before = metrics::TotalGenTokens();
    const auto rounds_before = metrics::TotalDraftRounds();
    (void)gufo::server::Metrics().Slots(2);
    const auto slot_tokens = [] {
      return SlotSample("gufo_slot_generated_tokens_total", 0) +
             SlotSample("gufo_slot_generated_tokens_total", 1);
    };
    const auto slot_before = slot_tokens();
    const auto drafts_before = metrics::TotalDraftTokens();
    const auto slot_drafts = [] {
      return SlotSample("gufo_slot_draft_tokens_total", 0) +
             SlotSample("gufo_slot_draft_tokens_total", 1);
    };
    const auto slot_drafts_before = slot_drafts();
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = true;
    control->batched_multi_token_decode = true;
    control->supports_batched_advance = true;
    control->actual_batch_width = actual_width;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    auto first = scheduler->Submit({1}, 12, 0.0F);
    control->WaitForPrefill(1);
    auto second = scheduler->Submit({2}, 12, 0.0F);
    control->ReleasePrefill();
    for (const auto& result : {first.Wait(), second.Wait()}) {
      Expect(
          result.physical_execution_width == actual_width &&
              result.execution_plan ==
                  (actual_width == 1 ? "serial-fallback" : "batched-w2"),
          "scheduler reports the runner's actual subgroup or serial execution");
      Expect(result.draft_rounds == 4,
             "each batched request reports its own verification rounds");
      Expect(result.token_metrics_recorded, "scheduled tokens counted live");
      gufo::server::RecordServerMetrics(result);
    }
    Expect(metrics::TotalPromptTokens() - prompt_before == 2 &&
               metrics::TotalGenTokens() - generated_before == 24 &&
               metrics::TotalDraftRounds() - rounds_before == 8 &&
               slot_tokens() - slot_before == 24 &&
               slot_drafts() - slot_drafts_before ==
                   static_cast<double>(metrics::TotalDraftTokens() -
                                       drafts_before),
           "speculative batches and HTTP completion count each token once");
  }
  // Two requests, four multi-token steps each, for both runner widths.
  Expect(gufo::server::testing::HistogramSum(rows) - before == 16,
         "multi-token decode counts one row per request per step");
}

// Decode steps of several tokens, alone and in one batch, carry the stop token
// to the result; a failure while the response ends leaves none.
TEST_CASE("TestMultiTokenStepsNameTheStop") {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool batched : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = true;
    control->batched_multi_token_decode = batched;
    control->supports_batched_advance = batched;
    control->actual_batch_width = 2;
    control->eos_after = 4;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    auto first = scheduler->Submit({1}, 12, 0.0F);
    control->WaitForPrefill(1);
    auto second = scheduler->Submit({2}, 12, 0.0F);
    control->ReleasePrefill();
    for (const auto& result : {first.Wait(), second.Wait()})
      Expect(result.finish_reason == Finish::kStop &&
                 result.tokens.size() == 4 && result.stop_token == 77u &&
                 result.physical_execution_width == (batched ? 2U : 1U),
             "the step's stop token reaches the result");
  }
}

TEST_CASE("TestSessionMetrics") {
  namespace metrics = gufo::server::testing;
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  const auto slot0 = SlotSamples(0);
  const auto slot1 = SlotSamples(1);
  const auto prompt_before = metrics::TotalPromptTokens();
  const auto generated_before = metrics::TotalGenTokens();
  const auto prefill_before = metrics::TotalPromptSeconds();
  const auto decode_before = metrics::TotalGenSeconds();

  auto first = scheduler->Submit({1, 10}, 8, 0.0F);
  control->WaitForAdvance(1);
  auto second = scheduler->Submit({2, 20, 21}, 4, 0.0F);
  const auto states = scheduler->SessionStates();
  Expect(states[0].prefill_ms > 0.0 &&
             SlotSamples(0).prompt_tokens - slot0.prompt_tokens == 2 &&
             SlotSamples(0).generated_tokens - slot0.generated_tokens == 1 &&
             SlotSamples(0).prefill_seconds > slot0.prefill_seconds,
         "a running session's counters and /slots times advance live");
  control->ReleaseAdvance();
  const auto first_result = first.Wait();
  const auto second_result = second.Wait();

  const auto after0 = SlotSamples(0);
  const auto after1 = SlotSamples(1);
  Expect(after0.prompt_tokens - slot0.prompt_tokens == 2 &&
             after0.generated_tokens - slot0.generated_tokens == 8 &&
             after1.prompt_tokens - slot1.prompt_tokens == 3 &&
             after1.generated_tokens - slot1.generated_tokens == 4,
         "each session counts its own request's tokens");
  Expect(NearlyEqual(after0.prefill_seconds - slot0.prefill_seconds,
                     first_result.prefill_ms / 1e3) &&
             NearlyEqual(after0.decode_seconds - slot0.decode_seconds,
                         first_result.decode_ms / 1e3) &&
             NearlyEqual(after1.prefill_seconds - slot1.prefill_seconds,
                         second_result.prefill_ms / 1e3) &&
             NearlyEqual(after1.decode_seconds - slot1.decode_seconds,
                         second_result.decode_ms / 1e3),
         "each session's seconds equal its request's timings");
  Expect(metrics::TotalPromptTokens() - prompt_before == 5 &&
             metrics::TotalGenTokens() - generated_before == 12 &&
             NearlyEqual(metrics::TotalPromptSeconds() - prefill_before,
                         after0.prefill_seconds - slot0.prefill_seconds +
                             after1.prefill_seconds - slot1.prefill_seconds) &&
             NearlyEqual(metrics::TotalGenSeconds() - decode_before,
                         after0.decode_seconds - slot0.decode_seconds +
                             after1.decode_seconds - slot1.decode_seconds),
         "session counters sum to the aggregate counters");
  Expect(scheduler->SessionStates()[0].decode_ms == 0.0 &&
             scheduler->SessionStates()[1].prefill_ms == 0.0,
         "idle sessions report no request time");
}

// #2148: draft counts advance per decode step in /slots, in the session
// counters and in the aggregate counters, and end equal to the result's.
TEST_CASE("TestSessionDraftsLive") {
  namespace metrics = gufo::server::testing;
  auto control = std::make_shared<FakeControl>();
  control->incremental_prefill = false;
  control->multi_token_decode = true;
  control->prefix_reuse = false;
  // The fake drafts three tokens per step; block in the second step.
  control->block_advance_label = 1;
  control->block_advance_at = 3;
  auto scheduler = MakeScheduler(control, 1);
  const auto slot = [] {
    return std::pair{SlotSample("gufo_slot_draft_tokens_total", 0),
                     SlotSample("gufo_slot_draft_accepted_tokens_total", 0)};
  };
  const auto slot_before = slot();
  const auto rounds_before = metrics::TotalDraftRounds();
  const auto drafts_before = metrics::TotalDraftTokens();
  const auto accepted_before = metrics::TotalDraftAcceptedTokens();

  auto request = scheduler->Submit({1}, 5, 0.0F);
  control->WaitForAdvance(1);
  const auto live = scheduler->SessionStates()[0];
  const auto slot_live = slot();
  Expect(live.processing && live.draft_rounds == 1 && live.draft_tokens == 4 &&
             live.draft_accepted_tokens == 3,
         "/slots reports the running request's draft totals");
  Expect(metrics::TotalDraftRounds() - rounds_before == 1 &&
             metrics::TotalDraftTokens() - drafts_before == 4 &&
             metrics::TotalDraftAcceptedTokens() - accepted_before == 3 &&
             slot_live.first - slot_before.first == 4 &&
             slot_live.second - slot_before.second == 3,
         "draft counters advance before the request ends");
  control->ReleaseAdvance();
  const auto result = request.Wait();

  const auto slot_after = slot();
  Expect(result.draft_rounds == 2 && result.draft_tokens == 7 &&
             result.draft_accepted_tokens == 5 &&
             metrics::TotalDraftRounds() - rounds_before == 2 &&
             metrics::TotalDraftTokens() - drafts_before == 7 &&
             metrics::TotalDraftAcceptedTokens() - accepted_before == 5 &&
             slot_after.first - slot_before.first == 7 &&
             slot_after.second - slot_before.second == 5,
         "live draft counters end at the request's totals");
  const auto idle = scheduler->SessionStates()[0];
  Expect(!idle.processing && idle.draft_rounds == 0 && idle.draft_tokens == 0 &&
             idle.draft_accepted_tokens == 0,
         "idle sessions report no draft counts");
}

TEST_CASE("TestSessionSecondsLiveAndOnFailure") {
  namespace metrics = gufo::server::testing;
  {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    control->block_advance_at = 2;
    auto scheduler = MakeScheduler(control, 1);
    const auto before = SlotSamples(0);
    auto request = scheduler->Submit({1, 10}, 6, 0.0F);
    control->WaitForAdvance(1);
    const auto live = SlotSamples(0);
    const auto state = scheduler->SessionStates()[0];
    Expect(state.decode_ms > 0.0 &&
               NearlyEqual(live.decode_seconds - before.decode_seconds,
                           state.decode_ms / 1e3),
           "a running session's decode seconds advance after each step");
    control->ReleaseAdvance();
    (void)request.Wait();
  }
  {
    auto control = std::make_shared<FakeControl>();
    control->throw_advance_label = 2;
    auto scheduler = MakeScheduler(control, 1);
    const auto before = SlotSamples(0);
    const auto generated_before = metrics::TotalGenTokens();
    const auto decode_before = metrics::TotalGenSeconds();
    bool failed = false;
    try {
      (void)scheduler->Submit({2, 20}, 4, 0.0F).Wait();
    } catch (const std::runtime_error&) {
      failed = true;
    }
    const auto after = SlotSamples(0);
    Expect(failed && after.decode_seconds > before.decode_seconds &&
               after.generated_tokens - before.generated_tokens ==
                   static_cast<double>(metrics::TotalGenTokens() -
                                       generated_before) &&
               metrics::TotalGenSeconds() == decode_before,
           "a failed request keeps its session seconds and tokens, while "
           "the aggregate seconds omit it");
  }
}

// Times count from the client's request, not from its arrival here.
TEST_CASE("TestLatencyIncludesTheTimeBeforeTheScheduler") {
  namespace metrics = gufo::server::testing;
  constexpr std::array kTimes = {"gufo_request_queue_seconds",
                                 "gufo_time_to_first_token_seconds",
                                 "gufo_e2e_request_latency_seconds"};
  std::array<double, kTimes.size()> before{};
  std::ranges::transform(kTimes, before.begin(), metrics::HistogramSum);
  auto scheduler = MakeScheduler(std::make_shared<FakeControl>(), 1);
  TextGenerationScheduler::RequestMetadata metadata;
  metadata.request_start =
      TextGenerationScheduler::Clock::now() - std::chrono::seconds(100);
  const auto result =
      scheduler->Submit({1}, 2, 0.0F, {}, false, metadata).Wait();
  Expect(result.queue_ms >= 1e5 && result.ttft_ms >= 1e5,
         "the result counts the time before the scheduler");
  for (std::size_t index = 0; index < kTimes.size(); ++index)
    Expect(metrics::HistogramSum(kTimes[index]) - before[index] >= 100.0,
           "the metrics count the time before the scheduler");
}

TEST_CASE("TestRequestLatencyMetrics") {
  namespace metrics = gufo::server::testing;
  constexpr auto kQueue = "gufo_request_queue_seconds";
  constexpr auto kFirstToken = "gufo_time_to_first_token_seconds";
  constexpr auto kE2e = "gufo_e2e_request_latency_seconds";
  constexpr auto kTpot = "gufo_time_per_output_token_seconds";
  constexpr auto kItl = "gufo_inter_token_latency_seconds";
  constexpr auto kPrefill = "gufo_request_prefill_time_seconds";
  constexpr auto kDecode = "gufo_request_decode_time_seconds";
  const auto queue_count = metrics::HistogramCount(kQueue);
  const auto queue_sum = metrics::HistogramSum(kQueue);
  const auto first_count = metrics::HistogramCount(kFirstToken);
  const auto first_sum = metrics::HistogramSum(kFirstToken);
  const auto e2e_count = metrics::HistogramCount(kE2e);
  const auto e2e_sum = metrics::HistogramSum(kE2e);
  const auto tpot_count = metrics::HistogramCount(kTpot);
  const auto tpot_sum = metrics::HistogramSum(kTpot);
  const auto itl_count = metrics::HistogramCount(kItl);
  const auto itl_sum = metrics::HistogramSum(kItl);
  const auto prefill_count = metrics::HistogramCount(kPrefill);
  const auto prefill_sum = metrics::HistogramSum(kPrefill);
  const auto decode_count = metrics::HistogramCount(kDecode);
  const auto decode_sum = metrics::HistogramSum(kDecode);
  auto control = std::make_shared<FakeControl>();
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 1);
  auto first = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForPrefill(1);
  auto second = scheduler->Submit({2}, 1, 0.0F);
  const auto held_from = std::chrono::steady_clock::now();
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  const auto held_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - held_from)
                           .count();
  control->ReleasePrefill();
  const auto first_result = first.Wait();
  const auto second_result = second.Wait();
  const double expected_queue =
      (first_result.queue_ms + second_result.queue_ms) / 1e3;
  const double expected_first =
      (first_result.ttft_ms + second_result.ttft_ms) / 1e3;
  Expect(metrics::HistogramCount(kQueue) - queue_count == 2 &&
             metrics::HistogramCount(kFirstToken) - first_count == 2,
         "each request is observed once in each latency histogram");
  Expect(std::abs(metrics::HistogramSum(kQueue) - queue_sum - expected_queue) <
                 1e-6 &&
             std::abs(metrics::HistogramSum(kFirstToken) - first_sum -
                      expected_first) < 1e-6,
         "histogram sums match the per-request queue and first-token times");
  Expect(second_result.queue_ms >= held_ms,
         "the request that waited for the only session queued at least as "
         "long as the prefill was held");
  Expect(metrics::HistogramCount(kE2e) - e2e_count == 2 &&
             metrics::HistogramSum(kE2e) - e2e_sum >= expected_first - 1e-6,
         "end-to-end latency includes time to first token for both requests");
  const auto expected_interval = first_result.mean_inter_token_ms / 1e3;
  Expect(metrics::HistogramCount(kTpot) - tpot_count == 1 &&
             metrics::HistogramCount(kItl) - itl_count == 1 &&
             std::abs(metrics::HistogramSum(kTpot) - tpot_sum -
                      expected_interval) < 1e-6 &&
             std::abs(metrics::HistogramSum(kItl) - itl_sum -
                      expected_interval) < 1e-6,
         "only the two-token request contributes an interval and TPOT");
  Expect(metrics::HistogramCount(kPrefill) - prefill_count == 2 &&
             metrics::HistogramCount(kDecode) - decode_count == 2 &&
             std::abs(metrics::HistogramSum(kPrefill) - prefill_sum -
                      (first_result.prefill_ms + second_result.prefill_ms) /
                          1e3) < 1e-6 &&
             std::abs(metrics::HistogramSum(kDecode) - decode_sum -
                      (first_result.decode_ms + second_result.decode_ms) /
                          1e3) < 1e-6,
         "prefill and decode histograms record measured phase times");
}

TEST_CASE("TestRequestDistributionMetrics") {
  namespace metrics = gufo::server::testing;
  constexpr auto kPrompt = "gufo_request_prompt_tokens";
  constexpr auto kGenerated = "gufo_request_generation_tokens";
  constexpr auto kN = "gufo_request_params_n";
  constexpr auto kMax = "gufo_request_params_max_tokens";
  constexpr auto kLogical = "gufo_prompt_tokens_total";
  constexpr auto kQueries = "gufo_prefix_cache_queries_total";
  constexpr auto kHits = "gufo_prefix_cache_hits_total";
  constexpr auto kLength =
      "gufo_request_success_total{finished_reason=\"length\"}";
  constexpr auto kStop = "gufo_request_success_total{finished_reason=\"stop\"}";
  const auto prompt_count = metrics::HistogramCount(kPrompt);
  const auto prompt_sum = metrics::HistogramSum(kPrompt);
  const auto generated_count = metrics::HistogramCount(kGenerated);
  const auto generated_sum = metrics::HistogramSum(kGenerated);
  const auto n_count = metrics::HistogramCount(kN);
  const auto n_sum = metrics::HistogramSum(kN);
  const auto max_count = metrics::HistogramCount(kMax);
  const auto max_sum = metrics::HistogramSum(kMax);
  const auto logical = metrics::Unsigned(kLogical);
  const auto queries = metrics::Unsigned(kQueries);
  const auto hits = metrics::Unsigned(kHits);
  const auto length = metrics::Unsigned(kLength);
  const auto stop = metrics::Unsigned(kStop);
  // Other cases in the same process may preempt: count from here.
  constexpr auto kPreemptions = "gufo_request_preemptions_total";
  const auto preemptions = metrics::Unsigned(kPreemptions);

  auto control = std::make_shared<FakeControl>();
  control->snapshots = true;
  control->stop_after = 3;
  auto scheduler = MakeScheduler(control, 1);
  const auto cold = scheduler->Submit({7, 70}, 2, 0.0F).Wait();
  const auto warm = scheduler->Submit({7, 70, 700, 701, 71}, 999, 0.0F).Wait();
  auto uncached_metadata = TextGenerationScheduler::RequestMetadata{};
  uncached_metadata.cache_prompt = false;
  const auto uncached =
      scheduler->Submit({8}, 0, 0.0F, {}, false, uncached_metadata).Wait();
  Expect(cold.cached_prompt_tokens == 0 && warm.cached_prompt_tokens == 4 &&
             uncached.cached_prompt_tokens == 0,
         "the requests exercise a miss, a hit and disabled prefix reuse");
  Expect(metrics::HistogramCount(kPrompt) - prompt_count == 3 &&
             metrics::HistogramSum(kPrompt) - prompt_sum == 8 &&
             metrics::HistogramCount(kGenerated) - generated_count == 3 &&
             metrics::HistogramSum(kGenerated) - generated_sum ==
                 cold.completion_tokens + warm.completion_tokens +
                     uncached.completion_tokens,
         "completed request lengths include cached prompt and actual output");
  Expect(metrics::HistogramCount(kN) - n_count == 3 &&
             metrics::HistogramSum(kN) - n_sum == 3 &&
             metrics::HistogramCount(kMax) - max_count == 2 &&
             metrics::HistogramSum(kMax) - max_sum == 1001,
         "max tokens preserves positive limits before engine caps");
  Expect(metrics::Unsigned(kLogical) - logical == 8 &&
             metrics::Unsigned(kQueries) - queries == 7 &&
             metrics::Unsigned(kHits) - hits == 4,
         "prefix metrics count cache-enabled admissions and actual reuse");
  Expect(metrics::Unsigned(kLength) - length == 1 &&
             metrics::Unsigned(kStop) - stop == 2,
         "each successful request contributes its engine finish reason");
  Expect(metrics::Unsigned(kPreemptions) - preemptions == 0,
         "ordinary scheduling exposes the preemption counter and does not "
         "preempt");
}

}  // namespace
