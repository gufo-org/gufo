#include "tests/serving/text/text_generation_scheduler_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("TestPublicationWaitUsesRecentSubstantialPrefill") {
  using gufo::server::detail::PublicationWaitEstimate;
  PublicationWaitEstimate estimate;
  Expect(!estimate.Limit(55000),
         "an uncalibrated model must not park admission");
  for (const auto milliseconds :
       {0.0, -1.0, std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN()})
    estimate.Observe(4096, milliseconds);
  estimate.Observe(32, 500);
  estimate.Observe(4096, 0.1);
  Expect(!estimate.Limit(55000),
         "invalid timings and tiny/overhead-dominated work cannot calibrate");

  estimate.Observe(55022, 32643.778743);
  const auto limit = estimate.Limit(55017);
  Expect(limit && limit->count() > 32640 && limit->count() < 32644,
         "the reproduced prefix gain costs about 32.64s, not 120s");
  Expect(estimate.Limit(0)->count() == 0,
         "no remaining saved prefill work permits no wait");
  Expect(estimate.Limit(10000000) == PublicationWaitEstimate::kMaximumWait,
         "large recomputation estimates retain the absolute ceiling");

  // Recent fast prefill must displace slow startup work rather than retain a
  // process-lifetime average. Token/time weighting ignores sample boundaries.
  for (int i = 0; i < 16; ++i)
    estimate.Observe(4096, 100);
  Expect(estimate.Limit(8192)->count() == 200,
         "recent prefill replaces stale startup measurements");
  PublicationWaitEstimate other_model;
  Expect(!other_model.Limit(8192), "another model/pool starts uncalibrated");
}

TEST_CASE("TestConcurrentSharedPrefixesPrefillOnce") {
  auto control = SharedPrefixControl(true);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 4);
  const auto leader_prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(leader_prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  // Arrivals while the leader prefills: an identical prompt, one diverging
  // after the shared system prompt, and one sharing too little to wait for.
  auto identical = scheduler->Submit(leader_prompt, 2, 0.0F);
  auto diverging = scheduler->Submit(SharedPrompt(1200, 8000, 100), 2, 0.0F);
  auto unrelated = scheduler->Submit(SharedPrompt(100, 9000, 900), 2, 0.0F);
  control->ReleasePrefill();
  const auto a = leader.Wait();
  const auto b = identical.Wait();
  const auto d = diverging.Wait();
  const auto e = unrelated.Wait();
  for (const auto* result : {&a, &b, &d, &e})
    Expect(result->tokens == ExpectedTokens(1, 2),
           "shared-prefix waiting preserves every output");
  Expect(a.prefill_tokens == 1300 && a.shared_prefix_wait_ms == 0.0,
         "the leader prefills its prompt without waiting");
  Expect(b.cached_prompt_tokens == 1299 && b.prefill_tokens == 1 &&
             b.shared_prefix_wait_ms > 0.0,
         "an identical arrival restores the leader's last prefill position");
  Expect(
      d.cached_prompt_tokens == 1200 && d.prefill_tokens == 100 &&
          d.shared_prefix_wait_ms > 0.0,
      "a diverging arrival restores the shared prefix and prefills its tail");
  Expect(e.cached_prompt_tokens == 0 && e.prefill_tokens == 1000 &&
             e.shared_prefix_wait_ms == 0.0,
         "a short shared prefix is prefilled without waiting");
}

// The leader is cancelled while the worker is still inside its first prefill
// chunk, before the follower can be admitted, so the follower never waits.
TEST_CASE("TestLeaderCancelledBeforeFollowerIsAdmitted") {
  auto control = SharedPrefixControl(true);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  const auto prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(prompt, 2, 0.0F);
  leader.Cancel();
  control->ReleasePrefill();
  const auto a = leader.Wait();
  const auto b = follower.Wait();
  Expect(a.cancelled, "the leader is cancelled");
  Expect(!b.cancelled && b.tokens == ExpectedTokens(1, 2) &&
             b.cached_prompt_tokens + b.prefill_tokens == prompt.size(),
         "a follower admitted after its leader's cancellation prefills alone");
}

TEST_CASE("TestParkedFollowerSurvivesLeaderCancellation") {
  for (const bool fail_capture : {false, true}) {
    auto control = SharedPrefixControl(true);
    control->block_prefill_label = 1;
    std::binary_semaphore entered(0), release(0);
    std::atomic<unsigned> captures{0};
    control->snapshot_callback = [&] {
      if (captures.fetch_add(1) == 0) {
        entered.release();
        if (!release.try_acquire_for(kTestTimeout))
          throw std::runtime_error("shared snapshot gate timed out");
        if (fail_capture)
          throw std::runtime_error("injected shared snapshot failure");
      }
    };
    auto scheduler = MakeScheduler(control, 2);
    const auto prompt = SharedPrompt(1200, 7000, 100);
    auto leader = scheduler->Submit(prompt, 2, 0.0F);
    control->WaitForPrefill(1);
    auto follower = scheduler->Submit(prompt, 2, 0.0F);
    control->ReleasePrefill();

    // This fresh short prompt has no grid or fallback snapshot at 1299.
    // Only the parked follower asks the leader to capture that boundary.
    const bool capturing = entered.try_acquire_for(kTestTimeout);
    const auto events = control->Events();
    const bool at_shared_boundary =
        !events.empty() && events.back().kind == EventKind::kPrefill &&
        events.back().index + events.back().count == prompt.size() - 1;
    leader.Cancel();
    release.release();
    Expect(capturing && at_shared_boundary,
           "the follower is parked before its leader is cancelled");

    auto completed = std::async(std::launch::async, [&] {
      return std::pair{leader.Wait(), follower.Wait()};
    });
    Expect(completed.wait_for(kTestTimeout) == std::future_status::ready,
           "a parked follower is released after leader cancellation");
    const auto [a, b] = completed.get();
    Expect(a.cancelled && a.tokens.empty(),
           "the leader is cancelled before completing prefill");
    Expect(!b.cancelled && b.tokens == ExpectedTokens(1, 2) &&
               b.shared_prefix_wait_ms > 0.0 &&
               b.cached_prompt_tokens + b.prefill_tokens == prompt.size(),
           "the parked follower completes with exact prompt accounting");
    Expect(b.cached_prompt_tokens == (fail_capture ? 0 : prompt.size() - 1),
           "only a successfully captured shared checkpoint is reused");

    auto next = std::async(std::launch::async, [&] {
      return scheduler->Submit({2, 20, 21}, 2, 0.0F).Wait();
    });
    Expect(next.wait_for(kTestTimeout) == std::future_status::ready,
           "leader cancellation leaves capacity for an independent request");
    const auto next_result = next.get();
    Expect(!next_result.cancelled && next_result.tokens == ExpectedTokens(2, 2),
           "the independent request completes with its own state");
  }
}

TEST_CASE("TestSharedPrefixWaitRequiresPrefixReuse") {
  auto control = SharedPrefixControl(false);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  const auto prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(prompt, 2, 0.0F);
  control->ReleasePrefill();
  (void)leader.Wait();
  const auto b = follower.Wait();
  Expect(b.tokens == ExpectedTokens(1, 2) && b.shared_prefix_wait_ms == 0.0 &&
             b.prefill_tokens == prompt.size(),
         "runners without prefix reuse never park concurrent requests");
}

// A read-only resident shares no checkpoint. A request whose prompt it shares
// longest still parks behind the capturing peer that shares a shorter prefix,
// instead of picking the read-only one and prefilling alone.
TEST_CASE("TestSharedPrefixWaitSkipsReadOnlyLeader") {
  auto control = SharedPrefixControl(true);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 4);
  TextGenerationScheduler::RequestMetadata read_only;
  read_only.cache_capture = false;
  const auto prompt = SharedPrompt(1200, 8000, 100);
  auto reader = scheduler->Submit(prompt, 2, 0.0F, {}, false, read_only);
  control->WaitForPrefill(1);
  auto peer = scheduler->Submit(SharedPrompt(1200, 7000, 100), 2, 0.0F);
  auto follower = scheduler->Submit(prompt, 2, 0.0F);
  control->ReleasePrefill();
  const auto r = reader.Wait();
  const auto p = peer.Wait();
  const auto f = follower.Wait();
  for (const auto* result : {&r, &p, &f})
    Expect(result->tokens == ExpectedTokens(1, 2),
           "read-only peers preserve every output");
  Expect(p.shared_prefix_wait_ms == 0.0 && p.prefill_tokens == 1300,
         "nobody parks behind a read-only request");
  Expect(f.cached_prompt_tokens == 1200 && f.shared_prefix_wait_ms > 0.0,
         "a peer parks behind the capturing request, not the read-only one");
}

// A scheduled read-only request captures no checkpoint and keeps no frontier,
// so the same prompt sent next reuses nothing.
TEST_CASE("TestReadOnlyRequestRetainsNothing") {
  std::atomic<unsigned> captures{0};
  auto control = SharedPrefixControl(false);
  control->snapshot_callback = [&] { captures.fetch_add(1); };
  auto scheduler = MakeScheduler(control, 1);
  TextGenerationScheduler::RequestMetadata read_only;
  read_only.cache_capture = false;
  const auto prompt = SharedPrompt(1200, 7000, 100);
  const auto first =
      scheduler->Submit(prompt, 2, 0.0F, {}, false, read_only).Wait();
  Expect(captures.load() == 0, "a read-only request captures nothing");
  const auto second = scheduler->Submit(prompt, 2, 0.0F).Wait();
  Expect(first.tokens == ExpectedTokens(1, 2) &&
             second.tokens == ExpectedTokens(1, 2),
         "read-only output matches");
  Expect(second.cached_prompt_tokens == 0,
         "a read-only request leaves no checkpoint or frontier to reuse");
  Expect(first.prefill_tokens == prompt.size(),
         "a read-only request prefills its whole prompt cold");
}

TEST_CASE("TestParkedFollowersReserveVisibleSessions") {
  namespace metrics = gufo::server::testing;
  auto control = SharedPrefixControl(true);
  control->block_prefill_label = 1;
  std::binary_semaphore entered(0), release(0);
  std::atomic<unsigned> captures{0};
  control->snapshot_callback = [&] {
    if (captures.fetch_add(1) == 0) {
      entered.release();
      if (!release.try_acquire_for(kTestTimeout))
        throw std::runtime_error("shared snapshot gate timed out");
    }
  };
  auto scheduler = MakeScheduler(control, 2);
  const auto processing_before = metrics::RequestsProcessing();
  const auto prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(prompt, 2, 0.0F);
  control->ReleasePrefill();
  Expect(entered.try_acquire_for(kTestTimeout),
         "shared checkpoint capture starts");
  auto third = scheduler->Submit({2, 20}, 2, 0.0F);
  bool exceeded_capacity = false;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
  while (std::chrono::steady_clock::now() < deadline) {
    exceeded_capacity |= metrics::RequestsProcessing() - processing_before > 2;
    std::this_thread::yield();
  }
  const auto states = scheduler->SessionStates();
  const bool reserved = states.size() == 2 && states[0].processing &&
                        states[1].processing &&
                        states[0].request_id == leader.id() &&
                        states[1].request_id == follower.id();
  const bool queued = third.phase() == TextRequestPhase::kQueued;
  release.release();
  (void)leader.Wait();
  const auto reused = follower.Wait();
  const auto independent = third.Wait();
  Expect(!exceeded_capacity && reserved && queued,
         "parked followers reserve sessions and keep newer arrivals queued");
  Expect(reused.cached_prompt_tokens > 0 &&
             independent.tokens == ExpectedTokens(2, 2),
         "reserved followers resume and then release admission capacity");
}

TEST_CASE("TestRetainedHistoryBeatsSharedPrefixWait") {
  auto control = SharedPrefixControl(true);
  auto scheduler = MakeScheduler(control, 3);
  const auto history = SharedPrompt(1200, 7000, 100);
  (void)scheduler->Submit(history, 1, 0.0F).Wait();
  {
    const std::lock_guard<std::mutex> lock(control->mutex);
    control->block_prefill_label = 1;
  }
  auto leader = scheduler->Submit(SharedPrompt(1200, 8000, 100), 2, 0.0F);
  control->WaitForPrefill(1);
  // The next turn of the retained conversation shares more with its own
  // checkpoint than with the leader, so it must not wait for the leader.
  auto next_turn = history;
  next_turn.insert(next_turn.end(), {9001, 9002, 9003});
  auto continuation = scheduler->Submit(next_turn, 2, 0.0F);
  control->ReleasePrefill();
  const auto c = continuation.Wait();
  (void)leader.Wait();
  Expect(c.shared_prefix_wait_ms == 0.0 &&
             c.cached_prompt_tokens >= history.size(),
         "a longer retained prefix is reused without waiting");
}

TEST_CASE("TestAwaitedCheckpointSurvivesCachePressure") {
  auto control = SharedPrefixControl(true);
  auto scheduler = MakeScheduler(control, 2);
  // Fill every checkpoint record with unrelated conversations, as on a
  // long-running server. Optional copies can no longer be admitted.
  for (TextRunnerToken label = 2; label < 200; ++label)
    (void)scheduler->Submit({label, 1, 2}, 1, 0.0F).Wait();
  {
    const std::lock_guard<std::mutex> lock(control->mutex);
    control->block_prefill_label = 1;
  }
  auto leader = scheduler->Submit(SharedPrompt(1200, 7000, 100), 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(SharedPrompt(1200, 8000, 100), 2, 0.0F);
  control->ReleasePrefill();
  (void)leader.Wait();
  const auto result = follower.Wait();
  Expect(result.shared_prefix_wait_ms > 0.0 &&
             result.cached_prompt_tokens == 1200 &&
             result.prefill_tokens == 100,
         "a checkpoint peers wait for is retained under cache pressure");
}

// Log assertions in this binary match the plain "[LEVEL] [component]" text
// captured from a redirected sink; a TTY stderr would tint the level tag.
void PlainLogs() {
  gufo::platform::SetEnv("NO_COLOR", "1");
}
const gufo::test::Setup kPlainLogs(PlainLogs);

// Every success, failure, cancellation and shutdown path balances the
// request gauges by the time its case ends.
std::string GaugesBalance() {
  if (gufo::server::testing::RequestsProcessing() == 0 &&
      gufo::server::testing::RequestsDeferred() == 0)
    return {};
  return "all success, failure, cancellation and shutdown paths balance "
         "gauges";
}
const gufo::test::AfterEachCase kGaugesBalance(GaugesBalance);

TEST_CASE("TestContextBudget") {
  for (const bool speculative : {false, true}) {
    for (const bool preview : {false, true}) {
      auto control = std::make_shared<FakeControl>();
      control->max_context = 256;
      control->multi_token_decode = speculative;
      control->preview_first_token = preview;
      auto scheduler = MakeScheduler(control, 2);
      const auto run = [&](std::size_t limit, std::size_t expected) {
        auto first = scheduler->Submit({1, 10}, limit, 0.0F);
        auto second = scheduler->Submit({2, 20, 30}, limit, 0.0F);
        const auto a = first.Wait();
        const auto b = second.Wait();
        Expect(a.tokens.size() == expected,
               "default/explicit limit respects remaining context");
        Expect(b.tokens.size() == (limit == 0 || limit > 253 ? 253 : limit),
               "concurrent requests have independent context budgets");
        Expect(a.finish_reason ==
                   gufo::server::TextGenerationBackend::FinishReason::kLength,
               "exhausted context is reported as length");
      };
      run(0, 254);
      run(1000, 254);
      for (std::size_t limit = 1; limit <= 8; ++limit)
        run(limit, limit);
      control->stop_after = 150;
      const auto stopped = scheduler->Submit({3}, 0, 0.0F).Wait();
      Expect(stopped.tokens.size() == 150 &&
                 stopped.finish_reason ==
                     gufo::server::TextGenerationBackend::FinishReason::kStop,
             "unlimited default passes 128 tokens and still respects EOS");
      for (const std::size_t size : {256, 257}) {
        bool rejected = false;
        try {
          (void)scheduler->Submit(std::vector<TextRunnerToken>(size, 1), 0,
                                  0.0F);
        } catch (const gufo::core::PromptTooLong& error) {
          rejected = true;
          Expect(error.tokens() == size && error.maximum() == 255,
                 "the rejection reports the prompt and accepted sizes");
        }
        Expect(rejected, "full context is rejected before generation");
      }
    }
  }
}

// An unbounded request timeout neither overflows the deadline nor keeps the
// scheduler from shutting down.
TEST_CASE("TestMaximumRequestTimeout") {
  TextSchedulerPolicy policy;
  policy.request_timeout = std::chrono::milliseconds::max();
  auto scheduler = MakeScheduler(std::make_shared<FakeControl>(), 1, 0, policy);
  (void)scheduler->Submit({1}, 1, 0.0F).Wait();
}

}  // namespace
