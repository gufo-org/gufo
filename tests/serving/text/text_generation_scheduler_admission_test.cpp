#include "tests/serving/text/text_generation_scheduler_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

void TestLayeredPrefillBatchesDecodersPerRound(std::size_t width) {
  auto control = std::make_shared<FakeControl>();
  control->scheduling = gufo::ext::TextSchedulingProfile{
      .pass_tokens = 8, .max_layer_groups = 3, .max_yield_decode_width = width};
  control->supports_batched_advance = true;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 4, 2);

  auto request_a = scheduler->Submit({1}, 30, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2}, 30, 0.0F);
  auto request_d = scheduler->Submit({4}, 30, 0.0F);
  auto request_c = scheduler->Submit({3, 30, 31, 32, 33, 34, 35}, 2, 0.0F);
  control->ReleaseAdvance();

  Expect(request_a.Wait().tokens == ExpectedTokens(1, 30) &&
             request_b.Wait().tokens == ExpectedTokens(2, 30) &&
             request_d.Wait().tokens == ExpectedTokens(4, 30) &&
             request_c.Wait().tokens == ExpectedTokens(3, 2),
         "batched yield rounds preserve every trajectory");
  const auto rounds = AdvancesPerYield(control->Events(), 3);
  Expect(rounds.size() == 2, "the prompt's pass yields twice");
  // Three decoders, at most `width` per step: every round still steps each
  // of them once, as between ordinary prefill chunks.
  for (auto round : rounds) {
    std::ranges::sort(round);
    Expect(round == std::vector<TextRunnerToken>{1, 2, 4},
           "a yield round decodes every decoder once");
  }
}

TEST_CASE("TestPromptCancelledInsideYield") {
  auto control = std::make_shared<FakeControl>();
  control->scheduling =
      gufo::ext::TextSchedulingProfile{.pass_tokens = 4, .max_layer_groups = 3};
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, 2);

  auto decoder = scheduler->Submit({1}, 30, 0.0F);
  control->WaitForAdvance(1);
  auto prompt = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F);
  std::atomic<bool> cancelled{false};
  control->before_yield = [&] {
    if (!cancelled.exchange(true))
      prompt.Cancel();
  };
  control->ReleaseAdvance();

  const auto result = prompt.Wait();
  Expect(result.cancelled, "a prompt cancelled between its layer groups ends");
  Expect(decoder.Wait().tokens == ExpectedTokens(1, 30),
         "the decoder keeps its trajectory after the cancellation");
  const auto events = control->Events();
  Expect(EventIndex(events, EventKind::kPrefill, 2, 1) == events.size() &&
             EventIndex(events, EventKind::kAdvance, 2) == events.size(),
         "the cancelled prompt takes no further pass and never decodes");
}

TEST_CASE("TestFinishedCaptureRejoinsYields") {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->preview_first_token = true;
  control->scheduling =
      gufo::ext::TextSchedulingProfile{.pass_tokens = 8, .max_layer_groups = 3};
  control->block_advance_label = 1;
  control->block_prefill_label = 3;
  // The second capture (B's prompt) is held until the test releases it.
  std::binary_semaphore entered(0), release(0), finished(0);
  std::atomic<unsigned> captures{0};
  control->snapshot_callback = [&] {
    if (captures.fetch_add(1) == 1) {
      entered.release();
      release.acquire();
      finished.release();
    }
  };
  auto scheduler = MakeScheduler(control, 3, 2);

  auto a = scheduler->Submit({1, 10}, 30, 0.0F);
  control->WaitForAdvance(1);
  auto b = scheduler->Submit({2, 20}, 30, 0.0F);
  auto c = scheduler->Submit({3, 30, 31, 32, 33, 34, 35}, 2, 0.0F);
  control->ReleaseAdvance();
  // B is capturing; C's pass starts and holds before its first yield.
  Expect(entered.try_acquire_for(kTestTimeout), "B's capture starts");
  control->WaitForPrefill(3);
  release.release();
  Expect(finished.try_acquire_for(kTestTimeout), "B's capture finishes");
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  control->ReleasePrefill();

  Expect(a.Wait().tokens == ExpectedTokens(1, 30) &&
             b.Wait().tokens == ExpectedTokens(2, 30) &&
             c.Wait().tokens == ExpectedTokens(3, 2),
         "a capture finishing mid-pass keeps every trajectory");
  // B left capture before the first yield, so every round steps A and B.
  const auto rounds = AdvancesPerYield(control->Events(), 3);
  Expect(rounds.size() == 2, "C's pass yields twice");
  for (auto round : rounds) {
    std::ranges::sort(round);
    Expect(round == std::vector<TextRunnerToken>{1, 2},
           "a decoder whose capture finished mid-pass rejoins the yields");
  }
}

TEST_CASE("TestWholePromptRunnerIgnoresLayerGroups") {
  // A runner that cannot resume a prompt mid-way prefills it whole beside a
  // decoder, unsplit, whatever its profile allows.
  auto control = std::make_shared<FakeControl>();
  control->incremental_prefill = false;
  control->scheduling =
      gufo::ext::TextSchedulingProfile{.pass_tokens = 4, .max_layer_groups = 3};
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, 1);

  auto request_a = scheduler->Submit({1}, 30, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, 30) &&
             result_b.tokens == ExpectedTokens(2, 2),
         "whole-prompt prefill preserves both trajectories");
  Expect(AdvancesPerYield(control->Events(), 2).empty() &&
             result_b.prefill_chunks == 1 &&
             result_b.max_prefill_chunk_tokens == 7 &&
             result_b.max_prefill_layer_groups == 1,
         "a whole-prompt runner prefills in one unsplit pass");
}

TEST_CASE("TestPendingLimitsRejectBeforeStateAdmission") {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_pending_requests = 1,
                                     .max_pending_requests_per_client = 1,
                                 });

  auto active = scheduler->Submit({1}, 4, 0.0F, {}, false,
                                  ClientMetadata("active-client"));
  control->WaitForAdvance(1);
  auto queued = scheduler->Submit({2}, 1, 0.0F, {}, false,
                                  ClientMetadata("queued-client"));

  bool rejected = false;
  try {
    (void)scheduler->Submit({3}, 1, 0.0F, {}, false,
                            ClientMetadata("third-client"));
  } catch (const TextGenerationError& error) {
    rejected = error.code() == TextGenerationErrorCode::kQueueFull;
  }
  Expect(rejected, "full pending queue rejects before admission");
  Expect(control->states_created.load(std::memory_order_relaxed) == 1,
         "rejected request cannot allocate another runner state");

  control->ReleaseAdvance();
  Expect(active.Wait().tokens == ExpectedTokens(1, 4) &&
             queued.Wait().tokens == ExpectedTokens(2, 1),
         "accepted work survives a queue rejection");
}

TEST_CASE("TestZeroPendingLimitsAdmitOnlyFreeSessions") {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, {},
                                 {
                                     .max_pending_requests = 0,
                                     .max_pending_requests_per_client = 0,
                                 });

  auto active =
      scheduler->Submit({1}, 4, 0.0F, {}, false, ClientMetadata("client"));
  control->WaitForAdvance(1);
  // The second session is free, so the client's next request runs there even
  // though neither limit allows anything to wait.
  auto second =
      scheduler->Submit({2}, 1, 0.0F, {}, false, ClientMetadata("client"));

  bool rejected = false;
  try {
    (void)scheduler->Submit({3}, 1, 0.0F, {}, false,
                            ClientMetadata("third-client"));
  } catch (const TextGenerationError& error) {
    rejected = error.code() == TextGenerationErrorCode::kQueueFull;
  }
  Expect(rejected, "a zero pending limit rejects once every session is taken");

  control->ReleaseAdvance();
  Expect(active.Wait().tokens == ExpectedTokens(1, 4) &&
             second.Wait().tokens == ExpectedTokens(2, 1),
         "a zero pending limit still admits work for free sessions");
  Expect(
      scheduler->Submit({4}, 1, 0.0F, {}, false, ClientMetadata("third-client"))
              .Wait()
              .tokens == ExpectedTokens(4, 1),
      "freed sessions admit new work again");
}

TEST_CASE("TestMaximumPendingLimitsAdmitWithAFreeSession") {
  const auto max = std::numeric_limits<std::size_t>::max();
  for (const auto limit : {max - 2, max - 1, max}) {
    auto scheduler = MakeScheduler(std::make_shared<FakeControl>(), 2, {},
                                   {
                                       .max_pending_requests = limit,
                                       .max_pending_requests_per_client = limit,
                                   });
    auto result =
        scheduler->Submit({1}, 1, 0.0F, {}, false, ClientMetadata("client"))
            .Wait();
    Expect(result.tokens == ExpectedTokens(1, 1),
           "maximum pending limits admit work while a session is free");
  }
}

TEST_CASE("TestPendingClientsAreRoundRobinAndIndividuallyBounded") {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_pending_requests = 4,
                                     .max_pending_requests_per_client = 2,
                                 });

  auto active = scheduler->Submit({1}, 3, 0.0F, {}, false,
                                  ClientMetadata("active-client"));
  control->WaitForAdvance(1);
  auto client_a_first =
      scheduler->Submit({2}, 1, 0.0F, {}, false, ClientMetadata("client-a"));
  auto client_a_second =
      scheduler->Submit({3}, 1, 0.0F, {}, false, ClientMetadata("client-a"));
  auto client_b =
      scheduler->Submit({4}, 1, 0.0F, {}, false, ClientMetadata("client-b"));

  bool client_rejected = false;
  try {
    (void)scheduler->Submit({5}, 1, 0.0F, {}, false,
                            ClientMetadata("client-a"));
  } catch (const TextGenerationError& error) {
    client_rejected = error.code() == TextGenerationErrorCode::kClientQueueFull;
  }
  Expect(client_rejected, "one client cannot monopolize the pending queue");

  control->ReleaseAdvance();
  (void)active.Wait();
  (void)client_a_first.Wait();
  (void)client_a_second.Wait();
  (void)client_b.Wait();

  const auto events = control->Events();
  const std::size_t a_first = EventIndex(events, EventKind::kPrefill, 2);
  const std::size_t a_second = EventIndex(events, EventKind::kPrefill, 3);
  const std::size_t b_first = EventIndex(events, EventKind::kPrefill, 4);
  Expect(a_first < b_first && b_first < a_second,
         "pending clients rotate before one client receives another admission");
}

TEST_CASE("TestExpiredQueuedRequestNeverConsumesState") {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1);

  auto active = scheduler->Submit({1}, 3, 0.0F);
  control->WaitForAdvance(1);
  auto expired = scheduler->Submit(
      {2}, 1, 0.0F, {}, false,
      TextRequestMetadata{
          .client_id = "expired-client",
          .deadline = TextGenerationScheduler::Clock::now() -
                      std::chrono::milliseconds{1},
          .request_start = TextGenerationScheduler::Clock::now(),
      });
  control->ReleaseAdvance();

  bool deadline_reported = false;
  try {
    (void)expired.Wait();
  } catch (const TextGenerationError& error) {
    deadline_reported =
        error.code() == TextGenerationErrorCode::kDeadlineExceeded;
  }
  Expect(deadline_reported, "expired queued work reports a stable deadline");
  Expect(active.Wait().tokens == ExpectedTokens(1, 3),
         "expired queued work does not disturb active generation");
  Expect(control->states_created.load(std::memory_order_relaxed) == 1,
         "expired queued work never creates or acquires another state");
}

TEST_CASE("TestSlowConsumerOutputIsBoundedAndReclaimed") {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 5;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_buffered_output_bytes_per_request = 4,
                                     .max_buffered_output_bytes_total = 4,
                                 });

  auto request = scheduler->Submit({5}, 5, 0.0F, {}, true);
  std::mutex callback_mutex;
  std::condition_variable callback_condition;
  bool callback_entered = false;
  bool release_callback = false;
  bool backpressure_reported = false;
  std::jthread consumer([&] {
    try {
      (void)request.Wait([&](std::string_view) {
        std::unique_lock<std::mutex> lock(callback_mutex);
        callback_entered = true;
        control->ReleaseAdvance();
        callback_condition.notify_all();
        callback_condition.wait(lock, [&] { return release_callback; });
        return true;
      });
    } catch (const TextGenerationError& error) {
      backpressure_reported =
          error.code() == TextGenerationErrorCode::kOutputBackpressure;
    }
  });

  {
    std::unique_lock<std::mutex> lock(callback_mutex);
    const bool entered = callback_condition.wait_for(
        lock, kTestTimeout, [&] { return callback_entered; });
    Expect(entered, "slow consumer receives its first output piece");
  }
  control->WaitForInvalidations(1);
  {
    const std::lock_guard<std::mutex> lock(callback_mutex);
    release_callback = true;
  }
  callback_condition.notify_all();
  consumer.join();

  Expect(backpressure_reported,
         "bounded output queue fails a persistently slow consumer");
  Expect(scheduler->buffered_output_bytes() == 0,
         "failed slow-consumer output is fully reclaimed");
  Expect(scheduler->max_buffered_output_bytes() <= 4,
         "server-wide buffered output never exceeds its declared limit");

  const auto replacement = scheduler->Submit({6}, 2, 0.0F).Wait();
  Expect(replacement.tokens == ExpectedTokens(6, 2),
         "state is reusable after output backpressure cancellation");
}

TEST_CASE("TestGeneratedOutputLimitAppliesWithoutStreaming") {
  auto control = std::make_shared<FakeControl>();
  control->device_usable = false;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_output_bytes_per_request = 4,
                                 });

  bool output_limit_reported = false;
  try {
    (void)scheduler->Submit({7}, 3, 0.0F).Wait();
  } catch (const TextGenerationError& error) {
    output_limit_reported =
        error.code() == TextGenerationErrorCode::kOutputLimit;
  }
  Expect(output_limit_reported,
         "non-streaming generation obeys its output byte limit");
  Expect(control->device_probes == 0 && !scheduler->device_lost(),
         "a scheduler-classified failure never probes the device");
}

TEST_CASE("TestCompletedAbandonedStreamReleasesOutputBudget") {
  for (const bool replace_handle : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->block_prefill_label = 2;
    auto scheduler =
        MakeScheduler(control, 1, {},
                      {
                          .max_buffered_output_bytes_per_request = 3,
                          .max_buffered_output_bytes_total = 3,
                      });

    TextGenerationScheduler::Request barrier;
    {
      auto abandoned = scheduler->Submit({1}, 1, 0.0F, {}, true);
      barrier = scheduler->Submit({2}, 1, 0.0F);
      // The next request cannot enter this single runner until the first has
      // completed. Leave its streamed token unread, as when HTTP headers fail.
      control->WaitForPrefill(2);
      Expect(abandoned.phase() == TextRequestPhase::kTerminal &&
                 scheduler->buffered_output_bytes() == 3,
             "completed stream retains its unread output before abandonment");
      if (replace_handle)
        abandoned = {};
    }
    control->ReleasePrefill();
    Expect(barrier.Wait().tokens == ExpectedTokens(2, 1),
           "abandoning completed output leaves the active request usable");

    std::string output;
    TextGenerationScheduler::Result replacement;
    try {
      replacement = scheduler->Submit({3}, 1, 0.0F, {}, true)
                        .Wait([&](std::string_view piece) {
                          output += piece;
                          return true;
                        });
    } catch (const TextGenerationError& error) {
      Expect(false,
             std::string("replacement stream failed after abandonment: ") +
                 error.what());
    }
    Expect(replacement.tokens == ExpectedTokens(3, 1) && output == "300" &&
               !replacement.cancelled,
           "replacement stream can reuse abandoned output capacity");
    Expect(scheduler->buffered_output_bytes() == 0,
           "abandoned and consumed output leave no reserved capacity");
  }
}

TEST_CASE("TestCompletedStreamOutlivesScheduler") {
  for (const bool consume : {false, true}) {
    TextGenerationScheduler::Request request;
    {
      auto scheduler = MakeScheduler(std::make_shared<FakeControl>(), 1);
      request = scheduler->Submit({1}, 1, 0.0F, {}, true);
      // Completion of later work proves this unread stream is already done.
      (void)scheduler->Submit({2}, 1, 0.0F).Wait();
      Expect(request.phase() == TextRequestPhase::kTerminal,
             "stream completes before its scheduler is destroyed");
    }
    if (consume) {
      std::string output;
      const auto result = request.Wait([&](std::string_view piece) {
        output += piece;
        return true;
      });
      Expect(result.tokens == ExpectedTokens(1, 1) && output == "100" &&
                 !result.cancelled,
             "completed output remains readable after scheduler destruction");
    }
    // Both unread and consumed requests release their final owner here.
  }
}

TEST_CASE("TestMidGenerationAdmissionAndIsolatedTrajectories") {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2);

  auto request_a = scheduler->Submit({1, 10}, 4, 0.0F, {}, true);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20}, 2, 0.0F, {}, true);
  control->ReleaseAdvance();

  std::vector<std::string> pieces_a;
  const auto result_a = request_a.Wait([&](std::string_view piece) {
    pieces_a.emplace_back(piece);
    return true;
  });
  std::vector<std::string> pieces_b;
  const auto result_b = request_b.Wait([&](std::string_view piece) {
    pieces_b.emplace_back(piece);
    return true;
  });

  Expect(result_a.tokens == ExpectedTokens(1, 4),
         "request A follows its isolated greedy trajectory");
  Expect(result_b.tokens == ExpectedTokens(2, 2),
         "request B follows its isolated greedy trajectory");
  Expect(pieces_a.size() == 4 && pieces_b.size() == 2,
         "each client receives only its own token pieces");

  const auto events = control->Events();
  const std::size_t b_prefill = EventIndex(events, EventKind::kPrefill, 2);
  const std::size_t a_last_advance =
      EventIndex(events, EventKind::kAdvance, 1, 3);
  Expect(b_prefill < a_last_advance,
         "request B begins prefill before request A completes");
}

TEST_CASE("TestMidGenerationRequestJoinsNextDecodeBatch") {
  auto control = std::make_shared<FakeControl>();
  control->supports_batched_advance = true;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2);

  auto request_a = scheduler->Submit({1}, 8, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2}, 4, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, 8) &&
             result_b.tokens == ExpectedTokens(2, 4),
         "dynamic batching preserves both isolated trajectories");

  bool joined = false;
  for (const auto& labels : control->AdvanceBatches()) {
    joined = joined || labels == std::vector<TextRunnerToken>({1, 2}) ||
             labels == std::vector<TextRunnerToken>({2, 1});
  }
  Expect(joined,
         "request B joins request A at a decode boundary after prefill");
  Expect(result_a.physical_execution_width == 2 &&
             result_b.physical_execution_width == 2 &&
             result_a.execution_plan == "batched-w2" &&
             result_b.execution_plan == "batched-w2",
         "joined requests report the real W=2 execution plan");
}

TEST_CASE("TestFifoReplacementAdmissionWithOneSlot") {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1);

  auto request_a = scheduler->Submit({1, 10}, 2, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20}, 1, 0.0F);
  auto request_c = scheduler->Submit({3, 30}, 1, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  const auto result_c = request_c.Wait();
  Expect(!result_a.cancelled && !result_b.cancelled && !result_c.cancelled,
         "all FIFO requests complete");

  std::vector<TextRunnerToken> prefill_order;
  for (const auto& event : control->Events()) {
    if (event.kind == EventKind::kPrefill) {
      prefill_order.push_back(event.label);
    }
  }
  Expect(prefill_order == std::vector<TextRunnerToken>({1, 2, 3}),
         "replacement admission preserves FIFO order");
}

TEST_CASE("TestServerMetricsAreLive") {
  namespace metrics = gufo::server::testing;
  const auto prompt_before = metrics::TotalPromptTokens();
  const auto generated_before = metrics::TotalGenTokens();
  const auto processing_before = metrics::RequestsProcessing();
  const auto deferred_before = metrics::RequestsDeferred();
  {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler = MakeScheduler(control, 1);

    auto active = scheduler->Submit({1, 10}, 3, 0.0F);
    control->WaitForAdvance(1);
    Expect(metrics::TotalPromptTokens() - prompt_before == 2,
           "prompt tokens are counted when prefill executes");
    Expect(metrics::TotalGenTokens() - generated_before == 1,
           "generated tokens are counted before the request completes");
    Expect(metrics::RequestsProcessing() - processing_before == 1,
           "the running request is reported");

    auto queued = scheduler->Submit({2, 20}, 1, 0.0F);
    Expect(metrics::RequestsDeferred() - deferred_before == 1,
           "the waiting request is reported");
    control->ReleaseAdvance();
    const auto active_result = active.Wait();
    const auto queued_result = queued.Wait();
    Expect(active_result.tokens.size() == 3, "active request completes");
    Expect(queued_result.tokens.size() == 1, "queued request completes");
    Expect(active_result.token_metrics_recorded &&
               queued_result.token_metrics_recorded,
           "scheduler results identify live token accounting");
    gufo::server::RecordServerMetrics(active_result);
    gufo::server::RecordServerMetrics(queued_result);
    Expect(metrics::TotalPromptTokens() - prompt_before == 4,
           "HTTP completion does not count the prompt again");
    Expect(metrics::TotalGenTokens() - generated_before == 4,
           "every generated token is counted once");
  }
  Expect(metrics::RequestsProcessing() == processing_before &&
             metrics::RequestsDeferred() == deferred_before,
         "a stopped scheduler withdraws its load");
}

TEST_CASE("TestMetricsDuringCacheAdmission") {
  namespace metrics = gufo::server::testing;
  for (const bool cancel : {false, true}) {
    const auto processing_before = metrics::RequestsProcessing();
    const auto deferred_before = metrics::RequestsDeferred();
    auto control = std::make_shared<FakeControl>();
    std::binary_semaphore entered(0), release(0);
    std::atomic<bool> arm{false};
    control->snapshot_callback = [&] {
      if (arm.exchange(false)) {
        entered.release();
        release.acquire();
      }
    };
    // Capture does not hold admission: only the full slot keeps the peer
    // queued.
    auto scheduler = MakeScheduler(control, 1);
    const auto first = scheduler->Submit({1, 10}, 1, 0.0F).Wait();
    Expect(first.tokens == ExpectedTokens(1, 1), "first request completes");
    Expect(metrics::RequestsProcessing() == processing_before,
           "completed requests retire before Wait returns");

    arm.store(true);
    auto next = scheduler->Submit({1, 10, 100, 11}, 1, 0.0F);
    Expect(entered.try_acquire_for(kTestTimeout),
           "continuation admission captures its live checkpoint");
    // The capture may be the first request's idle frontier task, entered
    // before the scheduler pops this request; admission then waits for it.
    const auto admitted_deadline =
        std::chrono::steady_clock::now() + kTestTimeout;
    while (metrics::RequestsProcessing() != processing_before + 1 &&
           std::chrono::steady_clock::now() < admitted_deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    Expect(metrics::RequestsProcessing() == processing_before + 1 &&
               metrics::RequestsDeferred() == deferred_before,
           "cache preparation remains visible as processing");
    auto queued = scheduler->Submit({2, 20}, 1, 0.0F);
    Expect(metrics::RequestsDeferred() == deferred_before + 1,
           "requests waiting behind cache preparation remain deferred");
    if (cancel) {
      next.Cancel();
      queued.Cancel();
    }
    release.release();
    const auto result = next.Wait();
    const auto queued_result = queued.Wait();
    Expect(result.cancelled == cancel && queued_result.cancelled == cancel,
           "admission and queued cancellation preserve request outcomes");
    if (!cancel)
      Expect(result.cache_hit && result.cached_prompt_tokens == 3,
             "continuation still reuses the live frontier");
    Expect(metrics::RequestsProcessing() == processing_before &&
               metrics::RequestsDeferred() == deferred_before,
           "completion and cancellation retire their gauges exactly once");
  }
  auto scheduler = MakeScheduler(std::make_shared<FakeControl>(), 1);
  TextRequestMetadata metadata;
  metadata.prompt_context = std::make_shared<gufo::server::TextPromptContext>();
  bool failed = false;
  try {
    (void)scheduler->Submit({3}, 1, 0.0F, {}, false, metadata).Wait();
  } catch (const std::invalid_argument&) {
    failed = true;
  }
  Expect(failed, "unsupported prompt context fails during admission");
  Expect(metrics::RequestsProcessing() == 0 && metrics::RequestsDeferred() == 0,
         "failed admission retires its processing count");
  Expect(scheduler->Submit({4}, 1, 0.0F).Wait().tokens == ExpectedTokens(4, 1),
         "failed admission releases the session for replacement work");
}

TEST_CASE("TestSessionStatesFollowAdmittedRequests") {
  namespace metrics = gufo::server::testing;
  const auto processing_before = metrics::RequestsProcessing();
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  control->block_prefill_label = 2;
  auto scheduler = MakeScheduler(control, 2);
  const auto all_idle = [&] {
    const auto states = scheduler->SessionStates();
    return states.size() == 2 &&
           std::none_of(states.begin(), states.end(), [](const auto& state) {
             return state.processing || state.request_id != 0 ||
                    state.prompt_tokens != 0 || state.generated_tokens != 0;
           });
  };
  Expect(all_idle(), "every session starts idle");

  auto first = scheduler->Submit({1, 10}, 8, 0.0F);
  control->WaitForAdvance(1);
  auto states = scheduler->SessionStates();
  Expect(states[0].processing && states[0].request_id == first.id() &&
             states[0].prompt_tokens == 2 &&
             states[0].cached_prompt_tokens == 0 &&
             states[0].processed_prompt_tokens == 2 &&
             states[0].generated_tokens == 1 &&
             states[0].remaining_tokens == 7 && !states[1].processing,
         "a decoding request reports its session progress");
  auto second = scheduler->Submit({2, 20, 21}, 1, 0.0F);
  Expect(!scheduler->SessionStates()[1].processing,
         "a queued request does not hold a session");
  control->ReleaseAdvance();
  control->WaitForPrefill(2);
  states = scheduler->SessionStates();
  Expect(states[0].processing && states[0].request_id == first.id() &&
             states[1].processing && states[1].request_id == second.id() &&
             states[1].prompt_tokens == 3 &&
             states[1].processed_prompt_tokens == 0 &&
             states[1].generated_tokens == 0 && states[1].remaining_tokens == 1,
         "concurrent requests hold distinct sessions");
  Expect(metrics::RequestsProcessing() - processing_before == 2,
         "processing sessions match the processing gauge");
  control->ReleasePrefill();
  Expect(first.Wait().tokens.size() == 8 && second.Wait().tokens.size() == 1,
         "both requests complete");
  Expect(all_idle(), "completed requests release their sessions");

  auto cache_control = std::make_shared<FakeControl>();
  cache_control->snapshot_callback = [] {};
  auto cache_scheduler = MakeScheduler(cache_control, 2);
  (void)cache_scheduler->Submit({1, 10}, 1, 0.0F).Wait();
  {
    const std::lock_guard<std::mutex> lock(cache_control->mutex);
    cache_control->block_prefill_label = 1;
  }
  auto continuation = cache_scheduler->Submit({1, 10, 100, 11}, 2, 0.0F);
  cache_control->WaitForPrefill(1);
  const auto resumed = cache_scheduler->SessionStates().front();
  Expect(resumed.processing && resumed.request_id == continuation.id() &&
             resumed.prompt_tokens == 4 && resumed.cached_prompt_tokens == 3 &&
             resumed.processed_prompt_tokens == 0,
         "a continuation reports its cached prompt tokens");
  continuation.Cancel();
  cache_control->ReleasePrefill();
  Expect(continuation.Wait().cancelled, "continuation is cancelled");
  Expect(!cache_scheduler->SessionStates().front().processing,
         "cancelled requests release their sessions");

  auto speculative = std::make_shared<FakeControl>();
  speculative->multi_token_decode = true;
  Expect(MakeScheduler(speculative, 1)->SessionStates().front().speculative,
         "multi-token decoding is reported as speculative");
}

TEST_CASE("TestQueuedAndPrefillCancellation") {
  constexpr auto rows = "gufo_decode_submission_rows";
  const auto before = gufo::server::testing::HistogramCount(rows);
  {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler = MakeScheduler(control, 1);

    auto active = scheduler->Submit({1, 10}, 2, 0.0F);
    control->WaitForAdvance(1);
    auto queued = scheduler->Submit({2, 20}, 1, 0.0F);
    queued.Cancel();
    control->ReleaseAdvance();

    Expect(!active.Wait().cancelled, "active request completes normally");
    Expect(queued.Wait().cancelled, "queued request cancellation is reported");
    const auto events = control->Events();
    Expect(EventIndex(events, EventKind::kPrefill, 2) == events.size(),
           "cancelled queued request never acquires a model state");
    Expect(gufo::server::testing::HistogramCount(rows) - before == 2,
           "queued cancellation adds no decode submission");
  }

  {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    control->block_prefill_label = 4;
    auto scheduler = MakeScheduler(control, 2, 2);

    auto active = scheduler->Submit({1}, 4, 0.0F);
    control->WaitForAdvance(1);
    auto request = scheduler->Submit({4, 40, 41, 42}, 2, 0.0F);
    control->ReleaseAdvance();
    control->WaitForPrefill(4);
    request.Cancel();
    control->ReleasePrefill();

    const auto result = request.Wait();
    Expect(!active.Wait().cancelled,
           "active decoder survives another request cancellation");
    Expect(result.cancelled, "active-decode prefill cancellation is reported");
    Expect(EventIndex(control->Events(), EventKind::kAdvance, 4) ==
               control->Events().size(),
           "cancelled prefill never advances decode");
  }
}

TEST_CASE("TestDecodeCancellationAndStateReclamation") {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 5;
  auto scheduler = MakeScheduler(control, 1);

  auto cancelled = scheduler->Submit({5, 50}, 5, 0.0F, {}, true);
  std::size_t delivered_pieces = 0;
  const auto cancelled_result = cancelled.Wait([&](std::string_view) {
    ++delivered_pieces;
    control->ReleaseAdvance();
    return false;
  });
  Expect(cancelled_result.cancelled,
         "callback cancellation reaches the scheduler");
  Expect(delivered_pieces == 1,
         "no token is published after callback cancellation");

  auto replacement = scheduler->Submit({6, 60}, 2, 0.0F);
  const auto replacement_result = replacement.Wait();
  Expect(replacement_result.tokens == ExpectedTokens(6, 2),
         "cancelled state slot is immediately reusable");
  Expect(control->invalidations.load(std::memory_order_relaxed) >= 1,
         "decode cancellation invalidates partial model state");
}

TEST_CASE("TestFourResidentRequestsMakeProgress") {
  constexpr auto rows = "gufo_decode_submission_rows";
  const auto before = gufo::server::testing::HistogramCount(rows);
  auto control = std::make_shared<FakeControl>();
  auto scheduler = MakeScheduler(control, 4);

  std::vector<TextGenerationScheduler::Request> requests;
  for (TextRunnerToken label = 1; label <= 4; ++label) {
    requests.push_back(scheduler->Submit({label, label + 10}, 3, 0.0F));
  }
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto result = requests[index].Wait();
    Expect(result.tokens ==
               ExpectedTokens(static_cast<TextRunnerToken>(index + 1), 3),
           "C=4 serial fallback preserves isolated output");
    Expect(result.requested_logical_concurrency == 4 &&
               result.physical_execution_width == 1 &&
               result.execution_plan == "serial-fallback",
           "C=4 telemetry exposes the physical serial fallback");
  }
  Expect(gufo::server::testing::HistogramCount(rows) - before == 12,
         "serial fallback counts each scalar runner call");
}

TEST_CASE("TestRunnerFailureInvalidatesAndDoesNotPoisonReplacement") {
  constexpr auto rows = "gufo_decode_submission_rows";
  const auto before = gufo::server::testing::HistogramCount(rows);
  auto control = std::make_shared<FakeControl>();
  control->throw_advance_label = 9;
  auto scheduler = MakeScheduler(control, 1);

  bool failed = false;
  try {
    auto request = scheduler->Submit({9, 90}, 2, 0.0F);
    (void)request.Wait();
  } catch (const std::runtime_error& exception) {
    failed = std::string_view(exception.what()) ==
             "injected scheduler runner failure";
  }
  Expect(failed, "runner failure reaches the submitting client");
  Expect(gufo::server::testing::HistogramCount(rows) - before == 1,
         "a failed advance still counts as one submission");
  Expect(!scheduler->SessionStates().front().processing,
         "a failed request releases its visible session");
  // A probe still pending at its bound also reports a usable device.
  Expect(control->device_probes == 1 && !scheduler->device_lost(),
         "a failure on a usable device is probed once and stays recoverable");

  control->throw_advance_label.reset();
  auto replacement = scheduler->Submit({8, 80}, 2, 0.0F);
  Expect(replacement.Wait().tokens == ExpectedTokens(8, 2),
         "replacement request succeeds after runner failure");
  Expect(control->device_probes == 1, "successful work never probes");
}

/// An idle scheduler tells the runner on going idle and keeps telling it
/// while idle, so it can return memory only running work holds (Flash-Next's
/// wide pass scratch, the RAM cache under host pressure); running work does
/// not, and device probes keep their own interval.
TEST_CASE("TestIdleNotifiesRunnerWhileIdle") {
  auto control = std::make_shared<FakeControl>();
  TextSchedulerPolicy policy{.idle_interval = std::chrono::milliseconds(5)};
  auto scheduler = MakeScheduler(control, 1, {}, policy);
  const auto wait_for = [&](auto predicate, const char* message) {
    std::unique_lock lock(control->mutex);
    Expect(control->condition.wait_for(lock, kTestTimeout, predicate), message);
  };
  wait_for([&] { return control->idle_calls >= 3; },
           "a scheduler that starts idle keeps telling the runner");
  control->block_prefill_label = 1;
  auto request = scheduler->Submit({1, 10, 11}, 2, 0.0F);
  control->WaitForPrefill(1);
  const auto during = control->idle_calls.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  Expect(control->idle_calls == during, "running work is not idle");
  control->ReleasePrefill();
  Expect(request.Wait().tokens == ExpectedTokens(1, 2),
         "the request completes normally");
  wait_for([&] { return control->idle_calls >= during + 2; },
           "the scheduler tells the runner again once the work is done");
  scheduler.reset();

  // A long probe interval does not slow the idle calls, which keep their own
  // interval, nor do they probe the device.
  auto slow = std::make_shared<FakeControl>();
  auto quiet = MakeScheduler(
      slow, 1, {},
      TextSchedulerPolicy{.device_probe_interval = std::chrono::hours(1),
                          .awake_interval = std::chrono::milliseconds(0),
                          .idle_interval = std::chrono::milliseconds(5)});
  {
    std::unique_lock lock(slow->mutex);
    Expect(slow->condition.wait_for(lock, kTestTimeout,
                                    [&] { return slow->idle_calls >= 3; }),
           "idle calls repeat at their own interval");
  }
  Expect(slow->idle_probes == 0, "idle calls do not probe the device");
}

/// A device that sleeps deeply is probed often enough to stay awake for a
/// while after the last work, then left to sleep.
TEST_CASE("TestIdleKeepsDeviceAwakeForAWhile") {
  auto control = std::make_shared<FakeControl>();
  auto scheduler = MakeScheduler(
      control, 1, {},
      TextSchedulerPolicy{.device_probe_interval = std::chrono::hours(1),
                          .awake_interval = std::chrono::milliseconds(5),
                          .awake_time = std::chrono::milliseconds(200),
                          .idle_interval = std::chrono::hours(1)});
  const auto probed_again = [&](std::size_t probes, const char* message) {
    std::unique_lock lock(control->mutex);
    Expect(control->condition.wait_for(
               lock, kTestTimeout,
               [&] { return control->idle_probes >= probes + 3; }),
           message);
  };
  const auto asleep = [&] {
    const auto deadline = TextGenerationScheduler::Clock::now() + kTestTimeout;
    while (TextGenerationScheduler::Clock::now() < deadline) {
      const auto probes = control->idle_probes.load();
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
      if (control->idle_probes == probes)
        return true;
    }
    return false;
  };
  probed_again(0, "an idle scheduler keeps the device awake");
  Expect(asleep(), "the probes stop after the awake time");
  const auto probes = control->idle_probes.load();
  Expect(
      scheduler->Submit({1, 10}, 2, 0.0F).Wait().tokens == ExpectedTokens(1, 2),
      "work after the awake time completes normally");
  probed_again(probes, "new work starts the awake time again");
}

/// A host short of its reserve after promises (#932) refuses new work with
/// a retryable insufficient_memory until the shortfall is small again; work
/// already queued is not affected.
TEST_CASE("TestHostShortfallRefusesAdmission") {
  constexpr std::uint64_t gib = std::uint64_t{1} << 30;
  auto control = std::make_shared<FakeControl>();
  auto runner = std::make_shared<FakeRunner>(control);
  auto pool = std::make_shared<TextRunnerPool>(std::move(runner), 1);
  std::atomic<std::uint64_t> available{64 * gib};
  pool->SetHostSampler([&] {
    return gufo::ext::HostMemorySample{.available = available.load()};
  });
  auto scheduler = std::make_unique<TextGenerationScheduler>(pool);
  Expect(
      scheduler->Submit({1, 10}, 2, 0.0F).Wait().tokens == ExpectedTokens(1, 2),
      "a host with room admits work");
  // 3 GiB available: 1 GiB short of the 4 GiB reserve, within the margin.
  available = 3 * gib;
  Expect(
      scheduler->Submit({2, 20}, 2, 0.0F).Wait().tokens == ExpectedTokens(2, 2),
      "a shortfall within the admission margin still admits");
  // 1 GiB available: 3 GiB short.
  available = 1 * gib;
  bool refused = false;
  try {
    (void)scheduler->Submit({3, 30}, 2, 0.0F);
  } catch (const TextGenerationError& error) {
    refused = error.code() == TextGenerationErrorCode::kInsufficientMemory &&
              error.http_status() == 503 && error.retryable() &&
              error.required_bytes() == 3 * gib;
  }
  Expect(refused, "a host deep below its reserve refuses with 503");
  // State promised to sessions is not memory in use: it never refuses.
  pool->SetHostSampler([&] {
    return gufo::ext::HostMemorySample{.available = 20 * gib,
                                       .outstanding = 30 * gib};
  });
  Expect(
      scheduler->Submit({5, 50}, 2, 0.0F).Wait().tokens == ExpectedTokens(5, 2),
      "promised state alone does not refuse admission");
  pool->SetHostSampler([&] {
    return gufo::ext::HostMemorySample{.available = available.load()};
  });
  available = 64 * gib;
  Expect(
      scheduler->Submit({4, 40}, 2, 0.0F).Wait().tokens == ExpectedTokens(4, 2),
      "admission resumes once memory is back");
}

TEST_CASE("TestIdleDeviceProbe") {
  using Status = TextModelRunner::DeviceProbeStatus;
  auto control = std::make_shared<FakeControl>();
  control->idle_probe_status = Status::kPending;
  TextSchedulerPolicy policy{.device_probe_interval =
                                 std::chrono::milliseconds(10)};
  const auto before = gufo::server::testing::DeviceLostTotal();
  auto scheduler = MakeScheduler(control, 1, {}, policy);
  {
    std::unique_lock lock(control->mutex);
    Expect(
        control->condition.wait_for(lock, kTestTimeout,
                                    [&] { return control->idle_probes >= 2; }),
        "an idle scheduler submits/polls without generation or HTTP traffic");
  }
  Expect(!scheduler->device_lost(), "pending probe is inconclusive");
  Expect(gufo::server::testing::DeviceLostTotal() == before,
         "pending probes do not count as losses");
  control->block_prefill_label = 1;
  auto request = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForPrefill(1);
  const auto probes = control->idle_probes.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  Expect(control->idle_probes == probes,
         "a pending idle probe never polls during active inference");
  control->ReleasePrefill();
  Expect(request.Wait().tokens == ExpectedTokens(1, 2),
         "arriving inference succeeds with an outstanding probe");
  control->idle_probe_status = Status::kLost;
  const auto deadline = TextGenerationScheduler::Clock::now() + kTestTimeout;
  while (!scheduler->device_lost() &&
         TextGenerationScheduler::Clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Expect(scheduler->device_lost(), "idle probe loss is fatal and sticky");
  scheduler.reset();
  Expect(gufo::server::testing::DeviceLostTotal() == before + 1,
         "confirmed idle loss increments the counter once");
}

TEST_CASE("TestStallMonitor") {
  const auto stall_timeout = std::chrono::milliseconds(500);
  const auto before = gufo::server::testing::DeviceLostTotal();
  {
    auto control = std::make_shared<FakeControl>();
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 1);
    auto request = scheduler->Submit({1}, 2, 0.0F);
    control->WaitForPrefill(1);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    Expect(!scheduler->device_lost(),
           "a blocked work unit is not reported without a stall timeout");
    control->ReleasePrefill();
    Expect(request.Wait().tokens == ExpectedTokens(1, 2),
           "the blocked request completes once released");
  }
  auto control = std::make_shared<FakeControl>();
  TextSchedulerPolicy policy{.stall_timeout = stall_timeout};
  auto scheduler = MakeScheduler(control, 1, {}, policy);
  std::this_thread::sleep_for(stall_timeout + stall_timeout / 2);
  Expect(!scheduler->device_lost(), "an idle scheduler is never stalled");
  auto healthy = scheduler->Submit({8, 80}, 2, 0.0F);
  Expect(healthy.Wait().tokens == ExpectedTokens(8, 2) &&
             !scheduler->device_lost(),
         "a progressing request is not reported");

  control->block_prefill_label = 1;
  auto stalled = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForPrefill(1);
  const auto deadline = TextGenerationScheduler::Clock::now() + kTestTimeout;
  while (!scheduler->device_lost() &&
         TextGenerationScheduler::Clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Expect(scheduler->device_lost(),
         "a work unit that never returns is reported as a lost device");
  Expect(gufo::server::testing::DeviceLostTotal() == before + 1,
         "a stall increments the loss counter once");
  bool rejected = false;
  try {
    (void)scheduler->Submit({8, 80}, 2, 0.0F);
  } catch (const TextGenerationError& error) {
    rejected = error.code() == TextGenerationErrorCode::kDeviceLost;
  }
  Expect(rejected, "submissions after a stall fail before admission");
  // Let the fake work unit return so the scheduler thread can be joined.
  control->ReleasePrefill();
  bool failed = false;
  try {
    (void)stalled.Wait();
  } catch (const TextGenerationError& error) {
    failed = error.code() == TextGenerationErrorCode::kDeviceLost;
  }
  Expect(failed, "the stalled request reports device_lost");

  // A shared checkpoint capture that never completes. It runs on its own
  // thread, so the scheduler loop keeps turning and serves a peer, but the
  // requests parked on the capture make no progress.
  auto capture_control = SharedPrefixControl(true);
  capture_control->block_prefill_label = 1;
  std::binary_semaphore entered(0), release(0);
  std::atomic<unsigned> captures{0};
  capture_control->snapshot_callback = [&] {
    if (captures.fetch_add(1) == 0) {
      entered.release();
      (void)release.try_acquire_for(2 * kTestTimeout);
    }
  };
  auto capturing = MakeScheduler(capture_control, 3, {}, policy);
  const auto shared_prompt = SharedPrompt(1200, 7000, 100);
  auto leader = capturing->Submit(shared_prompt, 2, 0.0F);
  capture_control->WaitForPrefill(1);
  auto follower = capturing->Submit(shared_prompt, 2, 0.0F);
  capture_control->ReleasePrefill();
  Expect(entered.try_acquire_for(kTestTimeout),
         "the shared checkpoint capture starts");
  Expect(capturing->Submit({2, 20}, 2, 0.0F).Wait().tokens ==
                 ExpectedTokens(2, 2) &&
             !capturing->device_lost(),
         "the scheduler serves a peer while the capture is pending");
  const auto capture_deadline =
      TextGenerationScheduler::Clock::now() + kTestTimeout;
  while (!capturing->device_lost() &&
         TextGenerationScheduler::Clock::now() < capture_deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Expect(capturing->device_lost(),
         "a capture that never completes is reported as a lost device");
  release.release();
  for (auto* parked : {&leader, &follower}) {
    try {
      (void)parked->Wait();
    } catch (const TextGenerationError&) {
      // Either outcome is fine; the request must not hang.
    }
  }
}

TEST_CASE("TestLongPrefillIsNotAStall") {
  const auto stall_timeout = std::chrono::milliseconds(500);
  auto control = std::make_shared<FakeControl>();
  std::atomic<bool> hang{false};
  std::binary_semaphore release(0);
  control->poll_during_prefill =
      [&](const TextRunnerState::CancellationCheck& check) {
        const auto end =
            TextGenerationScheduler::Clock::now() + 2 * stall_timeout;
        while (TextGenerationScheduler::Clock::now() < end) {
          if (check())
            return;
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (hang)
          (void)release.try_acquire_for(kTestTimeout);
      };
  auto scheduler =
      MakeScheduler(control, 1, {}, {.stall_timeout = stall_timeout});
  bool completed = false;
  try {
    completed =
        scheduler->Submit({1}, 2, 0.0F).Wait().tokens == ExpectedTokens(1, 2);
  } catch (const TextGenerationError&) {
  }
  Expect(
      completed && !scheduler->device_lost(),
      "a pass that runs past the stall timeout between chunks is not a stall");

  hang = true;
  auto stalled = scheduler->Submit({2}, 2, 0.0F);
  const auto deadline =
      TextGenerationScheduler::Clock::now() + 2 * stall_timeout + kTestTimeout;
  while (!scheduler->device_lost() &&
         TextGenerationScheduler::Clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Expect(scheduler->device_lost(),
         "a pass that stops making progress is reported as a lost device");
  release.release();
  try {
    (void)stalled.Wait();
  } catch (const TextGenerationError&) {
  }
}

TEST_CASE("TestDeviceLossIsStickyAndReported") {
  auto control = std::make_shared<FakeControl>();
  control->throw_advance_label = 9;
  control->block_advance_label = 9;
  control->device_usable = false;
  auto scheduler = MakeScheduler(control, 2);

  const auto expect_device_lost = [](const auto& action,
                                     std::string_view message) {
    bool lost = false;
    try {
      action();
    } catch (const TextGenerationError& error) {
      lost = error.code() == TextGenerationErrorCode::kDeviceLost &&
             error.http_status() == 503 &&
             std::string_view(error.stable_code()) == "device_lost" &&
             std::string_view(error.what()) == gufo::server::kDeviceLostMessage;
    }
    Expect(lost, message);
  };
  auto failing = scheduler->Submit({9, 90}, 2, 0.0F);
  control->WaitForAdvance(9);
  const auto invalidations_before_loss = control->invalidations.load();
  auto queued = scheduler->Submit({8, 80}, 2, 0.0F);
  auto cancelled = scheduler->Submit({7, 70}, 2, 0.0F);
  cancelled.Cancel();
  control->ReleaseAdvance();
  expect_device_lost([&] { (void)failing.Wait(); },
                     "a failure on a lost device reports device_lost");
  Expect(scheduler->device_lost() && control->device_probes == 1,
         "the failing work unit probes the device once");
  expect_device_lost([&] { (void)queued.Wait(); },
                     "queued work fails without touching the lost device");
  expect_device_lost([&] { (void)cancelled.Wait(); },
                     "shutdown never resets a cancelled lost-device request");
  Expect(control->invalidations == invalidations_before_loss,
         "lost-device failure skips state invalidation and its HIP cleanup");
  const auto states = scheduler->SessionStates();
  Expect(std::none_of(states.begin(), states.end(),
                      [](const auto& state) { return state.processing; }),
         "device loss retires visible sessions without HIP cleanup");
  const auto events = control->Events();
  Expect(std::none_of(events.begin(), events.end(),
                      [](const auto& event) { return event.label != 9; }),
         "no peer performs model work after loss");

  control->throw_advance_label.reset();
  control->device_usable = true;
  expect_device_lost([&] { (void)scheduler->Submit({8, 80}, 2, 0.0F); },
                     "submissions after device loss fail before admission");
  Expect(control->device_probes == 1, "device loss is never probed again");
}

TEST_CASE("TestLayeredPrefillBatchesDecodersPerRound") {
  TestLayeredPrefillBatchesDecodersPerRound(1);
  TestLayeredPrefillBatchesDecodersPerRound(2);
}

}  // namespace
