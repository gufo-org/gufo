#include "tests/serving/text/text_generation_scheduler_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("TestStopSequencesPreserveExecutedState") {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool multi : {false, true}) {
    for (const bool preview : {false, true}) {
      for (const bool first : {false, true}) {
        auto control = std::make_shared<FakeControl>();
        control->incremental_text_is_exact = true;
        control->multi_token_decode = multi;
        control->preview_first_token = preview;
        control->snapshot_callback = [] {};
        control->output_pieces =
            first ? std::vector<std::string>{"<STOP>tail", "later", "last"}
                  : std::vector<std::string>{"ab<ST", "OP>tail", "later"};
        auto scheduler = MakeScheduler(control, 1);
        TextGenerationScheduler::RequestMetadata metadata;
        metadata.stop_sequences = {"<STOP>"};
        std::string streamed;
        gufo::sampling::SamplingConfig config;
        config.logprobs = 2;
        std::size_t logprob_tokens = 0;
        auto request =
            scheduler->Submit({1, 10}, 8, config, {}, true, metadata);
        const auto result =
            request.Wait([&](const gufo::server::TokenPiece& piece) {
              streamed += piece.text;
              logprob_tokens += piece.logprobs != nullptr;
              return true;
            });
        Expect(
            result.finish_reason == Finish::kStopSequence && !result.cancelled,
            "stop sequence is a successful completion");
        Expect(result.stop_sequence == "<STOP>" &&
                   result.text == (first ? "" : "ab") &&
                   streamed == result.text,
               "neither the stop marker nor speculative tail leaks");
        Expect(result.tokens.size() == (first ? 1U : 2U) &&
                   result.completion_tokens == result.tokens.size(),
               "usage includes the token that completed the stop");
        Expect(logprob_tokens == result.tokens.size() &&
                   result.logprobs.size() == result.tokens.size(),
               "stop filtering retains selected metadata and discards the "
               "speculative tail");
        // Repeating the prompt must not resume from an incorrectly labelled
        // generated frontier, including when preview or a speculative tail ran.
        const auto replay =
            scheduler->Submit({1, 10}, 8, config, {}, true, metadata).Wait();
        Expect(replay.tokens == result.tokens && replay.text == result.text,
               "a stopped request leaves a safe reusable prompt cache");
      }
    }
  }
}

TEST_CASE("TestStopPrefixFlushAndBatchIsolation") {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->incremental_text_is_exact = true;
    control->multi_token_decode = multi;
    control->batched_multi_token_decode = multi;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    control->output_pieces = {"hello", "<ST", "OP>tail", "ST"};
    auto scheduler = MakeScheduler(control, 2);
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.stop_sequences = {"<STOP>"};
    auto first = scheduler->Submit({1}, 8, 0.0F, {}, true, metadata);
    control->WaitForPrefill(1);
    auto peer = scheduler->Submit({2}, 4, 0.0F);
    control->ReleasePrefill();
    const auto stopped = first.Wait();
    const auto full = peer.Wait();
    Expect(stopped.text == "hello" &&
               stopped.finish_reason == Finish::kStopSequence,
           "batched request stops on its own marker");
    Expect(full.text == "hello<STOP>tailST" &&
               full.finish_reason == Finish::kLength,
           "peer without stop sequences keeps every accepted token");
    metadata.stop_sequences = {"STXYZ"};
    for (const std::size_t limit : {4U, 8U}) {
      std::string streamed;
      const auto result =
          scheduler->Submit({4}, limit, 0.0F, {}, true, metadata)
              .Wait([&](std::string_view piece) {
                streamed += piece;
                return true;
              });
      Expect(result.text == "hello<STOP>tailST" && streamed == result.text &&
                 result.stop_sequence.empty() &&
                 result.finish_reason ==
                     (limit == 4 ? Finish::kLength : Finish::kStop),
             "unmatched stop prefix is flushed on both EOS and length");
    }
  }
}

// Text a runner holds back until a later token shows what it is (Inkling's
// call headers) ends the reply when generation stops first: on a stop token
// or the token limit, counting a final token that was never advanced, and
// through the stop-sequence filter.
TEST_CASE("TestHeldTextEndsTheReply") {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool multi : {false, true}) {
    for (const bool final_advance : {true, false}) {
      const auto make = [&] {
        auto control = std::make_shared<FakeControl>();
        control->incremental_text_is_exact = true;
        control->multi_token_decode = multi;
        control->final_token_advance_required = final_advance;
        control->output_pieces = {"a", "", ""};
        control->held_text = "HELD";
        return control;
      };
      const auto run = [](const std::shared_ptr<FakeControl>& control,
                          std::size_t limit,
                          std::vector<std::string> stops = {}) {
        auto scheduler = MakeScheduler(control, 1);
        TextGenerationScheduler::RequestMetadata metadata;
        metadata.stop_sequences = std::move(stops);
        std::string streamed;
        auto result = scheduler->Submit({1}, limit, 0.0F, {}, true, metadata)
                          .Wait([&](std::string_view piece) {
                            streamed += piece;
                            return true;
                          });
        Expect(streamed == result.text, "held text streams as it ends");
        return result;
      };

      const auto stopped = run(make(), 8);
      Expect(stopped.finish_reason == Finish::kStop &&
                 stopped.stop_token == 77u && stopped.text == "aHELD" &&
                 stopped.tokens.size() == 3 && !stopped.piece_ends.empty() &&
                 stopped.piece_ends.back() == stopped.text.size(),
             "a stop token publishes the held text after the last piece");

      const auto capped = run(make(), 2);
      const bool unadvanced = !multi && !final_advance;
      Expect(capped.finish_reason == Finish::kLength &&
                 capped.text == (unadvanced ? "aHELD*" : "aHELD"),
             "the token limit publishes the held text, counting a final "
             "token that was not advanced");

      const auto matched = run(make(), 8, {"EL"});
      Expect(matched.finish_reason == Finish::kStopSequence &&
                 !matched.stop_token && matched.stop_sequence == "EL" &&
                 matched.text == "aH",
             "held text passes the stop-sequence filter, which then ends the "
             "reply in place of the stop token");

      auto control = make();
      control->held_text.clear();
      const auto plain = run(control, 8);
      Expect(plain.finish_reason == Finish::kStop && plain.text == "a",
             "nothing held adds nothing");
    }
  }
}

TEST_CASE("TestCancellationWithBufferedStopPrefix") {
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->incremental_text_is_exact = true;
    control->multi_token_decode = multi;
    control->block_advance_label = 1;
    control->output_pieces = {"safe<ST", "OP>tail", "end"};
    auto scheduler = MakeScheduler(control, 1);
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.stop_sequences = {"<STOP>"};
    auto request = scheduler->Submit({1}, 8, 0.0F, {}, true, metadata);
    control->WaitForAdvance(1);
    request.Cancel();
    control->ReleaseAdvance();
    std::string streamed;
    const auto result = request.Wait([&](std::string_view piece) {
      streamed += piece;
      return true;
    });
    Expect(
        result.cancelled &&
            result.finish_reason ==
                gufo::server::TextGenerationBackend::FinishReason::kCancelled &&
            streamed.find("<ST") == std::string::npos,
        "cancellation does not flush a buffered stop prefix");
    const auto replacement = scheduler->Submit({2}, 3, 0.0F).Wait();
    Expect(!replacement.cancelled && replacement.text == "safe<STOP>tailend",
           "cancellation with a partial stop releases the runner");
  }
}
}  // namespace

TEST_CASE("TestFirstTokenPrecedesSnapshotAndPreservesBudget") {
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = multi;
    control->preview_first_token = true;
    std::binary_semaphore captured(0), release(0);
    std::atomic<unsigned> captures{0};
    control->snapshot_callback = [&] {
      if (captures.fetch_add(1) == 0) {
        captured.release();
        release.acquire();
      }
    };
    auto scheduler = MakeScheduler(control, 1);
    auto request = scheduler->Submit({1, 10}, 7, 0.0F, {}, true);
    std::counting_semaphore<16> first_token(0);
    auto result = std::async(std::launch::async, [&] {
      return request.Wait([&](std::string_view) {
        first_token.release();
        return true;
      });
    });
    Expect(captured.try_acquire_for(kTestTimeout), "snapshot capture reached");
    const bool published = first_token.try_acquire_for(std::chrono::seconds(1));
    release.release();
    Expect(published, "first token is delivered while snapshot capture blocks");
    Expect(result.get().tokens == ExpectedTokens(1, 7),
           "preview is emitted once and counts toward the original budget");
  }
  for (const std::size_t limit : {1U, 7U}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = true;
    control->preview_first_token = true;
    control->batched_multi_token_decode = true;
    control->supports_batched_advance = true;
    auto scheduler = MakeScheduler(control, 4);
    std::vector<TextGenerationScheduler::Request> requests;
    for (TextRunnerToken label = 1; label <= 4; ++label)
      requests.push_back(scheduler->Submit({label, 10}, limit, 0.0F));
    for (std::size_t index = 0; index < requests.size(); ++index)
      Expect(requests[index].Wait().tokens ==
                 ExpectedTokens(static_cast<TextRunnerToken>(index + 1), limit),
             "batched previews retain independent token limits");
  }
}

TEST_CASE("TestSnapshotDoesNotBlockOtherRequests") {
  for (const auto [multi, history] :
       {std::pair{false, false}, {true, false}, {false, true}, {true, true}}) {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 4096;
    control->multi_token_decode = multi;
    control->preview_first_token = true;
    control->supports_batched_advance = true;
    control->batched_multi_token_decode = multi;
    std::binary_semaphore entered(0), release(0);
    std::atomic<unsigned> captures{0};
    control->snapshot_callback = [&] {
      if (captures.fetch_add(1) == 0) {
        entered.release();
        release.acquire();
      }
    };
    auto scheduler = MakeScheduler(control, 2, 2);
    const std::vector<TextRunnerToken> prompt =
        history ? std::vector<TextRunnerToken>(2200, 1)
                : std::vector<TextRunnerToken>{1, 10};
    auto first = scheduler->Submit(prompt, 7, 0.0F);
    const bool started = entered.try_acquire_for(kTestTimeout);
    auto second = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 7, 0.0F);
    auto result = std::async(std::launch::async, [&] { return second.Wait(); });
    const bool independent =
        result.wait_for(kTestTimeout) == std::future_status::ready;
    release.release();
    Expect(started && independent,
           "neither an intermediate nor a final capture blocks other requests");
    const auto second_result = result.get();
    Expect(second_result.tokens == ExpectedTokens(2, 7),
           "other request stays independent");
    Expect(second_result.max_prefill_chunk_tokens == 2 &&
               second_result.prefill_chunks == 4,
           "prefill stays bounded while an already-published request captures");
    const auto first_result = first.Wait();
    Expect(first_result.tokens == ExpectedTokens(1, 7),
           "captured request resumes exactly");
    const double advance_ms =
        control->first_request_advance_ns.load(std::memory_order_relaxed) / 1e6;
    Expect(advance_ms > 0 && first_result.decode_ms >= advance_ms,
           "async snapshot time must not be subtracted from timed model work");
    auto cached = scheduler->Submit(prompt, 7, 0.0F).Wait();
    Expect(cached.cache_hit && cached.tokens == ExpectedTokens(1, 7),
           "asynchronous capture retains the immutable prompt frontier");
  }
}

// A speculative runner that batches only plain advances defers a published
// token while its snapshot captures. When that request later decodes alone,
// the multi-token step must advance the deferred token first instead of
// failing with a pending token.
TEST_CASE("TestDeferredAdvanceResumesMultiTokenDecode") {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->multi_token_decode = true;
  control->batched_multi_token_decode = false;
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  std::binary_semaphore entered(0), release(0);
  std::atomic<unsigned> captures{0};
  // Both prompts capture concurrently, so gate the first request's capture by
  // its label: gating the peer's would keep the peer from finishing.
  control->labeled_snapshot_callback = [&](TextRunnerToken label) {
    if (label == 1 && captures.fetch_add(1) == 0) {
      entered.release();
      if (!release.try_acquire_for(kTestTimeout))
        throw std::runtime_error("snapshot gate timed out");
    }
  };
  auto scheduler = MakeScheduler(control, 2, 2);
  auto first = scheduler->Submit({1, 10}, 7, 0.0F);
  control->WaitForPrefill(1);
  auto second = scheduler->Submit({2, 20}, 2, 0.0F);
  control->ReleasePrefill();
  const bool started = entered.try_acquire_for(kTestTimeout);
  // The peer finishes while the first request still captures, so the first
  // returns to decoding alone with its published token not yet advanced.
  auto peer = std::async(std::launch::async, [&] { return second.Wait(); });
  const bool peer_done =
      peer.wait_for(kTestTimeout) == std::future_status::ready;
  release.release();
  Expect(started && peer_done, "the peer finishes during the first capture");
  const auto second_result = peer.get();
  Expect(second_result.tokens == ExpectedTokens(2, 2),
         "peer finishes during the capture");
  const auto first_result = first.Wait();
  Expect(first_result.tokens == ExpectedTokens(1, 7),
         "deferred advance resumes multi-token decode exactly");
}

// A restore's copies run beside a running decoder instead of stopping it, but
// only where they run on a copy engine: without one they would wait behind
// decode work, so the restore stops the decoder as before. A restore shorter
// than a decode round also stops it: beside, it would wait for the round.
void CheckRestoreBesideDecoders(bool engine, bool longer_than_round = true) {
  const bool beside = engine && longer_than_round;
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->snapshots = true;
  control->restore_beside_decode = engine;
  const auto advances = [&] {
    std::size_t count = 0;
    for (const auto& event : control->Events())
      count += event.kind == EventKind::kAdvance && event.label == 2;
    return count;
  };
  std::atomic<bool> armed{false}, restoring{false}, decoded{false};
  control->restore_callback = [&] {
    if (!armed || restoring.exchange(true))
      return;
    const auto before = advances();
    // Inline, no decoder may step: wait long enough to see one.
    const auto deadline =
        std::chrono::steady_clock::now() +
        (beside ? kTestTimeout : std::chrono::milliseconds(100));
    while (std::chrono::steady_clock::now() < deadline &&
           advances() < before + 3)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    decoded = advances() != before;
  };
  // The fake checkpoint is small: copy it beside decoders all the same,
  // unless its estimate counts against their rounds (500 us each here).
  TextSchedulerPolicy policy;
  policy.restore_beside_decoders_after = {};
  if (longer_than_round)
    policy.restore_beside_rounds = 0;
  auto scheduler = MakeScheduler(control, 2, 2, policy);
  const std::vector<TextRunnerToken> history(2200, 1);
  Expect(!scheduler->Submit(history, 2, 0.0F).Wait().cancelled,
         "history request completes");
  control->advance_delay_us = 500;
  auto decoder = scheduler->Submit({2, 20}, 2000, 0.0F);
  while (advances() == 0)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  // Diverges after the history's 2,048-token checkpoint: no live frontier
  // continues it, so admission restores that checkpoint from RAM.
  std::vector<TextRunnerToken> branch(history.begin(), history.begin() + 2100);
  branch.push_back(9);
  armed = true;
  const auto restored = scheduler->Submit(branch, 2, 0.0F).Wait();
  control->advance_delay_us = 0;
  Expect(restoring && restored.cache_hit && restored.cache_restore_bytes > 0,
         "the branch restores a RAM checkpoint");
  Expect(decoded == beside,
         beside   ? "the decoder advances while the restore copies"
         : engine ? "a restore shorter than a decode round stops the decoder"
                  : "without an engine the restore stops the decoder");
  Expect(!decoder.Wait().cancelled, "the decoder completes");
  scheduler.reset();
}

TEST_CASE("TestRestoreCopiesRunBesideDecoders") {
  CheckRestoreBesideDecoders(true);
  CheckRestoreBesideDecoders(false);
  CheckRestoreBesideDecoders(true, false);
}

// The copies run on a thread of their own, whose error must reach the
// admission. It comes after the last piece here: before it, the cache's own
// check would refuse the incomplete restore too.
TEST_CASE("TestRestoreThatFailsBesideDecodersIsRecomputed") {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->snapshots = true;
  std::atomic<std::size_t> pieces{0}, last{0};
  std::atomic<bool> beside{true}, failed{false};
  control->restored_piece_callback = [&] {
    beside = beside && gufo::cache::CopyingBesideDecode();
    if (++pieces < last || last == 0)
      return;
    failed = true;
    throw std::runtime_error("the restore failed");
  };
  TextSchedulerPolicy policy;
  policy.restore_beside_decoders_after = {};
  policy.restore_beside_rounds = 0;
  auto scheduler = MakeScheduler(control, 2, 2, policy);
  const std::vector<TextRunnerToken> history(2200, 1);
  Expect(!scheduler->Submit(history, 2, 0.0F).Wait().cancelled,
         "history request completes");
  control->advance_delay_us = 500;
  auto decoder = scheduler->Submit({2, 20}, 3000, 0.0F);
  const auto decoding = [&] {
    const auto events = control->Events();
    return std::ranges::any_of(events, [](const auto& event) {
      return event.kind == EventKind::kAdvance && event.label == 2;
    });
  };
  while (!decoding())
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  const auto branch = [&](TextRunnerToken end) {
    std::vector<TextRunnerToken> prompt(history.begin(),
                                        history.begin() + 2100);
    prompt.push_back(end);
    return scheduler->Submit(prompt, 2, 0.0F).Wait();
  };
  const auto restored = branch(9);
  Expect(restored.cache_restore_bytes > 0 && pieces > 0,
         "the first branch restores");
  last = pieces.exchange(0);
  const auto computed = branch(8);
  control->advance_delay_us = 0;
  Expect(failed && beside, "the last piece fails, beside the decoder");
  Expect(!computed.cancelled && computed.cache_restore_bytes == 0 &&
             computed.cached_prompt_tokens == 0,
         "nothing of the failed restore is kept");
  Expect(computed.tokens == ExpectedTokens(1, 2),
         "the request computes its whole prompt");
  Expect(!decoder.Wait().cancelled, "the decoder completes");
  scheduler.reset();
}

TEST_CASE("TestCapturedDecoderResumesBeforeMorePrefill") {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->preview_first_token = true;
  control->block_prefill_label = 2;
  std::binary_semaphore entered(0), release(0), finished(0);
  std::atomic<unsigned> captures{0};
  control->snapshot_callback = [&] {
    if (captures.fetch_add(1) == 0) {
      entered.release();
      release.acquire();
      finished.release();
    }
  };
  auto scheduler = MakeScheduler(control, 2, 2);
  auto first = scheduler->Submit({1, 10}, 3, 0.0F);
  Expect(entered.try_acquire_for(kTestTimeout), "first capture starts");
  auto second = scheduler->Submit({2, 20, 21, 22, 23, 24, 25, 26, 27}, 1, 0.0F);
  // Finish the capture while the peer's bounded chunk is still running.
  control->WaitForPrefill(2);
  release.release();
  Expect(finished.try_acquire_for(kTestTimeout), "first capture finishes");
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  control->ReleasePrefill();
  Expect(first.Wait().tokens == ExpectedTokens(1, 3),
         "captured request resumes exactly");
  Expect(second.Wait().tokens == ExpectedTokens(2, 1),
         "peer prefill completes");
  const auto events = control->Events();
  const auto position = [&](EventKind kind, TextRunnerToken label,
                            std::size_t occurrence) {
    for (std::size_t index = 0; index < events.size(); ++index)
      if (events[index].kind == kind && events[index].label == label &&
          occurrence-- == 0)
        return index;
    return events.size();
  };
  Expect(
      position(EventKind::kAdvance, 1, 0) < position(EventKind::kPrefill, 2, 1),
      "a request leaving capture decodes before another peer chunk");
}

TEST_CASE("TestCapturedPrefillResumesBeforeRepeatedPeerPrefill") {
  const auto started = std::chrono::steady_clock::now();
  for (const bool older_waiter : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 4096;
    control->preview_first_token = true;
    control->block_prefill_label = 2;
    std::binary_semaphore entered(0), release(0), older_entered(0),
        release_older(0);
    unsigned older_calls = 0;
    if (older_waiter) {
      control->before_prefill = [&](TextRunnerToken label) {
        if (label == 3 && older_calls++ == 0) {
          older_entered.release();
          release_older.acquire();
        }
      };
    }
    std::atomic<unsigned> captures{0};
    control->snapshot_callback = [&] {
      if (captures.fetch_add(1) == 0) {
        entered.release();
        release.acquire();
      }
    };
    // Keep the production prompt unit and a model pass wider than it, which
    // a lone prompt keeps while a session is free. The peer is longer than
    // that unit, so it has another turn after the held prefill.
    control->scheduling = gufo::ext::TextSchedulingProfile{.pass_tokens = 4096};
    auto scheduler = MakeScheduler(control, older_waiter ? 3 : 2);
    auto first =
        scheduler->Submit(std::vector<TextRunnerToken>(2200, 1), 3, 0.0F);
    Expect(entered.try_acquire_for(kTestTimeout),
           "partial prompt capture starts");
    std::optional<TextGenerationScheduler::Request> older;
    if (older_waiter) {
      older.emplace(
          scheduler->Submit(std::vector<TextRunnerToken>(3000, 3), 1, 0.0F));
      Expect(older_entered.try_acquire_for(kTestTimeout),
             "older prefill is resident before the peer is admitted");
    }
    auto second =
        scheduler->Submit(std::vector<TextRunnerToken>(3000, 2), 1, 0.0F);
    if (older_waiter)
      release_older.release();
    control->WaitForPrefill(2);
    release.release();
    // The scheduler stays inside the peer's held call while the actual
    // snapshot future becomes ready; observing readiness cannot race its get().
    const auto deadline = std::chrono::steady_clock::now() + kTestTimeout;
    while (SnapshotPendingForTesting(first) &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    const bool ready = !SnapshotPendingForTesting(first);
    control->ReleasePrefill();
    Expect(ready, "partial prompt capture is ready before the peer returns");
    const auto first_result = first.Wait();
    const auto second_result = second.Wait();
    Expect(first_result.tokens == ExpectedTokens(1, 3) &&
               first_result.prefill_tokens == 2200,
           "captured prefill preserves output and exact prompt work");
    Expect(second_result.tokens == ExpectedTokens(2, 1) &&
               second_result.prefill_tokens == 3000,
           "peer prefill preserves output and exact prompt work");
    if (older) {
      const auto result = older->Wait();
      Expect(result.tokens == ExpectedTokens(3, 1) &&
                 result.prefill_tokens == 3000,
             "older waiting prefill preserves output and exact prompt work");
    }
    const auto events = control->Events();
    const auto first_resume = EventIndex(events, EventKind::kPrefill, 1, 1);
    const auto peer_repeat = EventIndex(events, EventKind::kPrefill, 2, 1);
    Expect(first_resume != events.size() && peer_repeat != events.size(),
           "both requests have a partial prefill continuation");
    Expect(first_resume < peer_repeat,
           "ready partial prefill resumes before its peer repeats");
    if (older_waiter) {
      Expect(EventIndex(events, EventKind::kPrefill, 3, 1) < first_resume,
             "resumed capture preserves an older queued prefill's turn");
    }
  }
  std::cout << "Captured prefill resume cases: "
            << std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - started)
                   .count()
            << " ms\n";
}

TEST_CASE("TestCapturesAtCapacityAllowQueuedProgress") {
  for (const auto [multi, history] :
       {std::pair{false, false}, {true, false}, {false, true}, {true, true}}) {
    for (const std::size_t capacity : {1U, 2U, 4U, 8U}) {
      auto control = std::make_shared<FakeControl>();
      control->max_context = 4096;
      control->multi_token_decode = multi;
      control->preview_first_token = true;
      control->supports_batched_advance = true;
      control->batched_multi_token_decode = multi;
      std::counting_semaphore<16> entered(0), release(0);
      std::atomic<std::size_t> captures{0};
      control->snapshot_callback = [&] {
        if (captures.fetch_add(1) < capacity) {
          entered.release();
          release.acquire();
        }
      };
      auto scheduler = MakeScheduler(control, capacity);
      std::vector<TextGenerationScheduler::Request> requests;
      for (std::size_t i = 0; i < capacity; ++i) {
        TextGenerationScheduler::RequestMetadata metadata;
        // Exercise captures during prefill as well as after first-token
        // publication, including the single-slot admission deadlock.
        metadata.cache_prefix_tokens = multi && !history ? 1 : 0;
        auto prompt = std::vector<TextRunnerToken>(history ? 2200 : 2, 10);
        prompt.front() = static_cast<TextRunnerToken>(i + 1);
        requests.push_back(
            scheduler->Submit(prompt, 7, 0.0F, {}, false, metadata));
        Expect(entered.try_acquire_for(kTestTimeout),
               "every resident reaches snapshot capture");
      }
      for (std::size_t i = capacity; i < capacity * 2; ++i)
        requests.push_back(scheduler->Submit(
            {static_cast<TextRunnerToken>(i + 1), 10}, 7, 0.0F, {}, false,
            ClientMetadata(std::to_string(i))));
      // Cancellation while a history copy is in flight must release the
      // slot after joining, without publishing an unexecuted prompt suffix.
      if (history)
        requests.front().Cancel();
      release.release(static_cast<std::ptrdiff_t>(capacity));
      auto results = std::async(std::launch::async, [&] {
        for (std::size_t i = 0; i < requests.size(); ++i) {
          const auto result = requests[i].Wait();
          if (history && i == 0)
            Expect(result.cancelled && result.tokens.empty(),
                   "cancellation joins only completed history work");
          else
            Expect(result.tokens ==
                       ExpectedTokens(static_cast<TextRunnerToken>(i + 1), 7),
                   "capture and queued requests retain independent output");
        }
      });
      Expect(results.wait_for(kTestTimeout) == std::future_status::ready,
             "all slots capturing must not deadlock queued admission");
      results.get();
      if (history) {
        auto prompt = std::vector<TextRunnerToken>(2200, 10);
        prompt.front() = 1;
        const auto resumed = scheduler->Submit(prompt, 7, 0.0F).Wait();
        Expect(resumed.cache_hit && resumed.cached_prompt_tokens == 2048 &&
                   resumed.tokens == ExpectedTokens(1, 7),
               "cancelled intermediate capture restores its exact frontier");
      }
    }
  }
}

TEST_CASE("TestShutdownCancelsRunnerAcquisition") {
  auto control = std::make_shared<FakeControl>();
  auto pool = std::make_shared<TextRunnerPool>(
      std::make_shared<FakeRunner>(control), 1);
  auto lease = pool->Acquire({1, 10});
  auto scheduler = std::make_unique<TextGenerationScheduler>(pool);
  std::binary_semaphore acquiring(0);
  std::atomic<bool> notified{false};
  auto request = scheduler->Submit({2, 10}, 7, 0.0F, [&] {
    if (!notified.exchange(true))
      acquiring.release();
    return false;
  });
  Expect(acquiring.try_acquire_for(kTestTimeout),
         "request reaches admission with external runner lease");
  auto stopped = std::async(std::launch::async, [&] { scheduler.reset(); });
  const bool completed =
      stopped.wait_for(kTestTimeout) == std::future_status::ready;
  lease = {};
  Expect(completed, "shutdown cancels acquisition of a leased runner");
  stopped.get();
}

TEST_CASE("TestStructuredOutputIsPreparedBeforeServing") {
  // The scheduler is created during model loading, before load_completed and
  // before the server listens. The vocabulary is ready when
  // construction returns, and constrained requests reuse it.
  const auto control = std::make_shared<FakeControl>();
  control->structured_output = true;
  std::ostringstream output;
  auto* previous = std::clog.rdbuf(output.rdbuf());
  auto scheduler = MakeScheduler(control, 1);
  std::clog.rdbuf(previous);
  Expect(control->vocabulary_builds == 1,
         "the vocabulary is built before the scheduler admits a request");
  const auto log = output.str();
  Expect(log.find("event=structured_output_prepared vocabulary_tokens=256 "
                  "prepare_ms=") != std::string::npos &&
             log.find(" rss_delta_kib=") != std::string::npos,
         "preparation reports its time and memory");
  const auto grammar = gufo::sampling::JsonConstraint::Compile(
      gufo::json::parse(
          R"({"type":"object","properties":{},"additionalProperties":false})"),
      false);
  const auto binding = scheduler->runner().BindConstraint(grammar);
  Expect(binding->vocabulary && control->vocabulary_builds == 1,
         "a constrained request reuses the prepared vocabulary");
  Expect(scheduler->Submit({7, 70}, 2, 0.0F).Wait().tokens.size() == 2,
         "a prepared scheduler serves requests");

  // Runners without structured output can still serve ordinary text, but
  // reject an explicit constrained request as before.
  const auto plain = MakeScheduler(std::make_shared<FakeControl>(), 1);
  Expect(plain->runner().PrepareConstraintVocabulary() == 0 &&
             plain->Submit({7, 70}, 2, 0.0F).Wait().tokens.size() == 2,
         "unsupported runners retain ordinary text serving");
  std::string error;
  try {
    (void)plain->runner().BindConstraint(grammar);
  } catch (const std::invalid_argument& exception) {
    error = exception.what();
  }
  Expect(error.find("does not support structured output") != std::string::npos,
         "unsupported runners still reject structured output");

  // A supported runner with a broken vocabulary must fail startup.
  const auto broken = std::make_shared<FakeControl>();
  broken->structured_output = true;
  broken->vocabulary_failure = true;
  error.clear();
  try {
    (void)MakeScheduler(broken, 1);
  } catch (const std::runtime_error& exception) {
    error = exception.what();
  }
  Expect(error == "vocabulary build failed",
         "vocabulary build failures stop startup");
}

TEST_CASE("TestProgressLoggingIsOptInAndBounded") {
  auto run = [](bool enabled) {
    auto control = std::make_shared<FakeControl>();
    control->prefill_capacity = 2;
    std::ostringstream output;
    auto* previous = std::clog.rdbuf(output.rdbuf());
    {
      auto scheduler = MakeScheduler(
          control, 1, {}, TextSchedulerPolicy{.log_progress = enabled});
      const auto result =
          scheduler->Submit({7, 70, 71, 72, 73}, 55, 0.0F).Wait();
      Expect(result.tokens.size() == 55,
             "progress logging preserves generated tokens");
    }
    std::clog.rdbuf(previous);
    return output.str();
  };

  Expect(run(false).find("[progress]") == std::string::npos,
         "progress logging is disabled by default");
  const auto output = run(true);
  Expect(output.find("phase=prefill tokens=2/5") != std::string::npos &&
             output.find("phase=prefill tokens=5/5") != std::string::npos,
         "progress logging reports model-owned prefill chunks");
  Expect(output.find("phase=decode tokens=50/55") != std::string::npos &&
             output.find("phase=decode tokens=55/55") != std::string::npos,
         "progress logging reports decode intervals and the final remainder");
}

TEST_CASE("TestAdmissionLoggingIsDebugTierOnly") {
  const auto run = [](gufo::server::LogLevel level) {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    const auto previous_level = gufo::server::Logger::Level();
    gufo::server::Logger::SetLevel(level);
    std::ostringstream output;
    auto* previous = std::clog.rdbuf(output.rdbuf());
    bool rejected = false;
    {
      auto scheduler = MakeScheduler(control, 1, {},
                                     TextSchedulerPolicy{
                                         .max_pending_requests = 1,
                                         .max_pending_requests_per_client = 1,
                                     });
      auto active = scheduler->Submit({1}, 4, 0.0F, {}, false,
                                      ClientMetadata("active-client"));
      control->WaitForAdvance(1);
      auto queued = scheduler->Submit({2}, 1, 0.0F, {}, false,
                                      ClientMetadata("queued-client"));
      try {
        (void)scheduler->Submit({3}, 1, 0.0F, {}, false,
                                ClientMetadata("third-client"));
      } catch (const TextGenerationError& error) {
        rejected = error.code() == TextGenerationErrorCode::kQueueFull;
      }
      control->ReleaseAdvance();
      (void)active.Wait();
      (void)queued.Wait();
    }
    std::clog.rdbuf(previous);
    gufo::server::Logger::SetLevel(previous_level);
    Expect(rejected, "admission logging still rejects a full pending queue");
    return output.str();
  };

  Expect(run(gufo::server::LogLevel::kInfo).find("event=admission") ==
             std::string::npos,
         "admission detail is silent at the default level");

  const auto output = run(gufo::server::LogLevel::kDebug);
  Expect(output.find("[DEBUG] [scheduler] event=admitted") != std::string::npos,
         "debug tier records the admission decision");
  Expect(output.find(" client_id=queued-client queued=1") != std::string::npos,
         "admission detail reports the queue depth the request joined");
  Expect(output.find("event=admission_refused reason=queue_full queued=1 "
                     "limit=1 client_id=third-client") != std::string::npos,
         "a refusal names the limit and the rejected client");
}
