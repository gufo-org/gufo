#include "tests/serving/text/text_generation_scheduler_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("TestMultiResidentPrefillUsesBoundedWorkUnits") {
  for (const auto capacity : {1U, 2U}) {
    auto control = std::make_shared<FakeControl>();
    control->prefill_capacity = 3;
    auto scheduler = MakeScheduler(control, capacity, 2);
    const auto result =
        scheduler->Submit({7, 70, 71, 72, 73, 74, 75}, 2, 0.0F).Wait();
    std::vector<std::size_t> chunks;
    for (const auto& event : control->Events()) {
      if (event.kind == EventKind::kPrefill && event.label == 7)
        chunks.push_back(event.count);
    }
    // Alone, the runner's own geometry; while a spare session could admit an
    // arrival, the profile's pass (two tokens here), which it waits for.
    const auto expected = capacity == 1
                              ? std::vector<std::size_t>({3, 3, 1})
                              : std::vector<std::size_t>({2, 2, 2, 1});
    Expect(chunks == expected,
           "idle prefill keeps model geometry unless a spare slot could admit");
    Expect(result.prefill_chunks == expected.size() &&
               result.active_decode_prefill_chunks == 0,
           "model-sized work units still yield for admission and cancellation");
  }
}

TEST_CASE("TestArrivalDoesNotWaitForAnotherLongChunk") {
  for (const bool speculative : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = speculative;
    control->batched_multi_token_decode = speculative;
    control->supports_batched_advance = speculative;
    control->prefill_capacity = 4;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 2, 2);
    auto long_request = scheduler->Submit(
        {1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}, 4, 0.0F);
    control->WaitForPrefill(1);
    auto short_request = scheduler->Submit({2}, 1, 0.0F);
    control->ReleasePrefill();
    Expect(short_request.Wait().tokens == ExpectedTokens(2, 1),
           "the arrival produces its independent first token");
    Expect(long_request.Wait().tokens == ExpectedTokens(1, 4),
           "the interrupted prefill retains its trajectory");
    const auto events = control->Events();
    const auto second_long = EventIndex(events, EventKind::kPrefill, 1, 1);
    Expect(EventIndex(events, EventKind::kPrefill, 2) < second_long,
           "a newcomer prefills before another chunk of the previous request");
    Expect(EventIndex(events, EventKind::kAdvance, 2) < second_long,
           "a ready short request does not wait to batch with a distant peer");
  }
}

TEST_CASE("TestEqualLongPrefillsGoInArrivalOrder") {
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 4;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2, 2);
  auto first = scheduler->Submit(
      {1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}, 2, 0.0F);
  control->WaitForPrefill(1);
  auto second = scheduler->Submit(
      {2, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30}, 2, 0.0F);
  control->ReleasePrefill();
  Expect(first.Wait().tokens == ExpectedTokens(1, 2) &&
             second.Wait().tokens == ExpectedTokens(2, 2),
         "ordered prefills preserve both outputs");
  const auto events = control->Events();
  std::size_t last_first = 0;
  for (std::size_t index = 0; index < events.size(); ++index)
    if (events[index].kind == EventKind::kPrefill && events[index].label == 1)
      last_first = index;
  Expect(last_first < EventIndex(events, EventKind::kPrefill, 2),
         "the older prompt, now the shorter, finishes before the newcomer");
  Expect(events[EventIndex(events, EventKind::kPrefill, 1, 1)].count == 4,
         "a waiting long prefill keeps wide chunks before a decoder is ready");
}

TEST_CASE("TestLongPrefillAgesPastShorterArrivals") {
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 8;
  control->block_prefill_label = 1;
  auto scheduler =
      MakeScheduler(control, 2, 2, {.max_pending_requests_per_client = 16});
  const auto prompt = [](TextRunnerToken label, std::size_t tokens) {
    std::vector<TextRunnerToken> tokens_of(tokens, 7);
    tokens_of.front() = label;
    return tokens_of;
  };
  auto long_request = scheduler->Submit(prompt(1, 10), 1, 0.0F);
  control->WaitForPrefill(1);
  // Shorter prompts keep arriving: each takes the free session as the one
  // before it ends, and each is shorter than the long prompt's remaining 8.
  std::vector<TextGenerationScheduler::Request> shorter;
  for (TextRunnerToken label = 2; label <= 7; ++label)
    shorter.push_back(scheduler->Submit(prompt(label, 5), 1, 0.0F));
  control->ReleasePrefill();
  Expect(long_request.Wait().tokens.size() == 1, "the long prompt completes");
  for (auto& request : shorter)
    Expect(request.Wait().tokens.size() == 1, "every shorter prompt completes");
  const auto events = control->Events();
  // Four of them prefill 20 tokens, twice its remaining 8: it goes next.
  const auto resumed = EventIndex(events, EventKind::kPrefill, 1, 1);
  Expect(EventIndex(events, EventKind::kPrefill, 5) < resumed &&
             resumed < EventIndex(events, EventKind::kPrefill, 6),
         "a long prompt ages past a stream of shorter ones");
}

// A prompt ages from its admission: what the server prefilled before does not
// let a long prompt pass a shorter one.
TEST_CASE("TestPromptsAgeFromTheirAdmission") {
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 8;
  control->block_prefill_label = 2;
  auto scheduler =
      MakeScheduler(control, 3, 2, {.max_pending_requests_per_client = 16});
  const auto prompt = [](TextRunnerToken label, std::size_t tokens) {
    std::vector<TextRunnerToken> tokens_of(tokens, 7);
    tokens_of.front() = label;
    return tokens_of;
  };
  Expect(scheduler->Submit(prompt(1, 100), 1, 0.0F).Wait().tokens.size() == 1,
         "an earlier prompt completes");
  auto running = scheduler->Submit(prompt(2, 10), 1, 0.0F);
  control->WaitForPrefill(2);
  auto long_request = scheduler->Submit(prompt(3, 20), 1, 0.0F);
  auto short_request = scheduler->Submit(prompt(4, 5), 1, 0.0F);
  control->ReleasePrefill();
  for (auto* request : {&running, &long_request, &short_request})
    Expect(request->Wait().tokens.size() == 1, "every prompt completes");
  const auto events = control->Events();
  Expect(EventIndex(events, EventKind::kPrefill, 4) <
             EventIndex(events, EventKind::kPrefill, 3),
         "the shorter prompt goes first");
}

TEST_CASE("TestShortArrivalBehindWaitingPrefill") {
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 4;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 3, 2);
  auto first = scheduler->Submit(
      {1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}, 2, 0.0F);
  control->WaitForPrefill(1);
  auto second = scheduler->Submit({2, 20, 21, 22, 23, 24, 25, 26}, 2, 0.0F);
  auto short_request = scheduler->Submit({3}, 1, 0.0F);
  control->ReleasePrefill();
  Expect(first.Wait().tokens == ExpectedTokens(1, 2) &&
             second.Wait().tokens == ExpectedTokens(2, 2) &&
             short_request.Wait().tokens == ExpectedTokens(3, 1),
         "three independent requests preserve their outputs");
  const auto events = control->Events();
  const auto second_start = EventIndex(events, EventKind::kPrefill, 2);
  Expect(EventIndex(events, EventKind::kPrefill, 3) < second_start &&
             EventIndex(events, EventKind::kAdvance, 3) <
                 EventIndex(events, EventKind::kPrefill, 1, 1),
         "the short newcomer prefills first and gets its first token");
  Expect(second_start < EventIndex(events, EventKind::kPrefill, 1, 1),
         "the shorter remaining prompt goes before the older, longer one");
}

void TestDecodeActivePrefillIsBounded(bool multi_token, bool batched) {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = multi_token;
  control->batched_multi_token_decode = batched;
  control->supports_batched_advance = multi_token;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, 2);

  const std::size_t output_tokens = multi_token ? 30 : 10;
  auto request_a = scheduler->Submit({1}, output_tokens, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, output_tokens),
         "active decoder preserves its isolated trajectory");
  Expect(result_b.tokens == ExpectedTokens(2, 2),
         "chunked prefill preserves the new request trajectory");

  const auto events = control->Events();
  std::size_t previous_b_prefill = events.size();
  std::size_t b_prefill_chunks = 0;
  for (std::size_t index = 0; index < events.size(); ++index) {
    if (events[index].kind != EventKind::kPrefill || events[index].label != 2) {
      continue;
    }
    Expect(events[index].count <= 2,
           "active-decode prefill respects its token budget");
    if (previous_b_prefill != events.size()) {
      bool a_advanced = false;
      for (std::size_t between = previous_b_prefill + 1; between < index;
           ++between) {
        a_advanced =
            a_advanced || (events[between].kind == EventKind::kAdvance &&
                           events[between].label == 1);
      }
      Expect(a_advanced, "an active decoder advances between prefill chunks");
    }
    previous_b_prefill = index;
    ++b_prefill_chunks;
  }
  Expect(b_prefill_chunks == 4,
         "long active-decode prompt is split into bounded chunks");
  Expect(result_b.prefill_chunks == 4 && result_b.prefill_tokens == 7 &&
             result_b.active_decode_prefill_chunks == 4 &&
             result_b.max_prefill_chunk_tokens == 2 &&
             result_b.max_consecutive_active_prefill_chunks == 1,
         "chunk metrics capture the selected active-decode policy");
}

void TestPrefillYieldsToEveryDueDecoder(bool multi_token, bool batched) {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = multi_token;
  control->batched_multi_token_decode = batched;
  control->supports_batched_advance = multi_token;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 3, 2);

  const std::size_t output_tokens = multi_token ? 30 : 10;
  auto request_a = scheduler->Submit({1}, output_tokens, 0.0F);
  // Hold A before it can finish while the submitting thread is descheduled.
  // Queue both peers before releasing it, so both decoders are still due
  // between C's prefill chunks, regardless of host scheduling.
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2}, output_tokens, 0.0F);
  auto request_c = scheduler->Submit({3, 30, 31, 32, 33, 34, 35}, 2, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  const auto result_c = request_c.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, output_tokens) &&
             result_b.tokens == ExpectedTokens(2, output_tokens) &&
             result_c.tokens == ExpectedTokens(3, 2),
         "all mixed prefill/decode trajectories remain isolated");

  const auto events = control->Events();
  std::size_t previous_c_prefill = events.size();
  for (std::size_t index = 0; index < events.size(); ++index) {
    if (events[index].kind != EventKind::kPrefill || events[index].label != 3) {
      continue;
    }
    if (previous_c_prefill != events.size()) {
      bool a_advanced = false;
      bool b_advanced = false;
      for (std::size_t between = previous_c_prefill + 1; between < index;
           ++between) {
        if (events[between].kind == EventKind::kAdvance) {
          a_advanced = a_advanced || events[between].label == 1;
          b_advanced = b_advanced || events[between].label == 2;
        }
      }
      Expect(a_advanced && b_advanced,
             "every due decoder advances before another prefill chunk");
    }
    previous_c_prefill = index;
  }
  Expect(result_c.max_consecutive_active_prefill_chunks == 1,
         "scheduler never runs consecutive chunks while decode is due");
}

TEST_CASE("TestNonIncrementalRunnerFallsBackSafely") {
  auto control = std::make_shared<FakeControl>();
  control->incremental_prefill = false;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, 2);

  auto request_a = scheduler->Submit({1}, 8, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23}, 2, 0.0F);
  control->ReleaseAdvance();

  Expect(request_a.Wait().tokens == ExpectedTokens(1, 8),
         "fallback preserves the active decoder trajectory");
  const auto result_b = request_b.Wait();
  Expect(result_b.tokens == ExpectedTokens(2, 2),
         "fallback preserves the admitted request trajectory");
  Expect(
      !result_b.incremental_prefill_supported && result_b.prefill_chunks == 1 &&
          result_b.max_prefill_chunk_tokens == 5 &&
          result_b.prefill_fallback_reason == "incremental_prefill_unavailable",
      "non-incremental runners report their full-prefill fallback");
}

TEST_CASE("TestRunnerWithoutProfileIsRejected") {
  auto control = std::make_shared<FakeControl>();
  control->scheduling = gufo::ext::TextSchedulingProfile{};
  bool rejected = false;
  try {
    (void)MakeScheduler(control, 2);
  } catch (const std::invalid_argument& error) {
    rejected = std::string_view(error.what()).find("scheduling profile") !=
               std::string_view::npos;
  }
  Expect(rejected, "a runner without a scheduling profile is rejected");
  for (auto profile : {gufo::ext::TextSchedulingProfile{.pass_tokens = 4,
                                                        .max_layer_groups = 0},
                       gufo::ext::TextSchedulingProfile{
                           .pass_tokens = 4, .max_yield_decode_width = 0}}) {
    control->scheduling = profile;
    rejected = false;
    try {
      (void)MakeScheduler(control, 2);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Expect(rejected, "an incomplete scheduling profile is rejected");
  }
}

TEST_CASE("TestLayeredPrefillDecodesBetweenGroups") {
  auto control = std::make_shared<FakeControl>();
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
         "layered prefill preserves both trajectories");

  const auto events = control->Events();
  std::size_t passes = 0;
  for (const auto& event : events) {
    if (event.kind == EventKind::kPrefill && event.label == 2) {
      Expect(event.count <= 4, "a profiled pass keeps the profile's width");
      ++passes;
    }
  }
  Expect(passes == 2, "a profiled prompt takes full-width passes");
  // Uncalibrated, each pass is split into the most groups: two yields, each
  // advancing the decoder once.
  const auto rounds = AdvancesPerYield(events, 2);
  Expect(rounds.size() == 4, "each pass yields between its layer groups");
  for (const auto& round : rounds)
    Expect(round == std::vector<TextRunnerToken>{1},
           "each yield runs one decode round for the other session");
  Expect(result_b.max_prefill_layer_groups == 3 &&
             result_b.prefill_yield_rounds == 4 &&
             result_b.active_decode_prefill_chunks == 2 &&
             result_b.max_prefill_chunk_tokens == 4,
         "layered prefill metrics describe the split passes");
  Expect(result_a.max_prefill_layer_groups == 1 &&
             result_a.prefill_yield_rounds == 0,
         "a lone prompt runs unsplit");
}

TEST_CASE("TestSharedPassesAreShorterBesideDecoders") {
  auto control = std::make_shared<FakeControl>();
  control->scheduling = gufo::ext::TextSchedulingProfile{
      .pass_tokens = 4, .shared_pass_tokens = 2};
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, 1);
  const auto passes = [&](TextRunnerToken label) {
    std::vector<std::size_t> widths;
    for (const auto& event : control->Events())
      if (event.kind == EventKind::kPrefill && event.label == label)
        widths.push_back(event.count);
    return widths;
  };

  auto decoder = scheduler->Submit({1}, 30, 0.0F);
  control->WaitForAdvance(1);
  auto beside = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F);
  control->ReleaseAdvance();
  Expect(decoder.Wait().tokens == ExpectedTokens(1, 30) &&
             beside.Wait().tokens == ExpectedTokens(2, 2),
         "shorter shared passes preserve both trajectories");
  Expect(passes(2) == std::vector<std::size_t>{2, 2, 2, 1},
         "a prompt beside a decoder takes shared passes");

  auto alone = scheduler->Submit({3, 30, 31, 32, 33, 34, 35}, 2, 0.0F);
  Expect(alone.Wait().tokens == ExpectedTokens(3, 2),
         "a lone prompt keeps its trajectory");
  Expect(passes(3) == std::vector<std::size_t>{4, 3},
         "a prompt alone keeps the full width");
}

TEST_CASE("TestOnePassPromptPrefillsBeforeLongerPeer") {
  auto control = std::make_shared<FakeControl>();
  control->scheduling =
      gufo::ext::TextSchedulingProfile{.pass_tokens = 4, .max_layer_groups = 3};
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 3, 2);

  auto decoder = scheduler->Submit({1}, 30, 0.0F);
  control->WaitForAdvance(1);
  // Both arrive while the decoder runs: the long prompt first, then one that
  // a single pass finishes.
  auto long_prompt =
      scheduler->Submit({2, 20, 21, 22, 23, 24, 25, 26, 27}, 2, 0.0F);
  auto short_prompt = scheduler->Submit({3, 30, 31}, 2, 0.0F);
  control->ReleaseAdvance();

  Expect(decoder.Wait().tokens == ExpectedTokens(1, 30) &&
             long_prompt.Wait().tokens == ExpectedTokens(2, 2) &&
             short_prompt.Wait().tokens == ExpectedTokens(3, 2),
         "reordered prompts keep their trajectories");
  std::vector<TextRunnerToken> prefill_order;
  for (const auto& event : control->Events())
    if (event.kind == EventKind::kPrefill && event.label != 1)
      prefill_order.push_back(event.label);
  Expect(!prefill_order.empty() && prefill_order.front() == 3,
         "beside a decoder, a prompt one pass finishes goes before a longer "
         "peer");
}

TEST_CASE("TestLayeredPrefillTimeExcludesYieldRounds") {
  auto control = std::make_shared<FakeControl>();
  control->scheduling =
      gufo::ext::TextSchedulingProfile{.pass_tokens = 4, .max_layer_groups = 3};
  control->yield_advance_delay = std::chrono::milliseconds(25);
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, 1);

  auto request_a = scheduler->Submit({1}, 30, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F);
  control->ReleaseAdvance();

  (void)request_a.Wait();
  const auto result_b = request_b.Wait();
  // Four rounds of at least 25 ms ran inside the prompt's passes; the fake
  // passes themselves take microseconds.
  Expect(result_b.prefill_yield_rounds == 4 && result_b.prefill_ms < 50.0,
         "a prompt's prefill time excludes the decode rounds between groups");
}

TEST_CASE("TestLayeredPrefillAloneRunsUnsplit") {
  // With one session nobody can join: one pass. With a spare session, passes
  // of the profile's width, so an arrival waits for one. Neither yields.
  for (const auto capacity : {1U, 2U}) {
    auto control = std::make_shared<FakeControl>();
    control->scheduling = gufo::ext::TextSchedulingProfile{
        .pass_tokens = 4, .max_layer_groups = 3};
    auto scheduler = MakeScheduler(control, capacity, 2);
    const auto result =
        scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F).Wait();
    Expect(result.tokens == ExpectedTokens(2, 2) &&
               result.prefill_chunks == capacity &&
               result.max_prefill_layer_groups == 1,
           "a lone prompt keeps unsplit passes");
    for (const auto& event : control->Events())
      Expect(event.kind != EventKind::kYield, "a lone prompt never yields");
  }
}

TEST_CASE("TestDecoderFinishesInsideYield") {
  auto control = std::make_shared<FakeControl>();
  control->scheduling =
      gufo::ext::TextSchedulingProfile{.pass_tokens = 8, .max_layer_groups = 4};
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, 2);

  auto request_a = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, 2) &&
             result_b.tokens == ExpectedTokens(2, 2),
         "a decoder may complete inside a yield");
  // A needs one more token after its gated first one, so the first yield
  // finishes it and the later yields find no decoder.
  const auto rounds = AdvancesPerYield(control->Events(), 2);
  Expect(rounds.size() == 3 && rounds[0] == std::vector<TextRunnerToken>{1} &&
             rounds[1].empty() && rounds[2].empty(),
         "yields after the last decoder finished decode nothing");
  Expect(result_b.prefill_yield_rounds == 1,
         "only rounds that decoded are counted");
}

TEST_CASE("TestDecodeActivePrefillIsBounded") {
  for (const bool multi_token : {false, true})
    for (const bool batched : {false, true})
      if (multi_token || !batched)
        TestDecodeActivePrefillIsBounded(multi_token, batched);
}

TEST_CASE("TestPrefillYieldsToEveryDueDecoder") {
  for (const bool multi_token : {false, true})
    for (const bool batched : {false, true})
      if (multi_token || !batched)
        TestPrefillYieldsToEveryDueDecoder(multi_token, batched);
}

}  // namespace
