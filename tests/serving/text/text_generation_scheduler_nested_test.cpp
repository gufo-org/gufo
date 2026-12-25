// Prompts that run inside another prompt's pass
// (TextSchedulingProfile::nested_prefill_groups), and the cache copies a long
// pass waits for.

#include <random>

#include "src/platform/os/sleep.hpp"
#include "src/serving/text/pass_boundaries.hpp"
#include "tests/serving/text/text_generation_scheduler_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

using gufo::ext::TextSchedulingProfile;

// Passes of up to eight layer groups, two between decode rounds. With a unit
// of two tokens, prompts of up to two run inside another one's pass.
std::shared_ptr<FakeControl> NestingControl() {
  auto control = std::make_shared<FakeControl>();
  control->scheduling = TextSchedulingProfile{
      .pass_tokens = 8, .max_layer_groups = 2, .nested_prefill_groups = 8};
  return control;
}

std::vector<TextRunnerToken> Prompt(TextRunnerToken label, std::size_t tokens) {
  std::vector<TextRunnerToken> prompt(tokens, label * 10);
  prompt.front() = label;
  return prompt;
}

// Runs `action` once, while the first pass of `label` runs.
void DuringPass(FakeControl& control, TextRunnerToken label,
                std::function<void()> action) {
  control.before_prefill = [label, action = std::move(action),
                            done = false](TextRunnerToken prompt) mutable {
    if (prompt == label && !std::exchange(done, true))
      action();
  };
}

struct Boundary {
  // The layer groups that ran before it.
  std::size_t groups;
  std::vector<Event> events;
};

// What ran at each boundary where a pass of `label` stopped.
std::vector<Boundary> Boundaries(std::span<const Event> events,
                                 TextRunnerToken label) {
  std::vector<Boundary> boundaries;
  bool inside = false;
  for (const auto& event : events) {
    if (event.label == label && event.kind == EventKind::kYield) {
      boundaries.push_back({.groups = event.count, .events = {}});
      inside = true;
    } else if (event.label == label && event.kind == EventKind::kResume) {
      inside = false;
    } else if (inside) {
      boundaries.back().events.push_back(event);
    }
  }
  return boundaries;
}

bool Matches(const Event& event, EventKind kind, TextRunnerToken label) {
  return event.kind == kind && event.label == label;
}

TEST_CASE("PassBoundaries spaces decode rounds over the boundaries") {
  using gufo::server::detail::PassBoundaries;
  for (const auto& [rounds, groups] :
       std::vector<std::pair<std::size_t, std::size_t>>{
           {1, 8}, {2, 8}, {3, 8}, {5, 64}, {16, 48}, {8, 1}}) {
    PassBoundaries boundaries(
        {.layer_groups = rounds, .arrival_groups = groups}, 4096, 4096);
    const std::size_t parts = std::max(rounds, groups);
    std::vector<std::size_t> due;
    for (std::size_t boundary = 1; boundary < parts; ++boundary) {
      boundaries.Advance();
      if (!boundaries.round_due())
        continue;
      due.push_back(boundary);
      boundaries.RoundRan();
      Expect(!boundaries.round_due(), "a round that ran is no longer due");
    }
    Expect(due.size() == rounds - 1, "one round between two layer groups");
    for (std::size_t round = 0; round < due.size(); ++round)
      Expect(due[round] == ((round + 1) * parts + rounds - 1) / rounds,
             "rounds are spread evenly");
  }
  // A round nobody could take stays due.
  PassBoundaries missed({.layer_groups = 2, .arrival_groups = 4}, 100, 100);
  for (int boundary = 0; boundary < 3; ++boundary)
    missed.Advance();
  Expect(missed.round_due(), "a missed round runs at the next boundary");
}

TEST_CASE("PassBoundaries steps decoders before a prompt that delays them") {
  using gufo::server::detail::PassBoundaries;
  PassBoundaries boundaries({.layer_groups = 2, .arrival_groups = 8}, 100, 100);
  boundaries.Advance();
  Expect(!boundaries.RoundGoesFirst(), "decoders hardly waited yet");
  boundaries.Advance();
  Expect(boundaries.RoundGoesFirst() && !boundaries.round_due(),
         "they waited for half a part");
  boundaries.RoundRan();
  Expect(!boundaries.RoundGoesFirst(), "they just stepped");
  boundaries.Advance();
  boundaries.Advance();
  Expect(boundaries.round_due() && boundaries.RoundGoesFirst(),
         "a due round goes first");
}

TEST_CASE("PassBoundaries lets the shorter prompt go first") {
  using gufo::server::detail::PassBoundaries;
  // A pass of 800 of the prompt's last 1,000 tokens, in eight parts.
  PassBoundaries boundaries(
      {.max_tokens = 800, .layer_groups = 1, .arrival_groups = 8}, 1000, 4096);
  Expect(boundaries.GoesFirst(1000) && !boundaries.GoesFirst(1001),
         "nothing of the pass ran yet");
  for (int boundary = 0; boundary < 7; ++boundary)
    boundaries.Advance();
  Expect(boundaries.GoesFirst(300) && !boundaries.GoesFirst(301),
         "seven eighths of the pass ran");
  // Without a bound the pass is the runner's own width.
  PassBoundaries whole({.arrival_groups = 2}, 3000, 1000);
  whole.Advance();
  Expect(whole.GoesFirst(2500) && !whole.GoesFirst(2501),
         "half of a full-width pass ran");
  // Arrivals cannot hold up a pass forever.
  for (std::size_t unit = 0; unit < PassBoundaries::kMaxUnits; ++unit) {
    Expect(whole.GoesFirst(1), "a pass admits its share of units");
    whole.UnitRan();
  }
  Expect(!whole.GoesFirst(1), "then it goes on");
}

TEST_CASE("TestShortPromptRunsInsideALongPass") {
  auto control = NestingControl();
  auto scheduler = MakeScheduler(control, 2, 2);
  std::optional<TextGenerationScheduler::Request> arrival;
  DuringPass(*control, 1,
             [&] { arrival = scheduler->Submit(Prompt(2, 2), 1, 0.0F); });
  const auto result = scheduler->Submit(Prompt(1, 20), 3, 0.0F).Wait();
  Expect(result.tokens == ExpectedTokens(1, 3) &&
             arrival->Wait().tokens == ExpectedTokens(2, 1),
         "both prompts keep their trajectories");
  Expect(result.prefill_chunks == 1, "a lone prompt runs in one pass");
  const auto boundaries = Boundaries(control->Events(), 1);
  // The pass stops only where somebody waits.
  Expect(boundaries.size() == 1 && boundaries.front().groups == 1,
         "the arrival runs at the next layer boundary");
  const auto& events = boundaries.front().events;
  Expect(events.size() == 2 && Matches(events[0], EventKind::kPrefill, 2) &&
             Matches(events[1], EventKind::kAdvance, 2),
         "the arrival prefills and answers inside the pass");
}

TEST_CASE("TestNestingKeepsDecodeRoundsApart") {
  auto control = NestingControl();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, 2);
  auto decoder = scheduler->Submit({1}, 30, 0.0F);
  control->WaitForAdvance(1);
  auto prompt = scheduler->Submit(Prompt(2, 16), 2, 0.0F);
  control->ReleaseAdvance();
  Expect(decoder.Wait().tokens == ExpectedTokens(1, 30) &&
             prompt.Wait().tokens == ExpectedTokens(2, 2),
         "the decoder and the prompt keep their trajectories");
  // Two passes of eight tokens, each with one decode round at its middle: the
  // boundaries for arrivals add none.
  const auto boundaries = Boundaries(control->Events(), 2);
  Expect(boundaries.size() == 2, "each pass stops for its decode round only");
  for (const auto& boundary : boundaries)
    Expect(boundary.groups == 4 && boundary.events.size() == 1 &&
               Matches(boundary.events.front(), EventKind::kAdvance, 1),
           "one decode round at the middle of the pass");
}

TEST_CASE("TestDueDecodersStepBeforeANestedPrompt") {
  auto control = NestingControl();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 3, 2);
  std::optional<TextGenerationScheduler::Request> arrival;
  // The pass stops at its middle for the decoder; the prompt arrives there.
  control->before_yield = [&, done = false]() mutable {
    if (!std::exchange(done, true))
      arrival = scheduler->Submit(Prompt(3, 2), 1, 0.0F);
  };
  auto decoder = scheduler->Submit({1}, 30, 0.0F);
  control->WaitForAdvance(1);
  auto prompt = scheduler->Submit(Prompt(2, 8), 2, 0.0F);
  control->ReleaseAdvance();
  Expect(decoder.Wait().tokens == ExpectedTokens(1, 30) &&
             prompt.Wait().tokens == ExpectedTokens(2, 2) &&
             arrival->Wait().tokens == ExpectedTokens(3, 1),
         "every request keeps its trajectory");
  const auto boundaries = Boundaries(control->Events(), 2);
  Expect(!boundaries.empty() && boundaries.front().groups == 4,
         "the pass stops where a decode round is due");
  const auto& events = boundaries.front().events;
  Expect(events.size() >= 3 && Matches(events[0], EventKind::kAdvance, 1) &&
             Matches(events[1], EventKind::kPrefill, 3) &&
             events[2].kind == EventKind::kAdvance,
         "the decoder steps, then the arrival runs, then both decode");
}

TEST_CASE("TestLongArrivalWaitsForThePass") {
  auto control = NestingControl();
  auto scheduler = MakeScheduler(control, 2, 2);
  std::optional<TextGenerationScheduler::Request> arrival;
  DuringPass(*control, 1,
             [&] { arrival = scheduler->Submit(Prompt(3, 5), 2, 0.0F); });
  Expect(scheduler->Submit(Prompt(1, 20), 2, 0.0F).Wait().tokens ==
                 ExpectedTokens(1, 2) &&
             arrival->Wait().tokens == ExpectedTokens(3, 2),
         "both prompts keep their trajectories");
  const auto events = control->Events();
  const auto boundaries = Boundaries(events, 1);
  Expect(boundaries.size() == 1 && boundaries.front().events.empty(),
         "an arrival of several units is admitted once and waits");
  Expect(EventIndex(events, EventKind::kPrefill, 3) <
             EventIndex(events, EventKind::kAdvance, 1, 1),
         "it runs after the pass");
}

TEST_CASE("TestShortestArrivalRunsFirstInsideAPass") {
  auto control = NestingControl();
  auto scheduler = MakeScheduler(control, 3, 2);
  std::optional<TextGenerationScheduler::Request> longer, shorter;
  DuringPass(*control, 1, [&] {
    longer = scheduler->Submit(Prompt(3, 2), 1, 0.0F);
    shorter = scheduler->Submit(Prompt(4, 1), 1, 0.0F);
  });
  Expect(scheduler->Submit(Prompt(1, 20), 2, 0.0F).Wait().tokens ==
                 ExpectedTokens(1, 2) &&
             longer->Wait().tokens == ExpectedTokens(3, 1) &&
             shorter->Wait().tokens == ExpectedTokens(4, 1),
         "every prompt keeps its trajectory");
  const auto boundaries = Boundaries(control->Events(), 1);
  Expect(boundaries.size() == 1, "one boundary serves both arrivals");
  const auto& events = boundaries.front().events;
  Expect(events.size() == 4 && Matches(events[0], EventKind::kPrefill, 4) &&
             Matches(events[1], EventKind::kAdvance, 4) &&
             Matches(events[2], EventKind::kPrefill, 3) &&
             Matches(events[3], EventKind::kAdvance, 3),
         "the shortest arrival goes first, each answers right away");
}

TEST_CASE("TestCancelledPassLeavesItsArrivalsRunning") {
  auto control = NestingControl();
  auto scheduler = MakeScheduler(control, 2, 2);
  std::optional<TextGenerationScheduler::Request> prompt, arrival;
  std::binary_semaphore submitted(0);
  control->before_prefill = [&](TextRunnerToken label) {
    if (label == 1) {
      Expect(submitted.try_acquire_for(kTestTimeout), "the prompt is known");
      arrival = scheduler->Submit(Prompt(2, 2), 3, 0.0F);
    } else if (label == 2) {
      prompt->Cancel();
    }
  };
  prompt = scheduler->Submit(Prompt(1, 20), 2, 0.0F);
  submitted.release();
  Expect(prompt->Wait().cancelled, "the pass's own prompt is cancelled");
  Expect(arrival->Wait().tokens == ExpectedTokens(2, 3),
         "the arrival that ran inside it completes");
  Expect(Boundaries(control->Events(), 1).size() == 1,
         "a cancelled pass stops for nobody");
  control->before_prefill = {};
  Expect(scheduler->Submit(Prompt(1, 20), 2, 0.0F).Wait().tokens ==
             ExpectedTokens(1, 2),
         "the session serves the next prompt");
}

TEST_CASE("TestStoppedArrivalsLeaveThePassAlone") {
  auto control = NestingControl();
  control->throw_advance_label = 3;
  auto scheduler = MakeScheduler(control, 3, 2);
  std::optional<TextGenerationScheduler::Request> cancelled, failing;
  DuringPass(*control, 1, [&] {
    cancelled = scheduler->Submit(Prompt(2, 2), 2, 0.0F);
    cancelled->Cancel();
    failing = scheduler->Submit(Prompt(3, 2), 2, 0.0F);
  });
  Expect(scheduler->Submit(Prompt(1, 20), 2, 0.0F).Wait().tokens ==
             ExpectedTokens(1, 2),
         "the pass completes");
  Expect(cancelled->Wait().cancelled, "a cancelled arrival is dropped");
  bool failed = false;
  try {
    (void)failing->Wait();
  } catch (const std::exception&) {
    failed = true;
  }
  Expect(failed, "a failing arrival reports its own failure");
  for (const auto& event : control->Events())
    Expect(event.label != 2, "the cancelled arrival never runs");
}

TEST_CASE("TestNestedPromptDecodesOnceItsCaptureEnds") {
  auto control = NestingControl();
  control->max_context = 4096;
  control->labeled_snapshot_callback = [](TextRunnerToken label) {
    if (label == 2)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
  };
  auto scheduler = MakeScheduler(control, 2, 2);
  std::optional<TextGenerationScheduler::Request> arrival;
  DuringPass(*control, 1,
             [&] { arrival = scheduler->Submit(Prompt(2, 2), 1, 0.0F); });
  Expect(scheduler->Submit(Prompt(1, 20), 2, 0.0F).Wait().tokens ==
                 ExpectedTokens(1, 2) &&
             arrival->Wait().tokens == ExpectedTokens(2, 1),
         "both prompts keep their trajectories");
  const auto boundaries = Boundaries(control->Events(), 1);
  Expect(!boundaries.empty() && !boundaries.front().events.empty() &&
             Matches(boundaries.front().events.back(), EventKind::kAdvance, 2),
         "the pass waits for the arrival's cache copy, then for its answer");
}

// Every runner: a long pass gives way to the cache copy of a request that
// then decodes, but not for long.
TEST_CASE("TestLongPassWaitsForAShortCapture") {
  for (const bool ends : {true, false}) {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 4096;
    control->scheduling = TextSchedulingProfile{.pass_tokens = 4};
    std::binary_semaphore release(0);
    control->labeled_snapshot_callback = [&](TextRunnerToken label) {
      if (label != 2)
        return;
      if (ends)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      else
        (void)release.try_acquire_for(kTestTimeout);
    };
    auto scheduler = MakeScheduler(control, 2, 2);
    std::optional<TextGenerationScheduler::Request> arrival;
    std::atomic<int> passes{0};
    control->before_prefill = [&](TextRunnerToken label) {
      if (label != 1)
        return;
      const int pass = ++passes;
      if (pass == 1)
        arrival = scheduler->Submit(Prompt(2, 2), 1, 0.0F);
      else if (pass == 3)
        release.release();
    };
    // Two prompts at once first, so the long one's passes are bounded.
    auto first = scheduler->Submit({5}, 2, 0.0F);
    auto second = scheduler->Submit({6}, 2, 0.0F);
    (void)first.Wait();
    (void)second.Wait();
    Expect(scheduler->Submit(Prompt(1, 20), 2, 0.0F).Wait().tokens ==
                   ExpectedTokens(1, 2) &&
               arrival->Wait().tokens == ExpectedTokens(2, 1),
           "both prompts keep their trajectories");
    const auto events = control->Events();
    const auto answer = EventIndex(events, EventKind::kAdvance, 2);
    const auto next = EventIndex(events, EventKind::kPrefill, 1, 1);
    Expect(ends ? answer < next : next < answer,
           ends ? "the short request answers before the next long pass"
                : "a copy that takes too long does not hold up the prompt");
  }
}

TEST_CASE("TestCachedFollowUpRunsInsideAPass") {
  auto control = SharedPrefixControl(true);
  control->scheduling = TextSchedulingProfile{
      .pass_tokens = 1024, .max_layer_groups = 2, .nested_prefill_groups = 8};
  control->prefill_capacity = 4096;
  auto scheduler = MakeScheduler(control, 2);
  const auto history = SharedPrompt(1200, 7000, 8);
  (void)scheduler->Submit(history, 2, 0.0F).Wait();
  auto follow_up = history;
  for (TextRunnerToken token = 0; token < 20; ++token)
    follow_up.push_back(8000 + token);
  std::optional<TextGenerationScheduler::Request> arrival;
  DuringPass(*control, 2,
             [&] { arrival = scheduler->Submit(follow_up, 2, 0.0F); });
  auto longer = Prompt(2, 3000);
  Expect(
      scheduler->Submit(longer, 2, 0.0F).Wait().tokens == ExpectedTokens(2, 2),
      "the long prompt keeps its trajectory");
  const auto result = arrival->Wait();
  Expect(result.cache_hit && result.cached_prompt_tokens >= 1200,
         "the follow-up reuses its history");
  const auto boundaries = Boundaries(control->Events(), 2);
  Expect(!boundaries.empty() &&
             std::ranges::any_of(boundaries.front().events,
                                 [](const Event& event) {
                                   return Matches(event, EventKind::kPrefill,
                                                  1);
                                 }),
         "what it adds runs inside the long prompt's pass");
}

TEST_CASE("TestArrivalSharingThePassWaitsForItsCheckpoint") {
  auto control = SharedPrefixControl(true);
  control->scheduling = TextSchedulingProfile{
      .pass_tokens = 1024, .max_layer_groups = 2, .nested_prefill_groups = 8};
  control->prefill_capacity = 1024;
  auto scheduler = MakeScheduler(control, 2);
  std::optional<TextGenerationScheduler::Request> arrival;
  // Both start with the same 1,200 tokens, more than the running pass holds,
  // so the long prompt can still stop where they part.
  DuringPass(*control, 1, [&] {
    arrival = scheduler->Submit(SharedPrompt(1200, 9000, 50), 2, 0.0F);
  });
  (void)scheduler->Submit(SharedPrompt(1200, 5000, 2000), 2, 0.0F).Wait();
  const auto result = arrival->Wait();
  Expect(result.cache_hit && result.cached_prompt_tokens >= 512,
         "the arrival takes the prefix from the running prompt");
  // Its own tokens may run inside a later pass, once it has the prefix.
  const auto boundaries = Boundaries(control->Events(), 1);
  Expect(!boundaries.empty() && boundaries.front().events.empty(),
         "it computes nothing inside the pass it arrived in");
}

TEST_CASE("TestOnlyPlainTextJoinsAPass") {
  using namespace gufo;
  for (const bool image : {true, false}) {
    auto control = NestingControl();
    control->accepts_prompt_context = true;
    auto runner = std::make_shared<AdapterRunner>(control);
    server::TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    TextGenerationScheduler scheduler(
        std::make_shared<TextRunnerPool>(runner, 2),
        {.prefill_unit_tokens = 2});
    const auto submit = [&](std::vector<TextRunnerToken> prompt, float scale,
                            bool with_image) {
      TextRequestMetadata meta{};
      const ext::TextLoraScale lora{0, scale};
      meta.lora = registry.Admit(std::span(&lora, 1));
      if (with_image) {
        auto input = std::make_shared<ext::TextPromptContext>();
        input->cache_prefixes = {{1, {}}};
        input->cache_identity = {42};
        meta.prompt_context = std::move(input);
      }
      return scheduler.Submit(std::move(prompt), 2, 0.F, {}, false,
                              std::move(meta));
    };
    std::optional<TextGenerationScheduler::Request> arrival;
    DuringPass(*control, 1, [&] {
      arrival = submit(Prompt(2, 2), image ? 0.F : 1.F, image);
    });
    Expect(submit(Prompt(1, 20), 0.F, false).Wait().completion_tokens == 2 &&
               arrival->Wait().completion_tokens == 2,
           "both requests complete");
    for (const auto& boundary : Boundaries(control->Events(), 1))
      Expect(boundary.events.empty(),
             image ? "an image prompt waits for the pass"
                   : "a prompt with an adapter waits for the pass");
  }
}

// Random arrivals, lengths, cancellations and cache copies: every request
// keeps the tokens it has alone.
TEST_CASE("TestNestedPrefillsKeepEveryTrajectory") {
  std::size_t nested = 0;
  for (unsigned seed = 0; seed < 40; ++seed) {
    std::mt19937 random(seed);
    const auto pick = [&](unsigned low, unsigned high) {
      return low + random() % (high - low + 1);
    };
    auto control = NestingControl();
    control->max_context = 4096;
    control->supports_batched_advance = pick(0, 1) == 1;
    control->multi_token_decode = pick(0, 1) == 1;
    control->batched_multi_token_decode =
        control->multi_token_decode && pick(0, 1) == 1;
    if (pick(0, 1) == 1)
      control->snapshot_callback = [] {
        gufo::platform::SleepBriefly(std::chrono::microseconds(200));
      };
    control->before_prefill = [](TextRunnerToken) {
      gufo::platform::SleepBriefly(std::chrono::microseconds(100));
    };
    auto scheduler = MakeScheduler(
        control, pick(2, 4), 2,
        TextSchedulerPolicy{.max_pending_requests = 30,
                            .max_pending_requests_per_client = 30});
    struct Sent {
      TextGenerationScheduler::Request request;
      TextRunnerToken label;
      std::size_t tokens;
      bool cancel;
    };
    std::vector<Sent> sent;
    for (TextRunnerToken label = 1; label <= 30; ++label) {
      const std::size_t length = pick(0, 2) == 0 ? pick(9, 40) : pick(1, 2);
      const std::size_t tokens = pick(1, 6);
      sent.push_back({scheduler->Submit(Prompt(label, length), tokens, 0.0F),
                      label, tokens, pick(0, 9) == 0});
      if (pick(0, 2) != 0)
        gufo::platform::SleepBriefly(std::chrono::microseconds(pick(0, 300)));
      if (sent.back().cancel)
        sent.back().request.Cancel();
    }
    for (auto& entry : sent) {
      const auto result = entry.request.Wait();
      const auto expected = ExpectedTokens(entry.label, entry.tokens);
      Expect(result.cancelled ? entry.cancel : result.tokens == expected,
             "a request keeps its own trajectory");
      Expect(std::ranges::equal(result.tokens,
                                std::span(expected).first(std::min(
                                    result.tokens.size(), expected.size()))),
             "a cancelled request stops on its own trajectory");
    }
    const auto events = control->Events();
    for (const auto& entry : sent)
      for (const auto& boundary : Boundaries(events, entry.label))
        nested += static_cast<std::size_t>(std::ranges::count(
            boundary.events, EventKind::kPrefill, &Event::kind));
  }
  Expect(nested != 0, "some prompts ran inside others");
}

}  // namespace
