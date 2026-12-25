#include "tests/serving/text/text_generation_scheduler_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

thread_local bool fail_prompt_enqueue_allocation{};
}  // namespace

// Arm only the submitting thread, after its live-headroom sample. Worker
// allocations remain unaffected and the next queue allocation fails once.
void* operator new(std::size_t bytes) {
  if (std::exchange(fail_prompt_enqueue_allocation, false))
    throw std::bad_alloc();
  if (void* memory = std::malloc(bytes ? bytes : 1))
    return memory;
  throw std::bad_alloc();
}
void operator delete(void* memory) noexcept {
  std::free(memory);
}
void operator delete(void* memory, std::size_t) noexcept {
  std::free(memory);
}

TEST_CASE("TestPromptProgressPrecedesStreamedTokens") {
  using gufo::server::TextGenerationBackend;
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 2;
  control->snapshots = true;
  auto scheduler = MakeScheduler(control, 1);
  auto run = [&](std::vector<TextRunnerToken> prompt, bool stream,
                 bool report_progress = true) {
    std::vector<TextGenerationBackend::PromptProgress> progress;
    std::size_t tokens = 0;
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.return_progress = report_progress;
    auto request =
        scheduler->Submit(std::move(prompt), 2, 0.0F, {}, stream, metadata);
    (void)request.Wait(
        [&](std::string_view) {
          ++tokens;
          return true;
        },
        [&](const TextGenerationBackend::PromptProgress& value) {
          Expect(tokens == 0, "prompt progress precedes generated tokens");
          Expect(
              progress.empty() || value.processed >= progress.back().processed,
              "prompt progress never moves backwards");
          progress.push_back(value);
          return true;
        });
    return progress;
  };

  const auto cold = run({7, 70, 71, 72, 73}, true);
  Expect(!cold.empty() && cold.back().total == 5 && cold.back().cache == 0 &&
             cold.back().processed == 5 && cold.back().time_ms >= 0,
         "cold prompt progress ends with the complete prompt");

  const auto cached = run({7, 70, 71, 72, 73, 700, 701, 80}, true);
  Expect(!cached.empty() && cached.back().total == 8 &&
             cached.back().cache == 7 && cached.back().processed == 8,
         "cached prompt progress counts reused tokens as processed");

  Expect(run({9, 90, 91}, false).empty(),
         "buffered requests do not publish prompt progress");
  Expect(run({9, 90, 91}, true, false).empty(),
         "streaming alone does not enable progress publication");
}

TEST_CASE("TestStreamStartPrecedesPrefill") {
  using namespace std::chrono_literals;
  const auto submit = [](TextGenerationScheduler& scheduler,
                         std::vector<TextRunnerToken> prompt, bool stream) {
    return scheduler.Submit(std::move(prompt), 2, 0.0F, {}, stream,
                            TextGenerationScheduler::RequestMetadata{});
  };
  {
    // Admission starts a stream while its prompt is still being processed.
    auto control = std::make_shared<FakeControl>();
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(
        control, 1, {}, {.stream_start_delay = std::chrono::hours(1)});
    auto request = submit(*scheduler, {1, 10, 11}, true);
    std::binary_semaphore started(0);
    std::atomic<int> starts{0};
    std::atomic<int> tokens{0};
    auto consume = std::async(std::launch::async, [&] {
      return request.Wait(
          [&](std::string_view) {
            ++tokens;
            return true;
          },
          {},
          [&] {
            Expect(tokens == 0, "stream start precedes generated tokens");
            ++starts;
            started.release();
            return true;
          });
    });
    control->WaitForPrefill(1);
    Expect(started.try_acquire_for(kTestTimeout),
           "admission starts a stream before prefill completes");
    control->ReleasePrefill();
    Expect(!consume.get().cancelled && tokens > 0 && starts == 1,
           "an admitted stream starts exactly once");
  }
  {
    // A stream waiting behind another request starts after the bound.
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler =
        MakeScheduler(control, 1, {}, {.stream_start_delay = 20ms});
    auto active = submit(*scheduler, {1, 10}, true);
    control->WaitForAdvance(1);
    auto queued = submit(*scheduler, {2, 20}, true);
    std::atomic<int> starts{0};
    std::binary_semaphore started(0);
    auto consume = std::async(std::launch::async, [&] {
      return queued.Wait({}, {}, [&] {
        Expect(queued.phase() == gufo::server::TextRequestPhase::kQueued,
               "a queued stream starts before admission");
        ++starts;
        started.release();
        return true;
      });
    });
    Expect(started.try_acquire_for(kTestTimeout),
           "a queued stream starts after its bound");
    control->ReleaseAdvance();
    Expect(!active.Wait().cancelled && !consume.get().cancelled && starts == 1,
           "admission after a queued start does not start again");
  }
  {
    // Buffered requests and failures before admission never start.
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler = MakeScheduler(
        control, 1, {}, {.stream_start_delay = std::chrono::hours(1)});
    auto active = submit(*scheduler, {1, 10}, false);
    control->WaitForAdvance(1);
    auto queued = submit(*scheduler, {2, 20}, true);
    queued.Cancel();
    control->ReleaseAdvance();
    bool started = false;
    Expect(queued.Wait({}, {}, [&] { return started = true; }).cancelled &&
               !started,
           "a request cancelled while queued never starts");
    Expect(!active.Wait({}, {}, [&] { return started = true; }).cancelled &&
               !started,
           "buffered requests never start");
  }
}

TEST_CASE("TestPromptProgressCancellation") {
  for (const bool callback_throws : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->prefill_capacity = 2;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.return_progress = true;
    auto request =
        scheduler->Submit({1, 10, 11, 12}, 8, 0.0F, {}, true, metadata);
    control->WaitForPrefill(1);
    std::binary_semaphore received(0);
    auto consume = std::async(std::launch::async, [&] {
      try {
        const auto result = request.Wait({}, [&](const auto&) {
          received.release();
          if (callback_throws)
            throw std::runtime_error("progress callback failed");
          return false;
        });
        Expect(!callback_throws && result.cancelled,
               "progress callback can cancel before the first token");
      } catch (const std::runtime_error& error) {
        Expect(callback_throws &&
                   std::string_view(error.what()) == "progress callback failed",
               "progress callback exceptions propagate");
      }
    });
    Expect(received.try_acquire_for(kTestTimeout), "initial progress is live");
    request.Cancel();
    control->ReleasePrefill();
    consume.get();
    const auto peer = scheduler->Submit({2, 20}, 2, 0.0F).Wait();
    Expect(!peer.cancelled && peer.completion_tokens == 2,
           "progress cancellation leaves peer state usable");
  }
}

// A client cancels a stream, then replays its answer as text in the next
// prompt (#1154, #1213). The replay must continue the cancelled frontier even
// when it arrives while that stream is still decoding: otherwise the same
// request samples from a different tokenization once the frontier is free.
TEST_CASE("TestRetryDuringCancelledStreamAlignsToItsFrontier") {
  for (const std::size_t capacity : {1U, 2U}) {
    auto control = std::make_shared<FakeControl>();
    control->snapshots = true;
    control->incremental_text_is_exact = true;
    control->block_advance_label = 1;
    auto scheduler = MakeScheduler(control, capacity);
    std::atomic<bool> disconnected{false};
    auto stream = scheduler->Submit(
        {1, 10}, 8, 0.0F, [&] { return disconnected.load(); }, true);
    // The stream is decoding its first token, 100, when its client
    // disconnects and sends the retry.
    control->WaitForAdvance(1);
    disconnected = true;
    // Pieces "10" and "0" replay the text of the sampled token 100.
    auto retry = scheduler->Submit({1, 10, 10, 0, 7}, 1, 0.0F);
    control->ReleaseAdvance();
    const auto cancelled = stream.Wait();
    const auto resumed = retry.Wait();
    Expect(cancelled.cancelled && cancelled.tokens == ExpectedTokens(1, 1),
           "the stream is cancelled after its first token");
    Expect(resumed.prompt_tokens == 4 && resumed.cached_prompt_tokens == 3,
           "a retry submitted during the cancelled stream continues its "
           "frontier at capacity " +
               std::to_string(capacity) + " (prompt " +
               std::to_string(resumed.prompt_tokens) + ", cached " +
               std::to_string(resumed.cached_prompt_tokens) + ")");
  }
}

// A replayed answer can align to more tokens than its text had. Its output
// still ends where the shared state ends, here before the context: a runner
// may declare fewer bytes than the whole pages its context takes.
TEST_CASE("TestAlignedReplayEndsWithTheSharedState") {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 16384 + 500;
  control->shared_full_sessions = 1;
  control->snapshots = true;
  control->incremental_text_is_exact = true;
  auto scheduler = MakeScheduler(control, 2);
  const auto shared = scheduler->SharedStateSnapshot();
  Expect(shared && shared->max_prompt_tokens == 16383,
         "the shared state ends before the context");
  const auto first = scheduler->Submit({1, 10}, 3, 0.0F).Wait();
  Expect(first.tokens == ExpectedTokens(1, 3), "the answer samples 100 to 102");
  // One token spells the three sampled ones.
  const auto replay = scheduler->Submit({1, 10, 100101102, 7}, 0, 0.0F).Wait();
  Expect(
      replay.prompt_tokens == 6 && replay.tokens.size() == 16384 - 6 &&
          replay.finish_reason == TextGenerationBackend::FinishReason::kLength,
      "an aligned replay ends with length at the end of the shared state");
}

// /slots reads a session's prompt size and token limit while admission aligns
// the replayed answer and rewrites both. ThreadSanitizer reports the race if
// they are not read and written under one lock.
TEST_CASE("TestSessionStatesDuringFrontierAlignment") {
  for (int round = 0; round < 20; ++round) {
    auto control = std::make_shared<FakeControl>();
    control->snapshots = true;
    control->incremental_text_is_exact = true;
    auto scheduler = MakeScheduler(control, 1);
    const auto first = scheduler->Submit({1, 10}, 1, 0.0F).Wait();
    std::atomic<bool> stop{false};
    std::atomic<bool> plausible{true};
    std::jthread slots([&] {
      while (!stop)
        for (const auto& state : scheduler->SessionStates())
          if (state.processing && state.prompt_tokens != 4 &&
              state.prompt_tokens != 5)
            plausible = false;
    });
    // Pieces "10" and "0" replay the text of the sampled token 100.
    const auto replay = scheduler->Submit({1, 10, 10, 0, 7}, 1, 0.0F).Wait();
    stop = true;
    slots.join();
    Expect(first.tokens == ExpectedTokens(1, 1) && replay.prompt_tokens == 4,
           "the replay is aligned to its frontier");
    Expect(plausible, "a session reports its prompt before or after alignment");
  }
}

// A runner may attach a prompt context to every request (Inkling 2 passes its
// tool names). A context that declares itself independent of the
// tokenization, and carries no cache inputs, keeps the replayed answer
// aligned to its frontier (#1154), as does one that moves its image after the
// replayed answer (#1539); any other context keeps the rendered tokens.
TEST_CASE("TestPromptContextAllowsFrontierAlignment") {
  struct Context final : gufo::server::TextPromptContext {
    bool independent{false};
    // A movable image at this position, or none.
    std::size_t image{0};
    [[nodiscard]] bool TokenizationIndependent() const override {
      return independent;
    }
    [[nodiscard]] std::shared_ptr<const TextPromptContext> Realigned(
        std::span<const gufo::server::TextRunnerToken>, std::size_t,
        std::size_t seam, std::size_t aligned_seam) const override {
      if (image == 0 || image < seam)
        return nullptr;
      auto moved = std::make_shared<Context>(*this);
      moved->image = image - seam + aligned_seam;
      moved->cache_prefixes = {{moved->image, {}}};
      return moved;
    }
  };
  for (const int kind : {0, 1, 2, 3}) {
    auto control = std::make_shared<FakeControl>();
    control->snapshots = true;
    control->incremental_text_is_exact = true;
    control->accepts_prompt_context = true;
    auto scheduler = MakeScheduler(control, 1);
    const auto first = scheduler->Submit({1, 10}, 1, 0.0F).Wait();
    Expect(first.tokens == ExpectedTokens(1, 1), "the answer samples 100");
    auto context = std::make_shared<Context>();
    context->independent = kind != 0;
    if (kind >= 2)
      context->cache_identity = {1};
    if (kind == 3) {
      context->independent = false;
      context->image = 4;
      context->cache_prefixes = {{4, {}}};
    }
    TextRequestMetadata metadata;
    metadata.prompt_context = context;
    // Pieces "10" and "0" replay the text of the sampled token 100.
    const auto replay =
        scheduler->Submit({1, 10, 10, 0, 7}, 1, 0.0F, {}, false, metadata)
            .Wait();
    const bool aligned = kind == 1 || kind == 3;
    Expect(replay.prompt_tokens == (aligned ? 4U : 5U) &&
               (!aligned || replay.cached_prompt_tokens == 3),
           "context kind " + std::to_string(kind) +
               (aligned ? " continues" : " keeps") + " the frontier (prompt " +
               std::to_string(replay.prompt_tokens) + ", cached " +
               std::to_string(replay.cached_prompt_tokens) + ")");
  }
}

// An adapter selection does not move prompt tokens: the replayed answer
// continues the frontier sampled with the same selection. Stock and another
// scale computed other states and keep the rendered tokens.
TEST_CASE("TestAdapterSelectionKeepsFrontierAlignment") {
  using namespace gufo;
  for (const float scale : {1.0F, 0.5F, 0.0F}) {
    auto control = std::make_shared<FakeControl>();
    control->snapshots = true;
    control->incremental_text_is_exact = true;
    auto runner = std::make_shared<AdapterRunner>(control);
    server::TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    TextGenerationScheduler scheduler(
        std::make_shared<TextRunnerPool>(runner, 1));
    TextRequestMetadata metadata{};
    metadata.lora = registry.Admit({});
    const auto first =
        scheduler.Submit({1, 10}, 1, 0.0F, {}, false, metadata).Wait();
    // Scale 1 multiplies the fake adapter's 10 by alpha 4 over rank 2.
    Expect(first.tokens == std::vector<TextRunnerToken>{120},
           "the adapted answer samples 120");
    const ext::TextLoraScale replay_scale{0, scale};
    metadata.lora = registry.Admit(std::span(&replay_scale, 1));
    // Pieces "12" and "0" replay the text of the sampled token 120.
    const auto replay =
        scheduler.Submit({1, 10, 12, 0, 7}, 1, 0.0F, {}, false, metadata)
            .Wait();
    const bool aligned = scale == 1.0F;
    Expect(replay.prompt_tokens == (aligned ? 4U : 5U) &&
               (!aligned || replay.cached_prompt_tokens == 3),
           "scale " + std::to_string(scale) +
               (aligned ? " continues" : " keeps") + " the frontier (prompt " +
               std::to_string(replay.prompt_tokens) + ", cached " +
               std::to_string(replay.cached_prompt_tokens) + ")");
  }
}

TEST_CASE("TestIgnoreEosIsRequestScoped") {
  auto control = std::make_shared<FakeControl>();
  control->eos_after = 0;
  auto scheduler = MakeScheduler(control, 1);
  gufo::sampling::SamplingConfig sampling;
  const auto normal = scheduler->Submit({1}, 4, sampling).Wait();
  Expect(normal.tokens.empty() &&
             normal.finish_reason ==
                 gufo::server::TextGenerationBackend::FinishReason::kStop &&
             normal.stop_token == 77u,
         "normal request stops at EOS and names the token");
  TextGenerationScheduler::RequestMetadata metadata;
  metadata.stop_at_eos = false;
  const auto ignored =
      scheduler->Submit({2}, 4, sampling, {}, false, metadata).Wait();
  Expect(ignored.tokens.size() == 4 &&
             ignored.finish_reason ==
                 gufo::server::TextGenerationBackend::FinishReason::kLength &&
             !ignored.stop_token,
         "ignore-EOS request reaches its exact token limit");
  const auto restored = scheduler->Submit({3}, 4, sampling).Wait();
  Expect(restored.tokens.empty() &&
             restored.finish_reason ==
                 gufo::server::TextGenerationBackend::FinishReason::kStop,
         "reused runner restores EOS stopping for the next request");
}

TEST_CASE("TestEmptyTokenIsPublished") {
  auto control = std::make_shared<FakeControl>();
  control->output_pieces = {""};
  auto scheduler = MakeScheduler(control, 1);
  std::size_t events = 0;
  auto request = scheduler->Submit({1}, 1, 0.0F, {}, true);
  const auto result = request.Wait([&](std::string_view piece) {
    Expect(piece.empty(), "empty token has no text bytes");
    ++events;
    return true;
  });
  Expect(result.tokens.size() == 1 && events == 1,
         "one empty decoded token still has one streaming event");
  Expect(result.max_buffered_output_bytes >= 1,
         "an empty streamed piece still charges the output budget");
}

TEST_CASE("TestTokenLogprobs") {
  for (const bool multi : {false, true}) {
    for (const bool preview : {false, true}) {
      auto control = std::make_shared<FakeControl>();
      control->multi_token_decode = multi;
      control->preview_first_token = preview;
      control->stop_after = 3;
      auto scheduler = MakeScheduler(control, 2);
      gufo::sampling::SamplingConfig config;
      config.logprobs = 2;
      auto request = scheduler->Submit({1, 10, 11}, 8, config, {}, true);
      auto peer =
          scheduler->Submit({2, 20, 21}, 2, gufo::sampling::SamplingConfig{});
      std::vector<gufo::sampling::TokenId> observed;
      const auto result =
          request.Wait([&](const gufo::server::TokenPiece& piece) {
            Expect(piece.logprobs != nullptr,
                   "every selected token carries metadata");
            observed.push_back(piece.logprobs->entries.front().id);
            return true;
          });
      Expect(result.tokens == ExpectedTokens(1, 3) &&
                 observed == ExpectedTokens(1, 4),
             "preview and speculative blocks publish each token and EOS "
             "exactly once");
      Expect(result.logprobs.size() == observed.size(),
             "stream and buffered records agree");
      Expect(peer.Wait().logprobs.empty(),
             "concurrent disabled requests retain no metadata");
      const auto resumed = scheduler->Submit({1, 10, 11}, 2, config).Wait();
      Expect(resumed.logprobs.size() == 2,
             "a reused session owns fresh logprob state");
      auto cancelled = scheduler->Submit({3, 30, 31}, 8, config, {}, true);
      std::size_t delivered = 0;
      const auto cancelled_result =
          cancelled.Wait([&](const gufo::server::TokenPiece& piece) {
            Expect(piece.logprobs != nullptr,
                   "cancelled stream retains delivered metadata");
            ++delivered;
            return false;
          });
      Expect(cancelled_result.cancelled && delivered == 1,
             "cancellation stops metadata delivery with text");
      const auto after_cancel =
          scheduler->Submit({4, 40, 41}, 2, config).Wait();
      Expect(after_cancel.logprobs.size() == 2 &&
                 after_cancel.logprobs.front().entries.front().id ==
                     ExpectedTokens(4, 1).front(),
             "reclaimed sessions do not leak cancelled metadata");
    }
  }
  for (const bool stream : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    TextSchedulerPolicy policy;
    if (stream) {
      policy.max_buffered_output_bytes_per_request = 32;
      policy.max_buffered_output_bytes_total = 32;
    } else {
      policy.max_output_bytes_per_request = 32;
    }
    auto scheduler = MakeScheduler(control, 1, {}, policy);
    gufo::sampling::SamplingConfig config;
    config.logprobs = 0;
    bool failed = false;
    std::size_t scored = 0;
    try {
      scored = scheduler->Submit({1, 10}, 2, config, {}, stream)
                   .Wait()
                   .logprobs.size();
    } catch (const TextGenerationError& error) {
      failed = error.code() == TextGenerationErrorCode::kOutputBackpressure;
    }
    Expect(stream ? failed : scored == 2,
           stream ? "metadata counts toward backpressure limits"
                  : "metadata does not count toward the text byte limit");
  }
}

TEST_CASE("TestBackendRefusesWhatTheRunnerCannotHonor") {
  auto control = std::make_shared<FakeControl>();
  control->refuses_controls = true;
  gufo::server::InferenceBackend backend;
  std::string error;
  Expect(backend.load(std::make_shared<FakeRunner>(control), &error), error);
  gufo::sampling::SamplingConfig server;
  server.min_p = 0.05F;
  server.repeat_penalty = 1.1F;
  backend.set_sampling_defaults(0, server,
                                gufo::sampling::SamplingOverrides::All());
  const auto refused = [&](const gufo::sampling::SamplingConfig& sampling) {
    std::size_t count = 0;
    const auto attempt = [&](auto call) {
      try {
        call();
      } catch (const std::invalid_argument& failure) {
        count += std::string_view(failure.what()) == "no such control" ? 1 : 0;
      }
    };
    gufo::ext::ChatRequest request;
    request.messages.emplace_back(gufo::ext::ChatRole::kUser, "Hi");
    attempt([&] { (void)backend.chat(request, 1, sampling, {}, {}); });
    attempt([&] { (void)backend.start_chat(request, 1, sampling, {}, false); });
    attempt([&] {
      (void)backend.complete("Hi", 1, sampling, {}, {}, "", {}, true, true,
                             true);
    });
    attempt([&] {
      (void)backend.start_complete("Hi", 1, sampling, {}, false, false, "", {},
                                   false, true, true, true, {});
    });
    return count;
  };
  Expect(refused(server) == 0, "the server's own defaults refuse nothing");
  auto request = server;
  request.min_p = 0.2F;
  Expect(refused(request) == 4, "min_p set by a request is refused everywhere");
  request = server;
  request.presence_penalty = 0.5F;
  Expect(refused(request) == 4, "so is a penalty");

  // Token counts and rendered prompts refuse what chat() refuses.
  gufo::ext::ChatRequest format;
  format.messages.emplace_back(gufo::ext::ChatRole::kUser, "Hi");
  std::size_t count = 0;
  const auto attempt = [&](auto call) {
    try {
      call();
    } catch (const std::invalid_argument& failure) {
      count += std::string_view(failure.what()) == "no such control" ? 1 : 0;
    }
  };
  attempt([&] { (void)backend.count_chat_tokens(format); });
  attempt([&] { (void)backend.render_chat_prompt(format); });
  Expect(count == 0, "a plain request is counted and rendered");
  format.response_format = gufo::sampling::JsonConstraint::Object();
  attempt([&] { (void)backend.count_chat_tokens(format); });
  attempt([&] { (void)backend.render_chat_prompt(format); });
  Expect(count == 2, "an unsupported format is refused there too");

  // The server's own reasoning budget refuses nothing; another one does.
  gufo::ext::ChatRequest budget;
  budget.messages.emplace_back(gufo::ext::ChatRole::kUser, "Hi");
  budget.reasoning.budget_tokens = 32;
  backend.set_reasoning_defaults(budget.reasoning);
  attempt([&] { (void)backend.count_chat_tokens(budget); });
  Expect(count == 2, "the server's reasoning budget is not refused");
  budget.reasoning.budget_tokens = 64;
  attempt([&] { (void)backend.count_chat_tokens(budget); });
  Expect(count == 3, "a request's reasoning budget is refused");
}

TEST_CASE("TestRawCompletionDefaultsFollowTheServerThinkingMode") {
  // The routes resolve a raw completion's defaults for the server's thinking
  // mode, so a preset that differs by mode must not look set by the request.
  auto control = std::make_shared<FakeControl>();
  control->refuses_controls = true;
  gufo::sampling::TextSamplingValues on;
  auto off = on;
  off.presence_penalty = 1.5F;
  control->sampling_defaults =
      gufo::sampling::TextSamplingDefaults{on, on, off};
  gufo::server::InferenceBackend backend;
  std::string error;
  Expect(backend.load(std::make_shared<FakeRunner>(control), &error), error);
  backend.set_reasoning_defaults({.enabled = false});
  const auto sampling = backend.sampling_defaults().Resolve(false);
  Expect(sampling.presence_penalty == 1.5F, "the preset applies");
  bool refused = false;
  try {
    (void)backend.complete("Hi", 1, sampling, {}, {}, "", {}, true, true, true);
    (void)backend.start_complete("Hi", 1, sampling, {}, false, false, "", {},
                                 false, true, true, true, {});
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  Expect(!refused, "the server's own preset refuses nothing");
}

#if defined(ENGINE_ENABLE_HIP)
TEST_CASE("TestBackendPreservesModelSamplingPreset") {
  using gufo::sampling::TextModelPreset;
  for (const auto preset : {TextModelPreset::kQwen38}) {
    auto control = std::make_shared<FakeControl>();
    control->sampling_preset = preset;
    gufo::server::InferenceBackend backend;
    std::string error;
    Expect(backend.load(std::make_shared<FakeRunner>(control), &error), error);
    Expect(backend.sampling_defaults().provider ==
               gufo::sampling::PresetDefaults(preset),
           "loading an extension preserves its sampling preset");
    for (const bool thinking : {false, true}) {
      const auto defaults = backend.sampling_defaults().Resolve(thinking);
      const bool qwen_off = preset == TextModelPreset::kQwen38 && !thinking;
      Expect(
          defaults.temperature == (qwen_off ? 0.7F : 1.0F) &&
              defaults.top_p == (qwen_off ? 0.8F : 0.95F) &&
              defaults.top_k == (preset == TextModelPreset::kQwen38 ? 20 : 0) &&
              defaults.presence_penalty == (qwen_off ? 1.5F : 0.0F),
          "omitted sampling settings use the model's thinking preset");
    }
    gufo::sampling::SamplingConfig configured;
    configured.temperature = 0.25F;
    backend.set_sampling_defaults(32, configured, {.temperature = true});
    const auto defaults = backend.sampling_defaults();
    Expect(defaults.provider == gufo::sampling::PresetDefaults(preset) &&
               defaults.max_tokens == 32 &&
               defaults.Resolve(true).temperature == 0.25F &&
               defaults.Resolve(true).top_p == 0.95F,
           "server overrides retain the model preset for omitted fields");
  }
}

TEST_CASE("TestBackendRejectsInvalidSamplingDefaults") {
  auto control = std::make_shared<FakeControl>();
  control->sampling_defaults.emplace();
  control->sampling_defaults->thinking_disabled.temperature = -1.0F;
  gufo::server::InferenceBackend backend;
  std::string error;
  Expect(!backend.load(std::make_shared<FakeRunner>(control), &error) &&
             !error.empty(),
         "invalid provider sampling defaults fail model load");
}
#endif

TEST_CASE("TestReasoningTokenCount") {
  using State = gufo::server::TextGenerationBackend::InitialOutputState;
  using Pieces = std::vector<std::string>;
  const gufo::ext::ReasoningMarkup markup{"<a>\n", "</a>"};
  const auto count = [&markup](const Pieces& pieces, State initial) {
    std::vector<gufo::tokenization::TokenId> tokens(pieces.size());
    std::iota(tokens.begin(), tokens.end(), 0);
    return gufo::server::CountReasoningTokens(
        tokens, initial, markup,
        [&pieces](gufo::tokenization::TokenId token) { return pieces[token]; });
  };
  Expect(count({"x", "y", "</a>", "z"}, State::kThought) == 2,
         "output inside reasoning counts to the close");
  Expect(count({"x", "y", "z"}, State::kThought) == 3,
         "unclosed reasoning counts to the end");
  Expect(count({"<a>", "\n", "x", "</a>"}, State::kThought) == 1,
         "a repeated opener is not reasoning");
  Expect(count({"<a>", "\n", "x", "y", "</a>", "z"}, State::kAuto) == 2,
         "a model-opened block counts without its delimiters");
  Expect(count({"<a>", "\n\n", "x", "</a>"}, State::kAuto) == 2,
         "a delimiter token merged with its neighbour still opens the block");
  Expect(count({"<a>\n", "x", "y</", "a>"}, State::kAuto) == 2,
         "a token holding text before the close counts");
  Expect(count({"x", "<a>\n", "y", "</a>"}, State::kAuto) == 0,
         "an automatic phase counts only a leading block");
  Expect(count({" \n", "<a>\n", "y", "</a>"}, State::kAuto) == 1,
         "blank text may precede the opener");
  Expect(count({"<a>"}, State::kAuto) == 0,
         "a partial opener is not reasoning");
  Expect(count({"<a>\n", "x"}, State::kAuto) == 1,
         "an unclosed model-opened block counts to the end");
  Expect(count({"<a>\n", "x", "</a>"}, State::kText) == 0,
         "text output has no reasoning");
  Expect(count({"\n", "<a>\n", "x", "</a>"}, State::kTextAfterThought) == 0,
         "text after reasoning the prompt closed has no reasoning");
  Expect(count({}, State::kThought) == 0, "no output counts nothing");

  // Pieces may carry markup the raw tokens do not spell; framing tokens may
  // have empty pieces.
  const auto in_text = [&markup](const Pieces& pieces, State initial) {
    std::string text;
    std::vector<std::size_t> ends;
    for (const auto& piece : pieces) {
      text += piece;
      ends.push_back(text.size());
    }
    return gufo::server::CountReasoningTokens(text, ends, initial, markup);
  };
  Expect(in_text({"<a>\nx", "y", "", "</a>z"}, State::kAuto) == 2,
         "emitted reasoning counts the tokens that carry it");
  Expect(in_text({"", "", "z"}, State::kAuto) == 0,
         "emitted text with no reasoning counts nothing");
  Expect(in_text({"x", "</a>", "z"}, State::kThought) == 1,
         "emitted reasoning the prompt opened counts to the close");
}

std::vector<TextRunnerToken> LabeledPrompt(TextRunnerToken label,
                                           std::size_t tokens) {
  std::vector<TextRunnerToken> prompt(tokens, 7);
  prompt.front() = label;
  return prompt;
}

// Shared session state (#715): four sessions share what two hold at full
// context. Requests past it wait in arrival order, and run as earlier ones
// end and their state is reclaimed.
TEST_CASE("TestSharedStateWaitsInOrder") {
  constexpr std::size_t kPage = gufo::mem::kPageBytes;
  auto control = std::make_shared<FakeControl>();
  control->max_context = 16384;  // 16 pages at full context
  control->shared_full_sessions = 2;
  auto scheduler = MakeScheduler(control, 4);
  const auto shared = scheduler->SharedStateSnapshot();
  Expect(shared && shared->shared_bytes == 32 * kPage &&
             shared->max_prompt_tokens == 16383,
         "four sessions share two full contexts of state");

  // Hold the scheduler in a small prefill while the others queue.
  control->block_prefill_label = 1;
  auto hold = scheduler->Submit({1, 2}, 1, 0.0F);
  control->WaitForPrefill(1);
  // 13 pages each: two fit beside the held request, the third waits, and a
  // small request behind it waits too: none passes the oldest waiter.
  auto a = scheduler->Submit(LabeledPrompt(10, 13000), 1, 0.0F);
  auto b = scheduler->Submit(LabeledPrompt(11, 13000), 1, 0.0F);
  auto c = scheduler->Submit(LabeledPrompt(12, 13000), 1, 0.0F);
  auto d = scheduler->Submit(LabeledPrompt(13, 100), 1, 0.0F);
  control->ReleasePrefill();
  for (auto* request : {&hold, &a, &b, &c, &d}) {
    const auto result = request->Wait();
    Expect(!result.cancelled && result.tokens.size() == 1,
           "every request runs once state frees");
  }
  const auto events = control->Events();
  const auto prefill = [&](TextRunnerToken label) {
    return EventIndex(events, EventKind::kPrefill, label);
  };
  const auto advance = [&](TextRunnerToken label) {
    return EventIndex(events, EventKind::kAdvance, label);
  };
  Expect(prefill(12) > std::min(advance(10), advance(11)),
         "the third long prompt waits until an earlier one ends");
  // Admitted together, the short one then prefills first.
  Expect(prefill(13) > std::min(advance(10), advance(11)),
         "a short prompt does not pass the waiting long one");
  const auto after = scheduler->SharedStateSnapshot();
  Expect(after && after->waits >= 2 && after->preemptions == 0,
         "waits are counted");
  scheduler.reset();
  control->accounts.clear();
  Expect(gufo::mem::StateLedger::Process().ChargedBytes() == 0 &&
             gufo::mem::StateLedger::Process().PromiseCap() == 0,
         "sessions return their charges and the cap ends with the pool");
}

// Reproduces #1673: with sessions_share_state active and RAM cache off, a
// conversation whose live frontier already exceeds half of the shared cap
// admits its next turn without deadlocking in state_wait, and an uncached
// request on the same prefix reclaims the unused frontier.
TEST_CASE("TestSharedStateContinuesOverHalfCapFrontier") {
  constexpr std::size_t kPage = gufo::mem::kPageBytes;
  auto control = std::make_shared<FakeControl>();
  control->max_context = 16384;  // 16 pages at full context
  control->shared_full_sessions = 1;
  control->snapshots = true;
  auto scheduler = MakeScheduler(control, 3, /*ram_cache_bytes=*/0);
  const auto shared = scheduler->SharedStateSnapshot();
  Expect(shared && shared->shared_bytes == 16 * kPage,
         "three sessions share one 16-page full context");

  auto prompt1 = LabeledPrompt(40, 10000);
  const auto r1 = scheduler->Submit(prompt1, 1, 0.0F).Wait();
  Expect(!r1.cancelled && r1.tokens.size() == 1,
         "turn 1 completes at 10,001 tokens (>50% of 16-page cap)");

  auto prompt2 = prompt1;
  prompt2.push_back(r1.tokens[0]);
  for (int i = 0; i < 200; ++i)
    prompt2.push_back(500 + i);
  const auto r2 = scheduler->Submit(prompt2, 1, 0.0F).Wait();
  Expect(!r2.cancelled && r2.tokens.size() == 1 &&
             r2.cached_prompt_tokens == prompt1.size() + 1,
         "turn 2 continues turn 1's live frontier without deadlocking");
  const auto mid = scheduler->SharedStateSnapshot();
  Expect(mid && mid->waits == 0,
         "continuing an over-half-cap idle frontier needs zero state_waits");

  // Two concurrent continuations behind a held request: the first takes the
  // frontier once the holder finishes, and the second waits then runs cleanly.
  control->block_prefill_label = 41;
  auto hold = scheduler->Submit(LabeledPrompt(41, 6000), 1, 0.0F);
  control->WaitForPrefill(41);
  auto prompt3 = prompt2;
  prompt3.push_back(r2.tokens[0]);
  for (int i = 0; i < 200; ++i)
    prompt3.push_back(800 + i);
  auto w1 = scheduler->Submit(prompt3, 1, 0.0F);
  auto w2 = scheduler->Submit(prompt3, 1, 0.0F);
  control->ReleasePrefill();
  const auto rh = hold.Wait();
  const auto rw1 = w1.Wait();
  const auto rw2 = w2.Wait();
  Expect(!rh.cancelled && !rw1.cancelled && !rw2.cancelled &&
             rw1.tokens.size() == 1 && rw2.tokens.size() == 1,
         "queued over-half-cap continuations drain without deadlock");

  // With cache_prompt=false on the same long prompt, ReclaimState drops the
  // unused live frontier instead of protecting it forever.
  TextGenerationScheduler::RequestMetadata uncached{};
  uncached.cache_prompt = false;
  const auto r3 =
      scheduler->Submit(prompt3, 1, 0.0F, {}, false, uncached).Wait();
  Expect(!r3.cancelled && r3.tokens.size() == 1 && r3.cached_prompt_tokens == 0,
         "cache_prompt=false reclaims an over-half-cap frontier");

  scheduler.reset();
  control->accounts.clear();
  Expect(gufo::mem::StateLedger::Process().ChargedBytes() == 0 &&
             gufo::mem::StateLedger::Process().PromiseCap() == 0,
         "ledger returns to zero after over-half-cap continuation test");
}

// An adapted conversation reserves its next turn against its own selection's
// frontier. Over half of the shared cap, the second turn continues that live
// frontier in place, without reclaiming it and restoring its snapshot.
TEST_CASE("TestAdaptedTurnContinuesItsLiveFrontier") {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 16384;  // 16 pages at full context
  control->shared_full_sessions = 1;
  control->snapshots = true;
  auto runner = std::make_shared<AdapterRunner>(control);
  gufo::server::TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
  auto scheduler = std::make_unique<TextGenerationScheduler>(
      std::make_shared<TextRunnerPool>(runner, 3));
  TextRequestMetadata metadata{};
  metadata.lora = registry.Admit({});

  auto prompt = LabeledPrompt(40, 10000);
  const auto first =
      scheduler->Submit(prompt, 1, 0.0F, {}, false, metadata).Wait();
  Expect(!first.cancelled && first.tokens.size() == 1,
         "adapted turn 1 completes at 10,001 tokens (>50% of 16-page cap)");
  const auto frontier = prompt.size() + 1;
  prompt.push_back(first.tokens[0]);
  for (int i = 0; i < 200; ++i)
    prompt.push_back(500 + i);
  const auto second =
      scheduler->Submit(prompt, 1, 0.0F, {}, false, metadata).Wait();
  Expect(!second.cancelled && second.tokens.size() == 1 &&
             second.cached_prompt_tokens == frontier &&
             second.cache_restore_bytes == 0,
         "adapted turn 2 continues its live frontier (cached " +
             std::to_string(second.cached_prompt_tokens) + ", restored " +
             std::to_string(second.cache_restore_bytes) + " bytes)");

  scheduler.reset();
  control->accounts.clear();
  Expect(gufo::mem::StateLedger::Process().ChargedBytes() == 0 &&
             gufo::mem::StateLedger::Process().PromiseCap() == 0,
         "ledger returns to zero after the adapted continuation test");
}

// 1,000-step randomized property check across 4 sessions sharing 1.5x full
// context (24 pages over 16,384-token sessions): mixes over-half-cap multi-turn
// continuations, branches, cold prompts, cache_prompt=false requests, and
// cancellations, asserting ledger conservation and zero deadlocks.
TEST_CASE("TestSharedStateRandomizedProperty") {
  constexpr std::size_t kPage = gufo::mem::kPageBytes;
  auto control = std::make_shared<FakeControl>();
  control->max_context = 16384;
  control->shared_fixed_bytes = 8 * kPage;
  control->shared_full_sessions = 2;  // 2 * (16 + 8) - 4 * 8 = 16 pages cap
  control->snapshots = true;
  auto scheduler = MakeScheduler(control, 4, /*ram_cache_bytes=*/0);
  const auto shared = scheduler->SharedStateSnapshot();
  const std::size_t cap = gufo::mem::StateLedger::Process().PromiseCap();
  Expect(shared && cap == 16 * kPage, "property test cap is 16 pages");

  std::mt19937 rng(1673U);
  std::vector<std::vector<TextRunnerToken>> histories;
  struct InFlight {
    TextGenerationScheduler::Request handle;
    std::vector<TextRunnerToken> prompt;
    bool cancelled{false};
  };
  std::vector<InFlight> inflight;

  const auto drain_some = [&](std::size_t keep_max) {
    while (inflight.size() > keep_max) {
      Expect(gufo::mem::StateLedger::Process().ChargedBytes() <= cap,
             "charged bytes never exceed PromiseCap during drain");
      auto item = std::move(inflight.front());
      inflight.erase(inflight.begin());
      const auto res = item.handle.Wait();
      Expect(gufo::mem::StateLedger::Process().ChargedBytes() <= cap,
             "charged bytes never exceed PromiseCap after Wait");
      if (!res.cancelled && !res.tokens.empty()) {
        auto next = std::move(item.prompt);
        next.insert(next.end(), res.tokens.begin(), res.tokens.end());
        if (next.size() + 512 < 15500) {
          if (histories.size() < 6)
            histories.push_back(std::move(next));
          else
            histories[rng() % histories.size()] = std::move(next);
        }
      }
    }
  };

  for (int step = 0; step < 1000; ++step) {
    Expect(gufo::mem::StateLedger::Process().ChargedBytes() <= cap,
           "charged bytes stay within PromiseCap before step");
    const std::uint32_t mode = rng() % 10;
    std::vector<TextRunnerToken> prompt;
    TextGenerationScheduler::RequestMetadata meta{};
    if (!histories.empty() && mode < 6) {
      // Continue or branch an existing history (often >50% of the 16-page cap).
      prompt = histories[rng() % histories.size()];
      if (mode == 5 && prompt.size() > 2048)
        prompt.resize(prompt.size() - 500);
      const std::size_t extra = 64 + (rng() % 400);
      for (std::size_t i = 0; i < extra && prompt.size() < 15800; ++i)
        prompt.push_back(static_cast<TextRunnerToken>(2000 + step * 3 + i));
      if (mode == 4)
        meta.cache_prompt = false;
    } else {
      // Fresh cold prompt, half of them >50% of the 16-page cap (9..12 pages).
      const std::size_t len =
          (mode >= 8) ? (9200 + (rng() % 3000)) : (512 + (rng() % 4000));
      prompt =
          LabeledPrompt(static_cast<TextRunnerToken>(100 + (step % 500)), len);
      if (mode == 7)
        meta.cache_prompt = false;
    }
    const std::size_t max_new = 1 + (rng() % 4);
    auto handle = scheduler->Submit(prompt, max_new, 0.0F, {}, false, meta);
    bool cancel_now = (rng() % 7 == 0);
    if (cancel_now)
      handle.Cancel();
    inflight.push_back({std::move(handle), std::move(prompt), cancel_now});
    if ((rng() % 5 == 0) && !inflight.empty())
      inflight[rng() % inflight.size()].handle.Cancel();
    drain_some(3 + (rng() % 4));
  }
  drain_some(0);

  scheduler.reset();
  control->accounts.clear();
  Expect(gufo::mem::StateLedger::Process().ChargedBytes() == 0 &&
             gufo::mem::StateLedger::Process().PromiseCap() == 0,
         "1,000-step property test leaves zero charged bytes");
}

// Two nine-page claims fit in 28 pages, but only one can grow to 16.
// A one-page arrival fits the spare memory while the other decoder is
// paused. It still needs to wait for a free session.
TEST_CASE("TestPausedDecoderRetainsSession") {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 28 * 1024;
  control->shared_full_sessions = 1;
  control->block_prefill_label = 40;
  auto scheduler = MakeScheduler(control, 2);
  auto first = scheduler->Submit(LabeledPrompt(40, 1000), 15000, 0.0F);
  control->WaitForPrefill(40);
  auto second = scheduler->Submit(LabeledPrompt(41, 1000), 15000, 0.0F);
  auto small = scheduler->Submit(LabeledPrompt(42, 8), 8, 0.0F);
  control->ReleasePrefill();

  Expect(small.Wait().tokens.size() == 8,
         "the queued request runs once a session is free");
  for (auto* request : {&first, &second})
    Expect(request->Wait().tokens.size() == 15000,
           "both decoders finish despite pressure");
  const auto after = scheduler->SharedStateSnapshot();
  Expect(after && after->pauses > 0 && after->preemptions == 0,
         "the paused decoder resumes without preemption");
}

// Two requests that each decode to the end of the context need more than
// the shared state: one pauses until the other cannot grow either, then the
// most recently admitted is stopped with memory_pressure and the older one
// finishes.
TEST_CASE("TestSharedStatePausesThenPreempts") {
  constexpr auto kPreemptions = "gufo_request_preemptions_total";
  const auto before = gufo::server::testing::Unsigned(kPreemptions);
  constexpr std::size_t kPage = gufo::mem::kPageBytes;
  auto control = std::make_shared<FakeControl>();
  control->max_context = 32768;  // 32 pages at full context
  control->shared_fixed_bytes = 8 * kPage;
  control->shared_full_sessions = 2;
  auto scheduler = MakeScheduler(control, 4);
  const auto shared = scheduler->SharedStateSnapshot();
  // Two sessions of 40 pages, less four sessions' fixed 8.
  Expect(shared && shared->shared_bytes == 48 * kPage,
         "fixed state of every session comes out of the shared state");
  control->block_prefill_label = 1;
  auto hold = scheduler->Submit({1, 2}, 1, 0.0F);
  control->WaitForPrefill(1);
  auto older = scheduler->Submit(LabeledPrompt(20, 1000), 0, 0.0F);
  auto younger = scheduler->Submit(LabeledPrompt(21, 1000), 0, 0.0F);
  control->ReleasePrefill();
  (void)hold.Wait();
  const auto first = older.Wait();
  Expect(!first.cancelled && first.tokens.size() == 32768 - 1000,
         "the older request decodes to the end of the context");
  bool preempted = false;
  try {
    (void)younger.Wait();
  } catch (const TextGenerationError& error) {
    preempted = error.code() == TextGenerationErrorCode::kMemoryPressure &&
                error.http_status() == 503 && error.retryable();
  }
  Expect(preempted, "the younger request stops retryably with memory_pressure");
  const auto after = scheduler->SharedStateSnapshot();
  Expect(after && after->pauses >= 2 && after->preemptions == 1,
         "both requests paused before one was stopped");
  Expect(gufo::server::testing::Unsigned(kPreemptions) - before == 1,
         "only the stopped request increments the process preemption counter");
  scheduler.reset();
  Expect(gufo::server::testing::Unsigned(kPreemptions) - before == 1,
         "stopping the scheduler preserves the process preemption counter");
}

// As above where rows can leave the device: the most recently admitted request
// parks its state in the RAM cache instead of stopping, the older one runs to
// the end, and the parked one then continues from the same rows. New requests
// wait behind it, and cancelling a parked request drops its rows.
TEST_CASE("TestSharedStateParksInsteadOfPreempting") {
  constexpr std::size_t kPage = gufo::mem::kPageBytes;
  auto control = std::make_shared<FakeControl>();
  control->max_context = 32768;  // 32 pages at full context
  control->shared_fixed_bytes = 8 * kPage;
  control->shared_full_sessions = 2;  // 48 pages shared
  control->shared_state_parks = true;
  auto scheduler = MakeScheduler(control, 4);
  for (const bool cancel : {false, true}) {
    const auto before = scheduler->SharedStateSnapshot();
    const std::size_t saved = control->rows_saved;
    const std::size_t restored = control->rows_restored;
    control->block_prefill_label = 1;
    auto hold = scheduler->Submit({1, 2}, 1, 0.0F);
    control->WaitForPrefill(1);
    const TextRunnerToken label = cancel ? 32 : 30;
    auto older = scheduler->Submit(LabeledPrompt(label, 1000), 0, 0.0F);
    auto younger = scheduler->Submit(LabeledPrompt(label + 1, 1000), 0, 0.0F);
    control->ReleasePrefill();
    (void)hold.Wait();
    while (scheduler->SharedStateSnapshot()->parks == before->parks)
      std::this_thread::yield();
    if (cancel)
      younger.Cancel();
    const auto first = older.Wait();
    Expect(!first.cancelled && first.tokens.size() == 32768 - 1000,
           "the older request decodes to the end of the context");
    const auto second = younger.Wait();
    Expect(second.cancelled == cancel, "the parked request ends as asked");
    if (!cancel)
      Expect(second.tokens == ExpectedTokens(label + 1, 32768 - 1000),
             "the parked request continues where it stopped");
    const auto after = scheduler->SharedStateSnapshot();
    Expect(after->parks == before->parks + 1 && after->preemptions == 0,
           "one request parks and none stops");
    Expect(control->rows_saved == saved + 1 &&
               control->rows_restored == restored + (cancel ? 0 : 1),
           "its rows leave once and come back once");
  }
  scheduler.reset();
  control->accounts.clear();
  Expect(gufo::mem::StateLedger::Process().ChargedBytes() == 0 &&
             gufo::mem::StateLedger::Process().PromiseCap() == 0,
         "parking leaves no charged bytes");
}

// The cache's memory holds the rows of one parked session, not of two. The
// request that cannot park stops, not the parked one, whose end frees no
// session state, and no checkpoint is dropped in vain.
TEST_CASE("TestSharedStateStopsTheRequestThatCannotPark") {
  constexpr std::size_t kPage = gufo::mem::kPageBytes;
  auto control = std::make_shared<FakeControl>();
  control->snapshots = true;
  control->max_context = 32768;  // 32 pages at full context
  control->shared_full_sessions = 1;
  control->shared_capacity_bytes = 48 * kPage;
  control->shared_state_parks = true;
  control->parked_rows = 320;  // 640 KiB of the 1 MiB
  control->cache_backing_bytes = std::size_t{1} << 20;
  control->cache_block_bytes = 256;
  auto pool = std::make_shared<TextRunnerPool>(
      std::make_shared<FakeRunner>(control), 4, std::nullopt,
      gufo::server::TextRunnerRamCacheOptions{.capacity_bytes = 1300000});
  auto scheduler =
      std::make_unique<TextGenerationScheduler>(pool, TextSchedulerPolicy{});
  auto kept = LabeledPrompt(40, 400);
  (void)scheduler->Submit(kept, 1, 0.0F).Wait();
  control->block_prefill_label = 1;
  auto hold = scheduler->Submit({1, 2}, 1, 0.0F);
  control->WaitForPrefill(1);
  auto oldest = scheduler->Submit(LabeledPrompt(41, 1000), 0, 0.0F);
  auto middle = scheduler->Submit(LabeledPrompt(42, 1000), 0, 0.0F);
  auto newest = scheduler->Submit(LabeledPrompt(43, 1000), 0, 0.0F);
  control->ReleasePrefill();
  (void)hold.Wait();
  bool stopped = false;
  try {
    (void)middle.Wait();
  } catch (const TextGenerationError& error) {
    stopped = error.code() == TextGenerationErrorCode::kMemoryPressure;
  }
  Expect(stopped, "the request that cannot park stops");
  kept.push_back(8);
  Expect(pool->CachedPrefixTokens(kept, nullptr) == 400,
         "the checkpoint is still there");
  Expect(oldest.Wait().tokens == ExpectedTokens(41, 32768 - 1000),
         "the oldest request decodes to the end of the context");
  Expect(newest.Wait().tokens == ExpectedTokens(43, 32768 - 1000),
         "the parked request continues where it stopped");
  const auto after = scheduler->SharedStateSnapshot();
  Expect(after && after->parks == 1 && after->preemptions == 1,
         "one request parks and one stops");
}

// A running request takes the state of an idle session even when that one holds
// the start of its own prompt: it has those rows already.
TEST_CASE("TestSharedStateTakesAnIdleTwinsState") {
  auto control = std::make_shared<FakeControl>();
  control->snapshots = true;
  control->max_context = 32768;
  control->shared_full_sessions = 1;
  auto scheduler = MakeScheduler(control, 2);
  control->block_prefill_label = 1;
  auto hold = scheduler->Submit({1, 2}, 1, 0.0F);
  control->WaitForPrefill(1);
  // The same turn in two sessions.
  auto turn = LabeledPrompt(60, 8000);
  auto first = scheduler->Submit(turn, 4, 0.0F);
  auto second = scheduler->Submit(turn, 4, 0.0F);
  control->ReleasePrefill();
  (void)hold.Wait();
  const auto reply = first.Wait().tokens;
  Expect(second.Wait().tokens == reply, "both sessions hold the same turn");
  turn.insert(turn.end(), reply.begin(), reply.end());
  turn.push_back(9);
  auto next = scheduler->Submit(turn, 0, 0.0F);
  Expect(next.Wait().tokens.size() == 32768 - turn.size(),
         "the next turn decodes to the end of the context");
  const auto after = scheduler->SharedStateSnapshot();
  Expect(after && after->pauses == 0 && after->preemptions == 0,
         "without pausing for state an idle session holds");
}

// Two requests that fit together, though not with a whole decode step ahead of
// each, both run to their ends: neither pauses while there is room.
TEST_CASE("TestSharedStateUsesTheLastRoom") {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 32768;  // 32 pages at full context
  control->shared_full_sessions = 1;
  auto scheduler = MakeScheduler(control, 2);
  control->block_prefill_label = 1;
  auto hold = scheduler->Submit({1, 2}, 1, 0.0F);
  control->WaitForPrefill(1);
  // Near 15,400 tokens the longer one holds 17 pages and the other 9: a whole
  // step takes it to 24, half a step to 20, and the other needs 11 to its end.
  auto longer = scheduler->Submit(LabeledPrompt(70, 8200), 0, 0.0F);
  auto shorter = scheduler->Submit(LabeledPrompt(71, 1000), 10000, 0.0F);
  control->ReleasePrefill();
  (void)hold.Wait();
  Expect(shorter.Wait().tokens == ExpectedTokens(71, 10000) &&
             longer.Wait().tokens == ExpectedTokens(70, 32768 - 8200),
         "both requests run to their ends");
  const auto after = scheduler->SharedStateSnapshot();
  Expect(after && after->pauses == 0, "and neither pauses");
}

// Without a number asked for, a server opens as many sessions as fit, up to
// the provider's number.
TEST_CASE("TestAutomaticSessionCount") {
  constexpr std::size_t kPage = gufo::mem::kPageBytes;
  const auto open = [](const std::shared_ptr<FakeControl>& control) {
    TextGenerationScheduler scheduler(
        std::make_shared<TextRunnerPool>(
            std::make_shared<FakeRunner>(control), 4, std::nullopt,
            gufo::server::TextRunnerRamCacheOptions{.enabled = false},
            std::function<std::size_t()>{}, true),
        TextSchedulerPolicy{});
    return scheduler.SessionStates().size();
  };
  auto control = std::make_shared<FakeControl>();
  control->max_context = 16384;             // 16 pages demand-mapped
  control->shared_fixed_bytes = 2 * kPage;  // 18 pages total per session
  control->shared_full_sessions = 1;
  for (const auto& [pages, sessions] :
       {std::pair{72, 4}, {24, 4}, {23, 3}, {20, 2}, {18, 1}}) {
    control->shared_capacity_bytes = pages * kPage;
    Expect(open(control) == static_cast<std::size_t>(sessions),
           "sessions share one full context where their fixed state fits");
  }
  control->shared_capacity_bytes = 17 * kPage;
  bool refused = false;
  try {
    (void)open(control);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  Expect(refused, "a load that cannot hold one session is refused");
  // Without demand-mapped state every session would take its size at load.
  Expect(open(std::make_shared<FakeControl>()) == 1,
         "sessions that reserve everything stay at one");
}

// Issue #2057: two sessions with nonzero fixed state share one full context's
// demand-mapped state when capacity holds both fixed reservations plus one
// full context, while refusing below that threshold without leaking the cap.
TEST_CASE("TestSharedStateTwoSessionsWithFixedState") {
  constexpr std::size_t kPage = gufo::mem::kPageBytes;
  {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 16384;             // 16 pages demand-mapped
    control->shared_fixed_bytes = 2 * kPage;  // 18 pages total per session
    control->shared_full_sessions = 1;
    // 19 pages leaves 15 pages after 2 * 2 fixed: 1 page short of a full
    // context, so admission must refuse and leave PromiseCap cleared.
    control->shared_capacity_bytes = 19 * kPage;
    bool refused = false;
    try {
      (void)MakeScheduler(control, 2);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    Expect(refused, "two sessions short of fixed + one full context refuse");
    Expect(gufo::mem::StateLedger::Process().PromiseCap() == 0 &&
               gufo::mem::StateLedger::Process().ChargedBytes() == 0,
           "refused load leaves process state ledger untouched");
  }

  auto control = std::make_shared<FakeControl>();
  control->max_context = 16384;             // 16 pages demand-mapped
  control->shared_fixed_bytes = 2 * kPage;  // 18 pages total per session
  control->shared_full_sessions = 1;
  // 30 pages sits strictly between 18 + 2 = 20 and 2 * 18 = 36: shares one
  // 16-page demand-mapped context rather than consuming all 26 free pages.
  control->shared_capacity_bytes = 30 * kPage;
  auto scheduler = MakeScheduler(control, 2);
  const auto shared = scheduler->SharedStateSnapshot();
  Expect(shared && shared->shared_bytes == 16 * kPage &&
             shared->max_prompt_tokens == 16383,
         "two sessions with fixed state share one full context");

  control->block_prefill_label = 1;
  auto hold = scheduler->Submit({1, 2}, 1, 0.0F);
  control->WaitForPrefill(1);
  // Two 10-page prompts cannot both fit in the 16-page shared cap at once.
  auto first = scheduler->Submit(LabeledPrompt(50, 10000), 1, 0.0F);
  auto second = scheduler->Submit(LabeledPrompt(51, 10000), 1, 0.0F);
  control->ReleasePrefill();
  for (auto* request : {&hold, &first, &second}) {
    const auto result = request->Wait();
    Expect(!result.cancelled && result.tokens.size() == 1,
           "shared two-session request completes cleanly");
  }
  const auto events = control->Events();
  Expect(EventIndex(events, EventKind::kPrefill, 51) >
             EventIndex(events, EventKind::kAdvance, 50),
         "second over-half-cap prompt waits until the first finishes");
  const auto after = scheduler->SharedStateSnapshot();
  Expect(after && after->waits >= 1 && after->preemptions == 0,
         "shared two-session contention waits without preemption");
  scheduler.reset();
  control->accounts.clear();
  Expect(gufo::mem::StateLedger::Process().ChargedBytes() == 0 &&
             gufo::mem::StateLedger::Process().PromiseCap() == 0,
         "two-session shared-state test leaves process ledger clean");
}

TEST_CASE("TestPromptStateAdmissionBudget") {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 256;
  control->prompt_state_bytes_per_token = 16;
  control->prompt_admission_budget_bytes = 64;
  auto scheduler = MakeScheduler(control, 1);

  auto initial = scheduler->PromptAdmissionBudgetSnapshot();
  Expect(initial && initial->budget_bytes == 64 && initial->used_bytes == 0 &&
             initial->available_bytes == 64,
         "the prompt-state budget is published before any request");

  // Hold one prefill so the admitted request keeps its charge visible.
  control->block_prefill_label = 5;
  auto first = scheduler->Submit({5, 6, 7}, 1, 0.0F);
  control->WaitForPrefill(5);
  auto in_flight = scheduler->PromptAdmissionBudgetSnapshot();
  Expect(in_flight && in_flight->used_bytes == 3 * 16 &&
             in_flight->available_bytes == 64 - 3 * 16,
         "admitted prompt state is charged while prefill runs");

  // Two more tokens need 32 bytes but only 16 remain.
  bool refused = false;
  try {
    (void)scheduler->Submit({8, 9}, 1, 0.0F);
  } catch (const TextGenerationError& error) {
    refused = error.code() == TextGenerationErrorCode::kInsufficientMemory &&
              error.http_status() == 503 && error.required_bytes() == 32 &&
              error.remaining_bytes() == 16;
  }
  Expect(refused, "an unaffordable prompt is refused with stable byte details");

  control->ReleasePrefill();
  (void)first.Wait();
  auto released = scheduler->PromptAdmissionBudgetSnapshot();
  Expect(
      released && released->used_bytes == 0 && released->available_bytes == 64,
      "a terminal request returns its prompt-state charge");

  // The same prompt is admitted once the earlier charge is back.
  const auto second = scheduler->Submit({8, 9}, 1, 0.0F).Wait();
  Expect(!second.cancelled, "a prompt that fits after release completes");
}

TEST_CASE("TestPromptAdmissionTracksLiveHeadroom") {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 256;
  control->prompt_state_bytes_per_token = 16;
  control->prompt_admission_budget_bytes = 128;
  std::size_t headroom = 128;
  std::function<void()> during_sample;
  control->prompt_admission_available_bytes = [&] {
    const auto sampled = headroom;
    if (during_sample)
      during_sample();
    return sampled;
  };
  auto scheduler = MakeScheduler(control, 1);
  const auto expect_refusal = [&](std::size_t remaining) {
    bool refused = false;
    try {
      (void)scheduler->Submit({8, 9}, 1, 0.0F);
    } catch (const TextGenerationError& error) {
      refused = error.code() == TextGenerationErrorCode::kInsufficientMemory &&
                error.required_bytes() == 32 &&
                error.remaining_bytes() == remaining;
    }
    Expect(refused, "live headroom bounds admission with stable byte details");
  };

  // Cache/session allocations after the initial claim must reduce headroom.
  headroom = 16;
  expect_refusal(16);
  Expect(scheduler->PromptAdmissionBudgetSnapshot()->used_bytes == 0,
         "a live-memory refusal does not reserve bytes");
  headroom = 128;
  control->block_advance_label = 5;
  auto first = scheduler->Submit({5, 6, 7}, 1, 0.0F);
  control->WaitForAdvance(5);
  headroom = 64;
  expect_refusal(16);  // 64 live bytes minus 48 outstanding bytes.

  // Terminal release during a sample must not make already committed pages
  // available again. The host sample can precede those final writes.
  during_sample = [&] {
    control->ReleaseAdvance();
    (void)first.Wait();
    headroom = 16;
  };
  expect_refusal(16);
  during_sample = {};
  Expect(scheduler->PromptAdmissionBudgetSnapshot()->available_bytes == 16,
         "retained session pages remain reflected after terminal release");
  expect_refusal(16);

  headroom = 128;
  Expect(!scheduler->Submit({8, 9}, 1, 0.0F).Wait().cancelled,
         "new headroom permits readmission");
}

TEST_CASE("TestPromptAdmissionRollsBackFailedEnqueue") {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 256;
  control->prompt_state_bytes_per_token = 16;
  control->prompt_admission_budget_bytes = 32;
  bool fail_enqueue = true;
  control->prompt_admission_available_bytes = [&] {
    fail_prompt_enqueue_allocation = std::exchange(fail_enqueue, false);
    return 32;
  };
  auto scheduler = MakeScheduler(control, 1);
  bool failed = false;
  try {
    (void)scheduler->Submit({8, 9}, 1, 0.0F);
  } catch (const std::bad_alloc&) {
    failed = true;
  }
  Expect(failed && !fail_prompt_enqueue_allocation,
         "the allocation after reservation fails deterministically");
  const auto budget = scheduler->PromptAdmissionBudgetSnapshot();
  Expect(budget && budget->used_bytes == 0 && budget->available_bytes == 32,
         "failed new-client creation rolls back its prompt reservation");
  Expect(!scheduler->Submit({8, 9}, 1, 0.0F).Wait().cancelled,
         "a failed enqueue does not poison the remaining prompt budget");
}
