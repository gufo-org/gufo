#include "tests/serving/text/text_generation_scheduler_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("TestOrdinaryAdapterRound") {
  // Odd rows use A, even rows use B. Survivors remain runnable in turn order.
  std::deque<int> rows{1, 2, 3, 4, 5, 6};
  std::size_t remaining = 0;
  auto take = [&](auto eligible) {
    std::vector<int> batch;
    gufo::server::detail::TakeCompatibleDecoders(
        rows, remaining, rows.size(), batch, eligible,
        [](int a, int b) { return a % 2 == b % 2; },
        [](std::size_t) { return std::size_t{2}; });
    rows.insert(rows.end(), batch.begin(), batch.end());
    return batch;
  };
  auto any = [](int) { return true; };
  std::vector<int> turns;
  while (turns.size() < 6) {
    auto batch = take(any);
    turns.insert(turns.end(), batch.begin(), batch.end());
  }
  Expect(turns == std::vector<int>{1, 3, 2, 4, 5, 6},
         "six distinct turns before any repeat");
  rows = {1, 2, 3, 4, 5, 6};
  remaining = 0;
  Expect(take([](int r) { return r == 2 || r == 6; }) == std::vector<int>{2, 6},
         "ordinary due-only group skips non-due peers");
  rows.push_back(7);
  Expect(take([](int r) { return r == 7; }) == std::vector<int>{7} &&
             remaining == 4,
         "new due arrival does not consume an outstanding turn");
  gufo::server::detail::RetireStoppedDecoders(
      rows, remaining, rows.size(), [](int r) { return r == 3 || r == 6; });
  Expect(take(any) == std::vector<int>{1, 5} &&
             take(any) == std::vector<int>{4} && remaining == 0,
         "cancellation on either side preserves the round");
}

TEST_CASE("TestOrdinaryAdapterTurnsOnRunner") {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  control->supports_batched_advance = true;
  control->max_batch_width = 2;
  control->block_prefill_label = 1;
  auto runner = std::make_shared<AdapterRunner>(control);
  server::TextLoraRegistry registry(*runner, {{{"a", 1}, {"b", 0}}, false});
  TextGenerationScheduler scheduler(
      std::make_shared<TextRunnerPool>(runner, 6));
  std::vector<TextGenerationScheduler::Request> requests;
  for (TextRunnerToken label = 1; label <= 6; ++label) {
    TextRequestMetadata metadata{};
    const ext::TextLoraScale scale{(label - 1) % 2, 1};
    metadata.lora = registry.Admit(std::span(&scale, 1));
    requests.push_back(
        scheduler.Submit({label}, 40, 0.f, {}, false, std::move(metadata)));
    if (label == 1)
      control->WaitForPrefill(label);
  }
  control->ReleasePrefill();
  for (auto& r : requests)
    Expect(r.Wait().completion_tokens == 40, "all six decoders complete");

  // After the arrival round settles, only ordinary decode remains. Every
  // six-turn window contains all six live rows until one finishes.
  std::set<TextRunnerToken> started;
  std::vector<TextRunnerToken> turns;
  for (const auto& event : control->Events()) {
    if (event.kind != EventKind::kAdvance)
      continue;
    if (started.size() == 6)
      turns.push_back(event.label);
    started.insert(event.label);
    if (event.index == 39)
      break;
  }
  Expect(turns.size() >= 18, "six survivors run for several ordinary rounds");
  for (std::size_t i = 6; i + 6 <= turns.size(); ++i)
    Expect(std::set<TextRunnerToken>(turns.begin() + i, turns.begin() + i + 6)
                   .size() == 6,
           "each ordinary round steps six distinct live rows");
}

// Steering vectors register beside LoRA files in one ID sequence; their
// terms carry the scale alone and get their own cache identity.
TEST_CASE("TestSteeringSharesLoraSelection") {
  using namespace gufo;
  using Kind = ext::TextAdapterKind;
  auto control = std::make_shared<FakeControl>();
  auto runner = std::make_shared<AdapterRunner>(control);
  server::TextLoraRegistry registry(
      *runner, {{{"a", 1}, {"s", 2, Kind::kSteeringAblation}}, false});
  const auto list = registry.List();
  Expect(list.size() == 2 && list[0].kind == Kind::kLora &&
             list[1].kind == Kind::kSteeringAblation && list[1].scale == 2,
         "steering entries list in argument order with their kind");
  const ext::TextLoraScale steer{1, 0.5F}, lora{0, 0.5F};
  const auto steered = registry.Admit(std::span(&steer, 1));
  const auto adapted = registry.Admit(std::span(&lora, 1));
  Expect(steered && steered->terms && steered->terms->size() == 1 &&
             steered->terms->front().multipliers.empty() &&
             steered->terms->front().scale == 0.5F,
         "a steering term carries its scale and no multipliers");
  Expect(steered->identity != adapted->identity,
         "steering and LoRA selections own distinct cache identities");
  const auto check = [](const server::LoraSnapshot& selection,
                        std::string_view cache, std::string_view snapshot) {
    crypto::Sha256Hasher hash;
    hash.Update(
        {reinterpret_cast<const std::uint8_t*>(cache.data()), cache.size()});
    hash.Update(std::array<std::uint8_t, 8>{});
    hash.Update(selection->identity);
    const server::RequestLora request(selection, nullptr);
    Expect(std::ranges::equal(request.Selection(), hash.Finish()) &&
               hip::PlanTags(*selection->terms).snapshot == snapshot,
           "only selections with pairs use the factor numerics");
    return request.Selection();
  };
  check(steered, "gufo-text-lora-fp32-v1", "");
  constexpr auto cache = "gufo-text-lora-f16-v1";
  constexpr auto snapshot = "gufo-device-lora-f16-v1";
  check(adapted, cache, snapshot);
  const auto mixed = [&](float pair_scale, float steer_scale) {
    const ext::TextLoraScale scales[] = {{0, pair_scale}, {1, steer_scale}};
    return check(registry.Admit(scales), cache, snapshot);
  };
  const auto both = mixed(1, 1);
  Expect(both != mixed(0.5F, 1) && both != mixed(1, 0.5F),
         "the mixed cache identity tracks both coefficients");
  const ext::TextLoraScale off{1, 0};
  Expect(!registry.Admit(std::span(&off, 1))->terms,
         "a zero steering scale selects stock");
  TextGenerationScheduler scheduler(
      std::make_shared<TextRunnerPool>(runner, 2));
  TextRequestMetadata metadata{};
  metadata.lora = steered;
  Expect(scheduler.Submit({1}, 4, 0.f, {}, false, std::move(metadata))
                 .Wait()
                 .completion_tokens == 4,
         "a steered request completes");
  // The fake accepts these paths; only the registry's own checks refuse them.
  for (const char* path : {"wrong-kind", "with-ranks"}) {
    std::string error;
    try {
      server::TextLoraRegistry wrong(
          *runner, {{{path, 1, Kind::kSteeringAddition}}, false});
    } catch (const std::invalid_argument& e) {
      error = e.what();
    }
    Expect(
        error.find("invalid steering vector registration") != std::string::npos,
        "a steering registration of another kind or with ranks is "
        "rejected");
  }
}

// Each registered adapter logs one line naming what the server loaded; a
// server without adapters logs none.
TEST_CASE("TestRegistrationLog") {
  using namespace gufo;
  using Kind = ext::TextAdapterKind;
  auto control = std::make_shared<FakeControl>();
  auto runner = std::make_shared<AdapterRunner>(control);
  // Registration lines, plus whether the registry refused the options.
  bool refused = false;
  const auto logged = [&](const ext::TextLoraOptions& options) {
    std::ostringstream captured;
    auto* previous = std::clog.rdbuf(captured.rdbuf());
    refused = false;
    try {
      server::TextLoraRegistry registry(*runner, options);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    std::clog.rdbuf(previous);
    std::vector<std::string> lines;
    std::istringstream stream(captured.str());
    for (std::string line; std::getline(stream, line);)
      if (line.find("event=adapter_registered") != std::string::npos)
        lines.push_back(line.substr(line.find("[lora] ")));
    return lines;
  };
  Expect(logged({}).empty(), "a server without adapters logs none");
  const auto lines = logged({{{"a", 1},
                              {"b", 0.5F},
                              {"s", 2, Kind::kSteeringAblation},
                              {"s", 1, Kind::kSteeringAddition}},
                             false});
  const std::string a(64, 'a'), b(64, 'b'), c(64, 'c');
  Expect(lines.size() == 4 &&
             lines[0] ==
                 "[lora] event=adapter_registered id=0 path=a "
                 "kind=lora fingerprint=" +
                     a + " ranks=2-16 alpha=4 scale=1 task=a" &&
             lines[1] ==
                 "[lora] event=adapter_registered id=1 path=b "
                 "kind=lora fingerprint=" +
                     b + " ranks=2-16 alpha=4 scale=0.5 task=b" &&
             lines[2] ==
                 "[lora] event=adapter_registered id=2 path=s "
                 "kind=steering steering=ablation fingerprint=" +
                     c + " ranks= alpha=0 scale=2 task=" &&
             lines[3] ==
                 "[lora] event=adapter_registered id=3 path=s "
                 "kind=steering steering=addition fingerprint=" +
                     c + " ranks= alpha=0 scale=1 task=",
         "each adapter logs its id, path, kind, fingerprint, ranks, alpha, "
         "initial scale and task");
  Expect(
      logged({{{"a", 1}, {"b", std::numeric_limits<float>::infinity()}}, false})
              .empty() &&
          refused,
      "a refused initial scale logs no adapter as registered");
  const auto unapplied = logged({{{"a", 1}}, true});
  Expect(unapplied.size() == 1 &&
             unapplied[0].find(" scale=0 task=a") != std::string::npos,
         "--lora-init-without-apply logs the initial scale of zero");
}

// A caller without an adapter snapshot runs stock on a slot an adapted
// request used before.
TEST_CASE("TestRequestWithoutSnapshotClearsSelection") {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  auto runner = std::make_shared<AdapterRunner>(control);
  server::TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
  TextGenerationScheduler scheduler(
      std::make_shared<TextRunnerPool>(runner, 1));
  TextRequestMetadata adapted{};
  adapted.lora = registry.Admit({});
  Expect(scheduler.Submit({1}, 1, 0.f, {}, false, std::move(adapted))
                 .Wait()
                 .tokens == std::vector<TextRunnerToken>{120},
         "the adapted request samples 120");
  Expect(scheduler.Submit({2}, 1, 0.f).Wait().tokens == ExpectedTokens(2, 1),
         "a request without a snapshot runs stock");
}

// A chat whose prompt preparation fails at start prepares again when waited,
// with the selection admitted at its start.
TEST_CASE("TestDeferredChatKeepsItsSelection") {
  using namespace gufo;
  for (const bool inherit : {true, false}) {
    auto control = std::make_shared<FakeControl>();
    auto runner = std::make_shared<AdapterRunner>(control);
    auto backend = std::make_shared<server::InferenceBackend>();
    std::string error;
    Expect(backend->load(runner, &error, 1, {}, {}, {}, {{{"a", 1}}, false}),
           error);
    ChatRequest chat;
    chat.messages.emplace_back(ext::ChatRole::kUser, std::string("x"));
    if (!inherit)
      chat.lora = {{0, 1}};
    runner->render_failures = 1;
    sampling::SamplingConfig greedy;
    greedy.temperature = 0;
    auto generation = backend->start_chat(chat, 1, greedy);
    const ext::TextLoraScale half{0, 0.5F};
    backend->replace_lora(std::span(&half, 1));
    // The request owns what it needs once the backend is released.
    backend.reset();
    Expect(generation->Wait().tokens == std::vector<tokenization::TokenId>{120},
           "a deferred chat keeps the selection admitted at its start");
  }
}

// The response parsers learn from the request whether the runner's grammar
// holds tool arguments to their types.
TEST_CASE("TestRequestReportsEnforcedToolArguments") {
  using namespace gufo;
  struct Runner final : FakeRunner {
    using FakeRunner::FakeRunner;
    bool EnforcesToolArguments(const ext::ChatRequest& request) const override {
      return request.messages.size() == 1;
    }
    std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
        const ChatRequest&) const override {
      return std::vector<TextRunnerToken>{1};
    }
  };
  for (const bool enforced : {false, true}) {
    server::InferenceBackend backend;
    std::string error;
    Expect(
        backend.load(std::make_shared<Runner>(std::make_shared<FakeControl>()),
                     &error),
        error);
    ChatRequest chat;
    chat.messages.emplace_back(ext::ChatRole::kUser, std::string("x"));
    if (!enforced)
      chat.messages.push_back(chat.messages.front());
    const auto generation = backend.start_chat(chat, 1, {});
    Expect(generation->EnforcesToolArguments() == enforced,
           "the runner answers for the request");
    (void)generation->Wait();
  }
}

// The registry accepts the largest rank the device kernels take and refuses
// one above it.
TEST_CASE("TestLoraRankBound") {
  auto runner =
      std::make_shared<AdapterRunner>(std::make_shared<FakeControl>());
  gufo::server::TextLoraRegistry registry(*runner, {{{"max", 1}}, false});
  bool refused = false;
  try {
    gufo::server::TextLoraRegistry over(*runner, {{{"over", 1}}, false});
  } catch (const std::invalid_argument& e) {
    refused =
        std::string_view(e.what()) == "over: invalid text LoRA registration";
  }
  Expect(refused, "a registration above the largest rank was accepted");
}

TEST_CASE("TestStockSchedulerWithIdleRegistration") {
  auto run = [](bool registered) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = true;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    auto runner = std::make_shared<AdapterRunner>(control);
    gufo::ext::TextLoraOptions options;
    if (registered)
      options.files.push_back({"a", 0});
    gufo::server::TextLoraRegistry registry(*runner, options);
    TextGenerationScheduler scheduler(
        std::make_shared<TextRunnerPool>(runner, 3));
    std::array<unsigned, 3> polls{};
    auto submit = [&](TextRunnerToken label) {
      TextRequestMetadata metadata{};
      metadata.lora = registry.Admit({});
      return scheduler.Submit(
          {label}, 8, 0.f,
          [&, label] {
            ++polls[label - 1];
            return false;
          },
          false, std::move(metadata));
    };
    auto first = submit(1);
    control->WaitForPrefill(1);
    auto second = submit(2);
    auto third = submit(3);
    control->ReleasePrefill();
    for (auto* r : {&first, &second, &third})
      Expect(r->Wait().completion_tokens == 8, "stock traffic completes");
    auto batches = control->AdvanceBatches();
    auto preparations = control->batch_preparations.load();
    Expect(!batches.empty() && preparations && polls[0],
           "stock workload exercises all observations");
    // How often the first request polls while its prefill is held depends on
    // timing; the requests admitted behind it poll deterministically.
    return std::tuple{std::move(batches), polls[1], polls[2], preparations};
  };
  Expect(run(false) == run(true),
         "idle registrations preserve batches, cancellation polls and "
         "speculative preparation");
}

// Only this runner opts in. AdapterRunner still rejects mixed batches.
class MixedAdapterRunner final : public AdapterRunner {
public:
  using AdapterRunner::AdapterRunner;
  gufo::ext::TextLoraRegistration Register(const std::string& path) override {
    auto reg = AdapterRunner::Register(path);
    reg.mixed_decode = true;
    return reg;
  }
  // The host must ignore the opt-in on a steering vector.
  gufo::ext::TextLoraRegistration RegisterSteering(
      const std::string& path, gufo::ext::TextAdapterKind kind) override {
    auto reg = AdapterRunner::RegisterSteering(path, kind);
    reg.mixed_decode = true;
    return reg;
  }
  void AdvanceBatch(std::span<const TextRunnerAdvance> rows) const override {
    FakeRunner::AdvanceBatch(rows);
  }
};

// An arrival parks behind a prefilling leader only when both run the same
// adapter selection: a stock arrival whose provider inputs carry the adapted
// leader's input bytes prefills without waiting. Sharing decode passes across
// selections does not change that.
TEST_CASE("TestSharedPrefixWaitKeepsSelectionsApart") {
  auto run = [](bool mixed, bool same_selection) {
    auto control = SharedPrefixControl(true);
    control->block_prefill_label = 1;
    control->accepts_prompt_context = true;
    const auto runner = mixed ? std::make_shared<MixedAdapterRunner>(control)
                              : std::make_shared<AdapterRunner>(control);
    gufo::ext::TextLoraOptions options;
    options.files.push_back({"a", 1});
    gufo::server::TextLoraRegistry registry(*runner, options);
    TextGenerationScheduler scheduler(
        std::make_shared<TextRunnerPool>(runner, 4));
    const auto prompt = SharedPrompt(1200, 7000, 100);
    TextRequestMetadata leader_metadata{};
    leader_metadata.lora = registry.Admit({});
    const auto leader_inputs =
        gufo::server::RequestLora(leader_metadata.lora, nullptr);
    auto leader =
        scheduler.Submit(prompt, 2, 0.f, {}, false, std::move(leader_metadata));
    control->WaitForPrefill(1);
    TextRequestMetadata follower_metadata{};
    if (same_selection) {
      follower_metadata.lora = registry.Admit({});
    } else {
      struct TextContext final : gufo::ext::TextPromptContext {
        bool TokenizationIndependent() const override { return true; }
      };
      auto context = std::make_shared<TextContext>();
      context->cache_identity = leader_inputs.Inputs(nullptr)->cache_identity;
      follower_metadata.prompt_context = std::move(context);
      // Explicit stock joins the leader's decode group.
      if (mixed) {
        const gufo::ext::TextLoraScale off{0, 0};
        follower_metadata.lora = registry.Admit(std::span(&off, 1));
      }
    }
    auto follower = scheduler.Submit(prompt, 2, 0.f, {}, false,
                                     std::move(follower_metadata));
    control->ReleasePrefill();
    Expect(leader.Wait().prefill_tokens == 1300, "the leader prefills");
    return follower.Wait();
  };
  for (const bool mixed : {false, true}) {
    const auto same = run(mixed, true);
    Expect(same.cached_prompt_tokens == 1299 && same.prefill_tokens == 1 &&
               same.shared_prefix_wait_ms > 0.0,
           "a same-selection arrival restores the leader's checkpoint");
    const auto stock = run(mixed, false);
    Expect(stock.cached_prompt_tokens == 0 && stock.prefill_tokens == 1300 &&
               stock.shared_prefix_wait_ms == 0.0,
           "a stock arrival does not wait for an adapted leader");
  }
}

TEST_CASE("Mixed decode groups leave selection identity exact") {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  MixedAdapterRunner runner(control);
  const ext::TextLoraScale off{0, 0}, other{1, 1}, half{0, .5F};
  for (bool multiple : {false, true}) {
    ext::TextLoraOptions files{{{"a", 1}}, false};
    if (multiple)
      files.files.push_back({"b", 0});
    server::TextLoraRegistry registry(runner, files);
    const auto request = [&](const ext::TextLoraScale& scale) {
      return server::RequestLora(registry.Admit(std::span(&scale, 1)), nullptr);
    };
    const server::RequestLora a(registry.Admit({}), nullptr);
    const auto stock = request(off), reduced = request(half);
    CHECK_FALSE(stock.active());
    CHECK_FALSE(stock.Compatible(a));
    CHECK_FALSE(a.Compatible(reduced));
    CHECK(a.Selection() != reduced.Selection());
    CHECK(a.Selection() != stock.Selection());
    CHECK(a.DecodeCompatible(stock) == !multiple);
    CHECK(stock.DecodeCompatible(reduced) == !multiple);
    CHECK(reduced.DecodeCompatible(a) == !multiple);
    CHECK_FALSE(a.DecodeCompatible({}));
    CHECK_FALSE(server::RequestLora({}, nullptr).DecodeCompatible(a));
    if (multiple) {
      CHECK_FALSE(stock.DecodeCompatible(request(other)));
      CHECK_FALSE(a.DecodeCompatible(request(other)));
    }
  }
  server::TextLoraRegistry steering(
      runner, {{{"s", 1, ext::TextAdapterKind::kSteeringAblation}}, false});
  CHECK_FALSE(server::RequestLora(steering.Admit({}), nullptr)
                  .DecodeCompatible(server::RequestLora(
                      steering.Admit(std::span(&off, 1)), nullptr)));
  AdapterRunner strict(control);
  server::TextLoraRegistry registry(strict, {{{"a", 1}}, false});
  CHECK_FALSE(server::RequestLora(registry.Admit({}), nullptr)
                  .DecodeCompatible(server::RequestLora(
                      registry.Admit(std::span(&off, 1)), nullptr)));
}

TEST_CASE("Mixed peers prepare without holding the first decode") {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  auto runner = std::make_shared<MixedAdapterRunner>(control);
  server::TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
  TextGenerationScheduler scheduler(
      std::make_shared<TextRunnerPool>(runner, 2));
  auto submit = [&](TextRunnerToken label) {
    TextRequestMetadata meta{};
    meta.lora = registry.Admit({});
    return scheduler.Submit({label}, 12, 0.f, {}, false, std::move(meta));
  };
  auto first = submit(1);
  control->WaitForPrefill(1);
  registry.Replace({});
  auto second = submit(2);
  const ext::TextLoraScale half{0, .5F};
  registry.Replace(std::span(&half, 1));
  control->ReleasePrefill();
  const auto a = first.Wait(), b = second.Wait();
  REQUIRE(a.tokens.size() == 12);
  REQUIRE(b.tokens.size() == 12);
  CHECK(a.tokens.front() == 120);
  CHECK(b.tokens.front() == 200);
  CHECK(control->batch_preparations.load() > 0);
  const auto events = control->Events();
  CHECK(EventIndex(events, EventKind::kAdvance, 1) <
        EventIndex(events, EventKind::kPrefill, 2));
  CHECK(std::ranges::any_of(control->AdvanceBatches(), [](const auto& batch) {
    return batch.size() == 2;
  }));
}

TEST_CASE("Image rows prepare and decode only with their exact selection") {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  control->accepts_prompt_context = true;
  control->multi_token_decode = true;
  control->supports_batched_advance = true;
  control->max_batch_width = 3;
  control->block_prefill_label = 1;
  auto runner = std::make_shared<MixedAdapterRunner>(control);
  server::TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
  TextGenerationScheduler scheduler(
      std::make_shared<TextRunnerPool>(runner, 3));
  auto submit = [&](TextRunnerToken label, float value, bool image) {
    TextRequestMetadata meta{};
    const ext::TextLoraScale scale{0, value};
    meta.lora = registry.Admit(std::span(&scale, 1));
    if (image) {
      auto input = std::make_shared<ext::TextPromptContext>();
      input->cache_prefixes = {{1, {}}};
      input->cache_identity = {42};
      meta.prompt_context = std::move(input);
    }
    return scheduler.Submit({label, 10, 11}, 12, 0.f, {}, false,
                            std::move(meta));
  };
  auto text = submit(1, 1, false);
  control->WaitForPrefill(1);
  auto image = submit(2, 0, true);
  auto peer = submit(3, 1, true);
  control->ReleasePrefill();
  for (auto* row : {&text, &image, &peer})
    REQUIRE(row->Wait().completion_tokens == 12);
  CHECK(control->batch_preparations.load() == 0);
  CHECK(control->AdvanceBatches().empty());
}

TEST_CASE("Image and text rows of one adapted selection share a pass") {
  using namespace gufo;
  // A context without token positions, such as a request's tools, counts as
  // text.
  struct TextContext final : ext::TextPromptContext {
    bool TokenizationIndependent() const override { return true; }
  };
  struct Peer {
    float scale;
    bool image, shares;
  };
  for (const auto [scale, image, shares] :
       {Peer{1, true, true}, Peer{.5F, true, false}, Peer{.5F, false, true}}) {
    CAPTURE(scale);
    CAPTURE(image);
    auto control = std::make_shared<FakeControl>();
    control->accepts_prompt_context = true;
    control->multi_token_decode = true;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    auto runner = std::make_shared<MixedAdapterRunner>(control);
    server::TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    TextGenerationScheduler scheduler(
        std::make_shared<TextRunnerPool>(runner, 2));
    auto submit = [&](TextRunnerToken label, float value,
                      std::shared_ptr<ext::TextPromptContext> input) {
      TextRequestMetadata meta{};
      const ext::TextLoraScale scale{0, value};
      meta.lora = registry.Admit(std::span(&scale, 1));
      meta.prompt_context = std::move(input);
      return scheduler.Submit({label, 10, 11}, 12, 0.f, {}, false,
                              std::move(meta));
    };
    auto text = submit(1, 1, nullptr);
    control->WaitForPrefill(1);
    std::shared_ptr<ext::TextPromptContext> input;
    if (image) {
      input = std::make_shared<ext::TextPromptContext>();
      input->cache_prefixes = {{1, {}}};
      input->cache_identity = {42};
    } else {
      input = std::make_shared<TextContext>();
    }
    auto peer = submit(2, scale, std::move(input));
    control->ReleasePrefill();
    for (auto* row : {&text, &peer})
      REQUIRE(row->Wait().completion_tokens == 12);
    CHECK((control->batch_preparations.load() > 0) == shares);
    CHECK(control->AdvanceBatches().empty() != shares);
  }
}

TEST_CASE("Yielded mixed decode retains the parked selection") {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  control->unit_tokens = 2;
  control->scheduling = ext::TextSchedulingProfile{
      .pass_tokens = 8, .max_layer_groups = 3, .max_yield_decode_width = 2};
  control->supports_batched_advance = true;
  control->max_batch_width = 2;
  control->block_advance_label = 1;
  auto runner = std::make_shared<MixedAdapterRunner>(control);
  server::TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
  TextGenerationScheduler scheduler(std::make_shared<TextRunnerPool>(runner, 4),
                                    {.prefill_unit_tokens = 2});
  auto submit = [&](std::vector<TextRunnerToken> prompt, float value) {
    TextRequestMetadata meta{};
    const ext::TextLoraScale scale{0, value};
    meta.lora = registry.Admit(std::span(&scale, 1));
    return scheduler.Submit(std::move(prompt), 30, 0.f, {}, false,
                            std::move(meta));
  };
  auto first = submit({1}, 0);
  control->WaitForAdvance(1);
  auto second = submit({2}, -.5F);
  auto third = submit({3}, 1);
  std::vector<std::size_t> before;
  control->before_yield = [&] {
    before.push_back(control->AdvanceBatches().size());
    third.Cancel();
  };
  auto parked = submit({4, 10, 11, 12, 13, 14, 15}, .5F);
  control->ReleaseAdvance();
  const auto p = parked.Wait(), a = first.Wait(), b = second.Wait();
  CHECK(third.Wait().cancelled);
  REQUIRE(p.tokens.size() == 30);
  REQUIRE(a.tokens.size() == 30);
  REQUIRE(b.tokens.size() == 30);
  CHECK(p.tokens.front() == 410);
  CHECK(a.tokens.back() == 129);
  CHECK(b.tokens.back() == 219);
  const auto batches = control->AdvanceBatches();
  REQUIRE(before.size() == 2);
  for (const auto i : before) {
    REQUIRE(i < batches.size());
    CHECK(batches[i].size() == 2);
    CHECK(std::ranges::is_permutation(batches[i],
                                      std::array<TextRunnerToken, 2>{1, 2}));
  }
}

TEST_CASE("TestIncompatibleFormationDoesNotDelayDecoder") {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  auto runner = std::make_shared<AdapterRunner>(control);
  server::TextLoraRegistry registry(*runner, {{{"a", 1}, {"b", 0}}, false});
  TextGenerationScheduler scheduler(
      std::make_shared<TextRunnerPool>(runner, 3));
  auto submit = [&](TextRunnerToken label, std::size_t id) {
    const ext::TextLoraScale scale{id, 1};
    TextRequestMetadata metadata{};
    metadata.lora = registry.Admit(std::span(&scale, 1));
    return scheduler.Submit({label}, 5, 0.f, {}, false, std::move(metadata));
  };
  auto b = submit(1, 1);
  control->WaitForPrefill(1);
  auto a1 = submit(2, 0);
  auto a2 = submit(3, 0);
  control->ReleasePrefill();
  for (auto* r : {&b, &a1, &a2})
    Expect(r->Wait().completion_tokens == 5, "competing requests complete");
  const auto events = control->Events();
  Expect(control->batch_preparations.load() &&
             EventIndex(events, EventKind::kAdvance, 1) <
                 EventIndex(events, EventKind::kPrefill, 2),
         "compatible prefills can prepare without delaying an incompatible due "
         "row");
}

TEST_CASE("TestIncompatibleSingletonsKeepSpeculation") {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->batched_multi_token_decode = true;
  control->supports_batched_advance = true;
  control->block_advance_label = 1;
  auto runner = std::make_shared<AdapterRunner>(control);
  server::TextLoraRegistry registry(*runner, {{{"a", 1}, {"b", 0}}, false});
  auto pool = std::make_shared<TextRunnerPool>(runner, 2);
  TextGenerationScheduler scheduler(pool, {});
  TextRequestMetadata a{}, b{};
  a.lora = registry.Admit({});
  const ext::TextLoraScale scale{1, 1};
  b.lora = registry.Admit(std::span(&scale, 1));
  auto first = scheduler.Submit({1}, 12, 0.f, {}, false, std::move(a));
  control->WaitForAdvance(1);
  auto second = scheduler.Submit({2}, 12, 0.f, {}, false, std::move(b));
  control->ReleaseAdvance();
  Expect(first.Wait().draft_rounds > 0 && second.Wait().draft_rounds > 0 &&
             control->batch_preparations.load() == 0,
         "incompatible singletons retain their serial speculative plan");
}

TEST_CASE("TestAdapterYieldRound") {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  control->unit_tokens = 2;
  control->scheduling = ext::TextSchedulingProfile{
      .pass_tokens = 8, .max_layer_groups = 3, .max_yield_decode_width = 2};
  control->supports_batched_advance = true;
  control->block_advance_label = 1;
  auto runner = std::make_shared<AdapterRunner>(control);
  server::TextLoraRegistry registry(*runner, {{{"a", 1}, {"b", 0}}, false});
  const ext::TextLoraScale shuffled[] = {{1, -0.5f}, {0, 2.f}};
  auto selected = registry.Admit(shuffled);
  Expect(selected->scales.front().id == 0 &&
             selected->terms->front().multipliers ==
                 std::vector<float>{4, 2, 0.5f} &&
             selected->terms->back().multipliers ==
                 std::vector<float>{-1, -0.5f, -0.125f},
         "ordered per-rank multipliers");
  auto pool = std::make_shared<TextRunnerPool>(runner, 6);
  TextGenerationScheduler scheduler(pool, {.prefill_unit_tokens = 2});
  auto submit = [&](TextRunnerToken label, bool b) {
    TextRequestMetadata meta{};
    const ext::TextLoraScale scale{b ? 1u : 0u, 1};
    meta.lora = registry.Admit(std::span(&scale, 1));
    return scheduler.Submit({label}, 30, 0.f, {}, false, std::move(meta));
  };
  auto first = submit(1, false);
  control->WaitForAdvance(1);
  auto second = submit(2, true);
  auto third = submit(3, false);
  auto fourth = submit(4, true);
  auto fifth = submit(5, false);
  TextRequestMetadata meta{};
  meta.lora = registry.Admit({});
  control->before_yield = [&] { fourth.Cancel(); };
  auto prompt = scheduler.Submit({6, 10, 11, 12, 13, 14, 15}, 2, 0.f, {}, false,
                                 std::move(meta));
  control->ReleaseAdvance();
  Expect(prompt.Wait().tokens.front() == 620,
         "prefill selection survives yielded decode");
  for (auto* request : {&first, &second, &third, &fifth})
    Expect(!request->Wait().cancelled, "eligible decoder completes");
  Expect(fourth.Wait().cancelled, "cancelled unserved row retires");
  auto rounds = AdvancesPerYield(control->Events(), 6);
  Expect(rounds.size() == 2, "two yield rounds");
  for (auto turn : rounds) {
    Expect(turn.size() == 4, "four surviving turns per round");
    std::ranges::sort(turn);
    Expect(turn == std::vector<TextRunnerToken>{1, 2, 3, 5},
           "each surviving decoder advances exactly once");
  }
}

// Grouped batch formation tests the prompt the policy prefills next, not the
// queue front: on a multi-token runner, a short prompt of the due decoder's
// selection prefills before that decoder's first step, ahead of an older long
// prompt of another one, and joins its first batch.
TEST_CASE("TestGroupedBatchFormsAroundNextPrefill") {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  control->unit_tokens = 2;
  control->multi_token_decode = true;
  control->supports_batched_advance = true;
  control->max_batch_width = 2;
  control->block_prefill_label = 1;
  auto runner = std::make_shared<AdapterRunner>(control);
  server::TextLoraRegistry registry(*runner, {{{"a", 1}, {"b", 0}}, false});
  TextGenerationScheduler scheduler(std::make_shared<TextRunnerPool>(runner, 3),
                                    {.prefill_unit_tokens = 2});
  auto submit = [&](std::vector<TextRunnerToken> prompt, bool b) {
    TextRequestMetadata meta{};
    const ext::TextLoraScale scale{b ? 1u : 0u, 1};
    meta.lora = registry.Admit(std::span(&scale, 1));
    return scheduler.Submit(std::move(prompt), 2, 0.f, {}, false,
                            std::move(meta));
  };
  auto decoder = submit({1}, false);
  control->WaitForPrefill(1);
  auto other = submit({2, 10, 11, 12, 13, 14, 15}, true);
  auto joiner = submit({3}, false);
  control->ReleasePrefill();
  for (auto* request : {&decoder, &other, &joiner})
    Expect(request->Wait().completion_tokens == 2, "every request completes");
  const auto events = control->Events();
  Expect(EventIndex(events, EventKind::kPrefill, 3) <
             EventIndex(events, EventKind::kAdvance, 1),
         "the next prefill of the decoder's selection runs before its step");
  auto batches = control->AdvanceBatches();
  Expect(!batches.empty(), "the two rows of one selection decode together");
  std::ranges::sort(batches.front());
  Expect(batches.front() == std::vector<TextRunnerToken>{1, 3},
         "the short prompt joins the decoder's first batch");
}

TEST_CASE("TestAdapterCapacityFinalization") {
  using namespace gufo;
  auto runner =
      std::make_shared<AdapterRunner>(std::make_shared<FakeControl>());
  server::InferenceBackend backend;
  ext::TextLoraOptions options{
      {{"a", 1}, {"b", std::numeric_limits<float>::max()}}, false};
  std::string error;
  Expect(!backend.load(runner, &error, 3, {}, {}, {}, options) &&
             error.find("multiplier") != std::string::npos &&
             runner->finalized.empty(),
         "overflowing last default must leave capacity untouched");
  options.files.back().scale = 1;
  Expect(backend.load(runner, &error, 3, {}, {}, {}, options) &&
             runner->finalized == std::vector<std::size_t>{3},
         "fit once with the actual pool size after validating all defaults");
}

// One token per byte, so a prompt has a requested length.
class BenchRunner final : public AdapterRunner {
public:
  using AdapterRunner::AdapterRunner;
  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return {text.begin(), text.end()};
  }
};

TEST_CASE("TestSharedBenchWithAndWithoutAdapters") {
  using namespace gufo;
  for (bool adapted : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 24;
    auto runner = std::make_shared<BenchRunner>(control);
    server::InferenceBackend backend;
    ext::TextLoraOptions lora;
    if (adapted)
      lora.files.push_back({"a", 1});
    std::string error;
    Expect(backend.load(runner, &error, 1, {}, {}, {}, lora),
           "load benchmark backend");
    ext::TextBenchOptions options;
    options.repetitions = 1;
    options.n_prompts.clear();
    options.n_gens = {4};
    options.lora = lora;
    if (!adapted) {
      std::ostringstream stock;
      cli::RunBenchSession(backend, options, stock);
      Expect(stock.str().find(" tg4 |") != std::string::npos,
             "stock decode-only benchmark reports its measurement");
      options.n_prompts = {1};
      options.n_gens = {1};
      cli::RunBenchSession(backend, options, stock);
      Expect(stock.str().find(" tg1 |                     0 |") !=
                 std::string::npos,
             "stock empty timing sample reports zero");
      continue;
    }
    std::ostringstream decode;
    cli::RunBenchSession(backend, options, decode);
    Expect(decode.str().find(" tg4 |") != std::string::npos,
           "decode-only shared benchmark reports its measurement");
    const auto events = control->Events();
    Expect(std::ranges::count(events, EventKind::kAdvance, &Event::kind) == 8,
           "an untimed and a timed pass generated four tokens each");
    options.n_gens = {1};
    std::ostringstream single;
    cli::RunBenchSession(backend, options, single);
    Expect(single.str().find(" tg1 |                   n/a |") !=
               std::string::npos,
           "one token has no decode interval");
    options.n_gens = {16};
    std::ostringstream capped;
    try {
      cli::RunBenchSession(backend, options, capped);
      Expect(false, "capped benchmark must fail");
    } catch (const std::runtime_error& error) {
      Expect(std::string_view(error.what()).find("ran 16 and 8") !=
                     std::string_view::npos &&
                 capped.str().find("tg16") == std::string::npos,
             "capped run reports actual workload");
    }
    options.n_prompts = {1};
    options.n_gens.clear();
    const auto before_prefill = control->Events().size();
    std::ostringstream prefill;
    cli::RunBenchSession(backend, options, prefill);
    const auto after_prefill = control->Events();
    const auto ran = std::span(after_prefill).subspan(before_prefill);
    Expect(
        std::ranges::count(ran, EventKind::kPrefill, &Event::kind) == 2 &&
            std::ranges::find(ran, EventKind::kPrefill, &Event::kind)->count ==
                1 &&
            prefill.str().find(" pp1 |") != std::string::npos,
        "prefill-only shared benchmark reports its measurement");
  }
}

// `--n-depth` prefills the context once; each pass then continues it and
// prefills only its own prompt, or generates right after the context.
TEST_CASE("TestSharedBenchDepth") {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  control->snapshots = true;
  server::InferenceBackend backend;
  std::string error;
  Expect(backend.load(std::make_shared<BenchRunner>(control), &error),
         "load benchmark backend");
  ext::TextBenchOptions options;
  options.repetitions = 2;
  options.n_prompts = {8};
  options.n_gens = {4};
  options.n_depths = {0, 40};
  std::ostringstream out;
  cli::RunBenchSession(backend, options, out);
  std::vector<std::pair<std::size_t, std::size_t>> prefills;
  for (const auto& event : control->Events())
    if (event.kind == EventKind::kPrefill)
      prefills.emplace_back(event.index, event.count);
  Expect(prefills == std::vector<std::pair<std::size_t, std::size_t>>{{0, 8},
                                                                      {0, 8},
                                                                      {0, 8},
                                                                      {0, 16},
                                                                      {0, 16},
                                                                      {0, 16},
                                                                      {0, 40},
                                                                      {40, 8},
                                                                      {40, 8},
                                                                      {40, 8}},
         "each pass prefills its own prompt at its depth");
  for (const auto* row : {" pp8 |", " tg4 |", " pp8 @ d40 |", " tg4 @ d40 |"})
    Expect(out.str().find(row) != std::string::npos,
           "every depth reports its rows");
}

std::string GeneratedContent(const std::string& response, std::string_view path,
                             bool streaming = false) {
  using gufo::json::parse;
  if (!streaming) {
    auto body = parse(response.substr(response.find("\r\n\r\n") + 4));
    if (path == "/v1/messages")
      return body["content"].items().at(0).member_str("text");
    if (path == "/v1/responses") {
      std::string text;
      for (auto item : body["output"].items()) {
        if (item.member_str("type") == "message")
          for (const auto& part : item["content"].items())
            if (part.member_str("type") == "output_text")
              text += part.member_str("text");
      }
      return text;
    }
    auto choice = body["choices"].items().at(0);
    return path == "/v1/completions" ? choice.member_str("text")
                                     : choice["message"].member_str("content");
  }
  std::istringstream events(ChunkedBody(response));
  std::string line, text;
  while (std::getline(events, line)) {
    if (!line.starts_with("data: ") || line.starts_with("data: [DONE]"))
      continue;
    auto chunk = parse(line.substr(6));
    if (path == "/v1/responses") {
      if (chunk.member_str("type") == "response.output_text.delta")
        text += chunk.member_str("delta");
    } else {
      for (auto choice : chunk["choices"].items())
        text += path == "/v1/completions"
                    ? choice.member_str("text")
                    : choice["delta"].member_str("content");
    }
  }
  return text;
}

TEST_CASE("TestLoraHttp") {
  using namespace gufo;
  auto control = std::make_shared<FakeControl>();
  auto backend = std::make_shared<server::InferenceBackend>();
  auto runner = std::make_shared<AdapterRunner>(control);
  std::string error;
  const ext::TextLoraOptions options{{{"a", 1}, {"b", 2}}, true};
  Expect(!backend->load(std::make_shared<FakeRunner>(control), &error, 1, {},
                        {}, {}, options),
         "unsupported runner refused at scale zero");
  const ext::TextLoraOptions broken{{{"a", 1}, {"missing", 1}}, false};
  Expect(!backend->load(runner, &error, 1, {}, {}, {}, broken) &&
             !backend->ready(),
         "failed final registration publishes nothing");
  Expect(backend->load(runner, &error, 1, {}, {}, {}, options), error);
  RunningServer http({}, false, "127.0.0.1", backend);
  auto list = [&] {
    auto response = http.Send("GET /lora-adapters HTTP/1.1\r\n\r\n");
    ExpectStatus(response, 200);
    return json::parse(response.substr(response.find("\r\n\r\n") + 4));
  };
  auto post = [&](std::string_view body, int status) {
    auto response = http.Post("/lora-adapters", body);
    ExpectStatus(response, status);
  };
  auto raw = [&](std::string_view extra, int expected) {
    auto result =
        http.Post("/v1/completions",
                  R"({"prompt":"x","max_tokens":1)" + std::string(extra) + "}");
    ExpectStatus(result, 200);
    Expect(
        GeneratedContent(result, "/v1/completions") == std::to_string(expected),
        "raw request used expected adapter");
  };
  auto initial = list();
  Expect(initial.size() == 2 &&
             initial.items()[0].find("scale")->as_double() == 0 &&
             initial.items()[1].find("scale")->as_double() == 0,
         "GET has zero initial defaults");
  raw("", 100);
  post(R"([{"id":0,"scale":1}])", 200);
  for (const auto extra : {"", R"(,"lora":null)", R"(,"lora":[])"})
    raw(extra, 120);
  raw(R"(,"lora":[{"id":1,"scale":-0.5}])", 80);
  raw(R"(,"lora":[{"id":0,"scale":-0}])", 100);
  // Scale times alpha overflows float32, but every final multiplier fits.
  post(R"([{"id":0,"scale":1e38}])", 200);
  post(R"([{"id":0,"scale":1}])", 200);
  for (auto bad : {"{}", "null", R"([{}])", R"([{"id":2,"scale":1}])",
                   R"([{"id":0,"scale":1},{"id":0,"scale":0}])",
                   R"([{"id":-1,"scale":1}])", R"([{"id":0.0,"scale":1}])",
                   R"([{"id":0,"scale":"1"}])", R"([{"id":0,"scale":1e-99}])",
                   R"([{"id":0,"scale":1e-45}])", R"([{"id":0,"scale":1e39}])",
                   R"([{"id":0,"scale":2e38}])",
                   R"([{"id":0,"scale":1},{"id":2,"scale":1}])"})
    post(bad, 400);
  raw("", 120);
  for (const auto& [path, fields] :
       std::vector<std::pair<std::string, std::string>>{
           {"/v1/completions", R"("prompt":"x","max_tokens":1)"},
           {"/v1/chat/completions",
            R"("messages":[{"role":"user","content":"x"}],"max_tokens":1)"},
           {"/v1/responses", R"("input":"x","max_output_tokens":1)"}}) {
    for (auto stream : {"false", "true"}) {
      const auto prefix =
          R"({"model":"scheduler-fake",)" + fields + ",\"stream\":" + stream;
      const auto response =
          http.Post(path, prefix + R"(,"lora":[{"id":1,"scale":1}]})");
      ExpectStatus(response, 200);
      Expect(GeneratedContent(response, path,
                              std::string_view(stream) == "true") == "140",
             "wire override reaches leased state");
      ExpectStatus(http.Post(path, prefix + R"(,"lora":[{"id":2,"scale":1}]})"),
                   400);
      // Counting validates the selection as generation does.
      if (path == "/v1/chat/completions")
        ExpectStatus(http.Post("/apply-template",
                               prefix + R"(,"lora":[{"id":2,"scale":1}]})"),
                     400);
      if (path != "/v1/completions") {
        const auto count = path + "/input_tokens";
        ExpectStatus(
            http.Post(count, prefix + R"(,"lora":[{"id":1,"scale":1}]})"), 200);
        ExpectStatus(
            http.Post(count, prefix + R"(,"lora":[{"id":2,"scale":1}]})"), 400);
      }
    }
  }
  const auto anth = http.Post(
      "/v1/messages",
      R"({"model":"scheduler-fake","max_tokens":1,"messages":[{"role":"user","content":"x"}]})");
  ExpectStatus(anth, 200);
  Expect(GeneratedContent(anth, "/v1/messages") == "120",
         "Messages inherits defaults");

  // Hold the sole slot while admitting another request and replacing defaults.
  {
    const std::lock_guard lock(control->mutex);
    control->block_advance_label = 2;
  }
  auto streaming = backend->start_complete("xx", 2, {}, {}, true);
  control->WaitForAdvance(2);
  auto queued = backend->start_complete("x", 1, {});
  post("[]", 200);
  control->ReleaseAdvance();
  Expect(streaming->Wait().tokens == std::vector<TextRunnerToken>{220, 221} &&
             queued->Wait().tokens.front() == 120,
         "streaming and queued requests retain admission snapshot");
  raw("", 100);
  post(R"([{"id":1,"scale":1}])", 200);
  {
    const std::lock_guard lock(control->mutex);
    control->block_prefill_label = 3;
  }
  auto cancelled = backend->start_complete("xxx", 20, {}, {}, true);
  control->WaitForPrefill(3);
  cancelled->Cancel();
  post("[]", 200);
  auto stock = backend->start_complete("xxxx", 1, {});
  control->ReleasePrefill();
  Expect(cancelled->Wait().cancelled && stock->Wait().tokens.front() == 400,
         "immediate stock acquisition clears the cancelled selection");
}

}  // namespace
