#include "src/serving/text/device_identity.hpp"
#include "tests/serving/text/component_text_cache_test_support.hpp"
#include "tests/support/doctest.hpp"

// The model sampled "sk" "ý" and "Lie" "v"; the next prompt replays that
// answer as text and tokenizes it as "ský" and "L" "iev" (#1154). Only the
// live frontier holds the work, as with the RAM cache off.
TEST_CASE("RetokenizedAnswerContinuesTheLiveFrontier") {
  // 50 stands for <|im_end|>; the template trims whitespace before it.
  static const std::map<TextRunnerToken, std::string> pieces{
      {20, "sk"},  {21, "\xC3\xBD"}, {22, "sk\xC3\xBD"}, {30, "L"},
      {31, "iev"}, {32, "Lie"},      {33, "v"},          {34, "iex"},
      {40, "."},   {41, ".\n\n"},    {42, "\n\n"},       {43, "\xE3\x80\x80"},
      {44, " "},   {45, " \n"},      {50, "<|im_end|>"}, {51, "</think>"}};
  class TextRunner final : public Runner, public ext::TextLoraCapability {
  public:
    std::vector<TextRunnerToken> Tokenize(
        std::string_view text) const override {
      for (const auto& [token, piece] : pieces)
        if (piece == text)
          return {token};
      return {};
    }
    ext::TextLoraCapability* TextLora() override { return this; }
    ext::TextLoraRegistration Register(const std::string& path) override {
      return {std::make_shared<ext::TextLoraHandle>(),
              std::string(64, path.front()),
              {},
              {},
              0,
              {1}};
    }
    void Install(TextRunnerState&,
                 std::shared_ptr<const ext::TextLoraSelection>) const override {
    }
    std::string Decode(std::span<const TextRunnerToken> tokens) const override {
      std::string text;
      for (const auto token : tokens) {
        const auto found = pieces.find(token);
        text += found != pieces.end() ? found->second
                                      : "<" + std::to_string(token) + ">";
      }
      return text;
    }
  };
  auto runner = std::make_shared<TextRunner>();
  using Tokens = std::vector<TextRunnerToken>;
  std::shared_ptr<const TextPromptContext> none;
  // Commits `frontier`, whose reply the model generated from `reply` on.
  const auto commit = [&](ComponentTextCache& cache, const Tokens& frontier,
                          std::size_t reply, const RequestLora& lora = {}) {
    const Tokens prompt(frontier.begin(), frontier.begin() + reply);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true, true, 0, nullptr,
                               {}, 0, nullptr, true, lora);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(prompt.size());
    runner->adapter->Append(state.slot, frontier, frontier);
    (void)lease->Commit({}, {}, frontier);
  };
  // Registers an adapter selection, as its first Acquire does.
  const auto register_selection = [&](ComponentTextCache& cache,
                                      const RequestLora& lora) {
    if (lora.active())
      cache
          .Acquire(Tokens{90, 91}, {}, {}, true, 0, true, true, 0, nullptr, {},
                   0, nullptr, true, lora)
          ->Invalidate();
  };
  {
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    const Tokens frontier{1, 2, 20, 21, 50};
    commit(cache, frontier, 2);
    auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
    peer->Invalidate();
    Tokens prompt{1, 2, 22, 50, 6};
    std::size_t stable = 0;
    assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, false));
    assert((prompt == Tokens{1, 2, 20, 21, 50, 6}));
    auto resumed = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(resumed->cached_tokens() == frontier.size());
    resumed->Invalidate();
    Tokens edited{1, 2, 22, 34, 50, 6};
    assert(!cache.AlignToLiveFrontier(edited, none, stable, 4096, false));
  }
  for (const bool retained : {false, true}) {
    // An adapter selection keeps the rewrite for frontiers it ran, live or
    // retained. Stock and another scale ran other states, and the selection
    // does not continue a stock frontier.
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    const ext::TextLoraScale half{0, 0.5F};
    const RequestLora active(registry.Admit({}), nullptr);
    const auto identity = [](const RequestLora& lora) {
      const auto* inputs = lora.Inputs(nullptr);
      return inputs ? inputs->cache_identity : cache::Identity{};
    };
    const Tokens frontier{1, 2, 20, 21, 50};
    const Tokens replay{1, 2, 22, 50, 6};
    std::size_t stable = 0;
    {
      ComponentTextCache cache(runner, 1, 1 << 22, {});
      commit(cache, frontier, 2);
      Tokens prompt = replay;
      assert(!cache.AlignToLiveFrontier(prompt, none, stable, 4096, false,
                                        identity(active)));
    }
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    commit(cache, frontier, 2, active);
    if (retained) {
      auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
      peer->Invalidate();
    }
    for (const RequestLora& other :
         {RequestLora{},
          RequestLora(registry.Admit(std::span(&half, 1)), nullptr)}) {
      Tokens prompt = replay;
      assert(!cache.AlignToLiveFrontier(prompt, none, stable, 4096, false,
                                        identity(other)));
    }
    Tokens prompt = replay;
    assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, false,
                                     identity(active)));
    assert((prompt == Tokens{1, 2, 20, 21, 50, 6}));
    auto resumed = cache.Acquire(prompt, {}, {}, true, 0, true, true, 0,
                                 nullptr, {}, 0, nullptr, true, active);
    assert(resumed->cached_tokens() == frontier.size());
    resumed->Invalidate();
  }
  {
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    const RequestLora stock, active(registry.Admit({}), nullptr);
    const auto identity = [](const RequestLora& lora) {
      const auto* inputs = lora.Inputs(nullptr);
      return inputs ? inputs->cache_identity : cache::Identity{};
    };
    for (const bool adapted : {false, true}) {
      const RequestLora& own = adapted ? active : stock;
      const RequestLora& other = adapted ? stock : active;
      // A prompt ignores another selection's frontiers. One beginning with
      // the rendered tokens does not cover it: the replay keeps its own
      // selection's frontier, whose newer one keeps the retry.
      for (const bool foreign : {false, true}) {
        ComponentTextCache cache(runner, 2, 0, {}, false, 0, false);
        commit(cache, {1, 2, 20, 21, 50}, 2, own);
        commit(cache, {1, 2, 22, 50, 6, 7}, 5, foreign ? other : own);
        Tokens prompt{1, 2, 22, 50, 6};
        std::size_t stable = 0;
        assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, false,
                                         identity(own)) == foreign);
        assert(prompt == (foreign ? Tokens{1, 2, 20, 21, 50, 6}
                                  : Tokens{1, 2, 22, 50, 6}));
      }
      // The same with one slot: the covering frontier, as long as the prompt
      // or longer, is retained once the replay's own frontier commits, and
      // that one too once a peer takes the slot. Another selection's
      // checkpoint leaves the replay to its own frontier.
      for (const bool foreign : {false, true}) {
        for (const bool longer : {false, true}) {
          for (const bool retained : {false, true}) {
            ComponentTextCache cache(runner, 1, 1 << 22, {});
            Tokens covering{1, 2, 22, 50, 6};
            if (longer)
              covering.push_back(7);
            commit(cache, covering, covering.size() - 1, foreign ? other : own);
            commit(cache, {1, 2, 20, 21, 50}, 2, own);
            if (retained) {
              auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
              peer->Invalidate();
            }
            Tokens prompt{1, 2, 22, 50, 6};
            std::size_t stable = 0;
            assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, false,
                                             identity(own)) == foreign);
            if (!foreign) {
              assert((prompt == Tokens{1, 2, 22, 50, 6}));
              continue;
            }
            assert((prompt == Tokens{1, 2, 20, 21, 50, 6}));
            auto resumed = cache.Acquire(prompt, {}, {}, true, 0, true, true, 0,
                                         nullptr, {}, 0, nullptr, true, own);
            assert(resumed->cached_tokens() == 5);
            resumed->Invalidate();
          }
        }
      }
      // A retained checkpoint borrows reply edges only from a live frontier
      // of its selection. The whitespace before <|im_end|> was the user's
      // (the reply is <|im_end|> alone), so removing it is an edit; the other
      // selection's frontier on the same tokens replied from its start.
      ComponentTextCache cache(runner, 1, 1 << 22, {});
      const Tokens frontier{1, 40, 42, 50};
      const Tokens edited{1, 40, 50, 6};
      commit(cache, frontier, 3, own);
      auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
      peer->Invalidate();
      Tokens prompt = edited;
      std::size_t stable = 0;
      assert(!cache.AlignToLiveFrontier(prompt, none, stable, 4096, true,
                                        identity(own)));
      commit(cache, frontier, 1, other);
      assert(!cache.AlignToLiveFrontier(prompt, none, stable, 4096, true,
                                        identity(own)));
      assert(prompt == edited);
      assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, true,
                                       identity(other)));
      assert((prompt == Tokens{1, 40, 42, 50, 6}));
    }
  }
  {
    // After a restart the frontier is durable only, and its tokens live only
    // in the index tree: alignment rebuilds them for one callback and must
    // keep its own copy of the selection (#1329).
    const TemporaryDirectory temp("gufo-durable-frontier");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 20,
                                          .min_checkpoint_step_tokens = 2048};
    const Tokens frontier{1, 2, 20, 21, 50};
    {
      ComponentTextCache cache(runner, 1, 1 << 22, disk);
      commit(cache, frontier, 2);
      auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
      peer->Invalidate();
    }
    ComponentTextCache cache(runner, 1, 1 << 22, disk);
    Tokens prompt{1, 2, 22, 50, 6};
    std::size_t stable = 0;
    assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, false));
    assert((prompt == Tokens{1, 2, 20, 21, 50, 6}));
    auto resumed = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(resumed->restored_from_disk());
    assert(resumed->cached_tokens() == frontier.size());
    resumed->Invalidate();
  }
  {
    // Durable frontiers keep their selection across a restart: another
    // selection's checkpoint covering the replay, as long as it or longer,
    // leaves it to its own selection's frontier, and the replay's own
    // covering one keeps it. A selection's recovered checkpoints serve its
    // first request after the restart.
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    const RequestLora stock, active(registry.Admit({}), nullptr);
    const auto identity = [](const RequestLora& lora) {
      const auto* inputs = lora.Inputs(nullptr);
      return inputs ? inputs->cache_identity : cache::Identity{};
    };
    for (const bool adapted : {false, true}) {
      for (const bool foreign : {false, true}) {
        for (const bool longer : {false, true}) {
          const RequestLora& own = adapted ? active : stock;
          const RequestLora& other = adapted ? stock : active;
          const TemporaryDirectory temp("gufo-durable-selection");
          const TextRunnerDiskCacheOptions disk{
              .directory = temp.path().string(),
              .capacity_bytes = 1 << 20,
              .min_checkpoint_step_tokens = 2048};
          {
            ComponentTextCache cache(runner, 1, 1 << 22, disk);
            Tokens covering{1, 2, 22, 50, 6};
            if (longer)
              covering.push_back(7);
            commit(cache, covering, covering.size() - 1, foreign ? other : own);
            commit(cache, {1, 2, 20, 21, 50}, 2, own);
            auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
            peer->Invalidate();
          }
          ComponentTextCache cache(runner, 1, 1 << 22, disk);
          Tokens prompt{1, 2, 22, 50, 6};
          std::size_t stable = 0;
          assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, false,
                                           identity(own)) == foreign);
          if (!foreign) {
            assert((prompt == Tokens{1, 2, 22, 50, 6}));
            continue;
          }
          assert((prompt == Tokens{1, 2, 20, 21, 50, 6}));
          auto resumed = cache.Acquire(prompt, {}, {}, true, 0, true, true, 0,
                                       nullptr, {}, 0, nullptr, true, own);
          assert(resumed->restored_from_disk());
          assert(resumed->cached_tokens() == 5);
          resumed->Invalidate();
        }
      }
    }
  }
  {
    // Durable frontiers are rebuilt into one buffer charged for the deepest:
    // another selection's, however deep, is not sized. 128 spare bytes are
    // enough for the five-token matching path, too little for the 512-token
    // foreign path, and the replay still aligns to its own frontier.
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    const RequestLora stock, active(registry.Admit({}), nullptr);
    const auto identity = [](const RequestLora& lora) {
      const auto* inputs = lora.Inputs(nullptr);
      return inputs ? inputs->cache_identity : cache::Identity{};
    };
    for (const bool adapted : {false, true}) {
      const RequestLora& own = adapted ? active : stock;
      const RequestLora& other = adapted ? stock : active;
      const TemporaryDirectory temp("gufo-durable-deep");
      const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                            .capacity_bytes = 1 << 23,
                                            .min_checkpoint_step_tokens = 2048};
      {
        ComponentTextCache cache(runner, 1, 1 << 22, disk);
        Tokens deep{1, 2, 22, 50, 6};
        deep.resize(512, 7);
        commit(cache, deep, deep.size() - 1, other);
        commit(cache, {1, 2, 20, 21, 50}, 2, own);
        auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
        peer->Invalidate();
      }
      ComponentTextCache cache(runner, 1, 1 << 22, disk);
      const auto limits = runner->ledger->Limits();
      const auto used = runner->ledger->Snapshot();
      const auto spare = std::min(limits.ram_bytes - used.ram_bytes,
                                  limits.total_bytes - used.total_bytes);
      assert(spare > 128);
      auto pressure =
          runner->ledger
              ->Reserve(cache::ResourceCategory::kMetadata, spare - 128)
              .Convert();
      Tokens prompt{1, 2, 22, 50, 6};
      std::size_t stable = 0;
      assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, false,
                                       identity(own)));
      pressure = {};
      assert((prompt == Tokens{1, 2, 20, 21, 50, 6}));
      auto resumed = cache.Acquire(prompt, {}, {}, true, 0, true, true, 0,
                                   nullptr, {}, 0, nullptr, true, own);
      assert(resumed->restored_from_disk());
      assert(resumed->cached_tokens() == 5);
      resumed->Invalidate();
    }
  }
  {
    // Pressure at a selection's first admission after a restart hides none
    // of its recovered checkpoints: once the pressure ends, its 512-token
    // frontier restores from disk.
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    const RequestLora own(registry.Admit({}), nullptr);
    const TemporaryDirectory temp("gufo-durable-pressure");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 22,
                                          .min_checkpoint_step_tokens = 2048};
    Tokens deep{1, 2, 20, 21, 50};
    deep.resize(512, 7);
    {
      ComponentTextCache cache(runner, 1, 1 << 22, disk);
      commit(cache, deep, 2, own);
    }
    for (const std::size_t room : {1200, 2000, 4000}) {
      ComponentTextCache cache(runner, 1, 1 << 22, disk);
      const auto limits = runner->ledger->Limits();
      const auto used = runner->ledger->Snapshot();
      const auto spare = std::min(limits.ram_bytes - used.ram_bytes,
                                  limits.total_bytes - used.total_bytes);
      assert(spare > room);
      auto pressure =
          runner->ledger
              ->Reserve(cache::ResourceCategory::kMetadata, spare - room)
              .Convert();
      try {
        register_selection(cache, own);
      } catch (const std::bad_alloc&) {
      }
      pressure = {};
      auto resumed = cache.Acquire(deep, {}, {}, true, 0, true, true, 0,
                                   nullptr, {}, 0, nullptr, true, own);
      assert(resumed->restored_from_disk());
      assert(resumed->cached_tokens() == deep.size());
      resumed->Invalidate();
    }
  }
  {
    // An interior retry checks the checkpoint at the aligned prompt's end
    // with a lookup that reserves room per candidate. Another selection's
    // checkpoint on the same tokens is none: with room for the replay's own
    // checkpoint only, the retry still aligns to it.
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    const RequestLora stock, active(registry.Admit({}), nullptr);
    const auto identity = [](const RequestLora& lora) {
      const auto* inputs = lora.Inputs(nullptr);
      return inputs ? inputs->cache_identity : cache::Identity{};
    };
    for (const bool adapted : {false, true}) {
      const RequestLora& own = adapted ? active : stock;
      const RequestLora& other = adapted ? stock : active;
      ComponentTextCache cache(runner, 1, 1 << 22, {});
      const Tokens split{1, 2, 20, 21, 50, 6};
      commit(cache, split, 5, other);
      Tokens extended{1, 2, 20, 21, 50, 6, 7, 8, 9};
      auto lease = cache.Acquire(extended, {}, {}, true, 0, true, true, 0,
                                 nullptr, {}, 0, nullptr, true, own);
      auto& state = dynamic_cast<State&>(lease->state());
      lease->PreparePrefill(split.size());
      runner->adapter->Append(state.slot, split, split);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), split.size(),
                                       false, SnapshotPurpose::kRetry, split));
      assert(lease->PublishSnapshot(split, lease->Capture(), false));
      lease->PreparePrefill(extended.size());
      extended.push_back(8);
      const auto rest = std::span(extended).subspan(split.size());
      runner->adapter->Append(state.slot, rest, rest);
      (void)lease->Commit({}, {}, extended);
      auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
      peer->Invalidate();
      const auto limits = runner->ledger->Limits();
      const auto used = runner->ledger->Snapshot();
      const auto spare = std::min(limits.ram_bytes - used.ram_bytes,
                                  limits.total_bytes - used.total_bytes);
      assert(spare > sizeof(cache::PrefixCandidate));
      auto pressure = runner->ledger
                          ->Reserve(cache::ResourceCategory::kMetadata,
                                    spare - sizeof(cache::PrefixCandidate))
                          .Convert();
      Tokens retry{1, 2, 22, 50, 6};
      std::size_t stable = 0;
      assert(cache.AlignToLiveFrontier(retry, none, stable, 4096, true,
                                       identity(own)));
      pressure = {};
      assert(retry == split);
    }
  }
  {
    // Another selection's entries are not traversed: a missed prompt's
    // common-prefix query allocates as much beside its branches as without
    // them.
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    const RequestLora stock, active(registry.Admit({}), nullptr);
    for (const bool adapted : {false, true}) {
      const RequestLora& own = adapted ? active : stock;
      const RequestLora& other = adapted ? stock : active;
      std::array<std::size_t, 2> allocations{};
      for (const bool foreign : {false, true}) {
        ComponentTextCache cache(runner, 1, 1 << 22, {});
        if (foreign)
          for (TextRunnerToken token = 100; token < 112; ++token)
            commit(cache, Tokens{1, token, 50}, 2, other);
        commit(cache, Tokens{1, 2, 20, 50}, 3, own);
        register_selection(cache, other);
        auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
        peer->Invalidate();
        const Tokens prompt{1, 2, 22};
        counted_allocations = &allocations.at(foreign);
        const auto common =
            cache.CachedPrefixTokens(prompt, own.Inputs(nullptr), true);
        counted_allocations = nullptr;
        assert(common == 2);
      }
      assert(allocations[0] == allocations[1]);
    }
  }
  {
    // Selections register on demand and leave once nothing holds or retains
    // them: requests with ever new scales do not grow the cache's metadata.
    TextLoraRegistry registry(*runner, {{{"a", 1}}, false});
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    std::vector<std::size_t> used;
    for (const float scale : {1.0F, 2.0F, 3.0F, 4.0F}) {
      const ext::TextLoraScale override{0, scale};
      register_selection(
          cache, RequestLora(registry.Admit(std::span(&override, 1)), nullptr));
      used.push_back(runner->ledger->Snapshot().total_bytes);
    }
    assert(used[0] < used[1] && used[1] == used[2] && used[2] == used[3]);
  }
  {
    // An unchanged retry after the interrupted turn's continuation: the
    // prompt's own tokens begin the newer frontier. Rewriting it to the
    // interrupted frontier's tokens would change the identical request's
    // sampled output.
    ComponentTextCache cache(runner, 2, 0, {}, false, 0, false);
    commit(cache, Tokens{1, 2, 20, 21, 50}, 2);
    commit(cache, Tokens{1, 2, 22, 50, 6, 7}, 5);
    Tokens retry{1, 2, 22, 50, 6};
    std::size_t stable = 0;
    assert(!cache.AlignToLiveFrontier(retry, none, stable, 4096, false));
    assert((retry == Tokens{1, 2, 22, 50, 6}) && stable == 0);
  }
  {
    // An unchanged retry of an aligned prompt: the live frontier now ends
    // after the retried reply, and a checkpoint retains the aligned prompt.
    // A fresh tokenization would diverge from it and change sampled output.
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    const Tokens aligned{1, 2, 20, 21, 50, 6};
    auto lease = cache.Acquire(aligned, {}, {}, true, 5, true);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(aligned.size());
    runner->adapter->Append(state.slot, aligned, aligned);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), aligned.size(),
                                     false, SnapshotPurpose::kRetry, aligned));
    assert(lease->PublishSnapshot(aligned, lease->Capture(), false));
    const Tokens reply{7};
    runner->adapter->Append(state.slot, reply, reply);
    Tokens frontier = aligned;
    frontier.push_back(7);
    (void)lease->Commit({}, {}, frontier);
    // The stable boundary before the user turn moves with the rewrite.
    Tokens retry{1, 2, 22, 50, 6};
    std::size_t stable = 4;
    assert(cache.AlignToLiveFrontier(retry, none, stable, 4096, true));
    assert(retry == aligned && stable == 5);
    auto again = cache.Acquire(retry, {}, {}, true, stable, true);
    assert(again->cache_hit());
    again->Invalidate();
    // "ský" ends at the same text as the frontier's "sk" "ý".
    retry = {1, 2, 22, 50, 6};
    stable = 3;
    assert(cache.AlignToLiveFrontier(retry, none, stable, 4096, true));
    assert(retry == aligned && stable == 4);
    // Without that checkpoint a prompt ending inside the frontier stays.
    Tokens shorter{1, 2, 22, 50};
    stable = 0;
    assert(!cache.AlignToLiveFrontier(shorter, none, stable, 4096, true));
    assert((shorter == Tokens{1, 2, 22, 50}));
  }
  {
    // The aligned prompt restored whitespace the template trimmed from a
    // reply's end. Its unchanged retry trims it again and must align too.
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    commit(cache, {1, 40, 42, 50}, 1);
    Tokens prompt{1, 40, 50, 6};
    std::size_t stable = 0;
    assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, true));
    const Tokens aligned{1, 40, 42, 50, 6};
    assert(prompt == aligned);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(prompt.size());
    const Tokens user{6};
    runner->adapter->Append(state.slot, user, user);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), aligned.size(),
                                     false, SnapshotPurpose::kRetry, aligned));
    assert(lease->PublishSnapshot(aligned, lease->Capture(), false));
    const Tokens reply{7};
    runner->adapter->Append(state.slot, reply, reply);
    (void)lease->Commit({}, {}, Tokens{1, 40, 42, 50, 6, 7});
    // The stable boundary after the trimmed edge maps across it.
    Tokens retry{1, 40, 50, 6};
    stable = 3;
    assert(cache.AlignToLiveFrontier(retry, none, stable, 4096, true));
    assert(retry == aligned && stable == 4);
    auto again = cache.Acquire(retry, {}, {}, true, 0, true);
    assert(again->cache_hit() && again->cached_tokens() == aligned.size());
    again->Invalidate();
  }
  // The prompt the cache gives `prompt` after `frontier`, or nothing.
  const auto align = [&](const Tokens& frontier, Tokens prompt,
                         std::size_t reply = 1,
                         bool trimmed = true) -> std::optional<Tokens> {
    ComponentTextCache cache(runner, 1, 0, {}, false, 0, false);
    commit(cache, frontier, reply);
    const auto original = prompt;
    std::size_t stable = 0;
    if (!cache.AlignToLiveFrontier(prompt, none, stable, 4096, trimmed)) {
      assert(prompt == original && stable == 0);
      return std::nullopt;
    }
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->cache_hit() && lease->cached_tokens() == frontier.size());
    lease->Invalidate();
    return prompt;
  };

  // finish=length on whitespace: the prompt trims it before <|im_end|>.
  assert((align({1, 40, 42}, {1, 40, 50, 6}) == Tokens{1, 40, 42, 50, 6}));
  assert(
      (align({1, 40, 44, 43}, {1, 40, 50, 6}) == Tokens{1, 40, 44, 43, 50, 6}));
  // finish=stop after whitespace, and whitespace merged into punctuation.
  assert((align({1, 40, 42, 50}, {1, 40, 50, 6}) == Tokens{1, 40, 42, 50, 6}));
  assert((align({1, 41}, {1, 40, 50, 6}) == Tokens{1, 41, 50, 6}));
  assert((align({1, 41, 50}, {1, 40, 50, 6}) == Tokens{1, 41, 50, 6}));
  // Leading whitespace of a reply.
  assert((align({1, 42, 32, 33, 50}, {1, 32, 33, 50, 6}) ==
          Tokens{1, 42, 32, 33, 50, 6}));
  // Cut off inside "ský": the rest of that token follows the frontier.
  assert((align({1, 2, 20}, {1, 2, 22, 50, 6}) == Tokens{1, 2, 20, 21, 50, 6}));
  // Whitespace is not dropped before text that differs, nor kept where the
  // prompt continues the frontier differently.
  assert(!align({1, 42, 5}, {1, 6}));
  assert(!align({1, 40, 42, 5}, {1, 40, 50, 6}));
  // Text is never dropped, only whitespace.
  assert(!align({1, 40, 33}, {1, 40, 50, 6}));
  // A fragment that does not tokenize back to itself ("ie" of "Lie").
  assert(!align({1, 30}, {1, 32, 50}));
  // The response parser trims the end of the reasoning, wherever the next text
  // of the reply splits.
  assert((align({1, 32, 40, 45, 51, 32, 50}, {1, 32, 40, 51, 32, 50, 6}) ==
          Tokens{1, 32, 40, 45, 51, 32, 50, 6}));
  assert((align({1, 32, 41, 51, 32, 33, 50}, {1, 32, 40, 51, 30, 31, 50, 6}) ==
          Tokens{1, 32, 41, 51, 32, 33, 50, 6}));
  // Not without a template, in a prompt the model did not answer, where other
  // text follows, or for text.
  assert(!align({1, 32, 40, 45, 51, 32, 50}, {1, 32, 40, 51, 32, 50, 6}, 1,
                false));
  assert(!align({1, 32, 40, 45, 51, 32, 50}, {1, 32, 40, 51, 32, 50, 6}, 5));
  assert(!align({1, 32, 40, 45, 51, 32, 50}, {1, 32, 40, 32, 50, 6}));
  assert(!align({1, 32, 40, 45, 51, 32, 50}, {1, 32, 40, 51, 34, 50, 6}));
  assert(!align({1, 32, 33, 51, 32, 50}, {1, 32, 51, 32, 50, 6}));
  // Whitespace a client removed inside a reply, or from a prompt the model
  // did not answer, is an edit, as is any whitespace without a template.
  assert(!align({1, 40, 42, 32, 33, 50}, {1, 40, 32, 33, 50, 6}));
  assert(!align({1, 40, 42, 32, 33, 50}, {1, 40, 32, 33, 50, 6}, 4));
  assert(!align({1, 40, 42}, {1, 40, 50, 6}, 1, false));
  assert(!align({1, 42, 32, 33, 50}, {1, 32, 33, 50, 6}, 1, false));
  assert((align({1, 2, 20, 21, 50}, {1, 2, 22, 50, 6}, 1, false) ==
          Tokens{1, 2, 20, 21, 50, 6}));
  {
    // A later turn: the frontier keeps the whitespace an earlier one
    // restored, so the edges of that reply move with it.
    ComponentTextCache cache(runner, 1, 0, {}, false, 0, false);
    commit(cache, {1, 40, 42, 50}, 1);
    Tokens prompt{1, 40, 50, 6};
    std::size_t stable = 0;
    assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, true));
    assert((prompt == Tokens{1, 40, 42, 50, 6}));
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->cache_hit() && lease->cached_tokens() == 4);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(prompt.size());
    const Tokens tail{6, 7};
    runner->adapter->Append(state.slot, tail, tail);
    (void)lease->Commit({}, {}, Tokens{1, 40, 42, 50, 6, 7});
    Tokens next{1, 40, 50, 6, 7, 8};
    assert(cache.AlignToLiveFrontier(next, none, stable, 4096, true));
    assert((next == Tokens{1, 40, 42, 50, 6, 7, 8}));
  }

  ComponentTextCache cache(runner, 1, 0, {}, false, 0, false);
  const Tokens sampled{1, 2, 3, 20, 21, 4, 32, 33, 5};
  commit(cache, sampled, 3);
  const auto unchanged = [&](Tokens prompt, std::size_t stable = 0,
                             std::size_t limit = 4096) {
    const auto original = prompt;
    const auto original_stable = stable;
    const bool aligned =
        cache.AlignToLiveFrontier(prompt, none, stable, limit, true);
    return !aligned && prompt == original && stable == original_stable;
  };
  // Already the frontier's own tokens.
  assert(unchanged({1, 2, 3, 20, 21, 4, 32, 33, 5, 6}));
  // Different text inside the answer.
  assert(unchanged({1, 2, 3, 22, 4, 30, 34, 5, 6}));
  // The prompt edits the frontier's last token.
  assert(unchanged({1, 2, 3, 22, 4, 30, 31, 9, 6}));
  // The prompt ends before the frontier's text does.
  assert(unchanged({1, 2, 3, 22, 4, 32}));
  // The stable boundary lies inside the replaced tokens.
  assert(unchanged({1, 2, 3, 22, 4, 30, 31, 5, 6, 7}, 4));
  // The aligned prompt would reach the context limit.
  assert(unchanged({1, 2, 3, 22, 4, 30, 31, 5, 6, 7}, 0, 11));

  Tokens prompt{1, 2, 3, 22, 4, 30, 31, 5, 6, 7};
  std::size_t stable = 8;
  assert(cache.AlignToLiveFrontier(prompt, none, stable, 4096, true));
  assert((prompt == Tokens{1, 2, 3, 20, 21, 4, 32, 33, 5, 6, 7}));
  assert(stable == 9);
  auto lease = cache.Acquire(prompt, {}, {}, true, stable, true);
  assert(lease->cache_hit() && lease->cached_tokens() == sampled.size());
  // A busy frontier is not offered.
  Tokens busy{1, 2, 3, 22, 4, 30, 31, 5, 6, 7};
  std::size_t busy_stable = 0;
  assert(!cache.AlignToLiveFrontier(busy, none, busy_stable, 4096, true));
  lease->Invalidate();
}
// Images at token positions: image k is `count` placeholder tokens (60) from
// `first`, with `pixels` standing for its contents. The identity covers each
// image's position, as the models' does.
struct MovableImages final : TextPromptContext {
  struct Image {
    std::size_t first, count;
    std::uint8_t pixels;
  };
  std::vector<Image> images;
  bool movable{true};
  static std::shared_ptr<MovableImages> Make(std::vector<Image> images,
                                             bool movable = true) {
    auto context = std::make_shared<MovableImages>();
    context->movable = movable;
    std::vector<std::uint8_t> identity;
    for (const auto& image : images) {
      context->cache_prefixes.push_back({image.first, identity});
      identity.push_back(static_cast<std::uint8_t>(image.first));
      identity.push_back(image.pixels);
    }
    context->cache_identity = identity;
    context->images = std::move(images);
    return context;
  }
  std::shared_ptr<const TextPromptContext> Realigned(
      std::span<const TextRunnerToken> tokens, std::size_t common,
      std::size_t seam, std::size_t aligned_seam) const override {
    if (!movable)
      return nullptr;
    auto moved = images;
    std::size_t from = common;
    for (auto& image : moved) {
      if (image.first >= seam) {
        image.first = image.first - seam + aligned_seam;
      } else if (image.first >= common && image.first + image.count <= seam) {
        const auto at = ext::FindPlaceholderRun(tokens.first(aligned_seam),
                                                from, 60, image.count);
        if (!at)
          return nullptr;
        image.first = *at;
        from = *at + image.count;
      } else if (image.first + image.count > common) {
        return nullptr;
      }
    }
    return Make(std::move(moved));
  }
};
// #1539: the replayed answer re-tokenizes as in #1154, and the prompt carries
// images. Images after the replaced tokens move with the rewrite; those the
// frontier ran must be the same ones.
TEST_CASE("RetokenizedAnswerMovesLaterImages") {
  static const std::map<TextRunnerToken, std::string> pieces{
      {20, "sk"},
      {21, "\xC3\xBD"},
      {22, "sk\xC3\xBD"},
      {42, "\n\n"},
      {50, "<|im_end|>"}};
  class TextRunner final : public Runner, public ext::TextLoraCapability {
  public:
    std::vector<TextRunnerToken> Tokenize(
        std::string_view text) const override {
      for (const auto& [token, piece] : pieces)
        if (piece == text)
          return {token};
      return {};
    }
    ext::TextLoraCapability* TextLora() override { return this; }
    ext::TextLoraRegistration Register(const std::string&) override {
      return {};
    }
    void Install(TextRunnerState&,
                 std::shared_ptr<const ext::TextLoraSelection>) const override {
    }
    std::string Decode(std::span<const TextRunnerToken> tokens) const override {
      std::string text;
      for (const auto token : tokens) {
        const auto found = pieces.find(token);
        text += found != pieces.end() ? found->second
                                      : "<" + std::to_string(token) + ">";
      }
      return text;
    }
  };
  using Tokens = std::vector<TextRunnerToken>;
  using Context = std::shared_ptr<const TextPromptContext>;
  using Image = MovableImages::Image;
  auto runner = std::make_shared<TextRunner>();
  // Commits `frontier`, whose reply the model generated from `reply` on.
  const auto commit = [&](ComponentTextCache& cache, const Tokens& frontier,
                          std::size_t reply, Context context) {
    const Tokens prompt(frontier.begin(), frontier.begin() + reply);
    auto lease = cache.Acquire(prompt, {}, std::move(context), true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(prompt.size());
    runner->adapter->Append(state.slot, frontier, frontier);
    (void)lease->Commit({}, {}, frontier);
  };
  // The live frontier's tokens the aligned prompt resumes, or nothing.
  const auto resume = [&](const Tokens& frontier, std::size_t reply,
                          Context frontier_context, Tokens prompt,
                          Context context, const Tokens& aligned,
                          std::vector<Image> moved) -> std::optional<size_t> {
    ComponentTextCache cache(runner, 1, 0, {}, false, 0, false);
    commit(cache, frontier, reply, std::move(frontier_context));
    const auto original = prompt;
    const auto original_context = context;
    std::size_t stable = 0;
    if (!cache.AlignToLiveFrontier(prompt, context, stable, 4096, true)) {
      assert(prompt == original && context == original_context);
      return std::nullopt;
    }
    assert(prompt == aligned);
    const auto* images = dynamic_cast<const MovableImages*>(context.get());
    assert(images && images->images.size() == moved.size());
    for (std::size_t i = 0; i < moved.size(); ++i)
      assert(images->images[i].first == moved[i].first &&
             images->images[i].pixels == moved[i].pixels);
    auto lease = cache.Acquire(prompt, {}, context, true, 0, true);
    const auto cached = lease->cached_tokens();
    lease->Invalidate();
    return cached;
  };
  // A text-only frontier, then the session's first image.
  assert(resume({1, 2, 20, 21, 50}, 2, nullptr, {1, 2, 22, 50, 6, 60, 60, 7},
                MovableImages::Make({{5, 2, 9}}),
                {1, 2, 20, 21, 50, 6, 60, 60, 7}, {{6, 2, 9}}) == 5);
  // A frontier with an image, then a second one.
  const Tokens imaged{1, 60, 60, 2, 20, 21, 50};
  assert(resume(imaged, 4, MovableImages::Make({{1, 2, 9}}),
                {1, 60, 60, 2, 22, 50, 6, 60, 60, 7},
                MovableImages::Make({{1, 2, 9}, {6, 2, 8}}),
                {1, 60, 60, 2, 20, 21, 50, 6, 60, 60, 7},
                {{1, 2, 9}, {7, 2, 8}}) == imaged.size());
  // The turn after: the frontier kept the aligned tokens and the image it ran,
  // and the next prompt re-tokenizes the reply before that image again.
  const Tokens after{1, 2, 20, 21, 50, 6, 60, 60, 7, 9};
  assert(resume(after, 9, MovableImages::Make({{6, 2, 9}}),
                {1, 2, 22, 50, 6, 60, 60, 7, 9, 11, 60, 60},
                MovableImages::Make({{5, 2, 9}, {10, 2, 8}}),
                {1, 2, 20, 21, 50, 6, 60, 60, 7, 9, 11, 60, 60},
                {{6, 2, 9}, {11, 2, 8}}) == after.size());
  // Not when that image's pixels differ from the frontier's.
  assert(!resume(after, 9, MovableImages::Make({{6, 2, 9}}),
                 {1, 2, 22, 50, 6, 60, 60, 7, 9, 11},
                 MovableImages::Make({{5, 2, 7}}), {}, {}));
  // The frontier ran other pixels at the same placeholders.
  assert(!resume(imaged, 4, MovableImages::Make({{1, 2, 7}}),
                 {1, 60, 60, 2, 22, 50, 6}, MovableImages::Make({{1, 2, 9}}),
                 {}, {}));
  // A context that cannot move its images keeps the rendered tokens.
  assert(!resume({1, 2, 20, 21, 50}, 2, nullptr, {1, 2, 22, 50, 6, 60, 60, 7},
                 MovableImages::Make({{5, 2, 9}}, false), {}, {}));
  // An adapter selection's identity covers the whole prompt, whose images
  // would move under it, so such a prompt keeps its rendered tokens.
  {
    const cache::Identity selection{1};
    ComponentTextCache cache(runner, 1, 0, {}, false, 0, false);
    commit(cache, {1, 2, 20, 21, 50}, 2, nullptr);
    Tokens prompt{1, 2, 22, 50, 6, 60, 60, 7};
    Context context = MovableImages::Make({{5, 2, 9}});
    std::size_t stable = 0;
    assert(!cache.AlignToLiveFrontier(prompt, context, stable, 4096, true,
                                      selection));
  }
  // The frontier's session went to another request, as a cancelled stream's
  // continuation takes it: the frontier is retained in RAM only, with the
  // identity of the image it ran.
  for (const std::uint8_t pixels : {std::uint8_t{9}, std::uint8_t{7}}) {
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    commit(cache, after, 9, MovableImages::Make({{6, 2, 9}}));
    auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
    peer->Invalidate();
    Tokens prompt{1, 2, 22, 50, 6, 60, 60, 7, 9, 11, 60, 60};
    Context context = MovableImages::Make({{5, 2, pixels}, {10, 2, 8}});
    std::size_t stable = 0;
    const bool aligned =
        cache.AlignToLiveFrontier(prompt, context, stable, 4096, true);
    // Not when the frontier ran other pixels.
    assert(aligned == (pixels == 9));
    if (!aligned)
      continue;
    assert((prompt == Tokens{1, 2, 20, 21, 50, 6, 60, 60, 7, 9, 11, 60, 60}));
    auto lease = cache.Acquire(prompt, {}, context, true, 0, true);
    assert(lease->cached_tokens() == after.size());
    lease->Invalidate();
  }
  // A turn branched off the frontier, as a stream the client cancelled to
  // send the next turn does: the live frontier now ends in other text, and
  // the retained one ends in whitespace the template trimmed from the reply,
  // which only a live frontier's reply edges allow. The checkpoint of the
  // aligned image prompt still serves a re-tokenization, also when the branch
  // adds a second image after it.
  for (const auto& [second, pixels] :
       {std::pair{false, std::uint8_t{9}}, std::pair{false, std::uint8_t{7}},
        std::pair{true, std::uint8_t{9}}, std::pair{true, std::uint8_t{7}}}) {
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    const Tokens image_prompt(after.begin(), after.begin() + 9);
    const Tokens trimmed{1, 2, 20, 21, 50, 6, 60, 60, 7, 9, 42};
    const Context image_context = MovableImages::Make({{6, 2, 9}});
    auto lease = cache.Acquire(image_prompt, {}, image_context, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(image_prompt.size());
    runner->adapter->Append(state.slot, image_prompt, image_prompt);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), image_prompt.size(),
                                     false, SnapshotPurpose::kRetry,
                                     image_prompt));
    assert(lease->PublishSnapshot(image_prompt, lease->Capture(), false));
    runner->adapter->Append(state.slot, Tokens{9, 42}, Tokens{9, 42});
    (void)lease->Commit({}, {}, trimmed);
    // The branch: another user turn (13, with an image if `second`) and its
    // cancelled reply (14).
    const Tokens turn = second ? Tokens{13, 60, 60} : Tokens{13};
    Tokens branch = trimmed;
    branch.insert(branch.end(), turn.begin(), turn.end());
    const Context branch_context =
        second ? MovableImages::Make({{6, 2, 9}, {12, 2, 8}}) : image_context;
    auto next = cache.Acquire(branch, {}, branch_context, true, 0, true);
    assert(next->cached_tokens() == trimmed.size());
    auto& next_state = dynamic_cast<State&>(next->state());
    next->PreparePrefill(branch.size());
    Tokens appended = turn;
    appended.push_back(14);
    runner->adapter->Append(next_state.slot, appended, appended);
    branch.push_back(14);
    (void)next->Commit({}, {}, branch);
    Tokens prompt{1, 2, 22, 50, 6, 60, 60, 7, 9, 11};
    Context context = MovableImages::Make({{5, 2, pixels}});
    std::size_t stable = 0;
    const bool aligned =
        cache.AlignToLiveFrontier(prompt, context, stable, 4096, true);
    // Not when the checkpoint ran other pixels.
    assert(aligned == (pixels == 9));
    if (!aligned)
      continue;
    assert((prompt == Tokens{1, 2, 20, 21, 50, 6, 60, 60, 7, 9, 42, 11}));
    auto resumed = cache.Acquire(prompt, {}, context, true, 0, true);
    assert(resumed->cached_tokens() == trimmed.size());
    resumed->Invalidate();
  }
  // Prefill stopped before the request's first image, as a cancel retaining
  // partial prefill does: the frontier ran no image, so a text-only follow-up
  // resumes it as it would without the image (#1725).
  for (const bool image : {false, true}) {
    ComponentTextCache cache(runner, 1, 0, {}, false, 0, false);
    const Tokens prefix{1, 2, 20, 21, 50};
    Tokens full = prefix;
    full.insert(full.end(), {6, 60, 60, 7});
    auto lease = cache.Acquire(
        full, {}, image ? MovableImages::Make({{6, 2, 9}}) : nullptr, true, 0,
        true);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(prefix.size());
    runner->adapter->Append(state.slot, prefix, prefix);
    (void)lease->Commit({}, {}, prefix);
    Tokens follow = prefix;
    follow.push_back(8);
    auto resumed = cache.Acquire(follow, {}, nullptr, true, 0, true);
    assert(resumed->cached_tokens() == prefix.size());
    resumed->Invalidate();
  }
  // A re-tokenized prompt ending inside a live frontier, where the frontier's
  // later image turn began: the retry checkpoint there serves it, whatever
  // image the frontier ran after it (#1725).
  for (const bool image : {false, true}) {
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    const Tokens split{1, 2, 20, 21, 50, 6}, rest{60, 60, 7};
    Tokens extended = split;
    extended.insert(extended.end(), rest.begin(), rest.end());
    auto lease = cache.Acquire(
        extended, {}, image ? MovableImages::Make({{6, 2, 9}}) : nullptr, true,
        0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    lease->PreparePrefill(split.size());
    runner->adapter->Append(state.slot, split, split);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), split.size(), false,
                                     SnapshotPurpose::kRetry, split));
    assert(lease->PublishSnapshot(split, lease->Capture(), false));
    lease->PreparePrefill(extended.size());
    runner->adapter->Append(state.slot, rest, rest);
    runner->adapter->Append(state.slot, Tokens{8}, Tokens{8});
    extended.push_back(8);
    (void)lease->Commit({}, {}, extended);
    assert(cache.CachedPrefixTokens(split, nullptr) == split.size());
    Tokens retry{1, 2, 22, 50, 6};
    Context context;
    std::size_t stable = 0;
    assert(cache.AlignToLiveFrontier(retry, context, stable, 4096, true));
    assert(retry == split);
    auto resumed = cache.Acquire(retry, {}, context, true, 0, true);
    assert(resumed->cached_tokens() == split.size());
    resumed->Invalidate();
  }
  // An unchanged retry of a text-only turn whose longer frontier added the
  // session's first image after it: that frontier, live or retained, begins
  // with the prompt's tokens and so covers the retry, and an older
  // frontier's tokens do not replace the prompt's.
  for (const bool retained : {false, true}) {
    ComponentTextCache cache(runner, retained ? 1 : 2, retained ? 1 << 22 : 0,
                             {}, false, 0, retained);
    commit(cache, {1, 2, 20, 21, 50}, 2, nullptr);
    commit(cache, {1, 2, 22, 50, 6, 60, 60, 7}, 7,
           MovableImages::Make({{5, 2, 9}}));
    if (retained) {
      auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
      peer->Invalidate();
    }
    Tokens prompt{1, 2, 22, 50, 6};
    Context context;
    std::size_t stable = 0;
    assert(!cache.AlignToLiveFrontier(prompt, context, stable, 4096, true));
    assert((prompt == Tokens{1, 2, 22, 50, 6}));
  }
  // A stock image replay ignores an adapted frontier, live or retained, that
  // ran its image and covers it, and aligns to the stock text frontier. A
  // stock frontier covering it keeps the retry.
  for (const bool retained : {false, true}) {
    for (const bool foreign : {false, true}) {
      ComponentTextCache cache(runner, retained ? 1 : 2, retained ? 1 << 22 : 0,
                               {}, false, 0, retained);
      const Tokens rendered{1, 2, 22, 50, 6, 60, 60, 7};
      const Context image = MovableImages::Make({{5, 2, 9}});
      auto selection = std::make_shared<ResolvedLora>();
      selection->identity = {21};
      selection->terms = std::make_shared<ext::TextLoraSelection>();
      const RequestLora lora(foreign ? selection : nullptr, image.get());
      auto lease = cache.Acquire(rendered, {}, image, true, 0, true, true, 0,
                                 nullptr, {}, 0, nullptr, true, lora);
      auto& state = dynamic_cast<State&>(lease->state());
      lease->PreparePrefill(rendered.size());
      Tokens frontier = rendered;
      frontier.push_back(8);
      runner->adapter->Append(state.slot, frontier, frontier);
      (void)lease->Commit({}, {}, frontier);
      commit(cache, {1, 2, 20, 21, 50}, 2, nullptr);
      Tokens prompt = rendered;
      Context context = image;
      std::size_t stable = 0;
      assert(cache.AlignToLiveFrontier(prompt, context, stable, 4096, true) ==
             foreign);
      if (!foreign) {
        assert(prompt == rendered);
        continue;
      }
      assert((prompt == Tokens{1, 2, 20, 21, 50, 6, 60, 60, 7}));
      auto resumed = cache.Acquire(prompt, {}, context, true, 0, true);
      assert(resumed->cached_tokens() == 5);
      resumed->Invalidate();
    }
  }
  // Stock alignment keeps upstream's rules. A text-only replay whose tokens
  // begin a stock image frontier is covered by it and keeps its tokens.
  {
    ComponentTextCache cache(runner, 2, 0, {}, false, 0, false);
    commit(cache, {1, 2, 20, 21, 50}, 2, nullptr);
    commit(cache, {1, 2, 22, 50, 6, 60, 60, 7, 8}, 8,
           MovableImages::Make({{5, 2, 9}}));
    Tokens prompt{1, 2, 22, 50, 6, 60, 60, 7};
    Context context;
    std::size_t stable = 0;
    assert(!cache.AlignToLiveFrontier(prompt, context, stable, 4096, false));
    assert((prompt == Tokens{1, 2, 22, 50, 6, 60, 60, 7}));
  }
  // A retained checkpoint borrows the reply edges of a live frontier on its
  // tokens, whatever pixels that frontier ran.
  {
    ComponentTextCache cache(runner, 1, 1 << 22, {});
    const Tokens frontier{1, 60, 60, 2, 20, 42, 50};
    const Context image = MovableImages::Make({{1, 2, 9}});
    commit(cache, frontier, 6, image);
    auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
    peer->Invalidate();
    commit(cache, frontier, 4, MovableImages::Make({{1, 2, 8}}));
    Tokens prompt{1, 60, 60, 2, 20, 50, 6};
    Context context = image;
    std::size_t stable = 0;
    assert(cache.AlignToLiveFrontier(prompt, context, stable, 4096, true));
    assert((prompt == Tokens{1, 60, 60, 2, 20, 42, 50, 6}));
    auto resumed = cache.Acquire(prompt, {}, context, true, 0, true);
    assert(resumed->cached_tokens() == frontier.size());
    resumed->Invalidate();
  }
  // A cold request takes the slot of the older text frontier, not that of a
  // newer image frontier whose only checkpoint predates its image: that
  // frontier's identity at its end applies at the checkpoint too.
  {
    ComponentTextCache cache(runner, 2, 1 << 23, {});
    const Tokens plain(4200, 13);
    Tokens pictured(4200, 14);
    pictured[4160] = pictured[4161] = 60;
    const Context image = MovableImages::Make({{4160, 2, 9}});
    commit(cache, plain, plain.size(), nullptr);
    auto lease = cache.Acquire(pictured, {}, image, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    const Tokens before(pictured.begin(), pictured.begin() + 4000);
    lease->PreparePrefill(before.size());
    runner->adapter->Append(state.slot, before, before);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), before.size(),
                                     false, SnapshotPurpose::kRetry, before));
    assert(lease->PublishSnapshot(before, lease->Capture(), false));
    lease->PreparePrefill(pictured.size());
    const auto after = std::span(pictured).subspan(before.size());
    runner->adapter->Append(state.slot, after, after);
    (void)lease->Commit({}, {}, pictured);
    auto peer = cache.Acquire(Tokens{90, 91}, {}, {}, true, 0, true);
    peer->Invalidate();
    assert(cache.CachedPrefixTokens(plain, nullptr) == 0);
    assert(cache.CachedPrefixTokens(pictured, image.get()) == pictured.size());
  }
}
// Stock requests meet a fixed budget as before adapter selections existed:
// two sessions charge 69,547 bytes, and with a 4 MiB budget less a fixed
// 4,121,324-byte reservation the five-token frontier is retained (3,433
// spare bytes, the least that keeps it), so the retry aligns to it and
// continues from five cached tokens. The figures are 4d83997a's CPU build
// (its cache identity names no GPU architecture) with the pinned toolchain's
// ABI (64-bit Linux, libstdc++), where one more charged stock byte refuses
// the capture. Other ABIs size the charged objects differently; there the
// retry runs without the reservation.
TEST_CASE("StockChargesMeetAFixedBudget") {
  // 50 stands for <|im_end|>; the template trims whitespace before it.
  static const std::map<TextRunnerToken, std::string> pieces{
      {20, "sk"}, {21, "\xC3\xBD"}, {22, "sk\xC3\xBD"}, {50, "<|im_end|>"}};
  class TextRunner final : public Runner {
  public:
    std::vector<TextRunnerToken> Tokenize(
        std::string_view text) const override {
      for (const auto& [token, piece] : pieces)
        if (piece == text)
          return {token};
      return {};
    }
    std::string Decode(std::span<const TextRunnerToken> tokens) const override {
      std::string text;
      for (const auto token : tokens) {
        const auto found = pieces.find(token);
        text += found != pieces.end() ? found->second
                                      : "<" + std::to_string(token) + ">";
      }
      return text;
    }
  };
  using Tokens = std::vector<TextRunnerToken>;
  auto runner = std::make_shared<TextRunner>();
  ComponentTextCache cache(runner, 2, 1 << 22, {});
  auto guard = cache.Acquire(Tokens{77}, {}, {}, true, 0, true);
  auto lease = cache.Acquire(Tokens{1, 2}, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  const Tokens frontier{1, 2, 20, 21, 50};
  lease->PreparePrefill(2);
  runner->adapter->Append(state.slot, frontier, frontier);
  cache::ResourceCharge pressure;
#if defined(__linux__) && defined(__x86_64__) && defined(__GLIBCXX__) && \
    _GLIBCXX_USE_CXX11_ABI && !defined(_GLIBCXX_DEBUG) &&                \
    __SIZEOF_POINTER__ == 8
  // Fill the ledger to the same edge of the budget whatever the stock
  // charges come to. They depend on the device: on gfx1151 the cache
  // identity carries no device_arch line (cache::WithDeviceArch), which saves
  // 60 bytes against a CPU build or another GPU. Any other figure means the
  // stock charges grew.
  constexpr std::uint64_t kCharged = 4'190'871;
  const auto stock = runner->ledger->Snapshot().ram_bytes;
  assert(stock == 69'563 || stock == 69'503);
  pressure = runner->ledger
                 ->Reserve(cache::ResourceCategory::kMetadata, kCharged - stock)
                 .Convert();
#endif
  (void)lease->Commit({}, {}, frontier);
  pressure = {};
  cache.Acquire(Tokens{321, 322}, {}, {}, true, 0, true)->Invalidate();
  guard->Invalidate();
  Tokens retry{1, 2, 22, 50, 6};
  std::shared_ptr<const TextPromptContext> context;
  std::size_t stable = 0;
  assert(cache.AlignToLiveFrontier(retry, context, stable, 4096, false));
  auto resumed = cache.Acquire(retry, {}, context, true, 0, true);
  assert(resumed->cached_tokens() == frontier.size());
  auto& resumed_state = dynamic_cast<State&>(resumed->state());
  const auto tail = std::span(retry).subspan(resumed->cached_tokens());
  resumed->PreparePrefill(retry.size());
  runner->adapter->Append(resumed_state.slot, tail, tail);
  sampling::SamplerState sampler;
  assert(runner->SelectNext(resumed_state, sampler).token == 67'768);
  resumed->Invalidate();
}
// Disk metadata admission is independent of the RAM and disk budgets.
// Account for a fully committed disk-capture pool without allocating its bytes.
TEST_CASE("RamCacheOffAllowsLargeDiskIndexMetadata") {
  class AccountingRunner final : public Runner {
  public:
    mutable cache::ResourceLedger* ledger{};
    mutable cache::ResourceCharge backing;
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& resources, std::size_t ram) const override {
      ledger = &resources;
      auto result = Runner::CreateComponentCacheResources(resources, ram);
      result->commit_backing = [this](std::size_t bytes) {
        backing = ledger->Reserve(cache::ResourceCategory::kBackingFree, bytes)
                      .Convert();
      };
      return result;
    }
  };
  for (const std::size_t ram : {std::size_t{1}, std::size_t{2} << 30}) {
    const TemporaryDirectory temp("gufo-component-off-disk-metadata-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 20};
    auto runner = std::make_shared<AccountingRunner>();
    ComponentTextCache cache(runner, 1, ram, disk, false, 0, false);
    assert(runner->backing.Info().bytes == 512ULL << 20);
    assert(runner->ledger->Limits().staging_bytes ==
           cache::kDefaultDiskStagingBytes);
    const auto before = runner->ledger->Snapshot().ram_bytes;
    auto metadata = runner->ledger->Reserve(cache::ResourceCategory::kMetadata,
                                            128ULL << 20);
    assert(runner->ledger->Snapshot().ram_bytes == before + (128ULL << 20));
    auto payload =
        runner->backing.ReserveBacking(cache::ResourceCategory::kPrivateState)
            .Convert();
    auto pin = payload.PinPersistence();
    assert(runner->ledger->Snapshot().persistence_pinned_bytes == 512ULL << 20);
    auto extra =
        runner->ledger->Reserve(cache::ResourceCategory::kPrivateState, 1)
            .Convert();
    bool rejected = false;
    try {
      auto excess_pin = extra.PinPersistence();
    } catch (const std::bad_alloc&) {
      rejected = true;
    }
    assert(rejected);
  }
}
// With a disk cache the off RAM cache keeps no checkpoint in RAM and commits
// only the backing disk captures copy through.
TEST_CASE("RamCacheOffWithDiskCommitsOnlyStagingBacking") {
  const TemporaryDirectory temp("gufo-component-off-disk-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  class CountingRunner final : public Runner {
  public:
    mutable std::size_t committed{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->commit_backing = [this](std::size_t bytes) {
        committed = bytes;
      };
      resources->committed_backing_bytes = [] { return std::size_t{0}; };
      resources->backing_limit = [] { return "host_reserve"; };
      return resources;
    }
  };
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  std::uint64_t hash;
  {
    auto runner = std::make_shared<CountingRunner>();
    ComponentTextCache cache(runner, 1, 1 << 24, disk, false, 0, false);
    assert(runner->committed != 0 && runner->committed <= 512ULL << 20);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(!lease->TryReserveSnapshot(0, prompt.size(), false,
                                      SnapshotPurpose::kHistory, prompt));
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, prompt, prompt);
    hash = runner->adapter->RecurrentHash(state.slot);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    auto snapshot = lease->Capture();
    assert(snapshot);
    // The capture is queued as soon as it is staged, so its backing returns
    // without waiting for the request to publish it (#1260).
    const auto queued = lease->Metrics().disk_queued_bytes;
    assert(queued > 0);
    // Nothing is retained in RAM; the checkpoint goes to disk alone, and
    // publication queues it no second time.
    assert(lease->PublishSnapshot(prompt, std::move(snapshot), false) == 0);
    assert(lease->Metrics().disk_queued_bytes == queued);
    (void)lease->Commit(prompt, {}, prompt);
  }
  auto runner = std::make_shared<CountingRunner>();
  ComponentTextCache cache(runner, 1, 1, disk, false, 0, false);
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(lease->restored_from_disk() &&
         lease->cached_tokens() == prompt.size());
  auto& state = dynamic_cast<State&>(lease->state());
  assert(runner->adapter->RecurrentHash(state.slot) == hash);
}
// A host that keeps less than its reserve after loading measures a ceiling
// below what the slots already pinned. With the RAM cache on, the load fails
// with the remedies instead of a bare bad_alloc. With it off, the server
// still loads, and the disk cache persists and restores.
TEST_CASE("HostBelowReserveRefusesUnlessRamCacheOff") {
  constexpr std::size_t kPin = 512 << 10;
  const TemporaryDirectory temp("gufo-component-host-short-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  class ShortHostRunner final : public Runner {
  public:
    mutable std::size_t committed{};
    mutable std::vector<cache::ResourceCharge> pins;
    TextRunnerResourceClaim ResourceClaim() const override {
      auto claim = Runner::ResourceClaim();
      // After the slots pinned their buffers, the host has nothing left
      // above its reserve.
      claim.retained_snapshot_capacity_bytes = 0;
      claim.retained_snapshot_ceiling_bytes = 0;
      return claim;
    }
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->stream = [this, &ledger,
                           stream = std::move(resources->stream)] {
        if (!committed)
          pins.push_back(
              ledger.Reserve(cache::ResourceCategory::kMetadata, kPin)
                  .Convert());
        return stream();
      };
      resources->pinned_bytes = [this] { return pins.size() * kPin; };
      resources->commit_backing = [this](std::size_t bytes) {
        committed = bytes;
      };
      return resources;
    }
  };
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  const auto refused = [](const auto& load) {
    try {
      load();
    } catch (const std::runtime_error& error) {
      const std::string message = error.what();
      return message.find("host reserve") != std::string::npos &&
             message.find("--cache-ram-bytes off") != std::string::npos;
    }
    return false;
  };
  for (const bool enabled : {true, false}) {
    // Through the pool, as serving builds it. A host with nothing above its
    // reserve reports a ceiling of 0, also before the slots allocate; the
    // cache's own metadata must still fit to report it, or to serve off.
    const TemporaryDirectory pool_temp("gufo-component-host-zero-test");
    const TextRunnerDiskCacheOptions pool_disk{
        .directory = pool_temp.path().string(),
        .capacity_bytes = 1 << 20,
        .min_checkpoint_step_tokens = 1};
    const TextRunnerRamCacheOptions ram{.capacity_bytes = 1ULL << 30,
                                        .enabled = enabled};
    if (enabled) {
      assert(refused([&] {
        TextRunnerPool pool(std::make_shared<ShortHostRunner>(), 1, pool_disk,
                            ram);
      }));
      continue;
    }
    TextRunnerPool pool(std::make_shared<ShortHostRunner>(), 1, pool_disk, ram);
    auto request = pool.Acquire(prompt);
    Prefill(request);
    assert(Generate(request) != 0);
  }
  // An explicit RAM budget, as in --cache-ram-bytes 1073741824.
  assert(refused([&] {
    ComponentTextCache cache(std::make_shared<ShortHostRunner>(), 1, 1 << 24,
                             disk, false, 0, true);
  }));
  // The same host serves with --cache-ram-bytes off.
  constexpr auto kOff = ComponentTextCache::kOffMetadataBytes;
  std::uint64_t hash;
  {
    auto runner = std::make_shared<ShortHostRunner>();
    ComponentTextCache cache(runner, 1, 0, disk, false, kOff, false);
    assert(!runner->pins.empty());
    // Only the disk-only backing of the off mode, no RAM cache budget.
    assert(runner->committed != 0 && runner->committed <= 512ULL << 20);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, prompt, prompt);
    hash = runner->adapter->RecurrentHash(state.slot);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    auto snapshot = lease->Capture();
    assert(snapshot);
    assert(lease->PublishSnapshot(prompt, std::move(snapshot), false) == 0);
    assert(lease->Metrics().disk_queued_bytes > 0);
    (void)lease->Commit(prompt, {}, prompt);
  }
  auto runner = std::make_shared<ShortHostRunner>();
  ComponentTextCache cache(runner, 1, 0, disk, false, kOff, false);
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(lease->restored_from_disk() &&
         lease->cached_tokens() == prompt.size());
  auto& state = dynamic_cast<State&>(lease->state());
  assert(runner->adapter->RecurrentHash(state.slot) == hash);
}
// An explicit budget the host cannot hold is trimmed, and the cache reports
// what it actually got, which the pool logs as ram_cache_trimmed.
TEST_CASE("TrimmedRamBudgetIsReported") {
  class TrimRunner final : public Runner {
  public:
    TextRunnerResourceClaim ResourceClaim() const override {
      auto claim = Runner::ResourceClaim();
      claim.retained_snapshot_capacity_bytes = 1 << 20;
      claim.retained_snapshot_ceiling_bytes = 2 << 20;
      return claim;
    }
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger, std::size_t ram) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger, ram);
      resources->commit_backing = [](std::size_t) {};
      return resources;
    }
  };
  ComponentTextCache trimmed(std::make_shared<TrimRunner>(), 1, 3 << 20, {},
                             false, 4 << 20, true);
  assert(trimmed.ram_budget() == 2 << 20);
  ComponentTextCache off(std::make_shared<TrimRunner>(), 1, 3 << 20, {}, false,
                         4 << 20, false);
  assert(off.ram_budget() == 0);
}
// A runner with an adjustable claim ceiling that records its cache backing
// commits, for admission tests that do not allocate device memory.
class BorrowAdmissionRunner final : public Runner {
public:
  mutable std::size_t committed{};
  mutable std::size_t commits{};
  std::size_t claim_ceiling{};
  bool report_committed{};
  std::size_t reported_committed{};
  const char* reported_limit{};
  const char* reported_load_limit{};
  bool throw_commit{};
  TextRunnerResourceClaim ResourceClaim() const override {
    auto claim = Runner::ResourceClaim();
    claim.retained_snapshot_ceiling_bytes = claim_ceiling;
    return claim;
  }
  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t ram) const override {
    auto resources = Runner::CreateComponentCacheResources(ledger, ram);
    resources->commit_backing = [this](std::size_t bytes) {
      ++commits;
      committed = bytes;
      if (throw_commit)
        throw std::bad_alloc();
    };
    if (report_committed) {
      resources->committed_backing_bytes = [this] {
        return reported_committed;
      };
      resources->backing_limit = [this]() -> const char* {
        return reported_limit;
      };
      resources->backing_load_limit = [this]() -> const char* {
        return reported_load_limit;
      };
    }
    return resources;
  }
};
// A provider whose backing commits on demand, as HIP does: below the free
// floor the cache starts with nothing committed, and a capture grows the
// backing once host memory rises above the floor.
class DeferredBackingRunner final : public Runner {
public:
  mutable std::size_t capacity{}, committed{}, commits{}, grows{};
  mutable const char* load_limit{};
  static bool CanGrow() {
    return mem::HostAvailableBytes() > mem::HostFreeFloorBytes();
  }
  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t ram) const override {
    auto resources = Runner::CreateComponentCacheResources(ledger, ram);
    const auto allocate = resources->allocate;
    resources->commit_backing = [this](std::size_t budget) {
      ++commits;
      capacity = budget;
      load_limit = CanGrow() ? nullptr : "host_free_floor";
      committed =
          CanGrow() ? std::min(cache::kPreparedBackingBytes, capacity) : 0;
    };
    resources->committed_backing_bytes = [this] { return committed; };
    resources->backing_capacity_bytes = [this] { return capacity; };
    resources->backing_load_limit = [this]() -> const char* {
      return load_limit;
    };
    resources->allocate = [this,
                           allocate](const cache::PayloadRequest& request) {
      if (committed < request.bytes && CanGrow()) {
        committed = std::min(cache::kPreparedBackingBytes, capacity);
        ++grows;
      }
      if (committed < request.bytes)
        throw cache::ResourceExhausted();
      return allocate(request);
    };
    return resources;
  }
};
// Below the free floor the cache loads, warns once that backing is deferred
// and commits nothing; after host headroom rises above the floor a later
// capture grows the backing and succeeds.
TEST_CASE("DeferredBackingWarnsAndRecovers") {
  constexpr std::size_t kBudget = std::size_t{16} << 20;
  constexpr std::size_t kOutstanding = std::size_t{64} << 20;
  constexpr std::uint64_t kFloor = std::uint64_t{8} << 30;
  constexpr std::uint64_t kBelow = kFloor - (std::uint64_t{1} << 30);
  constexpr std::uint64_t kAbove = kFloor + (std::uint64_t{2} << 30);
  auto& ledger = mem::StateLedger::Process();
  const auto previous_grant = ledger.LenderGrantBytes();
  OutstandingStateScope outstanding(kOutstanding);
  auto runner = std::make_shared<DeferredBackingRunner>();
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  const auto capture = [&](ComponentTextCache& cache, bool succeeds) {
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, prompt, prompt);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    bool captured = false;
    try {
      captured = lease->Capture() != nullptr;
    } catch (const cache::ResourceExhausted&) {
    }
    assert(captured == succeeds);
    lease->Invalidate();
  };
  gufo::mem::HostBudgetTesting host(kBelow, kFloor);
  const auto log = CaptureCacheLog([&] {
    ComponentTextCache cache(runner, 1, kBudget, std::nullopt, false, 0, true);
    assert(cache.ram_budget() == kBudget);
    assert(runner->commits == 1 && runner->committed == 0);
    capture(cache, false);
    host.available_bytes = kAbove;
    capture(cache, true);
    assert(runner->committed == kBudget && runner->grows == 1);
  });
  const auto deferred = LogLines(log, "event=backing_deferred");
  assert(deferred.size() == 1);
  assert(deferred[0].find(
             " budget_bytes=" + std::to_string(kBudget) +
             " committed_bytes=0 prepared_bytes=" + std::to_string(kBudget) +
             " borrowable_bytes=" + std::to_string(kOutstanding) +
             " usable_borrow_bytes=0 host_free_floor_bytes=" +
             std::to_string(kFloor) + " reason=host_free_floor ") !=
         std::string::npos);
  assert(deferred[0].find("the cache grows once the host frees memory") !=
         std::string::npos);
  assert(deferred[0].find("--cache-ram-bytes off") != std::string::npos);
  assert(ledger.LenderGrantBytes() == previous_grant);
  assert(ledger.OutstandingBytes() == kOutstanding);
  assert(ledger.BorrowableBytes() == kOutstanding);
  assert(ledger.ChargedBytes() == 0);
}
// Host headroom above the free floor backs borrowed state pages: automatic
// and explicit caches both load, grant no more than that usable borrow, and
// can capture payloads into the backing.
TEST_CASE("BorrowableAdmissionAboveFloorLoads") {
  constexpr std::size_t kOutstanding = std::size_t{64} << 20;
  constexpr std::uint64_t kFloor = std::uint64_t{8} << 30;
  constexpr std::uint64_t kAvailable = kFloor + (std::uint64_t{2} << 30);
  auto& ledger = mem::StateLedger::Process();
  const auto previous_grant = ledger.LenderGrantBytes();
  OutstandingStateScope outstanding(kOutstanding);
  gufo::mem::HostBudgetTesting host(kAvailable, kFloor);
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  const auto capture = [&](Runner& runner, ComponentTextCache& cache) {
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner.adapter->Append(state.slot, prompt, prompt);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    auto snapshot = lease->Capture();
    assert(snapshot);
    lease->Invalidate();
  };
  {
    auto runner = std::make_shared<BorrowAdmissionRunner>();
    std::size_t budget{};
    const auto log = CaptureCacheLog([&] {
      ComponentTextCache cache(runner, 1, 16 << 20, std::nullopt, false, 0,
                               true);
      budget = cache.ram_budget();
      assert(runner->commits == 1 && runner->committed == (16 << 20));
      capture(*runner, cache);
    });
    assert(budget == (16 << 20));
    const auto configured = LogLines(log, "event=configured");
    assert(configured.size() == 1);
    assert(configured[0].find(" capacity_bytes=" + std::to_string(16 << 20) +
                              " ") != std::string::npos);
    assert(configured[0].find(
               " borrowable_bytes=" + std::to_string(kOutstanding) +
               " usable_borrow_bytes=" + std::to_string(kOutstanding) +
               " own_grant_bytes=0") != std::string::npos);
  }
  {
    auto runner = std::make_shared<BorrowAdmissionRunner>();
    std::size_t committed{};
    const auto log = CaptureCacheLog([&] {
      TextRunnerPool pool(runner, 1);
      committed = runner->committed;
      assert(committed == kOutstanding);
      auto request = pool.Acquire(prompt);
      Prefill(request);
      assert(Generate(request) != 0);
      (void)request.Commit();
    });
    assert(committed == kOutstanding);
    const auto configured = LogLines(log, "event=configured");
    assert(configured.size() == 1);
    assert(configured[0].find(
               " borrowable_bytes=" + std::to_string(kOutstanding) +
               " usable_borrow_bytes=" + std::to_string(kOutstanding) +
               " own_grant_bytes=0") != std::string::npos);
  }
  {
    auto runner = std::make_shared<BorrowAdmissionRunner>();
    std::size_t committed{};
    const auto log = CaptureCacheLog([&] {
      TextRunnerPool pool(runner, 1, std::nullopt,
                          {.capacity_bytes = 128ULL << 20});
      committed = runner->committed;
      auto request = pool.Acquire(prompt);
      Prefill(request);
      assert(Generate(request) != 0);
      (void)request.Commit();
    });
    assert(committed == kOutstanding);
    const auto trimmed = LogLines(log, "event=ram_cache_trimmed");
    assert(trimmed.size() == 1);
    assert(trimmed[0].find(" requested_bytes=" + std::to_string(128ULL << 20) +
                           " capacity_bytes=" + std::to_string(kOutstanding)) !=
           std::string::npos);
  }
  assert(ledger.LenderGrantBytes() == previous_grant);
  assert(ledger.OutstandingBytes() == kOutstanding);
  assert(ledger.ChargedBytes() == 0);
}
// With no usable borrow below the free floor, an own host ceiling still
// grants the cache's own share, and it remains its lender grant.
TEST_CASE("OwnCeilingBelowFloorKeepsOwnGrant") {
  constexpr std::size_t kOutstanding = std::size_t{64} << 20;
  constexpr std::size_t kCeiling = std::size_t{4} << 20;
  constexpr std::uint64_t kFloor = std::uint64_t{12} << 30;
  constexpr std::uint64_t kAvailable = std::uint64_t{7} << 30;
  auto& ledger = mem::StateLedger::Process();
  const auto previous_grant = ledger.LenderGrantBytes();
  OutstandingStateScope outstanding(kOutstanding);
  gufo::mem::HostBudgetTesting host(kAvailable, kFloor);
  auto runner = std::make_shared<BorrowAdmissionRunner>();
  runner->claim_ceiling = kCeiling;
  std::size_t budget{};
  const auto log = CaptureCacheLog([&] {
    ComponentTextCache cache(runner, 1, kCeiling, std::nullopt, false, kCeiling,
                             true);
    budget = cache.ram_budget();
    assert(ledger.LenderGrantBytes() == previous_grant + budget);
  });
  assert(budget == kCeiling);
  assert(runner->committed == kCeiling);
  assert(LogLines(log, "event=ram_cache_refused").empty());
  const auto configured = LogLines(log, "event=configured");
  assert(configured.size() == 1);
  assert(configured[0].find(" capacity_bytes=" + std::to_string(kCeiling) +
                            " ") != std::string::npos);
  assert(
      configured[0].find(" borrowable_bytes=" + std::to_string(kOutstanding) +
                         " usable_borrow_bytes=0 own_grant_bytes=" +
                         std::to_string(kCeiling)) != std::string::npos);
  assert(ledger.LenderGrantBytes() == previous_grant);
  assert(ledger.ChargedBytes() == 0);
}
// An explicit pool budget is the upper bound the backing may grow into, so
// borrowable state keeps it even below the free floor; without lending the
// claim ceiling trims it.
TEST_CASE("PoolRamExplicitKeepsRawBorrowable") {
  constexpr std::size_t kCeiling = std::size_t{2} << 20;
  constexpr std::size_t kRequested = std::size_t{8} << 20;
  constexpr std::size_t kOutstanding = std::size_t{64} << 20;
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  auto& ledger = mem::StateLedger::Process();
  const auto previous_grant = ledger.LenderGrantBytes();
  const auto check = [&](std::size_t expected, bool trimmed) {
    const auto log = CaptureCacheLog([&] {
      auto runner = std::make_shared<BorrowAdmissionRunner>();
      runner->claim_ceiling = kCeiling;
      TextRunnerPool pool(runner, 1, std::nullopt,
                          {.capacity_bytes = kRequested});
      assert(runner->committed == expected);
      auto request = pool.Acquire(prompt);
      Prefill(request);
      assert(Generate(request) != 0);
      (void)request.Commit();
    });
    const auto lines = LogLines(log, "event=ram_cache_trimmed");
    if (trimmed) {
      assert(lines.size() == 1);
      assert(lines[0].find(" requested_bytes=" + std::to_string(kRequested) +
                           " capacity_bytes=" + std::to_string(expected)) !=
             std::string::npos);
    } else {
      assert(lines.empty());
    }
  };
  // Without lending there is no borrowable state.
  assert(ledger.BorrowableBytes() == 0);
  check(kCeiling, true);
  {
    constexpr std::uint64_t kFloor = std::uint64_t{8} << 30;
    OutstandingStateScope outstanding(kOutstanding);
    {
      gufo::mem::HostBudgetTesting host(kFloor - (std::uint64_t{1} << 30),
                                        kFloor);
      check(kRequested, false);
    }
    {
      gufo::mem::HostBudgetTesting host(kFloor + (std::uint64_t{1} << 20),
                                        kFloor);
      check(kRequested, false);
    }
  }
  assert(ledger.LenderGrantBytes() == previous_grant);
  assert(ledger.ChargedBytes() == 0);
}
// A provider that committed less than its prepared reserve keeps serving and
// logs one deferred-backing warning naming the load-time reason; a full
// reserve or a provider without committed bytes logs none.
TEST_CASE("DeferredBackingWarningNamesReason") {
  constexpr std::size_t kBudget = std::size_t{2} << 20;
  constexpr std::size_t kCeiling = std::size_t{4} << 20;
  auto& ledger = mem::StateLedger::Process();
  const auto previous_grant = ledger.LenderGrantBytes();
  for (const auto& [committed, reason] :
       {std::pair{std::size_t{0}, "host_reserve"},
        std::pair{std::size_t{0}, "own_share"},
        std::pair{std::size_t{0}, "device_heap_reserve"},
        std::pair{std::size_t{4096}, "host_reserve"}}) {
    auto runner = std::make_shared<BorrowAdmissionRunner>();
    runner->claim_ceiling = kCeiling;
    runner->report_committed = true;
    runner->reported_committed = committed;
    runner->reported_limit = reason;
    runner->reported_load_limit = reason;
    const auto log = CaptureCacheLog([&] {
      ComponentTextCache cache(runner, 1, kBudget, std::nullopt, false, 0,
                               true);
      assert(cache.ram_budget() == kBudget);
    });
    assert(runner->commits == 1);
    const auto deferred = LogLines(log, "event=backing_deferred");
    assert(deferred.size() == 1);
    assert(deferred[0].find(" budget_bytes=" + std::to_string(kBudget) +
                            " committed_bytes=" + std::to_string(committed) +
                            " prepared_bytes=" + std::to_string(kBudget) +
                            " ") != std::string::npos);
    assert(deferred[0].find(" reason=" + std::string(reason) + " ") !=
           std::string::npos);
    assert(deferred[0].find("--cache-ram-bytes off") != std::string::npos);
    assert(LogLines(log, "event=ram_cache_refused").empty());
    assert(LogLines(log, "event=configured").size() == 1);
    assert(ledger.LenderGrantBytes() == previous_grant);
    assert(ledger.ChargedBytes() == 0);
  }
  {
    auto runner = std::make_shared<BorrowAdmissionRunner>();
    runner->claim_ceiling = kCeiling;
    runner->report_committed = true;
    runner->reported_committed = kBudget;
    const auto log = CaptureCacheLog([&] {
      ComponentTextCache cache(runner, 1, kBudget, std::nullopt, false, 0,
                               true);
      assert(cache.ram_budget() == kBudget);
    });
    assert(LogLines(log, "event=backing_deferred").empty());
  }
  {
    auto runner = std::make_shared<BorrowAdmissionRunner>();
    runner->claim_ceiling = kCeiling;
    ComponentTextCache cache(runner, 1, kBudget, std::nullopt, false, 0, true);
    assert(cache.ram_budget() == kBudget);
    assert(runner->commits == 1 && runner->committed == kBudget);
  }
  assert(ledger.LenderGrantBytes() == previous_grant);
  assert(ledger.ChargedBytes() == 0);
}
// An exception after the lender grant is added releases it, so a failed load
// does not leave promised state refinanced for the rest of the process.
TEST_CASE("BackingCommitFailureReleasesLenderGrant") {
  constexpr std::size_t kBudget = std::size_t{2} << 20;
  constexpr std::size_t kCeiling = std::size_t{4} << 20;
  auto& ledger = mem::StateLedger::Process();
  const auto previous_grant = ledger.LenderGrantBytes();
  auto runner = std::make_shared<BorrowAdmissionRunner>();
  runner->claim_ceiling = kCeiling;
  runner->throw_commit = true;
  bool threw = false;
  try {
    ComponentTextCache cache(runner, 1, kBudget, std::nullopt, false, 0, true);
  } catch (const std::bad_alloc&) {
    threw = true;
  }
  assert(threw && runner->commits == 1);
  assert(ledger.LenderGrantBytes() == previous_grant);
  assert(ledger.ChargedBytes() == 0);
}
// With the RAM cache off, a capture within the disk step of a published
// checkpoint has nowhere to go. The cache refuses it at reservation, so no
// caller logs a failed capture. With the RAM cache on it goes to RAM.
TEST_CASE("RamCacheOffRefusesCapturesWithinTheDiskStep") {
  for (const bool enabled : {true, false}) {
    const TemporaryDirectory temp("gufo-component-off-step-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 20};
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 2, 1 << 22, disk, false, 0, enabled);
    std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
    for (int turn = 0; turn < 2; ++turn) {
      auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      const auto tail = std::span(prompt).subspan(lease->cached_tokens());
      runner->adapter->Append(state.slot, tail, tail);
      // The first turn has no checkpoint within the step. The second is nine
      // tokens past one, far inside the default 2048-token step.
      const auto reserved =
          lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                    SnapshotPurpose::kContinuation, prompt);
      assert(reserved == (turn == 0 || enabled));
      if (reserved) {
        // Only the RAM cache retains the capture; off sends it to disk alone.
        const auto retained =
            lease->PublishSnapshot(prompt, lease->Capture(), false);
        assert((retained != 0) == enabled);
      }
      (void)lease->Commit(prompt, {}, prompt);
      prompt.push_back(99);
    }
  }
}
// Inputs whose tokens must be evaluated together, such as images. A span is
// [first, end): positions strictly inside it are not legal stops.
struct SpanContext final : TextPromptContext {
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  std::size_t PrefillStop(std::size_t position, bool up) const override {
    for (const auto& [first, end] : spans)
      if (position > first && position < end)
        return up ? end : first;
    return position;
  }
};
std::shared_ptr<SpanContext> Spans(
    std::vector<std::pair<std::size_t, std::size_t>> spans) {
  auto context = std::make_shared<SpanContext>();
  context->spans = std::move(spans);
  return context;
}
std::vector<TextRunnerToken> SpanPrompt(std::size_t tokens) {
  std::vector<TextRunnerToken> prompt(tokens);
  std::iota(prompt.begin(), prompt.end(), 10);
  return prompt;
}
TEST_CASE("IndivisibleInputsAreNotSplit") {
  using Stops = std::vector<std::size_t>;
  using Context = std::shared_ptr<const TextPromptContext>;
  // Prefill in steps of `budget` and report where the steps ended.
  const auto steps = [](std::size_t tokens, std::size_t budget, Context context,
                        std::size_t alignment = 1, std::size_t stable = 0) {
    auto runner = std::make_shared<Runner>();
    runner->alignment = alignment;
    TextRunnerPool pool(runner, 1);
    auto request = pool.Acquire(SpanPrompt(tokens), sampling::SamplingConfig{},
                                {}, std::move(context), true, stable);
    while (!request.prefill_complete())
      (void)request.Prefill(budget);
    request.Invalidate();
    return runner->pass_ends;
  };
  // A budget stops before an input, and a step starting at one takes it whole.
  assert(steps(20, 3, Spans({{4, 14}})) == Stops({3, 4, 14, 17, 20}));
  assert(steps(20, 3, Spans({{4, 10}, {10, 16}})) ==
         Stops({3, 4, 10, 16, 19, 20}));
  assert(steps(12, 3, Spans({{0, 6}})) == Stops({6, 9, 12}));
  assert(steps(12, 3, Spans({{8, 12}})) == Stops({3, 6, 8, 12}));
  // A budget ending exactly at an input's edges is not moved.
  assert(steps(20, 3, Spans({{5, 8}})) == Stops({3, 5, 8, 11, 14, 17, 20}));
  // No declared spans change no step.
  assert(steps(20, 3, {}) == Stops({3, 6, 9, 12, 15, 18, 20}));
  assert(steps(20, 3, Spans({})) == steps(20, 3, {}));
  // With an alignment a stop is both aligned and outside every input; only
  // the prompt end may be off the alignment.
  assert(steps(42, 6, Spans({{10, 19}}), 4) ==
         Stops({4, 8, 20, 24, 28, 32, 36, 40, 42}));
  assert(steps(42, 64, Spans({{22, 29}}), 4, 30) == Stops({20, 42}));
  assert(steps(42, 64, Spans({}), 4, 30) == Stops({28, 42}));
  // A planned capture inside an input moves before it.
  const auto planned = steps(3000, 4096, {});
  assert(planned.size() > 1);
  const auto capture = planned.front();
  const auto moved = steps(3000, 4096, Spans({{capture - 8, capture + 8}}));
  assert(moved.front() == capture - 8);
  assert(steps(3000, 4096, Spans({{capture, capture + 8}})).front() == capture);
  // The stable boundary lies inside the input: its checkpoint moves before it.
  for (const bool in_pass : {false, true}) {
    auto runner = std::make_shared<Runner>();
    runner->in_pass = in_pass;
    runner->max_in_pass_tail = 16;
    TextRunnerPool pool(runner, 1);
    const auto prompt = SpanPrompt(20);
    const auto spans = Spans({{4, 14}});
    auto first =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, spans, true, 10);
    while (!first.prefill_complete())
      (void)first.Prefill(64);
    assert(runner->pass_ends == (in_pass ? Stops({20}) : Stops({4, 20})));
    assert(runner->in_pass_points == (in_pass ? Stops({4}) : Stops{}));
    (void)first.Commit();
    auto edited = prompt;
    edited[12] += 1000;
    auto second =
        pool.Acquire(edited, sampling::SamplingConfig{}, {}, spans, true, 10);
    assert(second.cached_prompt_tokens() == 4);
    second.Invalidate();
  }
  // A peer's shared prefix ending inside an input stops before the input.
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1);
    auto leader = pool.Acquire(SpanPrompt(1600), sampling::SamplingConfig{}, {},
                               Spans({{900, 1100}}));
    assert(leader.ShareCheckpoint(1000) == 900);
    while (!leader.prefill_complete())
      (void)leader.Prefill(4096);
    assert(runner->pass_ends.front() == 900);
    leader.Invalidate();
  }
  // A checkpoint or live frontier from a prompt without the input cannot
  // resume inside it, even with the same tokens.
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1);
    const auto prompt = SpanPrompt(20);
    auto first =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 10);
    Prefill(first);
    (void)first.Commit();
    auto edited = prompt;
    edited[15] += 1000;
    auto plain =
        pool.Acquire(edited, sampling::SamplingConfig{}, {}, {}, true, 0);
    assert(plain.cached_prompt_tokens() == 10);
    plain.Invalidate();
    auto spanned = pool.Acquire(edited, sampling::SamplingConfig{}, {},
                                Spans({{4, 14}}), true, 0);
    assert(spanned.cached_prompt_tokens() == 0);
    spanned.Invalidate();
  }
  for (const bool spanned : {false, true}) {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1);
    auto history = SpanPrompt(10);
    auto first = pool.Acquire(history);
    Prefill(first);
    history.push_back(Generate(first));
    (void)first.Commit();
    history.resize(30, 7);
    Context context;
    if (spanned)
      context = Spans({{4, 14}});
    auto next =
        pool.Acquire(history, sampling::SamplingConfig{}, {}, context, true, 0);
    assert(next.cached_prompt_tokens() == (spanned ? 0 : 11));
    next.Invalidate();
  }
  // A runner stopping inside an input fails the request.
  {
    class ShortStepRunner final : public Runner {
    public:
      TextPrefillStep Prefill(TextRunnerState& state,
                              std::span<const TextRunnerToken> prompt,
                              std::size_t offset,
                              std::size_t budget) const override {
        return Runner::Prefill(state, prompt, offset,
                               std::min<std::size_t>(budget, 6));
      }
    };
    TextRunnerPool pool(std::make_shared<ShortStepRunner>(), 1);
    auto request = pool.Acquire(SpanPrompt(20), sampling::SamplingConfig{}, {},
                                Spans({{4, 14}}));
    bool failed = false;
    try {
      (void)request.Prefill(64);
    } catch (const std::runtime_error&) {
      failed = true;
    }
    assert(failed);
    request.Invalidate();
  }
  // A hook moving a stop the wrong way fails instead of hanging.
  {
    struct WrongWayContext final : TextPromptContext {
      std::size_t PrefillStop(std::size_t position, bool) const override {
        return position > 4 && position < 14 ? 4 : position;
      }
    };
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1);
    auto request = pool.Acquire(SpanPrompt(20), sampling::SamplingConfig{}, {},
                                std::make_shared<WrongWayContext>());
    bool failed = false;
    try {
      while (!request.prefill_complete())
        (void)request.Prefill(3);
    } catch (const std::logic_error&) {
      failed = true;
    }
    assert(failed);
    request.Invalidate();
  }
}

// An adapter that names its GPU is keyed by that architecture; one that does
// not is keyed by HIP's answer.
TEST_CASE("AdapterNamesItsOwnDevice") {
  class OwnRuntime final : public cache::testing::FakeAdapter {
  public:
    explicit OwnRuntime(std::string arch) : arch_(std::move(arch)) {}
    [[nodiscard]] std::optional<std::string> DeviceArch() const override {
      return arch_;
    }

  private:
    std::string arch_;
  };
  const auto text = [](const cache::Identity& identity) {
    return std::string(identity.begin(), identity.end());
  };
  const OwnRuntime halo("gfx1151"), point("gfx1150"), silent("");
  const auto base = text(halo.CompatibilityIdentity());
  assert(text(OnThisDevice(halo)) == base);
  assert(text(OnThisDevice(point)) == base + "device_arch=gfx1150\n");
  assert(text(OnThisDevice(silent)) == base + "device_arch=unknown\n");
  assert(!cache::testing::FakeAdapter().DeviceArch());
}
