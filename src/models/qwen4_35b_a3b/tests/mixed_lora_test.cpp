// #2109: exercise the registered factors even if the dense GGUF oracle
// cannot read this adapter. Compare every packed row to scalar execution.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/text_lora.hpp>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/runner.hpp"
#include "src/models/qwen4_35b_a3b/kernels/rocm/model_ops.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "tests/support/doctest.hpp"
#include "tests/support/lora_nonfinite.hpp"
#include "tests/support/model_path.hpp"

namespace gufo::models::qwen4exp {
struct LoraTestAccess {
  // The model is shared. Restart the streak and measure sample deltas.
  static void Restart(std::span<const Session::DecodeRequest> requests) {
    Session::CohortPolicy(requests).SkipCycle();
  }
  static auto& Policy(std::span<const Session::DecodeRequest> requests) {
    return Session::CohortPolicy(requests);
  }
  static auto Cycles(std::span<const Session::DecodeRequest> requests) {
    auto& policy = Session::CohortPolicy(requests);
    return policy.CellFor(requests.size(), requests.front().session->Position())
        .cycles;
  }
  static auto Samples(std::span<const Session::DecodeRequest> requests,
                      unsigned drafts = 0) {
    auto& policy = Session::CohortPolicy(requests);
    return policy.CellFor(requests.size(), requests.front().session->Position())
        .samples[drafts];
  }
  static auto& State(Session& session) { return *session.session_; }
  static auto& Executor(Model& model) { return *model.executor_; }
  static bool& MixedDecoded(Model& model) { return model.mixed_decoded_; }
};
namespace rocm {
struct ExecutorTestAccess {
  static auto& Plan(Session& s) { return *s.lora_; }
  static auto Position(const Session& s) { return s.mtp_.position; }
  static bool Drafting(const Session& s, std::size_t position) {
    return s.mtp_.position == position && !s.mtp_.residual_valid;
  }
  static auto Pending(const Session& s) {
    return std::pair{s.gdn_pending_.load(), s.gdn_conv_pending_};
  }
};
}  // namespace rocm
}  // namespace gufo::models::qwen4exp

namespace {
using namespace gufo;
namespace q = models::qwen4exp;
namespace model = models::qwen4_35b_a3b;
using Access = q::rocm::ExecutorTestAccess;
using Exec = q::rocm::Executor;
using Mode = core::SessionMode;
using Session = q::Session;
using Selection = std::shared_ptr<const ext::TextLoraSelection>;

bool Exact(std::span<const float> a, std::span<const float> b) {
  return !a.empty() && a.size() == b.size() &&
         std::ranges::all_of(a, [](float x) { return std::isfinite(x); }) &&
         std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

const char* AdapterPath() {
  const char* path = std::getenv("QWEN4_35B_A3B_MIXED_LORA");
  if (!path || !*path) {
    std::cerr
        << "Set QWEN4_35B_A3B_MIXED_LORA to the SC117 P3 rank-2 F16 adapter\n";
    std::exit(77);
  }
  return path;
}

std::shared_ptr<q::Model> LoadModel() {
  const auto base = testing::ModelPath(
      "qwen4-35b-a3b-q4/UD-Q4_K_XL/"
      "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
      "QWEN4_35B_A3B_MODEL");
  const auto head =
      testing::ModelPath("qwen4-35b-a3b-q4/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
                         "QWEN4_35B_A3B_MTP_MODEL");
  REQUIRE_FALSE(base.empty());
  REQUIRE_FALSE(head.empty());
  std::string error;
  INFO(error);
  q::ModelOptions options;
  options.traits = &model::Traits();
  options.ops = &model::rocm::Ops();
  options.mtp_model_path = head.string();
  options.decode_concurrency = 4;
  auto m = q::Model::Load(base.string(), options, &error);
  REQUIRE(m);
  REQUIRE(m->HasMtp());
  return m;
}

// Load lazily so CTest discovery needs no weights or GPU. A direct run
// reuses the weights but each case owns its registration and sessions.
struct MixedLora {
  static const std::shared_ptr<q::Model>& SharedModel() {
    static const auto loaded = LoadModel();
    return loaded;
  }

  const char* path = AdapterPath();
  const std::shared_ptr<q::Model>& m = SharedModel();
  Exec& exec = q::LoraTestAccess::Executor(*m);
  const ext::TextLoraRegistration reg = m->RegisterLora(path);
  const std::vector<std::int32_t> prompt =
      m->Tokenize("The next line of the poem begins with");
  std::string error;

  Selection Select(float scale) const {
    if (scale == 0)
      return {};
    ext::TextLoraTerm term{reg.handle, scale, {}};
    for (auto rank : reg.ranks)
      term.multipliers.push_back(
          lora::TextLoraMultiplier(scale, reg.alpha, rank));
    return std::make_shared<const ext::TextLoraSelection>(1, term);
  }

  std::unique_ptr<Session> Make(Selection selection,
                                Mode mode = Mode::kSpeculative) {
    auto lane = m->CreateSession(mode, 512, &error);
    REQUIRE(lane);
    lane->InstallLora(selection);
    REQUIRE(lane->Sync(prompt, &error));
    return lane;
  }
};

TEST_CASE_FIXTURE(MixedLora,
                  "Mixed decode registration requires an MTP runner") {
  REQUIRE(reg.mixed_decode);
  for (bool mtp : {false, true}) {
    ext::TextSpeculativeConfig config;
    if (mtp)
      config.backend = ext::TextSpeculativeBackend::kMtp;
    auto runner = q::CreateQwen4expTextRunner(m, 512, config);
    REQUIRE(runner->TextLora());
    CHECK(runner->TextLora()->Register(path).mixed_decode == mtp);
  }
}

TEST_CASE_FIXTURE(MixedLora,
                  "Mixed execution accepts only eligible output pairs") {
  REQUIRE(exec.SupportsMixedLora(*reg.handle));
  const auto& pairs =
      static_cast<const hip::DeviceLoraAdapter&>(*reg.handle).pairs;
  REQUIRE(pairs.size() == reg.ranks.size());
  REQUIRE_FALSE(pairs.empty());
  // Exercise the upload gate without writing another GGUF. The output
  // head would alias a mixer output if checked only modulo kLoraSlots.
  hip::DeviceLoraAdapter candidate;
  candidate.pairs = {pairs.front()};
  REQUIRE(exec.SupportsMixedLora(candidate));
  candidate.pairs.push_back(pairs.front());
  CHECK_FALSE(exec.SupportsMixedLora(candidate));
  candidate.pairs.resize(1);
  auto& pair = candidate.pairs.front();
  pair.rank = 3;
  CHECK_FALSE(exec.SupportsMixedLora(candidate));
  pair.rank = 2;
  pair.site = Exec::OutputLoraSite(m->config().num_layers);
  CHECK_FALSE(exec.SupportsMixedLora(candidate));
  pair.site = Exec::LoraSite(0, Exec::kLoraSharedGate);
  CHECK_FALSE(exec.SupportsMixedLora(candidate));

  std::array<unsigned, 4> sites{};
  for (const auto& pair : pairs) {
    const auto slot = pair.site % Exec::kLoraSlots;
    REQUIRE(slot <= Exec::kLoraRoutedDown);
    REQUIRE(pair.rank == 2);
    ++sites[slot == Exec::kLoraMixerOut
                ? !m->config().IsLinearLayer(pair.site / Exec::kLoraSlots)
                : slot + 1];
  }
  for (auto count : sites)
    CHECK(count > 0);
  std::cout << reg.fingerprint << " recurrent/attention/shared/routed "
            << sites[0] << "/" << sites[1] << "/" << sites[2] << "/" << sites[3]
            << '\n';
}

TEST_CASE_FIXTURE(MixedLora,
                  "Mixed MTP snapshots require the saved selection") {
  INFO(error);
  const auto stock = Make({});
  auto adapted = Make(Select(1));
  REQUIRE_FALSE(Exact(stock->Logits(), adapted->Logits()));
  const auto snapshot = adapted->SaveSnapshot(&error);
  REQUIRE(snapshot);
  auto half = Make(Select(.5F));
  CHECK_FALSE(stock->RestoreSnapshot(*snapshot, &error));
  CHECK_FALSE(half->RestoreSnapshot(snapshot->bytes(), &error));
  REQUIRE(half->InstallLora(Select(1)));
  REQUIRE(half->RestoreSnapshot(snapshot->bytes(), &error));
  REQUIRE(Exact(half->Logits(), adapted->Logits()));
}

TEST_CASE_FIXTURE(MixedLora,
                  "Mixed MTP rows retain their own selection and frontier") {
  INFO(error);
  const auto vocab = m->VocabSize();
  std::size_t compared = 0;
  auto verify = [&](std::vector<Selection> selections,
                    std::vector<unsigned> lengths) {
    const std::array<std::int32_t, 8> chain{64,  78, 925, 8154,
                                            543, 11, 24,  156};
    std::vector<std::unique_ptr<Session>> lanes;
    std::vector<Exec::BatchItem> items;
    for (std::size_t i = 0; i < lengths.size(); ++i) {
      auto& lane = lanes.emplace_back(Make(selections[i]));
      items.push_back({&q::LoraTestAccess::State(*lane),
                       std::span(chain).first(lengths[i]), true});
    }
    REQUIRE(exec.ForwardBatch(items, &error));
    std::vector<std::vector<float>> packed, frontiers;
    unsigned offset = 0;
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& logits = packed.emplace_back(lengths[i] * vocab);
      REQUIRE(
          exec.SelectBatchLogits(offset, lengths[i], logits.data(), &error));
      const auto keep = (lengths[i] + 1) / 2;
      REQUIRE(exec.Rollback(*items[i].session, keep, &error,
                            frontiers.emplace_back(vocab).data()));
      offset += lengths[i];
      items[i].tokens = std::span(chain).last(1);
      items[i].speculative = false;
    }
    REQUIRE(exec.ForwardBatch(items, &error));
    std::vector<float> next(items.size() * vocab);
    for (unsigned i = 0; i < items.size(); ++i)
      REQUIRE(exec.SelectBatchLogits(i, 1, next.data() + i * vocab, &error));
    for (std::size_t i = 0; i < items.size(); ++i) {
      CAPTURE(i);
      auto ref = Make(selections[i], Mode::kAutoregressive);
      for (unsigned r = 0; r < lengths[i]; ++r) {
        REQUIRE(ref->Evaluate(chain[r], &error));
        REQUIRE(Exact(ref->Logits(),
                      std::span(packed[i]).subspan(r * vocab, vocab)));
        compared += vocab;
        if (r + 1 == (lengths[i] + 1) / 2) {
          REQUIRE(Exact(ref->Logits(), frontiers[i]));
          auto replay = Make(selections[i], Mode::kAutoregressive);
          // Replay the kept rows as decode steps, preserving the prefill split.
          for (unsigned j = 0; j <= r; ++j)
            REQUIRE(replay->Evaluate(chain[j], &error));
          REQUIRE(replay->Evaluate(chain.back(), &error));
          REQUIRE(Exact(replay->Logits(),
                        std::span(next).subspan(i * vocab, vocab)));
          compared += 2 * vocab;
        }
      }
    }
  };
  verify({{}, Select(1)}, {1, 1});
  verify({Select(1), {}}, {2, 6});
  verify({{}, Select(1)}, {2, 7});
  verify({Select(1), Select(-.5F)}, {2, 7});
  verify({Select(1), {}, Select(1)}, {2, 7, 4});
  verify({{}, Select(.5F), Select(.5F), Select(1)}, {1, 3, 7, 2});
  // Equal scales need not mean equal per-site multipliers for direct users.
  auto partial = std::make_shared<ext::TextLoraSelection>(*Select(1));
  partial->front().multipliers.front() *= .25F;
  verify({Select(1), partial, {}}, {2, 7, 4});
  // Eight lanes and more rows than one 32-row projection chunk.
  verify(
      {{}, Select(1), Select(.5F), {}, Select(1), Select(1), Select(-.5F), {}},
      {7, 5, 8, 6, 7, 3, 8, 4});
  std::cout << compared << " packed, rollback and continuation logits exact\n";
}

TEST_CASE_FIXTURE(
    MixedLora, "A duplicate handle is rejected before pending state changes") {
  INFO(error);
  const auto stock = Make({});
  auto adapted = Make(Select(1));
  // A second registration of the same file is equivalent for installation,
  // but must not join an already mixed cohort through stock.
  const auto other = m->RegisterLora(path);
  auto distinct = std::make_shared<ext::TextLoraSelection>(*Select(1));
  distinct->front().handle = other.handle;
  auto duplicate = Make(distinct);
  auto& first = q::LoraTestAccess::State(*adapted);
  const std::array<std::int32_t, 2> tokens{101, 103};
  REQUIRE(exec.Forward(first, tokens, 1, nullptr, Exec::ForwardMode::kVerify,
                       &error));
  REQUIRE(exec.Rollback(first, 1, &error));
  const auto pending = Access::Pending(first);
  REQUIRE((pending.first || pending.second));
  const Exec::BatchItem unsupported[]{
      {&first, tokens, true},
      {&q::LoraTestAccess::State(*stock), tokens, true},
      {&q::LoraTestAccess::State(*duplicate), tokens, true}};
  REQUIRE_FALSE(exec.ForwardBatch(unsupported, &error));
  REQUIRE(Access::Pending(first) == pending);
}

TEST_CASE_FIXTURE(MixedLora, "Mixed evaluation rejects a drafterless lane") {
  INFO(error);
  const auto stock = Make({});
  auto adapted = Make(Select(1));
  auto ar = Make({}, Mode::kAutoregressive);
  Session::BatchOutcome refused;
  const Session::AdvanceRequest invalid[]{
      {stock.get(), 101}, {ar.get(), 103}, {adapted.get(), 105, &refused}};
  REQUIRE_FALSE(Session::EvaluateBatch(invalid, &error));
  REQUIRE_FALSE(refused.completed);
  REQUIRE(adapted->Position() == prompt.size());
}

TEST_CASE_FIXTURE(
    MixedLora,
    "An automatic mixed join bounds the new lane and excludes its replay") {
  INFO(error);
  for (int scale : {0, 1}) {
    CAPTURE(scale);
    auto a = Make(Select(scale)), b = Make(Select(1 - scale));
    const auto ids = m->Tokenize("1, 2, 3, 4, 5, 6, 7, 8, 9,");
    REQUIRE(a->Sync(ids, &error));
    sampling::SamplingConfig config;
    config.temperature = 0;
    sampling::SamplerState sa(config), sb(config);
    Session::DecodeResult ra, rb;
    REQUIRE(a->DecodeStep(8, sa, &ra, &error, false));
    const auto previous = ra.tokens;
    const auto before = a->Statistics().drafted;
    Session::DecodeRequest pair[]{{a.get(), 8, &sa, &ra, false},
                                  {b.get(), 8, &sb, &rb, false}};
    if (scale)
      std::swap(pair[0], pair[1]);
    q::LoraTestAccess::Restart(pair);
    const auto cycles = q::LoraTestAccess::Cycles(pair);
    REQUIRE(Session::DecodeBatch(pair, &error));
    REQUIRE(b->Statistics().drafted == 1);
    REQUIRE(a->Statistics().drafted > before);
    CHECK(a->Statistics().drafted - before + b->Statistics().drafted + 2 <=
          1 + q::kMaxMtpDraftTokens);
    CHECK(q::LoraTestAccess::Cycles(pair) == cycles);
    REQUIRE(ra.tokens.size() > 1);
    auto ref = Make(Select(scale), Mode::kAutoregressive);
    REQUIRE(ref->Sync(ids, &error));
    for (auto token : previous)
      REQUIRE(ref->Evaluate(token, &error));
    sampling::SamplerState sr(config);
    Session::DecodeResult rr;
    for (auto token : ra.tokens) {
      REQUIRE(ref->DecodeStep(1, sr, &rr, &error, false));
      CHECK(rr.tokens.front() == token);
    }
    CHECK(Exact(a->Logits(), ref->Logits()));
    for (auto& r : pair)
      r.max_tokens = 2;
    const auto samples = q::LoraTestAccess::Samples(pair, 1);
    REQUIRE(Session::DecodeBatchPlanned(pair, 1, &error));
    CHECK(q::LoraTestAccess::Samples(pair, 1) == samples);
    REQUIRE(Session::DecodeBatchPlanned(pair, 1, &error));
    CHECK(q::LoraTestAccess::Samples(pair, 1) == samples + 1);
  }
}

TEST_CASE_FIXTURE(MixedLora,
                  "Returning solo lanes start a new mixed timing run") {
  INFO(error);
  auto a = Make(Select(1)), b = Make({});
  sampling::SamplingConfig config;
  config.temperature = 0;
  sampling::SamplerState sa(config), sb(config);
  Session::DecodeResult ra, rb;
  REQUIRE(a->DecodeStep(8, sa, &ra, &error, false));
  REQUIRE(b->DecodeStep(8, sb, &rb, &error, false));
  REQUIRE(a->Statistics().drafted > 0);
  REQUIRE(b->Statistics().drafted > 0);
  Session::DecodeRequest pair[]{{a.get(), 8, &sa, &ra, false},
                                {b.get(), 8, &sb, &rb, false}};
  // Leave the previous pair halfway through its two-pass AR check.
  auto& policy = q::LoraTestAccess::Policy(pair);
  const auto saved = policy;
  policy = q::MtpBatchController(model::Traits().mtp_costs());
  for (int i = 0; i < 3; ++i)
    policy.Observe(2, 0, 0, 50.0F);
  for (int i = 0; i < 31; ++i)
    policy.Observe(2, 0, 1, 1.0F);
  policy.Observe(2, 0, 0, 50.0F, false, q::MtpBatchController::Probe::kStart);
  const auto plan = Session::PlanBatch(pair);
  policy = saved;
  REQUIRE(plan.has_value());
  CHECK(*plan > 0);
}

TEST_CASE_FIXTURE(MixedLora,
                  "Clipped mixed plans exclude their pass and replay") {
  INFO(error);
  auto a = Make(Select(1)), b = Make({});
  sampling::SamplingConfig config;
  config.temperature = 0;
  sampling::SamplerState sa(config), sb(config);
  Session::DecodeResult ra, rb;
  Session::DecodeRequest pair[]{{a.get(), 1, &sa, &ra, false},
                                {b.get(), 1, &sb, &rb, false}};
  q::LoraTestAccess::Restart(pair);
  const auto samples = q::LoraTestAccess::Samples(pair, 2);
  for (int i = 0; i < 2; ++i) {
    REQUIRE(Session::DecodeBatchPlanned(pair, 2, &error));
    REQUIRE(ra.tokens.size() == 1);
    REQUIRE(rb.tokens.size() == 1);
    CHECK(q::LoraTestAccess::Samples(pair, 2) == samples);
  }
  for (auto& r : pair)
    r.max_tokens = 3;
  REQUIRE(Session::DecodeBatchPlanned(pair, 2, &error));
  CHECK(q::LoraTestAccess::Samples(pair, 2) == samples);
  REQUIRE(Session::DecodeBatchPlanned(pair, 2, &error));
  CHECK(q::LoraTestAccess::Samples(pair, 2) == samples + 1);
}

TEST_CASE_FIXTURE(MixedLora,
                  "MTP timing skips immediate transitions in both directions") {
  INFO(error);
  // A pair's first cycle back pays for the other cohort's catch-up. Hold
  // width, bin and draft count fixed so only the transition can exclude it.
  for (bool adapted_pair : {false, true}) {
    auto a = Make(adapted_pair ? Select(1) : nullptr);
    auto b = Make(adapted_pair ? Select(1) : nullptr);
    auto c = Make(adapted_pair ? nullptr : Select(1));
    sampling::SamplingConfig config;
    config.temperature = 0;
    sampling::SamplerState sa(config), sb(config), sc(config);
    Session::DecodeResult ra, rb, rc;
    const Session::DecodeRequest requests[]{{a.get(), 1, &sa, &ra, false},
                                            {b.get(), 1, &sb, &rb, false},
                                            {c.get(), 1, &sc, &rc, false}};
    const auto pair = std::span(requests).first(2);
    q::LoraTestAccess::Restart(pair);
    const auto cycle = [&](std::span<const Session::DecodeRequest> batch,
                           unsigned samples) {
      const auto before = q::LoraTestAccess::Samples(batch);
      REQUIRE(Session::DecodeBatchPlanned(batch, 0, &error));
      REQUIRE(q::LoraTestAccess::Samples(batch) == before + samples);
    };
    cycle(pair, 0);
    cycle(pair, 1);
    cycle(requests, 0);
    cycle(requests, 1);
    cycle(pair, 0);
    cycle(pair, 1);
    cycle(requests, 0);
  }
}

TEST_CASE_FIXTURE(MixedLora,
                  "MTP timing follows a chain across an intervening pair") {
  INFO(error);
  // A leaves a multi-row predictor replay behind. While it waits, C+D
  // prime the destination controller at the same width, bin and draft
  // count as A+C. Only the second A+C can measure steady-state work.
  struct Scenario {
    int first, second, peer;
    bool restore = false;
  };
  constexpr Scenario cases[]{{0, 1, 0},       {1, 0, 1},       {0, 0, 1},
                             {0, 1, 0, true}, {1, 0, 1, true}, {0, 1, 1}};
  for (const auto [first, second, peer, restore] : cases) {
    CAPTURE(restore);
    CAPTURE(first);
    CAPTURE(second);
    CAPTURE(peer);
    auto a = Make(Select(first)), b = Make(Select(second));
    auto c = Make(Select(peer)), d = Make(Select(first));
    const auto ids = m->Tokenize("1, 2, 3, 4, 5, 6, 7, 8, 9,");
    REQUIRE(a->Sync(ids, &error));
    REQUIRE(b->Sync(ids, &error));
    sampling::SamplingConfig config;
    config.temperature = 0;
    sampling::SamplerState sa(config), sb(config), sc(config), sd(config);
    Session::DecodeResult ra, rb, rc, rd;
    const Session::DecodeRequest ab[]{{a.get(), 8, &sa, &ra, false},
                                      {b.get(), 3, &sb, &rb, false}};
    const Session::DecodeRequest cd[]{{c.get(), 2, &sc, &rc, false},
                                      {d.get(), 1, &sd, &rd, false}};
    Session::DecodeRequest ac[]{{a.get(), 2, &sa, &ra, false},
                                {c.get(), 1, &sc, &rc, false}};
    if (first == 1)  // The returning lane can also be the second member.
      std::swap(ac[0], ac[1]);
    q::LoraTestAccess::Restart(cd);
    REQUIRE(Session::DecodeBatchPlanned(ab, 2, &error));
    REQUIRE(ra.tokens.size() > 1);
    REQUIRE(Access::Position(q::LoraTestAccess::State(*a)) == ids.size());
    const auto zero = [&](std::span<const Session::DecodeRequest> batch) {
      REQUIRE(Session::PlanBatch(batch) == 0);
      const auto before = q::LoraTestAccess::Samples(batch);
      REQUIRE(Session::DecodeBatchPlanned(batch, 0, &error));
      return q::LoraTestAccess::Samples(batch) - before;
    };
    const auto kept = ra.tokens.size();
    if (restore) {
      auto snapshot = a->SaveSnapshot(&error);
      REQUIRE(snapshot);
      a->Reset();
      REQUIRE(a->RestoreSnapshot(*snapshot, &error));
      REQUIRE(Access::Position(q::LoraTestAccess::State(*a)) == ids.size());
      REQUIRE(a->Position() == ids.size() + kept);
    }
    const auto prime = zero(cd);
    const auto replay = zero(ac);
    REQUIRE(Access::Position(q::LoraTestAccess::State(*a)) ==
            ids.size() + kept);
    const auto clean = zero(ac);
    std::cout << "restore " << restore << " selections " << first << second
              << " -> " << peer << first << " -> " << first << peer << " kept "
              << kept << " samples " << prime << "," << replay << "," << clean
              << '\n';
    CHECK(prime == 0);
    CHECK(replay == 0);
    CHECK(clean == 1);
  }
}

TEST_CASE_FIXTURE(MixedLora,
                  "A restored stock chain keeps stock timing without mixing") {
  INFO(error);
  auto& decoded = q::LoraTestAccess::MixedDecoded(*m);
  const bool saved = decoded;
  for (const bool mixed : {false, true}) {
    CAPTURE(mixed);
    auto a = Make({}), b = Make({});
    const auto ids = m->Tokenize("1, 2, 3, 4, 5, 6, 7, 8, 9,");
    REQUIRE(a->Sync(ids, &error));
    sampling::SamplingConfig config;
    config.temperature = 0;
    sampling::SamplerState sa(config), sb(config);
    Session::DecodeResult ra, rb;
    const Session::DecodeRequest pair[]{{a.get(), 8, &sa, &ra, false},
                                        {b.get(), 8, &sb, &rb, false}};
    q::LoraTestAccess::Restart(pair);
    for (int i = 0; i < 2; ++i)
      REQUIRE(Session::DecodeBatchPlanned(pair, 0, &error));
    REQUIRE(a->DecodeStep(8, sa, &ra, &error, false));
    REQUIRE(ra.tokens.size() > 1);
    const auto snapshot = a->SaveSnapshot(&error);
    REQUIRE(snapshot);
    a->Reset();
    decoded = mixed;
    REQUIRE(a->RestoreSnapshot(*snapshot, &error));
    const auto samples = q::LoraTestAccess::Samples(pair);
    REQUIRE(Session::DecodeBatchPlanned(pair, 0, &error));
    CHECK(q::LoraTestAccess::Samples(pair) == samples + (mixed ? 0 : 1));
  }
  decoded = saved;
}

TEST_CASE_FIXTURE(MixedLora,
                  "Mixed MTP timing skips grammar expansion and its replay") {
  INFO(error);
  auto a = Make(Select(1)), b = Make({}), c = Make({}), d = Make(Select(1));
  sampling::SamplingConfig config;
  config.temperature = 0;
  sampling::SamplerState sa(config), sb(config), sc(config), sd(config);
  Session::DecodeResult ra, rb, rc, rd;
  const Session::DecodeRequest ab[]{{a.get(), 2, &sa, &ra, false},
                                    {b.get(), 2, &sb, &rb, false}};
  const Session::DecodeRequest cd[]{{c.get(), 2, &sc, &rc, false},
                                    {d.get(), 2, &sd, &rd, false}};
  const Session::DecodeRequest ca[]{cd[0], ab[0]};
  const auto one = [&](std::span<const Session::DecodeRequest> batch) {
    const auto before = q::LoraTestAccess::Samples(batch, 1);
    REQUIRE(Session::DecodeBatchPlanned(batch, 1, &error));
    return q::LoraTestAccess::Samples(batch, 1) - before;
  };
  q::LoraTestAccess::Restart(ab);
  REQUIRE(one(ab) == 0);

  // Seed just the JSON opener on A. The grammar supplies the key when
  // the neural draft disagrees. Neither lane can copy from the prompt.
  auto constraint = std::make_shared<sampling::TokenConstraint>();
  constraint->grammar = sampling::JsonConstraint::Compile(
      json::parse(R"({"type":"object","additionalProperties":false,
                      "properties":{"z7v2":{"type":"string"}},"required":["z7v2"]})"),
      true);
  constraint->vocabulary = std::make_shared<sampling::ConstraintVocabulary>(
      m->VocabSize(), [&](std::uint32_t id) {
        return sampling::ConstraintVocabulary::Piece{m->TokenText(id),
                                                     m->IsStopToken(id)};
      });
  config.constraint = constraint;
  sampling::SamplerState key(config);
  const auto prefix = m->Tokenize(R"({"z7v2)");
  REQUIRE(prefix.size() > 2);
  key.DeferSample(prefix.front());
  const Session::DecodeRequest forced[]{
      {a.get(), prefix.size(), &key, &ra, false}, ab[1]};
  REQUIRE(Session::PlanBatch(forced).has_value());
  const auto base = a->Position();
  const auto before = a->Statistics().drafted;
  const auto expanded = one(forced);
  const auto drafts = a->Statistics().drafted - before;
  REQUIRE(drafts > 1);
  REQUIRE(ra.tokens == prefix);
  REQUIRE(Access::Position(q::LoraTestAccess::State(*a)) == base);
  const auto end = a->Position();
  REQUIRE(end == base + prefix.size());

  // C+D prime the very same plan. A must still exclude its deferred rows
  // when it returns without a constraint, then measure the next clean pass.
  auto control = sa;
  const auto prime = one(cd);
  const auto replay = one(ca);
  REQUIRE(Access::Position(q::LoraTestAccess::State(*a)) == end);
  const auto clean = one(ca);
  for (auto* lane : {a.get(), b.get(), c.get(), d.get()})
    REQUIRE(lane->Statistics().lookup == 0);
  std::cout << "grammar drafts=" << drafts << " kept=" << end - base
            << " lookup=0 samples " << expanded << "," << prime << "," << replay
            << "," << clean << '\n';
  CHECK(expanded == 0);
  CHECK(prime == 0);
  CHECK(replay == 0);
  CHECK(clean == 1);

  auto ref = Make(Select(1), Mode::kAutoregressive);
  for (auto token : a->Tokens().first(end).subspan(prompt.size()))
    REQUIRE(ref->Evaluate(token, &error));
  while (ref->Position() < a->Position())
    REQUIRE(ref->DecodeStep(1, control, &ra, &error, false));
  CHECK(std::ranges::equal(ref->Tokens(), a->Tokens()));
  CHECK(Exact(a->Logits(), ref->Logits()));
}

TEST_CASE_FIXTURE(MixedLora,
                  "Cancelling a singleton MTP draft preserves its mixed peer") {
  INFO(error);
  // After shared catch-up only the adapted lane has another predictor
  // body. Cancel inside it, after it has started writing predictor state.
  // A sampled peer keeps the unequal draft budgets out of joint planning.
  // SC117 changes the poem logits and keeps the first counting draft
  // above the batched confidence gate, so a second body actually runs.
  const auto ids = m->Tokenize("1, 2, 3, 4, 5, 6, 7, 8, 9,");
  auto a = Make({}), b = Make(Select(1)), ref = Make({});
  for (auto* lane : {a.get(), b.get(), ref.get()})
    REQUIRE(lane->Sync(ids, &error));
  const std::vector<sampling::TokenId> history(ids.begin(), ids.end());
  sampling::SamplingConfig config;
  config.temperature = 0.7F;
  config.seed = 123;
  sampling::SamplerState sa(config, history);
  auto control = sa;
  config.temperature = 0;
  sampling::SamplerState sb(config, history);
  Session::BatchOutcome oa, ob;
  Session::DecodeResult ra, rb, expected;
  const Session::DecodeRequest requests[]{
      {a.get(), 2, &sa, &ra, false, &oa, 1},
      {b.get(), 3, &sb, &rb, false, &ob, 2}};
  auto& state = q::LoraTestAccess::State(*b);
  const auto epoch = state.MutationEpoch();
  bool interrupted = false;
  b->SetCancellationCheck([&] {
    interrupted = state.MutationEpoch() == epoch + 2 &&
                  Access::Drafting(state, ids.size());
    return interrupted;
  });
  REQUIRE_FALSE(Session::DecodeBatch(requests, &error));
  b->SetCancellationCheck({});
  REQUIRE(interrupted);
  REQUIRE_FALSE(ob.completed);
  REQUIRE(ob.error.find("cancel") != std::string::npos);
  REQUIRE_FALSE(b->IsValid());
  INFO(oa.error);
  REQUIRE(oa.completed);
  REQUIRE(a->IsValid());
  REQUIRE(ref->DecodeStep(2, control, &expected, &error, false, 2, 1));
  REQUIRE_FALSE(ra.tokens.empty());
  REQUIRE(ra.tokens == expected.tokens);
  REQUIRE(Exact(a->Logits(), ref->Logits()));
  REQUIRE(a->DecodeStep(2, sa, &ra, &error, false));
  REQUIRE(ref->DecodeStep(2, control, &expected, &error, false));
  REQUIRE(ra.tokens == expected.tokens);
  REQUIRE(Exact(a->Logits(), ref->Logits()));
}

void CheckFailedLane(MixedLora& fixture, bool cancel) {
  auto& error = fixture.error;
  INFO(error);
  auto a = fixture.Make({}), b = fixture.Make(fixture.Select(1)),
       c = fixture.Make(fixture.Select(.5F));
  auto& state = q::LoraTestAccess::State(*b);
  int polls = 0;
  if (cancel)
    b->SetCancellationCheck([&] { return ++polls >= 12; });
  else
    Access::Plan(state).check_logits = test::PoisonLogit<1>;
  Session::BatchOutcome results[3];
  const Session::AdvanceRequest requests[]{{a.get(), 101, &results[0]},
                                           {b.get(), 102, &results[1]},
                                           {c.get(), 103, &results[2]}};
  REQUIRE_FALSE(Session::EvaluateBatch(requests, &error));
  b->SetCancellationCheck({});
  Access::Plan(state).check_logits = hip::CheckLoraLogits;
  REQUIRE(results[1].error.find(cancel ? "cancel" : "nonfinite") !=
          std::string::npos);
  REQUIRE_FALSE(b->IsValid());
  for (unsigned i : {0U, 2U}) {
    REQUIRE(results[i].completed);
    auto ref = fixture.Make(i ? fixture.Select(.5F) : nullptr);
    REQUIRE(ref->Evaluate(requests[i].token, &error));
    REQUIRE(Exact(ref->Logits(), requests[i].session->Logits()));
    REQUIRE(ref->Evaluate(107, &error));
    REQUIRE(requests[i].session->Evaluate(107, &error));
    REQUIRE(Exact(ref->Logits(), requests[i].session->Logits()));
  }
  b->Reset();
  b->InstallLora(nullptr);
  REQUIRE(b->Sync(fixture.prompt, &error));
  REQUIRE(Exact(b->Logits(), fixture.Make({})->Logits()));
}

TEST_CASE_FIXTURE(MixedLora, "Mixed evaluation isolates nonfinite logits") {
  CheckFailedLane(*this, false);
}

TEST_CASE_FIXTURE(MixedLora, "Mixed evaluation isolates cancellation") {
  CheckFailedLane(*this, true);
}

}  // namespace
