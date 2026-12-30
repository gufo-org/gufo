#include "tests/families/qwen/qwen4exp/mixed_steering_checks.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/runner.hpp"
#include "tests/support/dense_lora_oracle.hpp"
#include "tests/support/lora_nonfinite.hpp"

namespace gufo::models::qwen4exp::testing {
namespace {

using test::dense_lora::BitEqual;
using test::dense_lora::Require;
using Exec = rocm::Executor;
using Kind = ext::TextAdapterKind;
using Mode = core::SessionMode;
using Selection = std::shared_ptr<const ext::TextLoraSelection>;

}  // namespace

void CheckMixedSteering(const std::shared_ptr<Model>& model,
                        const std::filesystem::path& dir,
                        const MixedSteeringAccess& access) {
  auto& m = *model;
  auto& exec = access.executor(m);
  const auto& c = m.config();
  const auto vec = dir / "fixture-steering.gguf";
  const auto ablation =
      m.RegisterSteering(vec.string(), Kind::kSteeringAblation);
  const auto addition =
      m.RegisterSteering(vec.string(), Kind::kSteeringAddition);
  Require(ablation.mixed_decode && addition.mixed_decode,
          "steering registration did not opt into mixed decode");
  for (bool mtp : {false, true}) {
    if (mtp && !m.HasMtp())
      continue;
    ext::TextSpeculativeConfig cfg;
    if (mtp)
      cfg.backend = ext::TextSpeculativeBackend::kMtp;
    auto runner = CreateQwen4expTextRunner(model, 512, cfg);
    Require(runner->TextLora() &&
                runner->TextLora()
                    ->RegisterSteering(vec.string(), Kind::kSteeringAblation)
                    .mixed_decode &&
                runner->TextLora()
                    ->RegisterSteering(vec.string(), Kind::kSteeringAddition)
                    .mixed_decode,
            "runner steering registration did not opt into mixed decode");
  }
  {
    const auto& steers =
        static_cast<const hip::DeviceLoraAdapter&>(*ablation.handle).steers;
    hip::DeviceLoraAdapter bad;
    Require(!exec.SupportsMixedSteering(bad), "empty steering accepted");
    bad.steers = {steers.front()};
    Require(exec.SupportsMixedSteering(bad), "single-site steering rejected");
    bad.steers.push_back(steers.front());
    Require(!exec.SupportsMixedSteering(bad), "duplicate site accepted");
    bad.steers.resize(1);
    bad.pairs.emplace_back();
    Require(!exec.SupportsMixedSteering(bad), "mixed LoRA+steering accepted");
  }
  std::string error;
  const auto prompt = m.Tokenize("The next line of the poem begins with");
  const auto select = [](const ext::TextLoraRegistration& reg, float scale) {
    return scale == 0.0F ? Selection{}
                         : std::make_shared<const ext::TextLoraSelection>(
                               1, ext::TextLoraTerm{reg.handle, scale, {}});
  };
  const auto make = [&](Selection selection,
                        Mode mode = Mode::kAutoregressive) {
    auto s = m.CreateSession(mode, 512, &error);
    Require(bool(s) && (!selection || (s->InstallLora(selection), true)) &&
                s->Sync(prompt, &error),
            error);
    return s;
  };
  // Image layout and snapshot identity gates.
  {
    auto stock = make({}), steered = make(select(ablation, 1.5F)),
         peer = make(select(ablation, 1.5F)), half = make(select(ablation, .5));
    Require(!BitEqual(stock->Logits(), steered->Logits()),
            "steering changed no logits");
    auto& state = access.state(*steered);
    auto& base = access.state(*stock);
    state.PrepareVision(exec.stream());
    const auto snap = steered->SaveSnapshot(&error);
    Require(bool(snap) && !stock->RestoreSnapshot(*snap, &error) &&
                !half->RestoreSnapshot(snap->bytes(), &error) &&
                half->InstallLora(select(ablation, 1.5F)) &&
                half->RestoreSnapshot(snap->bytes(), &error) &&
                BitEqual(half->Logits(), steered->Logits()),
            "mixed steering snapshot identity failed");
    state.RestoreVisionLayout({{{0, 2, 2}}}, exec.stream());
    Exec::LoraBatch exact, reverse;
    Require(exact.Include(state) && exact.Include(access.state(*peer)) &&
                !exact.Include(base) && reverse.Include(base) &&
                !reverse.Include(state),
            "mixed steering did not gate on image layout");
    const Session::AdvanceRequest pair[]{{stock.get(), 101},
                                         {steered.get(), 103}};
    Require(steered->RestoreSnapshot(*snap, &error) &&
                Session::EvaluateBatch(pair, &error),
            error);
  }
  // Exact solo bits across AR EvaluateBatch, fused and unfused ForwardBatch.
  const auto vocab = m.VocabSize();
  const Mode batch_mode =
      m.HasMtp() ? Mode::kSpeculative : Mode::kAutoregressive;
  for (const auto* reg : {&ablation, &addition}) {
    const float s1 = reg == &ablation ? 1.5F : 3.0F;
    const float s2 = reg == &ablation ? -0.5F : -1.5F;
    auto a = make({}), b = make(select(*reg, s1)),
         c_lane = make(select(*reg, s2));
    const Session::AdvanceRequest batch[]{
        {a.get(), 101}, {b.get(), 103}, {c_lane.get(), 105}};
    Require(Session::EvaluateBatch(batch, &error), error);
    for (std::size_t i = 0; i < 3; ++i) {
      auto ref = make(i == 0 ? Selection{} : select(*reg, i == 1 ? s1 : s2));
      Require(ref->Evaluate(batch[i].token, &error) &&
                  BitEqual(ref->Logits(), batch[i].session->Logits()),
              "mixed steering AR EvaluateBatch differed from solo");
    }
  }
  const std::uint32_t fused_cap = c.hc_low_rank <= 256 ? 12U : 8U;
  const auto verify = [&](std::vector<Selection> sels,
                          std::vector<unsigned> lengths) {
    constexpr std::array<std::int32_t, 8> chain{64,  78, 925, 8154,
                                                543, 11, 24,  156};
    const auto run_batch = [&](const std::vector<Selection>& batch_sels) {
      std::vector<std::unique_ptr<Session>> lanes;
      std::vector<Exec::BatchItem> items;
      for (std::size_t i = 0; i < lengths.size(); ++i) {
        const bool spec = lengths[i] > 1;
        auto& lane = lanes.emplace_back(
            make(batch_sels[i], spec ? batch_mode : Mode::kAutoregressive));
        items.push_back(
            {&access.state(*lane), std::span(chain).first(lengths[i]), spec});
      }
      Require(exec.ForwardBatch(items, &error), error);
      std::vector<std::vector<float>> packed, frontiers;
      unsigned offset = 0;
      for (std::size_t i = 0; i < items.size(); ++i) {
        auto& logits = packed.emplace_back(lengths[i] * vocab);
        Require(
            exec.SelectBatchLogits(offset, lengths[i], logits.data(), &error),
            error);
        if (items[i].speculative) {
          Require(exec.Rollback(*items[i].session, (lengths[i] + 1) / 2, &error,
                                frontiers.emplace_back(vocab).data()),
                  error);
        } else {
          frontiers.emplace_back(packed[i]);
        }
        offset += lengths[i];
        items[i].tokens = std::span(chain).last(1);
        items[i].speculative = false;
      }
      Require(exec.ForwardBatch(items, &error), error);
      std::vector<float> next(items.size() * vocab);
      for (unsigned i = 0; i < items.size(); ++i)
        Require(exec.SelectBatchLogits(i, 1, next.data() + i * vocab, &error),
                error);
      return std::tuple{offset, std::move(packed), std::move(frontiers),
                        std::move(next)};
    };
    const auto [total_rows, packed, frontiers, next] = run_batch(sels);
    if (total_rows <= fused_cap) {
      // Fused route: every row stays bit-identical to its solo run.
      for (std::size_t i = 0; i < lengths.size(); ++i) {
        auto ref = make(sels[i]);
        const unsigned keep =
            lengths[i] > 1 ? (lengths[i] + 1) / 2 : lengths[i];
        for (unsigned r = 0; r < lengths[i]; ++r) {
          Require(ref->Evaluate(chain[r], &error) &&
                      BitEqual(ref->Logits(),
                               std::span(packed[i]).subspan(r * vocab, vocab)),
                  "mixed steering fused row differed from solo");
          if (r + 1 == keep) {
            Require(BitEqual(ref->Logits(), frontiers[i]),
                    "mixed steering rollback frontier differed from solo");
            auto replay = make(sels[i]);
            for (unsigned j = 0; j <= r; ++j)
              Require(replay->Evaluate(chain[j], &error), error);
            Require(replay->Evaluate(chain.back(), &error) &&
                        BitEqual(replay->Logits(),
                                 std::span(next).subspan(i * vocab, vocab)),
                    "mixed steering continuation differed from solo");
          }
        }
      }
    } else {
      // Unfused wide route: every row stays bit-identical to a uniform batch
      // of the same shape, proving zero dependence on peers' selections.
      for (std::size_t i = 0; i < lengths.size(); ++i) {
        const auto [u_rows, u_packed, u_frontiers, u_next] =
            run_batch(std::vector<Selection>(lengths.size(), sels[i]));
        (void)u_rows;
        Require(BitEqual(packed[i], u_packed[i]) &&
                    BitEqual(frontiers[i], u_frontiers[i]) &&
                    BitEqual(std::span(next).subspan(i * vocab, vocab),
                             std::span(u_next).subspan(i * vocab, vocab)),
                "mixed steering unfused row depended on peers' selections");
      }
    }
  };
  verify({{}, select(ablation, 1.5F)}, {1, 1});
  verify({select(ablation, 1.5F), {}}, {2, 6});
  verify({{}, select(addition, 3.0F)}, {2, 4});
  verify({{}, select(ablation, 2.0F)}, {5, 7});
  verify({select(addition, 3.0F), select(addition, -1.5F), {}}, {2, 4, 3});
  verify({select(ablation, 1.0F), {}, select(ablation, 2.0F)}, {5, 4, 5});
  verify({select(addition, 2.0F), {}, select(addition, -1.0F)}, {5, 4, 5});
  verify({{},
          select(ablation, 1.0F),
          select(ablation, 0.5F),
          {},
          select(ablation, 2.0F),
          select(ablation, 1.0F),
          select(ablation, -0.5F),
          {}},
         {5, 5, 6, 4, 5, 3, 6, 4});
  // Distinct steering handles fail before mutating pending GDN rollback state.
  {
    auto stock = make({}, batch_mode),
         steered = make(select(ablation, 1.5F), batch_mode),
         other = make(select(addition, 2.0F), batch_mode);
    auto& first = access.state(*steered);
    constexpr std::array<std::int32_t, 2> toks{101, 103};
    Require(exec.Forward(first, toks, 1, nullptr, Exec::ForwardMode::kVerify,
                         &error) &&
                exec.Rollback(first, 1, &error),
            error);
    const auto pending = access.pending(first);
    Require(pending.first || pending.second, "no pending GDN rollback state");
    const Exec::BatchItem bad[]{{&first, toks, true},
                                {&access.state(*stock), toks, true},
                                {&access.state(*other), toks, true}};
    Require(!exec.ForwardBatch(bad, &error) && access.pending(first) == pending,
            "distinct steering handles mutated pending rollback state");
  }
  // Full-head EvaluateBatch nonfinite & cancellation isolation.
  for (bool cancel : {false, true}) {
    auto a = make({}), b = make(select(ablation, 1.5F)),
         peer = make(select(ablation, 0.5F));
    auto& state = access.state(*b);
    int polls = 0;
    if (cancel)
      b->SetCancellationCheck([&] { return ++polls >= 12; });
    else
      access.set_logit_check(state, test::PoisonLogit<1>);
    Session::BatchOutcome out[3];
    const Session::AdvanceRequest reqs[]{{a.get(), 101, &out[0]},
                                         {b.get(), 102, &out[1]},
                                         {peer.get(), 103, &out[2]}};
    Require(!Session::EvaluateBatch(reqs, &error),
            "mixed steering fault succeeded");
    b->SetCancellationCheck({});
    access.set_logit_check(state, hip::CheckLoraLogits);
    Require(
        !b->IsValid() && out[1].error.find(cancel ? "cancel" : "nonfinite") !=
                             std::string::npos,
        "faulted mixed steering lane did not report error");
    for (unsigned i : {0U, 2U}) {
      auto ref = make(i ? select(ablation, 0.5F) : Selection{});
      Require(out[i].completed && ref->Evaluate(reqs[i].token, &error) &&
                  BitEqual(ref->Logits(), reqs[i].session->Logits()) &&
                  ref->Evaluate(107, &error) &&
                  reqs[i].session->Evaluate(107, &error) &&
                  BitEqual(ref->Logits(), reqs[i].session->Logits()),
              "mixed steering fault changed healthy peer");
    }
  }
  // Screened DecodeBatch (PoisonLogit) and screened AR EvaluateBatch (real
  // last-layer NaN in s_.mixed caught before Q8_1 quantization can mask it).
  sampling::SamplingConfig cfg;
  cfg.temperature = 0.0F;
  {
    auto a = make({}), b = make(select(addition, 1.0F)),
         peer = make(select(addition, 0.5F));
    auto& state = access.state(*b);
    access.set_logit_check(state, test::PoisonLogit<1>);
    sampling::SamplerState sa(cfg), sb(cfg), sc(cfg);
    Session::DecodeResult ra, rb, rc;
    Session::BatchOutcome out[3];
    const Session::DecodeRequest reqs[]{
        {a.get(), 1, &sa, &ra, false, &out[0]},
        {b.get(), 1, &sb, &rb, false, &out[1]},
        {peer.get(), 1, &sc, &rc, false, &out[2]}};
    Require(!Session::DecodeBatch(reqs, &error),
            "screened mixed DecodeBatch fault succeeded");
    access.set_logit_check(state, hip::CheckLoraLogits);
    Require(
        !b->IsValid() && out[1].error.find("nonfinite") != std::string::npos,
        "screened mixed DecodeBatch missed nonfinite lane");
    for (unsigned i : {0U, 2U}) {
      auto ref = make(i ? select(addition, 0.5F) : Selection{});
      sampling::SamplerState sr(cfg);
      Session::DecodeResult rr;
      Require(out[i].completed && ref->DecodeStep(1, sr, &rr, &error, false) &&
                  (i == 0 ? ra.tokens : rc.tokens) == rr.tokens &&
                  BitEqual(ref->Logits(), reqs[i].session->Logits()),
              "screened mixed DecodeBatch fault changed healthy peer");
    }
  }
  {
    const auto nan_file = dir / "fixture-steering-nan.gguf";
    test_fixture::GgufBuilder metadata;
    metadata.AddMetadataString("general.architecture", "controlvector");
    const std::array dir_last{test_fixture::FactorFixture{
        "direction." + std::to_string(c.num_layers - 1),
        {c.hidden_size},
        core::GgmlType::kF32,
        {},
        {1e16F}}};
    test_fixture::WriteTextLora(nan_file, std::move(metadata), dir_last, 2459);
    const auto large_add =
        m.RegisterSteering(nan_file.string(), Kind::kSteeringAddition);
    auto stock = make({}), huge = make({});
    access.set_plan(access.state(*huge), m, select(large_add, 1e25F));
    sampling::SamplerState s0(cfg), s1(cfg);
    stock->ExpectSelection(s0, 101);
    huge->ExpectSelection(s1, 102);
    Session::BatchOutcome out[2];
    const Session::AdvanceRequest reqs[]{{stock.get(), 101, &out[0]},
                                         {huge.get(), 102, &out[1]}};
    Require(!Session::EvaluateBatch(reqs, &error) && !out[1].completed &&
                !huge->IsValid() &&
                out[1].error.find("nonfinite") != std::string::npos,
            "screened mixed AR EvaluateBatch missed real s_.mixed NaN");
    Require(exec.ScreenedPass(access.state(*stock)) != 0,
            "mixed steering AR EvaluateBatch did not screen");
    auto ref = make({});
    Require(out[0].completed && ref->Evaluate(101, &error) &&
                BitEqual(ref->Logits(), stock->Logits()),
            "screened mixed AR EvaluateBatch NaN changed stock peer");
  }
  std::cout
      << "mixed steering decode exact across AR, MTP, fused/unfused "
         "widths, image/snapshot/handle gates, and full/screened faults\n";
}

}  // namespace gufo::models::qwen4exp::testing
