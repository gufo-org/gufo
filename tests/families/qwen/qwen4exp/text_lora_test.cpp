// Request adapters on the shared engine, built per model (CMakeLists.txt):
//
//   <model>_text_lora_test MODEL MTP DFLASH2 FIXTURE_DIR [ADAPTER]
//   <model>_text_lora_test --write-only MODEL DIR
//
// Without arguments (CTest) it reads <ENV>_MODEL, <ENV>_MTP_MODEL and
// optionally <ENV>_DFLASH_MODEL and <ENV>_TEXT_LORA, with ENV the model's
// prefix (QWEN4EXP_TEST_MODEL_ENV), and writes the fixtures to a temporary
// directory; it skips when the first two are unset.
//
// Two generated adapters cover every site the model's traits declare. The
// MTP pass checks the FP64 site oracle, the GDN basis and the shared-expert
// gate, replay and snapshot identity across selections, adapted MTP against
// AR, packed and wide verification, lane failure, forced failure cleanup,
// a peer decoding inside an adapted prompt pass, stock graph warm-up after
// adapted work, a checkpoint after a selection change, prefill chunk
// invariance and the refusal of a Hadamard-marked adapter. A model loaded
// with capturing stages checks that each hook reads its projection's input
// rows on every route (1, 40 and 1,025-row passes). The DFlash2 pass
// checks adapted DFlash2 against AR, wide verification and that a failed or
// cancelled lane leaves its neighbours' logits and drafter context intact.
// A model without a DFlash2 drafter takes DFLASH2 as "-": the MTP pass then
// checks the lanes with MTP drafts. ADAPTER adds its own FP64 site check.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/stages.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/cpu_ops.hpp"
#include "tests/support/dense_lora_oracle.hpp"
#include "tests/support/lora_nonfinite.hpp"
#include "tests/support/temporary_directory.hpp"
#include QWEN4EXP_TEST_MODEL_OPS
#include QWEN4EXP_TEST_MODEL_TRAITS

namespace {
// When nonnegative, counts down allocations the size of a selection digest
// (SHA-256) on this thread and fails the one it reaches zero at. Only digest
// sizes, so the HIP runtime's own allocations are left alone.
thread_local int fail_digest_allocation = -1;
}  // namespace
void* operator new(std::size_t size) {
  if (size == 32 && fail_digest_allocation >= 0 &&
      fail_digest_allocation-- == 0)
    throw std::bad_alloc();
  if (void* memory = std::malloc(size ? size : 1))
    return memory;
  throw std::bad_alloc();
}
void operator delete(void* memory) noexcept {
  std::free(memory);
}
void operator delete(void* memory, std::size_t) noexcept {
  std::free(memory);
}

namespace gufo::models::qwen4exp {
struct LoraTestAccess {
  static auto& State(Session& session) { return *session.session_; }
  static auto ChainEstimates(Session& session) {
    auto estimates = Dflash2ChainPrior();
    for (auto& value : estimates)
      value = session.D2ChainCalibration().Estimate(static_cast<float>(value));
    return estimates;
  }
  static auto& Executor(Model& model) { return *model.executor_; }
  static const ModelWeights& Weights(const Model& model) {
    return *model.weights_;
  }
  static double StockD2Rate(const Session& session) {
    return session.d2_rate_.rate();
  }
  static Dflash2Rate AdaptedD2Rate(Session& session) {
    return session.D2Rate();
  }
  // The context a decode cycle starting now observes.
  static std::uint32_t CycleBase(const Session& session) {
    return static_cast<std::uint32_t>(session.tokens_.size());
  }
  // An adapted greedy DFlash2 calibration that expects every draft to fail
  // (all 14 bins), so each adapted cycle falls back to AR after its proposal.
  static void DistrustAdaptedDrafts(Session& session) {
    Distrust(session.D2Calibration());
  }
  // The same for the request's sampled calibration.
  static void DistrustSampledDrafts(Session& session) {
    Distrust(session.d2_cal_sampled_);
  }
  // Copy widths a greedy request widened and then mostly rejected.
  static void SeedCopyState(Session& session) {
    session.copy_rows_ = 9;
    session.copy_streak_ = 1;
    session.copy_trust_ = 0.25F;
  }
  static auto CopyState(const Session& session) {
    return std::tuple{session.copy_rows_, session.copy_streak_,
                      session.copy_trust_};
  }
  static void Distrust(Dflash2Calibration& calibration) {
    constexpr std::array<float, 14> bins{0.05F, 0.15F,  0.25F,  0.35F, 0.45F,
                                         0.55F, 0.65F,  0.75F,  0.85F, 0.92F,
                                         0.96F, 0.985F, 0.995F, 0.999F};
    for (int i = 0; i < 8192; ++i)
      for (const float p : bins)
        calibration.Observe(p, false);
  }
};
}  // namespace gufo::models::qwen4exp

namespace gufo::models::qwen4exp::rocm {
struct ExecutorTestAccess {
  static auto PendingRollback(const Session& s) {
    return std::pair{s.gdn_pending_.load(), s.gdn_conv_pending_};
  }
  // Shapes that ran eagerly once, and captured decode graphs.
  static std::pair<std::size_t, std::size_t> Graphs(const Session& s) {
    return {s.warmed_.size(), s.graphs_.size()};
  }
  // A plan built in the test, outside registration (custom stages).
  static void SetPlan(Session& s, std::unique_ptr<hip::DeviceLoraPlan> plan) {
    s.lora_ = std::move(plan);
  }
  // The pass plan is the first lane's: its check flags every row.
  static void SetLogitCheck(Session& s, decltype(&hip::CheckLoraLogits) check) {
    s.lora_->check_logits = check;
  }
  // One row through Moe with a unit update at the last layer's shared down
  // site: the epilogue's sigmoid gate scales the update with the primal.
  static void CheckSharedGate(Executor& exec) {
    using test::dense_lora::Require;
    const auto& c = exec.config();
    const auto& layer = exec.model_->layers().back();
    std::vector<float> a(c.shared_expert_ff), b(c.hidden_size);
    a[37] = 1;
    b[13] = 64;
    test::DeviceBuffer<float> da(a), db(b), output(c.hidden_size);
    test::dense_lora::Generator gen(3637);
    std::vector<float> x(c.hidden_size);
    for (auto& v : x)
      v = gen.Next() * 0.1F;
    test::DeviceBuffer<float> input(x);
    const auto site =
        Executor::LoraSite(c.num_layers - 1, Executor::kLoraSharedDown);
    hip::DeviceLoraPlan plan;
    plan.sites.resize(c.num_layers * Executor::kLoraSlots);
    plan.sites[site].push_back(
        {{da.data(), db.data(), site, c.shared_expert_ff, c.hidden_size, 1},
         1});
    std::string error;
    auto run = [&](const hip::DeviceLoraPlan* selection) {
      exec.DropReadyQ8();
      exec.pass_lora_ = selection;
      const bool ok = exec.Moe(layer, input.data(), output.data(), 1, &error);
      exec.pass_lora_ = nullptr;
      Require(ok, error);
      HIP_CHECK(hipStreamSynchronize(exec.stream()));
      return output.CopyToHost();
    };
    auto stock = run(nullptr);
    auto active = run(&plan);
    float raw, primal;
    HIP_CHECK(hipMemcpy(&raw, exec.s_.router + c.num_experts, sizeof(raw),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&primal, exec.s_.shexp_up + 37, sizeof(primal),
                        hipMemcpyDeviceToHost));
    const double gate = 1 / (1 + std::exp(-double(raw)));
    const double delta = 64 * primal * gate;
    Require(gate > 0.01 && gate < 0.99 && std::abs(delta) > 1e-6,
            "uninformative shared-down gate");
    Require(std::abs(active[13] - stock[13] - delta) <
                1e-7 + 1e-5 * std::abs(delta),
            "shared-down gate placement");
    active[13] = stock[13];
    Require(test::dense_lora::BitEqual(stock, active),
            "shared-down changed another output");
    std::cout << "shared-down gate=" << gate << " delta=" << delta << "\n";
  }
};
}  // namespace gufo::models::qwen4exp::rocm

namespace {
using namespace gufo;
using namespace test::dense_lora;
using test::DeviceBuffer;
namespace q = models::qwen4exp;
using Exec = q::rocm::Executor;
using Selection = std::shared_ptr<const ext::TextLoraSelection>;
using Mode = core::SessionMode;

q::ModelOptions Options(std::string mtp, std::string dflash) {
  q::ModelOptions options;
  options.max_context = 2048;
  options.mtp_model_path = std::move(mtp);
  options.dflash_model_path = std::move(dflash);
  options.decode_concurrency = 3;
  options.traits = &QWEN4EXP_TEST_MODEL_NS::Traits();
  options.ops = &QWEN4EXP_TEST_MODEL_NS::rocm::Ops();
  return options;
}

// Every trunk layer's mixer output and shared-expert down projection, in
// site order. Names follow the GGUF convention, independently of the binder.
std::vector<Site> Sites(const q::Config& c) {
  std::vector<Site> sites;
  for (unsigned i = 0; i < c.num_layers; ++i) {
    const std::string block = "blk." + std::to_string(i) + ".";
    const bool recurrent = c.IsLinearLayer(i);
    sites.push_back(
        {block + (recurrent ? "ssm_out.weight" : "attn_output.weight"), i,
         recurrent ? c.SsmValueDim() : c.AttentionQDim(), c.hidden_size,
         recurrent, false});
    sites.push_back({block + "ffn_down_shexp.weight", i, c.shared_expert_ff,
                     c.hidden_size, false, true});
  }
  return sites;
}

std::vector<Adapter> Register(q::Model& model,
                              std::span<const std::filesystem::path> files,
                              std::span<const float> scales) {
  std::vector<Adapter> adapters;
  std::string error;
  for (std::size_t i = 0; i < files.size(); ++i) {
    auto original = core::GgufReader::OpenFile(files[i].string(), &error);
    Require(bool(original), error);
    adapters.push_back({std::move(original),
                        model.RegisterLora(files[i].string()), scales[i]});
  }
  return adapters;
}

void CheckSiteOracle(q::Model& model, std::span<const Site> sites,
                     std::span<const Adapter> adapters) {
  std::unique_ptr<hip::DeviceLoraPlan> plan, retired;
  hip::DeviceLoraPlan::Install(plan, retired, model.LoraModel(),
                               model.config().num_layers * Exec::kLoraSlots,
                               Select(adapters));
  CheckSites(*plan, sites, adapters);
}

void CheckRecurrentBasis(q::Model& model, std::span<const Site> sites,
                         std::span<const Adapter> adapters) {
  const auto& c = model.config();
  std::unique_ptr<hip::DeviceLoraPlan> plan, retired;
  hip::DeviceLoraPlan::Install(plan, retired, model.LoraModel(),
                               c.num_layers * Exec::kLoraSlots,
                               Select(adapters));
  const unsigned keys = c.ssm_num_k_heads, heads = c.ssm_num_v_heads,
                 dim = c.ssm_head_dim, inner = heads * dim;
  const auto row = MakeGdnOracleRow(
      keys, heads, dim, [](double x) { return 1 / (1 + std::exp(-x)); });
  std::vector<float> taps(row.qkv.size() * 4);
  for (std::size_t ch = 0; ch < row.qkv.size(); ++ch)
    taps[ch * 4 + 3] = 1;
  DeviceBuffer<float> input(row.qkv), g(row.gate), weights(taps),
      ab(std::vector<float>(2 * heads)), decay(std::vector<float>(heads, -1)),
      dt(std::vector<float>(heads, 0)), nw(std::vector<float>(dim, 1)),
      conv(std::vector<float>(3 * row.qkv.size())), scratch(5 * row.qkv.size()),
      rec(std::vector<float>(heads * dim * dim)), qn(keys * dim),
      kn(keys * dim), raw(inner), gated(inner);
  Require(q::rocm::GatedDeltaNet(
              input.data(), row.qkv.size(), g.data(), inner, ab.data(),
              weights.data(), decay.data(), dt.data(), nw.data(), conv.data(),
              scratch.data(), qn.data(), kn.data(), raw.data(), rec.data(),
              gated.data(), nullptr, {}, {}, 1, keys, heads, dim, 4, true,
              false, 1e-6F, nullptr),
          "GDN launch");
  const auto site =
      std::ranges::find_if(sites, [](const Site& s) { return s.recurrent; });
  CheckGdnUpdate(*plan, *site, adapters, row, gated.data());
}

// Copies one trunk layer's mixer output (after its adapter update) and
// shared-expert output rows (before the epilogue's gate) on every pass that
// reaches it; a later pass overwrites them.
class CaptureStages final : public ext::qwen::qwen4exp::Stages {
public:
  [[nodiscard]] std::uint32_t Hooks() const override {
    return ext::qwen::qwen4exp::kNoDecodeGraphs |
           ext::qwen::qwen4exp::kReduceOutputs;
  }
  bool ReduceOutput(const ext::qwen::qwen4exp::StageContext& ctx, float* out,
                    std::uint32_t rows, std::uint32_t cols,
                    ext::qwen::qwen4exp::StageOutputKind kind) override {
    if (kind == ext::qwen::qwen4exp::StageOutputKind::kMixer &&
        ctx.layer.index() == layer)
      Copy(mixer, out, rows, cols);
    return true;
  }
  bool MoeFfn(const ext::qwen::qwen4exp::StageContext& ctx,
              const ext::qwen::qwen4exp::MoeRouting& routing, const float* x,
              float* out) override {
    if (!ctx.defaults.MoeFfn(ctx, routing, x, out))
      return false;
    if (ctx.layer.index() == layer)
      Copy(shared, routing.scratch.shared_out, ctx.n_tokens, hidden);
    return true;
  }
  struct Rows {
    std::vector<float> values;
    std::uint32_t rows{0};
  };
  std::uint32_t layer{0}, hidden{0};
  Rows mixer, shared;

private:
  static void Copy(Rows& to, const float* from, std::uint32_t rows,
                   std::uint32_t cols) {
    to.rows = rows;
    to.values.resize(static_cast<std::size_t>(rows) * cols);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(to.values.data(), from,
                        to.values.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
  }
};

// Each hook reads the rows its projection read, on every route: a plan whose
// factor rows are rows o' of the projection's own base weight W, written to
// columns o, adds m * (W x)[o'] = m * stock[o'] there. The stock output is the
// oracle for A x, so the check needs no knowledge of the buffer the hook
// reads. One site per adapted run, at the first layer of each projection
// kind and weight type; 1-row decode, 40-row and 1,025-row prompts cover the
// vector, matrix and F16 epilogue routes. Upstream rows are stock, and the
// adapted base route may differ in rounding only.
void CheckHookInputs(const std::string& path) {
  auto owned = std::make_unique<CaptureStages>();
  auto& capture = *owned;
  std::string error;
  auto m =
      q::Model::Load(path, Options({}, {}), std::move(owned), nullptr, &error);
  Require(bool(m), error);
  const auto& c = m->config();
  const auto& weights = q::LoraTestAccess::Weights(*m);
  capture.hidden = c.hidden_size;
  struct Probe {
    std::uint32_t layer;
    Exec::LoraSlot slot;
    const q::TensorRef* w;
    std::string kind;
  };
  std::vector<Probe> probes;
  std::vector<std::string> seen;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& l = weights.layers[il];
    for (const auto& [slot, w, kind] :
         {std::tuple{Exec::kLoraMixerOut, l.linear ? &l.ssm_out : &l.attn_out,
                     std::string(l.linear ? "ssm_out" : "attn_output")},
          std::tuple{Exec::kLoraSharedDown, &l.shexp_down,
                     std::string("ffn_down_shexp")}}) {
      const auto key = kind + "/" + std::to_string(static_cast<int>(w->type));
      if (std::ranges::find(seen, key) != seen.end())
        continue;
      seen.push_back(key);
      probes.push_back({il, slot, w, kind});
    }
  }
  const auto text = m->Tokenize(
      "Lanterns swung over the harbour while the night shift counted crates. ");
  std::vector<std::int32_t> prompt;
  while (prompt.size() < 1025)
    prompt.insert(prompt.end(), text.begin(), text.end());
  prompt.resize(1025);
  constexpr std::uint32_t kRank = 8;
  constexpr float kMultiplier = 8;
  // Runs the case on a fresh session and returns the captured rows of
  // `slot` at the capture layer; a plan is installed before the measured
  // pass only.
  const auto run = [&](std::size_t rows, Exec::LoraSlot slot,
                       std::unique_ptr<hip::DeviceLoraPlan> plan) {
    auto session = m->CreateSession(Mode::kAutoregressive, 2048, &error);
    Require(bool(session), error);
    auto& state = q::LoraTestAccess::State(*session);
    if (rows == 1) {
      Require(session->Sync(std::span(prompt).first(40), &error), error);
      q::rocm::ExecutorTestAccess::SetPlan(state, std::move(plan));
      Require(session->Evaluate(prompt[40], &error), error);
    } else {
      q::rocm::ExecutorTestAccess::SetPlan(state, std::move(plan));
      Require(session->Sync(std::span(prompt).first(rows), &error), error);
    }
    auto& got = slot == Exec::kLoraMixerOut ? capture.mixer : capture.shared;
    Require(got.rows == rows, "capture saw " + std::to_string(got.rows) +
                                  " rows, expected " + std::to_string(rows));
    return got.values;
  };
  double worst = 0;
  for (const auto& probe : probes) {
    capture.layer = probe.layer;
    const auto& w = *probe.w;
    Require(w.rows == c.hidden_size, probe.kind + " output width");
    // Factor rows o'_k of W, written to columns o_k: rank kRank.
    std::vector<float> a(kRank * w.cols), b(c.hidden_size * kRank);
    std::array<std::uint32_t, kRank> source{}, target{};
    for (std::uint32_t k = 0; k < kRank; ++k) {
      source[k] = (3 + 131 * k) % c.hidden_size;
      target[k] = (7 + 389 * k) % c.hidden_size;
      q::cpu::DequantizeRow(w, 0, source[k], a.data() + k * w.cols);
      b[target[k] * kRank + k] = 1;
    }
    DeviceBuffer<float> da(a), db(b);
    const auto site = Exec::LoraSite(probe.layer, probe.slot);
    for (const std::size_t rows : {1U, 40U, 1025U}) {
      const auto stock = run(rows, probe.slot, nullptr);
      auto plan = std::make_unique<hip::DeviceLoraPlan>();
      plan->sites.resize(c.num_layers * Exec::kLoraSlots);
      plan->sites[site].push_back(
          {{da.data(), db.data(), site, static_cast<std::uint32_t>(w.cols),
            c.hidden_size, kRank},
           kMultiplier});
      const auto adapted = run(rows, probe.slot, std::move(plan));
      double error_sq = 0, expected_sq = 0;
      for (std::size_t r = 0; r < rows; ++r)
        for (std::uint32_t o = 0; o < c.hidden_size; ++o) {
          const std::size_t i = r * c.hidden_size + o;
          double expected = 0;
          for (std::uint32_t k = 0; k < kRank; ++k)
            if (target[k] == o)
              expected =
                  kMultiplier *
                  static_cast<double>(stock[r * c.hidden_size + source[k]]);
          const double delta = static_cast<double>(adapted[i]) - stock[i];
          error_sq += (delta - expected) * (delta - expected);
          expected_sq += expected * expected;
        }
      const double relative = std::sqrt(error_sq / expected_sq);
      Require(std::isfinite(relative) && expected_sq > 0,
              probe.kind + " uninformative hook probe");
      std::cout << "hook " << probe.kind << " layer " << probe.layer << " type "
                << static_cast<int>(w.type) << " rows " << rows
                << " relative error " << relative << "\n";
      worst = std::max(worst, relative);
      Require(relative < 0.05, "hook of " + probe.kind + " at layer " +
                                   std::to_string(probe.layer) + " (" +
                                   std::to_string(rows) +
                                   " rows) did not read its projection input");
    }
  }
  std::cout << "hook inputs: " << probes.size() << " sites x 3 routes, worst "
            << worst << " limit 0.05\n";
}

// Greedy tokens; `logits` collects the frontier logits after every step.
std::vector<std::int32_t> Greedy(q::Session& session, std::size_t count,
                                 std::string& error,
                                 std::vector<float>* logits = nullptr) {
  sampling::SamplingConfig config;
  config.temperature = 0;
  config.seed = 31;
  sampling::SamplerState sampler(config);
  std::vector<std::int32_t> result;
  while (result.size() < count) {
    q::Session::DecodeResult step;
    Require(session.DecodeStep(count - result.size(), sampler, &step, &error,
                               false),
            error);
    Require(!step.tokens.empty(), "empty decode step");
    result.insert(result.end(), step.tokens.begin(), step.tokens.end());
    if (logits)
      logits->insert(logits->end(), session.Logits().begin(),
                     session.Logits().end());
  }
  return result;
}

// Greedy steps on both sessions in turn: each step must commit the same
// tokens, draft and accept as many and leave byte-equal logits.
void Lockstep(q::Session& a, q::Session& b, std::size_t count,
              std::string& error, const std::string& what,
              float temperature = 0) {
  sampling::SamplingConfig config;
  config.temperature = temperature;
  config.seed = 31;
  sampling::SamplerState sa(config), sb(config);
  for (std::size_t done = 0; done < count;) {
    const auto before_a = a.Statistics(), before_b = b.Statistics();
    q::Session::DecodeResult ra, rb;
    Require(a.DecodeStep(count - done, sa, &ra, &error, false) &&
                b.DecodeStep(count - done, sb, &rb, &error, false),
            error);
    Require(!ra.tokens.empty() && ra.tokens == rb.tokens &&
                a.Statistics().drafted - before_a.drafted ==
                    b.Statistics().drafted - before_b.drafted &&
                a.Statistics().accepted - before_a.accepted ==
                    b.Statistics().accepted - before_b.accepted &&
                BitEqual(a.Logits(), b.Logits()),
            what);
    done += ra.tokens.size();
  }
}

// A wide copy verification kept to a prefix equals scalar decoding.
void CheckWide(q::Model& m, const Selection& selected,
               std::span<const std::int32_t> prefix) {
  std::string error;
  auto wide = m.CreateSession(Mode::kSpeculative, 2048, &error);
  auto scalar = m.CreateSession(Mode::kAutoregressive, 2048, &error);
  Require(wide && scalar, error);
  for (auto* session : {wide.get(), scalar.get()}) {
    session->InstallLora(selected);
    Require(session->Sync(prefix, &error), error);
  }
  auto& exec = q::LoraTestAccess::Executor(m);
  auto& state = q::LoraTestAccess::State(*wide);
  std::array<int32_t, 12> chain{64, 78,  925, 8154, 543, 11,
                                24, 156, 399, 8270, 371, 911};
  constexpr unsigned keep = 9;
  std::vector<float> frontier(m.VocabSize()), next(m.VocabSize());
  Require(exec.ForwardWide(state, chain, &error) &&
              exec.SelectBatchLogits(0, chain.size(), nullptr, &error) &&
              exec.Rollback(state, keep, &error, frontier.data()),
          error);
  for (auto token : std::span(chain).first(keep))
    Require(scalar->Evaluate(token, &error), error);
  Require(state.position() == scalar->Position() &&
              BitEqual(frontier, scalar->Logits()),
          "wide kept frontier differs");
  int32_t token = 170;
  Require(exec.Forward(state, {&token, 1}, 1, next.data(),
                       Exec::ForwardMode::kDecode, &error) &&
              scalar->Evaluate(token, &error) &&
              BitEqual(next, scalar->Logits()),
          "wide rollback continuation differs");
  std::cout << "wide verification of " << chain.size() << " rows exact\n";
}

void CheckReplay(q::Model& m, const Selection& selected) {
  std::string error;
  const auto make = [&](Mode mode) {
    auto session = m.CreateSession(mode, 2048, &error);
    Require(bool(session), error);
    return session;
  };
  auto slot = make(Mode::kAutoregressive);
  auto prefix = m.Tokenize("List the first five planets in order.");
  Require(slot->Sync(prefix, &error), error);
  const std::vector<float> stock(slot->Logits().begin(), slot->Logits().end());
  auto stock_snapshot = slot->SaveSnapshot(&error);
  Require(bool(stock_snapshot), error);
  Require(slot->InstallLora(selected) && slot->Logits().empty() &&
              !slot->RestoreSnapshot(*stock_snapshot, &error) &&
              !slot->RestoreSnapshot(stock_snapshot->bytes(), &error),
          "accepted stock frontier under adapter");
  Require(slot->Sync(prefix, &error), error);
  Require(!BitEqual(stock, slot->Logits()), "active prefill equals stock");
  auto adapted_snapshot = slot->SaveSnapshot(&error);
  Require(bool(adapted_snapshot), error);
  const std::vector<float> adapted(slot->Logits().begin(),
                                   slot->Logits().end());
  Require(!slot->InstallLora(
              std::make_shared<const ext::TextLoraSelection>(*selected)) &&
              BitEqual(adapted, slot->Logits()) &&
              slot->RestoreSnapshot(*adapted_snapshot, &error),
          "equivalent selection lost its adapted frontier");
  auto extension = prefix;
  extension.push_back(123);
  auto check_extension = [&](Selection selection) {
    auto fresh = make(Mode::kAutoregressive);
    fresh->InstallLora(selection);
    Require(fresh->Sync(prefix, &error) && slot->Sync(prefix, &error) &&
                BitEqual(fresh->Logits(), slot->Logits()),
            "switched prefix differs");
    Require(fresh->Sync(extension, &error) && slot->Sync(extension, &error) &&
                BitEqual(fresh->Logits(), slot->Logits()),
            "switched extension differs");
  };
  check_extension(selected);
  slot->InstallLora(nullptr);
  Require(!slot->RestoreSnapshot(*adapted_snapshot, &error) &&
              !slot->RestoreSnapshot(adapted_snapshot->bytes(), &error),
          "accepted adapted frontier under stock");
  check_extension(nullptr);
  Require(slot->RestoreSnapshot(*stock_snapshot, &error) &&
              BitEqual(stock, slot->Logits()),
          error);
  slot->InstallLora(selected);
  Require(slot->RestoreSnapshot(adapted_snapshot->bytes(), &error), error);
  adapted_snapshot.reset();
  stock_snapshot.reset();
  auto mtp = make(Mode::kSpeculative);
  mtp->InstallLora(selected);
  Require(mtp->Sync(prefix, &error), error);
  Require(Greedy(*slot, 24, error) == Greedy(*mtp, 24, error),
          "adapted AR and MTP tokens differ");
  Require(mtp->Statistics().drafted > 0, "MTP did not propose any tokens");
  {
    const auto sampled = [&](bool interleaved) {
      auto active = make(Mode::kSpeculative);
      active->InstallLora(selected);
      Require(active->Sync(prefix, &error), error);
      auto peer = make(Mode::kSpeculative);
      Require(
          peer->Sync(m.Tokenize("Write two unusual names for a lighthouse."),
                     &error),
          error);
      sampling::SamplingConfig config;
      config.temperature = 0.8F;
      config.seed = 4103;
      sampling::SamplerState sampler(config), other(config);
      std::vector<int32_t> ids;
      while (ids.size() < 24) {
        q::Session::DecodeResult step, noise;
        if (interleaved)
          Require(peer->DecodeStep(4, other, &noise, &error, false), error);
        Require(active->DecodeStep(24 - ids.size(), sampler, &step, &error,
                                   false) &&
                    !step.tokens.empty(),
                error);
        ids.insert(ids.end(), step.tokens.begin(), step.tokens.end());
      }
      Require(active->Statistics().drafted > 0,
              "sampled replay did not propose");
      return ids;
    };
    Require(sampled(false) == sampled(true),
            "seeded MTP changed under interleaving");
  }
  slot->Reset();
  int polls = 0;
  bool pending = false;
  const auto stream = q::LoraTestAccess::Executor(m).stream();
  slot->SetCancellationCheck([&] {
    pending = ++polls >= 12 && hipStreamQuery(stream) == hipErrorNotReady;
    return pending;
  });
  auto long_prefix = prefix;
  while (long_prefix.size() < 128)
    long_prefix.insert(long_prefix.end(), prefix.begin(), prefix.end());
  Require(!slot->Sync(long_prefix, &error) && pending &&
              error.find("cancel") != std::string::npos,
          "expected cancellation with active prefill queued");
  slot->SetCancellationCheck({});
  slot->Reset();
  slot->InstallLora(nullptr);
  Require(slot->Sync(prefix, &error) && BitEqual(stock, slot->Logits()),
          "cancelled slot changed stock logits");
  std::cout << "24 greedy tokens exact, accepted/drafted "
            << mtp->Statistics().accepted << "/" << mtp->Statistics().drafted
            << "; stock reuse exact\n";

  CheckWide(m, selected, prefix);
  for (int bad : {0, 1}) {
    auto reference = make(Mode::kAutoregressive);
    auto a = make(Mode::kAutoregressive), b = make(Mode::kAutoregressive);
    for (auto* session : {a.get(), b.get(), reference.get()}) {
      session->InstallLora(selected);
      Require(session->Sync(prefix, &error), error);
    }
    q::Session::BatchOutcome outcomes[2];
    q::Session::AdvanceRequest requests[]{{a.get(), 101, &outcomes[0]},
                                          {b.get(), 103, &outcomes[1]}};
    q::rocm::ExecutorTestAccess::SetLogitCheck(
        q::LoraTestAccess::State(*a),
        bad == 0 ? test::PoisonLogit<0> : test::PoisonLogit<1>);
    Require(!q::Session::EvaluateBatch(requests, &error),
            "nonfinite batch succeeded");
    q::rocm::ExecutorTestAccess::SetLogitCheck(q::LoraTestAccess::State(*a),
                                               hip::CheckLoraLogits);
    const auto& good = requests[1 - bad];
    Require(!requests[bad].session->IsValid() &&
                outcomes[bad].error.find("nonfinite") != std::string::npos &&
                outcomes[1 - bad].completed &&
                reference->Evaluate(good.token, &error) &&
                BitEqual(reference->Logits(), good.session->Logits()),
            "nonfinite lane affected its peer");
    Require(
        reference->Evaluate(112, &error) &&
            good.session->Evaluate(112, &error) &&
            good.session->Position() == reference->Position() &&
            std::ranges::equal(reference->Tokens(), good.session->Tokens()) &&
            BitEqual(reference->Logits(), good.session->Logits()),
        "healthy lane continuation differs");
  }

  std::array<std::vector<std::int32_t>, 3> proposals{
      {{64, 78}, {925, 8154, 543, 11, 24, 156, 399}, {8270, 371, 911, 17}}};
  std::array<std::string_view, 3> prompts{"Red and blue",
                                          "Line one. Line two. Line three.",
                                          "A set of four elements:"};
  std::vector<std::unique_ptr<q::Session>> lanes;
  std::vector<Exec::BatchItem> batch;
  std::vector<float> expected;
  for (std::size_t i = 0; i < proposals.size(); ++i) {
    auto prompt = m.Tokenize(prompts[i]);
    auto ref = make(Mode::kAutoregressive);
    auto& lane = lanes.emplace_back(make(Mode::kSpeculative));
    ref->InstallLora(selected);
    lane->InstallLora(selected);
    Require(ref->Sync(prompt, &error) && lane->Sync(prompt, &error), error);
    for (auto token : proposals[i]) {
      Require(ref->Evaluate(token, &error), error);
      expected.insert(expected.end(), ref->Logits().begin(),
                      ref->Logits().end());
    }
    batch.push_back({&q::LoraTestAccess::State(*lane), proposals[i], true});
  }
  auto& exec = q::LoraTestAccess::Executor(m);
  Require(exec.ForwardBatch(batch, &error), error);
  std::vector<float> actual(expected.size());
  std::size_t offset = 0;
  for (const auto& proposal : proposals) {
    Require(
        exec.SelectBatchLogits(offset, proposal.size(),
                               actual.data() + offset * m.VocabSize(), &error),
        error);
    offset += proposal.size();
  }
  Require(BitEqual(actual, expected),
          "packed verification logits differ from scalar lanes");
  // Leave the first lane with a real deferred rollback for both orderings.
  for (bool stock_first : {true, false}) {
    auto& first = *lanes.front();
    first.Reset();
    first.InstallLora(stock_first ? nullptr : selected);
    lanes.back()->InstallLora(stock_first ? selected : nullptr);
    Require(first.Sync(prefix, &error), error);
    auto& state = q::LoraTestAccess::State(first);
    Require(exec.Forward(state, proposals[0], 1, nullptr,
                         Exec::ForwardMode::kVerify, &error) &&
                exec.Rollback(state, 1, &error),
            error);
    const auto pending = q::rocm::ExecutorTestAccess::PendingRollback(state);
    Require(pending.first || pending.second, "expected deferred rollback");
    std::array mixed{batch.front(), batch.back()};
    Require(!exec.ForwardBatch(mixed, &error) &&
                pending == q::rocm::ExecutorTestAccess::PendingRollback(state),
            "heterogeneous batch consumed pending rollback");
  }
  std::cout << "ragged verification 2+7+4 rows exact (" << actual.size()
            << " logits)\n";
}

// An exception in the middle of an adapted pass leaves the shared executor
// clean: a stock session afterwards matches one before it.
void CheckForcedFailure(q::Model& m, const Selection& selected) {
  std::string error;
  const auto make = [&] {
    auto session = m.CreateSession(Mode::kAutoregressive, 2048, &error);
    Require(bool(session), error);
    return session;
  };
  const auto prefix = m.Tokenize("Name three rivers in Europe.");
  auto reference = make();
  Require(reference->Sync(prefix, &error), error);
  const std::vector<float> stock(reference->Logits().begin(),
                                 reference->Logits().end());
  std::vector<float> stock_steps;
  const auto stock_ids = Greedy(*reference, 8, error, &stock_steps);
  const auto forced = [](const auto& run) {
    try {
      (void)run();
    } catch (const std::runtime_error& e) {
      return std::string_view(e.what()) == "forced adapted failure";
    }
    return false;
  };
  constexpr auto fail =
      +[](const float*, std::uint32_t*, std::size_t, std::size_t, hipStream_t) {
        throw std::runtime_error("forced adapted failure");
      };
  // Between the layers of an adapted prompt pass.
  auto victim = make();
  victim->InstallLora(selected);
  m.SetPrefillYield(2,
                    [] { throw std::runtime_error("forced adapted failure"); });
  const bool prefill_failed =
      forced([&] { return victim->Sync(prefix, &error); });
  m.SetPrefillYield(1, {});
  Require(prefill_failed, "adapted prefill did not fail");
  // After an adapted decode pass and a packed one.
  auto a = make(), b = make(), c = make();
  for (auto* session : {a.get(), b.get(), c.get()}) {
    session->InstallLora(selected);
    Require(session->Sync(prefix, &error), error);
  }
  q::rocm::ExecutorTestAccess::SetLogitCheck(q::LoraTestAccess::State(*c),
                                             fail);
  Require(forced([&] { return c->Evaluate(101, &error); }),
          "adapted decode did not fail");
  q::rocm::ExecutorTestAccess::SetLogitCheck(q::LoraTestAccess::State(*a),
                                             fail);
  q::Session::BatchOutcome outcomes[2];
  q::Session::AdvanceRequest requests[]{{a.get(), 101, &outcomes[0]},
                                        {b.get(), 103, &outcomes[1]}};
  Require(!q::Session::EvaluateBatch(requests, &error) &&
              !outcomes[0].completed && !outcomes[1].completed &&
              outcomes[0].error == "forced adapted failure",
          "adapted batch did not fail");
  q::rocm::ExecutorTestAccess::SetLogitCheck(q::LoraTestAccess::State(*a),
                                             hip::CheckLoraLogits);
  q::rocm::ExecutorTestAccess::SetLogitCheck(q::LoraTestAccess::State(*c),
                                             hip::CheckLoraLogits);
  auto peer = make();
  Require(peer->Sync(prefix, &error) && BitEqual(peer->Logits(), stock),
          "stock prefill changed after a failed adapted pass");
  std::vector<float> peer_steps;
  Require(Greedy(*peer, 8, error, &peer_steps) == stock_ids &&
              BitEqual(peer_steps, stock_steps),
          "stock decode changed after a failed adapted pass");
  for (auto* session : {victim.get(), b.get(), c.get()})
    Require(session->Sync(prefix, &error) && a->Sync(prefix, &error) &&
                BitEqual(session->Logits(), a->Logits()) &&
                !BitEqual(session->Logits(), stock),
            "failed adapted session did not replay");
  std::cout << "forced failures left stock prefill logits and 8 decode "
               "steps' IDs and logits exact\n";
}

// A snapshot under one adapted selection does not restore under another,
// through either restore overload.
void CheckSelectionIsolation(q::Model& m, const Selection& selected) {
  std::string error;
  const Selection other = std::make_shared<const ext::TextLoraSelection>(
      selected->begin(), selected->begin() + 1);
  auto slot = m.CreateSession(Mode::kAutoregressive, 2048, &error);
  Require(bool(slot), error);
  const auto prefix = m.Tokenize("Describe a quiet harbour at dawn.");
  slot->InstallLora(selected);
  Require(slot->Sync(prefix, &error), error);
  const std::vector<float> first(slot->Logits().begin(), slot->Logits().end());
  auto snapshot = slot->SaveSnapshot(&error);
  Require(bool(snapshot), error);
  slot->InstallLora(other);
  Require(!slot->RestoreSnapshot(*snapshot, &error) &&
              !slot->RestoreSnapshot(snapshot->bytes(), &error),
          "snapshot restored under another adapted selection");
  Require(slot->Sync(prefix, &error) && !BitEqual(first, slot->Logits()),
          "the second selection did not change the prompt logits");
  slot->InstallLora(selected);
  Require(slot->RestoreSnapshot(snapshot->bytes(), &error) &&
              BitEqual(first, slot->Logits()),
          error);
  // A term at +0 and at -0 is the same selection: the frontier and its
  // snapshot survive the switch.
  const auto zeroed = [&](float zero) {
    auto terms = std::make_shared<ext::TextLoraSelection>(*selected);
    terms->back().scale = zero;
    std::ranges::fill(terms->back().multipliers, zero);
    return Selection(std::move(terms));
  };
  slot->InstallLora(zeroed(0.0F));
  Require(slot->Sync(prefix, &error), error);
  const std::vector<float> zero(slot->Logits().begin(), slot->Logits().end());
  auto zero_snapshot = slot->SaveSnapshot(&error);
  Require(bool(zero_snapshot), error);
  slot->InstallLora(zeroed(-0.0F));
  Require(BitEqual(zero, slot->Logits()) &&
              slot->RestoreSnapshot(*zero_snapshot, &error),
          "a -0 coefficient changed an equivalent selection");
  std::cout << "snapshots keep their adapted selection; +0 and -0 terms "
               "equivalent\n";
}

// A switch that fails at a digest allocation leaves the session as it was.
// The retry that succeeds drops the old selection's frontier.
void CheckFailedSwitch(q::Model& m, const Selection& selected) {
  std::string error;
  const Selection other = std::make_shared<const ext::TextLoraSelection>(
      selected->begin(), selected->begin() + 1);
  auto slot = m.CreateSession(Mode::kAutoregressive, 2048, &error);
  Require(bool(slot), error);
  slot->InstallLora(selected);
  Require(slot->Sync(m.Tokenize("Describe a quiet harbour at dawn."), &error),
          error);
  int failed = 0;
  for (;; ++failed) {
    fail_digest_allocation = failed;
    try {
      slot->InstallLora(other);
      fail_digest_allocation = -1;
      break;
    } catch (const std::bad_alloc&) {
      fail_digest_allocation = -1;
    }
    Require(slot->IsValid(), "a failed switch dropped the frontier");
  }
  Require(failed > 0 && !slot->IsValid(),
          "a retried switch kept the old selection's frontier");
  std::cout << failed
            << " failed switch allocation(s) kept the frontier; the "
               "retry dropped it\n";
}

// A peer decoding inside an adapted prompt pass's layer yield, and the
// prompt pass itself, equal their isolated runs, both ways round.
void CheckYieldPeer(q::Model& m, const Selection& selected) {
  std::string error;
  const auto make = [&](const Selection& selection) {
    auto session = m.CreateSession(Mode::kAutoregressive, 2048, &error);
    Require(bool(session), error);
    session->InstallLora(selection);
    return session;
  };
  const auto prefix = m.Tokenize("Name three rivers in Europe.");
  const auto text = m.Tokenize("Summarize the history of the printing press. ");
  std::vector<std::int32_t> prompt;
  while (prompt.size() < 300)
    prompt.insert(prompt.end(), text.begin(), text.end());
  for (const auto& [host_selection, peer_selection] :
       {std::pair{selected, Selection{}}, std::pair{Selection{}, selected}}) {
    auto alone = make(host_selection), peer_alone = make(peer_selection);
    Require(alone->Sync(prompt, &error) && peer_alone->Sync(prefix, &error) &&
                peer_alone->Evaluate(101, &error),
            error);
    auto host = make(host_selection), peer = make(peer_selection);
    Require(peer->Sync(prefix, &error), error);
    int yields = 0;
    std::string peer_error;
    // The peer decodes once, at the first yield.
    m.SetPrefillYield(2, [&] {
      if (yields++ == 0 && !peer->Evaluate(101, &peer_error))
        throw std::runtime_error(peer_error);
    });
    const bool ok = host->Sync(prompt, &error);
    m.SetPrefillYield(1, {});
    Require(ok && yields > 0, error);
    Require(BitEqual(host->Logits(), alone->Logits()) &&
                BitEqual(peer->Logits(), peer_alone->Logits()),
            "a decode inside a prompt pass's yield changed either session");
  }
  std::cout << "peer decodes inside adapted and stock prompt yields exact\n";
}

// Adapted passes do not count as a stock shape's eager warm-up: after a
// switch back to stock, the first stock decode runs eagerly and the second
// records its graph, as on a cold stock session.
void CheckGraphWarmup(q::Model& m, const Selection& selected) {
  std::string error;
  const auto prefix = m.Tokenize("Spell the word lighthouse backwards.");
  auto cold = m.CreateSession(Mode::kAutoregressive, 2048, &error);
  auto switched = m.CreateSession(Mode::kAutoregressive, 2048, &error);
  Require(cold && switched, error);
  using Access = q::rocm::ExecutorTestAccess;
  switched->InstallLora(selected);
  Require(switched->Sync(prefix, &error) && switched->Evaluate(101, &error) &&
              switched->Evaluate(102, &error),
          error);
  Require(Access::Graphs(q::LoraTestAccess::State(*switched)) ==
              std::pair<std::size_t, std::size_t>{0, 0},
          "adapted passes warmed or captured a shape");
  switched->InstallLora(nullptr);
  Require(cold->Sync(prefix, &error) && switched->Sync(prefix, &error), error);
  for (std::int32_t token : {101, 102, 103}) {
    Require(cold->Evaluate(token, &error) && switched->Evaluate(token, &error),
            error);
    Require(Access::Graphs(q::LoraTestAccess::State(*cold)) ==
                    Access::Graphs(q::LoraTestAccess::State(*switched)) &&
                BitEqual(cold->Logits(), switched->Logits()),
            "stock warm-up after adapted work differs from a cold session");
  }
  std::cout << "stock warm-up and capture after adapted work as cold\n";
}

// A selection change invalidates a populated session, so a checkpoint inside
// the replayed prompt, below the old frontier, is accepted.
void CheckSwitchCheckpoint(q::Model& m, const Selection& selected) {
  std::string error;
  const auto text = m.Tokenize("Count the stars over the bay, one by one. ");
  std::vector<std::int32_t> prompt;
  while (prompt.size() < 101)
    prompt.insert(prompt.end(), text.begin(), text.end());
  prompt.resize(101);
  auto slot = m.CreateSession(Mode::kAutoregressive, 2048, &error);
  auto whole = m.CreateSession(Mode::kAutoregressive, 2048, &error);
  auto stopped = m.CreateSession(Mode::kAutoregressive, 2048, &error);
  auto restored = m.CreateSession(Mode::kAutoregressive, 2048, &error);
  Require(slot && whole && stopped && restored, error);
  Require(slot->Sync(std::span(prompt).first(100), &error), error);
  for (auto* session : {slot.get(), whole.get(), stopped.get(), restored.get()})
    session->InstallLora(selected);
  std::unique_ptr<q::SessionSnapshot> checkpoint;
  Require(slot->SyncThrough(prompt, 50, &checkpoint, &error), error);
  Require(whole->Sync(prompt, &error) &&
              stopped->Sync(std::span(prompt).first(50), &error) &&
              restored->RestoreSnapshot(*checkpoint, &error),
          error);
  Require(BitEqual(slot->Logits(), whole->Logits()) &&
              BitEqual(restored->Logits(), stopped->Logits()),
          "replay after a selection change differs");
  std::cout << "checkpoint inside the replay after a selection change exact\n";
}

// An adapter for a Hadamard-rotated basis fails registration even though
// its names and shapes match.
void CheckMarkedAdapter(q::Model& m, std::span<const Site> sites,
                        const std::filesystem::path& path) {
  auto metadata = test_fixture::TextLoraMetadata("qwen4exp");
  metadata.AddMetadataFloat32("adapter.lora.alpha", 1.0F);
  metadata.AddMetadataUint32("prism.hadamard.version", 1);
  std::vector<test_fixture::FactorFixture> factors;
  for (const auto& s : sites) {
    factors.push_back({s.name + ".lora_a", {s.inputs, 1}});
    factors.push_back({s.name + ".lora_b", {1, s.outputs}});
  }
  test_fixture::WriteTextLora(path, std::move(metadata), factors);
  std::string refusal;
  try {
    (void)m.RegisterLora(path.string());
  } catch (const std::invalid_argument& e) {
    refusal = e.what();
  }
  Require(refusal.find("prism.hadamard.version") != std::string::npos,
          "Hadamard-marked adapter registered: " + refusal);
  std::cout << "Hadamard-marked adapter refused\n";
}

// Prompt logits do not depend on where passes split, including the F16 GDN
// row pitch from 1,024 rows, and an in-pass checkpoint matches a pass ending
// at its boundary.
void CheckPrefillBoundaries(q::Model& m, const Selection& selected) {
  std::string error;
  const auto make = [&](const Selection& selection) {
    auto session = m.CreateSession(Mode::kAutoregressive, 2048, &error);
    Require(bool(session), error);
    session->InstallLora(selection);
    return session;
  };
  const auto text = m.Tokenize(
      "The tide rises twice a day, pulled by the moon and the sun. ");
  std::vector<std::int32_t> prompt;
  while (prompt.size() < 1025)
    prompt.insert(prompt.end(), text.begin(), text.end());
  std::vector<float> adapted_1024;
  for (const auto& selection : {Selection{}, selected}) {
    for (std::size_t n : {1023U, 1024U, 1025U}) {
      const auto tokens = std::span(prompt).first(n);
      auto whole = make(selection), split = make(selection);
      Require(whole->Sync(tokens, &error) &&
                  split->Sync(tokens.first(512), &error) &&
                  split->Sync(tokens, &error),
              error);
      Require(BitEqual(whole->Logits(), split->Logits()),
              std::string(selection ? "adapted" : "stock") + " prefill of " +
                  std::to_string(n) + " depends on the pass split");
      if (selection && n == 1024)
        adapted_1024.assign(whole->Logits().begin(), whole->Logits().end());
    }
  }
  auto through = make(selected), restored = make(selected);
  std::unique_ptr<q::SessionSnapshot> checkpoint;
  Require(through->SyncThrough(std::span(prompt).first(1025), 1024, &checkpoint,
                               &error) &&
              restored->RestoreSnapshot(*checkpoint, &error),
          error);
  Require(BitEqual(restored->Logits(), adapted_1024),
          "adapted in-pass checkpoint differs from its own pass");
  std::cout << "prefill of 1023/1024/1025 rows split-invariant; checkpoint "
               "exact\n";
}

// The middle of three equally wide MTP lanes starts a third into the rows.
void PoisonMiddleLane(const float* logits, std::uint32_t* flags,
                      std::size_t rows, std::size_t vocab, hipStream_t stream) {
  HIP_CHECK(hipMemsetAsync(const_cast<float*>(logits) + rows / 3 * vocab, 0xff,
                           sizeof(float), stream));
  hip::CheckLoraLogits(logits, flags, rows, vocab, stream);
}

// Drafting lanes with the middle one failed (nonfinite) or cancelled inside a
// packed pass: the others match a batch where it succeeds, then propose
// and verify identically.
void CheckDraftLanes(q::Model& m, const Selection& selected, bool cancel,
                     bool mtp = false) {
  std::string error;
  std::array<std::string_view, 3> prompts{
      "Count from one to twenty: one, two, three,",
      "Repeat after me: the quick brown fox jumps over the lazy dog. The "
      "quick brown fox",
      "Alphabet: a b c d e f g h"};
  // An MTP batch drafts one width for every lane, below the least budget.
  const std::array<std::size_t, 3> budget{mtp ? 3U : 1U, 8, 8};
  struct Cohort {
    std::vector<std::unique_ptr<q::Session>> lanes;
    std::vector<sampling::SamplerState> samplers;
    std::array<q::Session::DecodeResult, 3> results;
    std::array<q::Session::BatchOutcome, 3> outcomes;
  };
  const auto make = [&] {
    Cohort cohort;
    sampling::SamplingConfig config;
    config.temperature = 0;
    for (auto prompt : prompts) {
      auto& lane = cohort.lanes.emplace_back(
          m.CreateSession(Mode::kSpeculative, 2048, &error));
      Require(bool(lane), error);
      lane->InstallLora(selected);
      Require(lane->Sync(m.Tokenize(prompt), &error), error);
      cohort.samplers.emplace_back(config);
    }
    return cohort;
  };
  const auto step = [&](Cohort& c) {
    std::array<q::Session::DecodeRequest, 3> requests;
    for (std::size_t i = 0; i < 3; ++i)
      requests[i] = {c.lanes[i].get(), budget[i], &c.samplers[i],
                     &c.results[i],    false,     &c.outcomes[i]};
    (void)q::Session::DecodeBatch(requests, &error);
  };
  auto reference = make(), faulty = make();
  step(reference);
  for (const auto& outcome : reference.outcomes)
    Require(outcome.completed, "healthy DFlash2 batch failed");
  int polls = 0;
  if (cancel) {
    faulty.lanes[1]->SetCancellationCheck([&] { return ++polls > 1; });
  } else {
    q::rocm::ExecutorTestAccess::SetLogitCheck(
        q::LoraTestAccess::State(*faulty.lanes[0]),
        mtp ? PoisonMiddleLane : test::PoisonLogit<1>);
  }
  step(faulty);
  faulty.lanes[1]->SetCancellationCheck({});
  q::rocm::ExecutorTestAccess::SetLogitCheck(
      q::LoraTestAccess::State(*faulty.lanes[0]), hip::CheckLoraLogits);
  Require(!faulty.outcomes[1].completed &&
              faulty.outcomes[1].error.find(cancel ? "cancel" : "nonfinite") !=
                  std::string::npos,
          "middle lane did not fail");
  const auto drafted = reference.lanes[2]->Statistics().drafted;
  Require(drafted > 0, "the last lane did not draft");
  for (std::size_t i : {0U, 2U}) {
    auto& a = *reference.lanes[i];
    auto& b = *faulty.lanes[i];
    if (mtp && cancel) {
      // A cancelled MTP lane leaves before the draft heads run, so its
      // neighbours' drafts may differ this cycle; not their greedy text, or
      // their logits once level.
      auto ids_a = reference.results[i].tokens,
           ids_b = faulty.results[i].tokens;
      Require(faulty.outcomes[i].completed && ids_b.size() <= 17 &&
                  ids_a.size() <= 17,
              "a cancelled lane failed its neighbour");
      for (auto [ids, session] :
           {std::pair{&ids_a, &a}, std::pair{&ids_b, &b}}) {
        const auto more = Greedy(*session, 17 - ids->size(), error);
        ids->insert(ids->end(), more.begin(), more.end());
      }
      Require(ids_a == ids_b && BitEqual(a.Logits(), b.Logits()),
              "a cancelled lane changed its neighbour's text");
      continue;
    }
    Require(faulty.outcomes[i].completed &&
                faulty.results[i].tokens == reference.results[i].tokens &&
                BitEqual(a.Logits(), b.Logits()),
            "a failed lane changed its neighbour's verification");
    Lockstep(a, b, 16, error,
             "a failed lane changed its neighbour's drafter context");
  }
  if (mtp && cancel) {
    std::cout << "MTP lanes with the middle cancelled: neighbours' text and "
                 "logits exact through 17 tokens\n";
    return;
  }
  std::cout << (mtp ? "MTP" : "DFlash2")
            << " lanes (the healthy batch committed "
            << reference.results[0].tokens.size() << "+"
            << reference.results[1].tokens.size() << "+"
            << reference.results[2].tokens.size() << " tokens), the middle "
            << (cancel ? "cancelled" : "nonfinite")
            << ": neighbours' logits exact, then 16 tokens in lockstep (IDs, "
               "drafted and accepted per step, logits)\n";
}

// Without a drafter, a greedy constrained session verifies the grammar's
// forced tokens in one pass (#1855, Session::AppendForcedSpan). Under an
// adapter those rows take the session's plan: tokens and logprobs equal
// one-token steps and differ from stock, and the slot's stock reply after
// adapted traffic equals a fresh session's.
void CheckForcedSpan(q::Model& m, const Selection& selected) {
  std::string error;
  const auto prompt =
      m.Tokenize("Describe the fourth planet as a JSON object.");
  auto constraint = std::make_shared<sampling::TokenConstraint>();
  constraint->grammar = sampling::JsonConstraint::Compile(json::parse(R"({
            "type":"object", "additionalProperties":false,
            "required":["planet","moons","rings"],
            "properties":{
              "planet":{"enum":["Mercury","Venus","Earth","Mars"]},
              "moons":{"enum":[0,1,2]}, "rings":{"type":"boolean"}
            }})"),
                                                          true);
  const auto& tokenizer = m.tokenizer();
  constraint->vocabulary = std::make_shared<sampling::ConstraintVocabulary>(
      tokenizer.GetVocabSize(), [&](std::uint32_t id) {
        return sampling::ConstraintVocabulary::Piece{
            tokenizer.DecodeTokenCopy(id), tokenizer.IsStopToken(id)};
      });
  sampling::SamplingConfig config;
  config.temperature = 0;
  config.logprobs = 0;
  config.constraint = constraint;
  struct Reply {
    std::vector<std::int32_t> ids;
    std::vector<float> logprobs;
    std::size_t widest{0};
  };
  constexpr std::size_t count = 48;
  const auto decode = [&](q::Session& s, std::size_t budget) {
    Require(s.Sync(prompt, &error), error);
    sampling::SamplerState sampler(config);
    Reply reply;
    while (reply.ids.size() < count) {
      q::Session::DecodeResult step;
      Require(s.DecodeStep(std::min(budget, count - reply.ids.size()), sampler,
                           &step, &error),
              error);
      Require(step.logprobs.size() == step.tokens.size(),
              "forced span logprobs");
      reply.widest = std::max(reply.widest, step.tokens.size());
      reply.ids.insert(reply.ids.end(), step.tokens.begin(), step.tokens.end());
      for (const auto& row : step.logprobs)
        reply.logprobs.push_back(row.selected.logprob);
      if (step.stop)
        break;
    }
    return reply;
  };
  const auto fresh = [&](const Selection& selection) {
    auto s = m.CreateSession(Mode::kAutoregressive, 2048, &error);
    Require(bool(s), error);
    s->InstallLora(selection);
    return s;
  };
  const auto stock = decode(*fresh(nullptr), count);
  auto slot = fresh(selected);
  const auto spanned = decode(*slot, count);
  const auto stepped = decode(*fresh(selected), 1);
  Require(spanned.widest > 1 && stepped.widest == 1,
          "the adapted reply verified no forced tokens in one pass");
  Require(spanned.ids == stepped.ids && spanned.logprobs == stepped.logprobs,
          "adapted forced span rows differ from one-token steps");
  Require(spanned.ids != stock.ids || spanned.logprobs != stock.logprobs,
          "adapted forced span rows equal stock");
  slot->InstallLora(nullptr);
  const auto replay = decode(*slot, count);
  Require(replay.ids == stock.ids && replay.logprobs == stock.logprobs,
          "adapted forced spans changed the slot's stock reply");
  std::cout << "drafterless forced spans: adapted " << spanned.ids.size()
            << " tokens in steps of up to " << spanned.widest
            << ", equal to one-token steps; stock replay exact\n";
}

// Greedy verification follows the constrained AR target. Two lanes with
// distinct prompts and seeds share each DFlash2 pass, and a seeded lane must
// draw the tokens it draws alone. A sampled lane's drafts decide its text, so
// a lane given its neighbour's proposals departs from its reference.
void CheckDflash2Batches(q::Model& m, const Selection& selection) {
  std::string error;
  const std::array prompts{
      m.Tokenize("List the planets as JSON objects with a planet_name field."),
      m.Tokenize("Write a short poem about Mars, then name its two moons.")};
  auto constraint = std::make_shared<sampling::TokenConstraint>();
  constraint->grammar = sampling::JsonConstraint::Compile(json::parse(
                                                              R"({
            "type":"object", "additionalProperties":false,
            "properties":{"planets":{
              "type":"array", "minItems":5,
              "items":{
                "type":"object", "additionalProperties":false,
                "properties":{"planet_name":{"enum":["Mercury","Venus","Earth","Mars"]}},
                "required":["planet_name"]
              }
            }},
            "required":["planets"]
          })"),
                                                          true);
  const auto& tokenizer = m.tokenizer();
  constraint->vocabulary = std::make_shared<sampling::ConstraintVocabulary>(
      tokenizer.GetVocabSize(), [&](std::uint32_t id) {
        return sampling::ConstraintVocabulary::Piece{
            tokenizer.DecodeTokenCopy(id), tokenizer.IsStopToken(id)};
      });
  auto make = [&](Mode mode, const std::vector<std::int32_t>& prompt) {
    auto s = m.CreateSession(mode, 2048, &error);
    Require(bool(s), error);
    s->InstallLora(selection);
    Require(s->Sync(prompt, &error), error);
    return s;
  };
  constexpr std::size_t count = 40;
  for (const bool sampled : {false, true}) {
    std::array<sampling::SamplingConfig, 2> configs;
    for (std::size_t lane = 0; lane < configs.size(); ++lane) {
      auto& config = configs[lane];
      config.temperature = sampled ? 0.7F : 0.F;
      config.top_k = 16;
      config.seed = lane == 0 ? 713 : 4099;
      if (!sampled)
        config.constraint = constraint;
    }
    const auto reference = [&](q::Session& s, const auto& cfg) {
      sampling::SamplerState sampler(cfg);
      std::vector<std::int32_t> ids;
      while (ids.size() < count) {
        q::Session::DecodeResult result;
        Require(s.DecodeStep(count - ids.size(), sampler, &result, &error),
                error);
        ids.insert(ids.end(), result.tokens.begin(), result.tokens.end());
        if (result.stop)
          break;
        Require(!result.tokens.empty(), "empty reference step");
      }
      return ids;
    };
    // Each lane's reference runs alone: AR under the constraint, or its own
    // seeded speculative lane.
    std::array<std::vector<std::int32_t>, 2> expected;
    for (std::size_t lane = 0; lane < expected.size(); ++lane) {
      auto target = make(sampled ? Mode::kSpeculative : Mode::kAutoregressive,
                         prompts[lane]);
      expected[lane] = reference(*target, configs[lane]);
      Require(!expected[lane].empty(), "empty reference");
    }
    if (sampled)
      Require(expected[0] != expected[1], "seeded lane references coincide");
    std::array sessions{make(Mode::kSpeculative, prompts[0]),
                        make(Mode::kSpeculative, prompts[1])};
    std::array samplers{sampling::SamplerState(configs[0]),
                        sampling::SamplerState(configs[1])};
    std::array<std::vector<std::int32_t>, 2> ids;
    std::array<bool, 2> done{};
    std::size_t paired = 0;
    while (!done[0] || !done[1]) {
      std::array<q::Session::DecodeResult, 2> results;
      std::vector<q::Session::DecodeRequest> requests;
      for (std::size_t lane = 0; lane < sessions.size(); ++lane)
        if (!done[lane])
          requests.push_back({sessions[lane].get(), count - ids[lane].size(),
                              &samplers[lane], &results[lane]});
      paired += requests.size() == 2;
      Require(q::Session::DecodeBatch(requests, &error), error);
      for (std::size_t lane = 0; lane < sessions.size(); ++lane) {
        if (done[lane])
          continue;
        const auto& result = results[lane];
        ids[lane].insert(ids[lane].end(), result.tokens.begin(),
                         result.tokens.end());
        Require(result.stop || !result.tokens.empty(), "empty batched step");
        done[lane] = result.stop || ids[lane].size() >= count;
      }
    }
    for (std::size_t lane = 0; lane < ids.size(); ++lane)
      Require(ids[lane] == expected[lane] &&
                  sessions[lane]->Statistics().drafted > 0,
              std::string(sampled ? "seeded DFlash2 lane "
                                  : "constrained DFlash2 lane ") +
                  std::to_string(lane) +
                  (sampled ? " differs from its lone lane"
                           : " differs from its AR target"));
    Require(paired > 0, "the lanes never decoded in one call");
    auto& a = sessions[0];
    a->InstallLora(nullptr);
    Require(a->Sync(prompts[0], &error), error);
    auto stock = m.CreateSession(Mode::kSpeculative, 2048, &error);
    Require(stock && stock->Sync(prompts[0], &error), error);
    Require(q::LoraTestAccess::ChainEstimates(*a) ==
                q::LoraTestAccess::ChainEstimates(*stock),
            "adapted grammar drafts changed stock calibration");
    Require(reference(*a, configs[0]) == reference(*stock, configs[0]),
            "adapted traffic changed stock text");
    std::cout << (sampled ? "seeded" : "constrained greedy")
              << " DFlash2 batch of distinct lanes: " << ids[0].size() << "+"
              << ids[1].size() << " tokens exact over " << paired
              << " two-lane decode calls, stock replay exact\n";
  }
}

void CheckDflash2(q::Model& m, const Selection& selected) {
  std::string error;
  const auto prefix = m.Tokenize("List the first five planets in order.");
  const auto run = [&](Mode mode, const Selection& selection) {
    auto session = m.CreateSession(mode, 2048, &error);
    Require(bool(session), error);
    session->InstallLora(selection);
    Require(session->Sync(prefix, &error), error);
    auto ids = Greedy(*session, 32, error);
    return std::pair{ids, session->Statistics()};
  };
  const auto [stock_ar, stock_ar_stats] = run(Mode::kAutoregressive, nullptr);
  const auto [stock_d2, stock_stats] = run(Mode::kSpeculative, nullptr);
  const auto [adapted_ar, adapted_ar_stats] =
      run(Mode::kAutoregressive, selected);
  const auto [adapted_d2, adapted_stats] = run(Mode::kSpeculative, selected);
  Require(stock_ar == stock_d2, "stock AR and DFlash2 tokens differ");
  Require(adapted_ar == adapted_d2, "adapted AR and DFlash2 tokens differ");
  Require(adapted_ar != stock_ar, "adapter did not change greedy tokens");
  Require(adapted_stats.accepted > 0, "adapted DFlash2 accepted nothing");
  std::cout << "32 greedy tokens exact; DFlash2 accepted/drafted stock "
            << stock_stats.accepted << "/" << stock_stats.drafted << " adapted "
            << adapted_stats.accepted << "/" << adapted_stats.drafted
            << "; stock after adapted traffic in lockstep with a fresh slot\n";
  {
    // Adapted traffic on a slot leaves its stock draft widths as on a fresh
    // slot.
    auto used = m.CreateSession(Mode::kSpeculative, 2048, &error);
    auto fresh = m.CreateSession(Mode::kSpeculative, 2048, &error);
    Require(used && fresh, error);
    used->InstallLora(selected);
    Require(used->Sync(prefix, &error), error);
    (void)Greedy(*used, 32, error);
    used->InstallLora(nullptr);
    Require(used->Sync(prefix, &error) && fresh->Sync(prefix, &error), error);
    Lockstep(*used, *fresh, 32, error,
             "adapted DFlash2 history changed a stock request");
  }
  {
    // Adapted cycles, including AR fallbacks after a DFlash2 proposal (#1836),
    // feed only the adapted long-run rate. An adapted calibration that
    // expects every draft to fail makes each cycle such a fallback.
    auto session = m.CreateSession(Mode::kSpeculative, 2048, &error);
    Require(bool(session), error);
    session->InstallLora(selected);
    Require(session->Sync(prefix, &error), error);
    q::LoraTestAccess::DistrustAdaptedDrafts(*session);
    const double stock = q::LoraTestAccess::StockD2Rate(*session);
    sampling::SamplingConfig config;
    config.temperature = 0;
    config.seed = 31;
    sampling::SamplerState sampler(config);
    std::size_t done = 0, fallbacks = 0;
    while (done < 64) {
      const auto cycles = session->Statistics().cycles;
      // A fallback observes one emitted token and no verified draft.
      auto expected = q::LoraTestAccess::AdaptedD2Rate(*session);
      expected.Observe(1, 0, q::LoraTestAccess::CycleBase(*session));
      q::Session::DecodeResult step;
      // Every step leaves room for a proposal.
      Require(session->DecodeStep(8, sampler, &step, &error, false), error);
      Require(!step.tokens.empty(), "empty decode step");
      if (session->Statistics().cycles == cycles) {
        ++fallbacks;
        Require(q::LoraTestAccess::AdaptedD2Rate(*session).rate() ==
                    expected.rate(),
                "adapted AR fallback did not update the adapted rate");
      }
      done += step.tokens.size();
    }
    Require(fallbacks > 0, "adapted DFlash2 traffic ran no AR fallback cycle");
    Require(q::LoraTestAccess::StockD2Rate(*session) == stock,
            "adapted DFlash2 cycles changed the stock long-run rate");
    std::cout << fallbacks
              << " adapted AR fallback cycles in 64 tokens, each updating the "
                 "adapted rate; stock DFlash2 rate unchanged\n";
  }
  {
    // One selection's DFlash2 history, here one that distrusts every draft,
    // leaves another's widths on a reused slot as on a fresh one.
    auto half = std::make_shared<ext::TextLoraSelection>(*selected);
    for (auto& term : *half) {
      term.scale *= 0.5F;
      for (auto& multiplier : term.multipliers)
        multiplier *= 0.5F;
    }
    auto used = m.CreateSession(Mode::kSpeculative, 2048, &error);
    auto fresh = m.CreateSession(Mode::kSpeculative, 2048, &error);
    Require(used && fresh, error);
    used->InstallLora(selected);
    Require(used->Sync(prefix, &error), error);
    q::LoraTestAccess::DistrustAdaptedDrafts(*used);
    for (auto* session : {used.get(), fresh.get()}) {
      session->InstallLora(half);
      Require(session->Sync(prefix, &error), error);
    }
    Lockstep(*used, *fresh, 32, error,
             "one selection's DFlash2 history changed another's widths");
    std::cout << "half-scale DFlash2 after full-scale history in lockstep "
                 "with a fresh slot\n";
    // A snapshot restore skips Sync. What the request learned under the
    // previous selection, here copy widths and sampled widths that distrust
    // every draft, still does not reach the restored one.
    auto donor = m.CreateSession(Mode::kSpeculative, 2048, &error);
    auto restored = m.CreateSession(Mode::kSpeculative, 2048, &error);
    Require(donor && restored, error);
    donor->InstallLora(half);
    Require(donor->Sync(prefix, &error), error);
    const auto snapshot = donor->SaveSnapshot(&error);
    Require(bool(snapshot), error);
    used->InstallLora(selected);
    Require(used->Sync(prefix, &error), error);
    q::LoraTestAccess::DistrustSampledDrafts(*used);
    q::LoraTestAccess::SeedCopyState(*used);
    for (auto* session : {used.get(), restored.get()}) {
      session->InstallLora(half);
      Require(session->RestoreSnapshot(*snapshot, &error), error);
    }
    Require(q::LoraTestAccess::CopyState(*used) ==
                q::LoraTestAccess::CopyState(*restored),
            "one selection's copy widths reached a restored selection");
    Lockstep(*used, *restored, 32, error,
             "one selection's sampled widths reached a restored selection",
             0.7F);
    std::cout << "sampled DFlash2 after a restored selection switch in "
                 "lockstep with a fresh slot\n";
  }
  CheckWide(m, selected, prefix);
  CheckDraftLanes(m, selected, false);
  CheckDraftLanes(m, selected, true);
}
}  // namespace

int main(int argc, char** argv) {
  const bool write_only =
      argc == 4 && std::string_view(argv[1]) == "--write-only";
  std::optional<TemporaryDirectory> temporary;
  std::vector<std::string> env_args;
  if (argc == 1) {
    const std::string prefix = QWEN4EXP_TEST_MODEL_ENV;
    for (const char* name : {"_MODEL", "_MTP_MODEL", "_DFLASH_MODEL"}) {
      const char* value = std::getenv((prefix + name).c_str());
      if (!value && std::string_view(name) == "_DFLASH_MODEL")
        value = "-";
      if (!value) {
        std::cerr << prefix << "_MODEL and " << prefix
                  << "_MTP_MODEL are not set; skipping\n";
        return 77;
      }
      env_args.push_back(value);
    }
    temporary.emplace("text-lora");
    env_args.push_back(temporary->path().string());
    if (const char* adapter = std::getenv((prefix + "_TEXT_LORA").c_str()))
      env_args.push_back(adapter);
  } else if (!write_only && argc != 5 && argc != 6) {
    std::cerr << "Supply MODEL MTP DFLASH2 FIXTURE_DIR [ADAPTER], or "
                 "--write-only MODEL DIR.\n";
    return 77;
  }
  std::vector<char*> arguments{argv[0]};
  for (auto& value : env_args)
    arguments.push_back(value.data());
  if (argc == 1) {
    argc = static_cast<int>(arguments.size());
    argv = arguments.data();
  }
  try {
    const char* base = argv[write_only ? 2 : 1];
    std::string error;
    auto reader = core::GgufReader::OpenFile(base, &error);
    Require(bool(reader), error);
    const auto config = q::Config::FromGguf(*reader, true, &error);
    Require(config.has_value(), error);
    reader.reset();
    const auto sites = Sites(*config);
    const std::filesystem::path dir = argv[write_only ? 3 : 4];
    std::filesystem::create_directories(dir);
    const std::array files{dir / "fixture-sites.gguf",
                           dir / "fixture-mixed.gguf"};
    WriteDenseFixture("qwen4exp", sites, files[0], 4101);
    WriteDenseFixture("qwen4exp", sites, files[1], 4103);
    if (write_only)
      return 0;
    constexpr std::array scales{0.75F, -0.5F};
    CheckHookInputs(base);
    {
      auto model = q::Model::Load(base, Options(argv[2], {}), &error);
      Require(bool(model), error);
      auto adapters = Register(*model, files, scales);
      CheckSiteOracle(*model, sites, adapters);
      if (argc == 6) {
        const std::filesystem::path real[] = {argv[5]};
        const float unit[] = {1.0F};
        CheckSiteOracle(*model, sites, Register(*model, real, unit));
      }
      CheckRecurrentBasis(*model, sites, adapters);
      q::rocm::ExecutorTestAccess::CheckSharedGate(
          q::LoraTestAccess::Executor(*model));
      CheckMarkedAdapter(*model, sites, dir / "fixture-hadamard.gguf");
      const auto selection = Select(adapters);
      CheckReplay(*model, selection);
      CheckSelectionIsolation(*model, selection);
      CheckFailedSwitch(*model, selection);
      CheckForcedFailure(*model, selection);
      CheckYieldPeer(*model, selection);
      CheckGraphWarmup(*model, selection);
      CheckSwitchCheckpoint(*model, selection);
      CheckPrefillBoundaries(*model, selection);
      if (std::string_view(argv[3]) == "-") {
        CheckDraftLanes(*model, selection, false, true);
        CheckDraftLanes(*model, selection, true, true);
      }
    }
    {
      // Served without a drafter (--speculative off).
      auto model = q::Model::Load(base, Options({}, {}), &error);
      Require(bool(model), error);
      CheckForcedSpan(*model, Select(Register(*model, files, scales)));
    }
    if (std::string_view(argv[3]) != "-") {
      auto model = q::Model::Load(base, Options({}, argv[3]), &error);
      Require(bool(model), error);
      const auto generated = Select(Register(*model, files, scales));
      CheckDflash2(*model, generated);
      if (argc == 6) {
        const std::filesystem::path real[] = {argv[5]};
        const float unit[] = {1.F};
        CheckDflash2Batches(*model, Select(Register(*model, real, unit)));
      } else {
        CheckDflash2Batches(*model, generated);
      }
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
