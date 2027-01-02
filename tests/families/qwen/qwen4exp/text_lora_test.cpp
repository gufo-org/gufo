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
// gate, each routed expert down route against an FP64 oracle, replay and
// snapshot identity across selections, adapted MTP against AR, packed and wide
// verification, adapted decode with the shared expert overlapped, lane
// failure, forced failure cleanup, a peer decoding inside
// an adapted prompt pass, stock graph warm-up after adapted work, a checkpoint
// after a selection change, prefill chunk invariance, the refusal of a
// Hadamard-marked adapter and stock beside two adapters on one executor.
// Capturing stages check projection inputs on 1, 40 and 1,025 rows, and the
// shared expert's activation after gate and up updates on each route.
// Flash-Next also runs every dense site through opted-in stages, checking
// zero-B identity, isolated updates and a skipped shared-expert update.
// The DFlash2 pass checks adapted DFlash2 against AR, wide verification and
// that a failed or cancelled lane leaves its neighbours' logits and drafter
// context intact. A model without a DFlash2 drafter takes DFLASH2 as "-": the
// MTP pass then checks the lanes with MTP drafts. ADAPTER adds its own FP64
// site checks for dense pairs with adapter.lora.alpha and routed stacks.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
// PrefillPhase: the routed oracle drives prompt arithmetic (128-row tiles)
// through ExecutorTestAccess, which already reaches the executor's privates.
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/stages.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/cpu_ops.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "tests/families/qwen/qwen4exp/mixed_steering_checks.hpp"
#include "tests/support/dense_lora_oracle.hpp"
#include "tests/support/lora_nonfinite.hpp"
#include "tests/support/model_path.hpp"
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
  static ModelWeights& Weights(Model& model) { return *model.weights_; }
  static bool BaseMetadataUnreadable(const Model& model) {
    return model.base_metadata_unreadable_;
  }
  static const auto& Device(Model& model) { return *model.device_; }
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
// An adapter's alpha as the reader takes it: either metadata key, else zero.
inline double Alpha(const core::GgufReader& adapter) {
  for (const char* key : {"adapter.lora.alpha", "adapter.lora_alpha"})
    if (const auto value = adapter.GetMetadataFloat32(key))
      return *value;
  return 0;
}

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
  // Change only the measured decode step, keeping the stock prefix intact.
  static void SetPlan(
      Session& s, const Model& model,
      const std::shared_ptr<const ext::TextLoraSelection>& selected) {
    hip::DeviceLoraPlan::Install(
        s.lora_, s.retired_lora_, model.LoraModel(),
        Executor::LoraSiteCount(model.config().num_layers), selected,
        s.lora_scratch_);
  }
  static std::vector<float> HeadInput(const Executor& exec) {
    std::vector<float> x(exec.config().hidden_size);
    HIP_CHECK(hipMemcpy(x.data(), exec.s_.mixed, x.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    return x;
  }
  // Target verification can hide a changed draft. Project the same residual
  // through the full MTP head with and without the target's head-only plan.
  static void CheckMtpHead(const Executor& exec, const Session& adapted) {
    using namespace test::dense_lora;
    Generator gen(1965);
    std::vector<float> x(exec.config().HcDim());
    for (auto& v : x)
      v = gen.Next();
    test::DeviceBuffer<float> residual(x);
    const auto run = [&](const hip::DeviceLoraPlan* plan) {
      const Executor::PassLora active(exec, plan);
      std::string error;
      Require(
          exec.DefaultMtpHead(exec.model_->mtp().nextn_head, residual.data(),
                              false, true, nullptr, &error),
          error);
      HIP_CHECK(hipStreamSynchronize(exec.stream()));
      return *exec.mtp_candidates_host_;
    };
    Require(adapted.lora_ != nullptr, "missing head-only plan");
    const auto stock = run(nullptr), bound = run(adapted.lora_.get());
    Require(stock.ids == bound.ids && BitEqual(stock.logits, bound.logits),
            "output.weight changed full-head MTP candidates");
    std::cout << stock.size << " full-head MTP candidates byte-identical\n";
  }
  // Adapted updates so far that read F16 projection rows.
  static std::uint32_t LoraHalfAdds(const Executor& exec) {
    return exec.lora_half_adds_;
  }
  // The pass plan is the first lane's: its check flags every row.
  static void SetLogitCheck(Session& s, decltype(&hip::CheckLoraLogits) check) {
    s.lora_->check_logits = check;
  }
  // Negate part of one head by selecting rows of W for A and -2 I for B.
  // This preserves the RMS of Q/K, but a second add would not. Read Q after
  // norm and RoPE, K/V from the cache and the query gate after unpacking.
  // For GDN also check the output: a late add would pass a raw readback.
  static void CheckMixerInputs(Executor& exec, const ModelWeights& weights) {
    using test::DeviceBuffer;
    using test::dense_lora::Require;
    const auto& c = exec.config();
    std::string error;
    auto session =
        exec.CreateSession(core::SessionMode::kAutoregressive, 2048, &error);
    Require(session && exec.EnsureKv(*session, 1025, 0, &error), error);
    constexpr unsigned rank = 64;
    test::dense_lora::Generator gen(313);
    std::vector<float> x(1025 * c.hidden_size);
    for (auto& v : x)
      v = gen.Next();
    DeviceBuffer<float> input(x), scratch(rank);
    DeviceBuffer<unsigned> pos(std::vector<unsigned>{0});
    const auto probe = [&](unsigned il, Executor::LoraSlot slot,
                           const TensorRef& w, unsigned first, const auto* read,
                           unsigned stride, unsigned offset) {
      const auto& layer = exec.model_->layers()[il];
      const unsigned width = w.rows;
      std::vector<float> a(rank * c.hidden_size), b(rank * width);
      for (unsigned k = 0; k < rank; ++k) {
        cpu::DequantizeRow(w, 0, first + k, a.data() + k * c.hidden_size);
        b[(first + k) * rank + k] = -2;
      }
      DeviceBuffer<float> da(a), db(b);
      hip::DeviceLoraPlan plan({scratch.data(), scratch.size()});
      plan.sites.resize(Executor::LoraSiteCount(c.num_layers));
      const auto site = Executor::LoraSite(il, slot);
      plan.sites[site].push_back({{{.single = da.data()},
                                   {.single = db.data()},
                                   site,
                                   c.hidden_size,
                                   width,
                                   rank},
                                  1});
      for (const unsigned rows : {1U, 40U, 1025U}) {
        const PrefillPhase phase(rows > 1);
        DeviceBuffer<float> out(rows * c.hidden_size);
        const auto run = [&](float scale) {
          // A zero multiplier keeps the same projection route and exposes
          // raw QKV even when stock would convolve it in the GEMM.
          plan.sites[site].front().multiplier = scale;
          const Executor::PassLora active(exec, &plan);
          session->Reset();
          exec.DropReadyQ8();
          exec.half_src_ = nullptr;
          exec.q8t_src_ = nullptr;
          if (layer.linear)
            Require(
                exec.LinearAttention(layer, session->linear_[il], input.data(),
                                     out.data(), rows, false, &error),
                error);
          else
            Require(exec.Attention(layer, session->attention_[il], input.data(),
                                   out.data(), rows, pos.data(), pos.data(), 0,
                                   0, 2048, false, &error),
                    error);
          HIP_CHECK(hipStreamSynchronize(exec.stream()));
          using T = std::remove_cvref_t<decltype(*read)>;
          std::vector<T> host(rows * rank);
          HIP_CHECK(hipMemcpy2D(host.data(), rank * sizeof(T), read + offset,
                                stride * sizeof(T), rank * sizeof(T), rows,
                                hipMemcpyDeviceToHost));
          return std::vector<float>(host.begin(), host.end());
        };
        const auto stock = run(0);
        const auto before = out.CopyToHost();
        const auto half_before = LoraHalfAdds(exec);
        const auto adapted = run(1);
        const auto half_adds = LoraHalfAdds(exec) - half_before;
        const auto after = out.CopyToHost();
        double error_sq = 0, norm_sq = 0, change_sq = 0, base_sq = 0;
        for (std::size_t i = 0; i < stock.size(); ++i) {
          const double diff = stock[i] + adapted[i];
          error_sq += diff * diff;
          norm_sq += 4.0 * stock[i] * stock[i];
        }
        for (std::size_t i = 0; i < before.size(); ++i) {
          const double diff = before[i] - after[i];
          change_sq += diff * diff;
          base_sq += double(before[i]) * before[i];
        }
        const double relative = std::sqrt(error_sq / norm_sq);
        const double change = std::sqrt(change_sq / base_sq);
        const auto label = std::string(w.name) + " column " +
                           std::to_string(first) + " rows " +
                           std::to_string(rows);
        std::cout << "input hook " << label << " type "
                  << static_cast<int>(w.type) << " relative error " << relative
                  << " output change " << change << "\n";
        Require(half_adds == (rows > 1 ? 1U : 0U),
                label + " wrong mixer input precision");
        Require(relative < 0.05, label + " projection mismatch");
        if (layer.linear)
          Require(change > 1e-3 && std::isfinite(change),
                  label + " GDN missed update");
      }
    };
    const auto il = c.full_attention_interval - 1;
    const auto& attn = weights.layers[il];
    const auto& cache = session->attention_[il];
    // Negating both halves of each rotary pair commutes with RoPE.
    probe(il, Executor::kLoraAttnQ, attn.attn_q, 0, exec.s_.q,
          c.AttentionQDim(), 0);
    probe(il, Executor::kLoraAttnQ, attn.attn_q, c.head_dim, exec.s_.attn_gate,
          c.AttentionQDim(), 0);
    probe(il, Executor::kLoraAttnK, attn.attn_k, c.head_dim, cache.k_cache,
          c.AttentionKvDim(), c.head_dim);
    probe(il, Executor::kLoraAttnV, attn.attn_v, c.head_dim, cache.v_cache,
          c.AttentionKvDim(), c.head_dim);
    const auto& gdn = weights.layers[0];
    const unsigned channels = c.SsmConvChannels(),
                   pitch = channels + c.SsmValueDim();
    if (gdn.ssm_qkv.name == gdn.ssm_gate.name) {
      auto fused = gdn.ssm_qkv;
      fused.rows = pitch;
      probe(0, Executor::kLoraSsmQkv, fused, channels - rank, exec.s_.qkvz,
            pitch, channels - rank);
      probe(0, Executor::kLoraSsmQkv, fused, pitch - rank, exec.s_.qkvz, pitch,
            pitch - rank);
    }
    // Exercise separate pairs on both Q8_0 and BF16 stacks. These are
    // direct device plans: a fused file still refuses separate names.
    probe(0, Executor::kLoraSsmQkv, gdn.ssm_qkv, channels - rank, exec.s_.qkvz,
          pitch, channels - rank);
    probe(0, Executor::kLoraSsmGate, gdn.ssm_gate, c.SsmValueDim() - rank,
          exec.s_.qkvz, pitch, pitch - rank);
  }

  /// Forces a decode layout; returns the one Create calibrated.
  static bool SetDecodeOverlap(Executor& exec, bool overlap) {
    return std::exchange(exec.decode_overlap_, overlap);
  }

  // The last layer's shared gate and up on every route that computes them:
  // one decode row (also on the side stream), five rows, a 40-row prompt
  // pass and 13 packed rows. Rows of W as A and -2 on B's diagonal negate
  // gate channels 0-63 and up channels 32-95, together and alone. The up
  // rows the activation read must hold one negation. SwiGLU overwrites the
  // gate rows, so the route's projections and updates are replayed, checked
  // against the captured up rows, and the activation must equal FP64 SwiGLU
  // of the updated rows, rounded to F16 where the down projection reads F16
  // rows. A prompt pass that stages tiled Q8 down input keeps no activation
  // rows, so there only the zero-multiplier down term (F32 rows) is read. The
  // shared output must not depend on that term and must differ from stock.
  static void CheckSharedInputs(Executor& exec, const ModelWeights& weights) {
    using test::DeviceBuffer;
    using test::dense_lora::BitEqual;
    using test::dense_lora::Require;
    const auto& c = exec.config();
    const std::uint32_t il = c.num_layers - 1, ff = c.shared_expert_ff,
                        hidden = c.hidden_size;
    constexpr std::uint32_t rank = 64, kMaxRows = 40;
    const auto& l = exec.model_->layers()[il];
    const auto hook = [&](const TensorRef& w, std::uint32_t first) {
      std::pair<std::vector<float>, std::vector<float>> ab{
          std::vector<float>(rank * hidden), std::vector<float>(ff * rank)};
      for (std::uint32_t k = 0; k < rank; ++k) {
        cpu::DequantizeRow(w, 0, first + k, ab.first.data() + k * hidden);
        ab.second[(first + k) * rank + k] = -2;
      }
      return ab;
    };
    constexpr std::uint32_t kGateFirst = 0, kUpFirst = 32;
    const auto gate = hook(weights.layers[il].shexp_gate, kGateFirst);
    const auto up = hook(weights.layers[il].shexp_up, kUpFirst);
    DeviceBuffer<float> gate_a(gate.first), gate_b(gate.second), up_a(up.first),
        up_b(up.second), down_a(std::vector<float>(ff, 0.25F)),
        down_b(std::vector<float>(hidden, 1.0F)),
        scratch(hip::kLoraScratchFloats);
    struct Pick {
      bool gate, up, down;
    };
    const auto make_plan = [&](Pick pick) {
      auto plan = std::make_unique<hip::DeviceLoraPlan>(
          std::span(scratch.data(), scratch.size()));
      plan->sites.resize(Executor::LoraSiteCount(c.num_layers));
      const auto put = [&](bool on, Executor::LoraSlot slot, const float* a,
                           const float* b, std::uint32_t in, std::uint32_t out,
                           std::uint32_t r, float multiplier) {
        const auto site = Executor::LoraSite(il, slot);
        if (on)
          plan->sites[site].push_back(
              {{{.single = a}, {.single = b}, site, in, out, r}, multiplier});
      };
      put(pick.gate, Executor::kLoraSharedGate, gate_a.data(), gate_b.data(),
          hidden, ff, rank, 1);
      put(pick.up, Executor::kLoraSharedUp, up_a.data(), up_b.data(), hidden,
          ff, rank, 1);
      put(pick.down, Executor::kLoraSharedDown, down_a.data(), down_b.data(),
          ff, hidden, 1, 0);
      return plan;
    };
    test::dense_lora::Generator gen(7213);
    std::vector<float> x(kMaxRows * hidden);
    for (auto& v : x)
      v = gen.Next() * 0.5F;
    DeviceBuffer<float> input(x), output(kMaxRows * hidden),
        replay_gate(kMaxRows * ff), replay_up(kMaxRows * ff);
    std::string error;
    const auto clear_caches = [&] {
      exec.DropReadyQ8();
      exec.q8t_src_ = nullptr;
      exec.half_src_ = nullptr;
    };
    struct Route {
      const char* name;
      std::uint32_t rows;
      bool prefill, packed, overlap;
    };
    struct Result {
      std::vector<float> act, gate, up, shared, out;
      bool half{false};
    };
    const auto copy = [](const float* from, std::size_t n) {
      std::vector<float> to(n);
      HIP_CHECK(
          hipMemcpy(to.data(), from, n * sizeof(float), hipMemcpyDeviceToHost));
      return to;
    };
    const auto run = [&](const Route& r, const hip::DeviceLoraPlan* plan) {
      const Executor::Scratch base = exec.s_;
      clear_caches();
      const bool calibrated = SetDecodeOverlap(exec, r.overlap);
      exec.pass_lora_ = plan;
      const bool ok =
          r.packed
              ? exec.MoeBatch(l, input.data(), output.data(), r.rows, &error)
              : exec.Moe(l, input.data(), output.data(), r.rows, &error);
      exec.pass_lora_ = nullptr;
      SetDecodeOverlap(exec, calibrated);
      Require(ok, error);
      HIP_CHECK(hipDeviceSynchronize());
      const std::size_t n = std::size_t{r.rows} * ff;
      Result result;
      // The F16 down route reads F16 activation rows and keeps the gate.
      result.half = !r.packed && MatrixRows(r.rows) &&
                    exec.DenseF16Route(l.shexp_down, r.rows);
      if (result.half) {
        std::vector<__half> h(n);
        HIP_CHECK(hipMemcpy(h.data(), base.shexp_half, n * sizeof(__half),
                            hipMemcpyDeviceToHost));
        result.act.resize(n);
        std::ranges::transform(h, result.act.begin(),
                               [](__half e) { return __half2float(e); });
        result.gate = copy(base.shexp_up, n);
      } else {
        result.act = copy(base.shexp_up, n);
      }
      result.up = copy(base.shexp_gate, n);
      result.shared = copy(base.shexp_out, std::size_t{r.rows} * hidden);
      result.out = copy(output.data(), std::size_t{r.rows} * hidden);
      return result;
    };
    // The route's projections in its own row groups, then the plan's updates.
    const auto replay = [&](const Route& r, const hip::DeviceLoraPlan& plan) {
      clear_caches();
      const std::uint32_t group = r.packed ? kVecBatch : r.rows;
      for (std::uint32_t r0 = 0; r0 < r.rows; r0 += group) {
        const auto n = std::min(group, r.rows - r0);
        const float* xr = input.data() + std::size_t{r0} * hidden;
        float* g = replay_gate.data() + std::size_t{r0} * ff;
        float* u = replay_up.data() + std::size_t{r0} * ff;
        const bool paired =
            !MatrixRows(n) && l.shexp_gate.f16_projection &&
            l.shexp_up.f16_projection &&
            SmallGemmPair(l.shexp_gate.data, l.shexp_up.data, WeightType::kF16,
                          xr, g, u, n, ff, ff, hidden, exec.stream());
        Require(paired || (exec.Dense(l.shexp_gate, xr, g, n, &error) &&
                           exec.Dense(l.shexp_up, xr, u, n, &error)),
                error);
        const auto regime = MatrixRows(n) ? hip::LowRankRegime::Matrix
                                          : hip::LowRankRegime::SmallRows;
        for (const auto& [slot, y] : {std::pair{Executor::kLoraSharedGate, g},
                                      std::pair{Executor::kLoraSharedUp, u}}) {
          const auto site = Executor::LoraSite(il, slot);
          if (!plan.sites[site].empty())
            plan.Add(site, xr, y, n, regime, exec.stream());
        }
      }
      HIP_CHECK(hipDeviceSynchronize());
      const std::size_t n = std::size_t{r.rows} * ff;
      return std::pair{copy(replay_gate.data(), n), copy(replay_up.data(), n)};
    };
    const bool overlaps = l.shexp_gate.type == GgmlType::kQ8_0 &&
                          l.shexp_up.type == GgmlType::kQ8_0 &&
                          l.shexp_down.type == GgmlType::kQ8_0;
    const Route decode{"decode", 1, false, false, false};
    std::vector<Route> routes{decode,
                              {"five rows", 5, false, false, false},
                              {"prompt", kMaxRows, true, false, false},
                              {"packed", 13, false, true, false}};
    if (overlaps)
      routes.push_back({"overlapped decode", 1, false, false, true});
    constexpr std::array<Pick, 4> picks{{{true, true, true},
                                         {true, true, false},
                                         {true, false, false},
                                         {false, true, false}}};
    std::array<Result, picks.size()> serial;
    double worst_act = 0, worst_up = 0;
    for (const auto& r : routes) {
      const PrefillPhase phase(r.prefill);
      const auto stock = run(r, nullptr);
      const auto u0 = replay(r, *make_plan({false, false, false})).second;
      std::vector<float> with_down;
      double route_act = 0, route_up = 0;
      bool route_half = false;
      for (std::size_t p = 0; p < picks.size(); ++p) {
        const auto pick = picks[p];
        const auto plan = make_plan(pick);
        const auto got = run(r, plan.get());
        route_half = got.half;
        const auto [g, u] = replay(r, *plan);
        const std::string label =
            std::string(r.name) + (pick.gate ? " gate" : "") +
            (pick.up ? " up" : "") + (pick.down ? " down" : "");
        Require(BitEqual(u, got.up) && (!got.half || BitEqual(g, got.gate)),
                label + ": replayed projections differ");
        // The up rows hold one negation on the hooked channels only.
        double error_sq = 0, norm_sq = 0;
        for (std::size_t i = 0; i < u.size(); ++i) {
          const auto o = i % ff;
          if (pick.up && o >= kUpFirst && o < kUpFirst + rank) {
            error_sq += (double(u[i]) + u0[i]) * (double(u[i]) + u0[i]);
            norm_sq += 4.0 * u0[i] * u0[i];
          } else {
            Require(u[i] == u0[i], label + ": an unhooked up channel changed");
          }
        }
        if (pick.up) {
          const double relative = std::sqrt(error_sq / norm_sq);
          Require(norm_sq > 0 && relative < 0.05,
                  label + ": up update missing or repeated");
          route_up = std::max(route_up, relative);
        }
        // Tiled Q8 down input leaves no activation rows to read.
        if (got.half || !r.prefill || pick.down) {
          for (std::size_t i = 0; i < got.act.size(); ++i) {
            const double expected =
                g[i] / (1.0 + std::exp(-double(g[i]))) * u[i];
            // The engine's fast exp rounds its scaled argument, so its
            // relative error grows with |g|.
            const double relative = 5e-7 + std::abs(g[i]) * 0x1p-23;
            const double tolerance =
                1e-7 + (got.half ? std::max(std::abs(expected) *
                                                (1.0 / 2048 + relative),
                                            0x1p-25)
                                 : relative * std::abs(expected));
            const double ratio = std::abs(got.act[i] - expected) / tolerance;
            Require(ratio <= 1, label +
                                    ": activation differs from FP64 "
                                    "SwiGLU of the updated projections");
            route_act = std::max(route_act, ratio);
          }
        }
        Require(!BitEqual(stock.shared, got.shared),
                label + ": the shared output kept its stock bytes");
        if (pick.down)
          with_down = got.shared;
        else if (pick.gate && pick.up)
          Require(BitEqual(with_down, got.shared),
                  label + ": the shared output depends on a zero down term");
        if (&r == &routes.front())
          serial[p] = got;
        else if (r.overlap)
          Require(BitEqual(serial[p].act, got.act) &&
                      BitEqual(serial[p].up, got.up) &&
                      BitEqual(serial[p].shared, got.shared) &&
                      BitEqual(serial[p].out, got.out),
                  label + ": the side stream changed the shared expert");
      }
      std::cout << "shared gate/up " << r.name << " (" << r.rows
                << " rows): up relative error " << route_up << ", "
                << (route_half ? "F16" : "F32") << " activation " << route_act
                << " of tolerance\n";
      worst_up = std::max(worst_up, route_up);
      worst_act = std::max(worst_act, route_act);
    }
    std::cout << "shared gate/up: " << routes.size()
              << " routes, up relative error " << worst_up
              << " limit 0.05, activation worst " << worst_act
              << " of tolerance\n";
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
    plan.sites.resize(Executor::LoraSiteCount(c.num_layers));
    plan.sites[site].push_back({{{.single = da.data()},
                                 {.single = db.data()},
                                 site,
                                 c.shared_expert_ff,
                                 c.hidden_size,
                                 1},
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

  // Every trunk layer's routed down projection through the decode, matrix
  // (WMMA, as in a short prefill chunk), prefill (WMMA on 128-row tiles) and
  // packed routes, stock against a plan holding only that site.
  // The real router picks the experts and unequal weights. Upstream rows are
  // unchanged; each unweighted (token, slot) row moves by the FP64 update of
  // its own expert from the original GGUF factors; the epilogue weights the
  // moved rows.
  static void CheckRoutedRoutes(
      Executor& exec, const hip::DeviceLoraPlan& full,
      std::span<const test::dense_lora::Adapter> adapters) {
    using test::dense_lora::DownloadRows, test::dense_lora::Require;
    const auto& c = exec.config();
    const std::uint32_t used = c.num_experts_used, ff = c.expert_ff,
                        hidden = c.hidden_size;
    enum Route {
      kDecode,
      kMatrix,
      kPrefill,
      kBatch,
      kSingle,
      kMidDecode,
      kShortPrefill
    };
    constexpr std::array<std::uint32_t, 7> rows{3, 40, 40, 13, 1, 13, 3};
    std::array<std::unique_ptr<test::DeviceBuffer<float>>, rows.size()> inputs;
    test::dense_lora::Generator gen(5101);
    for (std::size_t r = 0; r < rows.size(); ++r) {
      std::vector<float> x(std::size_t{rows[r]} * hidden);
      for (auto& v : x)
        v = gen.Next() * 0.5F;
      inputs[r] = std::make_unique<test::DeviceBuffer<float>>(x);
    }
    test::DeviceBuffer<float> output(std::size_t{rows[kMatrix]} * hidden);
    struct Run {
      std::vector<std::int32_t> ids;
      std::vector<float> weights, x, down, out;
    };
    std::string error;
    const auto run = [&](const DeviceLayer& l, Route route,
                         const hip::DeviceLoraPlan* plan, bool* half) {
      const std::uint32_t n = rows[route];
      const Executor::Scratch base = exec.s_;
      exec.DropReadyQ8();
      exec.q8t_src_ = nullptr;
      exec.half_src_ = nullptr;
      const PrefillPhase phase(route == kPrefill || route == kShortPrefill);
      if (route == kSingle) {
        // Decode's HC mixer leaves a ready Q8_1 row for the fused routed
        // launch.
        const auto* x = inputs[route]->data();
        Require(qwen4exp_mmq_quantize_q8_1(x, base.mixed_q8_1, 1, hidden,
                                           exec.stream()) == 0,
                "quantizing the single decode row");
        exec.mixed_q8_ready_ = {x, base.mixed_q8_1, 1, hidden};
      }
      *half = route != kBatch && exec.WmmaExperts(l, n);
      exec.pass_lora_ = plan;
      const bool ok = route == kBatch ? exec.MoeBatch(l, inputs[route]->data(),
                                                      output.data(), n, &error)
                                      : exec.Moe(l, inputs[route]->data(),
                                                 output.data(), n, &error);
      exec.pass_lora_ = nullptr;
      Require(ok, error);
      Require(route != kPrefill || !*half || exec.routed_wide_tiles_ > 0,
              "prefill did not take the 128-row routed tiles");
      HIP_CHECK(hipStreamSynchronize(exec.stream()));
      const std::size_t slots = std::size_t{n} * used;
      Run result{std::vector<std::int32_t>(slots), {}, {}, {}, {}};
      HIP_CHECK(hipMemcpy(result.ids.data(), base.ids,
                          slots * sizeof(std::int32_t), hipMemcpyDeviceToHost));
      result.weights = DownloadRows(base.weights, {slots, 1}, false);
      result.x = DownloadRows(*half ? static_cast<const void*>(base.up_e)
                                    : static_cast<const void*>(base.gate_e),
                              {slots, ff}, *half);
      // Prefill without an adapter leaves gaps between its F16 expert rows.
      result.down = DownloadRows(
          base.down_e, {slots, hidden, *half ? exec.expert_stride_ : 0}, *half);
      result.out = DownloadRows(output.data(), {n, hidden}, false);
      return result;
    };
    struct Term {
      std::vector<double> a, b;
      std::size_t rank;
      double multiplier;
      bool round_a, round_b, half_factors;
    };
    double worst_f32 = 0, worst_f16 = 0, worst_weighted = 0;
    // decode, WMMA, tiled, prefill WMMA, prefill tiled, vector, chunked,
    // single fused, single fallback, mid decode, short prefill WMMA, tiled
    std::array<unsigned, 12> taken{};
    unsigned distinct_weights = 0, permuted = 0, repeated = 0, layers = 0;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      const auto& l = exec.model_->layers()[il];
      const auto site = Executor::LoraSite(il, Executor::kLoraRoutedDown);
      const std::string name =
          "blk." + std::to_string(il) + ".ffn_down_exps.weight";
      std::vector<Term> terms;
      for (const auto& adapter : adapters) {
        const auto* ta = adapter.reference->FindTensor(name + ".lora_a");
        if (!ta)
          continue;
        const auto* tb = adapter.reference->FindTensor(name + ".lora_b");
        Require(tb != nullptr, name + ": missing B factor");
        const auto& pair = test::dense_lora::DeviceFactor(adapter, site);
        const auto rank = ta->dimensions.at(1);
        // As registration and serving: either alpha key, and the scale
        // alone without a nonzero alpha.
        const double alpha = Alpha(*adapter.reference);
        terms.push_back({test::dense_lora::OriginalFactor(*ta),
                         test::dense_lora::OriginalFactor(*tb), rank,
                         alpha == 0
                             ? adapter.scale
                             : double(adapter.scale) * alpha / double(rank),
                         pair.a.half && ta->type != core::GgmlType::kF16,
                         pair.b.half && tb->type != core::GgmlType::kF16,
                         pair.a.half && pair.b.half});
      }
      if (terms.empty())
        continue;
      ++layers;
      Require(full.sites[site].size() == terms.size(),
              name + ": plan and file terms differ");
      hip::DeviceLoraPlan plan;
      plan.sites.resize(full.sites.size());
      plan.sites[site] = full.sites[site];
      for (const Route route : {kDecode, kMatrix, kPrefill, kBatch, kSingle,
                                kMidDecode, kShortPrefill}) {
        bool half = false;
        const auto stock = run(l, route, nullptr, &half);
        const auto active = run(l, route, &plan, &half);
        const bool vector = (l.ffn_gate_exps.type == core::GgmlType::kQ4_K ||
                             l.ffn_gate_exps.type == core::GgmlType::kQ5_K) &&
                            l.ffn_up_exps.type == l.ffn_gate_exps.type;
        ++taken[route == kSingle ? (exec.FusedDownInput(l) && !half ? 7 : 8)
                : route == kMidDecode    ? 9
                : route == kShortPrefill ? (half ? 10 : 11)
                : route == kDecode       ? 0
                : route == kMatrix       ? (half ? 1 : 2)
                : route == kPrefill      ? (half ? 3 : 4)
                                         : (vector ? 5 : 6)];
        Require(stock.ids == active.ids &&
                    test::dense_lora::BitEqual(stock.weights, active.weights) &&
                    test::dense_lora::BitEqual(stock.x, active.x),
                name + ": routing or the down input changed");
        const std::uint32_t n = rows[route];
        double moved = 0;
        for (std::uint32_t t = 0; t < n; ++t) {
          std::vector<double> sum(hidden), scale(hidden);
          bool ascending = true;
          for (std::uint32_t k = 0; k < used; ++k) {
            const std::size_t s = std::size_t{t} * used + k;
            Require(stock.ids[s] >= 0 && static_cast<std::uint32_t>(
                                             stock.ids[s]) < c.num_experts,
                    name + ": route " + std::to_string(route) + " slot " +
                        std::to_string(s) + " has expert " +
                        std::to_string(stock.ids[s]));
            const auto expert = static_cast<std::size_t>(stock.ids[s]);
            if (k > 0) {
              ascending = ascending && stock.ids[s - 1] < stock.ids[s];
              distinct_weights += stock.weights[s] != stock.weights[s - 1];
            }
            if (t > 0)
              for (std::uint32_t j = 0; j < used; ++j)
                repeated += stock.ids[s] == stock.ids[s - used - k + j];
            const float* x = stock.x.data() + s * ff;
            // Each term in turn, as the plan launches them.
            std::vector<double> expected(hidden), bound(hidden);
            double row = 0;
            for (std::uint32_t o = 0; o < hidden; ++o)
              expected[o] = stock.down[s * hidden + o];
            for (const auto& term : terms) {
              const auto dot = test::dense_lora::Shrink(
                  std::span(term.a).subspan(expert * term.rank * ff,
                                            term.rank * ff),
                  std::span(x, ff), term.rank, true, term.round_a);
              const bool tile = half && term.half_factors && term.rank > 4 &&
                                std::abs(term.multiplier) >= 0x1p-80 &&
                                std::abs(term.multiplier) <= 0x1p24;
              std::vector<double> w(term.rank);
              for (std::uint32_t o = 0; o < hidden; ++o) {
                double delta = 0, size = 0;
                for (std::size_t r = 0; r < term.rank; ++r) {
                  const double b =
                      term.b[(expert * hidden + o) * term.rank + r];
                  w[r] = term.multiplier * b;
                  bound[o] += test::dense_lora::StorageSlack(
                      term.multiplier, b, term.round_b, dot.magnitude[r],
                      dot.a_error[r]);
                  delta += w[r] * dot.t[r];
                  size += std::abs(w[r]) * dot.magnitude[r];
                }
                expected[o] += delta;
                if (tile)
                  bound[o] += test::dense_lora::TileSlack(dot, w, size, ff);
                // An F16 row rounds after each term: half a unit each (with
                // slack for the rounded partial sum), at least half the
                // subnormal step.
                bound[o] +=
                    half ? std::max(std::abs(expected[o]) * (1.0 / 2048 + 2e-6),
                                    0x1p-25) +
                               1e-6 * size
                         : 1e-6 * size;
              }
            }
            for (std::uint32_t o = 0; o < hidden; ++o) {
              const double got = active.down[s * hidden + o];
              const double base = stock.down[s * hidden + o];
              const double tolerance =
                  bound[o] +
                  (half ? 0.0
                        : 2 * std::numeric_limits<float>::epsilon() *
                              (std::abs(base) + std::abs(expected[o])));
              const double ratio =
                  std::abs(got - expected[o]) / std::max(1e-30, tolerance);
              Require(std::isfinite(ratio), name + ": nonfinite row");
              (half ? worst_f16 : worst_f32) =
                  std::max(half ? worst_f16 : worst_f32, ratio);
              moved = std::max(moved, std::abs(got - base));
              row = std::max(row, ratio);
              const double w = stock.weights[s];
              sum[o] += w * (got - base);
              scale[o] += std::abs(w) * (std::abs(got) + std::abs(base));
            }
            Require(row <= 1, name + ": route " + std::to_string(route) +
                                  (half ? " F16" : " F32") + " row " +
                                  std::to_string(s) +
                                  " misses the FP64 update by " +
                                  std::to_string(row) + " of tolerance");
          }
          permuted += !ascending;
          for (std::uint32_t o = 0; o < hidden; ++o) {
            const std::size_t i = std::size_t{t} * hidden + o;
            const double change = double(active.out[i]) - stock.out[i];
            const double tolerance = 16 *
                                         std::numeric_limits<float>::epsilon() *
                                         (scale[o] + std::abs(active.out[i]) +
                                          std::abs(stock.out[i])) +
                                     1e-30;
            const double ratio = std::abs(change - sum[o]) / tolerance;
            worst_weighted = std::max(worst_weighted, ratio);
            Require(ratio <= 1, name +
                                    ": the epilogue did not weight the "
                                    "moved rows");
          }
        }
        Require(moved > 0, name + ": the update did not reach this route");
      }
    }
    Require(layers > 0 && distinct_weights > 0 && permuted > 0 && repeated > 0,
            "uninformative routed fixture or routing");
    std::cout << "routed down " << layers << " layers: decode " << taken[0]
              << ", WMMA " << taken[1] << ", tiled " << taken[2]
              << ", prefill WMMA " << taken[3] << ", prefill tiled " << taken[4]
              << ", packed vector " << taken[5] << ", packed chunked "
              << taken[6] << ", single fused " << taken[7]
              << ", single fallback " << taken[8] << ", mid decode " << taken[9]
              << ", short prefill WMMA " << taken[10]
              << ", short prefill tiled " << taken[11]
              << "; FP32 worst=" << worst_f32 << " FP16 worst=" << worst_f16
              << " weighted worst=" << worst_weighted << " limit=1\n";
  }
};
}  // namespace gufo::models::qwen4exp::rocm

namespace {
using namespace gufo;
using namespace test::dense_lora;
using test::DeviceBuffer;
namespace q = models::qwen4exp;
namespace fn = ext::qwen::qwen4exp;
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

// Dense sites in GGUF order within each projection, independently of the
// binder.
std::vector<Site> Sites(const q::Config& c) {
  std::vector<Site> sites;
  for (unsigned i = 0; i < c.num_layers; ++i) {
    const std::string block = "blk." + std::to_string(i) + ".";
    const bool recurrent = c.IsLinearLayer(i);
    sites.push_back(
        {block + (recurrent ? "ssm_out.weight" : "attn_output.weight"), i,
         recurrent ? c.SsmValueDim() : c.AttentionQDim(), c.hidden_size,
         recurrent, false, Exec::LoraSite(i, Exec::kLoraMixerOut)});
    sites.push_back({block + "ffn_down_shexp.weight", i, c.shared_expert_ff,
                     c.hidden_size, false, true,
                     Exec::LoraSite(i, Exec::kLoraSharedDown)});
  }
  // Keep the output sites first for the recurrent oracle and adapters
  // covering just the original two dense sites per layer.
  for (unsigned i = 0; i < c.num_layers; ++i) {
    const auto input = [&](Exec::LoraSlot slot, const char* role,
                           unsigned width) {
      sites.push_back({"blk." + std::to_string(i) + "." + role + ".weight", i,
                       c.hidden_size, width, false, false,
                       Exec::LoraSite(i, slot)});
    };
    if (!c.IsLinearLayer(i)) {
      input(Exec::kLoraAttnQ, "attn_q", 2 * c.AttentionQDim());
      input(Exec::kLoraAttnK, "attn_k", c.AttentionKvDim());
      input(Exec::kLoraAttnV, "attn_v", c.AttentionKvDim());
    } else if (c.MatchGeometry() == q::kQwen4_35B_A3BGeometry) {
      input(Exec::kLoraSsmQkv, "attn_qkv_gate",
            c.SsmConvChannels() + c.SsmValueDim());
    } else {
      input(Exec::kLoraSsmQkv, "attn_qkv", c.SsmConvChannels());
      input(Exec::kLoraSsmGate, "attn_gate", c.SsmValueDim());
    }
    input(Exec::kLoraSharedGate, "ffn_gate_shexp", c.shared_expert_ff);
    input(Exec::kLoraSharedUp, "ffn_up_shexp", c.shared_expert_ff);
  }
  sites.push_back({"output.weight", c.num_layers, c.hidden_size, c.vocab_size,
                   false, false, Exec::OutputLoraSite(c.num_layers)});
  return sites;
}

// Generated factors at every dense site (WriteDenseFixture's ranks) and,
// when the model declares them, each trunk layer's routed expert stack.
void WriteFixture(const q::Config& c, std::span<const Site> sites,
                  const std::filesystem::path& path, unsigned seed) {
  std::vector<test_fixture::FactorFixture> factors;
  auto metadata = test_fixture::TextLoraMetadata("qwen4exp");
  metadata.AddMetadataFloat32("adapter.lora.alpha", 0.0625F);
  for (const auto& s : sites) {
    constexpr std::array ranks{1U, 3U, 7U, 16U};
    auto rank = ranks[(s.layer + seed + s.down) % ranks.size()];
    factors.push_back({s.name + ".lora_a", {s.inputs, rank}});
    factors.push_back({s.name + ".lora_b", {rank, s.outputs}});
  }
  if (QWEN4EXP_TEST_MODEL_NS::Traits().TextLoraSites().routed_down)
    for (unsigned i = 0; i < c.num_layers; ++i) {
      const std::uint64_t rank = i == 0 ? 5 : 1 + (i + seed) % 2;
      const auto name = "blk." + std::to_string(i) + ".ffn_down_exps.weight";
      factors.push_back({name + ".lora_a", {c.expert_ff, rank, c.num_experts}});
      factors.push_back(
          {name + ".lora_b", {rank, c.hidden_size, c.num_experts}});
    }
  test_fixture::WriteTextLora(path, std::move(metadata), factors, seed);
}

// The dense updates in Sites() order, as the shared oracle indexes them.
std::unique_ptr<hip::DeviceLoraPlan> DensePlan(
    q::Model& model, std::span<const Site> sites,
    std::span<const Adapter> adapters, DeviceBuffer<float>& scratch) {
  std::unique_ptr<hip::DeviceLoraPlan> plan, retired;
  hip::DeviceLoraPlan::Install(plan, retired, model.LoraModel(),
                               Exec::LoraSiteCount(model.config().num_layers),
                               Select(adapters),
                               {scratch.data(), scratch.size()});
  decltype(plan->sites) dense;
  for (const auto& site : sites)
    dense.push_back(std::move(plan->sites[site.id]));
  plan->sites = std::move(dense);
  return plan;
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
  DeviceBuffer<float> scratch(hip::kLoraScratchFloats);
  CheckSites(*DensePlan(model, sites, adapters, scratch), sites, adapters);
}

// Only the head differs. Read the actual normalized row left by AR decode
// and compare every updated logit with the original GGUF factors in FP64.
void CheckHead(q::Model& m, const Site& head, std::span<const Adapter> file) {
  std::string error;
  auto stock = m.CreateSession(Mode::kAutoregressive, 2048, &error);
  auto adapted = m.CreateSession(Mode::kAutoregressive, 2048, &error);
  Require(stock && adapted, error);
  const auto prompt = m.Tokenize("Name three rivers that cross a border.");
  const auto selection = Select(file);
  // Serving drops zero-scale terms. Even a directly installed head pair
  // with multiplier zero must leave the stock projection unchanged.
  auto zero = std::make_shared<ext::TextLoraSelection>(*selection);
  zero->front().scale = 0;
  zero->front().multipliers.front() = 0;
  adapted->InstallLora(zero);
  Require(stock->Sync(prompt, &error) && adapted->Sync(prompt, &error), error);
  Require(BitEqual(stock->Logits(), adapted->Logits()),
          "zero-scale output.weight changed prefill logits");
  Require(stock->Evaluate(42, &error) && adapted->Evaluate(42, &error), error);
  Require(BitEqual(stock->Logits(), adapted->Logits()),
          "zero-scale output.weight changed decode logits");
  adapted->InstallLora(selection);
  Require(adapted->Sync(prompt, &error) && adapted->Evaluate(42, &error),
          error);
  const auto x =
      q::rocm::ExecutorTestAccess::HeadInput(q::LoraTestAccess::Executor(m));
  const auto ratio =
      ErrorRatio(head, file, x, stock->Logits(), adapted->Logits());
  Require(ratio <= 1, "output.weight decode delta differs from FP64");
  q::rocm::ExecutorTestAccess::CheckMtpHead(q::LoraTestAccess::Executor(m),
                                            q::LoraTestAccess::State(*adapted));
  auto snapshot = adapted->SaveSnapshot(&error);
  Require(bool(snapshot), error);
  Require(!stock->RestoreSnapshot(*snapshot, &error),
          "stock restored head-adapted logits");
  auto scaled = std::make_shared<ext::TextLoraSelection>(*selection);
  scaled->front().scale *= 2;
  for (auto& multiplier : scaled->front().multipliers)
    multiplier *= 2;
  stock->InstallLora(scaled);
  Require(!stock->RestoreSnapshot(snapshot->bytes(), &error),
          "restored head-adapted logits at another scale");
  stock->InstallLora(selection);
  Require(stock->RestoreSnapshot(*snapshot, &error) &&
              BitEqual(stock->Logits(), adapted->Logits()),
          error);
  std::cout << "output.weight decode FP64 worst=" << ratio
            << " limit=1; snapshot isolated by selection and scale\n";
}

void CheckRoutedOracle(q::Model& model, std::span<const Adapter> adapters) {
  // Serving's multipliers: the scale alone for an adapter without alpha.
  auto selection = std::make_shared<ext::TextLoraSelection>();
  for (const auto& a : adapters) {
    auto& term = selection->emplace_back(
        ext::TextLoraTerm{a.registration.handle, a.scale, {}});
    for (auto rank : a.registration.ranks)
      term.multipliers.push_back(static_cast<float>(
          a.registration.alpha == 0
              ? a.scale
              : double(a.scale) * a.registration.alpha / rank));
  }
  std::unique_ptr<hip::DeviceLoraPlan> plan, retired;
  hip::DeviceLoraPlan::Install(plan, retired, model.LoraModel(),
                               Exec::LoraSiteCount(model.config().num_layers),
                               std::move(selection), {});
  q::rocm::ExecutorTestAccess::CheckRoutedRoutes(
      q::LoraTestAccess::Executor(model), *plan, adapters);
}

// A router row without finite probabilities selects expert -1. The routed
// update skips that slot (the base projection leaves it zero) and still
// updates a valid neighbour, on the F32 and the F16 rows.
void CheckInactiveSlot(q::Model& model, std::span<const Adapter> adapters) {
  const auto& c = model.config();
  std::unique_ptr<hip::DeviceLoraPlan> plan, retired;
  hip::DeviceLoraPlan::Install(plan, retired, model.LoraModel(),
                               Exec::LoraSiteCount(c.num_layers),
                               Select(adapters), {});
  const auto site = Exec::LoraSite(0, Exec::kLoraRoutedDown);
  const std::array<int, 2> experts{-1, 17};
  Generator gen(6113);
  std::vector<float> x(2 * c.expert_ff), y(2 * c.hidden_size);
  for (auto& v : x)
    v = gen.Next();
  for (auto& v : y)
    v = gen.Next();
  std::vector<__half> xh(x.size()), yh(y.size());
  std::transform(x.begin(), x.end(), xh.begin(), __float2half);
  std::transform(y.begin(), y.end(), yh.begin(), __float2half);
  DeviceBuffer<int> ids{std::span<const int>(experts)};
  DeviceBuffer<float> input(x), output(y);
  DeviceBuffer<__half> input_half(xh), output_half(yh);
  plan->AddIndexed(site, input.data(), output.data(), 2,
                   {ids.data(), nullptr, nullptr}, nullptr);
  plan->AddIndexedFp16(site, input_half.data(), output_half.data(), 2,
                       {ids.data(), nullptr, nullptr}, nullptr);
  const auto f32 = output.CopyToHost();
  const auto f16 = output_half.CopyToHost();
  const auto row = [&](auto& v, std::size_t r) {
    return std::span(v).subspan(r * c.hidden_size, c.hidden_size);
  };
  Require(std::ranges::equal(row(f32, 0), row(y, 0)) &&
              std::memcmp(row(f16, 0).data(), row(yh, 0).data(),
                          c.hidden_size * sizeof(__half)) == 0,
          "an inactive routed slot changed");
  Require(!std::ranges::equal(row(f32, 1), row(y, 1)) &&
              std::memcmp(row(f16, 1).data(), row(yh, 1).data(),
                          c.hidden_size * sizeof(__half)) != 0,
          "the slot beside an inactive one lost its update");
  std::cout << "inactive routed slot kept its rows; its neighbour updated\n";
}

void CheckRecurrentBasis(q::Model& model, std::span<const Site> sites,
                         std::span<const Adapter> adapters) {
  const auto& c = model.config();
  DeviceBuffer<float> lora_scratch(hip::kLoraScratchFloats);
  const auto plan = DensePlan(model, sites, adapters, lora_scratch);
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

// Copies one trunk layer's mixer output (after its adapter update), its
// shared-expert up projection rows (after their update) and shared-expert
// output rows (before the epilogue's gate) on every pass that reaches it; a
// later pass overwrites them.
class CaptureStages final : public ext::qwen::qwen4exp::Stages {
public:
  // Without `reduce` no mixer output is captured and the MoE epilogue may
  // defer to the next combine, as with the default stages.
  explicit CaptureStages(bool reduce) : reduce(reduce) {}
  [[nodiscard]] std::uint32_t Hooks() const override {
    return ext::qwen::qwen4exp::kNoDecodeGraphs |
           (reduce ? ext::qwen::qwen4exp::kReduceOutputs : 0U);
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
    if (!reduce && ctx.layer.index() == layer && ctx.n_tokens == 1025)
      Copy(input, x, ctx.n_tokens, hidden);
    if (!ctx.defaults.MoeFfn(ctx, routing, x, out))
      return false;
    if (ctx.layer.index() == layer) {
      Copy(shared, routing.scratch.shared_out, ctx.n_tokens, hidden);
      // GatedDense writes the up projection to the shared_gate buffer.
      Copy(up, routing.scratch.shared_gate, ctx.n_tokens, ff);
    }
    return true;
  }
  struct Rows {
    std::vector<float> values;
    std::uint32_t rows{0};
  };
  const bool reduce;
  std::uint32_t layer{0}, hidden{0}, ff{0};
  Rows mixer, shared, up, input;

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

// Without a file, the model takes no text LoRA at all.
void CheckLoraRefusal(q::Model& model, std::string_view reason,
                      const std::filesystem::path& file = {}) {
  Require(model.SupportsTextLora() == !file.empty(),
          "unexpected text LoRA capability");
  try {
    (void)model.RegisterLora(file.empty() ? "unused.gguf" : file.string());
  } catch (const std::invalid_argument& e) {
    Require(std::string_view(e.what()).find(reason) != std::string_view::npos,
            e.what());
    return;
  }
  throw std::runtime_error("expected text LoRA refusal");
}

// Each hook reads the rows its projection read, on every route: a plan whose
// factor rows are rows o' of the projection's own base weight W, written to
// columns o, adds m * (W x)[o'] = m * stock[o'] there. The stock output is the
// oracle for A x, so the check needs no knowledge of the buffer the hook
// reads. One site per adapted run, at the first layer of each projection
// kind and weight type; 1-row decode, 40-row and 1,025-row prompts cover the
// vector, matrix and F16 epilogue routes. Upstream rows are stock, and the
// adapted base route may differ in rounding only. The shared up projection
// has no stock rows to read on the fused decode route, so its reference is
// the same plan at multiplier zero. Capturing the mixer output keeps the MoE
// epilogue in place, so the shared up prompts run again on stages that let
// it defer. The wide mixer must write the same F32 FFN input for the
// override with and without a shared up update.
void CheckHookInputs(const std::string& path) {
  std::string error;
  std::shared_ptr<q::Model> m;
  CaptureStages* capture = nullptr;
  const auto load = [&](bool reduce) {
    m.reset();
    auto owned = std::make_unique<CaptureStages>(reduce);
    capture = owned.get();
    m = q::Model::Load(path, Options({}, {}), std::move(owned), nullptr,
                       &error);
    Require(bool(m), error);
    capture->hidden = m->config().hidden_size;
    capture->ff = m->config().shared_expert_ff;
  };
  load(true);
  CheckLoraRefusal(*m,
                   "text LoRA requires the built-in GGUF weights and stages");
  const q::Config c = m->config();
  {
    const auto& weights = q::LoraTestAccess::Weights(*m);
    auto& exec = q::LoraTestAccess::Executor(*m);
    q::rocm::ExecutorTestAccess::CheckMixerInputs(exec, weights);
    q::rocm::ExecutorTestAccess::CheckSharedInputs(exec, weights);
  }
  struct Probe {
    std::uint32_t layer;
    Exec::LoraSlot slot;
    std::string kind;
  };
  const auto tensor = [&](const Probe& probe) -> const q::TensorRef& {
    const auto& l = q::LoraTestAccess::Weights(*m).layers[probe.layer];
    return probe.slot == Exec::kLoraMixerOut
               ? (l.linear ? l.ssm_out : l.attn_out)
           : probe.slot == Exec::kLoraSharedDown ? l.shexp_down
                                                 : l.shexp_up;
  };
  std::vector<Probe> probes;
  std::vector<std::string> seen;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const bool linear = q::LoraTestAccess::Weights(*m).layers[il].linear;
    for (const auto& [slot, kind] :
         {std::pair{Exec::kLoraMixerOut,
                    std::string(linear ? "ssm_out" : "attn_output")},
          std::pair{Exec::kLoraSharedDown, std::string("ffn_down_shexp")},
          std::pair{Exec::kLoraSharedUp, std::string("ffn_up_shexp")}}) {
      const Probe probe{il, slot, kind};
      const auto key =
          kind + "/" + std::to_string(static_cast<int>(tensor(probe).type));
      if (std::ranges::find(seen, key) != seen.end())
        continue;
      seen.push_back(key);
      probes.push_back(probe);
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
    auto& got = slot == Exec::kLoraMixerOut   ? capture->mixer
                : slot == Exec::kLoraSharedUp ? capture->up
                                              : capture->shared;
    Require(got.rows == rows, "capture saw " + std::to_string(got.rows) +
                                  " rows, expected " + std::to_string(rows));
    return got.values;
  };
  double worst = 0;
  unsigned checked = 0;
  const auto check = [&](const Probe& probe,
                         std::initializer_list<std::size_t> lengths) {
    auto& exec = q::LoraTestAccess::Executor(*m);
    capture->layer = probe.layer;
    const auto& w = tensor(probe);
    const auto width = static_cast<std::uint32_t>(w.rows);
    // Factor rows o'_k of W, written to columns o_k: rank kRank.
    std::vector<float> a(kRank * w.cols), b(width * kRank);
    std::array<std::uint32_t, kRank> source{}, target{};
    for (std::uint32_t k = 0; k < kRank; ++k) {
      source[k] = (3 + 131 * k) % width;
      target[k] = (7 + 389 * k) % width;
      q::cpu::DequantizeRow(w, 0, source[k], a.data() + k * w.cols);
      b[target[k] * kRank + k] = 1;
    }
    DeviceBuffer<float> da(a), db(b), scratch(kRank);
    const auto site = Exec::LoraSite(probe.layer, probe.slot);
    const auto plan = [&](float multiplier) {
      auto result = std::make_unique<hip::DeviceLoraPlan>(
          std::span(scratch.data(), scratch.size()));
      result->sites.resize(Exec::LoraSiteCount(c.num_layers));
      result->sites[site].push_back({{{.single = da.data()},
                                      {.single = db.data()},
                                      site,
                                      static_cast<std::uint32_t>(w.cols),
                                      width,
                                      kRank},
                                     multiplier});
      return result;
    };
    for (const std::size_t rows : lengths) {
      const auto stock =
          run(rows, probe.slot,
              probe.slot == Exec::kLoraSharedUp ? plan(0) : nullptr);
      if (!capture->reduce && rows == 1025) {
        const auto materialized = capture->input.values;
        run(rows, probe.slot, nullptr);
        Require(BitEqual(materialized, capture->input.values),
                "custom MoeFfn received stale F32 input");
      }
      const auto half_adds = q::rocm::ExecutorTestAccess::LoraHalfAdds(exec);
      const auto adapted = run(rows, probe.slot, plan(kMultiplier));
      const bool half_route =
          q::rocm::ExecutorTestAccess::LoraHalfAdds(exec) != half_adds;
      double error_sq = 0, expected_sq = 0;
      for (std::size_t r = 0; r < rows; ++r)
        for (std::uint32_t o = 0; o < width; ++o) {
          const std::size_t i = r * width + o;
          double expected = 0;
          for (std::uint32_t k = 0; k < kRank; ++k)
            if (target[k] == o)
              expected += kMultiplier *
                          static_cast<double>(stock[r * width + source[k]]);
          const double delta = static_cast<double>(adapted[i]) - stock[i];
          error_sq += (delta - expected) * (delta - expected);
          expected_sq += expected * expected;
        }
      const double relative = std::sqrt(error_sq / expected_sq);
      Require(std::isfinite(relative) && expected_sq > 0,
              probe.kind + " uninformative hook probe");
      std::cout << "hook " << probe.kind << " layer " << probe.layer << " type "
                << static_cast<int>(w.type) << " rows " << rows << " route "
                << (half_route ? "F16" : "F32")
                << (capture->reduce ? "" : " deferred epilogue")
                << " relative error " << relative << "\n";
      worst = std::max(worst, relative);
      ++checked;
      Require(relative < 0.05, "hook of " + probe.kind + " at layer " +
                                   std::to_string(probe.layer) + " (" +
                                   std::to_string(rows) +
                                   " rows) did not read its projection input");
    }
  };
  for (const auto& probe : probes)
    check(probe, {1, 40, 1025});
  load(false);
  for (const auto& probe : probes)
    if (probe.slot == Exec::kLoraSharedUp)
      check(probe, {40, 1025});
  std::cout << "hook inputs: " << checked << " probes, worst " << worst
            << " limit 0.05\n";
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

// Match the scalar lane at each speculative commit, including the logits
// the next step sees after a rejected suffix.
std::vector<std::int32_t> LockstepAr(q::Session& ar, q::Session& spec,
                                     std::size_t count, std::string& error) {
  sampling::SamplingConfig config;
  config.temperature = 0;
  sampling::SamplerState sampler(config);
  std::vector<std::int32_t> ids;
  while (ids.size() < count) {
    q::Session::DecodeResult step;
    Require(spec.DecodeStep(count - ids.size(), sampler, &step, &error, false),
            error);
    Require(!step.tokens.empty() &&
                Greedy(ar, step.tokens.size(), error) == step.tokens &&
                BitEqual(ar.Logits(), spec.Logits()),
            "speculative frontier differs from AR");
    ids.insert(ids.end(), step.tokens.begin(), step.tokens.end());
  }
  return ids;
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

void CheckPacked(q::Model& m, const Selection& selected,
                 std::span<const std::int32_t> rollback_prefix = {},
                 bool zero_b = false);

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
  LockstepAr(*slot, *mtp, 24, error);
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
  CheckPacked(m, selected, prefix);
}

void CheckPacked(q::Model& m, const Selection& selected,
                 std::span<const std::int32_t> rollback_prefix, bool zero_b) {
  std::string error;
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
    auto ref = m.CreateSession(Mode::kAutoregressive, 2048, &error);
    auto& lane =
        lanes.emplace_back(m.CreateSession(Mode::kSpeculative, 2048, &error));
    Require(ref && lane, error);
    ref->InstallLora(zero_b ? nullptr : selected);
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
  std::cout << "ragged verification 2+7+4 rows exact (" << actual.size()
            << " logits)\n";
  // Custom stages do not defer rollback.
  if (rollback_prefix.empty())
    return;
  // Leave the first lane with a real deferred rollback for both orderings.
  for (bool stock_first : {true, false}) {
    auto& first = *lanes.front();
    first.Reset();
    first.InstallLora(stock_first ? nullptr : selected);
    lanes.back()->InstallLora(stock_first ? selected : nullptr);
    Require(first.Sync(rollback_prefix, &error), error);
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
}

// Adapted decode keeps its tokens and logits with the shared expert on the
// side stream, whichever layout Create calibrated.
void CheckDecodeOverlap(q::Model& m, const Selection& selected) {
  using Access = q::rocm::ExecutorTestAccess;
  auto& exec = q::LoraTestAccess::Executor(m);
  std::string error;
  const auto prefix = m.Tokenize("Name three rivers that cross a border.");
  std::array<std::vector<float>, 2> logits;
  std::array<std::vector<std::int32_t>, 2> ids;
  for (const bool overlap : {false, true}) {
    const bool calibrated = Access::SetDecodeOverlap(exec, overlap);
    auto session = m.CreateSession(Mode::kAutoregressive, 2048, &error);
    Require(bool(session), error);
    session->InstallLora(selected);
    Require(session->Sync(prefix, &error), error);
    ids[overlap] = Greedy(*session, 8, error, &logits[overlap]);
    Access::SetDecodeOverlap(exec, calibrated);
  }
  Require(ids[0] == ids[1] && BitEqual(logits[0], logits[1]),
          "the shared-expert overlap changed adapted decode");
  std::cout << "adapted decode exact with the shared expert overlapped\n";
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
  CheckLoraRefusal(m, "prism.hadamard.version", path);
  std::cout << "Hadamard-marked adapter refused\n";
}

void CheckUnsupportedInputs(q::Model& m, const std::filesystem::path& dir) {
  const auto& c = m.config();
  const auto refused = dir / "fixture-unsupported.gguf";
  const auto reject = [&](std::string name, unsigned width,
                          bool experts = false) {
    if (!name.ends_with(".weight"))
      name = "blk.0." + name + ".weight";
    test_fixture::FactorFixture pair[] = {
        {name + ".lora_a", {c.hidden_size, 1}}, {name + ".lora_b", {1, width}}};
    if (experts)
      for (auto& f : pair)
        f.dims.push_back(c.num_experts);
    test_fixture::WriteTextLora(
        refused, test_fixture::TextLoraMetadata("qwen4exp"), pair);
    try {
      (void)m.RegisterLora(refused.string());
    } catch (const std::invalid_argument& e) {
      Require(std::string_view(e.what()).find(name + " has no declared site") !=
                  std::string_view::npos,
              e.what());
      return;
    }
    throw std::runtime_error("registered " + name);
  };
  if (c.MatchGeometry() == q::kQwen4_35B_A3BGeometry) {
    reject("attn_qkv", c.SsmConvChannels());
    reject("attn_gate", c.SsmValueDim());
  } else {
    reject("attn_qkv_gate", c.SsmConvChannels() + c.SsmValueDim());
  }
  reject("ssm_alpha", c.ssm_num_v_heads);
  reject("ssm_beta", c.ssm_num_v_heads);
  reject("ssm_beta_alpha", 2 * c.ssm_num_v_heads);
  for (const auto* role : {"ffn_gate_exps", "ffn_up_exps"})
    reject(role, c.expert_ff, true);
  // Mirror the binder's fallback when output.weight is absent.
  auto& w = q::LoraTestAccess::Weights(m);
  const auto head = w.output;
  w.output = w.token_embd;
  reject("output.weight", c.vocab_size);
  reject("token_embd.weight", c.vocab_size);
  w.output = head;
  std::cout << "tied head and unsupported input names refused\n";
}

Selection CheckZeroB(q::Model& m, std::span<const Site> inputs,
                     const std::filesystem::path& dir) {
  // Unit scale and zero B exercise the adapted routes without changing
  // any projection. An exact -0.0 logit could become +0.0 on addition;
  // require byte equality for all logits on these prompts.
  const std::filesystem::path files[] = {dir / "fixture-zero.gguf"};
  std::vector<test_fixture::FactorFixture> factors;
  for (const auto& site : inputs) {
    factors.push_back({site.name + ".lora_a", {site.inputs, 1}});
    factors.push_back({site.name + ".lora_b",
                       {1, site.outputs},
                       core::GgmlType::kF32,
                       {},
                       {0}});
  }
  auto metadata = test_fixture::TextLoraMetadata("qwen4exp");
  metadata.AddMetadataFloat32("adapter.lora.alpha", 1);
  test_fixture::WriteTextLora(files[0], std::move(metadata), factors);
  const float unit[] = {1};
  const auto selected = Select(Register(m, files, unit));
  std::string error;
  std::vector<std::int32_t> prompt(1025);
  for (unsigned i = 0; i < prompt.size(); ++i)
    prompt[i] = 100 + (i * 13) % 512;
  for (unsigned n : {40U, 1025U}) {
    auto stock = m.CreateSession(Mode::kAutoregressive, 2048, &error);
    auto zero = m.CreateSession(Mode::kAutoregressive, 2048, &error);
    Require(stock && zero, error);
    zero->InstallLora(selected);
    for (auto* session : {stock.get(), zero.get()})
      Require(session->Sync(std::span(prompt).first(n), &error), error);
    Require(BitEqual(stock->Logits(), zero->Logits()),
            "zero-B prefill changed logits");
    Require(stock->Evaluate(42, &error) && zero->Evaluate(42, &error), error);
    Require(BitEqual(stock->Logits(), zero->Logits()),
            "zero-B decode changed logits");
    std::cout << "zero B at " << inputs.size() << " sites: " << n
              << " rows and decode exact\n";
  }
  CheckPacked(m, selected, {}, true);
  return selected;
}

// Give every Flash-Next adapter site format_state so even stock passes
// take separate projections. Forward their GGUF payloads through Linear.
class AdapterSource final : public fn::WeightSource {
  std::string base_;
  std::unique_ptr<fn::WeightSource> source_ =
      fn::CreateGgufWeightSource("Flash-Next");

public:
  // Keep the real weights independent of the path the engine checks.
  explicit AdapterSource(std::string base) : base_(std::move(base)) {}
  bool Probe(const std::string&) const override {
    return source_->Probe(base_);
  }
  bool Open(const std::string&, const std::string& mtp,
            std::string* error) override {
    return source_->Open(base_, mtp, error);
  }
  bool BindTrunk(q::ModelWeights* w, std::string* error) override {
    if (!source_->BindTrunk(w, error))
      return false;
    if (w->output.type != core::GgmlType::kQ8_0) {
      if (error)
        *error = "adapter fixture requires a Q8_0 head";
      return false;
    }
    w->output.format_state = &w->output.type;
    for (auto& l : w->layers)
      for (auto* t :
           {&l.ssm_qkv, &l.ssm_gate, &l.ssm_out, &l.attn_q, &l.attn_k,
            &l.attn_v, &l.attn_out, &l.shexp_gate, &l.shexp_up, &l.shexp_down})
        if (!t->empty()) {
          // Other types skip the upload's width accounting for the
          // default projection's scratch, or its Q8_0 conversion.
          if (t->type != core::GgmlType::kQ8_0) {
            if (error)
              *error = "adapter fixture forwards only Q8_0 projections, not " +
                       std::string(t->name);
            return false;
          }
          t->format_state = &t->type;
        }
    return true;
  }
  bool DraftHead(const fn::Tensor& output, fn::Tensor* head,
                 std::string*) override {
    *head = {output.data(), core::GgmlType::kQ8_0, output.cols(),
             output.rows()};
    return true;
  }
  bool BindMtp(const q::Config& c, q::MtpWeights* mtp,
               std::string* error) override {
    return source_->BindMtp(c, mtp, error);
  }
  std::unique_ptr<tokenization::QwenTokenizer> Tokenizer(
      const q::Config& c, std::string* error) override {
    return source_->Tokenizer(c, error);
  }
  std::unique_ptr<q::NgramTable> Ngram(const q::ModelWeights& w,
                                       std::string* error) override {
    return source_->Ngram(w, error);
  }
  std::span<const core::GgufMappedRegion> Regions(bool mtp) const override {
    return source_->Regions(mtp);
  }
  std::string ModelName() const override { return source_->ModelName(); }
  std::string VisionPath(const std::string&) const override { return base_; }
  fn::Tensor Upload(const q::TensorRef& t, const fn::UploadHint&,
                    fn::UploadContext& up) override {
    const auto size = t.SizeBytes();
    constexpr std::size_t tail = 4096;
    void* data = nullptr;
    if (!up.Allocate(&data, size + tail) || up.Measuring())
      return {};
    if (!up.CopyFromRegion(t.shard, t.file_offset, size, data) ||
        hipMemsetAsync(static_cast<std::uint8_t*>(data) + size, 0, tail,
                       nullptr) != hipSuccess) {
      up.Fail("adapter fixture upload failed");
      return {};
    }
    return {data,
            t.type,
            static_cast<unsigned>(t.cols),
            static_cast<unsigned>(t.rows),
            1,
            t.format_state};
  }
};

class OptedInStages final : public fn::Stages {
public:
  enum class Fault { None, Omit, Zero, Partial, Shortened, Duplicate, Overlap };
  Fault fault{Fault::None};
  mutable unsigned hook_reads{0};
  std::uint32_t Hooks() const override {
    ++hook_reads;
    return fn::kTextAdapters;
  }
  bool Attach(const fn::Attachment&, std::string*) override {
    Require(hook_reads == 1, "Hooks must run before Attach");
    return true;
  }
  bool Linear(const fn::StageContext& ctx, const fn::Tensor& w,
              const fn::LinearInput& in, float* out) override {
    Require(w.format_state() != nullptr, "expected a stage-run projection");
    const auto type = *static_cast<const core::GgmlType*>(w.format_state());
    const fn::Tensor gguf{w.data(), type, w.cols(), w.rows()};
    // Keep decode arithmetic when a packed projection has more than eight rows.
    const auto chunk = ctx.phase == fn::Phase::kDecode ? 8U : in.rows;
    for (unsigned r = 0; r < in.rows; r += chunk)
      if (!ctx.defaults.Linear(
              ctx, gguf, {in.x + r * w.cols(), std::min(chunk, in.rows - r)},
              out + r * w.rows()))
        return false;
    return true;
  }
  bool MoeFfn(const fn::StageContext& ctx, const fn::MoeRouting& routing,
              const float* x, float* out) override {
    using enum fn::TensorId;
    if (ctx.layer.index() == fn::Layer::kMtp)
      return ctx.defaults.MoeFfn(ctx, routing, x, out);
    if (ctx.layer.index() == 1)
      return ctx.defaults.SharedExpert(ctx, routing, x, false) &&
             ctx.defaults.RoutedExperts(ctx, routing, x, out);
    const auto& s = routing.scratch;
    const auto n = ctx.n_tokens;
    const auto project = [&](fn::TensorId id, const float* src, float* dst) {
      if (!Linear(ctx, ctx.layer.tensor(id), {src, n}, dst))
        return false;
      if (fault == Fault::Omit)
        return true;
      if (fault == Fault::Shortened) {
        fn::StageContext row = ctx;
        row.n_tokens = 1;
        return ctx.defaults.AddAdapter(row, id, src, dst, 1);
      }
      const auto rows = fault == Fault::Zero      ? 0U
                        : fault == Fault::Partial ? n - 1
                                                  : n;
      return ctx.defaults.AddAdapter(ctx, id, src, dst, rows) &&
             (fault != Fault::Duplicate ||
              ctx.defaults.AddAdapter(ctx, id, src, dst, n));
    };
    if (!project(kShexpGate, x, s.shared_up))
      return false;
    // The delegate itself must refuse the gate site claimed above.
    if (fault == Fault::Overlap)
      return ctx.defaults.SharedExpert(ctx, routing, x, false) &&
             ctx.defaults.RoutedExperts(ctx, routing, x, out);
    if (!project(kShexpUp, x, s.shared_gate))
      return false;
    q::rocm::Swiglu(s.shared_up, s.shared_gate,
                    std::size_t{n} * ctx.layer.tensor(kShexpUp).rows(),
                    ctx.stream);
    return project(kShexpDown, s.shared_up, s.shared_out) &&
           ctx.defaults.RoutedExperts(ctx, routing, x, out);
  }
};

void CheckCustomBaseMetadata(const std::string& base,
                             const std::filesystem::path& dir) {
  const auto load = [&](const std::filesystem::path& path,
                        std::unique_ptr<fn::Stages> stages) {
    std::string error;
    auto m = q::Model::Load(path.string(), Options({}, {}), std::move(stages),
                            std::make_unique<AdapterSource>(base), &error);
    Require(bool(m), error);
    return m;
  };
  const auto folded = dir / "folded.gguf";
  test_fixture::GgufBuilder metadata;
  metadata.AddMetadataUint32("prism.hadamard.version", 1);
  test_fixture::WriteTextLora(folded, std::move(metadata), {});
  CheckLoraRefusal(*load(folded, std::make_unique<OptedInStages>()),
                   "Hadamard-folded");

  const auto other = dir / "custom.bin";
  Require(bool(std::ofstream(other) << "not GGUF"), "write custom base");
  CheckLoraRefusal(*load(other, std::make_unique<OptedInStages>()),
                   "cannot verify the base GGUF metadata");
  auto m = load(other, nullptr);
  Require(!q::LoraTestAccess::BaseMetadataUnreadable(*m),
          "checked custom base metadata without text LoRA opt-in");
  std::cout << "custom base metadata: folded, unreadable and opt-out checked\n";
}

void CheckOptedInStages(const std::string& base, const std::string& mtp,
                        std::span<const Site> sites,
                        const std::filesystem::path& dir,
                        const std::filesystem::path& all_sites) {
  CheckCustomBaseMetadata(base, dir);
  std::string error;
  auto stages = std::make_unique<OptedInStages>();
  auto* fixture = stages.get();
  auto m = q::Model::Load(base, Options(mtp, {}), std::move(stages),
                          std::make_unique<AdapterSource>(base), &error);
  Require(m && m->SupportsTextLora(), "stage opt-in failed: " + error);
  Require(fixture->hook_reads == 1, "Hooks called again after Attach");
  // Tagged projections skip the upload's Q8 width accounting, so another
  // tensor must already size the tiled Q8 scratch for the widest of them.
  std::size_t widest = 0;
  for (const auto& l : q::LoraTestAccess::Weights(*m).layers)
    for (const auto* t :
         {&l.ssm_qkv, &l.ssm_gate, &l.ssm_out, &l.attn_q, &l.attn_k, &l.attn_v,
          &l.attn_out, &l.shexp_gate, &l.shexp_up, &l.shexp_down})
      widest = std::max<std::size_t>(widest, t->cols);
  Require(q::LoraTestAccess::Device(*m).max_q8_cols() >= widest,
          "fixture Q8 scratch is narrower than a forwarded projection");
  const auto zero = CheckZeroB(*m, sites, dir);

  std::array<std::int32_t, 40> prompt;
  std::iota(prompt.begin(), prompt.end(), 100);
  auto stock = m->CreateSession(Mode::kAutoregressive, 2048, &error);
  Require(stock && stock->Sync(prompt, &error), error);
  const std::vector<float> prefill(stock->Logits().begin(),
                                   stock->Logits().end());
  Require(stock->Evaluate(42, &error), error);
  for (const auto* role :
       {"attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output",
        "ssm_out", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
        "output"}) {
    const auto suffix = std::string(role) + ".weight";
    std::vector<Site> subset;
    for (const auto& site : sites)
      if (site.name == suffix || site.name.ends_with("." + suffix))
        subset.push_back(site);
    Require(!subset.empty(), "missing stage fixture site");
    const auto& name = subset.front().name;
    const std::array files{dir / (name + ".gguf")};
    WriteDenseFixture("qwen4exp", subset, files[0], 4101);
    auto session = m->CreateSession(Mode::kAutoregressive, 2048, &error);
    Require(bool(session), error);
    const auto selected = Select(Register(*m, files, std::array{1.F}));
    session->InstallLora(selected);
    Require(session->Sync(prompt, &error), error);
    Require(!BitEqual(prefill, session->Logits()),
            name + " skipped at prefill");
    session->InstallLora(nullptr);
    Require(
        session->Sync(prompt, &error) && BitEqual(prefill, session->Logits()),
        name + " did not replay the stock prefix");
    q::rocm::ExecutorTestAccess::SetPlan(q::LoraTestAccess::State(*session), *m,
                                         selected);
    Require(session->Evaluate(42, &error), error);
    Require(!BitEqual(stock->Logits(), session->Logits()),
            name + " skipped at decode");
  }

  stock.reset();
  CheckLoraRefusal(*m, "ffn_down_exps.weight has no declared site", all_sites);
  const std::array dense{dir / "fixture-dense.gguf"};
  WriteDenseFixture("qwen4exp", sites, dense[0], 4101);
  CheckPacked(*m, Select(Register(*m, dense, std::array{1.F})));

  using Fault = OptedInStages::Fault;
  for (const auto& [fault, reason] :
       {std::pair{Fault::Omit, "MoeFfn skipped text LoRA for ffn_gate_shexp"},
        std::pair{Fault::Zero, "need all rows of the MoeFfn call"},
        std::pair{Fault::Partial, "need all rows of the MoeFfn call"},
        std::pair{Fault::Shortened, "need all rows of the MoeFfn call"},
        std::pair{Fault::Duplicate, "applied twice in one MoeFfn call"},
        std::pair{Fault::Overlap, "applied twice in one MoeFfn call"}}) {
    fixture->fault = fault;
    auto bad = m->CreateSession(Mode::kAutoregressive, 2048, &error);
    Require(bool(bad), error);
    bad->InstallLora(zero);
    error.clear();
    Require(!bad->Sync(prompt, &error), "accepted invalid shared update");
    Require(error.find(reason) != std::string::npos, error);
  }
  fixture->fault = Fault::None;
  try {
    (void)m->RegisterSteering("unused.gguf",
                              ext::TextAdapterKind::kSteeringAblation);
    throw std::runtime_error("opted-in stages accepted steering");
  } catch (const std::invalid_argument& e) {
    Require(std::string_view(e.what()).find("steering requires the built-in") !=
                std::string_view::npos,
            e.what());
  }
  std::cout << "opted-in stages: isolated updates, invalid shared updates, "
               "steering checked\n";
}

// An ablation steering vector on every trunk layer, which steers the mixer
// and MoE writes of the layers whose inputs `zero` updates. Zero B leaves
// steered prompt and decode logits byte-equal. One rank-1 update at the last
// layer's shared-expert up, beside the vector, differs from each term alone
// after prefill and after the next decode step, and the pair gives the same
// logits in a packed pass and a 12-row wide verification as alone.
void CheckSteeredInputs(q::Model& m, const Selection& zero,
                        std::span<const Site> sites,
                        const std::filesystem::path& dir) {
  const auto& c = m.config();
  const auto file = dir / "fixture-steering.gguf";
  test_fixture::GgufBuilder metadata;
  metadata.AddMetadataString("general.architecture", "controlvector");
  std::vector<test_fixture::FactorFixture> directions;
  for (unsigned i = 0; i < c.num_layers; ++i)
    directions.push_back({"direction." + std::to_string(i), {c.hidden_size}});
  test_fixture::WriteTextLora(file, std::move(metadata), directions, 4107);
  const ext::TextLoraTerm steering{
      m.RegisterSteering(file.string(), ext::TextAdapterKind::kSteeringAblation)
          .handle,
      1,
      {}};
  const auto steered = [&](const Selection& selection) {
    auto terms = selection
                     ? std::make_shared<ext::TextLoraSelection>(*selection)
                     : std::make_shared<ext::TextLoraSelection>();
    terms->push_back(steering);
    return Selection(std::move(terms));
  };
  std::string error;
  const auto run = [&](const Selection& selection,
                       std::span<const std::int32_t> prompt) {
    auto session = m.CreateSession(Mode::kAutoregressive, 2048, &error);
    Require(bool(session), error);
    session->InstallLora(selection);
    Require(session->Sync(prompt, &error), error);
    return session;
  };
  std::vector<std::int32_t> prompt(1025);
  for (unsigned i = 0; i < prompt.size(); ++i)
    prompt[i] = 100 + (i * 13) % 512;
  for (unsigned n : {40U, 1025U}) {
    const std::array selections{Selection{}, steered(nullptr), steered(zero)};
    std::array<std::vector<float>, 3> logits;
    for (std::size_t i = 0; i < selections.size(); ++i) {
      auto session = run(selections[i], std::span(prompt).first(n));
      logits[i].assign(session->Logits().begin(), session->Logits().end());
      Require(session->Evaluate(42, &error), error);
      logits[i].insert(logits[i].end(), session->Logits().begin(),
                       session->Logits().end());
    }
    Require(!BitEqual(logits[0], logits[1]), "steering changed no logit");
    Require(BitEqual(logits[1], logits[2]), "zero B changed steered logits");
  }
  const auto up = std::ranges::find(
      sites, Exec::LoraSite(c.num_layers - 1, Exec::kLoraSharedUp), &Site::id);
  Require(up != sites.end(), "no last-layer shared up site");
  const std::filesystem::path input_file[] = {dir / "fixture-shared-up.gguf"};
  WriteDenseFixture("qwen4exp", std::span(&*up, 1), input_file[0], 1323, 1);
  const float unit[] = {1};
  const auto input = Select(Register(m, input_file, unit));
  const auto both = steered(input);
  const auto phases = [&](const Selection& selection) {
    auto session = run(selection, std::span(prompt).first(40));
    std::array<std::vector<float>, 2> logits;
    logits[0].assign(session->Logits().begin(), session->Logits().end());
    Require(session->Evaluate(42, &error), error);
    logits[1].assign(session->Logits().begin(), session->Logits().end());
    return logits;
  };
  const auto input_only = phases(input);
  const auto steering_only = phases(steered(nullptr));
  const auto combined = phases(both);
  for (const int phase : {0, 1})
    Require(!BitEqual(combined[phase], input_only[phase]) &&
                !BitEqual(combined[phase], steering_only[phase]),
            std::string(phase ? "decode" : "prefill") +
                ": a steered input update equals one of its terms alone");
  const auto prefix = m.Tokenize("Name three rivers that cross a border.");
  const std::array<std::int32_t, 2> tokens{101, 103};
  std::array<std::unique_ptr<q::Session>, 2> alone, lanes;
  for (std::size_t i = 0; i < 2; ++i) {
    alone[i] = run(both, prefix);
    lanes[i] = run(both, prefix);
    Require(alone[i]->Evaluate(tokens[i], &error), error);
  }
  q::Session::BatchOutcome outcomes[2];
  q::Session::AdvanceRequest requests[]{
      {lanes[0].get(), tokens[0], &outcomes[0]},
      {lanes[1].get(), tokens[1], &outcomes[1]}};
  Require(q::Session::EvaluateBatch(requests, &error) &&
              outcomes[0].completed && outcomes[1].completed,
          error);
  for (std::size_t i = 0; i < 2; ++i)
    Require(BitEqual(lanes[i]->Logits(), alone[i]->Logits()),
            "a steered, adapted lane of a packed pass differs from its solo "
            "pass");
  CheckWide(m, both, prefix);
  std::cout << "steering beside input updates: zero B at 40 and 1025 rows "
               "and decode exact; shared up with steering differs from each "
               "term in prefill and decode, packed lanes match solo\n";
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
  // The checkpoint saves logits separately. Consume its recurrent state too.
  Require(restored->Sync(std::span(prompt).first(1025), &error), error);
  Require(BitEqual(restored->Logits(), through->Logits()),
          "adapted in-pass checkpoint continuation differs");
  // A pass with fewer rows than its checkpoints plus its tail projects each
  // checkpoint's head row on its own. The last one ends the pass, so its
  // logits are the tail row's.
  auto short_pass = make(selected), short_restored = make(selected);
  std::vector<std::unique_ptr<q::SessionSnapshot>> ends;
  const std::uint32_t short_boundaries[] = {101, 102, 103};
  Require(short_pass->Sync(std::span(prompt).first(100), &error) &&
              short_pass->SyncThrough(std::span(prompt).first(103),
                                      short_boundaries, &ends, &error) &&
              ends.size() == 3 &&
              short_restored->RestoreSnapshot(*ends.back(), &error),
          error);
  Require(BitEqual(short_restored->Logits(), short_pass->Logits()),
          "adapted checkpoint of a short pass differs from its tail");
  std::cout << "prefill of 1023/1024/1025 rows split-invariant; checkpoint "
               "and continuation exact; short-pass checkpoint exact\n";
}

// The middle of three equally wide MTP lanes starts a third into the rows.
void PoisonMiddleLane(const float* logits, std::uint32_t* flags,
                      std::size_t rows, std::size_t vocab, hipStream_t stream) {
  HIP_CHECK(hipMemsetAsync(const_cast<float*>(logits) + rows / 3 * vocab, 0xff,
                           sizeof(float), stream));
  hip::CheckLoraLogits(logits, flags, rows, vocab, stream);
}

// Stock and two adapters on one executor: each lane matches its own lone
// session while the others interleave prefill and decode steps. The lanes
// prefill in two pieces of at most eight rows and the lone sessions in one,
// so each selection's prompt is also split-invariant there. A packed
// pass runs only the lanes whose selection matches its first; the others
// fail untouched and continue exactly. An explicitly zero-scaled selection
// keeps stock's greedy tokens (requests drop zero scales before the engine).
void CheckMixedSelections(q::Model& m, std::span<const Adapter> adapters) {
  std::string error;
  const auto make = [&](const Selection& selection) {
    auto session = m.CreateSession(Mode::kAutoregressive, 2048, &error);
    Require(bool(session), error);
    session->InstallLora(selection);
    return session;
  };
  const std::array<Selection, 3> selections{nullptr, Select(adapters.first(1)),
                                            Select(adapters.last(1))};
  const auto prompt =
      m.Tokenize("Describe a lighthouse at night in two short sentences.");
  constexpr std::size_t kTokens = 12;
  std::array<std::unique_ptr<q::Session>, 3> alone, lanes;
  std::array<std::vector<std::int32_t>, 3> expected, ids;
  std::array<std::vector<float>, 3> prefill;
  const std::array splits{prompt.size() / 2, prompt.size()};
  Require(prompt.size() <= 16, "the lanes' prefill pieces exceed eight rows");
  for (std::size_t i = 0; i < 3; ++i) {
    alone[i] = make(selections[i]);
    Require(alone[i]->Sync(prompt, &error), error);
    prefill[i].assign(alone[i]->Logits().begin(), alone[i]->Logits().end());
    expected[i] = Greedy(*alone[i], kTokens, error);
    lanes[i] = make(selections[i]);
  }
  Require(!BitEqual(prefill[0], prefill[1]) &&
              !BitEqual(prefill[0], prefill[2]) &&
              !BitEqual(prefill[1], prefill[2]),
          "uninformative selections");
  for (const auto n : splits)
    for (auto& lane : lanes)
      Require(lane->Sync(std::span(prompt).first(n), &error), error);
  for (std::size_t t = 0; t < kTokens; ++t)
    for (std::size_t i = 0; i < 3; ++i) {
      const auto step = Greedy(*lanes[i], 1, error);
      ids[i].insert(ids[i].end(), step.begin(), step.end());
    }
  for (std::size_t i = 0; i < 3; ++i)
    Require(ids[i] == expected[i] &&
                BitEqual(lanes[i]->Logits(), alone[i]->Logits()),
            "an interleaved selection changed another lane");
  // The second adapter's lane leads: stock and the first adapter refuse.
  q::Session::BatchOutcome outcomes[3];
  const std::array<std::int32_t, 3> tokens{101, 102, 103};
  q::Session::AdvanceRequest requests[]{
      {lanes[2].get(), tokens[2], &outcomes[0]},
      {lanes[0].get(), tokens[0], &outcomes[1]},
      {lanes[1].get(), tokens[1], &outcomes[2]}};
  Require(!q::Session::EvaluateBatch(requests, &error) &&
              outcomes[0].completed && !outcomes[1].completed &&
              !outcomes[2].completed &&
              outcomes[1].error.find("non-independent") != std::string::npos,
          "a mixed packed pass did not keep its first selection alone");
  for (std::size_t i = 0; i < 2; ++i)
    Require(lanes[i]->Position() == alone[i]->Position() &&
                BitEqual(lanes[i]->Logits(), alone[i]->Logits()),
            "a refused lane changed");
  for (std::size_t i = 0; i < 3; ++i) {
    Require(alone[i]->Evaluate(tokens[i], &error) &&
                (i == 2 || lanes[i]->Evaluate(tokens[i], &error)) &&
                BitEqual(lanes[i]->Logits(), alone[i]->Logits()),
            "a lane beside a mixed packed pass differs");
  }
  auto zero = std::make_shared<ext::TextLoraSelection>(*selections[1]);
  for (auto& term : *zero) {
    term.scale = 0;
    std::ranges::fill(term.multipliers, 0.0F);
  }
  auto zeroed = make(zero);
  Require(zeroed->Sync(prompt, &error), error);
  auto stock = make(nullptr);
  Require(stock->Sync(prompt, &error), error);
  const bool bit_equal = BitEqual(zeroed->Logits(), stock->Logits());
  const auto stock_ids = Greedy(*stock, kTokens, error);
  Require(Greedy(*zeroed, kTokens, error) == stock_ids,
          "a zero-scaled selection changed stock's greedy tokens");
  std::cout << "stock and two adapters interleaved exact; a mixed packed pass "
               "ran its leading selection alone; zero scale kept stock tokens"
            << (bit_equal ? " and prompt logits\n"
                          : " (prompt logits differ in the last bits)\n");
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
  if (m.config().MatchGeometry() == q::kFlashNextGeometry)
    std::swap(prompts[0], prompts[2]);  // its alphabet lane drafts nothing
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
  // Seeded lanes decode a fixed count past stop tokens: the adapted head can
  // sample one first, and the lane's reference would then be empty.
  constexpr std::size_t count = 40;
  for (const bool sampled : {false, true}) {
    std::array<sampling::SamplingConfig, 2> configs;
    for (std::size_t lane = 0; lane < configs.size(); ++lane) {
      auto& config = configs[lane];
      config.temperature = sampled ? 0.7F : 0.F;
      // The seeded second lane verifies on the host, downloading all its rows
      // while the first lane's frontier row is still deferred.
      config.top_k = sampled && lane == 1 ? 128 : 16;
      config.seed = lane == 0 ? 713 : 4099;
      if (!sampled)
        config.constraint = constraint;
    }
    if (sampled)
      Require(
          Exec::CanCompactMtpVerification(sampling::SamplerState(configs[0])) &&
              !Exec::CanCompactMtpVerification(
                  sampling::SamplerState(configs[1])),
          "seeded lanes do not split GPU and host verification");
    const auto reference = [&](q::Session& s, const auto& cfg) {
      sampling::SamplerState sampler(cfg);
      std::vector<std::int32_t> ids;
      while (ids.size() < count) {
        q::Session::DecodeResult result;
        Require(s.DecodeStep(count - ids.size(), sampler, &result, &error,
                             !sampled),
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
                              &samplers[lane], &results[lane], !sampled});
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
  // An open-ended continuation lets the adapter change the greedy path.
  const auto prefix =
      m.Tokenize("The city inside the hollow tree was famous for");
  const auto run = [&](const Selection& selection) {
    auto ar = m.CreateSession(Mode::kAutoregressive, 2048, &error);
    auto spec = m.CreateSession(Mode::kSpeculative, 2048, &error);
    Require(ar && spec, error);
    for (auto* session : {ar.get(), spec.get()}) {
      session->InstallLora(selection);
      Require(session->Sync(prefix, &error), error);
    }
    auto ids = LockstepAr(*ar, *spec, 32, error);
    return std::pair{ids, spec->Statistics()};
  };
  const auto [stock_ar, stock_stats] = run(nullptr);
  const auto [adapted_ar, adapted_stats] = run(selected);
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
    // Identical greedy requests decoding in one batch keep one width,
    // whatever their slots learned before (#2170): here one slot's
    // calibration expects every draft to fail.
    auto fresh = m.CreateSession(Mode::kSpeculative, 2048, &error);
    auto used = m.CreateSession(Mode::kSpeculative, 2048, &error);
    Require(fresh && used, error);
    Require(fresh->Sync(prefix, &error) && used->Sync(prefix, &error), error);
    q::LoraTestAccess::DistrustAdaptedDrafts(*used);
    sampling::SamplingConfig config;
    config.temperature = 0;
    config.seed = 31;
    sampling::SamplerState sa(config), sb(config);
    for (std::size_t done = 0; done < 32;) {
      const auto before_a = fresh->Statistics(), before_b = used->Statistics();
      q::Session::DecodeResult ra, rb;
      std::vector<q::Session::DecodeRequest> requests{
          {fresh.get(), 32 - done, &sa, &ra},
          {used.get(), 32 - done, &sb, &rb}};
      Require(q::Session::DecodeBatch(requests, &error), error);
      Require(!ra.tokens.empty() && ra.tokens == rb.tokens &&
                  fresh->Statistics().drafted - before_a.drafted ==
                      used->Statistics().drafted - before_b.drafted &&
                  fresh->Statistics().accepted - before_a.accepted ==
                      used->Statistics().accepted - before_b.accepted,
              "identical batched DFlash2 requests took different widths");
      done += ra.tokens.size();
    }
    Require(fresh->Statistics().drafted > 0,
            "identical batched DFlash2 requests never drafted");
    std::cout << "identical batched DFlash2 requests on differently trained "
                 "slots in lockstep\n";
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
    // Each role's variable, else its entry in the GUFO_MODELS_DIR store.
    const std::pair<const char*, const char*> roles[] = {
        {"_MODEL", QWEN4EXP_TEST_STORE_MODEL},
        {"_MTP_MODEL", QWEN4EXP_TEST_STORE_MTP},
        {"_DFLASH_MODEL", QWEN4EXP_TEST_STORE_DFLASH}};
    for (const auto& [name, stored] : roles) {
      std::string value =
          gufo::testing::ModelPath(stored, (prefix + name).c_str()).string();
      if (value.empty() && std::string_view(name) == "_DFLASH_MODEL")
        value = "-";
      if (value.empty()) {
        std::cerr << "neither GUFO_MODELS_DIR nor " << prefix << "_MODEL and "
                  << prefix << "_MTP_MODEL name the model; skipping\n";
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
    auto config = q::Config::FromGguf(*reader, true, &error);
    Require(config.has_value(), error);
    // Vocabulary size comes from the embedding rows, not GGUF metadata.
    const auto* embedding = reader->FindTensor("token_embd.weight");
    Require(embedding && embedding->dimensions.size() == 2,
            "missing token_embd.weight");
    config->vocab_size = static_cast<std::uint32_t>(embedding->dimensions[1]);
    reader.reset();
    const auto sites = Sites(*config);
    const std::filesystem::path dir = argv[write_only ? 3 : 4];
    std::filesystem::create_directories(dir);
    const std::array files{dir / "fixture-sites.gguf",
                           dir / "fixture-mixed.gguf"};
    WriteFixture(*config, sites, files[0], 4101);
    WriteFixture(*config, sites, files[1], 4103);
    if (write_only)
      return 0;
    constexpr std::array scales{0.75F, -0.5F};
    CheckHookInputs(base);
    if (config->MatchGeometry() == q::kFlashNextGeometry)
      CheckOptedInStages(base, argv[2], sites, dir, files[0]);
    {
      auto model = q::Model::Load(base, Options(argv[2], {}), &error);
      Require(bool(model), error);
      const auto outputs = 2 * config->num_layers;
      CheckUnsupportedInputs(*model, dir);
      const auto zero =
          CheckZeroB(*model, std::span(sites).subspan(outputs), dir);
      const std::array head_file{dir / "fixture-head.gguf"};
      WriteDenseFixture("qwen4exp", std::span(sites).last(1), head_file[0],
                        4103, 37);
      CheckHead(*model, sites.back(),
                Register(*model, head_file, std::array{0.75F}));
      auto adapters = Register(*model, files, scales);
      CheckSteeredInputs(*model, zero, sites, dir);
      q::testing::CheckMixedSteering(
          model, dir,
          {&q::LoraTestAccess::State, &q::LoraTestAccess::Executor,
           &q::rocm::ExecutorTestAccess::PendingRollback,
           &q::rocm::ExecutorTestAccess::SetLogitCheck,
           [](auto& s, const auto& m, const auto& sel) {
             q::rocm::ExecutorTestAccess::SetPlan(s, m, sel);
           }});
      const bool routed =
          QWEN4EXP_TEST_MODEL_NS::Traits().TextLoraSites().routed_down;
      CheckSiteOracle(*model, sites, adapters);
      if (routed) {
        CheckRoutedOracle(*model, adapters);
        CheckInactiveSlot(*model, adapters);
      }
      if (argc == 6) {
        const std::filesystem::path real[] = {argv[5]};
        const float unit[] = {1.0F};
        const auto file = Register(*model, real, unit);
        const auto& original = *file[0].reference;
        if (original.GetMetadataFloat32("adapter.lora.alpha").value_or(0) !=
            0) {
          std::vector<Site> covered;
          for (const auto& site : sites)
            if (original.FindTensor(site.name + ".lora_a"))
              covered.push_back(site);
          if (!covered.empty())
            CheckSiteOracle(*model, covered, file);
          if (file[0].registration.ranks.size() == 1 && !covered.empty() &&
              covered.front().name == "output.weight")
            CheckHead(*model, covered.front(), file);
        }
        if (routed && std::ranges::any_of(
                          file[0].reference->GetTensors(), [](const auto& t) {
                            return t.name.find(".ffn_down_exps.") !=
                                   std::string_view::npos;
                          }))
          CheckRoutedOracle(*model, file);
      }
      CheckRecurrentBasis(*model, sites, adapters);
      q::rocm::ExecutorTestAccess::CheckSharedGate(
          q::LoraTestAccess::Executor(*model));
      CheckMarkedAdapter(*model, sites, dir / "fixture-hadamard.gguf");
      const auto selection = Select(adapters);
      CheckReplay(*model, selection);
      CheckDecodeOverlap(*model, selection);
      CheckSelectionIsolation(*model, selection);
      CheckFailedSwitch(*model, selection);
      CheckForcedFailure(*model, selection);
      CheckYieldPeer(*model, selection);
      CheckGraphWarmup(*model, selection);
      CheckSwitchCheckpoint(*model, selection);
      CheckPrefillBoundaries(*model, selection);
      CheckMixedSelections(*model, adapters);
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
