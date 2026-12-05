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
// verification, lane failure, forced failure cleanup, a peer decoding inside
// an adapted prompt pass, stock graph warm-up after adapted work, a checkpoint
// after a selection change, prefill chunk invariance, the refusal of a
// Hadamard-marked adapter and stock beside two adapters on one executor. The
// DFlash2 pass checks adapted DFlash2 against AR, wide verification and that a
// failed or cancelled lane leaves its neighbours' logits and drafter context
// intact. A model without a DFlash2 drafter takes DFLASH2 as "-": the MTP pass
// then checks the lanes with MTP drafts. ADAPTER adds its own FP64 site checks:
// the dense one for an F32 file that covers every dense site, the routed one
// for its expert stacks.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
// PrefillPhase: the routed oracle drives prompt arithmetic (128-row tiles)
// through ExecutorTestAccess, which already reaches the executor's privates.
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "tests/support/dense_lora_oracle.hpp"
#include "tests/support/lora_nonfinite.hpp"
#include "tests/support/temporary_directory.hpp"
#include QWEN4EXP_TEST_MODEL_OPS
#include QWEN4EXP_TEST_MODEL_TRAITS

namespace gufo::models::qwen4exp {
struct LoraTestAccess {
  static auto& State(Session& session) { return *session.session_; }
  static auto& Executor(Model& model) { return *model.executor_; }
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
    using test::dense_lora::Require;
    const auto& c = exec.config();
    const std::uint32_t used = c.num_experts_used, ff = c.expert_ff,
                        hidden = c.hidden_size;
    enum Route { kDecode, kMatrix, kPrefill, kBatch };
    constexpr std::array<std::uint32_t, 4> rows{3, 40, 40, 13};
    std::array<std::unique_ptr<test::DeviceBuffer<float>>, 4> inputs;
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
    const auto widen = [](const void* device, std::size_t n, bool half) {
      std::vector<float> v(n);
      if (half) {
        std::vector<__half> h(n);
        HIP_CHECK(hipMemcpy(h.data(), device, n * sizeof(__half),
                            hipMemcpyDeviceToHost));
        std::transform(h.begin(), h.end(), v.begin(),
                       [](__half e) { return __half2float(e); });
      } else {
        HIP_CHECK(hipMemcpy(v.data(), device, n * sizeof(float),
                            hipMemcpyDeviceToHost));
      }
      return v;
    };
    std::string error;
    const auto run = [&](const DeviceLayer& l, Route route,
                         const hip::DeviceLoraPlan* plan, bool* half) {
      const std::uint32_t n = rows[route];
      const Executor::Scratch base = exec.s_;
      exec.DropReadyQ8();
      exec.q8t_src_ = nullptr;
      exec.half_src_ = nullptr;
      const PrefillPhase phase(route == kPrefill);
      *half = route != kDecode && route != kBatch && exec.WmmaExperts(l, n);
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
      result.weights = widen(base.weights, slots, false);
      result.x = widen(*half ? static_cast<const void*>(base.up_e)
                             : static_cast<const void*>(base.gate_e),
                       slots * ff, *half);
      result.down = widen(base.down_e, slots * hidden, *half);
      result.out = widen(output.data(), std::size_t{n} * hidden, false);
      return result;
    };
    // The original factors by name, widened from F32 or F16 storage.
    const auto factor = [](const core::GgufReader& gguf,
                           const std::string& name) {
      const auto* t = gguf.FindTensor(name);
      Require(t != nullptr && (t->type == core::GgmlType::kF32 ||
                               t->type == core::GgmlType::kF16),
              name + ": missing or unsupported factor");
      std::vector<float> v(t->ElementCount());
      if (t->type == core::GgmlType::kF32) {
        std::memcpy(v.data(), t->data, v.size() * sizeof(float));
      } else {
        const auto* h = static_cast<const __half*>(t->data);
        for (std::size_t i = 0; i < v.size(); ++i)
          v[i] = __half2float(h[i]);
      }
      return v;
    };
    struct Term {
      std::vector<float> a, b;
      std::size_t rank;
      double multiplier;
    };
    double worst_f32 = 0, worst_f16 = 0, worst_weighted = 0;
    // decode, WMMA, tiled, prefill WMMA, prefill tiled, vector, chunked
    std::array<unsigned, 7> taken{};
    unsigned distinct_weights = 0, permuted = 0, repeated = 0, layers = 0;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      const auto& l = exec.model_->layers()[il];
      const auto site = Executor::LoraSite(il, Executor::kLoraRoutedDown);
      const std::string name =
          "blk." + std::to_string(il) + ".ffn_down_exps.weight";
      std::vector<Term> terms;
      for (const auto& adapter : adapters) {
        if (adapter.reference->FindTensor(name + ".lora_a") == nullptr)
          continue;
        auto a = factor(*adapter.reference, name + ".lora_a");
        const std::size_t rank = a.size() / (std::size_t{ff} * c.num_experts);
        // As registration and serving: either alpha key, and the scale
        // alone without a nonzero alpha.
        const double alpha = Alpha(*adapter.reference);
        terms.push_back(
            {std::move(a), factor(*adapter.reference, name + ".lora_b"), rank,
             alpha == 0 ? adapter.scale
                        : double(adapter.scale) * alpha / double(rank)});
      }
      if (terms.empty())
        continue;
      ++layers;
      Require(full.sites[site].size() == terms.size(),
              name + ": plan and file terms differ");
      hip::DeviceLoraPlan plan;
      plan.sites.resize(full.sites.size());
      plan.sites[site] = full.sites[site];
      for (const Route route : {kDecode, kMatrix, kPrefill, kBatch}) {
        bool half = false;
        const auto stock = run(l, route, nullptr, &half);
        const auto active = run(l, route, &plan, &half);
        const bool vector = l.ffn_gate_exps.type == core::GgmlType::kQ4_K &&
                            l.ffn_up_exps.type == core::GgmlType::kQ4_K;
        ++taken[route == kDecode    ? 0
                : route == kMatrix  ? (half ? 1 : 2)
                : route == kPrefill ? (half ? 3 : 4)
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
              std::vector<double> dot(term.rank), magnitude(term.rank);
              for (std::size_t r = 0; r < term.rank; ++r)
                for (std::uint32_t i = 0; i < ff; ++i) {
                  const double v =
                      double(term.a[(expert * term.rank + r) * ff + i]) * x[i];
                  dot[r] += v;
                  magnitude[r] += std::abs(v);
                }
              for (std::uint32_t o = 0; o < hidden; ++o) {
                double delta = 0, size = 0;
                for (std::size_t r = 0; r < term.rank; ++r) {
                  const double w =
                      term.multiplier *
                      term.b[(expert * hidden + o) * term.rank + r];
                  delta += w * dot[r];
                  size += std::abs(w) * magnitude[r];
                }
                expected[o] += delta;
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
              << taken[6] << "; FP32 worst=" << worst_f32
              << " FP16 worst=" << worst_f16
              << " weighted worst=" << worst_weighted << " limit=1\n";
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

// Generated factors at every dense site (WriteDenseFixture's ranks) and,
// when the model declares them, each trunk layer's routed expert stack.
void WriteFixture(const q::Config& c, std::span<const Site> sites,
                  const std::filesystem::path& path, unsigned seed) {
  std::vector<test_fixture::FactorFixture> factors;
  auto metadata = test_fixture::TextLoraMetadata("qwen4exp");
  metadata.AddMetadataFloat32("adapter.lora.alpha", 0.0625F);
  for (const auto& s : sites) {
    constexpr std::array ranks{1U, 3U, 7U};
    auto rank = ranks[(s.layer + seed + s.down) % ranks.size()];
    factors.push_back({s.name + ".lora_a", {s.inputs, rank}});
    factors.push_back({s.name + ".lora_b", {rank, s.outputs}});
  }
  if (QWEN4EXP_TEST_MODEL_NS::Traits().TextLoraSites().routed_down)
    for (unsigned i = 0; i < c.num_layers; ++i) {
      const std::uint64_t rank = 1 + (i + seed) % 2;
      const auto name = "blk." + std::to_string(i) + ".ffn_down_exps.weight";
      factors.push_back({name + ".lora_a", {c.expert_ff, rank, c.num_experts}});
      factors.push_back(
          {name + ".lora_b", {rank, c.hidden_size, c.num_experts}});
    }
  test_fixture::WriteTextLora(path, std::move(metadata), factors, seed);
}

// The dense sites' updates in Sites() order, two per layer, as the shared
// oracle helpers index them.
std::unique_ptr<hip::DeviceLoraPlan> DensePlan(
    q::Model& model, std::span<const Site> sites,
    std::span<const Adapter> adapters) {
  std::unique_ptr<hip::DeviceLoraPlan> plan, retired;
  hip::DeviceLoraPlan::Install(plan, retired, &model,
                               model.config().num_layers * Exec::kLoraSlots,
                               Select(adapters));
  auto dense = std::make_unique<hip::DeviceLoraPlan>();
  for (const auto& site : sites)
    dense->sites.push_back(plan->sites[Exec::LoraSite(
        site.layer, site.down ? Exec::kLoraSharedDown : Exec::kLoraMixerOut)]);
  return dense;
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
  CheckSites(*DensePlan(model, sites, adapters), sites, adapters);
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
  hip::DeviceLoraPlan::Install(plan, retired, &model,
                               model.config().num_layers * Exec::kLoraSlots,
                               std::move(selection));
  q::rocm::ExecutorTestAccess::CheckRoutedRoutes(
      q::LoraTestAccess::Executor(model), *plan, adapters);
}

// A router row without finite probabilities selects expert -1. The routed
// update skips that slot (the base projection leaves it zero) and still
// updates a valid neighbour, on the F32 and the F16 rows.
void CheckInactiveSlot(q::Model& model, std::span<const Adapter> adapters) {
  const auto& c = model.config();
  std::unique_ptr<hip::DeviceLoraPlan> plan, retired;
  hip::DeviceLoraPlan::Install(
      plan, retired, &model, c.num_layers * Exec::kLoraSlots, Select(adapters));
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

// Whether the shared dense oracle can read `adapter`: F32 factors at every
// site and a nonzero adapter.lora.alpha (it reads no other alpha form).
bool DenseOracleReads(const core::GgufReader& adapter,
                      std::span<const Site> sites) {
  if (adapter.GetMetadataFloat32("adapter.lora.alpha").value_or(0) == 0)
    return false;
  return std::ranges::all_of(sites, [&](const Site& site) {
    const auto* a = adapter.FindTensor(site.name + ".lora_a");
    const auto* b = adapter.FindTensor(site.name + ".lora_b");
    return a && b && a->type == core::GgmlType::kF32 &&
           b->type == core::GgmlType::kF32;
  });
}

void CheckRecurrentBasis(q::Model& model, std::span<const Site> sites,
                         std::span<const Adapter> adapters) {
  const auto& c = model.config();
  const auto plan = DensePlan(model, sites, adapters);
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
              std::string& error, const std::string& what) {
  sampling::SamplingConfig config;
  config.temperature = 0;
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
  slot->InstallLora(selected);
  Require(slot->Logits().empty() &&
              !slot->RestoreSnapshot(*stock_snapshot, &error) &&
              !slot->RestoreSnapshot(stock_snapshot->bytes(), &error),
          "accepted stock frontier under adapter");
  Require(slot->Sync(prefix, &error), error);
  Require(!BitEqual(stock, slot->Logits()), "active prefill equals stock");
  auto adapted_snapshot = slot->SaveSnapshot(&error);
  Require(bool(adapted_snapshot), error);
  const std::vector<float> adapted(slot->Logits().begin(),
                                   slot->Logits().end());
  slot->InstallLora(std::make_shared<const ext::TextLoraSelection>(*selected));
  Require(BitEqual(adapted, slot->Logits()) &&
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

// Stock and two adapters on one executor: each lane matches its own lone
// session while the others interleave prefill and decode steps. A packed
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
  for (const auto n : {prompt.size() / 2, prompt.size()})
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
  Require(Greedy(*zeroed, kTokens, error) == expected[0],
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
    WriteFixture(*config, sites, files[0], 4101);
    WriteFixture(*config, sites, files[1], 4103);
    if (write_only)
      return 0;
    constexpr std::array scales{0.75F, -0.5F};
    {
      auto model = q::Model::Load(base, Options(argv[2], {}), &error);
      Require(bool(model), error);
      auto adapters = Register(*model, files, scales);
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
        if (DenseOracleReads(*file[0].reference, sites))
          CheckSiteOracle(*model, sites, file);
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
      CheckSelectionIsolation(*model, selection);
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
    if (std::string_view(argv[3]) != "-") {
      auto model = q::Model::Load(base, Options({}, argv[3]), &error);
      Require(bool(model), error);
      CheckDflash2(*model, Select(Register(*model, files, scales)));
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
