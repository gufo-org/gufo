#include "src/models/qwen38_flash_next/traits.hpp"

#include <cstdint>
#include <optional>
#include <string_view>

namespace gufo::models::qwen38_flash_next {
namespace {

// gfx1151, pinned Flash-Next Q4 target/Q8 MTP, 2026-09-20. Milliseconds per
// cohort, including catch-up, recursive proposals and target verification.
// Rows are widths 1..8 (width 1 is headless MTP catch-up plus ordinary decode).
// Reproduce with qwen38_flash_next_gpu_probe --cost-audit 0. Allocation and C1
// graph capture are warmed outside the measurement; each row is the median
// of three complete cycles. Use --depth N to audit one depth. See benchmarks.
// C1/d0 was remeasured with invariant MTP cache projections for issue #300.
//
// The C1 sampled-prefix head, same weights, 2026-10-23: fixed token histories
// at depths 0/4096/32768, median of three warmed complete cycles on ROCm
// 7.2.3; matched ROCm 10.1 cycles agree within 2%. Full-head and concurrent
// costs remain separate: pricing the smaller head as a full projection
// unnecessarily shortens profitable draft chains. See the model's ROCM.md.
// Full target-row transfers also retain the original curve in the engine.
constexpr qwen4exp::MtpCostTable kMtpCosts{
    .cycle =
        {
            {
                // Context 0
                {38.5F, 47.3F, 56.1F, 65.7F, 74.1F, 82.2F, 89.7F, 96.8F},  // C1
                {46.1F, 59.6F, 74.0F, 90.5F, 109.0F, 121.2F, 135.9F,
                 145.8F},  // C2
                {57.6F, 80.6F, 108.6F, 131.4F, 161.9F, 183.5F, 213.5F,
                 234.3F},  // C4
                {68.4F, 104.7F, 140.2F, 175.5F, 211.6F, 254.2F, 293.7F,
                 325.8F},  // C6
                {78.7F, 121.9F, 167.4F, 215.7F, 264.7F, 311.2F, 364.1F,
                 411.1F},  // C8
            },
            {
                // Context 4096
                {39.7F, 49.3F, 59.8F, 69.7F, 79.1F, 89.1F, 98.6F, 108.8F},
                {49.1F, 64.3F, 80.5F, 97.1F, 116.6F, 130.9F, 145.3F, 157.2F},
                {62.3F, 87.7F, 118.6F, 142.4F, 173.0F, 197.9F, 228.4F, 255.4F},
                {75.1F, 115.4F, 156.5F, 193.1F, 233.5F, 278.9F, 320.1F, 358.1F},
                {87.9F, 134.3F, 189.7F, 238.6F, 296.0F, 342.8F, 402.1F, 456.0F},
            },
            {
                // Context 32768
                {42.5F, 51.9F, 61.5F, 71.1F, 82.5F, 92.5F, 103.6F, 112.6F},
                {54.9F, 69.0F, 83.2F, 99.6F, 120.5F, 135.3F, 151.4F, 163.7F},
                {73.6F, 96.9F, 125.9F, 150.1F, 185.3F, 212.3F, 243.9F, 266.5F},
                {92.0F, 128.6F, 167.0F, 206.3F, 249.5F, 298.3F, 339.1F, 370.7F},
                {110.1F, 152.5F, 201.8F, 256.0F, 321.9F, 376.1F, 432.0F,
                 490.9F},
            },
        },
    .sampled_subset =
        {
            {34.4F, 42.3F, 47.1F, 53.1F, 59.3F, 64.5F, 72.0F, 78.9F},
            {35.1F, 42.9F, 48.7F, 54.8F, 60.8F, 66.5F, 74.3F, 81.5F},
            {35.2F, 42.9F, 48.9F, 55.1F, 60.9F, 66.5F, 74.4F, 81.5F},
        },
};

// Fit to full seven-draft chains at 15,200 positions of 24 prompts (code,
// prose, tables, mathematics, five languages; thinking on and off), half
// decoded greedily and half with the default sampling, 2026-12-22. The
// greedy and the sampled fits agree within 0.1 on every weight. A verified row
// costs about 4.1 ms and a draft step 1.35 ms, against 14.5 ms per token: 4.1
// / 14.5 = 0.28 to verify, and 5.45 / (0.8 * 14.5) = 0.47 to draft on, with 0.8
// the usual acceptance of the next proposal.
constexpr qwen4exp::MtpSurvival kMtpSurvival{.bias = -0.345F,
                                             .slope = 0.466F,
                                             .first = 0.55F,
                                             .verify = 0.28F,
                                             .draft = 0.47F,
                                             .batch_verify = 0.40F,
                                             .batch_draft = 0.60F};

// incoai's DFlash2 drafter, Q4 target. Cost data
// (qwen38_flash_next_dflash2_costs.inc, Dflash2CostTable in field order:
// expert_sharing, base, slope, step, draft, draft_per_session). One session's
// passes are computed (Dflash2Costs); its expert sharing 0.81 is fit with the
// gfx1151 figures to 2,200 served cycles at short context (2026-12-22, adaptive
// widths: 29.3, 34.7, 39.0, 42.6, 47.1, 51.2, 55.7 and 59.2 ms for 1..8 rows;
// within 0.8 ms), close to the 0.82 its routing traces give, and absorbs what
// the computed pass leaves out. Several sessions' costs, measured on gfx1151
// with HTTP decode, fit 2,600 cycles of 2, 3, 4, 6 and 8 users (2026-12-23,
// rms 0.4-1.3 ms); 5 and 7 are interpolated.
constexpr qwen4exp::Dflash2CostTable kDflash2Costs{
#include "src/models/qwen38_flash_next/qwen38_flash_next_dflash2_costs.inc"
};
// Priors and width rule (qwen38_flash_next_dflash2_priors.inc, Dflash2Priors in
// field order: greedy_prior, sampled_prior, long_run_rate), measured on
// 2026-12-22 with every draft verified: 20 prompts (chat, code, maths, tool
// calls; English, German and Spanish) x 320 tokens, thinking on and off, greedy
// and at the default sampling of each mode.
constexpr qwen4exp::Dflash2Priors kDflash2Priors{
#include "src/models/qwen38_flash_next/qwen38_flash_next_dflash2_priors.inc"
};

class FlashNextTraits final : public qwen4exp::ModelTraits {
public:
  [[nodiscard]] const qwen4exp::Geometry& geometry() const noexcept override {
    return qwen4exp::kFlashNextGeometry;
  }
  [[nodiscard]] std::string_view display_name() const noexcept override {
    return "Qwen3.8-Flash-Next";
  }
  [[nodiscard]] std::string_view state_abi() const noexcept override {
    return "qwen38-flash-next-rocm-session-v1";
  }
  [[nodiscard]] qwen4exp::ContinuationTags continuation_tags()
      const noexcept override {
    return {.model_kind = "qwen38-flash-next",
            .chat_template = "qwen38-reasoning-compiled-v3"};
  }
  [[nodiscard]] tokenization::QwenChatDialect chat_dialect()
      const noexcept override {
    return tokenization::QwenChatDialect::kQwen38;
  }
  [[nodiscard]] const qwen4exp::MtpCostTable& mtp_costs()
      const noexcept override {
    return kMtpCosts;
  }
  [[nodiscard]] const qwen4exp::MtpSurvival* mtp_survival()
      const noexcept override {
    return &kMtpSurvival;
  }
  [[nodiscard]] const qwen4exp::Dflash2CostTable& dflash2_costs()
      const noexcept override {
    return kDflash2Costs;
  }
  [[nodiscard]] const qwen4exp::Dflash2Priors& dflash2_priors()
      const noexcept override {
    return kDflash2Priors;
  }
  // Largest difference of UD-Q4_K_XL, rounded up, measured on 2026-12-25: one
  // and two sessions, contexts of 8,192 and 131,072 tokens, with the vision
  // encoder, without a drafter and with MTP.
  [[nodiscard]] std::optional<std::uint64_t> MemoryNeedError(
      const qwen4exp::MemorySetup& setup) const noexcept override {
    if (!setup.vision || setup.dflash || !setup.Within(2, 8192, 131072))
      return std::nullopt;
    switch (setup.weight_bytes) {
      case 82'562'937'472ULL:  // UD-Q4_K_XL
      case 85'549'030'056ULL:  // with MTP
        return 130ULL << 20;
      default:
        return std::nullopt;
    }
  }
  // Qualified with MTP and DFlash2 in
  // tests/families/qwen/qwen4exp/text_lora_test.cpp.
  [[nodiscard]] qwen4exp::LoraSites TextLoraSites() const noexcept override {
    return {.mixer_in = true,
            .mixer_out = true,
            .shared_gate_up = true,
            .shared_down = true,
            .output = true};
  }
};

}  // namespace

const qwen4exp::ModelTraits& Traits() noexcept {
  static const FlashNextTraits traits;
  return traits;
}

}  // namespace gufo::models::qwen38_flash_next
