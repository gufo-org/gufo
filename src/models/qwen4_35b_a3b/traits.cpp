#include "src/models/qwen4_35b_a3b/traits.hpp"

#include <string_view>

namespace gufo::models::qwen4_35b_a3b {
namespace {

// Flash-Next's table, which this engine has priced drafts with since it
// shipped (#1614). Qwen4's own audit (qwen4_35b_a3b_gpu_probe --cost-audit 0,
// and --cost-audit 1 --sampled-head) measures costs 1.9-2.5x lower, but
// pricing with those rows changed no C1 decision: the head-confidence gate
// ends the chain before this curve picks a width, and bench C1 moved 0.02% at
// depth 0, 0.09% at 8192 and 0.23% at 32768 with identical token traces. At
// C>1 MtpBatchController replaces the prior with live timings after two
// samples per width; there the measured C4 row changed one planned width and
// cost 1.7% per user. So the shipped rows stand until the width path changes.
// The 5.5% and 12% this comment used to claim do not reproduce on the #1628
// engine; see docs/internal/models/qwen4-35b-a3b/EXPERIMENTS.md.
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

// Fit to full seven-draft chains at 15,225 positions of 24 prompts (code,
// prose, tables, mathematics, five languages; thinking on and off), half
// decoded greedily and half with the default sampling, 2026-12-22 (UD-Q4_K_XL).
// A verified row costs about 1.9 ms and a draft step 0.7 ms (1.1 ms sampled),
// against 8.1 ms per token: 1.9 / 8.1 = 0.24 to verify; replays of the traces
// put the reach to draft on at 0.5 (greedy +1.2% over the fixed gates).
constexpr qwen4exp::MtpSurvival kMtpSurvival{.bias = -0.68F,
                                             .slope = 0.48F,
                                             .first = 0.57F,
                                             .verify = 0.24F,
                                             .draft = 0.50F};

// RadixArk's DFlash2 drafter (Q4_K_M), gfx1151, UD-Q4_K_XL target. Costs
// measured 2026-12-05 with HTTP decode at short context: 6 prompts x 256
// tokens at fixed widths 0..7, each twice (0..7, then 7..0), the client's
// decode window over the verification steps: 19.32, 22.26, 25.17, 27.90,
// 30.54, 32.99, 35.91 and 39.79 ms for 1..8 rows, against 17.52 ms per AR
// token: the drafter's pass takes 1.80 ms and each further row about 2.9 ms.
// Several sessions' passes were not measured on Qwen4: Flash-Next's, scaled
// by the one-row ratio (the drafter's by the drafter's). Priors measured with
// every draft verified: 12 prompts (English and Korean chat, code, math,
// translation) x 384 tokens, thinking off, greedy (3,909 drafts), smoothed to
// rise with the bin; bins without data interpolated. The sampled prior is
// measured at the default sampling (temperature 1, top-k 20, top-p 0.95;
// 2026-12-09): 12 other prompts, 512 tokens thinking on and 384 off (10,027
// observed drafts, the kept ones and the first rejected), pooled where a
// later bin fell below an earlier one. The former prior, measured at
// temperature 0.7 and top-p 0.8, was 0.34 where 0.50-0.72 are kept and 0.79
// in the last bin (91% kept), so sampled widths stayed too short. The long-run
// rate rule replayed traces of every position's acceptance (6 prompts, greedy)
// at 95.7 -> 96.8 tokens/s; measured, 95.5 -> 96.7 greedy and 94.4 -> 95.9
// sampled (5 seeds).
constexpr double kFromFlashNext = 17.52 / 31.6;
constexpr qwen4exp::Dflash2PolicyTable kDflash2Policy{
    .one = {0.0, 17.52, 20.46, 23.37, 26.10, 28.74, 31.19, 34.11, 37.99},
    .base = {0.0, 31.6 * kFromFlashNext, 46.8 * kFromFlashNext,
             53.4 * kFromFlashNext, 65.0 * kFromFlashNext,
             76.7 * kFromFlashNext, 85.6 * kFromFlashNext,
             94.5 * kFromFlashNext, 95.5 * kFromFlashNext},
    .slope = {4.8 * kFromFlashNext, 4.5 * kFromFlashNext,
              4.15 * kFromFlashNext},
    .draft = 1.80,
    .draft_per_session = 0.49,
    .greedy_prior = {0.05, 0.08, 0.08, 0.21, 0.26, 0.35, 0.46, 0.55, 0.66, 0.80,
                     0.84, 0.92, 0.97, 0.994},
    .sampled_prior = {0.20, 0.20, 0.20, 0.30, 0.33, 0.41, 0.46, 0.50, 0.61,
                      0.72, 0.81, 0.81, 0.86, 0.91},
    .long_run_rate = true,
};

class Qwen4Traits final : public qwen4exp::ModelTraits {
public:
  [[nodiscard]] const qwen4exp::Geometry& geometry() const noexcept override {
    return qwen4exp::kQwen4_35B_A3BGeometry;
  }
  [[nodiscard]] std::string_view display_name() const noexcept override {
    return "Qwen4-35B-A3B";
  }
  [[nodiscard]] std::string_view state_abi() const noexcept override {
    return "qwen4-35b-a3b-rocm-session-v1";
  }
  [[nodiscard]] qwen4exp::ContinuationTags continuation_tags()
      const noexcept override {
    return {.model_kind = "qwen4-35b-a3b",
            .chat_template = "qwen4-reasoning-compiled-v1"};
  }
  [[nodiscard]] tokenization::QwenChatDialect chat_dialect()
      const noexcept override {
    return tokenization::QwenChatDialect::kQwen4;
  }
  [[nodiscard]] const qwen4exp::MtpCostTable& mtp_costs()
      const noexcept override {
    return kMtpCosts;
  }
  [[nodiscard]] qwen4exp::DraftExtensionTokens DraftExtension(
      const tokenization::QwenTokenizer& tokenizer, std::uint32_t prefix,
      std::uint32_t vocab) const override {
    return qwen4exp::ScriptDraftExtension(tokenizer, prefix, vocab);
  }
  [[nodiscard]] const qwen4exp::MtpSurvival* mtp_survival()
      const noexcept override {
    return &kMtpSurvival;
  }
  /// Such a final proposal was accepted too rarely to pay for its
  /// verification row and proposal (gate sweep at C1: English +1.4 %, code
  /// +1.6 %, Czech +2.5 % tokens/s; same greedy text).
  [[nodiscard]] float MtpAloneDropProbability() const noexcept override {
    return 0.3F;
  }
  [[nodiscard]] const qwen4exp::Dflash2PolicyTable& dflash2_policy()
      const noexcept override {
    return kDflash2Policy;
  }
  // 2026-12-07: prefill +2.0% at 8K and 32K; against llama.cpp 1.1.1 on the
  // CPU (10,230 rows) mean KL 0.016435 -> 0.016269 (paired 95% interval
  // [-0.00071, +0.00039]), NLL -0.0003 [-0.0036, +0.0030].
  [[nodiscard]] bool bf16_prefill_residual() const noexcept override {
    return true;
  }
  // Qualified with built-in MTP and DFlash2 in
  // tests/families/qwen/qwen4exp/text_lora_test.cpp.
  [[nodiscard]] qwen4exp::LoraSites TextLoraSites() const noexcept override {
    return {.mixer_in = true,
            .mixer_out = true,
            .shared_gate_up = true,
            .shared_down = true,
            .routed_down = true,
            .output = true};
  }
};

}  // namespace

const qwen4exp::ModelTraits& Traits() noexcept {
  static const Qwen4Traits traits;
  return traits;
}

}  // namespace gufo::models::qwen4_35b_a3b
