#include "src/models/qwen4_35b_a3b/traits.hpp"

#include <string_view>

#include "src/models/qwen4_35b_a3b/draft_extension.hpp"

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
    return qwen4_35b_a3b::DraftExtension(tokenizer, prefix, vocab);
  }
  /// Such a final proposal was accepted too rarely to pay for its
  /// verification row and proposal (gate sweep at C1: English +1.4 %, code
  /// +1.6 %, Czech +2.5 % tokens/s; same greedy text).
  [[nodiscard]] float MtpAloneDropProbability() const noexcept override {
    return 0.3F;
  }
};

}  // namespace

const qwen4exp::ModelTraits& Traits() noexcept {
  static const Qwen4Traits traits;
  return traits;
}

}  // namespace gufo::models::qwen4_35b_a3b
