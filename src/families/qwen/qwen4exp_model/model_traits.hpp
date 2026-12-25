#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_MODEL_TRAITS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_MODEL_TRAITS_HPP_

// What distinguishes one `qwen4exp` model from another at runtime. The family
// code is the shared default; each model extension (src/models/<model>/)
// derives once, overrides only what it must, and passes the result to the
// shared engine (ModelOptions::traits). Called at load, per request or per
// cache capture, never per token or per launch: per-launch differences are
// compile-time Geometry instantiations and Qwen4expOps entries.

#include <array>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/sampling.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/families/qwen/text/chat_template.hpp"

namespace gufo::tokenization {
class QwenTokenizer;
}

namespace gufo::models::qwen4exp {

/// Groups of tokens above the draft prefix that a request's MTP draft table
/// takes on demand, each in whole (draft_vocab.hpp, DraftVocab::CatchUp with
/// an extension). A group's `triggers` are the tokens, anywhere in the
/// vocabulary, whose first commit adds the group to the request's table.
/// Groups are disjoint and at most speculative::kDraftExtensionGroups. Only
/// proposals change: the target verifies every drafted token over the full
/// vocabulary, so greedy output does not.
struct DraftExtensionGroup {
  std::vector<std::int32_t> ids;       ///< ascending, above the prefix
  std::vector<std::int32_t> triggers;  ///< ascending
};
struct DraftExtensionTokens {
  std::vector<DraftExtensionGroup> groups;
};

/// One extension group per writing system: the non-special tokens above the
/// draft prefix that are Latin words or word pieces with an optional leading
/// space ("ování", " nebo"), and for each other script the tokens holding one
/// of its letters (Greek, Cyrillic, Armenian, Hebrew, Arabic, the Indic
/// scripts, Thai, Georgian, Hangul, Kana, Han). A group is triggered by any
/// token holding one of its letters, for Latin one outside ASCII ("é", "ř"),
/// so English and code keep their table until they write such a letter.
/// Tokens are classified by their decoded text alone, so any vocabulary gets
/// the groups its tokens fall into.
[[nodiscard]] DraftExtensionTokens ScriptDraftExtension(
    const tokenization::QwenTokenizer& tokenizer, std::uint32_t prefix,
    std::uint32_t vocab);

/// Measured MTP cycle costs on gfx1151, in milliseconds per cohort (catch-up,
/// recursive proposals and target verification). `cycle[d][c][w - 1]` is
/// context 0 / 4096 / 32768 (d), concurrency 1, 2, 4, 6, 8 (c) and width
/// w = 1..8; `sampled_subset[d][w - 1]` is the C1 sampled-prefix head.
/// Reproduce a model's table with its `<model>_gpu_probe --cost-audit 0`.
struct MtpCostTable {
  float cycle[3][5][8];
  float sampled_subset[3][8];
};

/// The chance that a neural MTP proposal survives verification, given that
/// the proposals before it did: logistic(bias + slope * logit(p) + first on
/// the chain's first proposal), p the draft head's probability of its best
/// token before any sampling control. Their product along the chain is its
/// reach. The chain does not verify a later proposal whose reach is below
/// `verify`, and ends after one whose reach is below `draft`. Beside other
/// requests a row costs more of what the pass returns: a sampled request
/// without a seed then takes `batch_verify` and `batch_draft`.
struct MtpSurvival {
  float bias;
  float slope;
  float first;
  float verify;
  float draft;
  float batch_verify;
  float batch_draft;
};

/// A model's DFlash2 cost data, in milliseconds where measured
/// (dflash2_policy.hpp prices verification widths with it and the GPU
/// architecture's figures, Dflash2ArchCosts). Each model keeps it in a
/// data-only file of its own (<model>_dflash2_costs.inc, in field order).
/// Fixed, never request timings: a seeded sampled request replays the same
/// widths.
struct Dflash2CostTable {
  /// How much one session's consecutive rows share routed experts: r rows
  /// read as many distinct experts as r^a independent rows would.
  double expert_sharing;
  /// Passes of several sessions, measured on gfx1151: `s` sessions of one
  /// row each ([s], s = 1..8; [0] unused), then each further row at up to 3,
  /// 4 and more sessions.
  std::array<double, 9> base;
  std::array<double, 3> slope;
  /// What a pass of several sessions adds each time its rows pass a multiple
  /// of eight, where its launches split.
  double step;
  /// The drafter's pass over one session's block, and each further
  /// session's.
  double draft;
  double draft_per_session;
};

/// A model's DFlash2 acceptance priors and width rule: properties of the model
/// and its drafter, not of the machine. Each model keeps them in a data-only
/// file of its own (<model>_dflash2_priors.inc, in field order).
struct Dflash2Priors {
  /// P(accepted | the drafter's top probability) per calibration bin (tenths
  /// below 0.9, then up to 0.95, 0.98, 0.99, 0.998 and above), measured with
  /// every draft verified: greedy, and at the model's sampling defaults.
  std::array<double, 14> greedy_prior;
  std::array<double, 14> sampled_prior;
  /// A session's width maximises its long-run rate (ChooseDflash2WidthAtRate)
  /// rather than each cycle's emitted tokens per cost (ChooseDflash2Width).
  bool long_run_rate = false;
};

/// The tags a model's disk-cache identity carries; part of the stored key,
/// so a change invalidates the model's stored states.
struct ContinuationTags {
  std::string_view model_kind;
  std::string_view chat_template;
};

/// The projections request adapters may target.
struct LoraSites {
  bool mixer_in{false};        ///< attention Q/K/V or GDN QKV/gate
  bool mixer_out{false};       ///< attn_output.weight or ssm_out.weight
  bool shared_gate_up{false};  ///< ffn_gate_shexp.weight, ffn_up_shexp.weight
  bool shared_down{false};     ///< ffn_down_shexp.weight
  bool routed_down{false};     ///< ffn_down_exps.weight, every routed expert
  bool output{false};          ///< separate output.weight, once per model
  bool mixed_decode{false};  ///< May qualify one adapter for mixed MTP passes.
  [[nodiscard]] bool Any() const noexcept {
    return mixer_in || mixer_out || shared_gate_up || shared_down ||
           routed_down || output;
  }
};

/// What decides how much memory a load of a model holds (MemoryNeedError).
struct MemorySetup {
  /// The model's and its MTP block's weights, without any rounding. They name
  /// the files: another quantization or tensor layout has another size.
  std::uint64_t weight_bytes{0};
  std::uint32_t max_context{0};
  std::uint32_t sessions{1};
  bool dflash{false};
  bool vision{false};

  [[nodiscard]] constexpr bool Within(
      std::uint32_t most_sessions, std::uint32_t least_context,
      std::uint32_t most_context) const noexcept {
    return sessions <= most_sessions && max_context >= least_context &&
           max_context <= most_context;
  }
};

class ModelTraits {
public:
  ModelTraits() = default;
  ModelTraits(const ModelTraits&) = delete;
  ModelTraits& operator=(const ModelTraits&) = delete;
  virtual ~ModelTraits() = default;

  /// The kernel geometry this model runs (a kKnownGeometries entry).
  [[nodiscard]] virtual const Geometry& geometry() const noexcept = 0;
  /// Display name for messages and for an artifact without `general.name`.
  [[nodiscard]] virtual std::string_view display_name() const noexcept = 0;
  /// Version tag of the session state the continuation cache stores.
  [[nodiscard]] virtual std::string_view state_abi() const noexcept = 0;
  /// The model kind and chat template tags of the disk-cache identity.
  [[nodiscard]] virtual ContinuationTags continuation_tags() const noexcept = 0;
  /// The chat template dialect of the model's official template.
  [[nodiscard]] virtual tokenization::QwenChatDialect chat_dialect()
      const noexcept = 0;
  /// This model's measured MTP cycle costs (mtp_policy.hpp prices drafts
  /// with them).
  [[nodiscard]] virtual const MtpCostTable& mtp_costs() const noexcept = 0;
  /// This model's DFlash2 cost data (dflash2_policy.hpp), used when a drafter
  /// is attached.
  [[nodiscard]] virtual const Dflash2CostTable& dflash2_costs()
      const noexcept = 0;
  /// This model's DFlash2 acceptance priors and width rule.
  [[nodiscard]] virtual const Dflash2Priors& dflash2_priors()
      const noexcept = 0;
  /// Whether wide prefill passes keep the hyper-connection residual as BF16
  /// between their combines (half the combine traffic; Loom's layout), a
  /// choice qualified per model against an independent reference.
  /// Default: F32.
  [[nodiscard]] virtual bool bf16_prefill_residual() const noexcept {
    return false;
  }

  /// Accepts a validated trunk or draft Config. Default: its geometry is
  /// geometry(). Config::FromGguf admits every known geometry; this is
  /// where a model refuses another model's artifact.
  [[nodiscard]] virtual bool AcceptsConfig(const Config& config,
                                           std::string* error) const;

  /// Accepts the bound trunk and, when present, the MTP block. Default: every
  /// format ModelWeights::Bind and MtpWeights::Bind accept, which the shared
  /// device upload runs or re-encodes.
  [[nodiscard]] virtual bool AcceptsWeights(const ModelWeights& trunk,
                                            const MtpWeights* mtp,
                                            std::string* error) const;

  /// Serving sampling defaults. Default: the model card values shared by the
  /// qwen4exp models (the Qwen3.8 preset).
  [[nodiscard]] virtual std::optional<sampling::TextSamplingDefaults>
  SamplingDefaults() const;

  /// The MTP block to load. Default: `requested` (a sidecar) when set, else
  /// the model file itself when it carries its `nextn` block
  /// (blk.<trunk>.nextn.*), else empty.
  [[nodiscard]] virtual std::string ResolveMtpPath(
      const core::GgufReader& reader, const std::string& model_path,
      const std::string& requested) const;

  /// Leading output rows the speculative draft heads score. Default: the
  /// Qwen draft-vocabulary prefix (draft_vocab.hpp).
  [[nodiscard]] virtual std::uint32_t DraftVocabPrefix() const noexcept;

  /// The MTP draft table's on-demand extensions over output rows
  /// [prefix, vocab). Default: none, so every table keeps its fixed rows.
  [[nodiscard]] virtual DraftExtensionTokens DraftExtension(
      const tokenization::QwenTokenizer& tokenizer, std::uint32_t prefix,
      std::uint32_t vocab) const;

  /// A greedy request decoding alone does not verify the final proposal of
  /// its chain (the one below its gate) when the head's probability for it is
  /// below this and an earlier proposal remains. Default 0: every chain keeps
  /// its final proposal.
  [[nodiscard]] virtual float MtpAloneDropProbability() const noexcept;

  /// The survival fit that ends the chains of sampled requests and of a
  /// greedy request decoding alone, in place of their fixed gates. Default
  /// null: the fixed gates.
  [[nodiscard]] virtual const MtpSurvival* mtp_survival() const noexcept;

  /// The largest difference measured in `setup` between the need the engine
  /// announces and the memory held at ready (ext::MemoryNeed::error_bytes).
  /// Each model lists the setups it was measured in. Default: none.
  [[nodiscard]] virtual std::optional<std::uint64_t> MemoryNeedError(
      const MemorySetup& setup) const noexcept;

  /// The projections request adapters may target. Default: none; a model
  /// opts in once its routes are qualified with adapters.
  [[nodiscard]] virtual LoraSites TextLoraSites() const noexcept;
};

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_MODEL_TRAITS_HPP_
