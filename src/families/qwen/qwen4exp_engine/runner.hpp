#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "gufo/ext/continuation.hpp"
#include "gufo/ext/experimental/text_tp.hpp"
#include "gufo/ext/gguf_reader.hpp"
#include "gufo/ext/state.hpp"
#include "gufo/ext/text.hpp"

namespace gufo::ext::qwen::qwen4exp {
class Stages;
class WeightSource;
}  // namespace gufo::ext::qwen::qwen4exp

namespace gufo::models::qwen4exp {
class Model;
class ModelTraits;
namespace rocm {
struct Qwen4expOps;
}  // namespace rocm

inline constexpr std::uint32_t DecodeConcurrencyForSessions(
    std::size_t session_count) {
  return static_cast<std::uint32_t>(
      std::clamp<std::size_t>(session_count, 1, 16));
}

struct CopyRowFit {
  mem::SessionFit fit{};
  /// Whether `full_sessions * session_bytes - sessions * fixed >= demand_bytes`
  /// (sharing without dipping into the fractional remainder beyond
  /// `full_sessions`).
  bool from_held{false};
};

[[nodiscard]] inline CopyRowFit FitCopyRowWidth(std::size_t sessions,
                                                std::size_t session_bytes,
                                                std::size_t demand_bytes,
                                                std::size_t capacity) noexcept {
  const mem::SessionFit fit =
      mem::FitSessions(sessions, session_bytes, demand_bytes, capacity);
  bool from_held = false;
  if (fit.kind == mem::SessionFit::Kind::kShared) {
    const std::size_t demand = std::min(demand_bytes, session_bytes);
    const std::size_t fixed = session_bytes - demand;
    const std::size_t held = fit.full_sessions * session_bytes;
    const std::size_t fixed_all = sessions * fixed;
    from_held = held >= fixed_all && held - fixed_all >= demand;
  }
  return {fit, from_held};
}

/// Whether `a` and `b` admit the same. Sessions that all fit at full context
/// lose nothing when fewer further ones would: `full_sessions` only sizes the
/// pool that sessions share.
[[nodiscard]] inline bool SameAdmission(const CopyRowFit& a,
                                        const CopyRowFit& b) noexcept {
  return a.fit.kind == b.fit.kind &&
         (a.fit.kind != mem::SessionFit::Kind::kShared ||
          (a.fit.full_sessions == b.fit.full_sessions &&
           a.from_held == b.from_held));
}

/// Widest copy verification width (multiples of 8 from `max_rows` down to 8)
/// that fits every session at full context, else the widest width that shares
/// from `full_sessions` alone (`from_held`), else the widest width that shares
/// one full context by dipping into the remainder; falls back to 8 if every
/// width refuses.
template<typename FitFn>
[[nodiscard]] inline std::uint32_t SelectCopyRows(std::uint32_t max_rows,
                                                  FitFn&& fit) {
  const std::uint32_t start = max_rows >= 8 ? (max_rows / 8) * 8 : 8;
  std::optional<std::uint32_t> shared_held;
  std::optional<std::uint32_t> shared_fallback;
  for (std::uint32_t rows = start; rows >= 8; rows -= 8) {
    const CopyRowFit result = fit(rows);
    if (result.fit.kind == mem::SessionFit::Kind::kFits)
      return rows;
    if (result.fit.kind == mem::SessionFit::Kind::kShared) {
      if (result.from_held) {
        if (!shared_held)
          shared_held = rows;
      } else if (!shared_fallback) {
        shared_fallback = rows;
      }
    }
    if (rows == 8)
      break;
  }
  return shared_held.value_or(shared_fallback.value_or(8));
}

struct SessionRows {
  std::uint32_t copy{8};
  std::uint32_t frontier{0};
};

/// Copy width and pinned frontier rows per session. The pinned rows only save
/// a copy, so they must not cost admission: keeps the most rows
/// (`max_frontier`, 1 or 0) whose SelectCopyRows width, fit and full-context
/// sessions are no worse than without them. `fit(frontier, rows)` prices one
/// choice.
template<typename FitFn>
[[nodiscard]] inline SessionRows SelectSessionRows(std::uint32_t max_copy,
                                                   std::uint32_t max_frontier,
                                                   FitFn&& fit) {
  const auto select = [&](std::uint32_t frontier) {
    return SelectCopyRows(
        max_copy, [&](std::uint32_t rows) { return fit(frontier, rows); });
  };
  const std::uint32_t copy = select(0);
  const CopyRowFit base = fit(0, copy);
  for (const std::uint32_t frontier : {max_frontier, 1U}) {
    if (frontier == 0 || select(frontier) != copy)
      continue;
    const CopyRowFit pinned = fit(frontier, copy);
    if (pinned.fit.kind == base.fit.kind &&
        pinned.fit.full_sessions == base.fit.full_sessions &&
        pinned.from_held == base.from_held)
      return {copy, frontier};
  }
  return {copy, 0};
}

#if defined(ENGINE_ENABLE_HIP)
/// The serving runner of the model `traits` describes, launching through
/// `ops` (both outlive the runner), over a GGUF artifact.
std::shared_ptr<ext::TextModelRunner> CreateQwen4expTextRunner(
    const ModelTraits& traits, const rocm::Qwen4expOps& ops,
    const ext::TextRunnerOptions& options, std::string* error);

/// The serving runner of one TP=2 rank over a GGUF artifact: connects an RDMA
/// communicator over `pair`'s bootstrap (serving pairs it), then loads this
/// rank's share of the split weights on the current HIP device.
std::shared_ptr<ext::TextModelRunner> CreateQwen4expTpTextRunner(
    const ModelTraits& traits, const rocm::Qwen4expOps& ops,
    const ext::TextRunnerOptions& options,
    const ext::experimental::TpPair& pair, std::string* error);

/// The serving runner over a non-GGUF artifact: `weights` (required) reads
/// `options.model_path` and `stages` (null: GGUF defaults) runs its tensors.
/// The native context comes from WeightSource::NativeContextLength (checked
/// against the bound Config), the MTP draft from WeightSource::MtpPath, and
/// the disk cache identities, unless the options name them, from Identity /
/// DraftIdentity: a draft block of the artifact itself (MtpPath returned the
/// model path) defaults to sha256(Identity() + ":mtp"), a separate GGUF
/// draft to its GGUF identity.
/// The disk cache identities of a runner and the scheme labelling each.
struct Qwen4expCacheIdentities {
  std::string model;
  std::string draft;
  std::string_view model_scheme{ext::kGgufIdentityScheme};
  std::string_view draft_scheme{ext::kGgufIdentityScheme};
};

/// The non-GGUF runner's identities: fills the empty ones of `ids` from
/// `model`'s weight source (see below; `own_draft` when the MTP path is the
/// model path) and requires both to be SHA-256 hex.
[[nodiscard]] bool ResolveWeightSourceIdentities(const Model& model,
                                                 bool use_mtp, bool own_draft,
                                                 const std::string& mtp_path,
                                                 Qwen4expCacheIdentities* ids,
                                                 std::string* error);

std::shared_ptr<ext::TextModelRunner> CreateQwen4expTextRunner(
    const ModelTraits& traits, const rocm::Qwen4expOps& ops,
    const ext::TextRunnerOptions& options,
    std::unique_ptr<ext::qwen::qwen4exp::Stages> stages,
    std::unique_ptr<ext::qwen::qwen4exp::WeightSource> weights,
    std::string* error);

/// `artifact_scheme` / `draft_scheme` label the fingerprints in the disk
/// cache identity: GGUF identities by default, a weight source's own
/// identities as ext::qwen::qwen4exp::kWeightSourceIdentityScheme.
std::shared_ptr<ext::TextModelRunner> CreateQwen4expTextRunner(
    std::shared_ptr<Model> model, std::uint32_t max_context,
    const ext::TextSpeculativeConfig& speculative_config = {},
    std::string artifact_fingerprint = {},
    std::string draft_artifact_fingerprint = {},
    std::string_view artifact_scheme = ext::kGgufIdentityScheme,
    std::string_view draft_scheme = ext::kGgufIdentityScheme);

/// The `gufo bench`, `gufo prompt` and `gufo chat` drivers of the model
/// `traits` describes; each model's TextProvider wraps them with its own.
int RunQwen4expBenchmark(
    const ModelTraits& traits, const rocm::Qwen4expOps& ops,
    const ext::TextBenchOptions& opt,
    const std::shared_ptr<const core::GgufReader>& reader,
    std::chrono::steady_clock::time_point model_load_start);
int RunQwen4expPrompt(const ModelTraits& traits, const rocm::Qwen4expOps& ops,
                      const ext::TextPromptOptions& opt,
                      const core::GgufReader& reader,
                      std::chrono::steady_clock::time_point model_load_start);
int RunQwen4expChat(const ModelTraits& traits, const rocm::Qwen4expOps& ops,
                    const ext::TextPromptOptions& opt,
                    const core::GgufReader& reader,
                    std::chrono::steady_clock::time_point model_load_start);
#endif

}  // namespace gufo::models::qwen4exp
