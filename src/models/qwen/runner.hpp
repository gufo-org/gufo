#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "gufo/ext/state.hpp"
#include "gufo/ext/text.hpp"
#include "src/models/qwen/dflash_policy.hpp"

namespace gufo::core {
struct ModelConfig;
}

namespace gufo::hip {
class QwenGpuModel;
class QwenDFlashGpuModel;
}  // namespace gufo::hip

namespace gufo::speculative {
struct SpeculativeOptions;
}  // namespace gufo::speculative

namespace gufo::models::qwen {

struct VerifierRowFit {
  mem::SessionFit fit{};
  /// Whether `full_sessions * session_bytes - sessions * fixed >= demand_bytes`
  /// (sharing without dipping into the fractional remainder beyond
  /// `full_sessions`).
  bool from_held{false};
};

[[nodiscard]] inline VerifierRowFit FitVerifierRowWidth(
    std::size_t sessions, std::size_t session_bytes, std::size_t demand_bytes,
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

/// Widest halving verifier width (from `widest` down to `min_rows`) that fits
/// every session at full context, else the widest width that shares from
/// `full_sessions` alone (`from_held`), else the widest width that shares one
/// full context by dipping into the remainder; `std::nullopt` if every width
/// refuses.
template<typename FitFn>
[[nodiscard]] inline std::optional<std::uint32_t> SelectVerifierRows(
    std::uint32_t widest, std::uint32_t min_rows, FitFn&& fit) {
  std::optional<std::uint32_t> shared_held;
  std::optional<std::uint32_t> shared_fallback;
  for (std::uint32_t rows = widest; rows >= min_rows && rows > 0; rows /= 2) {
    const VerifierRowFit result = fit(rows);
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
  }
  return shared_held ? shared_held : shared_fallback;
}

#if defined(ENGINE_ENABLE_HIP)
/// Widest fully fitting verifier, else the widest width sharing from
/// `full_sessions` alone, else the widest width sharing one full context. The
/// claim uses the ordinary replay ring.
std::optional<std::uint32_t> FitVerifierRows(
    const core::ModelConfig&, std::size_t sessions,
    const ext::TextRunnerResourceClaim& ordinary);

std::shared_ptr<ext::TextModelRunner> CreateQwenTextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

std::shared_ptr<ext::TextModelRunner> CreateQwenTextRunner(
    std::shared_ptr<const hip::QwenGpuModel> model, std::uint32_t max_context,
    std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model,
    const speculative::SpeculativeOptions& speculative_options,
    speculative::DFlashDraftPolicy dflash_policy,
    std::string artifact_fingerprint, std::string draft_artifact_fingerprint);
#endif

}  // namespace gufo::models::qwen
