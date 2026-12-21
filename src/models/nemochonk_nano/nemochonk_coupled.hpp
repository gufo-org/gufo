// Coupled (Gumbel-max) sampling for NemoChonk decoding: the token at position
// pos is argmax over the sampler's allowed set S of (logit - max) / T +
// G(key, pos, id) (hip/nemochonk_coupled.hpp). Every decode path picks the
// same way from the same logits, so sampled MTP chains and verification
// trees emit exactly the tokens one-token decoding does, and each token is
// an exact draw from softmax(logit / T) over S.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_coupled.hpp"

namespace gufo::models::nemochonk {

class Engine;
class Session;

/// A request's coupled sampling: its key (the sampler's RNG state, which
/// coupled decoding never advances), temperature and min-p threshold.
struct CoupledSampling {
  std::uint64_t key{0};
  float temperature{1.0f};
  /// T ln(min_p): S = rows within it of the maximum (-inf: every row).
  float delta{-INFINITY};
  /// Ids at or past it (padding rows) are never picked.
  std::uint32_t vocab{0};
  /// Screen margin that keeps every row of S exact (none: whole rows).
  std::optional<float> screen;

  [[nodiscard]] hipk::CoupledKey expanded() const {
    return hipk::CoupledExpand(key);
  }
};

/// CoupledSampling of temperature `t` and min-p `min_p` (0: none).
[[nodiscard]] CoupledSampling MakeCoupledSampling(std::uint64_t key, float t,
                                                  float min_p,
                                                  std::uint32_t vocab);

/// Device scratch and mapped host results of hipk::CoupledArgmax.
class CoupledPicker {
public:
  CoupledPicker();
  ~CoupledPicker();
  CoupledPicker(const CoupledPicker&) = delete;
  CoupledPicker& operator=(const CoupledPicker&) = delete;

  /// The coupled picks of `rows` (at most hipk::kCoupledMaxRows) logits rows
  /// of Config::kVocab floats, row r for position positions[r]: ids (-1: no
  /// finite maximum) and their logits to the host (synchronizes `s`).
  void Pick(hipStream_t s, const float* logits, int rows,
            const std::uint32_t* positions, const CoupledSampling& c,
            std::int32_t* ids, float* values = nullptr);

private:
  hipk::CoupledScratch* scratch_{nullptr};
  std::int32_t* host_ids_{nullptr};  // mapped [kCoupledMaxRows]
  float* host_values_{nullptr};      // mapped [kCoupledMaxRows]
  std::int32_t* dev_ids_{nullptr};
  float* dev_values_{nullptr};
};

/// A coupled draft: the best and second-best perturbed candidates of a draft
/// row (-1: none) and their probabilities under the softmax of the
/// perturbed scores (how sure the draft is of its pick, given the noise).
struct CoupledDraft {
  std::int32_t best{-1}, alt{-1};
  float p_best{0.0f}, p_alt{0.0f};
};

/// Candidates of a draft row (MtpDraftTop's ids and logits, best first).
inline constexpr int kCoupledDraftTop = 8;
[[nodiscard]] CoupledDraft CoupledDraftPick(const std::int32_t* ids,
                                            const float* logits, int k,
                                            std::uint32_t pos,
                                            const CoupledSampling& c);
/// MtpDraftTop(s, token, step, kCoupledDraftTop) and its CoupledDraftPick
/// for the token at `pos`.
[[nodiscard]] CoupledDraft CoupledDraftStep(Engine& e, Session& s,
                                            std::int32_t token, int step,
                                            std::uint32_t pos,
                                            const CoupledSampling& c);

/// One 4-row verification tree step (TryVerifyGreedyTree's): [a, d0, d1,
/// d2], [a, d0, d1, d0_alt] or [a, d0, d1, d1_alt] by the drafts' expected
/// acceptance, verified in one pass and accepted (Engine::AcceptTree; the
/// frontier logits are left to the caller). Greedy without `coupled`: the
/// drafts are the MTP head's best tokens and each row's prediction its
/// argmax; coupled: both are coupled picks (CoupledDraftStep, and
/// `predict` of each row's position). `begin_pass` runs right before the
/// pass; `predict(logits, rows, positions)` gives each row's token.
struct NemoChonkTreeStep {
  std::int32_t rows[4]{};
  int mode{0};
  int accept_row{0};
  std::vector<std::int32_t> emitted;  // accepted drafts, then the next
  std::size_t draft_count{0};
};
using NemoChonkPredict = std::function<std::vector<std::int32_t>(
    const float* logits, int rows, const std::uint32_t* positions)>;
[[nodiscard]] NemoChonkTreeStep RunNemoChonkTreeStep(
    Engine& e, Session& s, std::int32_t current, float* verify_logits,
    const CoupledSampling* coupled, const std::function<void()>& begin_pass,
    const NemoChonkPredict& predict,
    const std::function<bool(std::int32_t)>& is_stop);

}  // namespace gufo::models::nemochonk
