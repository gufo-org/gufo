#ifndef GUFO_FAMILIES_QWEN_DRAFT_VOCAB_DRAFT_VOCAB_HPP_
#define GUFO_FAMILIES_QWEN_DRAFT_VOCAB_DRAFT_VOCAB_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace gufo::speculative {

/// Output rows a Qwen3.8 speculative draft head scores: the Flash-Next MTP
/// head and the 27B DFlash2 block head. Over all 248,320 rows each draft row
/// reads the whole output head (675 MB on Flash-Next, about 3 ms on gfx1151
/// and 12-18% of decode time; 0.97 GiB per 27B DFlash2 block). Byte-level BPE
/// numbers tokens in merge order, and in this vocabulary the early merges are
/// the frequent tokens: the first 98,304 cover ~99.8% of the tokens in English
/// code and prose (measured, not guaranteed; other text falls back to the full
/// head). The draft scores those rows in place, plus a small per-request
/// table: the special tokens (chat, thinking and tool-call markers at the end
/// of the vocabulary) and every other token the request has already used.
///
/// Only proposals change. The target verifies every drafted token over the
/// full vocabulary, so greedy output is unchanged. Sampled proposals are
/// corrected against the distribution they were drawn from.
inline constexpr std::uint32_t kDraftVocabPrefix = 98304;

/// Rows of the per-request table: the special tokens, then the request's own
/// tokens above kDraftVocabPrefix in first-use order.
inline constexpr std::uint32_t kDraftVocabExtraRows = 1024;

/// Committed tokens the head choice looks back over.
inline constexpr std::size_t kDraftVocabWindow = 32;

/// Whether a request's cycle may draft through the small head; the table then
/// decides per cycle (DraftVocab::Fits). Penalties and constraints never
/// matter: drafts ignore both, and verification applies them over the full
/// target vocabulary. Sampled requests may at any session count: verification
/// corrects their proposals against the full target distribution, and the
/// choice reads only the request's own tokens, so seeded output does not
/// depend on overlapping requests. Greedy requests use the small head on one
/// session, when they decode alone (`occupancy`, the requests in this decode
/// step, is 1, so no peer shares the step), or in a jointly planned batch;
/// greedy requests in an unplanned multi-session batch keep the full head.
[[nodiscard]] constexpr bool DraftSubsetAllowed(bool sampled,
                                                std::uint32_t sessions,
                                                std::uint32_t occupancy,
                                                bool planned_batch) noexcept {
  return sampled || sessions == 1 || occupancy == 1 || planned_batch;
}

/// The request's draft vocabulary and when to use it. A token is a miss when
/// it is outside the prefix, not special and not yet in the request's table
/// (or the table is full). A draft cycle uses the small head when its anchor
/// is not a miss and at most one of the last kDraftVocabWindow committed
/// tokens was, so text that keeps bringing new tokens (a short reply in
/// another script) drafts over the full vocabulary as before, a lone new
/// word does not leave the small head, and a request that repeats its own
/// vocabulary (code and comments in the user's language) gets the small
/// head. Everything is a function of the request's own token history, so
/// batched, isolated and restored sessions draft the same way.
///
/// A model may also give the table on-demand extensions: up to
/// kDraftExtensionGroups disjoint token groups, each of which the table takes
/// in whole once the request commits one of that group's trigger tokens.
/// `Extension::Group(id)` is the bit of the group holding `id` (0 for none);
/// `Extension::Widens(id)` is the bits of the groups `id` triggers. From its
/// trigger on a group counts as common and its bit is set in extended();
/// requests that never commit a trigger keep the table they had without it.
inline constexpr std::uint32_t kDraftExtensionGroups = 16;

struct NoDraftExtension {
  [[nodiscard]] constexpr std::uint32_t Group(std::int32_t) const noexcept {
    return 0;
  }
  [[nodiscard]] constexpr std::uint32_t Widens(std::int32_t) const noexcept {
    return 0;
  }
};

class DraftVocab {
public:
  /// `rare_rows`: table rows left after the special tokens.
  explicit DraftVocab(std::uint32_t rare_rows = 0) : capacity_(rare_rows) {}

  void Reset() {
    rare_.clear();
    known_.clear();
    scanned_ = 0;
    last_miss_.reset();
    prior_miss_.reset();
    extended_ = 0;
  }

  /// Takes in `committed[scanned()..]`. Appends the newly tabled tokens to
  /// `added` in table order. `common(id)` is true for prefix and special IDs.
  template<typename Common>
  void CatchUp(std::span<const std::int32_t> committed, Common common,
               std::vector<std::int32_t>* added) {
    CatchUp(committed, common, NoDraftExtension{}, added);
  }

  /// CatchUp with on-demand extensions (see the class comment).
  template<typename Common, typename Extension>
  void CatchUp(std::span<const std::int32_t> committed, Common common,
               const Extension& extension, std::vector<std::int32_t>* added) {
    for (; scanned_ < committed.size(); ++scanned_) {
      const std::int32_t id = committed[scanned_];
      extended_ |= extension.Widens(id);
      if (common(id) || (extension.Group(id) & extended_) != 0 || Known(id))
        continue;
      prior_miss_ = last_miss_;
      last_miss_ = scanned_;
      if (id < 0 || rare_.size() >= capacity_)
        continue;
      if (known_.size() <= static_cast<std::size_t>(id))
        known_.resize(static_cast<std::size_t>(id) + 1, false);
      known_[static_cast<std::size_t>(id)] = true;
      rare_.push_back(id);
      if (added != nullptr)
        added->push_back(id);
    }
  }

  /// Whether a cycle anchored on `anchor`, after the scanned tokens, drafts
  /// through the small head.
  template<typename Common>
  [[nodiscard]] bool Fits(std::int32_t anchor, Common common) const {
    return Fits(anchor, common, NoDraftExtension{});
  }

  /// Fits with on-demand extensions (see the class comment).
  template<typename Common, typename Extension>
  [[nodiscard]] bool Fits(std::int32_t anchor, Common common,
                          const Extension& extension) const {
    return (common(anchor) || (extension.Group(anchor) & extended_) != 0 ||
            Known(anchor)) &&
           Quiet();
  }

  /// Whether the window allows the small head; Fits also needs the anchor.
  [[nodiscard]] bool Quiet() const noexcept {
    return !prior_miss_ || *prior_miss_ + kDraftVocabWindow < scanned_;
  }

  [[nodiscard]] std::size_t scanned() const noexcept { return scanned_; }
  /// The extension groups the scanned tokens triggered, one bit each.
  [[nodiscard]] std::uint32_t extended() const noexcept { return extended_; }
  /// Tabled rare tokens, in table order.
  [[nodiscard]] std::span<const std::int32_t> rare() const noexcept {
    return rare_;
  }

private:
  [[nodiscard]] bool Known(std::int32_t id) const {
    return id >= 0 && static_cast<std::size_t>(id) < known_.size() &&
           known_[static_cast<std::size_t>(id)];
  }

  std::uint32_t capacity_;
  std::vector<std::int32_t> rare_;
  std::vector<bool> known_;
  std::size_t scanned_{0};
  std::optional<std::size_t> last_miss_;
  std::optional<std::size_t> prior_miss_;  ///< the miss before last_miss_
  std::uint32_t extended_{0};
};

}  // namespace gufo::speculative

#endif
