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
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <gufo/ext/experimental/host_allocations.hpp>
#include <gufo/ext/sampling.hpp>
#include <optional>
#include <span>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_coupled.hpp"

namespace nemochonk::text {
class Tokenizer;
}

namespace gufo::models::nemochonk {

class Engine;
struct HeadScreen;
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
  /// What guided selection did (Guided below): rows chosen, grammar queries,
  /// rows their screened candidates did not prove, rows read whole.
  struct GuidedStats {
    std::size_t rows{0}, queries{0}, unproven{0}, host_rows{0};
  };

  CoupledPicker();
  ~CoupledPicker();
  CoupledPicker(const CoupledPicker&) = delete;
  CoupledPicker& operator=(const CoupledPicker&) = delete;
  /// Adds what a picker allocates to `sink`, without allocating.
  static void Count(hip::CountingSink& sink);

  /// The coupled picks of `rows` (at most hipk::kCoupledMaxRows) logits rows
  /// of Config::kVocab floats, row r for position positions[r]: ids (-1: no
  /// finite maximum) and their logits to the host (synchronizes `s`).
  void Pick(hipStream_t s, const float* logits, int rows,
            const std::uint32_t* positions, const CoupledSampling& c,
            std::int32_t* ids, float* values = nullptr);
  /// One row of a pass and the rule that picks its token.
  struct Row {
    int row;            // among the pass's logits rows
    std::uint32_t pos;  // the picked token's position
    const CoupledSampling* rule;
  };
  /// The picks of rows of several requests in one launch.
  void Pick(hipStream_t s, const float* logits, std::span<const Row> rows,
            std::int32_t* ids, float* values);

  /// Each row's values within `window` of its maximum (synchronizes `s`);
  /// valid until the next call.
  [[nodiscard]] const hipk::NearRow* Near(hipStream_t s, const float* logits,
                                          int rows, std::uint32_t vocab,
                                          float window);
  /// The same for up to hipk::kCoupledMaxRows rows, each by its own rule.
  [[nodiscard]] const hipk::NearRow* Near(
      hipStream_t s, const float* logits, std::uint32_t vocab,
      std::span<const hipk::NearRule> rules);
  /// The first `n` (at most Config::kVocab) floats of a logits row, in pinned
  /// memory (synchronizes `s`); valid until the next call. HIP would leave the
  /// pages of a pageable copy this large registered with the GPU.
  [[nodiscard]] std::span<const float> HostRow(hipStream_t s,
                                               const float* logits,
                                               std::size_t n);
  [[nodiscard]] GuidedStats& guided_stats() { return guided_; }

private:
  struct Unallocated {};
  explicit CoupledPicker(Unallocated) {}
  /// Every buffer of a picker; false when one is missing.
  [[nodiscard]] bool TakeBuffers(hip::BufferSink& sink);

  hipk::CoupledScratch* scratch_{nullptr};
  hip::HostAllocations host_storage_;  // host_*, kept out of compaction
  float* host_row_{nullptr};           // [Config::kVocab], copies only
  std::int32_t* host_ids_{nullptr};    // mapped [kCoupledMaxRows]
  float* host_values_{nullptr};        // mapped [kCoupledMaxRows]
  std::int32_t* dev_ids_{nullptr};
  float* dev_values_{nullptr};
  hipk::NearRow* host_near_{nullptr};  // mapped [kCoupledMaxRows]
  hipk::NearRow* dev_near_{nullptr};
  GuidedStats guided_;
};

// ---- filtered sampling: top-k, top-p ----
//
// Rejection sampling and plain draws under top-k or top-p need the few
// tokens the filters keep. The device lists each row's values near its
// maximum and its softmax mass, and the host filters that list: the same
// distribution, bit for bit, as SamplerState::Distribution of the whole row,
// or none when the list does not prove it.

/// How a request's rows are listed (none: the sampler needs whole rows:
/// penalties, a grammar, a budget, or no filter of this kind).
struct FilteredRows {
  float window{0.0f}, inv_t{0.0f};
  /// Where upper bounds of a row's far values can prove a nucleus: the window
  /// of rows with bounds, and what HeadScreen computes of them (else 0).
  float bounded{0.0f}, margin{0.0f};

  /// Whether a row whose far values are bounds is listed as such: a filter
  /// that never reads past its window lists it like a whole one.
  [[nodiscard]] bool Bounds(bool row_has_bounds) const {
    return row_has_bounds && margin < 0.0F;
  }
  /// CollectNear's rule for a row, with bounds or whole.
  [[nodiscard]] hipk::NearRule Rule(std::uint32_t row, bool with_bounds) const {
    if (Bounds(with_bounds))
      return {.row = row, .window = bounded, .inv_t = inv_t, .exact = margin};
    return {.row = row, .window = window, .inv_t = inv_t};
  }
};
[[nodiscard]] std::optional<FilteredRows> MakeFilteredRows(
    const sampling::SamplingConfig& c);

/// A listed row on the host, best first.
struct ListedRow {
  float mass{0.0f}, least{0.0f};  // at most and at least
  bool whole{false};              // the list holds everything in its window
  bool bounded{false};            // listed with FilteredRows::bounded
  std::vector<sampling::LogitCandidate> top;
};
[[nodiscard]] ListedRow MakeListedRow(const hipk::NearRow& row,
                                      bool bounded = false);

/// The sampler's distribution over a listed row.
[[nodiscard]] std::optional<sampling::SamplingDistribution>
FilteredDistribution(const sampling::SamplingConfig& c,
                     const FilteredRows& rule, const ListedRow& row);

// ---- guided selection: a grammar or a reasoning budget ----
//
// The token at a position is chosen among the tokens the sampler's state
// allows A: greedy, A's largest logit (lowest id on ties: the sampler's
// constrained argmax); coupled, amax = A's largest logit, S = {i in A :
// l_i - amax >= delta} (the sampler's order: the mask, then min-p) and the
// argmax over S of (l_i - amax) / T + G(key, pos, i). A state that forces a
// token (a spent reasoning budget) gives that token.
//
// The device lists a row's values within a window of its maximum, and the
// host asks the grammar only about the listed tokens it needs. The list
// proves the choice when it holds everything down to amax (greedy) or amax +
// delta (coupled); otherwise the choice waits for the whole row, by the same
// rule, so no result depends on the window or on the screen.

/// A guided request's rule. Margins are relative to a row's maximum.
struct Guided {
  std::uint32_t vocab{0};
  /// The coupled rule (none: greedy).
  std::optional<CoupledSampling> coupled;
  /// The screen margin of its logits rows.
  float screen{0.0f};
};

/// How far below a row's maximum a guided screen reaches past the rule's own
/// threshold: the refused tokens' lead over the best allowed one that the
/// screened row can still prove.
inline constexpr float kGuidedReach = 2.0f;

/// The guided rule of a greedy sampler, or of one with `coupled` sampling
/// (which must have a min-p threshold).
[[nodiscard]] Guided MakeGuided(std::optional<CoupledSampling> coupled,
                                std::uint32_t vocab);

/// The guided choice among a row's listed values, for the token at `pos`;
/// none when the list does not prove it. `window` is the one it was listed
/// with. Counts the grammar queries into `queries`.
[[nodiscard]] std::optional<std::int32_t> GuidedPick(
    const Guided& g, std::span<const std::int32_t> ids,
    std::span<const float> values, float max, float window, std::uint32_t pos,
    const std::function<bool(std::int32_t)>& allows, std::size_t* queries);
/// The same choice from a whole host row and `allows` for every token.
[[nodiscard]] std::int32_t GuidedPickRow(
    const Guided& g, std::span<const float> row, std::uint32_t pos,
    const std::function<bool(std::int32_t)>& allows);

/// The guided token of the session's frontier logits (the token at
/// position()), making screened logits whole when they do not prove it.
[[nodiscard]] std::int32_t GuidedSelect(Engine& e, Session& s,
                                        CoupledPicker& picker, const Guided& g,
                                        const sampling::SamplerState& state);

/// A guided verification row whose token its listed values do not prove (or
/// that no accepted draft reaches). After such a row is accepted as the
/// frontier, GuidedSelect gives its token.
inline constexpr std::int32_t kGuidedUnresolved = -1;

/// Guided predictions of a verification pass: rows[i] is row i's input, row
/// i's parent i - 1, but row 3's parent is row 0 (tree mode 1) or 1 (mode 2).
/// `state` has accepted rows[0]; it advances along the drafts that match
/// their parent's prediction, and the rows off that path stay unresolved.
/// Returns each row's token; `accepted` counts the drafts state accepted.
[[nodiscard]] std::vector<std::int32_t> GuidedPredict(
    hipStream_t s, CoupledPicker& picker, const Guided& g, const float* logits,
    std::span<const std::int32_t> rows, int mode,
    const std::uint32_t* positions, sampling::SamplerState& state,
    const std::function<bool(std::int32_t)>& is_stop, std::size_t* accepted);

/// A coupled draft: the best and second-best perturbed candidates of a draft
/// row (-1: none), ranked with kCoupledDraftSharpness, and their
/// probabilities under the softmax of the rule's perturbed scores (how sure
/// the draft is of its pick, given the noise).
struct CoupledDraft {
  std::int32_t best{-1}, alt{-1};
  float p_best{0.0f}, p_alt{0.0f};
};

/// Candidates of a draft row (MtpDraftTop's ids and logits, best first).
inline constexpr int kCoupledDraftTop = 8;
/// A coupled draft is the argmax of the rule's score with the head's logit
/// gaps multiplied by this. The noise favours unlikely candidates that the
/// model itself rates lower still, so the rule's own score drafts them too
/// often (15,857 drafts at temperature 1: 59.6% accepted at 1, 60.2% at 1.2,
/// 60.4% at 1.5 and at 2).
inline constexpr float kCoupledDraftSharpness = 1.5f;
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

/// A guided draft: among a draft row's candidates (MtpDraftTop's, best
/// first) that `state` allows, the rule's best and second-best with their
/// probabilities (greedy: the largest logits, under the softmax of the
/// candidates left). A forced token is drafted as certain; -1: none allowed.
[[nodiscard]] CoupledDraft GuidedDraftPick(const Guided& g,
                                           const std::int32_t* ids,
                                           const float* logits, int k,
                                           std::uint32_t pos,
                                           const sampling::SamplerState& state);

/// The tokens the grammar forces after `state`, at most `limit`: its literal
/// bytes, with the call's control tokens for their spellings (the
/// vocabulary's tokenization of forced bytes splits a spelling of letters
/// and brackets, which the model never writes so).
[[nodiscard]] std::vector<std::int32_t> GuidedForced(
    const sampling::SamplerState& state,
    const ::nemochonk::text::Tokenizer& tok, std::size_t limit);

/// Forced tokens that end a step's drafting: at least this many with no MTP
/// draft before them, one fewer after one draft, two fewer after two.
inline constexpr std::size_t kGuidedForcedMin = 4;

/// Chooses how many drafts a step makes and which rows it verifies: the most
/// expected tokens for their time. Every choice gives the same tokens. A
/// draft's chance to be accepted follows from the MTP head's probabilities of
/// its best and second-best tokens (a logistic fit; the head is too sure:
/// 0.85 is accepted 0.6 to 0.7 of the time). Costs are in one-row passes
/// (measured on gfx1151 at Q4), and a token is worth kTokenCost of them. All
/// constants come from the traces of nemochonk_nano_spec_check --trace.
class VerifyPlanner {
public:
  /// `max_rows`: the most rows the step may verify.
  explicit VerifyPlanner(int max_rows);
  /// Whether one more draft is worth its time.
  [[nodiscard]] bool More() const;
  /// The next draft's probabilities (CoupledDraft; p_alt 0: no second).
  void Add(float p_best, float p_alt);
  /// The chance that every draft so far is accepted.
  [[nodiscard]] float reach() const { return reach_; }
  /// The verification: the first `drafts` drafts, and in tree mode 1 or 2
  /// (Engine::Verify) the second-best token of draft mode - 1 as row 3.
  struct Plan {
    int drafts{0};
    int mode{0};
  };
  [[nodiscard]] Plan Choose() const;

private:
  static constexpr int kMaxRows = 8;
  int max_rows_;
  int drafts_{0};
  float reach_{1.0F};
  float expected_[kMaxRows]{};  // accepted drafts of each chain
  float alt_[kMaxRows]{};       // the chance each second-best token is taken
};

/// The drafts of several sessions verified in one pass (Engine::VerifyBatch):
/// each draft where it adds the most expected tokens for its time, whichever
/// session it belongs to. Costs are the milliseconds of
/// nemochonk_nano_batch_check --costs 1 (gfx1151, Q4).
class BatchVerifyPlanner {
public:
  /// `sessions` of the pass (one row each, at most Engine::kMaxVerifyBatch),
  /// of which lane l < max_drafts.size() may verify max_drafts[l] drafts.
  BatchVerifyPlanner(int sessions, std::span<const int> max_drafts);
  /// Lane `l`'s drafts are `drafts` tokens found in its context, not the MTP
  /// head's.
  void Found(std::size_t l, int drafts);
  /// The lanes to draft one more token for in one MTP pass; none: done.
  [[nodiscard]] std::vector<std::size_t> Next() const;
  /// Whether a draft of lane `l` accepted with probability `p` (after its
  /// drafts so far) is worth a row, and one is left for a kept draft.
  [[nodiscard]] bool Worth(std::size_t l, float p) const;
  /// The next draft of lane `l`, accepted with probability `p` after the
  /// ones before it. `keep`: it must be verified (a random draw dropped for
  /// what it is would bias the reply).
  void Add(std::size_t l, float p, bool keep);
  /// Lane `l` drafts no further.
  void Stop(std::size_t l) { lanes_[l].open = false; }
  /// The drafts to verify of each lane.
  [[nodiscard]] std::vector<int> Choose() const;

private:
  struct Lane {
    int max{0};
    int keep{0};
    bool open{true};
    std::vector<float> reach;  // the chance that drafts 0..i are all accepted
    [[nodiscard]] float last() const {
      return reach.empty() ? 1.0F : reach.back();
    }
  };
  int sessions_;
  int drafted_{0};
  int kept_{0};
  std::vector<Lane> lanes_;
};

/// The chance that the MTP head's draft is accepted, from its probabilities
/// of the draft and of the second-best token (0: none); `later`: not the
/// step's first draft.
[[nodiscard]] float DraftAcceptance(float p_best, float p_alt, bool later);
/// The same for a draft drawn from the head's filtered distribution and
/// accepted by rejection sampling, from its two largest probabilities before
/// the filters (fitted to 18,000 drafts under top-p and top-k).
[[nodiscard]] float SampledDraftAcceptance(float p_best, float p_alt,
                                           bool later);

/// The best two of a greedy draft row's candidates (MtpDraftTop's logits,
/// best first).
[[nodiscard]] CoupledDraft GreedyDraftPick(const std::int32_t* ids,
                                           const float* logits, int k);

/// A guided request's drafting: its rule, the state its first draft follows
/// (the step's current token accepted), the tokenizer of its forced drafts
/// (null: none).
struct GuidedDrafting {
  Guided rule;
  sampling::SamplerState state;
  const ::nemochonk::text::Tokenizer* tok{nullptr};
};

/// The longest suffix of a context found earlier in it, and what followed it
/// there (repeated from its start when it reaches the context's end).
struct ContextCopy {
  std::size_t match{0};  // tokens of the suffix; 0: none
  std::vector<std::int32_t> tokens;
};
/// The longest match FindCopy counts.
inline constexpr std::size_t kCopyLongest = 32;
/// The context's last tokens FindCopy searches: an agent copies files it read
/// long ago. The search takes 30 us at 128K tokens, of a step's 20 ms.
inline constexpr std::size_t kCopyWindow = std::size_t{256} * 1024;
/// Suffixes of `least` to kCopyLongest tokens of `history` and then
/// `current`, the latest of equal ones, within the last kCopyWindow tokens;
/// `depth` tokens.
[[nodiscard]] ContextCopy FindCopy(std::span<const std::int32_t> history,
                                   std::int32_t current, std::size_t least,
                                   std::size_t depth);

/// How a session that decodes alone drafts from a ContextCopy. From kCopySure
/// matching tokens on, kCopyDepth tokens without the MTP head; from kCopyLeast
/// on, kLookupDepth tokens if the head's first draft is the copy's too: then
/// half to three quarters of the copies run past four tokens, else one in
/// twenty past one (12,000 positions of replies that edit a file).
inline constexpr std::size_t kCopyLeast = 4, kCopySure = 16;
/// kCopyLeast of guided requests: a tool call's or JSON's framing alone
/// matches a few tokens, whatever follows it.
inline constexpr std::size_t kGuidedCopyLeast = 8;
/// The shortest copy that replaces the head's further drafts.
inline constexpr std::size_t kCopyUseful = 4;

/// One MTP step of at most `max_rows` rows: drafts and rows by VerifyPlanner,
/// a chain [a, d0, d1, ...] or a tree [a, d0, d1, d0_alt] or [a, d0, d1,
/// d1_alt], verified in one pass and accepted (Engine::AcceptTree; the
/// frontier logits are left to the caller). Greedy without `coupled`: the
/// drafts are the MTP head's best tokens and each row's prediction its
/// argmax; coupled: both are coupled picks (CoupledDraftPick, and
/// `predict` of each row's position). `begin_pass(rows)` runs right before
/// the pass; `predict(logits, rows, mode, positions)` gives each row's token
/// (`rows` the inputs; kGuidedUnresolved ends the step there).
/// `screen`: the verification rows' screen. `guide` (or null): guided
/// drafts (GuidedDraftPick, each after the drafts before it); where the
/// grammar forces enough tokens after the current token or a draft, the step
/// is a chain ending with them. `copy`: a context match, or none.
struct NemoChonkTreeStep {
  std::vector<std::int32_t> rows;
  int mode{0};
  int accept_row{0};
  std::vector<std::int32_t> emitted;  // accepted drafts, then the next
  std::size_t draft_count{0};
};
using NemoChonkPredict = std::function<std::vector<std::int32_t>(
    const float* logits, std::span<const std::int32_t> rows, int mode,
    const std::uint32_t* positions)>;
[[nodiscard]] NemoChonkTreeStep RunNemoChonkTreeStep(
    Engine& e, Session& s, std::int32_t current, float* verify_logits,
    const CoupledSampling* coupled, const GuidedDrafting* guide, int max_rows,
    std::optional<HeadScreen> screen,
    const std::function<void(std::size_t)>& begin_pass,
    const NemoChonkPredict& predict,
    const std::function<bool(std::int32_t)>& is_stop,
    const ContextCopy& copy = {});

}  // namespace gufo::models::nemochonk
