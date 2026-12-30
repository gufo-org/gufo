// A prompt's text as a reply may copy it. A coding agent reads a file with a
// number before every line and writes it back without them, often inside a
// JSON string: the same text, other tokens, so a context copy (prompt lookup)
// does not find it. A view is a stretch of the prompt rewritten that way and
// tokenized again:
//
//   - a run of numbered lines (three or more, their numbers rising: a log's
//     timestamps do not) without its numbers, as text and as the body of a
//     JSON string;
//   - any other run of more than one line as the body of a JSON string.
//
// PromptViews builds them on a thread of its own, since tokenizing a long
// prompt again takes longer than a step may; until they are ready the drafting
// is what it was. A view's continuation is a draft like any other: the verify
// pass emits the target's own tokens.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::speculative {

/// Bytes of `line` that are a line number and its mark ("12|", "12:", "12\t",
/// "12→"); 0 for none.
[[nodiscard]] std::size_t LineNumberLength(std::string_view line);

/// The views of `source`, a stretch of the prompt between two control tokens.
/// Their lines end with "\n"; a run with "\r\n" lines also gets views that
/// keep them, just before its others.
struct ViewTexts {
  std::vector<std::string> plain;
  std::vector<std::string> json;
};
[[nodiscard]] ViewTexts ViewsOf(std::string_view source);
/// ViewsOf's plain views with "\n" lines alone: PromptLookup examines few
/// candidates, and a second view of every run would take half of them.
[[nodiscard]] std::vector<std::string> WithoutLineNumbers(
    std::string_view source);

/// The tokenizer the views are made with. The build thread calls both, next to
/// whatever else uses the tokenizer, and keeps what they hold alive.
struct ViewTokenizer {
  /// Appends a token's text; false for a token that ends a stretch of text (a
  /// control token, a media placeholder).
  std::function<bool(std::uint32_t token, std::string& text)> append;
  /// Appends the tokens of `text`; spellings of control tokens are text.
  std::function<void(std::string_view text, std::vector<std::uint32_t>& ids)>
      encode;
};

/// A match of a context's suffix in a view and what followed it there, up to
/// the view's end.
struct ViewCopy {
  std::size_t match{0};  // tokens of the suffix; 0: none
  std::vector<std::int32_t> tokens;
  bool json{false};      // found in a JSON view
  std::size_t start{0};  // of `tokens` among that kind's views
};

/// Where a copy that the reply mostly kept left off: a shorter match counts
/// there (PromptLookup's resume rule).
struct ViewResume {
  bool json{false};
  std::size_t start{0};
};

class PromptViews {
public:
  /// The prompt's last tokens that get views: bounds a request's work and
  /// memory.
  static constexpr std::size_t kPromptMax = std::size_t{256} * 1024;
  /// How far back a match is counted: past a line, since a text and its JSON
  /// form differ only in what stands between lines.
  static constexpr std::size_t kMatchCap = 1024;

  /// Starts building the views of `prompt`'s last kPromptMax tokens on a
  /// thread of its own.
  PromptViews(std::span<const std::uint32_t> prompt, ViewTokenizer tokenizer);
  /// Gives up an unfinished build without waiting for it: the thread owns
  /// what it works on and ends at its next check.
  ~PromptViews();
  PromptViews(const PromptViews&) = delete;
  PromptViews& operator=(const PromptViews&) = delete;

  /// The prompt the views were made of (its length and a hash of its tokens).
  [[nodiscard]] bool IsOf(std::span<const std::uint32_t> prompt) const;
  [[nodiscard]] bool ready() const {
    return state_->ready.load(std::memory_order_acquire);
  }
  /// Blocks until the build has ended.
  void Wait() const;

  /// The longest suffix of at least `least` tokens of `history` and then
  /// `tail` found in a view, and up to `depth` tokens that followed it; none
  /// before ready(). Of equal ones the one more tokens followed, then the
  /// latest. At equal length a plain view's, unless the reply writes JSON
  /// (`json`).
  [[nodiscard]] ViewCopy Find(
      std::span<const std::int32_t> history, std::span<const std::int32_t> tail,
      std::size_t least, std::size_t depth, bool json,
      const std::optional<ViewResume>& resume = std::nullopt) const;

  /// Whether the matched tokens of Find's `copy` hold what only its view has:
  /// an escaped character, or a line that follows another without a number.
  /// Any other match is in the prompt itself as well and says nothing about
  /// how the reply goes on at the line's end.
  [[nodiscard]] bool OnlyInView(std::span<const std::int32_t> history,
                                std::span<const std::int32_t> tail,
                                const ViewCopy& copy) const;

  /// Tokens of all views (tests, logs); 0 before ready().
  [[nodiscard]] std::size_t tokens() const {
    return ready() ? state_->plain.tok.size() + state_->json.tok.size() : 0;
  }

private:
  /// The key's tokens: the shortest match Find looks up.
  static constexpr std::size_t kKey = 4;
  /// Earlier occurrences of a key Find compares at most, and the token
  /// comparisons it spends on them: a repetitive prompt costs a step no more.
  static constexpr int kCandidates = 256;
  static constexpr std::size_t kComparisons = 16384;
  /// Ends every view; no token has this id.
  static constexpr std::int32_t kEnd = -1;

  // The two kinds are indexed apart: inside a line they are the same tokens,
  // and only how far a match runs back past the line's start tells which one
  // the reply is writing.
  struct Side {
    std::vector<std::int32_t> tok;  // the views, each followed by kEnd
    /// Key hash -> the latest position whose key ends there; prev[i]: the
    /// position before i with the same key hash (or npos).
    std::unordered_map<std::uint64_t, std::uint32_t> last;
    std::vector<std::uint32_t> prev;
    void Add(const std::vector<std::uint32_t>& ids);
    void Index();
    [[nodiscard]] ViewCopy Find(std::span<const std::int32_t> history,
                                std::span<const std::int32_t> tail,
                                std::size_t least, std::size_t depth,
                                std::optional<std::size_t> resume) const;
  };

  /// What the build thread and the views share; the sides are written only
  /// before `ready`.
  struct State {
    ViewTokenizer tokenizer;
    Side plain, json;
    std::atomic<bool> ready{false};
    std::atomic<bool> stop{false};
    std::mutex mutex;
    std::condition_variable ended_cv;
    bool ended{false};
  };
  static void Build(State& s, const std::vector<std::uint32_t>& prompt);

  std::size_t size_{0};
  std::uint64_t hash_{0};
  std::shared_ptr<State> state_;
};

/// The copies a request takes from its prompt's views next to those
/// PromptLookup takes from its context, by PromptLookup's rules. Only an
/// optimization: without views the drafting is what it was.
class ViewLookup {
public:
  /// A new request, or a session that continues another one: no views.
  void Clear();
  [[nodiscard]] bool built() const { return built_; }
  /// Starts the views of the request's prompt; the same prompt keeps its own.
  void Build(std::span<const std::uint32_t> prompt, ViewTokenizer tokenizer);

  /// The copy that continues `reply` (what the request has generated) and
  /// then `tail` (its uncommitted drafts), up to `depth` tokens. `context` is
  /// the length of the context's own match, which must be shorter: at equal
  /// length both hold the same text and the context's is the later one. A
  /// match needs `minimum` tokens and to be OnlyInView, unless the reply
  /// writes JSON (`json`) and so does the view; where the last copy left off,
  /// PromptLookup's kResumeMinMatch is enough.
  [[nodiscard]] ViewCopy Find(std::span<const std::int32_t> reply,
                              std::span<const std::int32_t> tail,
                              std::size_t minimum, std::size_t context,
                              std::size_t depth, bool json) const;
  /// Records a verified copy that began at `from`: the reply kept `accepted`
  /// of its `proposed` tokens.
  void Observe(ViewResume from, std::size_t proposed, std::size_t accepted);

private:
  std::unique_ptr<const PromptViews> views_;
  std::optional<ViewResume> resume_;
  bool built_{false};
};

}  // namespace gufo::speculative
