// A prompt's text as a reply may copy it; see prompt_views.hpp. The idea is
// Basalt's (index_prompt_views, MIT).
#include "src/runtime/speculative/prompt_views.hpp"

#include <algorithm>
#include <exception>
#include <limits>
#include <thread>
#include <utility>

#include "src/runtime/speculative/prompt_lookup.hpp"

namespace gufo::speculative {
namespace {

constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
using Lookup = PromptLookup<std::int32_t>;
constexpr std::string_view kArrow = "\xE2\x86\x92";  // →

/// One line from `at`, its newline included.
std::string_view LineAt(std::string_view s, std::size_t at) {
  const std::size_t nl = s.find('\n', at);
  return s.substr(
      at, nl == std::string_view::npos ? std::string_view::npos : nl + 1 - at);
}

/// `source` with "\n" for "\r\n", as a reply that copies a "\r\n" file may
/// end its lines.
std::string ReplyLines(std::string_view source) {
  std::string text;
  text.reserve(source.size());
  for (std::size_t i = 0; i < source.size(); ++i)
    if (!source.substr(i).starts_with("\r\n"))
      text += source[i];
  return text;
}

/// Bytes of the numbered run that starts at `at`: at least three lines whose
/// numbers rise. 0 for none.
std::size_t NumberedRun(std::string_view text, std::size_t at) {
  std::size_t end = at;
  std::size_t lines = 0;
  for (std::int32_t last = -1; end < text.size(); ++lines) {
    const std::string_view l = LineAt(text, end);
    if (LineNumberLength(l) == 0)
      break;
    std::int32_t number = 0;
    for (std::size_t p = l.find_first_not_of(" \t"); l[p] >= '0' && l[p] <= '9';
         ++p)
      number = number * 10 + (l[p] - '0');
    if (number <= last)
      break;
    last = number;
    end += l.size();
  }
  return lines < 3 ? 0 : end - at;
}

/// Calls `take(run, numbered)` for every numbered run of `text` and for every
/// other stretch of more than one line.
template<typename Take>
void ForEachRun(std::string_view text, const Take& take) {
  for (std::size_t at = 0; at < text.size();) {
    if (const std::size_t run = NumberedRun(text, at); run > 0) {
      take(text.substr(at, run), true);
      at += run;
      continue;
    }
    std::size_t end = at;
    std::size_t lines = 0;
    for (; end < text.size() && NumberedRun(text, end) == 0; ++lines)
      end += LineAt(text, end).size();
    if (lines > 1)
      take(text.substr(at, end - at), false);
    at = end;
  }
}

/// ForEachRun over `source` as a reply may write it back: every run with "\n"
/// lines, and one that holds a "\r\n" also as it stands, just before. A "\r"
/// moves no run's bounds. Where lookups take the latest of equal matches the
/// "\n" form's copy wins, and a reply that keeps the "\r\n" finds its own
/// among the next candidates.
template<typename Take>
void ForEachReplyRun(std::string_view source, const Take& take) {
  ForEachRun(source, [&](std::string_view run, bool numbered) {
    const std::string lines = ReplyLines(run);
    if (lines.size() != run.size())
      take(run, numbered);
    take(lines, numbered);
  });
}

/// A numbered run without its numbers.
std::string Bare(std::string_view run) {
  // One space after every ':' or '|' is the mark's own; after a tab or an
  // arrow it would be the indentation's.
  bool spaced = true;
  for (std::size_t p = 0; p < run.size() && spaced;) {
    const std::string_view l = LineAt(run, p);
    const std::size_t n = LineNumberLength(l);
    spaced = (l[n - 1] == ':' || l[n - 1] == '|') &&
             (n == l.size() || l[n] == ' ' || l[n] == '\n' || l[n] == '\r');
    p += l.size();
  }
  std::string bare;
  bare.reserve(run.size());
  for (std::size_t p = 0; p < run.size();) {
    const std::string_view l = LineAt(run, p);
    std::size_t n = LineNumberLength(l);
    if (spaced && n < l.size() && l[n] == ' ')
      ++n;
    bare.append(l.substr(n));
    p += l.size();
  }
  return bare;
}

/// `s` as the body of a JSON string.
std::string JsonBody(std::string_view s) {
  std::string o;
  o.reserve(s.size() + s.size() / 8);
  for (const char c : s) {
    switch (c) {
      case '\\':
        o += "\\\\";
        break;
      case '"':
        o += "\\\"";
        break;
      case '\n':
        o += "\\n";
        break;
      case '\r':
        o += "\\r";
        break;
      case '\t':
        o += "\\t";
        break;
      case '\b':
        o += "\\b";
        break;
      case '\f':
        o += "\\f";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          constexpr char kHex[] = "0123456789abcdef";
          o += "\\u00";
          o += kHex[(c >> 4) & 0xf];
          o += kHex[c & 0xf];
        } else {
          o += c;
        }
    }
  }
  return o;
}

/// Whether a copy from `from` goes on near where the last one left off.
bool Resumes(std::size_t from, std::size_t last) {
  return from + Lookup::kResumeBack >= last &&
         from <= last + Lookup::kResumeWindow;
}

std::uint64_t Mix(std::uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

std::uint64_t PromptHash(std::span<const std::uint32_t> prompt) {
  std::uint64_t h = 0xcbf29ce484222325ULL;
  for (const std::uint32_t t : prompt)
    h = (h ^ t) * 0x100000001b3ULL;
  return h;
}

}  // namespace

std::size_t LineNumberLength(std::string_view line) {
  std::size_t p = 0;
  while (p < line.size() && (line[p] == ' ' || line[p] == '\t'))
    ++p;
  const std::size_t d = p;
  while (p < line.size() && line[p] >= '0' && line[p] <= '9')
    ++p;
  if (p == d || p - d > 7)
    return 0;
  while (p < line.size() && line[p] == ' ')
    ++p;
  if (p == line.size())
    return 0;
  if (line[p] == '|' || line[p] == '\t')
    return p + 1;
  if (line.substr(p).starts_with(kArrow))
    return p + kArrow.size();
  if (line[p] == ':' && line[p - 1] != ' ')
    return p + 1;
  return 0;
}

ViewTexts ViewsOf(std::string_view source) {
  ViewTexts out;
  ForEachReplyRun(source, [&](std::string_view run, bool numbered) {
    if (!numbered) {
      out.json.push_back(JsonBody(run));
      return;
    }
    out.plain.push_back(Bare(run));
    out.json.push_back(JsonBody(out.plain.back()));
  });
  return out;
}

std::vector<std::string> WithoutLineNumbers(std::string_view source) {
  std::vector<std::string> out;
  ForEachRun(ReplyLines(source), [&](std::string_view run, bool numbered) {
    if (numbered)
      out.push_back(Bare(run));
  });
  return out;
}

void PromptViews::Side::Add(const std::vector<std::uint32_t>& ids) {
  if (ids.size() <= kKey)
    return;
  for (const std::uint32_t id : ids)
    tok.push_back(static_cast<std::int32_t>(id));
  tok.push_back(kEnd);
}

void PromptViews::Side::Index() {
  prev.assign(tok.size(), kNone);
  last.reserve(tok.size());
  for (std::size_t i = kKey - 1; i < tok.size(); ++i) {
    std::uint64_t h = 0;
    bool whole = true;
    for (std::size_t k = 0; k < kKey; ++k) {
      const std::int32_t t = tok[i + 1 - kKey + k];
      if (t == kEnd) {
        whole = false;
        break;
      }
      h = Mix(h ^ static_cast<std::uint32_t>(t));
    }
    if (!whole)
      continue;
    const auto [it, added] = last.try_emplace(h, static_cast<std::uint32_t>(i));
    if (!added) {
      prev[i] = it->second;
      it->second = static_cast<std::uint32_t>(i);
    }
  }
}

ViewCopy PromptViews::Side::Find(std::span<const std::int32_t> history,
                                 std::span<const std::int32_t> tail,
                                 std::size_t least, std::size_t depth,
                                 std::optional<std::size_t> resume) const {
  ViewCopy out;
  const std::size_t n = history.size() + tail.size();
  if (n < kKey || depth == 0 || tok.empty())
    return out;
  const auto at = [&](std::size_t i) {
    return i < history.size() ? history[i] : tail[i - history.size()];
  };
  std::uint64_t h = 0;
  for (std::size_t k = 0; k < kKey; ++k)
    h = Mix(h ^ static_cast<std::uint32_t>(at(n - kKey + k)));
  const auto it = last.find(h);
  if (it == last.end())
    return out;
  // Tokens from `i` to its view's end, up to `depth`; every view ends with
  // kEnd.
  const auto left = [&](std::size_t i) {
    std::size_t count = 0;
    while (count < depth && tok[i + count] != kEnd)
      ++count;
    return count;
  };
  std::size_t follow = 0;
  std::size_t spent = 0;
  int seen = 0;
  for (std::uint32_t e = it->second;
       e != kNone && seen < kCandidates && spent < kComparisons;
       e = prev[e], ++seen) {
    const std::size_t from = std::size_t{e} + 1;
    // A match at a view's end has nothing to propose.
    if (tok[from] == kEnd)
      continue;
    std::size_t len = 0;
    while (len < kMatchCap && len <= e && len < n &&
           tok[e - len] == at(n - 1 - len))
      ++len;
    spent += len + 1;
    const bool resumes = resume && Resumes(from, *resume);
    if (len < (resumes ? std::min(least, Lookup::kResumeMinMatch) : least) ||
        len < kKey || len < out.match || (len == out.match && follow == depth))
      continue;
    // Repeated lines match equally well up to the view's last ones, which
    // little text follows.
    const std::size_t after = left(from);
    if (len == out.match && after <= follow)
      continue;
    out.match = len;
    out.start = from;
    follow = after;
    if (len == kMatchCap && follow == depth)
      break;
  }
  const auto copied = std::span(tok).subspan(out.start, follow);
  out.tokens.assign(copied.begin(), copied.end());
  return out;
}

bool PromptViews::OnlyInView(std::span<const std::int32_t> history,
                             std::span<const std::int32_t> tail,
                             const ViewCopy& copy) const {
  const char sign = copy.json ? '\\' : '\n';
  std::string text;
  // A line's end tells nothing before the token that follows it.
  for (std::size_t i = copy.json ? 0 : 1; i < copy.match; ++i) {
    const std::int32_t token =
        i < tail.size() ? tail[tail.size() - 1 - i]
                        : history[history.size() + tail.size() - 1 - i];
    text.clear();
    state_->tokenizer.append(static_cast<std::uint32_t>(token), text);
    if (text.find(sign) != std::string::npos)
      return true;
  }
  return false;
}

PromptViews::PromptViews(std::span<const std::uint32_t> prompt,
                         ViewTokenizer tokenizer)
    : size_(prompt.size()),
      hash_(PromptHash(prompt)),
      state_(std::make_shared<State>()) {
  state_->tokenizer = std::move(tokenizer);
  const auto keep = std::min(prompt.size(), kPromptMax);
  std::vector<std::uint32_t> tail(
      prompt.end() - static_cast<std::ptrdiff_t>(keep), prompt.end());
  std::thread([state = state_, tail = std::move(tail)] {
    try {
      Build(*state, tail);
    } catch (const std::exception&) {
      // A prompt without views drafts as before.
    }
    {
      const std::lock_guard lock(state->mutex);
      state->ended = true;
    }
    state->ended_cv.notify_all();
  }).detach();
}

PromptViews::~PromptViews() {
  state_->stop.store(true, std::memory_order_relaxed);
}

void PromptViews::Wait() const {
  std::unique_lock lock(state_->mutex);
  state_->ended_cv.wait(lock, [&] { return state_->ended; });
}

bool PromptViews::IsOf(std::span<const std::uint32_t> prompt) const {
  return prompt.size() == size_ && PromptHash(prompt) == hash_;
}

void PromptViews::Build(State& s, const std::vector<std::uint32_t>& prompt) {
  const auto stopped = [&] { return s.stop.load(std::memory_order_relaxed); };
  std::string text;
  std::vector<std::uint32_t> ids;
  const auto add = [&](Side& side, const std::vector<std::string>& views) {
    for (const std::string& v : views) {
      if (stopped())
        return;
      ids.clear();
      s.tokenizer.encode(v, ids);
      side.Add(ids);
    }
  };
  const auto flush = [&] {
    const ViewTexts v = ViewsOf(text);
    add(s.plain, v.plain);
    add(s.json, v.json);
    text.clear();
  };
  for (const std::uint32_t id : prompt) {
    if (stopped())
      return;
    if (!s.tokenizer.append(id, text))
      flush();
  }
  flush();
  if (stopped())
    return;
  s.plain.Index();
  s.json.Index();
  s.ready.store(true, std::memory_order_release);
}

ViewCopy PromptViews::Find(std::span<const std::int32_t> history,
                           std::span<const std::int32_t> tail,
                           std::size_t least, std::size_t depth, bool json,
                           const std::optional<ViewResume>& resume) const {
  if (!ready())
    return {};
  const auto find = [&](const Side& side, bool of_json) {
    auto copy = side.Find(history, tail, least, depth,
                          resume && resume->json == of_json
                              ? std::optional(resume->start)
                              : std::nullopt);
    copy.json = of_json;
    return copy;
  };
  auto p = find(state_->plain, false);
  auto j = find(state_->json, true);
  // Inside a line both are the same tokens: the longer match tells which
  // one the reply writes, and at equal length the reply's kind.
  if (j.match == 0 || p.match > j.match || (p.match == j.match && !json))
    return p;
  return j;
}

void ViewLookup::Clear() {
  views_.reset();
  resume_.reset();
  built_ = false;
}

void ViewLookup::Build(std::span<const std::uint32_t> prompt,
                       ViewTokenizer tokenizer) {
  resume_.reset();
  built_ = true;
  if (views_ != nullptr && views_->IsOf(prompt))
    return;
  views_.reset();
  try {
    views_ = std::make_unique<PromptViews>(prompt, std::move(tokenizer));
  } catch (const std::exception&) {
  }
}

ViewCopy ViewLookup::Find(std::span<const std::int32_t> reply,
                          std::span<const std::int32_t> tail,
                          std::size_t minimum, std::size_t context,
                          std::size_t depth, bool json) const {
  if (views_ == nullptr || context >= Lookup::kMaxMatch)
    return {};
  auto copy = views_->Find(reply, tail, minimum, depth, json, resume_);
  if (copy.match <= context)
    return {};
  const bool resumes = resume_ && resume_->json == copy.json &&
                       Resumes(copy.start, resume_->start);
  if (!resumes && !(json && copy.json) &&
      !views_->OnlyInView(reply, tail, copy))
    return {};
  return copy;
}

void ViewLookup::Observe(ViewResume from, std::size_t proposed,
                         std::size_t accepted) {
  resume_.reset();
  if (2 * accepted >= proposed)
    resume_ = ViewResume{.json = from.json, .start = from.start + accepted};
}

}  // namespace gufo::speculative
