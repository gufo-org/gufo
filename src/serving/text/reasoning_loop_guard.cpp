#include "src/serving/text/reasoning_loop_guard.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/runtime/logging/logging.hpp"

namespace gufo::server {
namespace {

constexpr std::size_t kMaxBufferBytes = 512U * 1024U;
constexpr std::size_t kKeepBufferBytes = 384U * 1024U;

[[nodiscard]] bool IsAsciiSpace(unsigned char byte) noexcept {
  return byte == ' ' || byte == '\t' || byte == '\n' || byte == '\r' ||
         byte == '\v' || byte == '\f';
}

[[nodiscard]] bool IsAsciiWord(unsigned char byte) noexcept {
  return (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') ||
         (byte >= '0' && byte <= '9') || byte == '_';
}

[[nodiscard]] unsigned char AsciiLower(unsigned char byte) noexcept {
  return (byte >= 'A' && byte <= 'Z')
             ? static_cast<unsigned char>(byte + ('a' - 'A'))
             : byte;
}

[[nodiscard]] bool IsUnicodeSpace(std::uint32_t cp) noexcept {
  return cp == 0x00A0U || cp == 0x1680U || (cp >= 0x2000U && cp <= 0x200AU) ||
         cp == 0x2028U || cp == 0x2029U || cp == 0x202FU || cp == 0x205FU ||
         cp == 0x3000U || cp == 0xFEFFU;
}

[[nodiscard]] bool IsUnicodePunct(std::uint32_t cp) noexcept {
  return (cp >= 0x2010U && cp <= 0x206FU) || (cp >= 0x3001U && cp <= 0x303FU) ||
         (cp >= 0xFF01U && cp <= 0xFF0FU) || (cp >= 0xFF1AU && cp <= 0xFF20U) ||
         (cp >= 0xFF3BU && cp <= 0xFF40U) || (cp >= 0xFF5BU && cp <= 0xFF65U);
}

// Decodes one UTF-8 codepoint starting at `pos` and advances `pos`. Invalid
// bytes fall back to their single-byte value so callers never stall.
[[nodiscard]] std::uint32_t DecodeUtf8(std::string_view text,
                                       std::size_t& pos) noexcept {
  const auto lead = static_cast<unsigned char>(text[pos]);
  if (lead < 0x80U) {
    ++pos;
    return lead;
  }
  const auto cont = [&](std::size_t index) noexcept -> bool {
    return index < text.size() &&
           (static_cast<unsigned char>(text[index]) & 0xC0U) == 0x80U;
  };
  if ((lead & 0xE0U) == 0xC0U && cont(pos + 1)) {
    const std::uint32_t cp =
        ((static_cast<std::uint32_t>(lead & 0x1FU) << 6U) |
         static_cast<std::uint32_t>(static_cast<unsigned char>(text[pos + 1]) &
                                    0x3FU));
    pos += 2;
    return cp;
  }
  if ((lead & 0xF0U) == 0xE0U && cont(pos + 1) && cont(pos + 2)) {
    const std::uint32_t cp =
        ((static_cast<std::uint32_t>(lead & 0x0FU) << 12U) |
         (static_cast<std::uint32_t>(static_cast<unsigned char>(text[pos + 1]) &
                                     0x3FU)
          << 6U) |
         static_cast<std::uint32_t>(static_cast<unsigned char>(text[pos + 2]) &
                                    0x3FU));
    pos += 3;
    return cp;
  }
  if ((lead & 0xF8U) == 0xF0U && cont(pos + 1) && cont(pos + 2) &&
      cont(pos + 3)) {
    const std::uint32_t cp =
        ((static_cast<std::uint32_t>(lead & 0x07U) << 18U) |
         (static_cast<std::uint32_t>(static_cast<unsigned char>(text[pos + 1]) &
                                     0x3FU)
          << 12U) |
         (static_cast<std::uint32_t>(static_cast<unsigned char>(text[pos + 2]) &
                                     0x3FU)
          << 6U) |
         static_cast<std::uint32_t>(static_cast<unsigned char>(text[pos + 3]) &
                                    0x3FU));
    pos += 4;
    return cp;
  }
  ++pos;
  return lead;
}

[[nodiscard]] bool HasPeriodicTail(std::string_view text) {
  if (text.size() < kReasoningLoopTailChars)
    return false;
  // Walk back at most kReasoningLoopTailChars codepoint starts from the end.
  std::size_t count = 0;
  std::size_t start = text.size();
  while (start > 0 && count < kReasoningLoopTailChars) {
    --start;
    if ((static_cast<unsigned char>(text[start]) & 0xC0U) != 0x80U)
      ++count;
  }
  if (count < kReasoningLoopTailChars)
    return false;
  std::vector<std::uint32_t> tail;
  tail.reserve(kReasoningLoopTailChars);
  std::size_t pos = start;
  while (pos < text.size()) {
    std::uint32_t cp = DecodeUtf8(text, pos);
    if (cp >= 'A' && cp <= 'Z')
      cp += ('a' - 'A');
    tail.push_back(cp);
  }
  if (tail.size() > kReasoningLoopTailChars) {
    tail.erase(tail.begin(), tail.end() - static_cast<std::ptrdiff_t>(
                                              kReasoningLoopTailChars));
  }
  if (tail.size() != kReasoningLoopTailChars)
    return false;
  for (std::size_t period = 1; period <= kReasoningLoopMaxTailPeriod;
       ++period) {
    if (std::equal(tail.begin() + static_cast<std::ptrdiff_t>(period),
                   tail.end(), tail.begin())) {
      return true;
    }
  }
  return false;
}

struct NgramHash {
  const std::uint32_t* words{nullptr};

  [[nodiscard]] std::size_t operator()(std::uint32_t offset) const noexcept {
    std::uint64_t hash = 14695981039346656037ULL;
    const std::uint32_t* base = words + offset;
    for (std::size_t i = 0; i < kReasoningLoopNgramWidth; ++i) {
      hash ^= static_cast<std::uint64_t>(base[i]) + 0x9e3779b97f4a7c15ULL;
      hash *= 1099511628211ULL;
    }
    return static_cast<std::size_t>(hash);
  }
};

struct NgramEqual {
  const std::uint32_t* words{nullptr};

  [[nodiscard]] bool operator()(std::uint32_t left,
                                std::uint32_t right) const noexcept {
    return std::memcmp(words + left, words + right,
                       kReasoningLoopNgramWidth * sizeof(std::uint32_t)) == 0;
  }
};

}  // namespace

std::optional<ReasoningLoopRecovery> ParseReasoningLoopRecovery(
    std::string_view value) noexcept {
  if (value == "off")
    return ReasoningLoopRecovery::kOff;
  if (value == "wrap")
    return ReasoningLoopRecovery::kWrap;
  return std::nullopt;
}

const char* ReasoningLoopRecoveryName(ReasoningLoopRecovery mode) noexcept {
  switch (mode) {
    case ReasoningLoopRecovery::kOff:
      return "off";
    case ReasoningLoopRecovery::kWrap:
      return "wrap";
  }
  return "off";
}

double ReasoningRepeatCoverage(std::string_view text) {
  if (HasPeriodicTail(text))
    return 1.0;

  std::unordered_map<std::string, std::uint32_t> vocab;
  std::vector<std::uint32_t> all_words;
  all_words.reserve(std::min<std::size_t>(text.size() / 4U + 16U,
                                          kReasoningLoopHistoryWords * 2U));
  std::string scratch;
  const auto intern = [&](std::string_view token) {
    scratch.assign(token);
    const auto [it, inserted] =
        vocab.emplace(scratch, static_cast<std::uint32_t>(vocab.size()));
    all_words.push_back(it->second);
  };

  std::string current_word;
  std::size_t pos = 0;
  while (pos < text.size()) {
    const auto byte = static_cast<unsigned char>(text[pos]);
    if (byte < 0x80U) {
      if (IsAsciiWord(byte)) {
        current_word.push_back(static_cast<char>(AsciiLower(byte)));
        ++pos;
        continue;
      }
      if (!current_word.empty()) {
        intern(current_word);
        current_word.clear();
      }
      if (!IsAsciiSpace(byte)) {
        const char ch = static_cast<char>(byte);
        intern(std::string_view(&ch, 1));
      }
      ++pos;
      continue;
    }
    const std::size_t start = pos;
    const std::uint32_t cp = DecodeUtf8(text, pos);
    const std::string_view slice = text.substr(start, pos - start);
    if (IsUnicodeSpace(cp)) {
      if (!current_word.empty()) {
        intern(current_word);
        current_word.clear();
      }
    } else if (IsUnicodePunct(cp)) {
      if (!current_word.empty()) {
        intern(current_word);
        current_word.clear();
      }
      intern(slice);
    } else {
      current_word.append(slice);
    }
  }
  if (!current_word.empty())
    intern(current_word);

  if (all_words.size() < kReasoningLoopRecentWindowWords)
    return 0.0;

  const std::size_t drop = all_words.size() > kReasoningLoopHistoryWords
                               ? all_words.size() - kReasoningLoopHistoryWords
                               : 0;
  const std::uint32_t* words = all_words.data() + drop;
  const std::size_t word_count = all_words.size() - drop;
  const std::size_t num_grams = word_count - kReasoningLoopNgramWidth + 1;

  std::unordered_map<std::uint32_t, std::uint32_t, NgramHash, NgramEqual>
      counts(num_grams, NgramHash{words}, NgramEqual{words});
  for (std::size_t i = 0; i < num_grams; ++i)
    ++counts[static_cast<std::uint32_t>(i)];

  const std::size_t window_start = word_count - kReasoningLoopRecentWindowWords;
  std::vector<int> diff(kReasoningLoopRecentWindowWords + 1, 0);
  for (std::size_t i = window_start; i < num_grams; ++i) {
    if (counts[static_cast<std::uint32_t>(i)] >= kReasoningLoopMinRepeats) {
      const std::size_t rel = i - window_start;
      ++diff[rel];
      --diff[std::min(rel + kReasoningLoopNgramWidth,
                      kReasoningLoopRecentWindowWords)];
    }
  }

  std::size_t covered = 0;
  int active = 0;
  for (std::size_t i = 0; i < kReasoningLoopRecentWindowWords; ++i) {
    active += diff[i];
    if (active > 0)
      ++covered;
  }
  return static_cast<double>(covered) /
         static_cast<double>(kReasoningLoopRecentWindowWords);
}

ReasoningLoopGuard ReasoningLoopGuard::Create(
    ReasoningLoopRecovery mode, const ext::TextModelRunner& runner,
    std::optional<ext::InitialOutputState> initial,
    std::size_t check_every_tokens, double coverage_threshold) {
  ReasoningLoopGuard guard;
  if (mode != ReasoningLoopRecovery::kWrap || !initial.has_value())
    return guard;
  if (*initial == ext::InitialOutputState::kContent ||
      *initial == ext::InitialOutputState::kContentAfterReasoning)
    return guard;

  const auto base = runner.BuildReasoningBudget(0, {}, *initial);
  if (!base || base->forced.empty())
    return guard;

  auto wrap = std::make_shared<sampling::ReasoningBudget>(*base);
  auto cue_tokens = runner.Tokenize(kReasoningLoopWrapCue);
  std::vector<sampling::TokenId> forced;
  forced.reserve(cue_tokens.size() + base->forced.size());
  forced.insert(forced.end(), cue_tokens.begin(), cue_tokens.end());
  forced.insert(forced.end(), base->forced.begin(), base->forced.end());
  wrap->tokens = 0;
  wrap->forced = std::move(forced);
  wrap->opener.reset();
  wrap->prompt.clear();

  guard.opener_ = base->opener;
  guard.blank_ = base->blank;
  guard.ends_ = base->ends;
  guard.close_tag_ = runner.ReasoningDelimiters().close;
  guard.wrap_budget_ = std::move(wrap);
  guard.check_every_tokens_ = std::max<std::size_t>(1, check_every_tokens);
  guard.next_check_tokens_ = guard.check_every_tokens_;
  guard.coverage_threshold_ = coverage_threshold;
  guard.phase_ =
      guard.opener_.has_value() ? Phase::kWaitingOpen : Phase::kActive;
  return guard;
}

void ReasoningLoopGuard::Disarm() noexcept {
  phase_ = Phase::kOff;
  std::string{}.swap(buffer_);
}

void ReasoningLoopGuard::TrimBuffer() {
  if (buffer_.size() <= kMaxBufferBytes)
    return;
  std::size_t cut = buffer_.size() - kKeepBufferBytes;
  while (cut < buffer_.size() &&
         (static_cast<unsigned char>(buffer_[cut]) & 0xC0U) == 0x80U)
    ++cut;
  while (cut < buffer_.size() &&
         !IsAsciiSpace(static_cast<unsigned char>(buffer_[cut])))
    ++cut;
  if (cut < buffer_.size())
    buffer_.erase(0, cut);
}

void ReasoningLoopGuard::Observe(ext::TextRunnerToken token,
                                 std::string_view piece) {
  if (phase_ == Phase::kOff)
    return;
  if (phase_ == Phase::kWaitingOpen) {
    if (opener_ && token == *opener_) {
      phase_ = Phase::kActive;
      return;
    }
    if (!blank_ || token >= blank_->size() || !(*blank_)[token])
      Disarm();
    return;
  }
  if (std::ranges::find(ends_, token) != ends_.end()) {
    Disarm();
    return;
  }
  const std::size_t prev_size = buffer_.size();
  buffer_.append(piece);
  if (!close_tag_.empty()) {
    const std::size_t scan_from =
        prev_size >= close_tag_.size() ? prev_size - close_tag_.size() + 1 : 0;
    if (buffer_.find(close_tag_, scan_from) != std::string::npos) {
      Disarm();
      return;
    }
  }
  ++reasoning_tokens_seen_;
  TrimBuffer();
}

bool ReasoningLoopGuard::MaybeTrigger(sampling::SamplerState& sampler) {
  if (phase_ != Phase::kActive)
    return false;
  if (sampler.ForcedToken().has_value()) {
    Disarm();
    return false;
  }
  if (reasoning_tokens_seen_ < next_check_tokens_)
    return false;
  next_check_tokens_ = ((reasoning_tokens_seen_ / check_every_tokens_) + 1) *
                       check_every_tokens_;
  const double coverage = ReasoningRepeatCoverage(buffer_);
  if (coverage < coverage_threshold_)
    return false;
  const bool armed = sampler.ForceReasoningEnd(wrap_budget_);
  Disarm();
  if (!armed)
    return false;
  triggered_ = true;
  trigger_tokens_ = reasoning_tokens_seen_;
  trigger_coverage_ = coverage;
  std::ostringstream line;
  line << "event=reasoning_loop_wrap reasoning_tokens=" << trigger_tokens_
       << " coverage=" << std::fixed << std::setprecision(3)
       << trigger_coverage_;
  Logger::Info("reasoning", line.str());
  return true;
}

}  // namespace gufo::server
