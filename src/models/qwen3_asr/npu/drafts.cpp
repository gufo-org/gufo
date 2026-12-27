#include "src/models/qwen3_asr/npu/drafts.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace gufo::models::qwen3_asr::npu {

using gufo::npu::Qwen3CpuDraft;
using gufo::npu::Qwen3Decoder;

Drafts::Drafts(Qwen3Decoder& decoder, std::size_t slots, std::size_t capacity,
               std::function<void(std::uint32_t, float*)> embed,
               bool (*stops)(std::uint32_t))
    : decoder_(decoder),
      capacity_(capacity),
      embed_(std::move(embed)),
      stops_(stops),
      slots_(slots),
      x_(kRows * kWidth),
      drafter_(decoder.DraftView()) {}

Drafts::~Drafts() {
  {
    const std::lock_guard lock(mutex_);
    closing_ = true;
  }
  if (begun_) {
    try {
      drafter_.Finish();
    } catch (...) {
    }
  }
}

void Drafts::Expect(std::size_t slot, std::size_t position,
                    std::span<const std::uint32_t> inputs) {
  const std::lock_guard lock(mutex_);
  Slot& s = slots_.at(slot);
  const std::size_t n = position - s.at;
  if (position >= s.at && n < s.tokens.size()) {
    const auto from = s.tokens.begin() + std::ptrdiff_t(n);
    const std::size_t known = s.tokens.size() - n;
    if (known >= inputs.size() &&
        std::equal(inputs.begin(), inputs.end(), from)) {
      s.tokens.erase(s.tokens.begin(), from);
      s.seen -= std::min(s.seen, n);
      s.at = position;
      return;
    }
  }
  s = {.at = position,
       .tokens = {inputs.begin(), inputs.end()},
       .seen = 0,
       .until = 0,
       .version = s.version + 1,
       .stops = false,
       .ended = false};
}

void Drafts::Follow(std::size_t slot, std::size_t position) {
  std::unique_lock lock(mutex_);
  Slot& s = slots_.at(slot);
  s.until = std::min(position, capacity_ - 1);
  if (!drafting_ && Wants(s))
    Start();
}

void Drafts::Leave(std::size_t slot) {
  const std::lock_guard lock(mutex_);
  Slot& s = slots_.at(slot);
  s.tokens.clear();
  s.seen = 0;
  ++s.version;
}

std::size_t Drafts::Take(std::size_t slot, std::size_t least, std::size_t count,
                         std::uint32_t* out) {
  std::unique_lock lock(mutex_);
  Slot& s = slots_.at(slot);
  s.until = std::max(s.until, std::min(s.at + least, capacity_ - 1));
  const auto ready = [&] {
    return s.stops || s.tokens.size() > least || !Wants(s);
  };
  while (!ready()) {
    if (!drafting_)
      Start();
    drafted_.wait(lock, [&] { return ready() || !drafting_; });
  }
  const std::size_t n =
      s.tokens.empty() ? 0 : std::min(count, s.tokens.size() - 1);
  if (n > 0)
    std::copy_n(s.tokens.begin() + 1, n, out);
  return n;
}

void Drafts::Rank(const float* states, std::size_t count,
                  Qwen3Decoder::Top* out) {
  std::unique_lock lock(mutex_);
  bool done = false;
  rank_ = [&, states, count, out] {
    const auto results = drafter_.Rank(states, count);
    for (std::size_t i = 0; i < results.size(); ++i)
      out[i] = decoder_.Best(results[i]);
    done = true;
  };
  if (!drafting_)
    Start();
  drafted_.wait(lock, [&] { return done || !drafting_; });
  if (!done) {
    rank_ = nullptr;
    if (std::exchange(begun_, false))
      drafter_.Finish();  // throws what ended it
    throw std::runtime_error("Qwen3-ASR NPU: the drafter ended");
  }
}

// With the lock held.
void Drafts::Start() {
  if (std::exchange(begun_, false))
    drafter_.Finish();  // it has nothing left to do
  drafting_ = true;
  begun_ = true;
  drafter_.Begin([this] { Draft(); });
}

// On the drafter's thread, until no slot wants more.
void Drafts::Draft() {
  std::unique_lock lock(mutex_);
  struct Ended {
    Drafts& d;
    ~Ended() {
      d.drafting_ = false;
      d.drafted_.notify_all();
    }
  } ended{*this};
  while (!closing_) {
    if (const auto rank = std::exchange(rank_, nullptr)) {
      rank();
      drafted_.notify_all();
    }
    std::vector<Qwen3CpuDraft::Row> rows;
    struct Last {
      std::size_t slot, row;
      std::uint64_t version;
    };
    std::vector<Last> last;
    for (std::size_t i = 0; i < slots_.size(); ++i) {
      Slot& s = slots_[i];
      if (!Wants(s) || rows.size() + s.tokens.size() - s.seen > kRows)
        continue;
      for (; s.seen < s.tokens.size(); ++s.seen) {
        float* x = x_.data() + rows.size() * kWidth;
        embed_(s.tokens[s.seen], x);
        rows.push_back({int(i), int(s.at + s.seen), int(s.at), x});
      }
      last.push_back({i, rows.size() - 1, s.version});
    }
    if (rows.empty())
      return;
    lock.unlock();
    std::array<Qwen3Decoder::Top, kRows> tops;
    try {
      const auto results = drafter_.Run(rows);
      for (const Last& l : last)
        tops[l.row] = decoder_.Best(results[l.row]);
    } catch (...) {
      lock.lock();
      throw;
    }
    lock.lock();
    for (const Last& l : last) {
      Slot& s = slots_[l.slot];
      if (s.version != l.version)
        continue;  // dropped meanwhile
      // If the text ends here, the pass over this row will tell; else the
      // runner-up is the likeliest.
      const auto& t = tops[l.row];
      const auto stops = [&](int id) {
        return id >= 0 && stops_(std::uint32_t(id));
      };
      const int next = stops(t.id) ? t.second_id : t.id;
      s.stops |= stops(t.id);
      s.ended = next < 0 || stops(next);
      if (!s.ended)
        s.tokens.push_back(std::uint32_t(next));
    }
    drafted_.notify_all();
  }
}

}  // namespace gufo::models::qwen3_asr::npu
