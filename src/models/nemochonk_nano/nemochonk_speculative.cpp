#include "src/models/nemochonk_nano/nemochonk_speculative.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <gufo/ext/experimental/device_error.hpp>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/models/nemochonk_nano/nemochonk_cache_adapter.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tokenizer.hpp"

namespace gufo::models::nemochonk {
namespace {

void Hip(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw hip::DeviceError(std::string("nemochonk speculative: ") + what +
                               ": " + hipGetErrorString(e),
                           hip::IsDeviceLoss(e));
}

constexpr std::size_t kVocabRow = Config::kVocab;

}  // namespace

// ---- shared ----

NemoChonkVerifyShared::NemoChonkVerifyShared(
    Engine& engine, const ::nemochonk::text::Tokenizer& tok)
    : engine_(&engine), tok_(&tok) {
  Hip(hipMalloc(&verify_logits_,
                std::size_t{Engine::kMaxBatchRows} * kVocabRow * sizeof(float)),
      "verification logits");
  Hip(hipHostMalloc(
          reinterpret_cast<void**>(&host_rows_),
          std::size_t{Engine::kMaxVerifyRows} * kVocabRow * sizeof(float),
          hipHostMallocDefault),
      "verification logits");
}

NemoChonkVerifyShared::~NemoChonkVerifyShared() {
  if (verify_logits_ != nullptr)
    (void)hipFree(verify_logits_);
  if (host_rows_ != nullptr)
    (void)hipHostFree(host_rows_);
}

const float* NemoChonkVerifyShared::CopyRowsToHost(const float* device_rows,
                                                   std::size_t rows) {
  if (rows > static_cast<std::size_t>(Engine::kMaxVerifyRows))
    throw std::logic_error("NemoChonk host rows out of range");
  Hip(hipMemcpyAsync(host_rows_, device_rows, rows * kVocabRow * sizeof(float),
                     hipMemcpyDeviceToHost, engine_->stream()),
      "logits copy");
  Hip(hipStreamSynchronize(engine_->stream()), "logits copy");
  return host_rows_;
}

void NemoChonkVerifyShared::SettleAll() {
  // Settle removes the executor from pending_.
  while (!pending_.empty())
    pending_.back()->Settle();
  Hip(hipStreamSynchronize(engine_->stream()), "accept");
}

void NemoChonkVerifyShared::Abandon() noexcept {
  engine_->AbandonVerify();
  for (auto* executor : pending_)
    executor->pending_.reset();
  pending_.clear();
}

// ---- target ----

NemoChonkTargetExecutor::NemoChonkTargetExecutor(NemoChonkVerifyShared& shared,
                                                 NemoChonkSlot& slot)
    : shared_(&shared), slot_(&slot) {}

NemoChonkTargetExecutor::~NemoChonkTargetExecutor() {
  if (pending_)
    shared_->Abandon();
}

Session& NemoChonkTargetExecutor::session() const {
  return slot_->session();
}

sampling::TokenId NemoChonkTargetExecutor::ForwardPromptBatch(
    std::span<const sampling::TokenId>) {
  throw std::logic_error("NemoChonk prompts run through the runner's prefill");
}

void NemoChonkTargetExecutor::BeginPass(std::uint32_t start_pos,
                                        std::size_t rows) {
  // A pass reuses the verification snapshots and rows: every verification
  // still pending keeps what its verifier committed first.
  shared_->SettleAll();
  Session& s = session();
  if (start_pos != s.position())
    throw std::logic_error("NemoChonk verification position mismatch");
  if (s.position() + rows > shared_->engine().max_context())
    throw std::runtime_error("NemoChonk context is full");
  slot_->BeforeWrite(s.position(), s.position() + rows);
  slot_->has_logits = false;
}

std::span<const float> NemoChonkTargetExecutor::HostRow(
    const float* device_row) {
  host_.resize(VocabularySize());
  auto& e = shared_->engine();
  Hip(hipMemcpyAsync(host_.data(), device_row, host_.size() * sizeof(float),
                     hipMemcpyDeviceToHost, e.stream()),
      "logits copy");
  Hip(hipStreamSynchronize(e.stream()), "logits copy");
  return host_;
}

std::vector<sampling::TokenId> NemoChonkTargetExecutor::Predictions(
    const float* logits, int rows) {
  auto& e = shared_->engine();
  std::int32_t ids[Engine::kMaxBatchRows];
  float values[Engine::kMaxBatchRows];
  e.ArgmaxHost(logits, rows, ids);
  for (int r = 0; r < rows; ++r) {
    const std::size_t id = static_cast<std::size_t>(
        std::clamp<std::int32_t>(ids[r], 0, 0x7fffffff));
    Hip(hipMemcpyAsync(&values[r],
                       logits + static_cast<std::size_t>(r) * kVocabRow +
                           std::min(id, kVocabRow - 1),
                       sizeof(float), hipMemcpyDeviceToHost, e.stream()),
        "argmax logit");
  }
  Hip(hipStreamSynchronize(e.stream()), "argmax logit");
  std::vector<sampling::TokenId> out(static_cast<std::size_t>(rows));
  const std::size_t vocab = VocabularySize();
  for (int r = 0; r < rows; ++r) {
    if (!std::isfinite(values[r]))
      throw sampling::NonfiniteLogits("NemoChonk logits are not finite");
    if (ids[r] >= 0 && static_cast<std::size_t>(ids[r]) < vocab) {
      out[static_cast<std::size_t>(r)] = static_cast<sampling::TokenId>(ids[r]);
      continue;
    }
    // The winner is a padding row: the argmax among the tokenizer's ids.
    const auto row = HostRow(logits + static_cast<std::size_t>(r) * kVocabRow);
    out[static_cast<std::size_t>(r)] = static_cast<sampling::TokenId>(
        std::max_element(row.begin(), row.end()) - row.begin());
  }
  return out;
}

sampling::TokenId NemoChonkTargetExecutor::ForwardToken(
    sampling::TokenId token_id, std::uint32_t pos, bool compute_logits) {
  BeginPass(pos, 1);
  Session& s = session();
  auto& e = shared_->engine();
  const auto id = static_cast<std::int32_t>(token_id);
  e.Decode(s, std::span<const std::int32_t>(&id, 1), nullptr);
  slot_->has_logits = true;
  if (!compute_logits) {
    Hip(hipStreamSynchronize(e.stream()), "decode");
    return 0;
  }
  return Predictions(s.logits(), 1).front();
}

void NemoChonkTargetExecutor::SaveState(std::uint32_t) {
  // Verification records every row's recurrent state itself (Engine::Verify).
}

void NemoChonkTargetExecutor::RestoreState() {
  if (!pending_)
    throw std::logic_error("NemoChonk restore without a verification");
}

std::span<const float> NemoChonkTargetExecutor::CopyLastLogits() {
  Settle();
  shared_->engine().FullLogits(session());
  return HostRow(session().logits());
}

std::span<const float> NemoChonkTargetExecutor::CopyVerificationLogits(
    std::size_t row) {
  return HostRow(shared_->verify_logits() +
                 (static_cast<std::size_t>(last_row0_) + row) * kVocabRow);
}

std::size_t NemoChonkTargetExecutor::VocabularySize() const noexcept {
  return std::min<std::size_t>(shared_->tokenizer().VocabSize(), kVocabRow);
}

speculative::VerificationChunkResult
NemoChonkTargetExecutor::ForwardVerificationChunk(
    std::span<const sampling::TokenId> candidate_tokens,
    std::uint32_t start_pos, bool capture_hidden, bool capture_logits) {
  if (capture_hidden)
    throw std::logic_error("NemoChonk MTP needs no verification hidden states");
  const auto rows = candidate_tokens.size();
  if (rows < 1 || rows > static_cast<std::size_t>(Engine::kMaxVerifyRows))
    throw std::logic_error("NemoChonk verification rows out of range");
  BeginPass(start_pos, rows);
  std::vector<std::int32_t> ids(candidate_tokens.begin(),
                                candidate_tokens.end());
  auto& e = shared_->engine();
  // Greedy verification reads only each row's argmax, sampled rows only
  // the tokens their filters can keep: a screened head.
  const std::optional<float> screen =
      capture_logits ? sampled_screen_ : std::optional<float>(0.0F);
  e.Verify(session(), ids, shared_->verify_logits(), screen);
  pending_ = Pending{.pos0 = start_pos,
                     .rows = static_cast<int>(rows),
                     .row0 = 0,
                     .keep = 0,
                     .screened = screen.has_value()};
  shared_->pending_.push_back(this);
  last_row0_ = 0;
  speculative::VerificationChunkResult result;
  result.predictions =
      Predictions(shared_->verify_logits(), static_cast<int>(rows));
  if (capture_logits) {
    result.vocab_size = VocabularySize();
    // One copy of every row into pinned memory (one wait), then the
    // tokenizer's ids of each row: the values CopyVerificationLogits returns.
    const float* host = shared_->CopyRowsToHost(
        shared_->verify_logits() +
            static_cast<std::size_t>(last_row0_) * kVocabRow,
        rows);
    result.logits.reserve(rows * result.vocab_size);
    for (std::size_t r = 0; r < rows; ++r) {
      const float* row = host + r * kVocabRow;
      result.logits.insert(result.logits.end(), row, row + result.vocab_size);
    }
  }
  return result;
}

speculative::TargetVerificationBatch
NemoChonkTargetExecutor::ForwardVerificationBatch(
    std::span<const speculative::TargetVerificationItem> items) {
  if (items.size() < 2)
    return ISpeculativeTargetExecutor::ForwardVerificationBatch(items);
  std::vector<NemoChonkTargetExecutor*> executors;
  std::size_t rows = 0;
  for (const auto& item : items) {
    auto* executor = dynamic_cast<NemoChonkTargetExecutor*>(item.executor);
    if (executor == nullptr || executor->shared_ != shared_)
      throw std::logic_error("NemoChonk verification batch mixes engines");
    if (item.capture_hidden)
      throw std::logic_error(
          "NemoChonk MTP needs no verification hidden states");
    if (item.tokens.empty() ||
        item.tokens.size() > static_cast<std::size_t>(Engine::kMaxVerifyRows))
      throw std::logic_error("NemoChonk verification rows out of range");
    executors.push_back(executor);
    rows += item.tokens.size();
  }
  if (items.size() > static_cast<std::size_t>(Engine::kMaxVerifyBatch) ||
      rows > static_cast<std::size_t>(Engine::kMaxBatchRows))
    throw std::logic_error("NemoChonk verification batch too wide");
  shared_->SettleAll();
  std::vector<Session*> sessions;
  std::vector<std::vector<std::int32_t>> ids;
  std::vector<std::span<const std::int32_t>> spans;
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto* x = executors[i];
    Session& s = x->session();
    if (items[i].position != s.position())
      throw std::logic_error("NemoChonk verification position mismatch");
    x->slot_->BeforeWrite(s.position(), s.position() + items[i].tokens.size());
    x->slot_->has_logits = false;
    sessions.push_back(&s);
    ids.emplace_back(items[i].tokens.begin(), items[i].tokens.end());
  }
  for (const auto& v : ids)
    spans.emplace_back(v);
  // One margin for the pass: the widest of its sessions' (every session's
  // rows stay exact for its own).
  std::optional<float> screen = 0.0F;
  for (std::size_t i = 0; i < items.size() && screen; ++i) {
    if (!items[i].capture_logits)
      continue;
    const auto m = executors[i]->sampled_screen_;
    screen = m ? std::optional<float>(std::min(*screen, *m)) : std::nullopt;
  }
  shared_->engine().VerifyBatch(sessions, spans, shared_->verify_logits(),
                                screen);
  speculative::TargetVerificationBatch result;
  result.physical_width = items.size();
  int row0 = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto* x = executors[i];
    const int n = static_cast<int>(items[i].tokens.size());
    x->pending_ = Pending{
        .pos0 = items[i].position,
        .rows = n,
        .row0 = row0,
        .keep = 0,
        .screened = screen.has_value() &&
                    rows <= static_cast<std::size_t>(Engine::kMaxVerifyRows)};
    x->last_row0_ = row0;
    shared_->pending_.push_back(x);
    auto& chunk = result.chunks.emplace_back();
    try {
      chunk.predictions = x->Predictions(
          shared_->verify_logits() + static_cast<std::size_t>(row0) * kVocabRow,
          n);
      if (items[i].capture_logits) {
        chunk.vocab_size = x->VocabularySize();
        for (int r = 0; r < n; ++r) {
          const auto row =
              x->CopyVerificationLogits(static_cast<std::size_t>(r));
          chunk.logits.insert(chunk.logits.end(), row.begin(), row.end());
        }
      }
    } catch (const sampling::NonfiniteLogits&) {
      if (items[i].failure == nullptr)
        throw;
      *items[i].failure = std::current_exception();
      chunk = {};
    }
    row0 += n;
  }
  return result;
}

void NemoChonkTargetExecutor::CommitVerificationChunk(
    std::span<const sampling::TokenId> committed_tokens,
    std::uint32_t start_pos) {
  if (!pending_)
    throw std::logic_error("NemoChonk commit without a verification");
  const std::size_t end = start_pos + committed_tokens.size();
  if (end <= pending_->pos0 ||
      end > pending_->pos0 + static_cast<std::size_t>(pending_->rows))
    throw std::logic_error("NemoChonk commit outside its verification");
  pending_->keep = static_cast<int>(end - pending_->pos0);
  Settle();
}

void NemoChonkTargetExecutor::Settle() {
  if (!pending_)
    return;
  const Pending p = *pending_;
  pending_.reset();
  auto& list = shared_->pending_;
  list.erase(std::remove(list.begin(), list.end(), this), list.end());
  const int keep = p.keep > 0 ? p.keep : p.rows;
  auto& e = shared_->engine();
  Session& s = session();
  e.Accept(s, keep);
  // The frontier's logits: SelectNext's and the cache's.
  e.SetFrontierLogits(
      s,
      shared_->verify_logits() +
          static_cast<std::size_t>(p.row0 + keep - 1) * kVocabRow,
      p.screened);
  slot_->has_logits = true;
}

sampling::TokenId NemoChonkTargetExecutor::GetEosTokenId() const noexcept {
  return shared_->tokenizer().eos_id();
}

bool NemoChonkTargetExecutor::IsStopToken(
    sampling::TokenId token) const noexcept {
  return shared_->tokenizer().IsStop(token);
}

std::string_view NemoChonkTargetExecutor::DecodeToken(
    sampling::TokenId token_id) const noexcept {
  if (token_id >= shared_->tokenizer().VocabSize())
    return {};
  return shared_->tokenizer().TokenBytes(token_id);
}

namespace {

/// Context lookup: the shortest and longest suffix of the context that a
/// lookup matches, and how far back it searches.
constexpr std::size_t kLookupMinMatch = 8, kLookupMaxMatch = 32;
constexpr std::size_t kLookupWindow = 16384;
/// A match of at least kLookupLong tokens drafts up to `long_depth` tokens,
/// a shorter one `depth`.
constexpr std::size_t kLookupLong = 16;

/// The `depth` tokens that followed the earlier occurrence of the longest
/// suffix of `ctx` (kLookupMinMatch..kLookupMaxMatch tokens, the latest of
/// equal ones), or none. Model-free drafts: exact verification keeps the
/// output that of plain decoding.
std::vector<sampling::TokenId> LookupDrafts(
    std::span<const sampling::TokenId> ctx, std::size_t depth,
    std::size_t long_depth) {
  std::vector<sampling::TokenId> out;
  const std::size_t n = ctx.size();
  if (depth == 0 || n < kLookupMinMatch + depth + 1)
    return out;
  // Occurrence ending at i (exclusive) with depth tokens after it: i <= n -
  // depth; the suffix itself ends at n.
  const std::size_t lo = n > kLookupWindow ? n - kLookupWindow : 0;
  std::size_t best_len = 0, best_end = 0;
  for (std::size_t i = n - depth; i > lo + kLookupMinMatch - 1; --i) {
    if (i == n || ctx[i - 1] != ctx[n - 1])
      continue;
    std::size_t len = 0;
    const std::size_t limit = std::min({kLookupMaxMatch, i - lo});
    while (len < limit && ctx[i - 1 - len] == ctx[n - 1 - len])
      ++len;
    if (len >= kLookupMinMatch && len > best_len) {
      best_len = len;
      best_end = i;
      if (len == kLookupMaxMatch)
        break;
    }
  }
  if (best_len == 0)
    return out;
  const std::size_t take =
      std::min(best_len >= kLookupLong ? long_depth : depth, n - best_end);
  out.assign(ctx.begin() + static_cast<std::ptrdiff_t>(best_end),
             ctx.begin() + static_cast<std::ptrdiff_t>(best_end + take));
  return out;
}

}  // namespace

std::optional<speculative::SpeculativeVerifier::StepResult>
NemoChonkTargetExecutor::TryVerifyGreedyTree(sampling::TokenId current_token,
                                             std::uint32_t budget) {
  auto& e = shared_->engine();
  Session& s = session();
  const std::size_t pos0 = s.position();
  if (budget < 4 || pos0 == 0 || s.mtp_rows() + 1 != pos0 ||
      pos0 + 4 > e.max_context())
    return std::nullopt;
  // Defer to the wider lookup=7 chain when context lookup matches.
  {
    const auto hist = s.history();
    if (hist.size() == pos0) {
      std::vector<sampling::TokenId> ctx(hist.begin(), hist.end());
      ctx.push_back(current_token);
      if (!LookupDrafts(ctx, Engine::kDraftDepth, Engine::kLookupDepth).empty())
        return std::nullopt;
    }
  }
  const auto top2_probs = [](const float* lg, int k, float& p1, float& p2) {
    float mx = lg[0];
    for (int i = 1; i < k; ++i)
      mx = std::max(mx, lg[i]);
    double sum = 0.0;
    for (int i = 0; i < k; ++i)
      sum += std::exp(static_cast<double>(lg[i] - mx));
    p1 = static_cast<float>(std::exp(static_cast<double>(lg[0] - mx)) / sum);
    p2 = static_cast<float>(std::exp(static_cast<double>(lg[1] - mx)) / sum);
  };
  const auto cur = static_cast<std::int32_t>(current_token);
  std::int32_t ids0[8], ids1[8];
  float lg0[8], lg1[8];
  e.MtpDraftTop(s, cur, 0, 8, ids0, lg0);
  float p1_0 = 0.0f, p2_0 = 0.0f;
  top2_probs(lg0, 8, p1_0, p2_0);
  e.MtpDraftTop(s, ids0[0], 1, 8, ids1, lg1);
  float p1_1 = 0.0f, p2_1 = 0.0f;
  top2_probs(lg1, 8, p1_1, p2_1);
  const float ev1 = p2_0;
  const float ev2 = p1_0 * p2_1;
  const float ev0 = p1_0 * p1_1 * 0.45f;
  int mode = 0;
  if (ev1 >= ev2 && ev1 >= ev0)
    mode = 1;
  else if (ev2 >= ev0)
    mode = 2;
  std::int32_t row3 = 0;
  if (mode == 0)
    row3 = e.MtpDraftGreedy(s, ids1[0], 2).token;
  else if (mode == 1)
    row3 = ids0[1];
  else
    row3 = ids1[1];
  const std::int32_t rows[4] = {cur, ids0[0], ids1[0], row3};
  BeginPass(static_cast<std::uint32_t>(pos0), 4);
  e.Verify(s, rows, shared_->verify_logits(), 0.0F, mode);
  const auto best = Predictions(shared_->verify_logits(), 4);
  speculative::SpeculativeVerifier::StepResult result;
  result.draft_count = mode == 0 ? 3 : 2;
  result.physical_width = 1;
  int accept_row = 0;
  const auto match = [&](std::size_t row, std::int32_t tok) {
    return best[row] == static_cast<sampling::TokenId>(tok) &&
           !IsStopToken(best[row]);
  };
  if (match(0, rows[1])) {
    result.emitted_tokens.push_back(best[0]);
    accept_row = 1;
    if (match(1, rows[2])) {
      result.emitted_tokens.push_back(best[1]);
      accept_row = 2;
      if (mode == 0 && match(2, rows[3])) {
        result.emitted_tokens.push_back(best[2]);
        accept_row = 3;
      }
    } else if (mode == 2 && match(1, rows[3])) {
      result.emitted_tokens.push_back(best[1]);
      accept_row = 3;
    }
  } else if (mode == 1 && match(0, rows[3])) {
    result.emitted_tokens.push_back(best[0]);
    accept_row = 3;
  }
  result.accepted_count = result.emitted_tokens.size();
  result.emitted_tokens.push_back(best[static_cast<std::size_t>(accept_row)]);
  e.AcceptTree(s, accept_row);
  e.SetFrontierLogits(s,
                      shared_->verify_logits() +
                          static_cast<std::size_t>(accept_row) * kVocabRow,
                      true);
  slot_->has_logits = true;
  Hip(hipStreamSynchronize(e.stream()), "tree accept");
  return result;
}

// ---- MTP draft ----

NemoChonkMtpDraftBackend::NemoChonkMtpDraftBackend(
    NemoChonkVerifyShared& shared, NemoChonkSlot& slot)
    : shared_(&shared), slot_(&slot) {}

speculative::DraftProposal NemoChonkMtpDraftBackend::Propose(
    std::span<const sampling::TokenId> prompt_tokens, std::uint32_t current_pos,
    std::uint32_t max_tokens) {
  return Run(prompt_tokens, current_pos, max_tokens, 0.0F, nullptr);
}

speculative::DraftProposal NemoChonkMtpDraftBackend::ProposeSampled(
    std::span<const sampling::TokenId> prompt_tokens, std::uint32_t current_pos,
    std::uint32_t max_tokens, float temperature, std::uint64_t* rng_state) {
  if (!std::isfinite(temperature) || temperature <= 0.0F ||
      rng_state == nullptr)
    throw std::invalid_argument("invalid NemoChonk sampled draft request");
  return Run(prompt_tokens, current_pos, max_tokens, temperature, rng_state);
}

speculative::DraftProposal NemoChonkMtpDraftBackend::Run(
    std::span<const sampling::TokenId> prompt_tokens, std::uint32_t current_pos,
    std::uint32_t max_tokens, float temperature, std::uint64_t* rng_state) {
  speculative::DraftProposal proposal;
  const bool sampled = temperature > 0.0F;
  const int depth =
      Begin(prompt_tokens, current_pos, max_tokens, sampled, proposal);
  auto& e = shared_->engine();
  Session& s = slot_->session();
  auto last = static_cast<std::int32_t>(prompt_tokens.back());
  for (int d = 0; d < depth; ++d) {
    if (!sampled) {
      const auto pick = e.MtpDraftGreedy(s, last, d);
      if (!TakeGreedy(proposal, pick.token, pick.prob, last))
        break;
    } else {
      // The kSampledCandidates best logits of the draft's shortlist, best
      // first, selected on the device.
      std::int32_t top[kSampledCandidates];
      float topv[kSampledCandidates];
      e.MtpDraftTop(s, last, d, static_cast<int>(kSampledCandidates), top,
                    topv);
      if (!TakeSampled(proposal, top, topv, temperature, rng_state, last))
        break;
    }
  }
  return proposal;
}

int NemoChonkMtpDraftBackend::Begin(
    std::span<const sampling::TokenId> prompt_tokens, std::uint32_t current_pos,
    std::uint32_t max_tokens, bool sampled,
    speculative::DraftProposal& proposal) {
  proposal.start_pos = current_pos;
  auto& e = shared_->engine();
  Session& s = slot_->session();
  // MTP row position - 1 needs the session's exact rows below it.
  if (prompt_tokens.empty() || current_pos == 0 ||
      current_pos != s.position() || s.mtp_rows() + 1 != current_pos)
    return 0;
  // Rows [current_pos, current_pos + 1 + drafts) must fit the context.
  const std::size_t room = e.max_context() - current_pos - 1;
  const int depth = static_cast<int>(std::min<std::size_t>(
      {static_cast<std::size_t>(Engine::kDraftDepth), max_tokens, room}));
  const std::size_t vocab = shared_->tokenizer().VocabSize();
  if (sampled)
    proposal.candidates_per_token = kSampledCandidates;
  // A context lookup hit drafts without the MTP head. Sampled, each draft
  // is a certain proposal (probability 1), so verification stays exact.
  // The session's known context and the current token.
  const auto hist = s.history();
  std::vector<sampling::TokenId> hit;
  if (hist.size() == current_pos) {
    std::vector<sampling::TokenId> ctx(hist.begin(), hist.end());
    ctx.push_back(prompt_tokens.back());
    hit = LookupDrafts(
        ctx, static_cast<std::size_t>(depth),
        std::min<std::size_t>({static_cast<std::size_t>(Engine::kLookupDepth),
                               max_tokens, room}));
  }
  if (hit.empty())
    return depth;
  proposal.tokens = hit;
  if (sampled)
    for (const sampling::TokenId t : hit)
      // The token, then distinct ids of probability 0.
      for (std::size_t i = 0; i < kSampledCandidates; ++i) {
        proposal.candidate_ids.push_back(
            static_cast<sampling::TokenId>((t + i) % vocab));
        proposal.candidate_probabilities.push_back(i == 0 ? 1.0F : 0.0F);
      }
  return 0;
}

bool NemoChonkMtpDraftBackend::TakeGreedy(speculative::DraftProposal& proposal,
                                          std::int32_t token, float prob,
                                          std::int32_t& last) const {
  const std::size_t vocab = shared_->tokenizer().VocabSize();
  if (token < 0 || static_cast<std::size_t>(token) >= vocab)
    return false;
  proposal.tokens.push_back(static_cast<sampling::TokenId>(token));
  last = token;
  return prob >= Engine::kDraftGate;
}

bool NemoChonkMtpDraftBackend::TakeSampled(speculative::DraftProposal& proposal,
                                           const std::int32_t* top,
                                           const float* topv, float temperature,
                                           std::uint64_t* rng_state,
                                           std::int32_t& last) const {
  const std::size_t vocab = shared_->tokenizer().VocabSize();
  constexpr std::size_t k = kSampledCandidates;
  const float best = topv[0];
  if (!std::isfinite(best) || std::any_of(top, top + k, [&](std::int32_t id) {
        return id < 0 || static_cast<std::size_t>(id) >= vocab;
      }))
    return false;
  double weights[kSampledCandidates];
  double total = 0.0;
  for (std::size_t i = 0; i < k; ++i) {
    const float v = topv[i];
    weights[i] = std::isfinite(v)
                     ? std::exp(static_cast<double>(v - best) / temperature)
                     : 0.0;
    total += weights[i];
  }
  const double u = sampling::Uniform(rng_state) * total;
  double acc = 0.0;
  std::size_t chosen = 0;
  for (std::size_t i = 0; i < k; ++i) {
    acc += weights[i];
    if (u < acc) {
      chosen = i;
      break;
    }
    chosen = i;
  }
  const auto token = static_cast<std::int32_t>(top[chosen]);
  const auto prob = static_cast<float>(weights[chosen] / total);
  for (std::size_t i = 0; i < k; ++i) {
    proposal.candidate_ids.push_back(static_cast<sampling::TokenId>(top[i]));
    proposal.candidate_probabilities.push_back(
        static_cast<float>(weights[i] / total));
  }
  proposal.tokens.push_back(static_cast<sampling::TokenId>(token));
  last = token;
  return prob >= Engine::kDraftGate;
}

std::vector<speculative::DraftProposal> NemoChonkMtpDraftBackend::ProposeBatch(
    std::span<const speculative::DraftProposalRequest> requests) {
  std::vector<NemoChonkMtpDraftBackend*> backends;
  for (const auto& request : requests) {
    auto* b = dynamic_cast<NemoChonkMtpDraftBackend*>(request.backend);
    if (b == nullptr || b->shared_ != shared_)
      return IDraftBackend::ProposeBatch(requests);
    backends.push_back(b);
  }
  if (requests.size() < 2 ||
      requests.size() > static_cast<std::size_t>(Engine::kMaxVerifyBatch))
    return IDraftBackend::ProposeBatch(requests);
  for (std::size_t i = 0; i < backends.size(); ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (backends[i] == backends[j])
        throw std::invalid_argument("draft batch repeats a session");
  // Each request's Run, its MTP steps in lockstep: step d of every request
  // still drafting runs in one pass.
  struct Job {
    int depth{0};
    bool sampled{false};
    std::int32_t last{0};
  };
  const std::size_t n = requests.size();
  std::vector<speculative::DraftProposal> proposals(n);
  std::vector<Job> jobs(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& r = requests[i];
    jobs[i].sampled = r.temperature > 0.0F;
    if (jobs[i].sampled &&
        (!std::isfinite(r.temperature) || r.rng_state == nullptr))
      throw std::invalid_argument("invalid NemoChonk sampled draft request");
    jobs[i].depth = backends[i]->Begin(r.tokens, r.position, r.max_tokens,
                                       jobs[i].sampled, proposals[i]);
    if (jobs[i].depth > 0)
      jobs[i].last = static_cast<std::int32_t>(r.tokens.back());
  }
  auto& e = shared_->engine();
  constexpr int kK = static_cast<int>(kSampledCandidates);
  static_assert(kK <= Engine::kMaxDraftTop);
  for (int d = 0;; ++d) {
    std::vector<std::size_t> live;
    std::vector<Session*> sessions;
    std::vector<std::int32_t> tokens;
    std::vector<int> top_k;
    for (std::size_t i = 0; i < n; ++i) {
      if (d >= jobs[i].depth)
        continue;
      live.push_back(i);
      sessions.push_back(&backends[i]->slot_->session());
      tokens.push_back(jobs[i].last);
      top_k.push_back(jobs[i].sampled ? kK : 0);
    }
    if (live.empty())
      break;
    std::vector<Engine::DraftPick> picks(live.size());
    std::vector<std::int32_t> ids(live.size() * Engine::kMaxDraftTop);
    std::vector<float> vals(live.size() * Engine::kMaxDraftTop);
    e.MtpDraftLanes(sessions, tokens, d, top_k, picks.data(), ids.data(),
                    vals.data());
    for (std::size_t j = 0; j < live.size(); ++j) {
      const std::size_t i = live[j];
      const bool more =
          jobs[i].sampled
              ? TakeSampled(proposals[i], ids.data() + j * Engine::kMaxDraftTop,
                            vals.data() + j * Engine::kMaxDraftTop,
                            requests[i].temperature, requests[i].rng_state,
                            jobs[i].last)
              : TakeGreedy(proposals[i], picks[j].token, picks[j].prob,
                           jobs[i].last);
      if (!more)
        jobs[i].depth = d + 1;  // no further step
    }
  }
  return proposals;
}

speculative::SpeculativeOptions NemoChonkSpeculativeOptions(
    std::uint32_t max_drafts, std::uint32_t min_drafts) {
  const auto depth = static_cast<std::uint32_t>(Engine::kLookupDepth);
  speculative::SpeculativeOptions o;
  o.max_draft_tokens = std::clamp<std::uint32_t>(max_drafts, 1, depth);
  o.min_draft_tokens =
      std::clamp<std::uint32_t>(min_drafts, 1, o.max_draft_tokens);
  o.initial_draft_tokens = o.max_draft_tokens;
  o.enable_adaptive_draft_length = false;
  // Verification is one pass of the token and its drafts (Engine::Verify).
  o.use_batched_verification = true;
  o.retain_frontier_logits = false;
  return o;
}

}  // namespace gufo::models::nemochonk
