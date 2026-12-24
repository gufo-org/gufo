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
  Hip(host_storage_.Allocate(
          &host_rows_,
          std::size_t{Engine::kMaxVerifyRows} * kVocabRow * sizeof(float),
          hipHostMallocNonCoherent),
      "verification logits");
}

NemoChonkVerifyShared::~NemoChonkVerifyShared() {
  if (verify_logits_ != nullptr)
    (void)hipFree(verify_logits_);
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
  const auto row = shared_->picker().HostRow(shared_->engine().stream(),
                                             device_row, VocabularySize());
  host_.assign(row.begin(), row.end());
  return host_;
}

std::vector<sampling::TokenId> NemoChonkTargetExecutor::Predictions(
    const float* logits, int rows, std::uint32_t first_pos,
    const std::uint32_t* positions) {
  auto& e = shared_->engine();
  std::int32_t ids[Engine::kMaxBatchRows];
  float values[Engine::kMaxBatchRows];
  if (coupled_) {
    std::uint32_t pos[Engine::kMaxBatchRows];
    for (int r = 0; r < rows; ++r)
      pos[r] = positions != nullptr ? positions[r]
                                    : first_pos + static_cast<std::uint32_t>(r);
    shared_->picker().Pick(e.stream(), logits, rows, pos, *coupled_, ids,
                           values);
    std::vector<sampling::TokenId> out(static_cast<std::size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      if (ids[r] < 0 || !std::isfinite(values[r]))
        throw sampling::NonfiniteLogits("NemoChonk logits are not finite");
      out[static_cast<std::size_t>(r)] = static_cast<sampling::TokenId>(ids[r]);
    }
    return out;
  }
  // Each row's id and its logit (clamped to the row), in one round trip.
  e.ArgmaxHost(logits, rows, ids, values);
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

void NemoChonkTargetExecutor::SetGuided(const std::optional<Guided>& guided,
                                        const sampling::SamplerState& state) {
  guided_ = guided;
  guided_state_.reset();
  if (guided_)
    guided_state_.emplace(state);
  guided_pos_ = static_cast<std::uint32_t>(session().position()) + 1;
}

std::vector<sampling::TokenId> NemoChonkTargetExecutor::RowPredictions(
    const float* logits, std::span<const std::int32_t> tokens,
    std::uint32_t start_pos, int mode, const std::uint32_t* positions) {
  const auto rows = static_cast<int>(tokens.size());
  if (!guided_)
    return Predictions(logits, rows, start_pos + 1, positions);
  // A later chunk of the same step starts with a draft the last one's final
  // row predicted.
  if (guided_pos_ == start_pos) {
    guided_state_->Accept(static_cast<sampling::TokenId>(tokens.front()));
    ++guided_pos_;
  }
  if (guided_pos_ != start_pos + 1)
    throw std::logic_error("NemoChonk guided state is not at its rows");
  std::uint32_t pos[Engine::kMaxBatchRows];
  for (int r = 0; r < rows; ++r)
    pos[r] = positions != nullptr
                 ? positions[r]
                 : start_pos + 1 + static_cast<std::uint32_t>(r);
  std::size_t accepted = 0;
  const auto ids = GuidedPredict(
      shared_->engine().stream(), shared_->picker(), *guided_, logits, tokens,
      mode, pos, *guided_state_,
      [&](std::int32_t t) {
        return IsStopToken(static_cast<sampling::TokenId>(t));
      },
      &accepted);
  guided_pos_ += static_cast<std::uint32_t>(accepted);
  return {ids.begin(), ids.end()};
}

std::optional<float> NemoChonkTargetExecutor::VerifyScreen(
    bool capture_logits) const {
  // Greedy verification reads only each row's argmax, sampled rows only
  // the tokens their filters can keep, coupled rows only those within the
  // min-p threshold: a screened head.
  if (guided_)
    return guided_->screen;
  if (coupled_)
    return coupled_->screen;
  return capture_logits ? sampled_screen_ : std::optional<float>(0.0F);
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
  return RowPredictions(s.logits(), {&id, 1}, pos).front();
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
  const std::optional<float> screen = VerifyScreen(capture_logits);
  e.Verify(session(), ids, shared_->verify_logits(), screen);
  pending_ = Pending{.pos0 = start_pos,
                     .rows = static_cast<int>(rows),
                     .row0 = 0,
                     .keep = 0,
                     .screened = screen.has_value()};
  shared_->pending_.push_back(this);
  last_row0_ = 0;
  speculative::VerificationChunkResult result;
  result.predictions = RowPredictions(shared_->verify_logits(), ids, start_pos);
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
    const auto m = executors[i]->VerifyScreen(items[i].capture_logits);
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
    x->pending_ = Pending{.pos0 = items[i].position,
                          .rows = n,
                          .row0 = row0,
                          .keep = 0,
                          .screened = screen.has_value()};
    x->last_row0_ = row0;
    shared_->pending_.push_back(x);
    auto& chunk = result.chunks.emplace_back();
    try {
      chunk.predictions = x->RowPredictions(
          shared_->verify_logits() + static_cast<std::size_t>(row0) * kVocabRow,
          ids[i], items[i].position);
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
                                             std::uint32_t budget,
                                             const GuidedDrafting* guide) {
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
  const auto max_rows = static_cast<int>(
      std::min<std::size_t>({static_cast<std::size_t>(Engine::kMaxVerifyRows),
                             budget, e.max_context() - pos0}));
  const auto tree = RunNemoChonkTreeStep(
      e, s, static_cast<std::int32_t>(current_token), shared_->verify_logits(),
      coupled_ ? &*coupled_ : nullptr, guide, max_rows, VerifyScreen(false),
      [&](std::size_t rows) {
        BeginPass(static_cast<std::uint32_t>(pos0), rows);
      },
      [&](const float* logits, std::span<const std::int32_t> rows, int mode,
          const std::uint32_t* positions) {
        const auto ids = RowPredictions(
            logits, rows, static_cast<std::uint32_t>(pos0), mode, positions);
        return std::vector<std::int32_t>(ids.begin(), ids.end());
      },
      [&](std::int32_t t) {
        return IsStopToken(static_cast<sampling::TokenId>(t));
      });
  speculative::SpeculativeVerifier::StepResult result;
  result.draft_count = tree.draft_count;
  result.physical_width = 1;
  result.emitted_tokens.assign(tree.emitted.begin(), tree.emitted.end());
  result.accepted_count = tree.emitted.size() - 1;
  e.SetFrontierLogits(s,
                      shared_->verify_logits() +
                          static_cast<std::size_t>(tree.accept_row) * kVocabRow,
                      VerifyScreen(false).has_value());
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
  const int depth = Begin(prompt_tokens, current_pos, max_tokens,
                          Engine::kDraftDepth, sampled, proposal);
  auto& e = shared_->engine();
  Session& s = slot_->session();
  auto last = static_cast<std::int32_t>(prompt_tokens.back());
  for (int d = 0; d < depth; ++d) {
    if (!sampled && guide_) {
      std::int32_t ids[kCoupledDraftTop];
      float lg[kCoupledDraftTop];
      e.MtpDraftTop(s, last, d, kCoupledDraftTop, ids, lg);
      if (!TakeGuided(proposal, ids, lg,
                      current_pos + 1 + static_cast<std::uint32_t>(d), last))
        break;
    } else if (!sampled && coupled_) {
      // The coupled pick of the draft's position, gated on its probability.
      const auto pick = CoupledDraftStep(
          e, s, last, d, current_pos + 1 + static_cast<std::uint32_t>(d),
          *coupled_);
      if (!TakeGreedy(proposal, pick.best, pick.p_best, last))
        break;
    } else if (!sampled) {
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
    std::uint32_t max_tokens, int most, bool sampled,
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
  const auto at_most = [&](int depth) {
    return std::min<std::size_t>(
        {static_cast<std::size_t>(depth), max_tokens, room});
  };
  const std::size_t vocab = shared_->tokenizer().VocabSize();
  if (sampled)
    proposal.candidates_per_token = kSampledCandidates;
  // A context lookup hit drafts without the MTP head. Sampled, each draft
  // is a certain proposal (probability 1), so verification stays exact.
  // The session's known context and the current token.
  const auto hist = s.history();
  std::vector<sampling::TokenId> hit;
  if (!sampled && guide_) {
    const auto forced = GuidedForced(guide_->state, shared_->tokenizer(),
                                     at_most(Engine::kLookupDepth));
    if (forced.size() >= kGuidedForcedMin)
      hit.assign(forced.begin(), forced.end());
  }
  if (hit.empty() && hist.size() == current_pos) {
    std::vector<sampling::TokenId> ctx(hist.begin(), hist.end());
    ctx.push_back(prompt_tokens.back());
    hit = LookupDrafts(ctx, at_most(Engine::kDraftDepth),
                       at_most(Engine::kLookupDepth));
  }
  if (hit.empty())
    return static_cast<int>(at_most(most));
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

bool NemoChonkMtpDraftBackend::TakeGuided(speculative::DraftProposal& proposal,
                                          const std::int32_t* ids,
                                          const float* logits,
                                          std::uint32_t pos,
                                          std::int32_t& last) {
  const auto pick = GuidedDraftPick(guide_->rule, ids, logits, kCoupledDraftTop,
                                    pos, guide_->state);
  const bool more = TakeGreedy(proposal, pick.best, pick.p_best, last);
  if (!more ||
      shared_->tokenizer().IsStop(static_cast<sampling::TokenId>(pick.best)))
    return false;
  guide_->state.Accept(static_cast<sampling::TokenId>(pick.best));
  return true;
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

namespace {

/// The chance that a draft drawn from these candidates' softmax is accepted
/// by rejection sampling.
float SampledAcceptance(const float* logits, int k, float temperature) {
  double total = 0.0;
  for (int i = 0; i < k; ++i)
    if (std::isfinite(logits[i]))
      total +=
          std::exp(static_cast<double>(logits[i] - logits[0]) / temperature);
  return total > 0.0 ? static_cast<float>(0.5 + 0.5 / total) : 0.0F;
}

}  // namespace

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
  // The requests' MTP steps in lockstep: step d of every request the planner
  // still drafts for runs in one pass.
  struct Job {
    bool sampled{false};
    std::int32_t last{0};
  };
  const std::size_t n = requests.size();
  std::vector<speculative::DraftProposal> proposals(n);
  std::vector<Job> jobs(n);
  std::vector<int> most(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& r = requests[i];
    jobs[i].sampled = r.temperature > 0.0F;
    if (jobs[i].sampled &&
        (!std::isfinite(r.temperature) || r.rng_state == nullptr))
      throw std::invalid_argument("invalid NemoChonk sampled draft request");
    const int depth =
        backends[i]->Begin(r.tokens, r.position, r.max_tokens,
                           Engine::kLookupDepth, jobs[i].sampled, proposals[i]);
    most[i] = depth > 0 ? depth : static_cast<int>(proposals[i].tokens.size());
    if (depth > 0)
      jobs[i].last = static_cast<std::int32_t>(r.tokens.back());
  }
  BatchVerifyPlanner planner(
      static_cast<int>(std::max(n, shared_->batch_sessions())), most);
  for (std::size_t i = 0; i < n; ++i)
    if (!proposals[i].tokens.empty())
      planner.Found(i, most[i]);
  auto& e = shared_->engine();
  constexpr int kK = static_cast<int>(kSampledCandidates);
  static_assert(kK <= Engine::kMaxDraftTop);
  for (int d = 0;; ++d) {
    const auto live = planner.Next();
    if (live.empty())
      break;
    std::vector<Session*> sessions;
    std::vector<std::int32_t> tokens;
    std::vector<int> top_k;
    for (const std::size_t i : live) {
      sessions.push_back(&backends[i]->slot_->session());
      tokens.push_back(jobs[i].last);
      top_k.push_back(jobs[i].sampled ? kK : kCoupledDraftTop);
    }
    std::vector<Engine::DraftPick> picks(live.size());
    std::vector<std::int32_t> ids(live.size() * Engine::kMaxDraftTop);
    std::vector<float> vals(live.size() * Engine::kMaxDraftTop);
    e.MtpDraftLanes(sessions, tokens, d, top_k, picks.data(), ids.data(),
                    vals.data());
    // A lane left out of a step drafts no further.
    for (std::size_t i = 0, j = 0; i < n; ++i) {
      if (j < live.size() && live[j] == i)
        ++j;
      else
        planner.Stop(i);
    }
    for (std::size_t j = 0; j < live.size(); ++j) {
      const std::size_t i = live[j];
      const auto* lane_ids = ids.data() + j * Engine::kMaxDraftTop;
      const auto* lane_vals = vals.data() + j * Engine::kMaxDraftTop;
      const auto pos = requests[i].position + 1 + static_cast<std::uint32_t>(d);
      if (jobs[i].sampled) {
        // Decided before the draw: a draft dropped for the token it is would
        // bias the reply.
        const float p =
            SampledAcceptance(lane_vals, kK, requests[i].temperature);
        const std::size_t before = proposals[i].tokens.size();
        if (planner.Worth(i, p))
          (void)TakeSampled(proposals[i], lane_ids, lane_vals,
                            requests[i].temperature, requests[i].rng_state,
                            jobs[i].last);
        if (proposals[i].tokens.size() > before)
          planner.Add(i, p, true);
        else
          planner.Stop(i);
        continue;
      }
      const auto& guide = backends[i]->guide_;
      const auto& c = backends[i]->coupled_;
      const auto pick =
          guide ? GuidedDraftPick(guide->rule, lane_ids, lane_vals,
                                  kCoupledDraftTop, pos, guide->state)
          : c ? CoupledDraftPick(lane_ids, lane_vals, kCoupledDraftTop, pos, *c)
              : GreedyDraftPick(lane_ids, lane_vals, kCoupledDraftTop);
      const auto token = static_cast<sampling::TokenId>(pick.best);
      if (pick.best < 0 || token >= shared_->tokenizer().VocabSize() ||
          shared_->tokenizer().IsStop(token)) {
        planner.Stop(i);
        continue;
      }
      proposals[i].tokens.push_back(token);
      jobs[i].last = pick.best;
      planner.Add(i, DraftAcceptance(pick.p_best, pick.p_alt, d > 0), false);
      if (guide)
        backends[i]->guide_->state.Accept(token);
    }
  }
  const auto drafts = planner.Choose();
  for (std::size_t i = 0; i < n; ++i) {
    const auto keep = static_cast<std::size_t>(drafts[i]);
    auto& proposal = proposals[i];
    proposal.tokens.resize(keep);
    proposal.candidate_ids.resize(keep * proposal.candidates_per_token);
    proposal.candidate_probabilities.resize(keep *
                                            proposal.candidates_per_token);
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
