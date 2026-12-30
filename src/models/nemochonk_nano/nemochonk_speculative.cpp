#include "src/models/nemochonk_nano/nemochonk_speculative.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <gufo/ext/experimental/device_error.hpp>
#include <numeric>
#include <optional>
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
constexpr std::size_t kVerifyLogitsBytes =
    std::size_t{Engine::kMaxBatchRows} * kVocabRow * sizeof(float);

}  // namespace

// ---- shared ----

NemoChonkVerifyShared::NemoChonkVerifyShared(
    Engine& engine, const ::nemochonk::text::Tokenizer& tok)
    : engine_(&engine), tok_(&tok) {
  Hip(hipMalloc(&verify_logits_, kVerifyLogitsBytes), "verification logits");
}

void NemoChonkVerifyShared::Count(hip::CountingSink& sink) {
  void* logits = nullptr;
  (void)sink.Loose(&logits, kVerifyLogitsBytes, "verification logits");
  CoupledPicker::Count(sink);  // picker_
}

NemoChonkVerifyShared::~NemoChonkVerifyShared() {
  if (verify_logits_ != nullptr)
    (void)hipFree(verify_logits_);
}

void NemoChonkVerifyShared::Settle(
    std::span<NemoChonkTargetExecutor* const> executors) {
  std::vector<Engine::Kept> kept;
  std::vector<Engine::Frontier> frontiers;
  for (auto* x : executors) {
    const auto p = *std::exchange(x->pending_, std::nullopt);
    std::erase(pending_, x);
    const int keep = p.keep > 0 ? p.keep : p.rows;
    Session& s = x->session();
    kept.push_back({&s, keep});
    // The frontier's logits: SelectNext's and the cache's.
    frontiers.push_back(
        {&s,
         verify_logits_ +
             static_cast<std::size_t>(p.row0 + keep - 1) * kVocabRow,
         p.screened});
  }
  if (kept.size() == 1)
    engine_->Accept(*kept[0].s, kept[0].keep);
  else
    engine_->AcceptBatch(kept);
  engine_->SetFrontierLogits(frontiers);
  for (auto* x : executors)
    x->slot_->has_logits = true;
}

void NemoChonkVerifyShared::SettleAll() {
  if (!pending_.empty())
    Settle(std::vector(pending_));
  engine_->Synchronize("accept");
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
  return shared_->picker().HostRow(shared_->engine().stream(), device_row,
                                   VocabularySize());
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
  } else {
    // Each row's id and its logit (clamped to the row), in one round trip.
    e.ArgmaxHost(logits, rows, ids, values);
  }
  return CheckedPicks(logits, rows, ids, values);
}

std::vector<sampling::TokenId> NemoChonkTargetExecutor::CheckedPicks(
    const float* logits, int rows, const std::int32_t* ids,
    const float* values) {
  std::vector<sampling::TokenId> out(static_cast<std::size_t>(rows));
  const std::size_t vocab = VocabularySize();
  for (int r = 0; r < rows; ++r) {
    if ((coupled_ && ids[r] < 0) || !std::isfinite(values[r]))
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

std::optional<HeadScreen> NemoChonkTargetExecutor::VerifyScreen() const {
  // Greedy verification reads only each row's argmax, sampled rows only
  // the tokens their filters can keep, coupled rows only those within the
  // min-p threshold: a screened head.
  if (guided_)
    return guided_->screen;
  if (coupled_)
    return coupled_->screen;
  return sampled_ ? sampled_screen_ : std::optional<HeadScreen>(0.0F);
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
    e.Synchronize("decode");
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
  WholeRows();
  return HostRow(shared_->verify_logits() +
                 (static_cast<std::size_t>(last_row0_) + row) * kVocabRow);
}

void NemoChonkTargetExecutor::ListRows(
    NemoChonkVerifyShared& shared,
    std::span<NemoChonkTargetExecutor* const> executors) {
  std::vector<hipk::NearRule> rules;
  std::uint32_t vocab = 0;
  const auto lists = [](const NemoChonkTargetExecutor& x) {
    return x.sampled_ && x.filtered_ && !x.guided_ && !x.coupled_;
  };
  for (auto* x : executors) {
    x->listed_.clear();
    if (!lists(*x))
      continue;
    vocab = static_cast<std::uint32_t>(x->VocabularySize());
    for (int r = 0; r < x->pending_->rows; ++r)
      rules.push_back(
          x->filtered_->Rule(static_cast<std::uint32_t>(x->pending_->row0 + r),
                             x->pending_->bounded));
  }
  if (rules.empty())
    return;
  const auto* near = shared.picker().Near(shared.engine().stream(),
                                          shared.verify_logits(), vocab, rules);
  for (auto* x : executors)
    if (lists(*x))
      for (int r = 0; r < x->pending_->rows; ++r)
        x->listed_.push_back(
            MakeListedRow(*near++, x->filtered_->Bounds(x->pending_->bounded)));
}

void NemoChonkTargetExecutor::WholeRows() {
  if (!pending_ || !pending_->screened)
    return;
  shared_->engine().FullVerifyLogits(session(), shared_->verify_logits(),
                                     pending_->row0, pending_->rows);
  pending_->bounded = pending_->screened = false;
  NemoChonkTargetExecutor* const self = this;
  ListRows(*shared_, {&self, 1});
}

std::optional<sampling::SamplingDistribution>
NemoChonkTargetExecutor::ListedDistribution(
    std::size_t row, const sampling::SamplerState& sampler) {
  if (row >= listed_.size())
    return std::nullopt;
  auto out = FilteredDistribution(sampler.config(), *filtered_, listed_[row]);
  if (!out && pending_ && pending_->screened) {
    WholeRows();
    out = FilteredDistribution(sampler.config(), *filtered_, listed_[row]);
  }
  return out;
}

sampling::TokenId NemoChonkTargetExecutor::SampleVerificationLogits(
    std::size_t row, sampling::SamplerState& sampler) {
  if (const auto target = ListedDistribution(row, sampler))
    return target->Sample(sampler.mutable_rng_state());
  return ISpeculativeTargetExecutor::SampleVerificationLogits(row, sampler);
}

speculative::SampledVerificationResult
NemoChonkTargetExecutor::VerifySampledToken(
    std::size_t row, sampling::TokenId draft_token,
    std::span<const sampling::TokenId> draft_candidate_ids,
    std::span<const float> draft_candidate_probabilities,
    double draft_token_probability, sampling::SamplerState& sampler) {
  const auto target = ListedDistribution(row, sampler);
  if (!target)
    return ISpeculativeTargetExecutor::VerifySampledToken(
        row, draft_token, draft_candidate_ids, draft_candidate_probabilities,
        draft_token_probability, sampler);
  if (sampler.Uniform() * draft_token_probability <
      target->probability(draft_token)) {
    sampler.Accept(draft_token);
    return {.token = draft_token, .accepted = true};
  }
  return {.token = target->SampleResidual(draft_candidate_ids,
                                          draft_candidate_probabilities,
                                          sampler.mutable_rng_state()),
          .accepted = false};
}

std::size_t NemoChonkTargetExecutor::VocabularySize() const noexcept {
  return std::min<std::size_t>(shared_->tokenizer().VocabSize(), kVocabRow);
}

speculative::VerificationChunkResult
NemoChonkTargetExecutor::ForwardVerificationChunk(
    std::span<const sampling::TokenId> candidate_tokens,
    std::uint32_t start_pos, bool capture_hidden, bool capture_logits) {
  if (capture_hidden || capture_logits)
    throw std::logic_error("NemoChonk verification rows stay on the device");
  const auto rows = candidate_tokens.size();
  if (rows < 1 || rows > static_cast<std::size_t>(Engine::kMaxVerifyRows))
    throw std::logic_error("NemoChonk verification rows out of range");
  BeginPass(start_pos, rows);
  std::vector<std::int32_t> ids(candidate_tokens.begin(),
                                candidate_tokens.end());
  auto& e = shared_->engine();
  const auto screen = e.UsableScreen(VerifyScreen(), static_cast<int>(rows));
  e.Verify(session(), ids, shared_->verify_logits(), screen);
  pending_ = Pending{.pos0 = start_pos,
                     .rows = static_cast<int>(rows),
                     .row0 = 0,
                     .keep = 0,
                     .screened = screen.has_value(),
                     .bounded = screen && screen->bounds};
  shared_->pending_.push_back(this);
  last_row0_ = 0;
  NemoChonkTargetExecutor* const self = this;
  ListRows(*shared_, {&self, 1});
  speculative::VerificationChunkResult result;
  result.predictions = RowPredictions(shared_->verify_logits(), ids, start_pos);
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
    if (item.capture_hidden || item.capture_logits)
      throw std::logic_error("NemoChonk verification rows stay on the device");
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
  // One screen for the pass: the widest of its sessions' (every session's
  // rows stay exact for its own).
  std::optional<HeadScreen> screen = 0.0F;
  for (std::size_t i = 0; i < items.size() && screen; ++i)
    screen = WiderScreen(screen, executors[i]->VerifyScreen());
  screen = shared_->engine().UsableScreen(screen, static_cast<int>(rows));
  std::array<bool, Engine::kMaxVerifyBatch> lora_failed{};
  shared_->engine().VerifyBatch(
      sessions, spans, shared_->verify_logits(), screen,
      std::span<bool>(lora_failed.data(), items.size()));
  // Every session's picks in one launch of each kind (guided ones choose on
  // the host, row by row).
  std::vector<CoupledPicker::Row> coupled;
  bool plain = false;
  for (std::size_t i = 0, row = 0; i < items.size(); ++i) {
    const auto* x = executors[i];
    for (std::size_t r = 0; r < ids[i].size(); ++r, ++row)
      if (!lora_failed[i] && !x->guided_ && x->coupled_)
        coupled.push_back(
            {static_cast<int>(row),
             items[i].position + 1 + static_cast<std::uint32_t>(r),
             &*x->coupled_});
    plain = plain || (!lora_failed[i] && !x->guided_ && !x->coupled_);
  }
  std::int32_t picked[Engine::kMaxBatchRows];
  float values[Engine::kMaxBatchRows];
  if (plain)
    shared_->engine().ArgmaxHost(shared_->verify_logits(),
                                 static_cast<int>(rows), picked, values);
  if (!coupled.empty()) {
    std::int32_t at[Engine::kMaxBatchRows];
    float v[Engine::kMaxBatchRows];
    shared_->picker().Pick(shared_->engine().stream(), shared_->verify_logits(),
                           coupled, at, v);
    for (std::size_t j = 0; j < coupled.size(); ++j) {
      picked[coupled[j].row] = at[j];
      values[coupled[j].row] = v[j];
    }
  }
  int row0 = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto* x = executors[i];
    const int n = static_cast<int>(items[i].tokens.size());
    if (lora_failed[i]) {
      hip::ReportNonfiniteLora(items[i].failure);
    } else {
      x->pending_ = Pending{.pos0 = items[i].position,
                            .rows = n,
                            .row0 = row0,
                            .keep = 0,
                            .screened = screen.has_value(),
                            .bounded = screen && screen->bounds};
      x->last_row0_ = row0;
      shared_->pending_.push_back(x);
    }
    row0 += n;
  }
  ListRows(*shared_, shared_->pending_);
  speculative::TargetVerificationBatch result;
  result.physical_width = items.size();
  row0 = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto* x = executors[i];
    const int n = static_cast<int>(items[i].tokens.size());
    auto& chunk = result.chunks.emplace_back();
    if (lora_failed[i]) {
      row0 += n;
      continue;
    }
    try {
      const float* logits =
          shared_->verify_logits() + static_cast<std::size_t>(row0) * kVocabRow;
      chunk.predictions =
          x->guided_ ? x->RowPredictions(logits, ids[i], items[i].position)
                     : x->CheckedPicks(logits, n, picked + row0, values + row0);
    } catch (const sampling::NonfiniteLogits&) {
      // VerifyBatch recorded this lane before picking failed. Remove both
      // records, or the next pass will wait for an Accept that cannot come.
      shared_->engine().RejectVerification(x->session());
      x->pending_.reset();
      std::erase(shared_->pending_, x);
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
  // The sessions of one pass settle together, after the last commit.
  auto& all = shared_->pending_;
  if (std::all_of(all.begin(), all.end(),
                  [](const auto* x) { return x->pending_->keep > 0; }))
    shared_->Settle(std::vector(all));
}

void NemoChonkTargetExecutor::Settle() {
  if (!pending_)
    return;
  NemoChonkTargetExecutor* const one[1] = {this};
  shared_->Settle(one);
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

/// The shortest context match that drafts in ProposeBatch: up to
/// Engine::kDraftDepth tokens, and Engine::kLookupDepth from kCopySure on.
constexpr std::size_t kLookupLeast = 8;

/// `copy`, or the prompt view's copy (PromptViews) of the same suffix: the
/// longer match is the likelier source. At equal length a plain view's,
/// since the prompt's own numbered text matches up to a line's end and goes
/// on with a number the reply leaves out; a JSON view's only when the reply
/// writes JSON (`json`), since inside a line it is the context's own text. A
/// copy at FindCopy's longest match copies the same text, and the context's
/// is the later one. `wait`: for views still being built, since a request
/// whose draws depend on its drafts must not depend on their timing.
ContextCopy WithViewCopy(ContextCopy copy, const NemoChonkSlot& slot,
                         std::span<const std::int32_t> history,
                         std::int32_t current, std::size_t least,
                         std::size_t depth, bool json, bool wait = false) {
  if (copy.match >= kCopyLongest)
    return copy;
  const auto views = slot.prompt_views();
  if (views && wait)
    views->Wait();
  if (!views || !views->ready())
    return copy;
  auto view = views->Find(history, {&current, 1}, least, depth, json);
  if (view.match == 0 || view.match < copy.match ||
      (view.match == copy.match && view.json && !json))
    return copy;
  return {.match = view.match, .tokens = std::move(view.tokens)};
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
  // The session's known context and the current token.
  ContextCopy copy;
  if (const auto hist = s.history(); hist.size() == pos0) {
    const auto least = guide != nullptr ? kGuidedCopyLeast : kCopyLeast;
    const auto current = static_cast<std::int32_t>(current_token);
    copy = WithViewCopy(FindCopy(hist, current, least, Engine::kCopyDepth),
                        *slot_, hist, current, least, Engine::kCopyDepth,
                        guide != nullptr);
  }
  const auto max_rows = static_cast<int>(
      std::min<std::size_t>({static_cast<std::size_t>(Engine::kMaxCopyRows),
                             budget, e.max_context() - pos0}));
  const auto tree = RunNemoChonkTreeStep(
      e, s, static_cast<std::int32_t>(current_token), shared_->verify_logits(),
      coupled_ ? &*coupled_ : nullptr, guide, max_rows, VerifyScreen(),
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
      },
      copy);
  speculative::SpeculativeVerifier::StepResult result;
  result.draft_count = tree.draft_count;
  result.physical_width = 1;
  result.emitted_tokens.assign(tree.emitted.begin(), tree.emitted.end());
  result.accepted_count = tree.emitted.size() - 1;
  e.SetFrontierLogits(s,
                      shared_->verify_logits() +
                          static_cast<std::size_t>(tree.accept_row) * kVocabRow,
                      VerifyScreen().has_value());
  slot_->has_logits = true;
  e.Synchronize("tree accept");
  return result;
}

// ---- MTP draft ----

NemoChonkMtpDraftBackend::NemoChonkMtpDraftBackend(
    NemoChonkVerifyShared& shared, NemoChonkSlot& slot)
    : shared_(&shared), slot_(&slot) {}

speculative::DraftProposal NemoChonkMtpDraftBackend::Propose(
    std::span<const sampling::TokenId> prompt_tokens, std::uint32_t current_pos,
    std::uint32_t max_tokens) {
  return ProposeForRequest({.backend = this,
                            .tokens = prompt_tokens,
                            .position = current_pos,
                            .max_tokens = max_tokens});
}

speculative::DraftProposal NemoChonkMtpDraftBackend::ProposeSampled(
    std::span<const sampling::TokenId> prompt_tokens, std::uint32_t current_pos,
    std::uint32_t max_tokens, float temperature, std::uint64_t* rng_state) {
  if (!(temperature > 0.0F))
    throw std::invalid_argument("invalid NemoChonk sampled draft request");
  return ProposeForRequest({.backend = this,
                            .tokens = prompt_tokens,
                            .position = current_pos,
                            .max_tokens = max_tokens,
                            .temperature = temperature,
                            .rng_state = rng_state});
}

speculative::DraftProposal NemoChonkMtpDraftBackend::ProposeForRequest(
    const speculative::DraftProposalRequest& request) {
  return std::move(ProposeBatch({&request, 1}).front());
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
  // A context match drafts without the MTP head. Sampled, each draft is a
  // certain proposal (probability 1), so verification stays exact.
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
    const auto current = static_cast<std::int32_t>(prompt_tokens.back());
    const auto depth = at_most(Engine::kLookupDepth);
    const auto copy =
        WithViewCopy(FindCopy(hist, current, kLookupLeast, depth), *slot_, hist,
                     current, kLookupLeast, depth, guide_.has_value(), sampled);
    hit.assign(copy.tokens.begin(), copy.tokens.end());
    if (copy.match < kCopySure)
      hit.resize(std::min(hit.size(), at_most(Engine::kDraftDepth)));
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

namespace {

/// A sampled draft step: the head's distribution over its shortlist's
/// kSampledCandidates best tokens (`logits`, best first), with the filters
/// the target's rows go through (rejection sampling accepts most when the
/// two are close, and is exact for any proposal).
struct SampledDraftRow {
  static constexpr std::size_t kK =
      NemoChonkMtpDraftBackend::kSampledCandidates;
  std::array<double, kK> p{};
  float best{0.0F}, second{0.0F};  // before the filters

  SampledDraftRow(const float* logits, float temperature,
                  const sampling::SamplingConfig* filters) {
    double total = 0.0;
    for (std::size_t i = 0; i < kK; ++i) {
      if (std::isfinite(logits[i]))
        p[i] =
            std::exp(static_cast<double>(logits[i] - logits[0]) / temperature);
      total += p[i];
    }
    best = static_cast<float>(p[0] / total);
    second = static_cast<float>(p[1] / total);
    if (filters != nullptr) {
      const auto least = std::max<std::size_t>(filters->min_keep, 1);
      double before = 0.0, kept = 0.0;
      for (std::size_t i = 0; i < kK; ++i) {
        const bool out =
            i >= least &&
            ((filters->top_k > 0 &&
              i >= static_cast<std::size_t>(filters->top_k)) ||
             (filters->top_p < 1.0F &&
              before >= static_cast<double>(filters->top_p) * total) ||
             p[i] < static_cast<double>(filters->min_p));
        before += p[i];
        if (out)
          p[i] = 0.0;
        kept += p[i];
      }
      total = kept;
    }
    for (auto& v : p)
      v /= total;
  }

  /// The chance that a draft drawn from it is accepted.
  [[nodiscard]] float Acceptance(bool later) const {
    return SampledDraftAcceptance(best, second, later);
  }
  [[nodiscard]] std::size_t Draw(std::uint64_t* rng_state) const {
    const double u = sampling::Uniform(rng_state);
    double sum = 0.0;
    std::size_t chosen = 0;
    for (std::size_t i = 0; i < kK && p[i] > 0.0; ++i) {
      chosen = i;
      sum += p[i];
      if (u < sum)
        break;
    }
    return chosen;
  }
};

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
  if (requests.empty() ||
      requests.size() > static_cast<std::size_t>(Engine::kMaxVerifyBatch))
    throw std::logic_error("NemoChonk draft batch size");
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
  const std::size_t vocab = shared_->tokenizer().VocabSize();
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
    // The sampled drafts, which must be verified once drawn, get their rows
    // in order of their acceptance: known before the draw, so no draft is
    // dropped for the token it is, which would bias the reply.
    std::vector<std::optional<SampledDraftRow>> drawn(live.size());
    std::vector<std::size_t> order(live.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    for (std::size_t j = 0; j < live.size(); ++j) {
      const auto& r = requests[live[j]];
      const auto* lane_ids = ids.data() + j * Engine::kMaxDraftTop;
      const auto* lane_vals = vals.data() + j * Engine::kMaxDraftTop;
      if (jobs[live[j]].sampled && std::isfinite(lane_vals[0]) &&
          std::none_of(lane_ids, lane_ids + kK, [&](std::int32_t id) {
            return id < 0 || static_cast<std::size_t>(id) >= vocab;
          }))
        drawn[j].emplace(lane_vals, r.temperature,
                         r.sampler ? &r.sampler->config() : nullptr);
    }
    const auto likely = [&](std::size_t j) {
      return drawn[j] ? drawn[j]->Acceptance(d > 0) : 0.0F;
    };
    std::stable_sort(
        order.begin(), order.end(),
        [&](std::size_t a, std::size_t b) { return likely(a) > likely(b); });
    for (const std::size_t j : order) {
      const std::size_t i = live[j];
      const auto* lane_ids = ids.data() + j * Engine::kMaxDraftTop;
      const auto* lane_vals = vals.data() + j * Engine::kMaxDraftTop;
      const auto pos = requests[i].position + 1 + static_cast<std::uint32_t>(d);
      if (jobs[i].sampled) {
        const float p = likely(j);
        if (!drawn[j] || !planner.Worth(i, p)) {
          planner.Stop(i);
          continue;
        }
        const SampledDraftRow& row = *drawn[j];
        const std::size_t chosen = row.Draw(requests[i].rng_state);
        for (std::size_t c = 0; c < SampledDraftRow::kK; ++c) {
          proposals[i].candidate_ids.push_back(
              static_cast<sampling::TokenId>(lane_ids[c]));
          proposals[i].candidate_probabilities.push_back(
              static_cast<float>(row.p[c]));
        }
        jobs[i].last = lane_ids[chosen];
        proposals[i].tokens.push_back(
            static_cast<sampling::TokenId>(jobs[i].last));
        planner.Add(i, p, true);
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
  for (auto& proposal : proposals)
    proposal.single_pass = true;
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
