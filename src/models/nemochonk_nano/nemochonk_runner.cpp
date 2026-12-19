// Gufo text runner for NemoChonk Nano 95B-A7B: chat template, tool dialect,
// component cache and one-token autoregressive decoding on the engine.
//
// Concurrency: engine calls are not thread-safe. Every one runs under
// EngineAccess::mutex (released while a prefill yields to the host's decode
// round); the cache adapter takes it for region work. MutationGuard calls
// (Slot::BeforeWrite) happen before the lock, since the cache may wait on
// captures that read the engine stream.
#include "src/models/nemochonk_nano/nemochonk_runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/experimental/admission_query.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/sha256.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_cache_adapter.hpp"
#include "src/models/nemochonk_nano/nemochonk_engine.hpp"
#include "src/models/nemochonk_nano/nemochonk_state_layout.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_chat_template.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_gguf_meta.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_gufo_adapter.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tokenizer.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tool_dialect.hpp"

namespace gufo::models::nemochonk {
namespace {

namespace g = ::gufo::ext;
namespace nt = ::nemochonk::text;
namespace ga = ::nemochonk::text::gufo_adapter;
namespace dialect = ::nemochonk::text::dialect;

constexpr std::string_view kModelId = "nemochonk-nano-95b-a7b-q4";
constexpr std::string_view kStateAbi = "nemochonk-hip-v1";
/// Layer groups a pass may be split into (40 trunk blocks).
constexpr std::size_t kMaxLayerGroups = 8;

void HipCheck(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    (void)hipGetLastError();
    throw std::runtime_error(std::string("nemochonk: ") + what + ": " +
                             hipGetErrorString(e));
  }
}

class NemoChonkState final : public g::TextRunnerState {
public:
  NemoChonkState(NemoChonkSlot& slot, NemoChonkCacheAdapter& adapter)
      : slot_(&slot), adapter_(&adapter) {}
  void Invalidate() noexcept override {
    pending.reset();
    (void)adapter_->Invalidate(*slot_);
  }
  [[nodiscard]] NemoChonkSlot& slot() const { return *slot_; }
  [[nodiscard]] NemoChonkCacheAdapter& adapter() const { return *adapter_; }
  [[nodiscard]] Session& session() const { return slot_->session(); }
  [[nodiscard]] std::shared_ptr<mem::StateAccount> state_account()
      const override {
    return session().account();
  }
  [[nodiscard]] g::TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = session().allocated_bytes(),
            .temporary_scratch_bytes = 0};
  }
  /// Host copy of the logits for the host sampler (one vocabulary row).
  std::vector<float> host_logits;
  /// A token an MTP step selected from its last verified row but did not
  /// run: the next step's first token (its draw is already spent).
  std::optional<g::TextDecodeSelection> pending;

private:
  NemoChonkSlot* slot_;
  NemoChonkCacheAdapter* adapter_;
};

NemoChonkState& Require(g::TextRunnerState& s) {
  auto* st = dynamic_cast<NemoChonkState*>(&s);
  if (st == nullptr)
    throw std::invalid_argument("state belongs to another runner");
  return *st;
}
const NemoChonkState& Require(const g::TextRunnerState& s) {
  return Require(const_cast<g::TextRunnerState&>(s));
}

class NemoChonkRunner final : public g::HipTextModelRunner {
public:
  NemoChonkRunner(std::shared_ptr<EngineAccess> access,
                  std::unique_ptr<nt::Tokenizer> tok, std::uint32_t max_context,
                  cache::Identity identity, bool durable)
      : access_(std::move(access)),
        tok_(std::move(tok)),
        max_context_(max_context),
        identity_(std::move(identity)),
        durable_(durable) {
    HipCheck(hipMalloc(&argmax_dev_, sizeof(std::int32_t)), "argmax buffer");
    if (access_->engine->has_mtp())
      HipCheck(hipMalloc(&verify_logits_, std::size_t{Engine::kMaxVerifyRows} *
                                              Config::kVocab * sizeof(float)),
               "verify logits");
  }
  ~NemoChonkRunner() override {
    if (argmax_dev_ != nullptr)
      (void)hipFree(argmax_dev_);
    if (verify_logits_ != nullptr)
      (void)hipFree(verify_logits_);
  }

  // ---- descriptor, claim, plans ----
  [[nodiscard]] g::TextRunnerDescriptor Descriptor() const override {
    g::TextRunnerDescriptor d;
    d.model_id = std::string(kModelId);
    d.state_abi = std::string(kStateAbi);
    d.max_context = max_context_;
    auto& c = d.capabilities;
    c.incremental_prefill = true;
    c.final_token_advance_required = false;
    // MTP: several verified tokens per DecodeStep.
    c.multi_token_decode = access_->engine->has_mtp();
    // Several MTP sessions decode one token each in one pass (DecodeBatch).
    c.batched_multi_token_decode = c.multi_token_decode;
    c.batched_multi_token_decode_max_width =
        static_cast<std::size_t>(Engine::kMaxDecodeBatch);
    // The streamed pieces are the text (PieceOf()), Decode() included.
    c.incremental_text_is_exact = true;
    c.prefix_reuse = true;
    // Checkpoints inside a pass are captured in place (PrefillThrough), so
    // prompt passes keep Engine::kPassRows rows.
    c.in_pass_checkpoint = true;
    c.max_in_pass_checkpoints =
        static_cast<std::size_t>(Engine::kMaxPassCheckpoints);
    c.prefill_alignment = 1;
    // Model card (and the GGUF's general.sampling.*): temperature 1, top-p 1,
    // min-p 0.005, no top-k, whatever the reasoning effort.
    sampling::TextSamplingValues v;
    v.temperature = 1.0F;
    v.top_k = 0;
    v.top_p = 1.0F;
    v.min_p = 0.005F;
    d.sampling_defaults = sampling::TextSamplingDefaults{v, v, v};
    // One engine pass (Engine::kPassRows rows), split by blocks so another
    // session's decode step can run between groups (serial: one session a
    // step).
    d.scheduling = g::TextSchedulingProfile{
        .pass_tokens = static_cast<std::size_t>(Engine::kPassRows),
        .max_layer_groups = kMaxLayerGroups,
        .max_yield_decode_width = 1};
    return d;
  }
  [[nodiscard]] g::TextRunnerResourceClaim ResourceClaim() const override {
    const Engine& e = engine();
    g::TextRunnerResourceClaim c;
    c.resident_weights_bytes = e.weight_bytes();
    // Per session: its K/V/indexer rows (demand-mapped over max_context),
    // recurrent state, conv histories and logits. Scratch is the engine's.
    c.per_request_state_bytes = e.session_bytes();
    c.temporary_scratch_bytes = 0;
    if (const auto memory = gufo::hip::QueryAdmissionMemory())
      c.state_capacity_bytes = memory->free_bytes;
    c.retained_snapshot_capacity_bytes = g::HostSnapshotBudgetBytes();
    c.retained_snapshot_ceiling_bytes = g::HostSnapshotCeilingBytes();
    c.requires_device_runtime_lock = true;
    c.demand_mapped_state_bytes = e.demand_mapped_bytes();
    return c;
  }
  [[nodiscard]] std::vector<g::TextExecutionPlan> SupportedPlans()
      const override {
    std::vector<g::TextExecutionPlan> plans{
        {.kind = g::TextExecutionPlanKind::kSerial, .physical_width = 1}};
    // Several sessions' tokens run in one pass (AdvanceBatch, DecodeBatch).
    for (int w = 2; w <= Engine::kMaxDecodeBatch; ++w)
      plans.push_back({.kind = g::TextExecutionPlanKind::kBatched,
                       .physical_width = static_cast<std::size_t>(w)});
    return plans;
  }

  // ---- text front-end ----
  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        static_cast<std::uint32_t>(tok_->VocabSize()),
        [this](std::uint32_t id) {
          const bool stop = tok_->IsStop(id);
          return sampling::ConstraintVocabulary::Piece{
              stop ? std::string{} : PieceOf(id), stop};
        });
  }
  [[nodiscard]] std::string ToolDialectId() const override {
    return std::string(dialect::kId);
  }
  /// [THINK] and [/THINK] are single control tokens (ids 34, 35).
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {dialect::kThinkOpen, dialect::kThinkClose, {dialect::kThinkClose}};
  }
  /// The model may think again after text (the template renders assistant
  /// content as alternating [THINK] blocks and text).
  [[nodiscard]] ReasoningMarkup ReasoningDelimiters() const override {
    return {std::string(dialect::kThinkOpen), std::string(dialect::kThinkClose),
            /*repeats=*/true};
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tok_->VocabSize());
  }
  [[nodiscard]] std::vector<g::TextRunnerToken> Tokenize(
      std::string_view text) const override {
    const auto ids = tok_->Encode(text, true);
    return {ids.begin(), ids.end()};
  }
  [[nodiscard]] std::optional<std::vector<g::TextRunnerToken>>
  RenderAndTokenize(const g::ChatRequest& request) const override {
    auto prompt = PreparePrompt(request);
    if (!prompt)
      return std::nullopt;
    return std::move(prompt->tokens);
  }
  [[nodiscard]] std::optional<g::TextPreparedPrompt> PreparePrompt(
      const g::ChatRequest& request) const override {
    // The template writes <s> itself; nothing is added around it.
    const nt::Rendered rendered = ga::Render(request);
    nt::PromptTokens pt;
    std::string err;
    if (!nt::Tokenize(*tok_, rendered, &pt, &err))
      throw std::invalid_argument("NemoChonk prompt: " + err);
    g::TextPreparedPrompt p;
    p.tokens.assign(pt.ids.begin(), pt.ids.end());
    // System prompts and tools: the prefix other conversations share.
    p.shared_prefix_tokens = pt.shared_prefix_tokens;
    return p;
  }
  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const g::ChatRequest& request) const override {
    const auto p = PreparePrompt(request);
    return p ? std::optional<std::size_t>(p->tokens.size()) : std::nullopt;
  }
  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const g::ChatRequest& request) const override {
    return ga::Render(request).Text();
  }
  [[nodiscard]] g::InitialOutputState InitialOutputState(
      const g::ChatRequest&) const override {
    // The model opens with [THINK] or answers directly; no effort turns
    // thinking off.
    return g::InitialOutputState::kAuto;
  }
  [[nodiscard]] std::string Decode(
      std::span<const g::TextRunnerToken> tokens) const override {
    std::string out;
    for (const auto t : tokens)
      out += PieceOf(t);
    return out;
  }

  // ---- state ----
  [[nodiscard]] std::unique_ptr<g::ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t) const override {
    return MakeResources(ledger, std::nullopt);
  }
  [[nodiscard]] std::unique_ptr<g::ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(
      cache::ResourceLedger& ledger, std::size_t,
      std::size_t sessions) const override {
    return MakeResources(ledger, gufo::hip::PlanComponentTransfers(sessions));
  }
  [[nodiscard]] std::unique_ptr<g::TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& a = dynamic_cast<NemoChonkCacheAdapter&>(adapter);
    return std::make_unique<NemoChonkState>(a.AsSlot(slot), a);
  }
  void ReconcileComponentState(g::TextRunnerState& state,
                               std::size_t position) const override {
    // Validate set the frontier; check that it agrees with the cache.
    if (Require(state).session().position() != position)
      throw std::logic_error(
          "NemoChonk restored position does not match the cache frontier");
  }
  [[nodiscard]] bool HasDecodeFrontier(
      const g::TextRunnerState& state) const override {
    return Require(state).slot().has_logits;
  }
  [[nodiscard]] std::size_t CheckpointPosition(
      const g::TextRunnerState& state) const override {
    return Require(state).session().position();
  }

  // ---- execution ----
  /// One engine pass (at most Engine::kPassRows tokens and
  /// `max_input_tokens`) from the session's position. Logits only for the
  /// prompt's last token. Cancellation takes effect between calls, so within
  /// one pass.
  [[nodiscard]] g::TextPrefillStep Prefill(
      g::TextRunnerState& state, std::span<const g::TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    return RunPrefill(state, prompt, offset, max_input_tokens, {}, {});
  }

  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const g::TextRunnerState& state,
      std::span<const g::TextRunnerToken> prompt, std::size_t offset,
      std::size_t max_input_tokens, std::size_t boundary) const override {
    const auto& st = Require(state);
    if (offset != st.session().position() || offset >= prompt.size())
      return std::nullopt;
    const Engine& e = engine();
    if (!e.CanCaptureInPass(
            offset, PassTokens(prompt, offset, max_input_tokens), boundary))
      return std::nullopt;
    return e.PrefillCheckpointScratchBytes();
  }

  /// Prefill, capturing the `boundaries` inside the pass in place.
  [[nodiscard]] g::TextPrefillStep PrefillThrough(
      g::TextRunnerState& state, std::span<const g::TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::span<const std::size_t> boundaries,
      const InPassConsumer& consume) const override {
    if (!consume || boundaries.empty())
      throw std::logic_error("invalid NemoChonk in-pass checkpoint request");
    return RunPrefill(state, prompt, offset, max_input_tokens, boundaries,
                      consume);
  }

  [[nodiscard]] g::TextDecodeSelection SelectNext(
      g::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    auto& st = Require(state);
    if (st.pending) {
      auto sel = std::move(*st.pending);
      st.pending.reset();
      return sel;
    }
    if (st.session().position() >= max_context_)
      return {.stop = true, .piece = {}, .logprobs = {}};
    if (!st.slot().has_logits)
      throw std::runtime_error("NemoChonk token selection has no logits");
    const std::lock_guard lock(access_->mutex);
    return SelectRow(st, sampler, st.session().logits(), nullptr);
  }

  void Advance(g::TextRunnerState& state,
               g::TextRunnerToken token) const override {
    auto& st = Require(state);
    auto& session = st.session();
    const std::size_t pos = session.position();
    if (pos >= max_context_)
      throw std::runtime_error("NemoChonk context is full");
    const std::int32_t id = static_cast<std::int32_t>(token);
    st.slot().BeforeWrite(pos, pos + 1);
    st.slot().has_logits = false;
    try {
      const std::lock_guard lock(access_->mutex);
      auto& e = *access_->engine;
      e.Decode(session, std::span<const std::int32_t>(&id, 1), nullptr);
      HipCheck(hipStreamSynchronize(e.stream()), "decode");
    } catch (...) {
      st.Invalidate();
      throw;
    }
    st.slot().has_logits = true;
  }

  /// One token for each session in one engine pass (Engine::DecodeBatch);
  /// each session's logits are those Advance would leave.
  void AdvanceBatch(
      std::span<const g::TextRunnerAdvance> advances) const override {
    auto& e = *access_->engine;
    if (advances.size() < 2 ||
        advances.size() > static_cast<std::size_t>(Engine::kMaxDecodeBatch)) {
      g::TextModelRunner::AdvanceBatch(advances);
      return;
    }
    std::vector<NemoChonkState*> states;
    std::vector<Session*> sessions;
    std::vector<std::int32_t> ids;
    std::vector<std::exception_ptr*> failures;
    const auto fail = [](const g::TextRunnerAdvance& a) {
      if (a.failure == nullptr)
        throw;
      *a.failure = std::current_exception();
    };
    for (const auto& a : advances) {
      try {
        auto& st = Require(a.state.get());
        Session& session = st.session();
        const std::size_t pos = session.position();
        if (pos >= max_context_)
          throw std::runtime_error("NemoChonk context is full");
        st.slot().BeforeWrite(pos, pos + 1);
        st.slot().has_logits = false;
        states.push_back(&st);
        sessions.push_back(&session);
        ids.push_back(static_cast<std::int32_t>(a.token));
        failures.push_back(a.failure);
      } catch (...) {
        fail(a);
      }
    }
    if (sessions.empty())
      return;
    try {
      const std::lock_guard lock(access_->mutex);
      e.DecodeBatch(sessions, ids);
      HipCheck(hipStreamSynchronize(e.stream()), "batched decode");
    } catch (...) {
      for (std::size_t i = 0; i < states.size(); ++i) {
        states[i]->Invalidate();
        if (failures[i] == nullptr)
          throw;
        *failures[i] = std::current_exception();
      }
      return;
    }
    for (auto* st : states)
      st->slot().has_logits = true;
  }

  /// Several MTP sessions at once: each selects its token as SelectNext
  /// would and all advance in one pass (no drafts), so each step is that of
  /// plain decoding.
  [[nodiscard]] std::vector<g::TextDecodeStep> DecodeBatch(
      std::span<const g::TextRunnerDecode> decodes) const override {
    if (decodes.size() < 2 ||
        decodes.size() > static_cast<std::size_t>(Engine::kMaxDecodeBatch))
      return g::TextModelRunner::DecodeBatch(decodes);
    std::vector<g::TextDecodeStep> steps(decodes.size());
    std::vector<std::exception_ptr> failures(decodes.size());
    std::vector<g::TextRunnerAdvance> advances;
    std::vector<std::size_t> lanes;
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      const auto& d = decodes[i];
      if (d.max_tokens == 0)
        continue;
      try {
        auto selection = SelectNext(d.state.get(), d.sampler.get());
        steps[i].stop = selection.stop;
        if (selection.stop) {
          steps[i].terminal_logprobs = std::move(selection.logprobs);
          continue;
        }
        const auto token = selection.token;
        steps[i].selections.push_back(std::move(selection));
        advances.push_back(
            {.state = d.state, .token = token, .failure = &failures[i]});
        lanes.push_back(i);
      } catch (...) {
        steps[i].failure = std::current_exception();
      }
    }
    if (!advances.empty())
      AdvanceBatch(advances);
    const g::TextExecutionPlan plan{.kind = g::TextExecutionPlanKind::kBatched,
                                    .physical_width = advances.size()};
    for (std::size_t i : lanes) {
      if (failures[i])
        steps[i].failure = failures[i];
      steps[i].execution_plan = plan;
    }
    return steps;
  }

  /// MTP decoding: the step's first token (a pending selection, or one
  /// selected from the session's logits) drafts up to Engine::kDraftDepth
  /// tokens with the MTP head (a further draft only after one it gives at
  /// least Engine::kDraftGate), and one Verify runs them all. Each verified
  /// row's token is then selected exactly as SelectNext would select it
  /// after the tokens before it (the request's sampler, its draws in order),
  /// and a draft is kept while it equals that selection. Verification rows
  /// have the arithmetic of one-token decodes, so the tokens, draws and
  /// logprobs are those of plain decoding. The first selection not kept
  /// becomes the next step's first token.
  [[nodiscard]] g::TextDecodeStep DecodeStep(
      g::TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& e = *access_->engine;
    if (!e.has_mtp() || max_tokens < 2)
      return g::TextModelRunner::DecodeStep(state, max_tokens, sampler);
    auto& st = Require(state);
    Session& ss = st.session();
    g::TextDecodeStep step;
    sampling::SamplerState working(sampler);
    g::TextDecodeSelection anchor = SelectNext(st, working);
    if (anchor.stop) {
      step.stop = true;
      step.terminal_logprobs = std::move(anchor.logprobs);
      sampler.CopyDrawStateFrom(working);
      return step;
    }
    const auto first = static_cast<std::int32_t>(anchor.token);
    working.Accept(anchor.token);
    step.selections.push_back(std::move(anchor));
    std::size_t budget = max_tokens - 1;
    const std::size_t pos = ss.position();
    // Rows [pos, pos + 1 + drafts) must fit the context.
    const std::size_t room = max_context_ - pos - 1;
    const int depth = static_cast<int>(std::min<std::size_t>(
        {static_cast<std::size_t>(Engine::kDraftDepth), budget, room}));
    if (depth <= 0 || pos == 0 || ss.mtp_rows() + 1 != pos) {
      Advance(st, anchor_token(step));
      sampler.CopyDrawStateFrom(working);
      return step;
    }
    std::vector<std::int32_t> rows{first};
    std::int32_t amax[Engine::kMaxVerifyRows] = {};
    std::size_t keep = 1;
    const bool greedy = working.config().temperature == 0.0F;
    try {
      const std::lock_guard lock(access_->mutex);
      for (int d = 0; d < depth; ++d) {
        const auto pick = e.MtpDraftGreedy(ss, rows.back(), d);
        if (pick.token < 0 ||
            static_cast<std::size_t>(pick.token) >= tok_->VocabSize())
          break;
        rows.push_back(pick.token);
        if (pick.prob < Engine::kDraftGate)
          break;
      }
      st.slot().BeforeWrite(pos, pos + rows.size());
      st.slot().has_logits = false;
      e.Verify(ss, rows, verify_logits_);
      if (greedy)
        e.ArgmaxHost(verify_logits_, static_cast<int>(rows.size()), amax);
      const int width = static_cast<int>(rows.size()) - 1;
      for (int j = 0; j <= width; ++j) {
        const float* row =
            verify_logits_ + static_cast<std::size_t>(j) * Config::kVocab;
        g::TextDecodeSelection sel;
        if (pos + static_cast<std::size_t>(j) + 1 >= max_context_)
          sel = {.stop = true, .piece = {}, .logprobs = {}};
        else
          sel = SelectRow(st, working, row, greedy ? &amax[j] : nullptr);
        if (sel.stop) {
          step.stop = true;
          step.terminal_logprobs = std::move(sel.logprobs);
          break;
        }
        if (j < width && budget > 0 &&
            sel.token == static_cast<g::TextRunnerToken>(rows[j + 1])) {
          working.Accept(sel.token);
          step.selections.push_back(std::move(sel));
          --budget;
          ++keep;
          continue;
        }
        st.pending = std::move(sel);
        break;
      }
      e.Accept(ss, static_cast<int>(keep));
      // The frontier's logits (SelectNext's, the cache's).
      HipCheck(hipMemcpyAsync(
                   ss.logits(),
                   verify_logits_ + (keep - 1) * std::size_t{Config::kVocab},
                   std::size_t{Config::kVocab} * sizeof(float),
                   hipMemcpyDeviceToDevice, e.stream()),
               "frontier logits");
      HipCheck(hipStreamSynchronize(e.stream()), "decode");
      st.slot().has_logits = true;
    } catch (...) {
      st.pending.reset();
      st.Invalidate();
      throw;
    }
    sampler.CopyDrawStateFrom(working);
    step.draft_rounds = 1;
    step.draft_tokens = rows.size() - 1;
    step.draft_accepted_tokens = keep - 1;
    return step;
  }

private:
  [[nodiscard]] const Engine& engine() const { return *access_->engine; }

  /// The tokens one engine pass from `offset` runs (at most
  /// Engine::kPassRows and `max_input_tokens`).
  [[nodiscard]] static std::size_t PassTokens(
      std::span<const g::TextRunnerToken> prompt, std::size_t offset,
      std::size_t max_input_tokens) {
    return std::min<std::size_t>({prompt.size() - offset,
                                  std::max<std::size_t>(max_input_tokens, 1),
                                  static_cast<std::size_t>(Engine::kPassRows)});
  }

  /// One engine pass from the session's position. Logits only for the
  /// prompt's last token. With `boundaries`, captures them in place
  /// (PrefillThrough). Cancellation takes effect between calls, so within
  /// one pass.
  [[nodiscard]] g::TextPrefillStep RunPrefill(
      g::TextRunnerState& state, std::span<const g::TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::span<const std::size_t> boundaries,
      const InPassConsumer& consume) const {
    auto& st = Require(state);
    auto& session = st.session();
    if (offset != session.position())
      throw std::logic_error(
          "NemoChonk prefill offset does not match the session position");
    if (offset >= prompt.size())
      throw std::logic_error("NemoChonk prefill has no input");
    const std::size_t n = PassTokens(prompt, offset, max_input_tokens);
    if (offset + n > max_context_)
      throw std::runtime_error("NemoChonk prompt exceeds the context");
    const auto& e0 = engine();
    for (std::size_t i = 0; i < boundaries.size(); ++i)
      if (boundaries.size() >
              static_cast<std::size_t>(Engine::kMaxPassCheckpoints) ||
          (i > 0 && boundaries[i] <= boundaries[i - 1]) ||
          !e0.CanCaptureInPass(offset, n, boundaries[i]))
        throw std::logic_error("invalid NemoChonk in-pass checkpoint boundary");
    const bool last = offset + n == prompt.size();
    st.pending.reset();
    const std::vector<std::int32_t> ids(prompt.begin() + offset,
                                        prompt.begin() + offset + n);
    st.slot().BeforeWrite(offset, offset + n);
    st.slot().has_logits = false;
    std::unique_lock lock(access_->mutex);
    // Layered prefill: the host's decode round runs between block groups
    // without the engine lock (the engine waits for its pass before
    // yielding, and decode uses its own scratch).
    const PrefillYield yield{static_cast<int>(st.prefill_yield_groups()), [&] {
                               lock.unlock();
                               try {
                                 st.YieldPrefill();
                               } catch (...) {
                                 lock.lock();
                                 throw;
                               }
                               lock.lock();
                             }};
    const PrefillYield* y = yield.groups >= 2 ? &yield : nullptr;
    try {
      if (boundaries.empty())
        access_->engine->Prefill(session, ids, last, y);
      else
        // The captures read the slot (not the engine) under the engine
        // lock, as after a pass.
        st.adapter().PrefillThrough(st.slot(), ids, last, boundaries, consume,
                                    y);
    } catch (...) {
      if (lock.owns_lock())
        lock.unlock();
      st.Invalidate();
      throw;
    }
    st.slot().has_logits = last;
    return {.consumed_tokens = n, .decode_ready = last};
  }

  static g::TextRunnerToken anchor_token(const g::TextDecodeStep& step) {
    return step.selections.front().token;
  }

  /// SelectNext's selection from a device logits row (the engine lock
  /// held). `argmax`: the row's argmax when already known (greedy).
  [[nodiscard]] g::TextDecodeSelection SelectRow(
      NemoChonkState& st, sampling::SamplerState& sampler, const float* logits,
      const std::int32_t* argmax) const {
    auto& e = *access_->engine;
    // Greedy without logprobs: the device argmax, when the sampler (grammar,
    // penalties, a forced budget end) accepts it.
    if (sampler.config().temperature == 0.0F && !sampler.config().logprobs) {
      std::int32_t id = argmax != nullptr ? *argmax : -1;
      if (argmax == nullptr) {
        e.Argmax(logits, 1, argmax_dev_);
        HipCheck(hipMemcpyAsync(&id, argmax_dev_, sizeof id,
                                hipMemcpyDeviceToHost, e.stream()),
                 "argmax copy");
        HipCheck(hipStreamSynchronize(e.stream()), "argmax");
      }
      float value = 0.0F;
      if (id >= 0 && static_cast<std::uint32_t>(id) < Config::kVocab) {
        HipCheck(hipMemcpyAsync(&value, logits + id, sizeof value,
                                hipMemcpyDeviceToHost, e.stream()),
                 "argmax logit");
        HipCheck(hipStreamSynchronize(e.stream()), "argmax logit");
      }
      if (id >= 0 && static_cast<std::size_t>(id) < tok_->VocabSize() &&
          std::isfinite(value) &&
          sampler.CanSelectArgmax(static_cast<sampling::TokenId>(id)))
        return Selection(st, static_cast<g::TextRunnerToken>(id), {});
    }
    const auto host = HostLogits(st, logits);
    const auto token = static_cast<g::TextRunnerToken>(sampler.Sample(host));
    return Selection(
        st, token,
        sampling::CollectLogprobs(host, token, sampler.config().logprobs));
  }

  /// A token's streamed text: its bytes, with the tool-call controls spelled
  /// as the dialect's markers.
  [[nodiscard]] std::string PieceOf(g::TextRunnerToken t) const {
    const auto bytes = tok_->TokenBytes(t);
    if (!bytes.empty() && bytes.front() == '[')
      return std::string(dialect::StreamSpelling(bytes));
    return std::string(bytes);
  }

  [[nodiscard]] g::TextDecodeSelection Selection(
      NemoChonkState& st, g::TextRunnerToken token,
      std::optional<sampling::TokenLogprobs> logprobs) const {
    const bool stop = st.stop_at_eos() && tok_->IsStop(token);
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : PieceOf(token),
            .logprobs = std::move(logprobs)};
  }

  /// A device logits row to the host (the engine lock held).
  [[nodiscard]] std::span<const float> HostLogits(NemoChonkState& st,
                                                  const float* logits) const {
    st.host_logits.resize(Config::kVocab);
    auto& e = *access_->engine;
    HipCheck(hipMemcpyAsync(st.host_logits.data(), logits,
                            st.host_logits.size() * sizeof(float),
                            hipMemcpyDeviceToHost, e.stream()),
             "logits copy");
    HipCheck(hipStreamSynchronize(e.stream()), "logits copy");
    // Ids past the tokenizer's vocabulary (padding rows) are never sampled.
    return std::span<const float>(st.host_logits)
        .first(std::min<std::size_t>(st.host_logits.size(), tok_->VocabSize()));
  }

  [[nodiscard]] std::unique_ptr<g::ComponentCacheResources> MakeResources(
      cache::ResourceLedger& ledger,
      std::optional<gufo::hip::ComponentTransferPlan> transfers) const {
    gufo::hip::ComponentCacheHooks hooks;
    hooks.host_ceiling = [] { return g::HostSnapshotCeilingBytes(); };
    hooks.warn = [](std::string_view m) {
      std::fprintf(stderr, "[nemochonk cache] %.*s\n", int(m.size()), m.data());
    };
    hooks.info = [](std::string_view m) {
      std::fprintf(stderr, "[nemochonk cache] %.*s\n", int(m.size()), m.data());
    };
    if (transfers) {
      hooks.transfer_streams = transfers->native_streams;
      hooks.transfer_leases = transfers->leases;
    }
    return gufo::hip::CreateHipComponentCacheResources(
        std::make_unique<NemoChonkCacheAdapter>(access_, identity_, durable_),
        ledger, std::move(hooks));
  }

  std::shared_ptr<EngineAccess> access_;
  std::unique_ptr<nt::Tokenizer> tok_;
  std::uint32_t max_context_;
  cache::Identity identity_;
  bool durable_;
  std::int32_t* argmax_dev_{nullptr};
  float* verify_logits_{nullptr};  // [kMaxVerifyRows][vocab] (MTP)
};

/// Canonical compatibility identity: everything that changes what a restored
/// checkpoint means (layout after Gufo's in-tree continuation identities).
/// With an artifact fingerprint it is stable across processes; otherwise it
/// names this process's engine, so a RAM-only cache never crosses loads.
cache::Identity BuildIdentity(const g::TextRunnerOptions& options,
                              const core::GgufReader& reader,
                              const Engine& engine,
                              const std::string& fingerprint,
                              std::string* error) {
  nt::TokenizerData tokenizer;
  std::string why;
  if (!nt::ReadTokenizerData(reader, &tokenizer, &why)) {
    if (error)
      *error = "nemochonk: tokenizer metadata: " + why;
    return {};
  }
  crypto::Sha256Hasher hasher;
  const auto feed = [&](std::string_view text) {
    const std::uint64_t n = text.size();
    hasher.Update({reinterpret_cast<const std::uint8_t*>(&n), sizeof n});
    hasher.Update(
        {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
  };
  feed(tokenizer.model);
  feed(tokenizer.pre);
  for (const auto& t : tokenizer.tokens)
    feed(t);
  for (const auto t : tokenizer.token_types)
    feed(std::to_string(t));
  for (const auto& m : tokenizer.merges)
    feed(m);
  feed(tokenizer.chat_template);
  const StateLayout layout(engine.config(), engine.has_mtp());
  // The MTP head's rows are cached state: name the sidecar like the trunk.
  std::string speculative = "none";
  if (const auto* mtp = engine.mtp_reader()) {
    std::string mtp_id = options.disk_cache.draft_model_artifact_fingerprint;
    if (mtp_id.empty() && !fingerprint.empty())
      mtp_id = core::GgufIdentityHex(*mtp);
    speculative =
        mtp_id.empty()
            ? "mtp:process:" + options.speculative.draft_model_path
            : "mtp:" + std::string(core::kGgufIdentityScheme) + ':' + mtp_id;
  }
  std::ostringstream id;
  id << "schema=nemochonk-component-cache-v1\n";
  if (!fingerprint.empty())
    id << "artifact_id=" << core::kGgufIdentityScheme << ':' << fingerprint
       << '\n';
  else
    id << "artifact_id=process:" << options.model_path << ':'
       << static_cast<const void*>(&engine) << '\n';
  id << "tokenizer_template_sha256=" << hasher.FinishHex() << '\n'
     << "template_impl=nemochonk-cpp-renderer-v1\n"
     << "state_abi=" << kStateAbi << '\n'
     << "layout_version=" << kStateLayoutVersion << '\n'
     << "kv_dtype=f16\nindexer_dtype=f16\ngdp_state_dtype=f32\n"
     << "conv_dtype=f32\nlogits_dtype=f32\nlogits_vocab=" << Config::kVocab
     << '\n'
     << "blocks=" << engine.config().blocks.size()
     << " mqa:" << layout.mqa_blocks() << " gdp:" << layout.gdp_blocks()
     << " chunk_rows:" << kRowsPerChunk << '\n'
     << "max_context=" << engine.max_context() << '\n'
     << "pass_rows=" << Engine::kPassRows << '\n'
     << "speculative=" << speculative << "\nadapters=none\n";
  const auto text = id.str();
  return {text.begin(), text.end()};
}

std::uint32_t NativeContext(const core::GgufReader& reader) {
  const auto arch =
      reader.GetMetadataString("general.architecture").value_or("nemochonk");
  return reader.GetMetadataUint32(std::string(arch) + ".context_length")
      .value_or(1048576);
}

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateNemoChonkTextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  try {
    const auto backend = options.speculative.backend;
    if (backend != ext::TextSpeculativeBackend::kDisabled &&
        backend != ext::TextSpeculativeBackend::kMtp) {
      if (error)
        *error = "nemochonk: the speculative backend is mtp";
      return nullptr;
    }
    std::string mtp_path;
    if (backend == ext::TextSpeculativeBackend::kMtp) {
      mtp_path = options.speculative.draft_model_path;
      if (mtp_path.empty()) {
        if (error)
          *error = "nemochonk: MTP needs the sidecar GGUF (--mtp-model)";
        return nullptr;
      }
    }
    std::string why;
    // The context: the command line's, else the model's (1,048,576).
    std::uint32_t max_context = options.max_context;
    if (max_context == 0) {
      if (options.reader) {
        max_context = NativeContext(*options.reader);
      } else {
        core::GgufOpenOptions open;
        open.allow_unsized_tensors = true;
        const auto reader =
            core::GgufReader::OpenFile(options.model_path, &why, open);
        if (!reader) {
          if (error)
            *error =
                "nemochonk: cannot open " + options.model_path + ": " + why;
          return nullptr;
        }
        max_context = NativeContext(*reader);
      }
    }
    auto access = std::make_shared<EngineAccess>();
    access->engine =
        Engine::Load(options.model_path, max_context, &why, mtp_path);
    if (!access->engine) {
      if (error)
        *error = "nemochonk: " + why;
      return nullptr;
    }
    const core::GgufReader& reader = access->engine->reader();
    auto tok = nt::Tokenizer::CreateFromGguf(reader, &why);
    if (!tok) {
      if (error)
        *error = "nemochonk: tokenizer: " + why;
      return nullptr;
    }
    // A disk cache needs an identity that outlives the process: the hash of
    // the whole artifact (Gufo caches it by inode/size/mtime).
    std::string fingerprint = options.disk_cache.model_artifact_fingerprint;
    if (!options.disk_cache.directory.empty() && fingerprint.empty())
      fingerprint = core::GgufIdentityHex(reader);
    auto identity =
        BuildIdentity(options, reader, *access->engine, fingerprint, &why);
    if (identity.empty()) {
      if (error)
        *error = why;
      return nullptr;
    }
    return std::make_shared<NemoChonkRunner>(std::move(access), std::move(tok),
                                             max_context, std::move(identity),
                                             !fingerprint.empty());
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("nemochonk: ") + e.what();
    return nullptr;
  }
}

}  // namespace gufo::models::nemochonk
