// Loom model packages as Gufo text models.
//
// A fetched Loom package (model.json, its compiled programs and parameters)
// runs through Gufo's ordinary step contract, TextModelRunner. Gufo's server,
// scheduler, component cache, sampler policy and parsers stay in charge; Loom
// supplies the model's kernels, chat program, tokenizer, output parser and
// drafter through libloom_text_embed:
//
// - Each Gufo session slot is one resident Loom row. Gufo decides which
//   sessions step together; one decode batch is one packed Loom epoch, and a
//   package with a drafter decodes several verified tokens per step.
// - Gufo's component cache keeps Loom row checkpoints: a capture pins the
//   row's exact state on device (pages shared copy-on-write), a restore puts
//   it into any row, and evicting the cache entry releases it.
// - Output is read with the package's own chat program, as loom-serve reads
//   it, and streamed to Gufo in one canonical markup: reasoning inside
//   <think>...</think>, answers as text, tool calls as <tool_call> JSON
//   blocks. Gufo's parsers then serve every endpoint for every architecture.
//   Calls in a syntax Gufo reads itself (Qwen XML, Hermes, and the formats
//   loom_tool_scan.hpp registers) stream raw, in the model's own spelling.
//
// Sampling runs on device with the package's sampler (temperature, top-k,
// top-p, seed). Gufo's grammar constraints, logprobs, min-p and penalties need
// the logit row, which a package that declares "llm.logits" returns when it is
// loaded with the capability (always, when it declares it): a request that
// needs them is marked "logits": true for the package, every selection of its
// row leaves the full row, and the token is chosen here with Gufo's
// SamplerState and fed back through the epoch (decode_batch_tokens). Every
// other request, and every package without the capability, keeps the device
// path unchanged.

#include <gufo/ext/prompt_lookup.hpp>

#include "loom_cache.hpp"
#include "loom_chat.hpp"
#include "loom_dialect.hpp"
#include "loom_source.hpp"
#include "loom_tool_scan.hpp"

namespace gufo::loom {
namespace {

// ---------------------------------------------------------------- state ---

class LoomState final : public ext::TextRunnerState {
public:
  LoomState(LoomSlot& slot, loom_text_embed_decoder_t* decoder)
      : slot(&slot), decoder(decoder) {}
  ~LoomState() override { loom_text_embed_decoder_free(decoder); }
  void Invalidate() noexcept override {
    slot->position = 0;
    slot->deferred = -1;
    slot->stale = true;
    ResetHost();
  }
  [[nodiscard]] std::uint32_t row() const { return slot->row(); }
  [[nodiscard]] std::size_t position() const { return slot->position; }

  LoomSlot* slot;
  // Per request: output reader, streaming detokenizer, the bound sampling,
  // the selection whose piece was produced, and whether anything was.
  std::shared_ptr<const LoomPromptContext> context;
  loom_text_embed_decoder_t* decoder;
  std::string bound;
  std::optional<std::pair<std::size_t, std::int32_t>> piece_key;
  std::string piece;
  std::size_t generated{0};
  bool produced{false};
  bool unconstrained{false};
  bool flushed{false};
  // A drafted step consumed one of the package's extra stop tokens: the
  // response has ended with this token, though the row went on.
  std::optional<TextRunnerToken> ended;
  // Whether the streamed output is inside reasoning, and its token count.
  bool reasoning{false};
  std::size_t reasoning_tokens{0};
  bool budget_closed{false};
  // Whether any canonical output text was streamed yet.
  bool emitted{false};
  // Copy drafts (prompt lookup): the request's committed tokens and the
  // pending selection after them, and the index over them. Off for the rest
  // of the request once the history no longer matches the row.
  std::vector<std::int32_t> history;
  speculative::PromptLookup<std::int32_t> lookup;
  bool history_ok{false};
  // The response wrote a native call marker: from it on, its raw text goes
  // to Gufo's parser instead of the package's output reader.
  bool raw_calls{false};
  MistralRespell respell;
  // Whether the raw output is inside the model's reasoning markers.
  bool raw_reasoning{false};

  // Host sampling (the logits capability). `flag` is what the row's bound
  // sampling asks of the package's next epoch; `sticky` keeps it on once a
  // constraint restricts; `hosted` says the request samples on the host when
  // it needs to.
  bool flag{false};
  bool sticky{false};
  bool hosted{false};
  bool hosted_known{false};
  // The next selection when the host already chose it (from the row's
  // logits, right after the epoch that produced them).
  struct HostNext {
    TextRunnerToken token{0};
    bool stop{false};
    std::uint64_t rng{0};
    std::optional<sampling::TokenLogprobs> logprobs;
  };
  std::optional<HostNext> next;
  // SelectNext's sampler, for the Advance that follows it.
  std::unique_ptr<sampling::SamplerState> snapshot;
  std::vector<float> logits;
  // The last raw bytes the request wrote: a lazy tool grammar restricts only
  // once the call marker is in it.
  std::string tail;

  void ResetHost() {
    flag = sticky = hosted = hosted_known = false;
    tail.clear();
    next.reset();
    snapshot.reset();
  }
};

LoomState& Require(ext::TextRunnerState& state) {
  auto* loom = dynamic_cast<LoomState*>(&state);
  if (loom == nullptr)
    throw std::invalid_argument("state does not belong to the Loom runner");
  return *loom;
}

// Whether copy drafts pay depends on the package: verifying copied spans
// beats a DFlash drafter's proposals, while next to Qwen4's MTP drafter an
// epoch holding a copied span runs slower for every row in it. The gate
// compares drafted epochs in which some row could copy, by output tokens per
// millisecond at each batch width, in alternating runs: copying (kFirstCopyRun
// epochs until both rates are known, then kCopyRun) and drafting alone
// (kPlainRun). The first epoch of a run is not measured: after copied tokens
// the drafter first catches up. Where copying measures slower, its run ends
// and the drafting run grows by kFirst epochs, doubling to kMax while copies
// keep losing. Copies are verified either way, so this changes only speed.
class CopyGate {
public:
  // Called once per drafted epoch that has copies to offer: whether to copy.
  [[nodiscard]] bool Allow(std::size_t width) {
    auto& w = At(width);
    if (w.left == 0) {
      w.copying = !w.copying;
      w.left = !w.copying  ? kPlainRun + w.penalty
               : w.Known() ? kCopyRun
                           : kFirstCopyRun;
      w.settling = true;
    }
    --w.left;
    return w.copying;
  }
  void Observe(std::size_t width, bool copied, double tokens, double ms) {
    auto& w = At(width);
    if (w.settling || ms <= 0.0) {
      w.settling = false;
      return;
    }
    auto& bucket = copied ? w.copy : w.plain;
    const double rate = tokens / ms;
    bucket.rate = bucket.n ? bucket.rate + kAlpha * (rate - bucket.rate) : rate;
    ++bucket.n;
    if (!copied || !w.Known())
      return;
    if (w.copy.rate < kMargin * w.plain.rate) {
      w.penalty = std::clamp<std::size_t>(w.penalty ? 2 * w.penalty : kFirst,
                                          kFirst, kMax);
      w.left = 0;  // the drafting run starts with the next epoch
    } else {
      w.penalty = 0;
    }
  }

  static constexpr std::size_t kFirstCopyRun = 24;
  static constexpr std::size_t kCopyRun = 56;
  static constexpr std::size_t kPlainRun = 8;
  static constexpr std::size_t kMinSamples = 4;
  static constexpr std::size_t kFirst = 16;
  static constexpr std::size_t kMax = 512;
  static constexpr double kMargin = 0.98;
  static constexpr double kAlpha = 0.1;

private:
  struct Bucket {
    double rate{0.0};
    std::size_t n{0};
  };
  struct Width {
    Bucket copy, plain;
    bool copying{false}, settling{false};
    std::size_t left{0}, penalty{0};
    [[nodiscard]] bool Known() const {
      return copy.n >= kMinSamples && plain.n >= kMinSamples;
    }
  };
  Width& At(std::size_t width) {
    if (widths_.size() <= width)
      widths_.resize(width + 1);
    return widths_[width];
  }
  std::vector<Width> widths_;
};

// ------------------------------------------------------------ dialects ---

// Package call formats Gufo's host parses through a dialect registered here
// (loom_register), by call_format: their calls stream as the model writes
// them. The marker opening a call is the syntax's own. Where that opener also
// starts other output (every Inkling 2 message starts with
// <|message_model|>), `trigger` is the later part of the call header that
// only a call writes; the raw text still starts at the call's opener.
struct ScannedFormat {
  std::string_view call_format;
  std::string_view id;
  std::string_view trigger;
};
inline constexpr std::array<ScannedFormat, 4> kScannedFormats{{
    {"gemma4", "loom-gemma4", ""},
    {"inkling2", "loom-inkling2", "<|content_invoke_tool_json|>"},
    {"mistral", "loom-mistral", ""},
    {"glm", "loom-glm", ""},
}};

const ScannedFormat* FindScannedFormat(std::string_view call_format) {
  for (const auto& format : kScannedFormats)
    if (format.call_format == call_format)
      return &format;
  return nullptr;
}

// The syntax of a scanned format; its spelling does not depend on the rest
// of the package's chat configuration.
const Syntax& ScannedSyntax(std::size_t index) {
  static const auto syntaxes = [] {
    std::vector<Syntax> all;
    for (const auto& format : kScannedFormats) {
      if (format.call_format == kMistralFormat) {
        all.push_back(MistralStreamSyntax());
        continue;
      }
      json::Value chat = json::Value::object();
      chat["call_format"] = std::string(format.call_format);
      all.push_back(*NativeDialectOf(chat).tools);
    }
    return all;
  }();
  return syntaxes.at(index);
}

template<std::size_t Index>
void ScanFormat(std::string_view text,
                std::span<const std::string_view> markers,
                std::vector<ext::ScannedToolCall>* calls,
                std::vector<std::pair<std::size_t, std::size_t>>* spans,
                bool partial) {
  ScanCalls(ScannedSyntax(Index), text, markers, calls, spans, partial);
}

template<std::size_t... Index>
void RegisterScannedFormats(std::index_sequence<Index...>) {
  (ext::RegisterToolDialect({
       .markers = {std::string_view(ScannedSyntax(Index).open)},
       .scan_tool_calls = &ScanFormat<Index>,
       .id = std::string(kScannedFormats[Index].id),
       .syntax = ScannedSyntax(Index),
   }),
   ...);
}

// --------------------------------------------------------------- runner ---

class LoomRunner final : public ext::TextModelRunner {
public:
  LoomRunner(std::shared_ptr<LoomModel> model, std::uint32_t max_context,
             bool disk_cache, std::size_t ram_cache_bytes)
      : model_(std::move(model)),
        max_context_(
            max_context == 0
                ? model_->info().context_capacity
                : std::min(max_context, model_->info().context_capacity)),
        rows_(std::max<std::uint32_t>(model_->info().rows, 1)),
        width_(std::max<std::uint32_t>(
            1,
            std::min<std::uint32_t>(model_->info().max_epoch_spans, rows_))) {
    ram_cache_bytes_ = ram_cache_bytes;
    if (disk_cache) {
      // A disk tier persists what the RAM tier holds, so entries become
      // portable checkpoint images instead of named device checkpoints.
      loom_text_embed_image_layout_t layout{};
      loom_text_embed_image_layout(model_->embed(), &layout);
      const auto rows =
          ImageLayout::RowsPerPage(layout.page_bytes, layout.block_size);
      if (layout.supported && layout.page_bytes > 0 && rows)
        images_ = ImageLayout{.block_size = layout.block_size,
                              .fixed_bytes = layout.fixed_bytes,
                              .page_bytes = layout.page_bytes,
                              .rows_per_page = *rows};
      else
        std::fprintf(stderr,
                     "loom: this preset's state cannot be saved as images; "
                     "the prompt cache stays in device memory\n");
    }
    if (model_->chat_config()) {
      // Calls in a syntax Gufo parses itself stream as the model writes them
      // (argument deltas), instead of after the response as the package's
      // reader returns them.
      const auto& chat = *model_->chat_config();
      const auto format = chat.member_str("call_format");
      const auto* scanned = FindScannedFormat(format);
      if (format == "qwen_xml" || format == "hermes" || scanned) {
        qwen_calls_ = format == "qwen_xml";
        raw_calls_ = chat.member_str("call_marker", "<tool_call>");
        think_open_ = Trimmed(chat.member_str("think_open"));
        think_end_ = Trimmed(chat.member_str("think_end"));
      }
      if (scanned) {
        const auto index =
            static_cast<std::size_t>(scanned - kScannedFormats.data());
        dialect_id_ = std::string(scanned->id);
        scanned_syntax_ = ScannedSyntax(index);
        // The host finds calls by the syntax's opener: the raw text Gufo
        // hands it starts there.
        raw_calls_ = scanned_syntax_->open;
        raw_trigger_ = std::string(scanned->trigger);
        respell_mistral_ = format == kMistralFormat;
        if (respell_mistral_)
          raw_calls_ = kMistralCalls;
      }
    }
    close_tokens_ = DiscoverReasoningClose();
    can_close_ = !close_tokens_.empty();
    const char* source = close_tokens_.empty() ? "probe" : "template";
    if (close_tokens_.empty())
      ProbeReasoningClose();
    std::lock_guard lock(model_->mutex());
    // Every session's KV comes from one pool that Loom pages itself, sized
    // for each session's full context (LoomModel).
    loom_text_embed_memory(model_->embed(), &memory_);
    const auto gib = [](std::uint64_t bytes) {
      return static_cast<double>(bytes) / static_cast<double>(1ull << 30);
    };
    std::fprintf(
        stderr,
        "loom: device memory %.1f GiB, KV pool %.1f GiB of it%s (%llu tokens "
        "shared by %u sessions)\n",
        gib(WeightsBytes() + KvBytes()), gib(KvBytes()),
        images_ ? " as sessions fill it" : "",
        static_cast<unsigned long long>(memory_.state_tokens), rows_);
    std::fprintf(stderr, "loom: reasoning close %s (%s)\n",
                 close_tokens_.empty()
                     ? "unknown; reasoning budgets are not enforced"
                     : ("'" + DecodeTokens(close_tokens_) + "'").c_str(),
                 source);
    if (model_->logits().enabled) {
      // Host sampling applies Gufo's grammars to the model's own tokens, so
      // they must be written in the dialect the model speaks, which the
      // package's llm_config.json names. Without it, tool grammars stay off.
      if (model_->chat_config()) {
        native_ = NativeDialectOf(*model_->chat_config());
        reasoning_ok_ = true;
      } else {
        reasoning_ok_ = close_tokens_.empty() ||
                        Trimmed(DecodeTokens(close_tokens_)) == "</think>";
      }
      std::fprintf(stderr,
                   "loom: logits on (%u floats per row); native tool calls: "
                   "%s%s; reasoning markers: %s\n",
                   model_->logits().width,
                   native_.tools ? "grammar available" : "no grammar",
                   native_.known ? (" (" + native_.call_format + ")").c_str()
                                 : " (undeclared)",
                   !reasoning_ok_ ? "differ: grammars stay off"
                   : native_.reasoning_open.empty()
                       ? "none"
                       : ("'" + native_.reasoning_open + "' ... '" +
                          native_.reasoning_close + "'")
                             .c_str());
    }
  }

  // The dialect Gufo parses calls with: the package's own for Qwen XML, else
  // the JSON markup that raw Hermes calls and ToolMarkup both write.
  [[nodiscard]] sampling::JsonConstraint::ToolFormat ToolFormat()
      const override {
    return qwen_calls_ ? sampling::JsonConstraint::ToolFormat::kQwen
                       : sampling::JsonConstraint::ToolFormat::kJson;
  }

  // The registered dialect of a scanned format (kScannedFormats), else the
  // built-in one ToolFormat names.
  [[nodiscard]] std::string ToolDialectId() const override {
    return dialect_id_.empty() ? ext::TextModelRunner::ToolDialectId()
                               : dialect_id_;
  }

  // Where the grammar is released (Unconstrain), arguments may not fit their
  // declared types; the calls still reach the client.
  [[nodiscard]] bool EnforcesToolArguments(
      const ext::ChatRequest& request) const override {
    // A grammar admits any JSON under a schema it cannot compile, such as
    // `oneOf`. GLM's tags carry no type for the parser to go by, and its calls
    // always reached the client whatever they held.
    return CanConstrain(request) &&
           !(scanned_syntax_ && scanned_syntax_->tagged);
  }

  // The grammar's view of the model's own tokens (see loom_dialect.hpp):
  // only for a logits load, which is the only one with grammars.
  [[nodiscard]] std::optional<sampling::JsonConstraint::ToolSyntax>
  ToolGrammarSyntax(const ext::ChatRequest&) const override {
    return model_->logits().enabled ? native_.tools : std::nullopt;
  }

  [[nodiscard]] std::optional<ReasoningMarkup> ReasoningGrammarMarkers(
      const ext::ChatRequest& request) const override {
    if (!model_->logits().enabled || !native_.known)
      return std::nullopt;
    if (native_.reasoning_open.empty())
      return ReasoningMarkup{"", "</think>"};  // no reasoning phase
    std::string close = native_.reasoning_close + native_.after_reasoning;
    if (request.response_format)
      close += native_.answer_channel;
    return ReasoningMarkup{native_.reasoning_open, close};
  }

  [[nodiscard]] ext::TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->info().model_id,
        .state_abi = "loom-text-2",
        .max_context = max_context_,
        .capabilities =
            {
                .supports_vision = model_->info().max_images > 0,
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                // Every decode step goes through DecodeBatch, which sees the
                // next selection before publishing (end of output).
                .multi_token_decode = true,
                .batched_multi_token_decode = width_ > 1,
                .batched_multi_token_decode_max_width = width_,
                .prefix_reuse = true,
            },
        .sampling_defaults = model_->sampling_defaults(),
        .scheduling =
            {
                .pass_tokens =
                    std::max<std::size_t>(model_->info().prefill_capacity, 1),
                .max_layer_groups = 1,
                .max_yield_decode_width = 1,
                .shared_pass_tokens = kSharedPassTokens,
            },
        .draft_limit = model_->draft_depth(),
    };
  }

  [[nodiscard]] ext::TextRunnerResourceClaim ResourceClaim() const override {
    // From what Loom committed (loom_text_embed_memory): the pool holds every
    // session's full context, so each claims its share of the KV; the host
    // cache holds only checkpoint names and its own metadata, or the images.
    return {
        .resident_weights_bytes = WeightsBytes(),
        .per_request_state_bytes = KvBytes() / rows_,
        .temporary_scratch_bytes = 0,
        // Image blocks fill ImageCacheBytes; the cache's own metadata,
        // restore bookkeeping and staging take the rest.
        .retained_snapshot_capacity_bytes =
            images_ ? ImageCacheBytes() + MetadataBytes() * 8 : MetadataBytes(),
        .retained_snapshot_ceiling_bytes =
            images_ ? ImageCacheBytes() + MetadataBytes() * 8
                    : MetadataBytes()};
  }

  // The host cache's metadata: its fixed share, and the token history each
  // retained checkpoint keeps (Gufo charges about four bytes per token), so
  // long contexts in every session do not exhaust it.
  [[nodiscard]] std::size_t MetadataBytes() const {
    return kHostCacheBytes + kCheckpoints * std::size_t{max_context_} * 8;
  }

  [[nodiscard]] std::vector<ext::TextExecutionPlan> SupportedPlans()
      const override {
    std::vector<ext::TextExecutionPlan> plans{
        {.kind = ext::TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= width_; ++width)
      plans.push_back({.kind = ext::TextExecutionPlanKind::kBatched,
                       .physical_width = width});
    return plans;
  }

  // Whether tool requests get a grammar in this package's own call syntax
  // (logits load only).
  [[nodiscard]] bool NativeToolGrammar() const {
    return native_.tools.has_value();
  }

  // The package's stop token or one of its extra ones (LoomModel::ExtraStop).
  [[nodiscard]] bool IsStopToken(std::uint32_t id) const {
    const auto token = static_cast<std::int32_t>(id);
    return loom_text_embed_is_stop_token(model_->embed(), token) != 0 ||
           model_->ExtraStop(token);
  }

  // Whether the request leaves the model reasoning: an "always" package does
  // whatever it says, and a "toggle" one has its own default.
  [[nodiscard]] bool Reasons(const ext::ChatRequest& request) const {
    const auto& chat = model_->chat_config();
    const auto thinking =
        chat ? chat->member_str("thinking", "never") : std::string("never");
    if (thinking == "never")
      return false;
    const auto* on = chat->find("thinking_default");
    return thinking == "always" || request.reasoning.enabled.value_or(
                                       !on || !on->is_bool() || on->as_bool());
  }

  // What the request asks for and this load cannot enforce: grammars, log
  // probabilities and penalties need the logits the package does not return,
  // a tool grammar also a call syntax Gufo knows.
  [[nodiscard]] std::string UnsupportedReason(
      const ext::ChatRequest& request,
      const sampling::SamplingConfig& sampling) const override {
    const bool logits = model_->logits().enabled;
    const char* const why =
        !logits ? "this Loom package returns no logits"
        : reasoning_ok_ && native_.tools
            ? "this Loom package makes optional tool calls without a grammar"
            : "this Loom package's tool or reasoning syntax has no grammar";
    const auto refuse = [&](std::string_view what) {
      return std::string(what) + " is not supported: " + why;
    };
    if (request.reasoning.budget_tokens && !can_close_ && Reasons(request))
      return "a reasoning budget is not supported: how this Loom package's "
             "model ends its reasoning is unknown; leave the budget out";
    if (AsksForGrammar(request) && !CanConstrain(request))
      return refuse(request.response_format ? "response_format"
                                            : "a required tool call");
    if (logits)
      return {};
    if (sampling.logprobs)
      return refuse("logprobs");
    if (sampling.min_p > 0.0F && !model_->device_min_p())
      return refuse("min_p");
    if (sampling.penalties_enabled())
      return refuse("a repetition, frequency or presence penalty");
    return {};
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(
        loom_text_embed_vocabulary_size(model_->embed()));
  }

  // Gufo binds a grammar to every tool request; the package samples on
  // device, so the grammar is released (see Unconstrain).
  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    // The package's stop token ends a response: grammars admit it once they
    // are complete (host sampling only; the device path never sees a grammar).
    return std::make_shared<const sampling::ConstraintVocabulary>(
        VocabularySize(), [this](std::uint32_t id) {
          const bool stop = IsStopToken(id);
          return sampling::ConstraintVocabulary::Piece{
              stop ? std::string()
                   : Decode(std::span<const TextRunnerToken>(&id, 1)),
              stop};
        });
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    std::vector<std::int32_t> tokens(text.size() + 16);
    std::size_t count = 0;
    model_->Check(
        loom_text_embed_tokenize(model_->embed(), text.data(), text.size(), 1,
                                 tokens.data(), tokens.size(), &count),
        "tokenize");
    return std::vector<TextRunnerToken>(tokens.begin(), tokens.begin() + count);
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ext::ChatRequest& request) const override {
    auto prepared = PreparePrompt(request);
    if (!prepared)
      return std::nullopt;
    return std::move(prepared->tokens);
  }

  // The package's chat program renders the prompt; the request's output
  // reader travels with it to the state (SetPromptContext).
  [[nodiscard]] std::optional<ext::TextPreparedPrompt> PreparePrompt(
      const ext::ChatRequest& request) const override {
    return PrepareWith(request, true);
  }

  // Counting needs only this conversation's rendering, not the next turn's.
  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ext::ChatRequest& request) const override {
    const auto prepared = PrepareWith(request, false);
    if (!prepared)
      return std::nullopt;
    return prepared->tokens.size();
  }

  // The package's rendering of the prompt as text (/apply-template). An
  // image renders as one "<image>", not the rows it is projected into.
  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ext::ChatRequest& request) const override {
    const auto prepared = PrepareWith(request, false);
    if (!prepared)
      return std::nullopt;
    const auto& context =
        dynamic_cast<const LoomPromptContext&>(*prepared->context);
    const auto& tokens = prepared->tokens;
    std::string text;
    std::size_t from = 0;
    for (const auto& [offset, count] : context.images) {
      text += DecodeTokens(std::vector<std::int32_t>(
          tokens.begin() + static_cast<std::ptrdiff_t>(from),
          tokens.begin() + static_cast<std::ptrdiff_t>(offset)));
      text += "<image>";
      from = offset + count;
    }
    return text + DecodeTokens(std::vector<std::int32_t>(
                      tokens.begin() + static_cast<std::ptrdiff_t>(from),
                      tokens.end()));
  }

  // Renders `request` with the package's chat program; with `next_turn`, also
  // renders the next turn to find the stable cache prefix. Gufo asks for the
  // initial output state right after preparing the same request, so the
  // prompt's reasoning state is remembered by body: each render of a long
  // conversation tokenizes all of it. Rendering takes no model mutex: the
  // library lets the package's chat program run beside an epoch.
  [[nodiscard]] std::optional<ext::TextPreparedPrompt> PrepareWith(
      const ext::ChatRequest& request, bool next_turn) const {
    std::string body = Body(request);
    const auto key = BodyKey(body);
    std::vector<std::int32_t> tokens(model_->info().context_capacity);
    std::size_t count = 0;
    loom_text_embed_request_t* handle = nullptr;
    int status = loom_text_embed_chat_prepare(model_->embed(), body.data(),
                                              body.size(), tokens.data(),
                                              tokens.size(), &count, &handle);
    bool with_effort = true;
    if (status != 0 && request.reasoning.effort.has_value()) {
      // A package without this effort level: Gufo's other runners ignore
      // an effort they do not support, so render without it.
      with_effort = false;
      body = Body(request, false);
      status = loom_text_embed_chat_prepare(model_->embed(), body.data(),
                                            body.size(), tokens.data(),
                                            tokens.size(), &count, &handle);
    }
    if (status != 0)
      throw std::invalid_argument(std::string("loom: ") +
                                  loom_text_embed_error(model_->embed()));
    auto context = std::make_shared<LoomPromptContext>(model_, handle);
    tokens.resize(count);
    if (model_->draft_depth() > 0)
      context->tokens = tokens;
    context->opens_reasoning = OpensReasoning(tokens);
    RememberReasoning(key, context->opens_reasoning);
    context->constraint_ok = CanConstrain(request);
    if (native_.tools)
      context->lazy_open = native_.tools->open;
    context->lazy_tools =
        !request.tools.empty() && !request.response_format &&
        request.tool_choice == ext::ChatRequest::ToolChoice::kAuto;
    context->stream_calls =
        !raw_calls_.empty() && !request.tools.empty() &&
        request.tool_choice != ext::ChatRequest::ToolChoice::kNone;
    context->shaped = AsksForGrammar(request);
    if (request.reasoning.budget_tokens && can_close_)
      context->reasoning_budget = request.reasoning.budget_tokens;
    else if (request.reasoning.budget_tokens && context->opens_reasoning &&
             !unenforced_budget_.exchange(true))
      ext::Host{}.Log(ext::LogLevel::kWarn, "loom",
                      "how this package's model ends its reasoning is unknown: "
                      "the server's reasoning budget is ignored");
    if (const std::size_t media =
            loom_text_embed_request_media(handle, nullptr, nullptr, 0)) {
      std::vector<std::uint32_t> offsets(media), counts(media);
      loom_text_embed_request_media(handle, offsets.data(), counts.data(),
                                    media);
      // Image rows are placeholders in token space: each prefix carries the
      // identity of the images before it, so cached state never crosses
      // different images.
      std::vector<std::uint8_t> identity;
      std::size_t index = 0;
      for (const auto& message : request.messages) {
        for (const auto& image : message.images) {
          if (index < media) {
            context->cache_prefixes.push_back(
                {.token_count = offsets[index], .identity = identity});
            context->images.emplace_back(offsets[index], counts[index]);
          }
          crypto::Sha256Hasher hasher;
          hasher.Update(std::span<const std::uint8_t>(*image.bytes));
          const auto digest = hasher.Finish();
          identity.insert(identity.end(), digest.begin(), digest.end());
          ++index;
        }
      }
      context->cache_identity = identity;
    }
    // The next turn renders this conversation plus the answer and a new user
    // message. Where that rendering departs from this prompt, the assistant
    // framing begins: Gufo checkpoints before it so the next turn reuses all
    // earlier work, whatever the package's template.
    std::size_t stable = 0;
    // New conversations repeat the leading system turns and the tools: the
    // prompt cache keeps a checkpoint where a render of only those (and a
    // placeholder user turn) departs from this prompt.
    std::size_t shared = 0;
    if (next_turn && !request.messages.empty()) {
      ext::ChatRequest next = request;
      next.messages.emplace_back(ext::ChatRole::kAssistant, "\x01");
      next.messages.emplace_back(ext::ChatRole::kUser, "\x01");
      stable = CommonPrefix(next, with_effort, tokens, count);
      std::size_t leading = 0;
      while (leading < request.messages.size() &&
             (request.messages[leading].role == ext::ChatRole::kSystem ||
              request.messages[leading].role == ext::ChatRole::kDeveloper))
        ++leading;
      if ((leading > 0 || !request.tools.empty()) &&
          leading < request.messages.size()) {
        ext::ChatRequest head = request;
        head.messages.resize(leading);
        head.messages.emplace_back(ext::ChatRole::kUser, "\x01");
        shared = CommonPrefix(head, with_effort, tokens, count);
      }
    }
    return ext::TextPreparedPrompt{
        .tokens = std::vector<TextRunnerToken>(tokens.begin(),
                                               tokens.begin() + count),
        .context = std::move(context),
        .cache_prefix_tokens = stable < count ? stable : 0,
        .shared_prefix_tokens = shared < stable ? shared : 0,
    };
  }

  // The body the package's chat program renders for `request`.
  [[nodiscard]] std::string Body(const ext::ChatRequest& request,
                                 bool with_effort = true) const {
    const auto& chat = model_->chat_config();
    return ChatBody(model_->info().model_id, request, with_effort,
                    chat ? &*chat : nullptr);
  }

  // How many leading tokens of `tokens` (`count` of them) a render of
  // `request` shares; zero when the package refuses it. `with_effort` is
  // whether the prompt rendered with the request's reasoning effort.
  [[nodiscard]] std::size_t CommonPrefix(
      const ext::ChatRequest& request, bool with_effort,
      const std::vector<std::int32_t>& tokens, std::size_t count) const {
    const std::string body = Body(request, with_effort);
    std::vector<std::int32_t> other(model_->info().context_capacity);
    std::size_t other_count = 0;
    std::size_t common = 0;
    if (loom_text_embed_chat_prepare(model_->embed(), body.data(), body.size(),
                                     other.data(), other.size(), &other_count,
                                     nullptr) == 0) {
      const std::size_t limit = std::min(count, other_count);
      while (common < limit && tokens[common] == other[common])
        ++common;
    }
    return common;
  }

  void SetPromptContext(
      ext::TextRunnerState& state,
      std::shared_ptr<const ext::TextPromptContext> context) const override {
    auto& loom = Require(state);
    auto loom_context =
        std::dynamic_pointer_cast<const LoomPromptContext>(context);
    if (context != nullptr && loom_context == nullptr)
      throw std::invalid_argument("prompt context is not from the Loom runner");
    // Called again after a restore within the same request.
    if (loom_context == loom.context && !loom.produced)
      return;
    std::lock_guard lock(model_->mutex());
    loom.context = std::move(loom_context);
    loom.bound.clear();
    loom.piece_key.reset();
    loom.generated = 0;
    loom.produced = false;
    loom.unconstrained = false;
    loom.flushed = false;
    loom.ended.reset();
    loom.reasoning = loom.context != nullptr && loom.context->opens_reasoning;
    loom.reasoning_tokens = 0;
    loom.budget_closed = false;
    loom.emitted = false;
    // The rendered prompt is the history copies come from, however much of
    // it a restore covers (text prompts only: image rows hold placeholder
    // tokens).
    loom.history_ok = loom.context != nullptr &&
                      !loom.context->tokens.empty() &&
                      !loom.context->has_images();
    if (loom.history_ok)
      loom.history = loom.context->tokens;
    else
      loom.history.clear();
    loom.lookup.Clear();
    loom.lookup.BeginRequest();
    loom.raw_calls = false;
    loom.respell = {};
    loom.raw_reasoning = loom.reasoning;
    loom.ResetHost();
    model_->Check(loom_text_embed_decoder_reset(loom.decoder), "decoder");
  }

  // Reasoning budgets are enforced here, with the package's own close marker
  // (any tokenizer); Gufo's token-tag budget is not used.
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"", "", {}};
  }
  // Where the package's chat program leaves the prompt; usage accounting
  // counts reasoning from a prompt-opened reasoning block.
  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ext::ChatRequest& request) const override {
    // Gufo also asks with no messages (its defaults at load); some chat
    // programs refuse a chat without a user turn, so render a placeholder.
    std::optional<ext::ChatRequest> placeholder;
    if (request.messages.empty()) {
      placeholder = request;
      placeholder->messages.emplace_back(ext::ChatRole::kUser, ".");
    }
    const auto& rendered = placeholder ? *placeholder : request;
    std::optional<bool> opens = RecalledReasoning(BodyKey(Body(rendered)));
    if (!opens) {
      const auto prepared = PrepareWith(rendered, false);
      const auto* context =
          prepared
              ? dynamic_cast<const LoomPromptContext*>(prepared->context.get())
              : nullptr;
      opens = context != nullptr && context->opens_reasoning;
    }
    // A model that always reasons starts in reasoning even when the request
    // turned it off: a grammar must leave it room to reason and frame its
    // answer (harmony's final channel) instead of forcing the answer first.
    // Only requests that build such a grammar: a plain turn may skip
    // reasoning, and its answer must then parse as content.
    const bool constrained =
        request.response_format != nullptr ||
        request.tool_choice == ext::ChatRequest::ToolChoice::kRequired ||
        !request.forced_tool_name.empty();
    const bool always = model_->logits().enabled && native_.known &&
                        native_.always_reasons &&
                        !native_.reasoning_open.empty() && constrained;
    return *opens || always ? ext::InitialOutputState::kThought
                            : ext::InitialOutputState::kAuto;
  }

  using BodyDigest = std::array<std::uint8_t, 32>;

  static BodyDigest BodyKey(std::string_view body) {
    crypto::Sha256Hasher hasher;
    hasher.Update(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(body.data()), body.size()));
    return hasher.Finish();
  }

  void RememberReasoning(const BodyDigest& key, bool opens) const {
    std::lock_guard lock(recent_reasoning_mutex_);
    std::erase_if(recent_reasoning_,
                  [&](const auto& entry) { return entry.first == key; });
    if (recent_reasoning_.size() >= kRecentPrompts)
      recent_reasoning_.erase(recent_reasoning_.begin());
    recent_reasoning_.emplace_back(key, opens);
  }

  std::optional<bool> RecalledReasoning(const BodyDigest& key) const {
    std::lock_guard lock(recent_reasoning_mutex_);
    for (const auto& [digest, opens] : recent_reasoning_) {
      if (digest == key)
        return opens;
    }
    return std::nullopt;
  }

  // Whether the prompt ends inside an open "<think>" block.
  bool OpensReasoning(const std::vector<std::int32_t>& tokens) const {
    if (tokens.empty())
      return false;
    std::string text = DecodeTokens(std::vector<std::int32_t>(
        tokens.end() - std::min<std::size_t>(tokens.size(), 4), tokens.end()));
    while (!text.empty() &&
           std::isspace(static_cast<unsigned char>(text.back())))
      text.pop_back();
    static constexpr std::string_view kOpen = "<think>";
    return text.size() >= kOpen.size() &&
           text.compare(text.size() - kOpen.size(), kOpen.size(), kOpen) == 0;
  }

  // The canonical markup the output reader streams, for every package.
  [[nodiscard]] ReasoningMarkup ReasoningDelimiters() const override {
    return {"<think>", "</think>"};
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return DecodeTokens(
        std::vector<std::int32_t>(tokens.begin(), tokens.end()));
  }

  [[nodiscard]] std::unique_ptr<ext::ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t) const override {
    // One ledger block per retainable checkpoint: when Gufo's cache holds
    // kCheckpoints entries, a new capture makes it evict one first.
    if (images_)
      return CreateImageCacheResources(ledger);
    struct Block {
      cache::ResourceCharge pool;
    };
    auto blocks = std::make_shared<std::vector<Block>>();
    for (std::size_t i = 0; i < kCheckpoints; ++i)
      blocks->push_back(
          {ledger.Reserve(cache::ResourceCategory::kBackingFree, 64)
               .Convert()});
    auto resources = std::make_unique<ext::ComponentCacheResources>();
    resources->owner = blocks;
    resources->adapter =
        std::make_unique<LoomAdapter>(model_, rows_, std::nullopt);
    resources->stream = [] { return std::make_unique<NullStream>(); };
    resources->allocate = [blocks,
                           model = model_](const cache::PayloadRequest& request)
        -> cache::ComponentCaptureBuffer {
      for (auto& block : *blocks) {
        if (request.bytes > kMarkerBytes ||
            block.pool.Info().category != cache::ResourceCategory::kBackingFree)
          continue;
        try {
          auto reservation = std::make_shared<cache::ResourceReservation>(
              block.pool.ReserveBacking(request.category));
          auto payload = std::make_shared<EndpointPayload>();
          payload->model = model;
          const std::span<std::byte> bytes(payload->bytes);
          return {bytes,
                  [reservation, payload] {
                    // Gufo reads a payload through its owner: alias the
                    // bytes, keeping the whole payload (and checkpoint) alive.
                    return cache::Payload::Committed(
                        reservation->Convert(),
                        std::shared_ptr<const void>(payload,
                                                    payload->bytes.data()));
                  },
                  payload.get()};
        } catch (const std::bad_alloc&) {
        }
      }
      throw cache::ResourceExhausted();
    };
    resources->staging = [](std::size_t size) {
      auto data = std::make_shared<std::vector<std::uint8_t>>(size);
      return cache::StagingAllocation{data, *data};
    };
    return resources;
  }

  // Image mode: payloads are host bytes charged to Gufo's ledger.
  std::unique_ptr<ext::ComponentCacheResources> CreateImageCacheResources(
      cache::ResourceLedger& ledger) const {
    auto resources = std::make_unique<ext::ComponentCacheResources>();
    resources->adapter = std::make_unique<LoomAdapter>(model_, rows_, images_);
    resources->stream = [] { return std::make_unique<NullStream>(); };
    // The budget is committed up front as ledger blocks (private-state
    // blocks and page-chunk blocks), as Gufo's cache expects; each capture
    // claims a free block and allocates its host bytes.
    struct Block {
      cache::ResourceCharge pool;
      std::size_t bytes;
      bool private_state;
    };
    const std::size_t budget = ImageCacheBytes();
    const std::size_t private_bytes = images_->private_bytes();
    const std::size_t chunk_bytes = kPagesPerChunk * images_->page_bytes;
    const std::size_t private_blocks = std::clamp<std::size_t>(
        budget / 4 / std::max<std::size_t>(private_bytes, 1), 2, kCheckpoints);
    const std::size_t chunk_blocks =
        budget > private_blocks * private_bytes
            ? (budget - private_blocks * private_bytes) / chunk_bytes
            : 0;
    auto blocks = std::make_shared<std::vector<Block>>();
    for (std::size_t i = 0; i < private_blocks + chunk_blocks; ++i) {
      const bool private_state = i < private_blocks;
      const std::size_t bytes = private_state ? private_bytes : chunk_bytes;
      blocks->push_back(
          {ledger.Reserve(cache::ResourceCategory::kBackingFree, bytes)
               .Convert(),
           bytes, private_state});
    }
    resources->owner = blocks;
    resources->allocate = [blocks](const cache::PayloadRequest& request)
        -> cache::ComponentCaptureBuffer {
      const bool private_state =
          request.category == cache::ResourceCategory::kPrivateState;
      for (auto& block : *blocks) {
        if (block.private_state != private_state ||
            request.bytes > block.bytes ||
            block.pool.Info().category != cache::ResourceCategory::kBackingFree)
          continue;
        try {
          auto reservation = std::make_shared<cache::ResourceReservation>(
              block.pool.ReserveBacking(request.category));
          auto data = std::make_shared<std::vector<std::byte>>(request.bytes);
          const std::span<std::byte> bytes(*data);
          return {bytes,
                  [reservation, data] {
                    return cache::Payload::Committed(
                        reservation->Convert(),
                        std::shared_ptr<const void>(data, data->data()));
                  },
                  data.get()};
        } catch (const std::bad_alloc&) {
        }
      }
      throw cache::ResourceExhausted();
    };
    resources->staging = [](std::size_t size) {
      auto data = std::make_shared<std::vector<std::uint8_t>>(size);
      return cache::StagingAllocation{data, *data};
    };
    return resources;
  }

  [[nodiscard]] std::unique_ptr<ext::TextRunnerState> BindComponentState(
      cache::Adapter&, cache::Slot& slot) const override {
    std::lock_guard lock(model_->mutex());
    loom_text_embed_decoder_t* decoder = nullptr;
    model_->Check(loom_text_embed_decoder_open(model_->embed(), &decoder),
                  "decoder");
    return std::make_unique<LoomState>(dynamic_cast<LoomSlot&>(slot), decoder);
  }

  // After a restore the row holds the checkpoint's state at `position`.
  void ReconcileComponentState(ext::TextRunnerState& state,
                               std::size_t position) const override {
    auto& loom = Require(state);
    std::lock_guard lock(model_->mutex());
    loom.slot->position = position;
    if (position == 0) {
      ResetRowLocked(loom);
      return;
    }
    loom.slot->stale = false;
  }

  // Runs a row reservation (0: reserved, 1: no capacity). When the device
  // pool cannot back it, retained checkpoints are released least recently
  // used first (their cache entries then miss and re-prefill) and it is tried
  // again, as loom-serve's prefix cache gives way under pressure.
  template<class Reserve>
  bool ReserveLocked(Reserve&& reserve) const {
    for (;;) {
      if (model_->Run(reserve(), "reserve", 1) == 0)
        return true;
      if (!model_->ReleaseLeastRecent())
        return false;
    }
  }

  [[nodiscard]] ext::TextPrefillStep Prefill(
      ext::TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& loom = Require(state);
    if (offset != loom.position() || offset >= prompt.size())
      throw std::invalid_argument("loom prefill must continue the row");
    const std::size_t count = std::min(
        prompt.size() - offset, std::max<std::size_t>(max_input_tokens, 1));
    const bool last = offset + count == prompt.size();
    std::lock_guard lock(model_->mutex());
    auto* embed = model_->embed();
    // The pool holds sessions x --context tokens: a row's slack stays within
    // its own share, or concurrent rows run the pool dry.
    const std::uint64_t extent =
        std::min<std::uint64_t>(max_context_, prompt.size() + kExtentSlack);
    if (offset == 0 || loom.slot->stale) {
      if (offset != 0)
        throw std::logic_error("loom row lost its state");
      ResetRowLocked(loom);
      if (!ReserveLocked([&] {
            return loom_text_embed_row_begin(embed, loom.row(), nullptr, extent,
                                             1);
          }))
        throw cache::ResourceExhausted();
    } else if (const std::uint64_t actual =
                   loom_text_embed_row_position(embed, loom.row()) +
                   (loom.slot->deferred >= 0 ? 1 : 0);
               actual != offset) {
      // The row cannot be rewound: its state must end exactly where Gufo
      // continues the prompt.
      throw std::logic_error("loom row holds " + std::to_string(actual) +
                             " tokens, continued at " + std::to_string(offset));
    } else if (loom_text_embed_row_extent(embed, loom.row()) < extent) {
      if (!ReserveLocked([&] {
            return loom_text_embed_row_extend(embed, loom.row(), extent);
          }))
        throw cache::ResourceExhausted();
      loom.bound.clear();
    }
    if (loom.context != nullptr && loom.context->has_images()) {
      // Image prompts run through the request's checked input, whose rows
      // at image positions are projected features.
      // Only the images this row has yet to run are projected: a follow-up
      // turn finds the earlier ones in its restored rows.
      const auto& [image, rows] = loom.context->images.back();
      if (offset < image + rows) {
        loom.context->projecting = true;
        model_->Check(
            loom_text_embed_project_from(loom.context->request, offset),
            "project images");
      }
      if (loom.slot->deferred >= 0) {
        const std::int32_t token =
            static_cast<std::int32_t>(loom.slot->deferred);
        model_->Run(loom_text_embed_row_prefill(embed, loom.row(), &token, 1),
                    "prefill");
      }
      const std::size_t now = count - (last ? 1 : 0);
      const std::size_t step =
          std::max<std::size_t>(model_->info().prefill_capacity, 1);
      for (std::size_t done = 0; done < now;) {
        const std::size_t chunk = std::min(step, now - done);
        const std::uint64_t held =
            loom_text_embed_row_position(embed, loom.row());
        // Qwen4 35B-A3B takes a span without a selection for a chunk that more
        // input follows: where it continues a row, the package trims it to a
        // block boundary on purpose. So those spans select. One that starts a
        // row runs whole without, and a selection would change its text.
        model_->Run(loom_text_embed_row_prefill_request(
                        embed, loom.row(), loom.context->request, offset + done,
                        chunk, held > 0 ? 1 : 0),
                    "prefill");
        // Whatever a package leaves out is submitted again.
        const std::uint64_t consumed =
            loom_text_embed_row_position(embed, loom.row()) - held;
        if (consumed == 0 || consumed > chunk)
          throw std::runtime_error("loom: prefill consumed " +
                                   std::to_string(consumed) + " of " +
                                   std::to_string(chunk) + " tokens");
        done += static_cast<std::size_t>(consumed);
      }
      loom.slot->deferred =
          last ? static_cast<std::int64_t>(prompt.back()) : -1;
      loom.slot->position += count;
      return {.consumed_tokens = count, .decode_ready = last};
    }
    // A deferred token from the last prefill (or a restored checkpoint)
    // enters state first; this prompt's final token waits for its sampler.
    std::vector<std::int32_t> input;
    if (loom.slot->deferred >= 0)
      input.push_back(static_cast<std::int32_t>(loom.slot->deferred));
    input.insert(input.end(), prompt.begin() + offset,
                 prompt.begin() + offset + count - (last ? 1 : 0));
    loom.slot->deferred = last ? static_cast<std::int64_t>(prompt.back()) : -1;
    if (!input.empty())
      model_->Run(loom_text_embed_row_prefill(embed, loom.row(), input.data(),
                                              input.size()),
                  "prefill");
    loom.slot->position += count;
    return {.consumed_tokens = count, .decode_ready = last};
  }

  [[nodiscard]] ext::TextDecodeSelection SelectNext(
      ext::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    auto& loom = Require(state);
    std::lock_guard lock(model_->mutex());
    PrepareLocked(loom, sampler);
    if (const auto forced = sampler.ForcedToken())
      return {.token = *forced, .piece = PieceLocked(loom, *forced)};
    auto selection = SelectionLocked(loom, &sampler);
    // The Advance that follows chooses the next epoch's flag from this
    // sampler once the selected token is accepted.
    if (loom.hosted)
      loom.snapshot = std::make_unique<sampling::SamplerState>(sampler);
    return selection;
  }

  void Advance(ext::TextRunnerState& state,
               TextRunnerToken token) const override {
    auto& loom = Require(state);
    std::lock_guard lock(model_->mutex());
    if (loom.hosted && loom.snapshot) {
      AdvanceHostedLocked(loom, token);
      return;
    }
    AdvanceLocked(loom, token);
  }

  void AdvanceBatch(
      std::span<const ext::TextRunnerAdvance> advances) const override {
    std::lock_guard lock(model_->mutex());
    auto* embed = model_->embed();
    std::vector<std::size_t> packed;
    std::vector<std::uint32_t> rows;
    for (std::size_t i = 0; i < advances.size(); ++i) {
      try {
        auto& loom = Require(advances[i].state.get());
        if (loom.hosted && loom.snapshot) {
          AdvanceHostedLocked(loom, advances[i].token);
          continue;
        }
        if (loom.slot->deferred >= 0 ||
            static_cast<TextRunnerToken>(loom_text_embed_row_token(
                embed, loom.row())) != advances[i].token) {
          AdvanceLocked(loom, advances[i].token);
          continue;
        }
        EnsureExtentLocked(loom, 2);
        packed.push_back(i);
        rows.push_back(loom.row());
      } catch (...) {
        if (advances[i].failure == nullptr)
          throw;
        *advances[i].failure = std::current_exception();
      }
    }
    if (rows.empty())
      return;
    try {
      model_->Run(loom_text_embed_decode_batch(embed, rows.data(), rows.size()),
                  "decode");
      for (const auto i : packed)
        CommitLocked(Require(advances[i].state.get()));
    } catch (...) {
      for (const auto i : packed) {
        if (advances[i].failure == nullptr)
          throw;
        *advances[i].failure = std::current_exception();
      }
    }
  }

  [[nodiscard]] ext::TextDecodeStep DecodeStep(
      ext::TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    const ext::TextRunnerDecode decode{state, max_tokens, sampler};
    auto steps = DecodeBatch(std::span(&decode, 1));
    if (steps.front().failure)
      std::rethrow_exception(steps.front().failure);
    return std::move(steps.front());
  }

  // One packed epoch for every session Gufo batches; drafted when the
  // package has a drafter. After the epoch each row's next selection is
  // known, so a response that ends here releases its withheld output (tool
  // calls) with its last token. Requests that sample on the host (logits)
  // run undrafted with the host's token: in the device rows' epoch when no
  // row drafts, else in their own. Each row reports the epoch it ran in: its
  // width is the rows that epoch submitted, so a batch split into hosted and
  // drafted device epochs reports each one, and a row
  // that ran no epoch (stopped, forced, out of budget) keeps the serial
  // default. The embed API returns no plan of its own, so this is the
  // cohort Gufo submitted in one successful call, not a device measurement.
  [[nodiscard]] std::vector<ext::TextDecodeStep> DecodeBatch(
      std::span<const ext::TextRunnerDecode> decodes) const override {
    std::vector<ext::TextDecodeStep> steps(decodes.size());
    const auto ran_in = [](ext::TextDecodeStep& step, std::size_t width) {
      step.execution_plan = {.kind = width > 1
                                         ? ext::TextExecutionPlanKind::kBatched
                                         : ext::TextExecutionPlanKind::kSerial,
                             .physical_width = width};
    };
    std::lock_guard lock(model_->mutex());
    auto* embed = model_->embed();
    const std::uint32_t depth = model_->draft_depth();
    std::vector<std::size_t> active;
    std::vector<std::uint32_t> rows, limits;
    // Per active row: the copied proposals (16 slots), how many, and where in
    // the history they were copied from.
    std::vector<std::int32_t> drafts;
    std::vector<std::uint32_t> copied;
    std::vector<std::size_t> copy_starts;
    // Rows whose token the host chose: index, token, the request's sampler
    // after accepting it.
    struct Hosted {
      std::size_t index;
      std::int32_t token;
      std::unique_ptr<sampling::SamplerState> probe;
    };
    std::vector<Hosted> hosted;
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      try {
        auto& loom = Require(decodes[i].state.get());
        const std::size_t remaining = decodes[i].max_tokens;
        if (remaining == 0)
          continue;
        auto& sampler = decodes[i].sampler.get();
        PrepareLocked(loom, sampler);
        if (CloseReasoningLocked(loom, steps[i], remaining))
          continue;
        if (const auto forced = sampler.ForcedToken()) {
          // Gufo's reasoning budget forces this token in place of the
          // row's own selection.
          steps[i].selections.push_back(
              {.token = *forced, .piece = PieceLocked(loom, *forced)});
          AdvanceLocked(loom, *forced);
          FinishLocked(loom, steps[i], remaining);
          continue;
        }
        auto selection = SelectionLocked(loom, &sampler);
        if (selection.stop) {
          steps[i].stop = true;
          steps[i].stop_token = selection.token;
          steps[i].terminal_logprobs = std::move(selection.logprobs);
          continue;
        }
        if (loom.hosted) {
          // The epoch that consumes this token leaves the logits of the
          // next selection when the host will need them.
          EnsureExtentLocked(loom, 2);
          auto probe = std::make_unique<sampling::SamplerState>(sampler);
          probe->Accept(static_cast<sampling::TokenId>(selection.token));
          loom.flag = NeedLocked(loom, sampler.config(), *probe);
          BindLocked(loom, sampler.config());
          hosted.push_back({i, static_cast<std::int32_t>(selection.token),
                            std::move(probe)});
          steps[i].selections.push_back(std::move(selection));
          continue;
        }
        const std::uint32_t limit =
            depth == 0 || remaining < 2
                ? 0
                : static_cast<std::uint32_t>(
                      std::min<std::size_t>(depth + 1, remaining));
        EnsureExtentLocked(loom, limit ? depth + 2 : 2);
        drafts.resize(drafts.size() + 16);
        std::size_t copy_start = 0;
        const std::uint32_t copies = CopyLocked(
            loom, static_cast<std::int32_t>(selection.token),
            sampler.config().temperature > 0.0F, limit ? limit - 1 : 0,
            drafts.data() + drafts.size() - 16, &copy_start);
        steps[i].selections.push_back(std::move(selection));
        active.push_back(i);
        rows.push_back(loom.row());
        limits.push_back(limit);
        copied.push_back(copies);
        copy_starts.push_back(copy_start);
      } catch (...) {
        steps[i].failure = std::current_exception();
      }
    }
    // Copies offered this epoch go through the gate (CopyGate), in epochs of
    // one row only: beside other rows a copied span changes the epoch for
    // all of them (Qwen4's MTP drafter: the other rows' decode slows by a
    // fifth), which one epoch's rate does not show fairly.
    if (active.size() > 1)
      std::fill(copied.begin(), copied.end(), 0);
    const bool offered =
        std::any_of(copied.begin(), copied.end(), [](auto c) { return c; });
    const bool copying = offered && copy_gate_.Allow(active.size());
    if (offered && !copying)
      std::fill(copied.begin(), copied.end(), 0);
    // Without drafting, every row consumes one token: hosted rows the host's,
    // device rows their own pending selection, which decode_batch feeds
    // them. One epoch then serves both kinds instead of two.
    const bool drafted =
        std::any_of(limits.begin(), limits.end(), [](auto l) { return l; });
    if (!hosted.empty() && !active.empty() && !drafted) {
      try {
        std::vector<std::uint32_t> all_rows;
        std::vector<std::int32_t> all_tokens;
        for (const auto& h : hosted) {
          all_rows.push_back(Require(decodes[h.index].state.get()).row());
          all_tokens.push_back(h.token);
        }
        for (const auto row : rows) {
          all_rows.push_back(row);
          all_tokens.push_back(loom_text_embed_row_token(embed, row));
        }
        model_->Check(
            loom_text_embed_decode_batch_tokens(
                embed, all_rows.data(), all_rows.size(), all_tokens.data()),
            "decode");
        for (auto& h : hosted) {
          ran_in(steps[h.index], all_rows.size());
          auto& loom = Require(decodes[h.index].state.get());
          CommitLocked(loom);
          if (loom.flag)
            SampleNextLocked(loom, *h.probe);
          else
            loom.next.reset();
          FinishLocked(loom, steps[h.index], decodes[h.index].max_tokens);
        }
        for (const auto i : active) {
          ran_in(steps[i], all_rows.size());
          auto& loom = Require(decodes[i].state.get());
          CommitLocked(loom);
          FinishLocked(loom, steps[i], decodes[i].max_tokens);
        }
      } catch (...) {
        const auto failure = std::current_exception();
        for (const auto& h : hosted)
          steps[h.index].failure = failure;
        for (const auto i : active)
          steps[i].failure = failure;
      }
      return steps;
    }
    if (!hosted.empty()) {
      try {
        std::vector<std::uint32_t> hosted_rows;
        std::vector<std::int32_t> hosted_tokens;
        for (const auto& h : hosted) {
          hosted_rows.push_back(Require(decodes[h.index].state.get()).row());
          hosted_tokens.push_back(h.token);
        }
        model_->Run(loom_text_embed_decode_batch_tokens(
                        embed, hosted_rows.data(), hosted_rows.size(),
                        hosted_tokens.data()),
                    "decode");
        for (auto& h : hosted) {
          ran_in(steps[h.index], hosted.size());
          auto& loom = Require(decodes[h.index].state.get());
          CommitLocked(loom);
          if (loom.flag)
            SampleNextLocked(loom, *h.probe);
          else
            loom.next.reset();
          FinishLocked(loom, steps[h.index], decodes[h.index].max_tokens);
        }
      } catch (...) {
        const auto failure = std::current_exception();
        for (const auto& h : hosted)
          steps[h.index].failure = failure;
      }
    }
    if (active.empty())
      return steps;
    try {
      if (!drafted) {
        model_->Run(
            loom_text_embed_decode_batch(embed, rows.data(), rows.size()),
            "decode");
        for (std::size_t k = 0; k < active.size(); ++k) {
          ran_in(steps[active[k]], active.size());
          auto& loom = Require(decodes[active[k]].state.get());
          CommitLocked(loom);
          FinishLocked(loom, steps[active[k]], decodes[active[k]].max_tokens);
        }
        return steps;
      }
      std::vector<std::int32_t> tokens(16 * rows.size());
      std::vector<std::uint32_t> counts(rows.size()), consumed(rows.size());
      const auto started = std::chrono::steady_clock::now();
      model_->Run(
          loom_text_embed_verify_batch_drafts(
              embed, rows.data(), rows.size(), limits.data(), drafts.data(),
              copied.data(), tokens.data(), counts.data(), consumed.data()),
          "verify");
      if (offered) {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - started)
                              .count();
        double produced = 0.0;
        for (std::size_t k = 0; k < active.size(); ++k)
          produced += counts[k];
        copy_gate_.Observe(active.size(), copying, produced, ms);
      }
      for (std::size_t k = 0; k < active.size(); ++k) {
        auto& step = steps[active[k]];
        ran_in(step, active.size());
        auto& loom = Require(decodes[active[k]].state.get());
        CommitLocked(loom);
        // Every output but the last entered state; the last stays pending.
        // An extra stop among them (LoomModel::ExtraStop: Loom accepts past
        // it) ends the response there; the row cannot rewind, so the tokens
        // it consumed after the stop are reported too, without text, and the
        // response's history matches the row.
        for (std::uint32_t j = 0; j + 1 < counts[k]; ++j) {
          const auto token = static_cast<TextRunnerToken>(tokens[16 * k + j]);
          std::string piece = PieceLocked(loom, token);
          if (!loom.ended && loom.stop_at_eos() &&
              model_->ExtraStop(tokens[16 * k + j]))
            loom.ended = token;
          if (loom.ended)
            piece.clear();
          step.selections.push_back(
              {.token = token, .piece = std::move(piece)});
          CommitLocked(loom);
          if (loom.history_ok)
            loom.history.push_back(static_cast<std::int32_t>(token));
        }
        const std::size_t accepted = counts[k] ? counts[k] - 1 : 0;
        if (copied[k]) {
          // Copied proposals are drafts too (lookup is their subset), as the
          // other runners count them.
          step.draft_rounds = 1;
          step.draft_tokens = copied[k];
          step.draft_accepted_tokens = accepted;
          step.lookup_tokens = copied[k];
          step.lookup_accepted_tokens = accepted;
          loom.lookup.Observe(copy_starts[k], copied[k], accepted);
        } else if (limits[k]) {
          step.draft_rounds = 1;
          // A drafter may stop short of its depth; a package that does not say
          // how far it went counts as having gone all the way.
          step.draft_tokens =
              std::min(depth, loom_text_embed_row_proposals(embed, rows[k]));
          step.draft_accepted_tokens = accepted;
        }
        FinishLocked(loom, step, decodes[active[k]].max_tokens);
      }
    } catch (...) {
      const auto failure = std::current_exception();
      for (const auto i : active)
        steps[i].failure = failure;
    }
    return steps;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const ext::TextRunnerState& state) const override {
    return dynamic_cast<const LoomState&>(state).position();
  }

  // A failed Loom model fails every later call (LoomModel::Run), so Gufo
  // marks it lost: readiness fails and requests end at once until a restart.
  [[nodiscard]] bool DeviceUsable() const override { return !model_->Failed(); }
  [[nodiscard]] DeviceProbeStatus PollDevice() const override {
    return model_->Failed() ? DeviceProbeStatus::kLost
                            : DeviceProbeStatus::kUsable;
  }

private:
  std::string DecodeTokens(const std::vector<std::int32_t>& tokens) const {
    if (tokens.empty())
      return {};
    std::string text(16 * tokens.size() + 64, '\0');
    for (int attempt = 0;; ++attempt) {
      std::size_t size = 0;
      if (loom_text_embed_detokenize(model_->embed(), tokens.data(),
                                     tokens.size(), text.data(), text.size(),
                                     &size) == 0) {
        text.resize(size);
        return text;
      }
      if (attempt == 6 ||
          std::string_view(loom_text_embed_error(model_->embed()))
                  .find("RESOURCE_EXHAUSTED") == std::string_view::npos)
        model_->Check(1, "detokenize");
      text.resize(text.size() * 4);
    }
  }

  static std::string Trimmed(std::string text) {
    const auto space = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!text.empty() && space(text.back()))
      text.pop_back();
    std::size_t at = 0;
    while (at < text.size() && space(text[at]))
      ++at;
    return text.substr(at);
  }

  // Releases the request's grammar once: the package samples on device, so
  // Gufo's token masks cannot apply; the package's parser reads the output.
  // A lazy tool grammar, or one that only keeps further calls out after a
  // tool history, is expected to go; one the request asked for
  // (response_format, required or named tools) is not enforced, which the log
  // says once per load.
  void Unconstrain(LoomState& loom, sampling::SamplerState& sampler) const {
    if (loom.unconstrained)
      return;
    if (sampler.config().constraint != nullptr && loom.context != nullptr &&
        loom.context->shaped)
      WarnOnce(unenforced_grammar_,
               model_->logits().enabled
                   ? "this package's tool or reasoning syntax has no Gufo "
                     "grammar"
                   : "this package returns no logits",
               "response_format and required tool calls are not enforced");
    sampler = sampler.WithoutConstraint();
    loom.unconstrained = true;
  }

  // Logs a degraded request kind the first time a request needs it.
  static void WarnOnce(std::atomic<bool>& said, std::string_view why,
                       std::string_view what) {
    if (!said.exchange(true))
      ext::Host{}.Log(ext::LogLevel::kWarn, "loom",
                      std::string(why) + ": " + std::string(what) +
                          " (sampling stays on the device)");
  }

  void ResetRowLocked(LoomState& loom) const {
    loom_text_embed_row_end(model_->embed(), loom.row());
    model_->Run(loom_text_embed_row_reset(model_->embed(), loom.row()),
                "reset");
    loom.slot->position = 0;
    loom.slot->deferred = -1;
    loom.slot->stale = false;
    loom.bound.clear();
    loom.ResetHost();
  }

  // --------------------------------------------------- host sampling ---

  // Whether the request itself asks for output only a grammar can guarantee.
  [[nodiscard]] static bool AsksForGrammar(const ext::ChatRequest& request) {
    return request.response_format != nullptr ||
           (!request.tools.empty() &&
            request.tool_choice == ext::ChatRequest::ToolChoice::kRequired) ||
           !request.forced_tool_name.empty();
  }

  // Whether this load can hold the request's output to a grammar. Automatic
  // tool use stays on the device where a lazy grammar cannot follow the model
  // (NativeDialect::auto_on_device).
  [[nodiscard]] bool CanConstrain(const ext::ChatRequest& request) const {
    const bool lazy_ambiguous =
        native_.auto_on_device &&
        request.tool_choice == ext::ChatRequest::ToolChoice::kAuto;
    return model_->logits().enabled && reasoning_ok_ &&
           (request.tools.empty() || (native_.tools && !lazy_ambiguous));
  }

  [[nodiscard]] bool CanConstrain(const LoomState& loom) const {
    return model_->logits().enabled && loom.context != nullptr &&
           loom.context->constraint_ok;
  }

  // Controls the device sampler does not implement: they need the logit row.
  [[nodiscard]] bool StaticNeed(const sampling::SamplingConfig& config) const {
    return config.logprobs.has_value() || config.penalties_enabled() ||
           (config.min_p > 0.0F && !model_->device_min_p());
  }

  // Whether this request samples on the host when it needs to: logits are on
  // and it has a grammar this package can take, or controls the device lacks.
  bool HostedLocked(LoomState& loom,
                    const sampling::SamplingConfig& config) const {
    if (!loom.hosted_known) {
      loom.hosted_known = true;
      loom.hosted = model_->logits().enabled &&
                    ((config.constraint != nullptr && CanConstrain(loom)) ||
                     StaticNeed(config));
    }
    return loom.hosted;
  }

  // Whether the selection after `state` (the request's sampler with every
  // consumed token accepted) must be chosen from the logit row. A lazy tool
  // grammar admits everything until a call starts, so those requests run on
  // the device until it restricts, then stay on the host.
  bool NeedLocked(LoomState& loom, const sampling::SamplingConfig& config,
                  sampling::SamplerState& state) const {
    if (loom.sticky)
      return true;
    if (StaticNeed(config)) {
      loom.sticky = true;
      return true;
    }
    if (config.constraint == nullptr)
      return false;
    // A lazy tool grammar admits the whole vocabulary until the call marker
    // is complete; computing its mask (a walk over the vocabulary) every step
    // would tax every tool request, so look at the text first.
    if (loom.context != nullptr && loom.context->lazy_tools &&
        loom.tail.find(loom.context->lazy_open) == std::string::npos)
      return false;
    if (state.NeedsConstraintMask())
      loom.sticky = true;
    return loom.sticky;
  }

  // Chooses the row's pending selection from its logit row with the request's
  // sampler state (mask, penalties, min-p, seed). The draw's RNG state is kept
  // so the real sampler, which has not drawn, continues the same stream.
  void SampleNextLocked(LoomState& loom, sampling::SamplerState& state) const {
    const std::size_t vocabulary = VocabularyLocked();
    const std::size_t width = model_->logits().width;
    loom.logits.assign(std::max(width, vocabulary), -3e38F);
    std::size_t count = 0;
    model_->Run(loom_text_embed_row_logits(model_->embed(), loom.row(),
                                           loom.logits.data(), width, &count),
                "logits");
    // Ids the head has no row for stay at the padding value; ids past the
    // tokenizer are not tokens.
    const std::span<const float> row(loom.logits.data(), vocabulary);
    const auto token = state.Sample(row);
    LoomState::HostNext next;
    next.token = token;
    next.stop = loom.stop_at_eos() && IsStopToken(token);
    next.rng = state.rng_state();
    next.logprobs =
        sampling::CollectLogprobs(row, token, state.config().logprobs);
    loom.next = std::move(next);
  }

  std::size_t VocabularyLocked() const {
    return static_cast<std::size_t>(
        loom_text_embed_vocabulary_size(model_->embed()));
  }

  // Binds the request's sampling (with the row's logits flag).
  void BindLocked(LoomState& loom,
                  const sampling::SamplingConfig& config) const {
    auto* embed = model_->embed();
    std::string body = SamplingBody(model_->info().model_id, config,
                                    loom.flag && model_->logits().enabled,
                                    model_->device_min_p());
    if (body != loom.bound) {
      std::size_t count = 0;
      loom_text_embed_request_t* request = nullptr;
      model_->Check(
          loom_text_embed_chat_prepare(embed, body.data(), body.size(), nullptr,
                                       0, &count, &request),
          "sampling options");
      const int status = loom_text_embed_row_bind(embed, loom.row(), request);
      loom_text_embed_request_free(request);
      model_->Check(status, "bind sampling");
      loom.bound = std::move(body);
    }
  }

  // Binds the request's sampling and consumes a deferred prompt token.
  void PrepareLocked(LoomState& loom, sampling::SamplerState& sampler) const {
    auto* embed = model_->embed();
    // Without the logits capability (or a grammar this package's tokens can
    // take) the package samples on device and its parser reads the output.
    if (!CanConstrain(loom))
      Unconstrain(loom, sampler);
    if (!model_->logits().enabled && StaticNeed(sampler.config()))
      WarnOnce(unenforced_controls_, "this package returns no logits",
               model_->device_min_p()
                   ? "logprobs and repetition penalties are ignored"
                   : "logprobs, min_p and repetition penalties are ignored");
    EnsureExtentLocked(loom, 2);
    const bool hosted = HostedLocked(loom, sampler.config());
    const bool consuming = loom.slot->deferred >= 0;
    // The epoch that consumes the prompt's last token makes the first
    // selection: it leaves its logits when the host will pick it.
    if (hosted && consuming)
      loom.flag = NeedLocked(loom, sampler.config(), sampler);
    BindLocked(loom, sampler.config());
    if (consuming) {
      const std::int32_t token = static_cast<std::int32_t>(loom.slot->deferred);
      loom.slot->deferred = -1;
      model_->Run(loom_text_embed_row_prefill(embed, loom.row(), &token, 1),
                  "prefill");
      if (hosted) {
        if (loom.flag)
          SampleNextLocked(loom, sampler);
        else
          loom.next.reset();
      }
    }
  }

  // The row's pending selection: the host's when it chose one from the
  // logits (the sampler then continues the draw's RNG stream), else the
  // device's.
  ext::TextDecodeSelection SelectionLocked(
      LoomState& loom, sampling::SamplerState* sampler = nullptr) const {
    auto* embed = model_->embed();
    if (loom.next) {
      auto next = std::move(*loom.next);
      loom.next.reset();
      if (sampler != nullptr)
        sampler->SetRngState(next.rng);
      if (next.stop)
        return {.stop = true,
                .token = next.token,
                .logprobs = std::move(next.logprobs)};
      return {.token = next.token,
              .piece = PieceLocked(loom, next.token),
              .logprobs = std::move(next.logprobs)};
    }
    const auto token = static_cast<TextRunnerToken>(
        loom_text_embed_row_token(embed, loom.row()));
    if (loom.stop_at_eos() &&
        (loom.ended || loom_text_embed_row_is_eos(embed, loom.row()) ||
         model_->ExtraStop(static_cast<std::int32_t>(token))))
      return {.stop = true, .token = loom.ended.value_or(token)};
    return {.token = token, .piece = PieceLocked(loom, token)};
  }

  void AdvanceLocked(LoomState& loom, TextRunnerToken token) const {
    auto* embed = model_->embed();
    // A forced token (reasoning budget) replaces whatever the host chose; the
    // next selection comes from the device.
    loom.next.reset();
    loom.snapshot.reset();
    EnsureExtentLocked(loom, 2);
    if (loom.slot->deferred < 0 &&
        static_cast<TextRunnerToken>(
            loom_text_embed_row_token(embed, loom.row())) == token) {
      model_->Run(loom_text_embed_row_decode(embed, loom.row()), "decode");
    } else {
      // A token other than the pending selection replaces it, after any
      // prompt token still deferred.
      std::vector<std::int32_t> input;
      if (loom.slot->deferred >= 0)
        input.push_back(static_cast<std::int32_t>(loom.slot->deferred));
      loom.slot->deferred = -1;
      input.push_back(static_cast<std::int32_t>(token));
      model_->Run(loom_text_embed_row_prefill(embed, loom.row(), input.data(),
                                              input.size()),
                  "advance");
    }
    // A forced token (a reasoning budget's close) joins the copy history, so
    // the answer after it can still copy.
    if (loom.history_ok && loom.history.size() == loom.slot->position)
      loom.history.push_back(static_cast<std::int32_t>(token));
    CommitLocked(loom);
  }

  // Consumes the token the host chose (SelectNext/Advance flow): the epoch
  // leaves the next logit row when the host needs it, and the host picks the
  // next selection right away, as it would after a device selection.
  void AdvanceHostedLocked(LoomState& loom, TextRunnerToken token) const {
    auto* embed = model_->embed();
    EnsureExtentLocked(loom, 2);
    sampling::SamplerState probe(*loom.snapshot);
    loom.snapshot.reset();
    probe.Accept(static_cast<sampling::TokenId>(token));
    loom.flag = NeedLocked(loom, probe.config(), probe);
    BindLocked(loom, probe.config());
    const std::uint32_t row = loom.row();
    if (loom.slot->deferred < 0) {
      const std::int32_t input = static_cast<std::int32_t>(token);
      model_->Run(loom_text_embed_decode_batch_tokens(embed, &row, 1, &input),
                  "decode");
    } else {
      const std::int32_t input[2] = {
          static_cast<std::int32_t>(loom.slot->deferred),
          static_cast<std::int32_t>(token)};
      loom.slot->deferred = -1;
      model_->Run(loom_text_embed_row_prefill(embed, row, input, 2), "advance");
    }
    CommitLocked(loom);
    if (loom.flag)
      SampleNextLocked(loom, probe);
    else
      loom.next.reset();
  }

  void CommitLocked(LoomState& loom) const {
    ++loom.generated;
    ++loom.slot->position;
  }

  // Text this token settles: decoded by the row's streaming detokenizer,
  // then read by the request's output reader into canonical markup.
  std::string PieceLocked(LoomState& loom, std::int32_t token) const {
    const std::pair<std::size_t, std::int32_t> key{loom.generated, token};
    if (loom.piece_key == key)
      return loom.piece;
    if (loom.piece_key && loom.piece_key->first == key.first)
      throw std::logic_error("loom selection changed before it was consumed");
    std::string raw(256, '\0');
    std::size_t size = 0;
    model_->Check(loom_text_embed_decoder_feed(loom.decoder, &token, 1,
                                               raw.data(), raw.size(), &size),
                  "decode");
    raw.resize(size);
    loom.tail += raw;
    if (loom.tail.size() > 160)
      loom.tail.erase(0, loom.tail.size() - 160);
    loom.piece_key = key;
    if (loom.raw_calls) {
      // A stop token's text (a request that ignores EOS) stays out, as the
      // package's reader keeps it out.
      loom.piece = IsStopToken(static_cast<std::uint32_t>(token)) ? ""
                   : respell_mistral_ ? loom.respell.Feed(raw)
                                      : raw;
      loom.produced = true;
      return loom.piece;
    }
    loom.piece = OutputLocked(loom, raw, false);
    // The prompt opened reasoning and the model closed it at once: the
    // output reader consumed the close as framing, so restore it for
    // Gufo's parser, which reads this response as reasoning until a close.
    if (!loom.emitted && !loom.piece.empty()) {
      loom.emitted = true;
      if (loom.reasoning && !loom.piece.starts_with("<think>") &&
          loom.piece.find("</think>") == std::string::npos)
        loom.piece.insert(0, "</think>");
    }
    loom.produced = true;
    if (close_tokens_.empty() && loom.context != nullptr)
      LearnCloseLocked(loom.context->request);
    // Track reasoning from the canonical markers the output reader emits.
    const auto open = loom.piece.rfind("<think>");
    const auto close = loom.piece.rfind("</think>");
    if (open != std::string::npos || close != std::string::npos)
      loom.reasoning = open != std::string::npos &&
                       (close == std::string::npos || open > close);
    if (loom.reasoning)
      ++loom.reasoning_tokens;
    if (loom.context != nullptr && loom.context->stream_calls)
      RawCallsLocked(loom, raw.size());
    return loom.piece;
  }

  // Where the last `marker` in the response's tail starts, when this token
  // (the tail's last `size` bytes) completed it.
  static std::size_t Completed(const LoomState& loom, std::string_view marker,
                               std::size_t size) {
    if (marker.empty())
      return std::string::npos;
    const auto at = loom.tail.rfind(marker);
    const auto begin = loom.tail.size() - std::min(size, loom.tail.size());
    return at != std::string::npos && at + marker.size() > begin
               ? at
               : std::string::npos;
  }

  // Hands the response to Gufo's parser at its first native call marker
  // outside reasoning: the marker and everything after it stream raw. The
  // package's reader withholds call syntax, including a marker's first
  // tokens before it is complete, so nothing of it was streamed yet; a
  // reasoning block the reader left open is closed first. With a trigger
  // (ScannedFormat), the call is known once the trigger completes, and the
  // raw text starts at the opener before it, past only the function name; a
  // header longer than the tail keeps the package's parser.
  void RawCallsLocked(LoomState& loom, std::size_t size) const {
    const auto opened = Completed(loom, think_open_, size);
    const auto closed = Completed(loom, think_end_, size);
    if (opened != std::string::npos || closed != std::string::npos)
      loom.raw_reasoning = opened != std::string::npos &&
                           (closed == std::string::npos || opened > closed);
    auto at =
        Completed(loom, raw_trigger_.empty() ? raw_calls_ : raw_trigger_, size);
    if (loom.raw_reasoning || at == std::string::npos)
      return;
    if (!raw_trigger_.empty()) {
      const auto trigger = at;
      at = trigger == 0 ? std::string::npos
                        : loom.tail.rfind(raw_calls_, trigger - 1);
      if (at == std::string::npos ||
          loom.tail.find('<', at + raw_calls_.size()) < trigger)
        return;
    }
    if (loom.reasoning) {
      loom.piece += "</think>";
      loom.reasoning = false;
    }
    // A reader that let the marker through in this token released it already.
    const std::string_view calls = std::string_view(loom.tail).substr(at);
    if (std::string_view(loom.piece).ends_with(calls))
      loom.piece.resize(loom.piece.size() - calls.size());
    // Only the control token opens a call: a marker spelled by several
    // ordinary tokens is prose, and stays as written.
    const bool control = calls.size() <= size;
    loom.piece += respell_mistral_ && control ? loom.respell.Feed(calls)
                                              : std::string(calls);
    loom.emitted = true;
    loom.raw_calls = true;
  }

  std::string OutputLocked(LoomState& loom, std::string_view raw,
                           bool final) const {
    if (loom.context == nullptr || loom.flushed)
      return std::string(raw);
    std::string text(raw.size() + kTextBuffer, '\0');
    std::size_t size = 0;
    model_->Check(loom_text_embed_output_feed(loom.context->request, raw.data(),
                                              raw.size(), final, text.data(),
                                              text.size(), &size),
                  "read output");
    text.resize(size);
    return text;
  }

  // Copy drafts: when the request's committed tokens and its pending
  // selection `anchor` repeat an earlier stretch of its context
  // (speculative::PromptLookup's rules: 12 tokens, 24 for sampled requests,
  // fewer where the last accepted copy left off), up to `limit` of the tokens
  // that followed it are written to `drafts`. The device verifies them in
  // place of the package drafter's proposals. Returns their count; `start` is
  // their source.
  std::uint32_t CopyLocked(LoomState& loom, std::int32_t anchor, bool sampled,
                           std::size_t limit, std::int32_t* drafts,
                           std::size_t* start) const {
    if (!loom.history_ok)
      return 0;
    if (loom.history.size() != loom.slot->position) {
      // A step outside DecodeBatch's device path (host sampling, a forced
      // token) consumed tokens the history did not see.
      loom.history_ok = false;
      return 0;
    }
    loom.history.push_back(anchor);
    if (limit == 0 || !loom.lookup.Step(loom.slot->position))
      return 0;  // a request's first step copies nothing
    using Lookup = speculative::PromptLookup<std::int32_t>;
    loom.lookup.Extend(loom.history, sampled);
    const auto match = loom.lookup.Find(
        loom.history, {},
        sampled ? Lookup::kSampledMinMatch : Lookup::kMinMatch);
    if (match.length == 0)
      return 0;
    const std::size_t have =
        std::min(limit, loom.lookup.IndexedTokens() - match.start);
    std::uint32_t n = 0;
    for (; n < have; ++n) {
      const std::int32_t token = loom.history[match.start + n];
      if (IsStopToken(static_cast<std::uint32_t>(token)))
        break;  // a stop is never kept as a draft
      drafts[n] = token;
    }
    *start = match.start;
    return n;
  }

  // Ends the response when the next selection is EOS or the token budget is
  // spent: releases withheld text and the parsed tool calls.
  void FinishLocked(LoomState& loom, ext::TextDecodeStep& step,
                    std::size_t remaining) const {
    if (loom.context == nullptr || loom.flushed || step.selections.empty())
      return;
    auto* embed = model_->embed();
    const bool eos = loom.next
                         ? loom.next->stop
                         : loom.stop_at_eos() &&
                               (loom.ended ||
                                loom_text_embed_row_is_eos(embed, loom.row()) ||
                                model_->ExtraStop(loom_text_embed_row_token(
                                    embed, loom.row())));
    const bool spent = step.selections.size() >= remaining;
    if (!eos && !spent)
      return;
    // Raw calls were streamed whole; Gufo's parser reads them.
    if (loom.raw_calls) {
      // The start of a Mistral header the model never completed is text; one
      // the token limit cut is dropped, as below.
      if (eos)
        step.selections.back().piece += loom.respell.Take();
      loom.flushed = true;
      return;
    }
    std::string tail = OutputLocked(loom, {}, true);
    auto* request = loom.context->request;
    std::string json;
    const bool parsed =
        Sized(json, [&](char* out, std::size_t capacity, std::size_t* size) {
          return loom_text_embed_output_tools(request, eos ? 0 : 1, out,
                                              capacity, size);
        });
    if (parsed && !json.empty()) {
      // A request without calls gets them as text; Mistral's syntax is
      // respelled for the host's parser only, never for a client.
      const bool native =
          scanned_syntax_ && (loom.context->stream_calls ||
                              !(respell_mistral_ || scanned_syntax_->tagged));
      tail += native ? WriteCalls(*scanned_syntax_, json)
                     : ToolMarkup(json, qwen_calls_);
    } else if (!parsed || eos) {
      // The package's reader withheld call syntax its parser rejected or
      // found no call in (a marker spelled in prose, a malformed call): the
      // text stays content, as Gufo's own parsers keep an unparsable block.
      // A call cut by the token limit is dropped, as the package drops it.
      const std::string why =
          parsed ? "no tool call" : loom_text_embed_error(model_->embed());
      std::string withheld;
      if (Sized(withheld,
                [&](char* out, std::size_t capacity, std::size_t* size) {
                  return loom_text_embed_output_withheld(request, out, capacity,
                                                         size);
                }) &&
          !withheld.empty()) {
        ext::Host{}.Log(ext::LogLevel::kWarn, "loom",
                        "withheld tool syntax did not parse (" + why +
                            "); returned as content");
        tail += withheld;
      }
    }
    loom.flushed = true;
    step.selections.back().piece += tail;
  }

  // Reads a size-query call's text into `text`: `call(out, capacity, size)`
  // reports the full size and copies only when it fits. False when the call
  // failed.
  template<class Call>
  static bool Sized(std::string& text, Call&& call) {
    std::size_t size = 0;
    text.assign(kTextBuffer, '\0');
    if (call(text.data(), text.size(), &size) != 0)
      return false;
    if (size > text.size()) {
      text.assign(size, '\0');
      if (call(text.data(), text.size(), &size) != 0 || size > text.size())
        return false;
    }
    text.resize(size);
    return true;
  }

  // Grows the row's reservation before a step that consumes `step` tokens.
  void EnsureExtentLocked(LoomState& loom, std::uint64_t step) const {
    auto* embed = model_->embed();
    const std::uint64_t position =
        loom_text_embed_row_position(embed, loom.row()) +
        (loom.slot->deferred >= 0 ? 1 : 0);
    const std::uint64_t context = max_context_;
    if (position + step <= loom_text_embed_row_extent(embed, loom.row()))
      return;
    const std::uint64_t extent =
        std::min<std::uint64_t>(context, position + step + kExtentSlack);
    if (position + step > extent)
      throw std::length_error("loom row reached the context capacity");
    if (!ReserveLocked([&] {
          return loom_text_embed_row_extend(embed, loom.row(), extent);
        }))
      throw cache::ResourceExhausted();
    // The reservation restarted the request; bind its sampling again.
    loom.bound.clear();
  }

  // The package's reasoning close marker: render an earlier turn with known
  // reasoning and answer, and read what the chat program puts between them.
  std::vector<std::int32_t> DiscoverReasoningClose() const {
    static constexpr std::string_view kThought = "Q7reasoning9";
    static constexpr std::string_view kAnswer = "Q7answer9";
    for (const bool trailing_user : {false, true}) {
      ext::ChatRequest request;
      request.messages.emplace_back(ext::ChatRole::kUser, "Hi.");
      request.messages.emplace_back(ext::ChatRole::kAssistant,
                                    std::string(kAnswer), std::string(),
                                    std::string(kThought));
      if (trailing_user)
        request.messages.emplace_back(ext::ChatRole::kUser, "Thanks.");
      request.reasoning.enabled = true;
      try {
        const auto body = Body(request);
        std::lock_guard lock(model_->mutex());
        std::vector<std::int32_t> tokens(model_->info().context_capacity);
        std::size_t count = 0;
        if (loom_text_embed_chat_prepare(model_->embed(), body.data(),
                                         body.size(), tokens.data(),
                                         tokens.size(), &count, nullptr) != 0)
          continue;
        tokens.resize(count);
        const std::string text = DecodeTokens(tokens);
        const auto thought = text.find(kThought);
        const auto answer = text.find(kAnswer);
        if (thought == std::string::npos || answer == std::string::npos ||
            answer <= thought + kThought.size())
          continue;
        const std::string close = text.substr(
            thought + kThought.size(), answer - thought - kThought.size());
        std::vector<std::int32_t> close_tokens(close.size() + 16);
        std::size_t close_count = 0;
        if (close.find_first_not_of(" \t\r\n") == std::string::npos ||
            loom_text_embed_tokenize(model_->embed(), close.data(),
                                     close.size(), 1, close_tokens.data(),
                                     close_tokens.size(), &close_count) != 0)
          continue;
        close_tokens.resize(close_count);
        return close_tokens;
      } catch (const std::exception&) {
      }
    }
    // Templates that drop earlier reasoning: compare the generation prompt
    // with thinking on (it ends open) and off (it adds the close).
    try {
      std::string rendered[2];
      for (int on = 0; on < 2; ++on) {
        ext::ChatRequest request;
        request.messages.emplace_back(ext::ChatRole::kUser, "Hi.");
        request.reasoning.enabled = on == 1;
        const auto body = Body(request);
        std::lock_guard lock(model_->mutex());
        std::vector<std::int32_t> tokens(model_->info().context_capacity);
        std::size_t count = 0;
        if (loom_text_embed_chat_prepare(model_->embed(), body.data(),
                                         body.size(), tokens.data(),
                                         tokens.size(), &count, nullptr) != 0)
          return {};
        tokens.resize(count);
        rendered[on] = DecodeTokens(tokens);
      }
      const std::string& off = rendered[0];
      const std::string& on = rendered[1];
      if (on.size() >= off.size() || off.compare(0, on.size(), on) != 0)
        return {};
      const std::string close = off.substr(on.size());
      if (close.find("</") == std::string::npos &&
          close.find("<|") == std::string::npos)
        return {};
      std::lock_guard lock(model_->mutex());
      std::vector<std::int32_t> close_tokens(close.size() + 16);
      std::size_t close_count = 0;
      if (loom_text_embed_tokenize(model_->embed(), close.data(), close.size(),
                                   1, close_tokens.data(), close_tokens.size(),
                                   &close_count) != 0)
        return {};
      close_tokens.resize(close_count);
      return close_tokens;
    } catch (const std::exception&) {
    }
    return {};
  }

  // Takes the model's own reasoning close from a response that reached its
  // answer: the framing the package's output reader consumed in between.
  void LearnCloseLocked(loom_text_embed_request_t* request) const {
    if (request == nullptr)
      return;
    std::string close(kTextBuffer, '\0');
    std::size_t size = 0;
    if (loom_text_embed_output_close(request, close.data(), close.size(),
                                     &size) != 0 ||
        size == 0)
      return;
    close.resize(size);
    std::vector<std::int32_t> tokens(close.size() + 16);
    std::size_t count = 0;
    if (loom_text_embed_tokenize(model_->embed(), close.data(), close.size(), 1,
                                 tokens.data(), tokens.size(), &count) != 0 ||
        count == 0)
      return;
    tokens.resize(count);
    close_tokens_ = std::move(tokens);
    can_close_ = true;
  }

  // Packages whose templates show neither a reasoning close nor a way to turn
  // reasoning off (they always reason): learn the close from one short greedy
  // generation at load.
  void ProbeReasoningClose() {
    ext::ChatRequest request;
    request.messages.emplace_back(ext::ChatRole::kUser,
                                  "What is 2+2? Answer briefly.");
    request.reasoning.enabled = true;
    std::string body;
    try {
      body = Body(request);
    } catch (const std::exception&) {
      return;
    }
    std::lock_guard lock(model_->mutex());
    auto* embed = model_->embed();
    std::vector<std::int32_t> tokens(model_->info().context_capacity);
    std::size_t count = 0;
    loom_text_embed_request_t* handle = nullptr;
    if (loom_text_embed_chat_prepare(embed, body.data(), body.size(),
                                     tokens.data(), tokens.size(), &count,
                                     &handle) != 0)
      return;
    loom_text_embed_decoder_t* decoder = nullptr;
    constexpr std::size_t kProbeTokens = 768;
    const std::uint64_t extent = std::min<std::uint64_t>(
        model_->info().context_capacity, count + kProbeTokens + 1);
    if (loom_text_embed_decoder_open(embed, &decoder) == 0 &&
        count + kProbeTokens < model_->info().context_capacity &&
        loom_text_embed_row_begin(embed, 0, handle, extent, 1) == 0) {
      if (loom_text_embed_row_prefill(embed, 0, tokens.data(), count) == 0) {
        std::string raw(256, '\0'), text(256 + kTextBuffer, '\0');
        for (std::size_t i = 0; i < kProbeTokens && close_tokens_.empty();
             ++i) {
          if (loom_text_embed_row_is_eos(embed, 0))
            break;
          const std::int32_t token = loom_text_embed_row_token(embed, 0);
          std::size_t size = 0, out = 0;
          if (loom_text_embed_decoder_feed(decoder, &token, 1, raw.data(),
                                           raw.size(), &size) != 0 ||
              loom_text_embed_output_feed(handle, raw.data(), size, 0,
                                          text.data(), text.size(), &out) != 0)
            break;
          LearnCloseLocked(handle);
          if (!close_tokens_.empty() ||
              loom_text_embed_row_decode(embed, 0) != 0)
            break;
        }
      }
      loom_text_embed_row_end(embed, 0);
      loom_text_embed_row_reset(embed, 0);
    }
    loom_text_embed_decoder_free(decoder);
    loom_text_embed_request_free(handle);
  }

  // Forces the reasoning close once the request's budget is spent.
  bool CloseReasoningLocked(LoomState& loom, ext::TextDecodeStep& step,
                            std::size_t remaining) const {
    if (loom.context == nullptr || !loom.context->reasoning_budget ||
        loom.budget_closed || !loom.reasoning ||
        loom.reasoning_tokens < *loom.context->reasoning_budget)
      return false;
    loom.budget_closed = true;
    for (const auto token : close_tokens_) {
      if (step.selections.size() >= remaining)
        break;
      const auto forced = static_cast<TextRunnerToken>(token);
      step.selections.push_back(
          {.token = forced, .piece = PieceLocked(loom, forced)});
      AdvanceLocked(loom, forced);
    }
    FinishLocked(loom, step, remaining);
    return true;
  }

  std::shared_ptr<LoomModel> model_;
  // --context, at most the package's own context.
  std::uint32_t max_context_;
  std::uint32_t rows_;
  std::uint32_t width_;
  // Guarded by the model mutex; learned from output when templates hide it.
  mutable std::vector<std::int32_t> close_tokens_;
  // close_tokens_ is set: prompts are prepared without the model mutex, under
  // which a response can still teach the runner its close.
  mutable std::atomic<bool> can_close_{false};
  std::size_t ram_cache_bytes_{0};
  std::optional<ImageLayout> images_;
  loom_text_embed_memory_t memory_{};
  // Logits load only: the model's own call syntax and reasoning markers, and
  // whether grammars may run around its reasoning at all.
  NativeDialect native_;
  bool reasoning_ok_{false};
  // Guarded by the model mutex: whether copy drafts pay for this package.
  mutable CopyGate copy_gate_;
  // Calls Gufo parses raw (Qwen XML or Hermes): the marker that starts one,
  // empty for other dialects; whether they are Qwen XML; the raw reasoning
  // markers around them.
  std::string raw_calls_;
  bool qwen_calls_{false};
  // A scanned format (kScannedFormats): the dialect the host parses calls
  // with, their syntax, and the header part that tells a call (empty: the
  // opener does).
  std::string dialect_id_;
  std::string raw_trigger_;
  std::optional<Syntax> scanned_syntax_;
  // The raw text's control tokens are respelled for the host (MistralRespell).
  bool respell_mistral_{false};
  std::string think_open_;
  std::string think_end_;
  // Whether the log already said what this load does not enforce (WarnOnce).
  mutable std::atomic<bool> unenforced_grammar_{false};
  mutable std::atomic<bool> unenforced_controls_{false};
  mutable std::atomic<bool> unenforced_budget_{false};
  // Prompt tokens per prefill epoch while other sessions decode, below the
  // package's own capacity: an epoch cannot be split, so they wait for all of
  // it. About 1 s on Qwen4 35B-A3B and 1.5 s on NemoChonk Nano (gfx1151).
  static constexpr std::size_t kSharedPassTokens = 4096;
  // Whether recently prepared prompts end inside reasoning, by the SHA-256 of
  // their chat body (InitialOutputState). Under a mutex of its own, taken
  // last, so that asking does not wait for an epoch.
  static constexpr std::size_t kRecentPrompts = 32;
  mutable std::mutex recent_reasoning_mutex_;
  mutable std::vector<std::pair<BodyDigest, bool>> recent_reasoning_;

  // Device bytes of the KV pool's pages.
  [[nodiscard]] std::uint64_t KvBytes() const {
    return memory_.block_size
               ? memory_.state_tokens / memory_.block_size * memory_.page_bytes
               : 0;
  }

  // Device bytes beside the KV pool. A fixed pool is committed at load, so it
  // is part of what Loom reports; the elastic one image mode uses is not yet.
  [[nodiscard]] std::uint64_t WeightsBytes() const {
    return images_ ? memory_.device_bytes
                   : memory_.device_bytes -
                         std::min(memory_.device_bytes, KvBytes());
  }

  // Host bytes the RAM tier may hold as images: --ram-cache, or room for a
  // few full-context images.
  [[nodiscard]] std::size_t ImageCacheBytes() const {
    if (ram_cache_bytes_ > 0)
      return ram_cache_bytes_;
    const std::size_t pages =
        (model_->info().context_capacity + images_->block_size - 1) /
        images_->block_size;
    return std::clamp<std::size_t>(
        4 * (images_->private_bytes() + pages * images_->page_bytes),
        std::size_t{1} << 30, std::size_t{16} << 30);
  }
};

std::shared_ptr<ext::TextModelRunner> CreateLoomRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  try {
    auto model = std::make_shared<LoomModel>(options);
    return std::make_shared<LoomRunner>(
        std::move(model), options.max_context,
        !options.disk_cache.directory.empty(),
        options.ram_cache.enabled ? options.ram_cache.capacity_bytes : 0);
  } catch (const std::exception& exception) {
    if (error != nullptr)
      *error = exception.what();
    return nullptr;
  }
}

}  // namespace
}  // namespace gufo::loom

void loom_text_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_loom::kProvider_loom_text);
  registry.AddTextProvider({
      .id = "loom-text",
      .probe = &gufo::loom::ProbeLoomText,
      .create = &gufo::loom::CreateLoomRunner,
  });
  // Every loom-fun package installs by its repository.
  registry.AddModelSource({
      .owner = std::string(gufo::loom::source::kOwner),
      .provider = "loom-text",
      .resolve =
          [](std::string_view repo, const gufo::ext::ModelSourceHub& hub) {
            return gufo::loom::source::Resolve(repo, hub,
                                               gufo::loom::kRuntimeSdk);
          },
  });
}

void loom_register(gufo::ext::Registry& registry) {
  (void)registry;
  // Host-side, before any runner exists (ToolDialect's lifetime rule).
  gufo::loom::RegisterScannedFormats(
      std::make_index_sequence<gufo::loom::kScannedFormats.size()>());
}
