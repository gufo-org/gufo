#pragma once

// The TP=2 pair harness shared by the tp_executor_test sources.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/runtime/constraint/constraint_error.hpp"
#include "src/runtime/lora/lora_leases.hpp"
#include "src/serving/text/response_format.hpp"
#include "src/serving/text/tp_bulk.hpp"
#include "src/serving/text/tp_control.hpp"
#include "src/serving/text/tp_executor.hpp"
#include "src/serving/text/tp_executor_detail.hpp"
#include "tests/runtime/cache/fake_adapter.hpp"
#include "tests/serving/text/fake_cache_resources.hpp"
#include "tests/support/test_main.hpp"
#include "tests/support/text/text_generation_scheduler.hpp"
namespace {

using gufo::server::ChatRequest;
using gufo::server::TextDecodeSelection;
using gufo::server::TextDecodeStep;
using gufo::server::TextExecutionPlan;
using gufo::server::TextExecutionPlanKind;
using gufo::server::TextGenerationBackend;
using gufo::server::TextGenerationScheduler;
using gufo::server::TextModelRunner;
using gufo::server::TextPrefillStep;
using gufo::server::TextRequestMetadata;
using gufo::server::TextRunnerCapabilities;
using gufo::server::TextRunnerDescriptor;
using gufo::server::TextRunnerPool;
using gufo::server::TextRunnerResourceClaim;
using gufo::server::TextRunnerState;
using gufo::server::TextRunnerToken;
using gufo::server::TpBulkKind;
using gufo::server::TpBulkSocket;
using gufo::server::TpCallScope;
using gufo::server::TpControlChannel;
using gufo::server::TpControlCommand;
using gufo::server::TpControlCommandKind;
using gufo::server::TpControlConfig;
using gufo::server::TpControlInstructionSink;
using gufo::server::TpControlResponse;
using gufo::server::TpExecutor;
using gufo::server::TpInstruction;
using gufo::server::TpInstructionOp;
using gufo::server::TpInstructionSink;
using gufo::server::TpMirroredRunner;
using gufo::server::TpRequestContext;
using FinishReason = TextGenerationBackend::FinishReason;

inline void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    std::exit(1);
  }
}

/// Loopback options for both ranks; rank 0 binds an ephemeral port.
inline gufo::server::TpLinkOptions LinkOptions() {
  gufo::server::TpLinkOptions options;
  options.bind_address = "127.0.0.1";
  options.host = "127.0.0.1";
  options.token.assign(32, 'e');
  options.pair_timeout = std::chrono::seconds(5);
  options.load_timeout = std::chrono::seconds(5);
  options.proof_timeout = std::chrono::seconds(2);
  return options;
}

/// Rank 1's disk-load read-ahead in Pair: `--load-read-ahead N`, else the
/// executor's default.
inline std::optional<std::size_t> LoadReadAhead() {
  const auto arguments = gufo::test::Arguments();
  for (std::size_t i = 1; i + 1 < arguments.size(); ++i) {
    if (std::string_view(arguments[i]) == "--load-read-ahead") {
      return std::stoul(arguments[i + 1]);
    }
  }
  return std::nullopt;
}

constexpr std::size_t kVocab = 32;
constexpr TextRunnerToken kEos = 0;
constexpr TextRunnerToken kThinkOpen = 30;
constexpr TextRunnerToken kThinkClose = 31;

/// One model call and what it produced, as a comparable line.
using CallLog = std::vector<std::string>;

struct ToyOptions {
  bool mtp{false};
  bool cache{false};
  /// Fail the next private-state capture or load, like a failed transfer.
  bool fail_capture_once{false};
  bool fail_restore_once{false};
  /// Row bytes the cache can retain; small values force eviction.
  std::size_t cache_row_bytes{std::size_t{1} << 24};
  /// The architecture the runner's adapter names; missing: the cache asks HIP.
  std::optional<std::string> device_arch;
  std::function<void()> capture_hook;
  /// Runs before every prefill chunk.
  std::function<void()> prefill_hook;
  /// Runs before every multi-token cycle; a batch fails only the member
  /// whose cycle threw.
  std::function<void()> decode_hook;
  /// Runs before every advance.
  std::function<void()> advance_hook;
  /// The widest prefill pass, like a width a runner derives from its free
  /// memory: the ranks may differ.
  std::size_t prefill_chunk{3};
  /// PlanPrefill reports `prefill_chunk` as the pass width, which
  /// PrefillPlanned applies.
  bool plan_prefill{false};
  /// Capture checkpoints inside a prefill pass, on a pair too.
  bool in_pass{false};
  /// Prefill continues a prompt exactly only from multiples of this.
  std::size_t prefill_alignment{1};
  /// Widest batched plan offered; one offers only serial steps. With `mtp`,
  /// multi-token steps are batched too.
  std::size_t width{1};
  /// The draft count a greedy multi-token batch chooses on this rank, like
  /// Flash-Next's timing-based choice: the ranks may choose differently.
  std::optional<std::uint32_t> batch_plan;
  /// The draft count a multi-token step plans, as PlanDecodeStep reports it;
  /// none plans nothing, as a runner without TP2 plans does.
  std::optional<std::uint32_t> step_plan{2};
  /// Rank-1 faults: shift the greedy choice once, at this sequence length.
  std::optional<std::size_t> diverge_at;
  /// Rank-1 fault: report one extra draft in the next multi-token step.
  bool extra_draft_once{false};
  /// Rank-1 fault: refuse to rebuild a request's prompt context.
  bool fail_context_decode{false};
  /// Offer structured output. No toy piece is JSON, so a constraint refuses
  /// every token.
  bool constraint{false};
  /// With `constraint`: tokens kThinkOpen and kThinkClose spell the default
  /// reasoning delimiters, so a grammar that leaves room for an opener
  /// accepts kThinkOpen first.
  bool think_pieces{false};
  /// SelectNext throws on a state without logits: after a reuse or a reset,
  /// until a prefill completes the prompt or a token advances.
  bool select_needs_logits{false};
  /// Reported instead of the capabilities the options above imply.
  std::optional<TextRunnerCapabilities> capabilities;
  /// Commit cache backing as a production runner does, recording the size:
  /// rank 0's cache then sizes its backing, and rank 1 its store from it.
  bool commit_backing{false};
  /// The retained snapshot capacity this rank reports, which is also its
  /// cache ceiling: ranks on hosts with different free memory differ.
  std::size_t retained_bytes{std::size_t{1} << 25};
  /// Each byte of a text or of a chat's messages is a token. Otherwise a text
  /// is one token and chats are not rendered.
  bool byte_tokens{false};
  /// Chats begin in reasoning, which kThinkClose ends, and take a reasoning
  /// budget.
  bool reasons{false};
  /// Expose a ToyLoraCapability on TextLora().
  bool lora{false};
  /// Throw sampling::NonfiniteLogits when an adapted forward runs with
  /// |scale| >= this threshold.
  std::optional<float> nonfinite_lora_scale;
};

/// A toy "image": it shifts every logit of the sequence that sees it, and its
/// shade is its cache identity.
struct ToyContext final : gufo::server::TextPromptContext {
  explicit ToyContext(std::uint8_t shade) : shade(shade) {
    cache_identity = {shade};
  }
  std::uint8_t shade;
};

class ToyRunner;

/// The cache adapter of one rank, with injected transfer faults.
class ToyAdapter final : public gufo::cache::testing::FakeAdapter {
public:
  ToyAdapter(ToyOptions& options, std::function<void()> on_invalidate)
      : FakeAdapter(64),
        options_(options),
        on_invalidate_(std::move(on_invalidate)) {}
  [[nodiscard]] std::optional<std::string> DeviceArch() const override {
    return options_.device_arch;
  }
  /// Resets come from the cache or a state; both are the same model call.
  bool Invalidate(gufo::cache::Slot& slot) noexcept override {
    try {
      on_invalidate_();
    } catch (...) {
    }
    return FakeAdapter::Invalidate(slot);
  }
  gufo::cache::Completion CapturePrivatePiece(
      const gufo::cache::Slot& slot, gufo::cache::ComponentId id,
      std::size_t offset, std::span<std::byte> bytes,
      gufo::cache::Stream& stream) override {
    if (offset == 0) {
      if (options_.capture_hook)
        options_.capture_hook();
      if (std::exchange(options_.fail_capture_once, false))
        FailNextTransfer();
    }
    return FakeAdapter::CapturePrivatePiece(slot, id, offset, bytes, stream);
  }
  gufo::cache::Completion LoadPrivatePiece(
      gufo::cache::Slot& slot, gufo::cache::ComponentId id, std::size_t offset,
      std::span<const std::byte> bytes, gufo::cache::Stream& stream) override {
    if (offset == 0 && std::exchange(options_.fail_restore_once, false))
      FailNextTransfer();
    return FakeAdapter::LoadPrivatePiece(slot, id, offset, bytes, stream);
  }

private:
  ToyOptions& options_;
  std::function<void()> on_invalidate_;
};

class ToyState final : public TextRunnerState {
public:
  ToyState(const ToyRunner* owner, ToyAdapter& adapter, gufo::cache::Slot& slot,
           std::size_t id)
      : owner_(owner), adapter(adapter), slot(slot), id_(id) {}
  void Invalidate() noexcept override;
  void SetCancellationCheck(const CancellationCheck&) override;

  std::vector<TextRunnerToken> tokens;
  /// Boundaries the last PrefillKeeping kept.
  std::vector<std::size_t> kept;
  bool has_logits{false};
  /// The bound context's shade, zero without one.
  std::uint8_t shade{0};
  /// Installed LoRA effect, zero for stock.
  int lora_shift{0};
  float lora_scale{0.0F};
  std::size_t id() const { return id_; }

private:
  const ToyRunner* owner_;

public:
  ToyAdapter& adapter;
  gufo::cache::Slot& slot;

private:
  std::size_t id_;
};

/// A deterministic model whose next token depends on the whole sequence, so
/// any divergence between the ranks changes later tokens too.
class ToyRunner final : public TextModelRunner,
                        public gufo::ext::experimental::TpTextRunner,
                        public gufo::ext::TextLoraCapability {
public:
  explicit ToyRunner(ToyOptions options) : options_(options) {}
  DeviceProbeStatus probe_status{DeviceProbeStatus::kUsable};
  DeviceProbeStatus PollDevice() const override { return probe_status; }
  bool DeviceUsable() const override {
    return probe_status != DeviceProbeStatus::kLost;
  }

  CallLog Log() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return log_;
  }
  void Record(std::string line) const {
    const std::lock_guard<std::mutex> lock(mutex_);
    log_.push_back(std::move(line));
  }
  void FailNextRestore() { options_.fail_restore_once = true; }
  std::size_t prefill_calls() const { return prefill_calls_.load(); }
  std::size_t select_calls() const { return select_calls_.load(); }
  /// The greedy token after `tokens`, without counting a select.
  TextRunnerToken GreedyAfter(
      const std::vector<TextRunnerToken>& tokens) const {
    const auto logits = Logits(tokens, 0);
    return static_cast<TextRunnerToken>(std::ranges::max_element(logits) -
                                        logits.begin());
  }
  std::size_t cancellation_checks() const { return cancellation_checks_; }
  struct ToyLoraHandle final : gufo::hip::DeviceLoraHandle {
    int offset{0};
  };
  [[nodiscard]] gufo::ext::TextLoraCapability* TextLora() override {
    return options_.lora ? this : nullptr;
  }
  gufo::ext::TextLoraRegistration Register(const std::string& path) override {
    return MakeToyAdapter(path, gufo::ext::TextAdapterKind::kLora);
  }
  gufo::ext::TextLoraRegistration RegisterSteering(
      const std::string& path, gufo::ext::TextAdapterKind kind) override {
    return MakeToyAdapter(path, kind);
  }
  void Install(TextRunnerState& state,
               std::shared_ptr<const gufo::ext::TextLoraSelection> selection)
      const override {
    auto& target = Toy(state);
    int shift = 0;
    float max_scale = 0.0F;
    if (selection != nullptr) {
      for (const auto& term : *selection) {
        const auto* handle =
            dynamic_cast<const ToyLoraHandle*>(term.handle.get());
        Require(handle != nullptr, "toy LoRA handle expected");
        shift +=
            handle->offset * static_cast<int>(std::lround(term.scale * 100.0F));
        max_scale = std::max(max_scale, std::abs(term.scale));
      }
    }
    if (!target.tokens.empty() && shift != target.lora_shift) {
      (void)target.adapter.Invalidate(target.slot);
      target.tokens.clear();
      target.has_logits = false;
    }
    target.lora_shift = shift;
    target.lora_scale = max_scale;
    Record("lora s" + std::to_string(target.id()) + " " +
           std::to_string(shift));
  }
  [[nodiscard]] std::string TpModelIdentity() const override { return "toy"; }
  /// Unlike the base runner, so that a wrapper that forgets it shows.
  bool EnforcesToolArguments(
      const gufo::ext::ChatRequest& request) const override {
    return request.tools.empty();
  }
  void CountCancellationCheck() const { ++cancellation_checks_; }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {.model_id = "toy",
            .state_abi = "toy-v1",
            .max_context = 256,
            .capabilities =
                options_.capabilities
                    ? *options_.capabilities
                    : TextRunnerCapabilities{
                          .incremental_prefill = true,
                          .final_token_advance_required = false,
                          .incremental_text_is_exact = true,
                          .multi_token_decode = options_.mtp,
                          .batched_multi_token_decode =
                              options_.mtp && options_.width > 1,
                          .batched_multi_token_decode_max_width =
                              options_.mtp ? options_.width : 0,
                          .prefix_reuse = options_.cache,
                          .in_pass_checkpoint = options_.in_pass,
                          .prefill_alignment = options_.prefill_alignment,
                          .max_in_pass_checkpoints = 4,
                      },
            .scheduling = {.pass_tokens = 512}};
  }
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    return {.resident_weights_bytes = 0,
            .state_capacity_bytes = 8 * 64,
            .per_request_state_bytes = 64,
            .temporary_scratch_bytes = 0,
            .retained_snapshot_capacity_bytes = options_.retained_bytes,
            .requires_device_runtime_lock = true};
  }
  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= options_.width; ++width) {
      plans.push_back(
          {.kind = TextExecutionPlanKind::kBatched, .physical_width = width});
    }
    return plans;
  }
  [[nodiscard]] std::shared_ptr<const gufo::sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    if (!options_.constraint)
      return TextModelRunner::BuildConstraintVocabulary();
    const bool think = options_.think_pieces;
    return std::make_shared<const gufo::sampling::ConstraintVocabulary>(
        static_cast<std::uint32_t>(kVocab), [think](std::uint32_t id) {
          const auto token = static_cast<TextRunnerToken>(id);
          return gufo::sampling::ConstraintVocabulary::Piece{
              .text = think && token == kThinkOpen    ? "<think>"
                      : think && token == kThinkClose ? "</think>"
                                                      : Piece(token)};
        });
  }
  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    if (options_.byte_tokens) {
      std::vector<TextRunnerToken> tokens;
      for (const unsigned char byte : text)
        tokens.push_back(byte % kVocab);
      return tokens;
    }
    return {static_cast<TextRunnerToken>(text.size())};
  }
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    if (!options_.byte_tokens)
      return std::nullopt;
    std::string text;
    for (const auto& message : request.messages)
      text += message.content;
    return Tokenize(text);
  }
  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest&) const override {
    return "toy rendered prompt";
  }
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const auto token : tokens) {
      text += Piece(token);
    }
    return text;
  }
  [[nodiscard]] gufo::ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return options_.reasons ? gufo::ext::InitialOutputState::kReasoning
                            : TextModelRunner::InitialOutputState(request);
  }
  [[nodiscard]] gufo::ext::ReasoningTags ReasoningBudgetTags() const override {
    if (!options_.reasons)
      return TextModelRunner::ReasoningBudgetTags();
    return {"<think>", "</think>", {"</think>"}};
  }
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override {
    if (!options_.reasons)
      return TextModelRunner::TokenizeControl(text);
    return {text == "<think>" ? kThinkOpen : kThinkClose};
  }
  static std::string Piece(TextRunnerToken token) {
    return " t" + std::to_string(token) + ";";
  }
  [[nodiscard]] std::unique_ptr<gufo::server::ComponentCacheResources>
  CreateComponentCacheResources(gufo::cache::ResourceLedger& ledger,
                                std::size_t) const override {
    auto resources = gufo::server::testing::MakeFakeCacheResources(
        ledger,
        std::make_unique<ToyAdapter>(options_, [this] { Record("reset"); }),
        {.private_blocks = 512,
         .row_backing_bytes = 1024,
         .total_row_bytes = options_.cache_row_bytes});
    if (options_.commit_backing) {
      resources->commit_backing = [this](std::size_t bytes) {
        committed_backing_.store(bytes);
      };
    }
    return resources;
  }
  /// What the cache committed as backing (`commit_backing`), or zero.
  [[nodiscard]] std::size_t CommittedBacking() const {
    return committed_backing_.load();
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      gufo::cache::Adapter& adapter, gufo::cache::Slot& slot) const override {
    std::size_t id = 0;
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      id = slot_ids_.try_emplace(&slot, slot_ids_.size()).first->second;
    }
    auto state = std::make_unique<ToyState>(
        this, dynamic_cast<ToyAdapter&>(adapter), slot, id);
    Recall(*state);
    return state;
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t) const override {
    Recall(Toy(state));
  }
  /// Like Flash-Next's vision prompt: a different context resets a state that
  /// holds a sequence.
  void SetPromptContext(TextRunnerState& state,
                        std::shared_ptr<const gufo::server::TextPromptContext>
                            context) const override {
    const auto* toy = dynamic_cast<const ToyContext*>(context.get());
    if (context != nullptr && toy == nullptr) {
      throw std::invalid_argument("toy prompt context expected");
    }
    auto& target = Toy(state);
    const std::uint8_t shade = toy != nullptr ? toy->shade : 0;
    if (shade == 0 && target.shade == 0) {
      return;
    }
    if (!target.tokens.empty() && shade != target.shade) {
      (void)target.adapter.Invalidate(target.slot);
      target.tokens.clear();
    }
    target.shade = shade;
    // Rank 0's cache binds a fresh state where rank 1 clears its own, so only
    // a context that reaches the model is a call both ranks must make.
    if (shade != 0) {
      Record("context s" + std::to_string(target.id()) + " " +
             std::to_string(shade));
    }
  }
  [[nodiscard]] std::vector<std::uint8_t> EncodePromptContext(
      const gufo::server::TextPromptContext& context) const override {
    return {dynamic_cast<const ToyContext&>(context).shade};
  }
  [[nodiscard]] std::shared_ptr<const gufo::server::TextPromptContext>
  DecodePromptContext(std::span<const std::uint8_t> bytes) const override {
    if (options_.fail_context_decode || bytes.size() != 1) {
      throw std::invalid_argument("injected prompt context failure");
    }
    return std::make_shared<ToyContext>(bytes[0]);
  }
  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    Require(std::ranges::equal(Toy(state).tokens, prefix),
            "reused prefix equals state");
    Toy(state).has_logits = false;
    Record("reuse " + std::to_string(prefix.size()));
  }
  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    return PrefillPass(state, prompt, offset, max_input_tokens,
                       options_.prefill_chunk);
  }
  [[nodiscard]] std::optional<std::uint32_t> PlanPrefill(
      TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
      std::size_t) const override {
    if (!options_.plan_prefill)
      return std::nullopt;
    return static_cast<std::uint32_t>(options_.prefill_chunk);
  }
  [[nodiscard]] TextPrefillStep PrefillPlanned(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::uint32_t plan) const override {
    return PrefillPass(state, prompt, offset, max_input_tokens, plan);
  }
  [[nodiscard]] bool TpInPassCheckpoints() const override {
    return options_.in_pass;
  }
  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState&, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::size_t boundary) const override {
    const auto end =
        offset + std::min({max_input_tokens, prompt.size() - offset,
                           options_.prefill_chunk});
    return options_.in_pass && boundary > offset && boundary < end
               ? std::optional<std::size_t>(0)
               : std::nullopt;
  }
  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::span<const std::size_t> boundaries,
      const InPassConsumer& consume) const override {
    const auto step =
        PrefillKeeping(state, prompt, offset, max_input_tokens, boundaries);
    for (std::size_t i = 0; i < boundaries.size(); ++i)
      ReadPrefillCapture(state, i, [&] { consume(i); });
    return step;
  }
  [[nodiscard]] TextPrefillStep PrefillKeeping(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::span<const std::size_t> boundaries) const override {
    Toy(state).kept.assign(boundaries.begin(), boundaries.end());
    for (const auto boundary : boundaries)
      Record("keep " + std::to_string(boundary));
    return PrefillPass(state, prompt, offset, max_input_tokens,
                       options_.prefill_chunk);
  }
  /// Shows the slot as it was at the boundary, then as it is now again.
  void ReadPrefillCapture(TextRunnerState& state, std::size_t index,
                          const std::function<void()>& read) const override {
    auto& toy = Toy(state);
    const auto rows = std::span<const TextRunnerToken>(toy.tokens);
    const auto show = [&](std::span<const TextRunnerToken> shown) {
      (void)toy.adapter.FakeAdapter::Invalidate(toy.slot);
      toy.adapter.Append(toy.slot, shown, shown);
    };
    show(rows.first(toy.kept.at(index)));
    read();
    show(rows);
  }
  [[nodiscard]] TextPrefillStep PrefillPass(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::size_t width) const {
    if (options_.prefill_hook)
      options_.prefill_hook();
    auto& toy = Toy(state);
    if (options_.nonfinite_lora_scale &&
        toy.lora_scale >= *options_.nonfinite_lora_scale) {
      throw gufo::sampling::NonfiniteLogits("toy adapted logits nonfinite");
    }
    if (offset != toy.tokens.size() || offset >= prompt.size()) {
      throw std::logic_error("toy prefill offset mismatch");
    }
    const auto consumed =
        std::min({max_input_tokens, prompt.size() - offset, width});
    Append(toy, prompt.subspan(offset, consumed));
    toy.has_logits = toy.tokens.size() == prompt.size();
    ++prefill_calls_;
    Record("prefill s" + std::to_string(toy.id()) + " @" +
           std::to_string(offset) + " +" + std::to_string(consumed) + "/" +
           std::to_string(prompt.size()) + " end " +
           std::to_string(state.prefill_prompt_end()));
    return {.consumed_tokens = consumed,
            .decode_ready = toy.tokens.size() == prompt.size()};
  }
  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state,
      gufo::sampling::SamplerState& sampler) const override {
    auto& toy = Toy(state);
    ++select_calls_;
    if (options_.select_needs_logits && !toy.has_logits) {
      throw std::logic_error("toy state has no logits");
    }
    const auto logits = Logits(toy.tokens, toy.shade, toy.lora_shift);
    const auto token = static_cast<TextRunnerToken>(sampler.Sample(logits));
    if (token == kEos) {
      return {.stop = true, .token = token};
    }
    return {.stop = false,
            .token = token,
            .piece = options_.reasons && token == kThinkClose ? "</think>"
                                                              : Piece(token)};
  }
  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (options_.advance_hook)
      options_.advance_hook();
    auto& toy = Toy(state);
    if (options_.nonfinite_lora_scale &&
        toy.lora_scale >= *options_.nonfinite_lora_scale) {
      throw gufo::sampling::NonfiniteLogits("toy adapted logits nonfinite");
    }
    Append(toy, std::span(&token, 1));
    Record("advance s" + std::to_string(toy.id()) + " " +
           std::to_string(token));
  }
  void AdvanceBatch(std::span<const gufo::server::TextRunnerAdvance> advances)
      const override {
    if (advances.size() > 1) {
      Record("batch " + std::to_string(advances.size()));
    }
    TextModelRunner::AdvanceBatch(advances);
  }
  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      gufo::sampling::SamplerState& sampler) const override {
    if (!options_.mtp || max_tokens < 2) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    return Cycle(state, max_tokens, sampler, 3);
  }
  [[nodiscard]] std::optional<std::uint32_t> PlanDecodeStep(
      TextRunnerState&, std::size_t max_tokens,
      const gufo::sampling::SamplerState&, std::size_t) const override {
    if (!options_.mtp || max_tokens < 2) {
      return std::nullopt;
    }
    return options_.step_plan;
  }
  [[nodiscard]] TextDecodeStep DecodeStepPlanned(
      TextRunnerState& state, std::size_t max_tokens,
      gufo::sampling::SamplerState& sampler,
      std::uint32_t plan) const override {
    if (!options_.mtp || max_tokens < 2) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    return Cycle(state, max_tokens, sampler, plan + 1);
  }
  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const gufo::server::TextRunnerDecode> decodes) const override {
    return DecodeBatchPlanned(decodes, PlanDecodeBatch(decodes), {});
  }
  [[nodiscard]] std::optional<std::uint32_t> PlanDecodeBatch(
      std::span<const gufo::server::TextRunnerDecode> decodes) const override {
    if (decodes.size() < 2 || !options_.mtp ||
        std::ranges::any_of(decodes, [](const auto& decode) {
          return decode.sampler.get().config().uses_random_sampling();
        })) {
      return std::nullopt;
    }
    return options_.batch_plan;
  }
  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatchPlanned(
      std::span<const gufo::server::TextRunnerDecode> decodes,
      std::optional<std::uint32_t> plan,
      std::span<const std::uint32_t> member_plans) const override {
    if (decodes.size() < 2 || !options_.mtp) {
      return TextModelRunner::DecodeBatch(decodes);
    }
    Record("decode batch " + std::to_string(decodes.size()) + " plan " +
           (plan.has_value() ? std::to_string(*plan) : std::string("own")));
    std::vector<TextDecodeStep> steps;
    for (std::size_t index = 0; index < decodes.size(); ++index) {
      const auto& decode = decodes[index];
      const auto drafts = index < member_plans.size()
                              ? std::optional(member_plans[index])
                              : plan;
      TextDecodeStep step;
      try {
        step =
            Cycle(decode.state.get(), decode.max_tokens, decode.sampler.get(),
                  drafts.has_value() ? *drafts + 1 : 3);
      } catch (...) {
        step = TextDecodeStep{};
        step.failure = std::current_exception();
        steps.push_back(std::move(step));
        continue;
      }
      step.execution_plan = {.kind = TextExecutionPlanKind::kBatched,
                             .physical_width = decodes.size()};
      steps.push_back(std::move(step));
    }
    return steps;
  }
  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return dynamic_cast<const ToyState&>(state).tokens.size();
  }

private:
  /// One multi-token cycle of at most `limit` tokens.
  TextDecodeStep Cycle(TextRunnerState& state, std::size_t max_tokens,
                       gufo::sampling::SamplerState& sampler,
                       std::size_t limit) const {
    if (options_.decode_hook)
      options_.decode_hook();
    auto& toy = Toy(state);
    if (options_.nonfinite_lora_scale &&
        toy.lora_scale >= *options_.nonfinite_lora_scale) {
      throw gufo::sampling::NonfiniteLogits("toy adapted logits nonfinite");
    }
    TextDecodeStep step;
    std::string produced;
    // Like Flash-Next: draw on a working copy, leave a deferred draw for the
    // next call when sampling at random, and publish the draw state back.
    gufo::sampling::SamplerState working = sampler;
    for (std::size_t i = 0; i < std::min(max_tokens, limit); ++i) {
      const auto token = static_cast<TextRunnerToken>(
          working.Sample(Logits(toy.tokens, toy.shade, toy.lora_shift)));
      if (token == kEos) {
        step.stop = true;
        break;
      }
      Append(toy, std::span(&token, 1));
      step.selections.push_back({.token = token, .piece = Piece(token)});
      produced += " " + std::to_string(token);
    }
    if (!step.stop && sampler.config().uses_random_sampling()) {
      working.DeferSample(
          working.Sample(Logits(toy.tokens, toy.shade, toy.lora_shift)));
      produced += " deferred";
    }
    sampler.CopyDrawStateFrom(working);
    step.draft_tokens = limit;
    step.draft_accepted_tokens =
        step.selections.empty() ? 0 : step.selections.size() - 1;
    if (options_.extra_draft_once) {
      options_.extra_draft_once = false;
      ++step.draft_tokens;
    }
    Record("decode s" + std::to_string(toy.id()) + " max" +
           std::to_string(max_tokens) + produced);
    return step;
  }
  static ToyState& Toy(TextRunnerState& state) {
    return dynamic_cast<ToyState&>(state);
  }
  /// Advances the sequence and the slot's rows together.
  static void Append(ToyState& toy, std::span<const TextRunnerToken> rows) {
    toy.has_logits = true;
    toy.adapter.Append(toy.slot, rows, rows);
    toy.tokens.insert(toy.tokens.end(), rows.begin(), rows.end());
    const std::lock_guard<std::mutex> lock(FrontierMutex());
    Frontiers()[toy.adapter.RecurrentHash(toy.slot)] = toy.tokens;
  }
  /// The slot's state decides the sequence, as restored rows do for a model.
  static void Recall(ToyState& toy) {
    const std::lock_guard<std::mutex> lock(FrontierMutex());
    const auto found = Frontiers().find(toy.adapter.RecurrentHash(toy.slot));
    toy.tokens = found == Frontiers().end() ? std::vector<TextRunnerToken>{}
                                            : found->second;
  }
  /// Shared across runners: a restart must recall what the disk restores.
  static std::mutex& FrontierMutex() {
    static std::mutex mutex;
    return mutex;
  }
  static std::unordered_map<std::uint64_t, std::vector<TextRunnerToken>>&
  Frontiers() {
    static std::unordered_map<std::uint64_t, std::vector<TextRunnerToken>> map;
    return map;
  }
  static gufo::ext::TextLoraRegistration MakeToyAdapter(
      const std::string& path, gufo::ext::TextAdapterKind kind) {
    const auto slash = path.find_last_of("/\\");
    const std::string_view base =
        slash == std::string::npos ? std::string_view(path)
                                   : std::string_view(path).substr(slash + 1);
    gufo::crypto::Sha256Hasher hasher;
    const std::string_view prefix =
        kind == gufo::ext::TextAdapterKind::kLora ? "toy-lora:" : "toy-steer:";
    hasher.Update(
        {reinterpret_cast<const std::uint8_t*>(prefix.data()), prefix.size()});
    hasher.Update(
        {reinterpret_cast<const std::uint8_t*>(base.data()), base.size()});
    const auto digest = hasher.Finish();
    constexpr char kHex[] = "0123456789abcdef";
    std::string fingerprint;
    fingerprint.reserve(64);
    for (const auto byte : digest) {
      fingerprint.push_back(kHex[byte >> 4]);
      fingerprint.push_back(kHex[byte & 0xf]);
    }
    auto handle = std::make_shared<ToyLoraHandle>();
    handle->offset = static_cast<int>(digest[0] % 7) + 1;
    const bool steering = kind != gufo::ext::TextAdapterKind::kLora;
    return {.handle = std::move(handle),
            .fingerprint = std::move(fingerprint),
            .alpha = steering ? 0.0F : 4.0F,
            .ranks = steering ? std::vector<std::uint32_t>{}
                              : std::vector<std::uint32_t>{4},
            .kind = kind};
  }
  std::vector<float> Logits(const std::vector<TextRunnerToken>& tokens,
                            std::uint8_t shade, int lora_shift = 0) const {
    std::size_t sum = std::size_t{shade} * 5 +
                      static_cast<std::size_t>(std::abs(lora_shift)) * 11 +
                      (lora_shift < 0 ? 3U : 0U);
    for (const auto token : tokens) {
      sum += token;
    }
    // Never EOS unless the sequence is long, so budgets decide most lengths.
    std::size_t peak = (sum * 7 + tokens.size() * 3) % (kVocab - 1) + 1;
    if (tokens.size() >= 40) {
      peak = kEos;
    }
    if (options_.diverge_at == tokens.size()) {
      options_.diverge_at.reset();
      peak = peak % (kVocab - 1) + 1;
    }
    std::vector<float> logits(kVocab);
    for (std::size_t i = 0; i < kVocab; ++i) {
      logits[i] = -0.25F * static_cast<float>(i > peak ? i - peak : peak - i);
    }
    return logits;
  }

  mutable ToyOptions options_;
  mutable std::mutex mutex_;
  mutable CallLog log_;
  mutable std::unordered_map<const gufo::cache::Slot*, std::size_t> slot_ids_;
  mutable std::atomic<std::size_t> prefill_calls_{0};
  mutable std::atomic<std::size_t> committed_backing_{0};
  mutable std::atomic<std::size_t> select_calls_{0};
  mutable std::atomic<std::size_t> cancellation_checks_{0};
};

inline void ToyState::Invalidate() noexcept {
  (void)adapter.Invalidate(slot);
  tokens.clear();
  has_logits = false;
}

inline void ToyState::SetCancellationCheck(const CancellationCheck&) {
  owner_->CountCancellationCheck();
}

/// Rank 0 with the real scheduler, rank 1 with an executor, and the channel
/// between them. Both ranks hold `sessions` states.
class Pair {
public:
  /// With `disk`, rank 0's cache persists there, and rank 1's store keeps its
  /// halves under `disk`/rank1. With `peer_budget`, rank 1 sizes its store
  /// from rank 0's committed backing, as serving does.
  Pair(ToyOptions rank0_options, ToyOptions rank1_options,
       std::size_t sessions = 1, std::filesystem::path disk = {},
       std::uint64_t disk_bytes = 1U << 22, bool peer_budget = false,
       gufo::ext::TextLoraOptions lora0 = {},
       gufo::ext::TextLoraOptions lora1 = {},
       std::shared_ptr<TpCallScope> scope0 = {},
       std::shared_ptr<TpCallScope> scope1 = {})
      : inner0_(std::make_shared<ToyRunner>(rank0_options)),
        runner1_(std::make_shared<ToyRunner>(rank1_options)) {
    if (!lora0.files.empty()) {
      registry0_ =
          std::make_shared<gufo::server::TextLoraRegistry>(*inner0_, lora0);
    }
    if (!lora1.files.empty()) {
      registry1_ =
          std::make_shared<gufo::server::TextLoraRegistry>(*runner1_, lora1);
    }
    auto options = LinkOptions();
    std::string server_error;
    std::string client_error;
    const auto listener = gufo::server::TpBind(options, &server_error);
    Require(listener != gufo::net::kInvalidSocket, "bind: " + server_error);
    options.port = gufo::net::LocalPort(listener);
    std::thread connector(
        [&] { client_ = TpControlChannel::Connect(options, &client_error); });
    server_ = TpControlChannel::Accept(listener, options, &server_error);
    connector.join();
    Require(server_ != nullptr && client_ != nullptr,
            "channel pair: " + server_error + client_error);
    TpControlConfig rank0{
        .rank = 0,
        .world_size = 2,
        .max_context = 256,
        .sessions = static_cast<std::uint32_t>(sessions),
        .lora_count = registry0_ != nullptr
                          ? static_cast<std::uint32_t>(registry0_->size())
                          : 0,
        .lora_identity = registry0_ != nullptr ? registry0_->StartupIdentity()
                                               : std::array<std::uint8_t, 32>{},
    };
    TpControlConfig rank1 = rank0;
    rank1.rank = 1;
    rank1.lora_count = registry1_ != nullptr
                           ? static_cast<std::uint32_t>(registry1_->size())
                           : 0;
    rank1.lora_identity = registry1_ != nullptr
                              ? registry1_->StartupIdentity()
                              : std::array<std::uint8_t, 32>{};
    bool server_ok = false;
    bool client_ok = false;
    std::thread handshake(
        [&] { client_ok = client_->Handshake(rank1, &client_error); });
    server_ok = server_->Handshake(rank0, &server_error);
    handshake.join();
    Require(server_ok && client_ok,
            "handshake: " + server_error + client_error);

    broker_ =
        std::make_shared<gufo::server::TpResponseBroker>(server_, sessions + 8);
    sink_ = std::make_shared<TpControlInstructionSink>(server_, broker_);
    std::shared_ptr<TpBulkSocket> bulk0, bulk1;
    std::string bulk_error;
    Require(TpBulkSocket::Pair(&bulk0, &bulk1, &bulk_error), bulk_error);
    // Rank 1 says hello on the bulk connection, which the mirrored runner
    // reads.
    gufo::cache::TpPeerStoreOptions store;
    if (!disk.empty()) {
      store.disk_directory = disk / "rank1";
      store.disk_bytes = disk_bytes;
    }
    // With a peer budget, rank 1 waits for rank 0's cache, as on two hosts.
    std::thread executor_load([&] {
      executor_ = std::make_unique<TpExecutor>(
          runner1_, sessions, bulk1, std::move(scope1), std::move(store),
          LoadReadAhead(), peer_budget,
          gufo::server::TpLinkOptions{}.load_timeout, registry1_);
    });
    if (!peer_budget) {
      executor_load.join();
    }
    mirrored_ = std::make_shared<TpMirroredRunner>(inner0_, sink_, bulk0,
                                                   options, std::move(scope0));
    std::optional<gufo::server::TextRunnerDiskCacheOptions> disk_options;
    if (!disk.empty()) {
      disk_options = gufo::server::TextRunnerDiskCacheOptions{
          .directory = disk, .capacity_bytes = disk_bytes};
    }
    // As serving does, rank 0's automatic cache size stays within what rank
    // 1's store can hold.
    std::function<std::size_t()> limit;
    if (peer_budget) {
      limit = [mirrored = mirrored_, timeout = options.load_timeout] {
        return mirrored->PeerCacheCeiling(timeout);
      };
    }
    pool_ = std::make_shared<TextRunnerPool>(
        mirrored_, sessions, std::move(disk_options),
        gufo::server::TextRunnerRamCacheOptions{}, std::move(limit));
    if (peer_budget) {
      mirrored_->SendCacheBudget();
      mirrored_->AwaitPeer(options.load_timeout);
      executor_load.join();
    }
    scheduler_ = std::make_shared<TextGenerationScheduler>(pool_);
    worker_ = std::thread([this] { Work(); });
  }

  ~Pair() {
    scheduler_.reset();
    pool_.reset();
    broker_->FailAll("test finished");
    server_.reset();
    client_->Interrupt();
    if (worker_.joinable())
      worker_.join();
    // As in serving, rank 0 goes first, so rank 1 applies its releases.
    sink_.reset();
    mirrored_.reset();
    executor_.reset();
  }

  /// Stops as serving does after rank 0's goodbye: rank 0's cache goes
  /// first, posting its last notices, then rank 0 closes its bulk connection
  /// and the worker loop ends; rank 1 then finishes its store within `bound`
  /// (FinishPeerStore's result).
  bool StopGracefully(std::chrono::milliseconds bound) {
    scheduler_.reset();
    pool_.reset();
    mirrored_->EndBulk();
    broker_->FailAll("test finished");
    server_.reset();
    client_->Interrupt();
    worker_.join();
    return executor_->FinishPeerStore(bound, /*peer_ended=*/true);
  }

  struct Outcome {
    TextGenerationBackend::Result result;
    std::string worker_error;
  };
  [[nodiscard]] gufo::cache::TpPeerStore::Stats PeerStore() const {
    return executor_->PeerStoreStats();
  }
  /// The backing each rank's cache committed: rank 0's cache, and rank 1's
  /// store.
  [[nodiscard]] std::size_t Rank0Backing() const {
    return inner0_->CommittedBacking();
  }
  [[nodiscard]] std::size_t Rank1Backing() const {
    return runner1_->CommittedBacking();
  }
  /// Waits until rank 1's store, with every write and unlink done, is as
  /// `done` asks: rank 0's notices arrive asynchronously. They follow a
  /// syncfs, which waits for everything the host has yet to write: over 10 s
  /// on a CI runner that has just built the tree.
  void WaitForPeerStore(
      const std::function<bool(const gufo::cache::TpPeerStore::Stats&)>& done,
      const std::string& what) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(40);
    while (std::chrono::steady_clock::now() < deadline) {
      if (executor_->FlushPeerStore(std::chrono::seconds(1)) &&
          done(PeerStore())) {
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const auto stats = PeerStore();
    Require(false, what + ": rank 1 holds " + std::to_string(stats.files) +
                       " of rank 0's files and " +
                       std::to_string(stats.disk_entries) + " disk entries");
  }

  /// A request that finished on rank 0 but has not ended on rank 1 yet.
  struct Open {
    std::uint64_t sequence{0};
    Outcome outcome;
  };

  /// Runs one request as serving does. `submitted` runs once the scheduler
  /// has the request.
  Outcome Run(
      std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
      gufo::sampling::SamplingConfig sampling = {},
      std::vector<std::string> stop_sequences = {},
      TextGenerationScheduler::CancellationCheck is_cancelled = {},
      bool reuse = false, std::size_t prefix = 0,
      const std::function<void()>& submitted = {},
      std::shared_ptr<const gufo::server::TextPromptContext> images = {},
      std::span<const gufo::ext::TextLoraScale> lora_scales = {}) {
    return Close(RunOpen(std::move(prompt), max_tokens, std::move(sampling),
                         std::move(stop_sequences), std::move(is_cancelled),
                         reuse, prefix, submitted, std::move(images),
                         lora_scales));
  }

  /// Runs a request on rank 0 without ending it, as when the next request
  /// arrives before rank 1's verdict on this one.
  Open RunOpen(
      std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
      gufo::sampling::SamplingConfig sampling = {},
      std::vector<std::string> stop_sequences = {},
      TextGenerationScheduler::CancellationCheck is_cancelled = {},
      bool reuse = false, std::size_t prefix = 0,
      const std::function<void()>& submitted = {},
      std::shared_ptr<const gufo::server::TextPromptContext> images = {},
      std::span<const gufo::ext::TextLoraScale> lora_scales = {}) {
    const auto sequence = next_sequence_.fetch_add(1);
    TpControlCommand begin{.sequence = sequence,
                           .max_tokens = static_cast<std::uint32_t>(max_tokens),
                           .client_id = "executor-test",
                           .sampling = sampling};
    TextRequestMetadata metadata;
    if (registry0_ != nullptr) {
      metadata.lora = registry0_->Admit(lora_scales);
      if (metadata.lora != nullptr) {
        begin.lora = metadata.lora->scales;
      }
    } else if (!lora_scales.empty()) {
      begin.lora.assign(lora_scales.begin(), lora_scales.end());
    }
    if (images != nullptr) {
      begin.prompt_context = mirrored_->EncodePromptContext(*images);
    }
    for (const auto token : prompt) {
      begin.prompt_tokens.push_back(static_cast<std::int32_t>(token));
    }
    std::string error;
    Require(broker_->RegisterPendingResponse(sequence, &error),
            "register: " + error);
    Require(server_->SendCommand(begin, &error), "begin: " + error);
    mirrored_->BeginRequest(sequence, false, !begin.lora.empty());
    metadata.prompt_context =
        std::make_shared<TpRequestContext>(sequence, std::move(images));
    metadata.cache_prompt = reuse;
    metadata.cache_prefix_tokens = prefix;
    metadata.stop_sequences = std::move(stop_sequences);
    auto request = scheduler_->Submit(std::move(prompt), max_tokens, sampling,
                                      is_cancelled, reuse, std::move(metadata));
    if (submitted) {
      submitted();
    }
    Open open{.sequence = sequence};
    try {
      open.outcome.result = request.Wait();
    } catch (const std::exception& exception) {
      open.outcome.worker_error = exception.what();
    }
    return open;
  }

  /// Ends a request on rank 1 and settles it as serving does.
  Outcome Close(Open open) {
    const auto sequence = open.sequence;
    Outcome outcome = std::move(open.outcome);
    const std::string local_error = std::move(outcome.worker_error);
    std::string error;
    Require(mirrored_->EndRequest(sequence, &error), "end: " + error);
    TpControlResponse response;
    Require(broker_->WaitForResponse(sequence, &response, &error),
            "response: " + error);
    Require(response.sequence == sequence, "response sequence");
    const bool dependencies = mirrored_->AwaitDependencies(sequence);
    mirrored_->Settle(sequence, response.error.empty() && dependencies);
    outcome.worker_error = !response.error.empty() ? response.error
                           : !dependencies
                               ? std::string("reused a rejected state")
                               : local_error;
    return outcome;
  }

  /// A reset sent between requests, as the component cache may send one.
  void ResetBetweenRequests() {
    std::string error;
    Require(sink_->Send(0, {.op = TpInstructionOp::kInvalidate, .state = 0},
                        nullptr, &error),
            "idle reset: " + error);
  }

  void RequireSameCalls(const std::string& what) const {
    const auto rank0 = inner0_->Log();
    const auto rank1 = runner1_->Log();
    if (rank0 != rank1) {
      std::fprintf(stderr, "rank 0 calls:\n");
      for (const auto& line : rank0) {
        std::fprintf(stderr, "  %s\n", line.c_str());
      }
      std::fprintf(stderr, "rank 1 calls:\n");
      for (const auto& line : rank1) {
        std::fprintf(stderr, "  %s\n", line.c_str());
      }
    }
    Require(rank0 == rank1, what + ": both ranks make the same model calls");
    Require(worker_failure_.empty(), what + ": worker " + worker_failure_);
  }

  std::size_t open_requests() const { return worker_open_.load(); }
  /// Ends a request on both ranks but never records rank 1's verdict.
  void EndWithoutVerdict(const Open& open) {
    std::string error;
    Require(mirrored_->EndRequest(open.sequence, &error), "end: " + error);
    TpControlResponse response;
    Require(broker_->WaitForResponse(open.sequence, &response, &error),
            "response: " + error);
  }

  /// Fails the next restore on the named rank.
  void FailNextRestore(bool rank0) {
    (rank0 ? inner0_ : runner1_)->FailNextRestore();
  }
  void SetDependencyGrace(std::chrono::milliseconds grace) {
    mirrored_->SetDependencyGrace(grace);
  }

  const ToyRunner& rank0() const { return *inner0_; }
  const ToyRunner& rank1() const { return *runner1_; }
  gufo::server::TextLoraRegistry* registry0() { return registry0_.get(); }

private:
  void Work() {
    const auto respond = [this](const TpControlResponse& response,
                                std::string* error) {
      // Published before a verdict leaves, so a test that has its verdict
      // sees the worker's tables as they were then.
      worker_open_ = executor_->open_requests();
      return client_->SendResponse(response, error);
    };
    for (;;) {
      TpControlCommand command;
      std::string error;
      if (!client_->ReceiveCommand(&command, &error)) {
        return;
      }
      if (!executor_->Execute(command, respond, &error)) {
        worker_failure_ = error;
        return;
      }
    }
  }

  std::shared_ptr<ToyRunner> inner0_;
  std::shared_ptr<ToyRunner> runner1_;
  std::shared_ptr<gufo::server::TextLoraRegistry> registry0_;
  std::shared_ptr<const gufo::server::TextLoraRegistry> registry1_;
  std::shared_ptr<TpControlChannel> server_;
  std::shared_ptr<TpControlChannel> client_;
  std::shared_ptr<gufo::server::TpResponseBroker> broker_;
  std::shared_ptr<TextRunnerPool> pool_;
  std::shared_ptr<TpControlInstructionSink> sink_;
  std::shared_ptr<TpMirroredRunner> mirrored_;
  std::shared_ptr<TextGenerationScheduler> scheduler_;
  std::unique_ptr<TpExecutor> executor_;
  std::thread worker_;
  std::string worker_failure_;
  std::atomic<std::size_t> worker_open_{0};
  std::atomic<std::uint64_t> next_sequence_{1};
};

/// Records rank 0's instructions and runs cache calls at once, for tests of
/// the mirrored runner alone.
class CaptureSink final : public TpInstructionSink {
public:
  struct Sent {
    std::uint64_t sequence;
    TpInstruction instruction;
  };
  void Synchronize(std::uint64_t sequence, TpInstruction instruction,
                   const std::function<void()>& local) override {
    instruction.index = next_++;
    sent.push_back({sequence, std::move(instruction)});
    local();
  }
  bool Send(std::uint64_t sequence, TpInstruction instruction,
            std::uint64_t* index, std::string*) override {
    instruction.index = next_;
    if (index != nullptr) {
      *index = next_;
    }
    ++next_;
    sent.push_back({sequence, std::move(instruction)});
    return true;
  }
  std::vector<Sent> sent;

private:
  std::uint64_t next_{0};
};

/// Accepts instructions until `refuse` is set, then fails every send, and
/// records how the runner failed the channel.
class RefusingSink final : public TpInstructionSink {
public:
  void Synchronize(std::uint64_t, TpInstruction,
                   const std::function<void()>& local) override {
    local();
  }
  bool Send(std::uint64_t, TpInstruction, std::uint64_t* index,
            std::string* error) override {
    if (index != nullptr) {
      *index = next_;
    }
    ++next_;
    if (refuse.load()) {
      *error = "injected send failure";
      return false;
    }
    return true;
  }
  void Fail(const std::string& reason) noexcept override {
    const std::lock_guard<std::mutex> lock(mutex);
    failed = reason;
  }
  std::atomic<bool> refuse{false};
  std::mutex mutex;
  std::string failed;

private:
  std::uint64_t next_{0};
};

/// Records which instruction indices had a collective scope bound.
class RecordingScope final : public TpCallScope {
public:
  bool Begin(std::uint64_t index, std::string*) override {
    Require(!bound_.has_value(), "one collective scope at a time");
    bound_ = index;
    began.push_back(index);
    return true;
  }
  bool End(std::uint64_t index, std::string*) override {
    Require(bound_ == index, "a scope ends as it began");
    bound_.reset();
    ++ended;
    return true;
  }
  void Abort(std::string reason) noexcept override {
    bound_.reset();
    aborted.push_back(std::move(reason));
  }
  std::vector<std::uint64_t> began;
  std::size_t ended{0};
  std::vector<std::string> aborted;

private:
  std::optional<std::uint64_t> bound_;
};

inline std::size_t Count(const CallLog& log, const std::string& prefix) {
  return static_cast<std::size_t>(std::count_if(
      log.begin(), log.end(),
      [&](const std::string& line) { return line.rfind(prefix, 0) == 0; }));
}

/// Holds the scheduler in its first prefill until `count` requests were
/// submitted, so they run concurrently however the threads are scheduled.
class SubmissionGate {
public:
  explicit SubmissionGate(std::size_t count) : count_(count) {}
  void Submitted() {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      ++submitted_;
    }
    condition_.notify_all();
  }
  std::function<void()> Hook() {
    return [this] {
      if (passed_.exchange(true)) {
        return;
      }
      std::unique_lock<std::mutex> lock(mutex_);
      condition_.wait(lock, [this] { return submitted_ >= count_; });
    };
  }

private:
  const std::size_t count_;
  std::mutex mutex_;
  std::condition_variable condition_;
  std::size_t submitted_{0};
  std::atomic<bool> passed_{false};
};

/// Every capability by name. A capability added to TextRunnerCapabilities
/// stops this from compiling until TP2 decides how to carry it: forward it
/// and mirror on rank 1 every call it enables, or list it in
/// kTp2CapabilityGaps. Give it its capable value in the check in main too.
inline std::vector<std::pair<std::string_view, std::size_t>> CapabilityFields(
    const TextRunnerCapabilities& capabilities) {
  const auto& [supports_vision, incremental_prefill,
               final_token_advance_required, incremental_text_is_exact,
               multi_token_decode, batched_multi_token_decode,
               batched_multi_token_decode_max_width, prefix_reuse,
               in_pass_checkpoint, partial_prefill_retention, prefill_rollback,
               prefill_alignment, max_in_pass_checkpoints,
               constrained_multi_token_decode] = capabilities;
  return {{"supports_vision", supports_vision},
          {"incremental_prefill", incremental_prefill},
          {"final_token_advance_required", final_token_advance_required},
          {"incremental_text_is_exact", incremental_text_is_exact},
          {"multi_token_decode", multi_token_decode},
          {"batched_multi_token_decode", batched_multi_token_decode},
          {"batched_multi_token_decode_max_width",
           batched_multi_token_decode_max_width},
          {"prefix_reuse", prefix_reuse},
          {"in_pass_checkpoint", in_pass_checkpoint},
          {"partial_prefill_retention", partial_prefill_retention},
          {"prefill_rollback", prefill_rollback},
          {"prefill_alignment", prefill_alignment},
          {"max_in_pass_checkpoints", max_in_pass_checkpoints},
          {"constrained_multi_token_decode", constrained_multi_token_decode}};
}

/// Capabilities TP2 turns off because rank 1 cannot mirror them yet. Each is
/// a way a TP2 pair falls behind one host; closing one removes it here.
constexpr std::array<std::string_view, 3> kTp2CapabilityGaps{
    "in_pass_checkpoint",  // PrefillThrough: an in-pass prompt checkpoint
    "prefill_rollback",    // a prefill interrupted mid-pass and rolled back
    "constrained_multi_token_decode",  // unplanned grammar-forced runs
};

/// A mirrored runner alone, for tests of what it sends: rank 1's executor only
/// says hello. Its states come from the cache resources, as the pool's do.
class Direct {
public:
  explicit Direct(
      std::shared_ptr<ToyRunner> inner,
      std::shared_ptr<TpInstructionSink> sink = std::make_shared<CaptureSink>(),
      std::shared_ptr<TpCallScope> scope = {}) {
    std::shared_ptr<TpBulkSocket> bulk0, bulk1;
    std::string error;
    Require(TpBulkSocket::Pair(&bulk0, &bulk1, &error), error);
    executor_ = std::make_unique<TpExecutor>(
        std::make_shared<ToyRunner>(ToyOptions{}), 1, bulk1);
    runner = std::make_shared<TpMirroredRunner>(
        std::move(inner), std::move(sink), bulk0, LinkOptions(), scope);
  }
  std::unique_ptr<TextRunnerState> NewState() {
    if (resources_ == nullptr) {
      resources_ = runner->CreateComponentCacheResources(ledger_, 0);
    }
    slots_.push_back(resources_->adapter->CreateSlot(guard_));
    return runner->BindComponentState(*resources_->adapter, *slots_.back());
  }

private:
  class NoBorrowers final : public gufo::cache::MutationGuard {
    void BeforeOverwrite(gufo::cache::ComponentId, gufo::cache::Rows,
                         gufo::cache::Rows) override {}
    void BeforeRelease(gufo::cache::ComponentId, gufo::cache::Rows,
                       gufo::cache::Rows) noexcept override {}
  };
  std::unique_ptr<TpExecutor> executor_;

public:
  std::shared_ptr<TpMirroredRunner> runner;

private:
  gufo::cache::ResourceLedger ledger_{
      gufo::cache::ResourceLimits{std::size_t{1} << 40, std::size_t{1} << 40,
                                  std::size_t{1} << 40, std::size_t{1} << 40}};
  std::unique_ptr<gufo::server::ComponentCacheResources> resources_;
  NoBorrowers guard_;
  std::vector<std::unique_ptr<gufo::cache::Slot>> slots_;
};

/// An executor driven by hand. Rank 0's end of its bulk connection reads
/// nothing and closes once rank 1 said hello, as when rank 0 goes away, so the
/// executor does not wait for rank 0's last releases when it ends.
inline std::unique_ptr<TpExecutor> HandExecutor(
    std::shared_ptr<ToyRunner> runner, std::size_t states,
    std::shared_ptr<TpCallScope> scope = {}) {
  std::shared_ptr<TpBulkSocket> bulk0, bulk1;
  std::string error;
  Require(TpBulkSocket::Pair(&bulk0, &bulk1, &error), error);
  auto executor = std::make_unique<TpExecutor>(
      std::move(runner), states, std::move(bulk1), std::move(scope));
  bulk0->Shutdown();
  return executor;
}

inline gufo::sampling::SamplingConfig Sampled() {
  gufo::sampling::SamplingConfig config;
  config.temperature = 0.9F;
  config.seed = 42;
  // History matters only with a penalty, so this also checks that rank 1's
  // sampler accepts the same tokens as rank 0's.
  config.repeat_penalty = 1.3F;
  return config;
}

const std::vector<TextRunnerToken> prompt{5, 9, 13, 17, 21, 3, 8};
const std::vector<TextRunnerToken> other{2, 4, 6, 8, 10, 12, 14};

}  // namespace
