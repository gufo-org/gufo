#include "src/families/qwen/qwen4exp_engine/runner.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/component_cache_resources.hpp"
#include "gufo/ext/experimental/admission_query.hpp"
#include "gufo/ext/experimental/device_lora.hpp"
#include "gufo/ext/gguf_identity.hpp"
#include "gufo/ext/host.hpp"
#include "gufo/ext/host_budget.hpp"
#include "gufo/ext/sha256.hpp"
#include "src/ext/text_tp.hpp"
#include "src/families/qwen/control_tokens/control_tokens.hpp"
#include "src/families/qwen/qwen4exp_engine/continuation_adapter.hpp"
#include "src/families/qwen/qwen4exp_engine/continuation_identity.hpp"
#include "src/families/qwen/qwen4exp_engine/distributed/rdma_communicator.hpp"
#include "src/families/qwen/qwen4exp_engine/distributed/tp_communicator.hpp"
#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/stages.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/families/qwen/text/chat_template.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/families/qwen/vision/encoder.hpp"
#include "src/families/qwen/vision/image_cache.hpp"
#include "src/families/qwen/vision/prompt.hpp"

namespace gufo::models::qwen4exp {
namespace {

using namespace gufo::ext;

using Qwen4expModel = models::qwen4exp::Model;
using Qwen4expSession = models::qwen4exp::Session;

std::vector<std::int32_t> Qwen4expEngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const auto token : tokens) {
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

template<typename State, typename Tokens>
bool EndsTurn(const State& state, const Tokens& tokens, int token) {
  return state.stop_at_eos() && tokens.IsStopToken(token);
}

// Cache backing diagnostics (transfer resources, backing growth and limits)
// go to the process log under the cache component, as before the extension
// migration.
[[nodiscard]] inline hip::ComponentCacheHooks HipComponentCacheHooks() {
  return {
      [] { return ext::HostSnapshotCeilingBytes(); },
      [](std::string_view message) { server::Logger::Warn("cache", message); },
      [](std::string_view message) { server::Logger::Info("cache", message); }};
}

struct QwenImageContext final : TextPromptContext {
  explicit QwenImageContext(
      std::shared_ptr<const models::qwen::vision::Prompt> image_prompt)
      : prompt(std::move(image_prompt)) {
    cache_identity = prompt->cache_identity;
    for (const auto& image : prompt->images) {
      const auto identity = prompt->IdentityForPrefix(image.grid.offset);
      cache_prefixes.push_back(
          {image.grid.offset, {identity.begin(), identity.end()}});
    }
  }
  [[nodiscard]] std::shared_ptr<const TextPromptContext> Realigned(
      std::span<const TextRunnerToken> tokens, std::size_t common,
      std::size_t seam, std::size_t aligned_seam) const override {
    auto moved = models::qwen::vision::Realign(*prompt, tokens, common, seam,
                                               aligned_seam);
    if (!moved)
      return nullptr;
    return std::make_shared<QwenImageContext>(
        std::make_shared<const models::qwen::vision::Prompt>(
            std::move(*moved)));
  }
  std::shared_ptr<const models::qwen::vision::Prompt> prompt;
};

tokenization::ChatTemplateOptions QwenChatOptions(
    const ChatRequest& request, std::uint32_t max_context,
    tokenization::QwenChatDialect dialect) {
  auto options = tokenization::ResolveQwenChatOptions(
      request.reasoning, request.add_vision_id, dialect);
  // gufo #285: the rendered prompt may be as long as the context can hold.
  options.max_output_bytes =
      tokenization::RenderedPromptBoundBytes(max_context);
  return options;
}

// The text before tokenization. An image renders as its one placeholder, not
// the visual tokens Prepare expands it into. Template errors are request
// errors, as in Prepare.
std::optional<std::string> RenderQwenPrompt(
    const ChatRequest& request, std::uint32_t max_context,
    tokenization::QwenChatDialect dialect) {
  std::string error;
  auto rendered = tokenization::QwenChatTemplate::Render(
      request.messages,
      request.tool_choice == ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools},
      QwenChatOptions(request, max_context, dialect), &error);
  if (!rendered)
    throw std::invalid_argument(error);
  return rendered;
}

std::optional<std::size_t> CountQwenPromptTokens(
    const ChatRequest& request, const tokenization::QwenTokenizer& tokenizer,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    std::uint32_t max_context, tokenization::QwenChatDialect dialect,
    models::qwen::vision::ImageCache& image_cache) {
  const auto options = QwenChatOptions(request, max_context, dialect);
  const auto tools =
      request.tool_choice == ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools};
  if (std::ranges::none_of(request.messages,
                           [](const auto& m) { return !m.images.empty(); })) {
    const auto tokens = tokenization::QwenChatTemplate::RenderAndTokenize(
        tokenizer, request.messages, tools, options);
    if (!tokens)
      return std::nullopt;
    return tokens->size();
  }
  return models::qwen::vision::Prepare(
             tokenizer, request.messages, tools, options,
             encoder ? encoder->identity() : std::string_view{},
             std::numeric_limits<std::int32_t>::max(),
             request.cache_prompt ? &image_cache : nullptr)
      .tokens.size();
}

TextPreparedPrompt PrepareQwenPrompt(
    const ChatRequest& request, const tokenization::QwenTokenizer& tokenizer,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    std::uint32_t max_context, tokenization::QwenChatDialect dialect,
    models::qwen::vision::ImageCache& image_cache) {
  const bool has_images = std::ranges::any_of(
      request.messages, [](const auto& m) { return !m.images.empty(); });
  const auto options = QwenChatOptions(request, max_context, dialect);
  auto prompt = std::make_shared<models::qwen::vision::Prompt>(
      models::qwen::vision::Prepare(
          tokenizer, request.messages,
          request.tool_choice == ChatRequest::ToolChoice::kNone
              ? std::span<const tokenization::ChatTool>{}
              : std::span<const tokenization::ChatTool>{request.tools},
          options,
          encoder && has_images ? encoder->identity() : std::string_view{},
          max_context, request.cache_prompt ? &image_cache : nullptr));
  const auto cache_prefix = prompt->stable_prefix_tokens;
  const auto shared_prefix = prompt->shared_prefix_tokens;
  if (prompt->images.empty())
    return {std::move(prompt->tokens), {}, cache_prefix, shared_prefix};
  if (!encoder)
    throw std::invalid_argument(
        "image input requires a matching --mmproj BF16 sidecar");
  auto tokens = prompt->tokens;
  return {std::move(tokens), std::make_shared<QwenImageContext>(prompt),
          cache_prefix, shared_prefix};
}

std::shared_ptr<const models::qwen::vision::Prompt> QwenPrompt(
    const std::shared_ptr<const TextPromptContext>& context) {
  if (!context)
    return {};
  const auto* image = dynamic_cast<const QwenImageContext*>(context.get());
  if (!image)
    throw std::invalid_argument("invalid Qwen prompt context");
  return image->prompt;
}

// A Qwen image context for a TP2 peer: the prompt's tokens, RoPE layout,
// resized pixels and cache identities, so the peer encodes the same images.
constexpr std::uint32_t kQwenImageContextFormat = 1;

std::vector<std::uint8_t> EncodeQwenImageContext(
    const TextPromptContext& context) {
  const auto* image = dynamic_cast<const QwenImageContext*>(&context);
  if (image == nullptr || image->prompt == nullptr)
    throw std::invalid_argument("invalid Qwen prompt context");
  const auto& prompt = *image->prompt;
  std::vector<std::uint8_t> out;
  const auto u32 = [&](std::uint64_t value) {
    if (value > std::numeric_limits<std::uint32_t>::max())
      throw std::invalid_argument("Qwen prompt context is too large");
    for (unsigned shift = 0; shift < 32; shift += 8)
      out.push_back(static_cast<std::uint8_t>(value >> shift));
  };
  const auto bytes = [&](std::span<const std::uint8_t> value) {
    u32(value.size());
    out.insert(out.end(), value.begin(), value.end());
  };
  const auto grid = [&](const models::qwen::vision::ImageGrid& value) {
    u32(value.offset);
    u32(value.height);
    u32(value.width);
  };
  u32(kQwenImageContextFormat);
  bytes(prompt.cache_identity);
  bytes({reinterpret_cast<const std::uint8_t*>(prompt.encoder_identity.data()),
         prompt.encoder_identity.size()});
  u32(prompt.stable_prefix_tokens);
  u32(prompt.shared_prefix_tokens);
  u32(prompt.tokens.size());
  for (const auto token : prompt.tokens)
    u32(token);
  u32(prompt.rope.images.size());
  for (const auto& value : prompt.rope.images)
    grid(value);
  u32(prompt.images.size());
  for (const auto& value : prompt.images) {
    if (value.pixels == nullptr)
      throw std::invalid_argument("Qwen prompt context image has no pixels");
    grid(value.grid);
    out.insert(out.end(), value.prefix_identity.begin(),
               value.prefix_identity.end());
    u32(value.pixels->width);
    u32(value.pixels->height);
    bytes(value.pixels->pixels);
  }
  return out;
}

std::shared_ptr<const TextPromptContext> DecodeQwenImageContext(
    std::span<const std::uint8_t> bytes, std::uint32_t max_context) {
  std::size_t offset = 0;
  const auto span = [&](std::size_t size) {
    if (bytes.size() - offset < size)
      throw std::invalid_argument("Qwen prompt context is truncated");
    const auto result = bytes.subspan(offset, size);
    offset += size;
    return result;
  };
  const auto u32 = [&]() {
    const auto raw = span(4);
    std::uint32_t value = 0;
    for (unsigned shift = 0, i = 0; shift < 32; shift += 8, ++i)
      value |= std::uint32_t{raw[i]} << shift;
    return value;
  };
  const auto grid = [&]() {
    models::qwen::vision::ImageGrid value;
    value.offset = u32();
    value.height = u32();
    value.width = u32();
    return value;
  };
  if (u32() != kQwenImageContextFormat)
    throw std::invalid_argument("Qwen prompt context format is unknown");
  auto prompt = std::make_shared<models::qwen::vision::Prompt>();
  const auto identity = span(u32());
  prompt->cache_identity.assign(identity.begin(), identity.end());
  const auto encoder = span(u32());
  prompt->encoder_identity.assign(encoder.begin(), encoder.end());
  prompt->stable_prefix_tokens = u32();
  prompt->shared_prefix_tokens = u32();
  const auto token_count = u32();
  if (token_count == 0 || token_count > max_context ||
      prompt->stable_prefix_tokens > token_count ||
      prompt->shared_prefix_tokens > token_count)
    throw std::invalid_argument("Qwen prompt context tokens are invalid");
  prompt->tokens.resize(token_count);
  for (auto& token : prompt->tokens)
    token = u32();
  const auto rope_count = u32();
  if (rope_count > token_count)
    throw std::invalid_argument("Qwen prompt context layout is invalid");
  prompt->rope.images.resize(rope_count);
  for (auto& value : prompt->rope.images)
    value = grid();
  prompt->rope.Validate(max_context);
  const auto image_count = u32();
  if (image_count == 0 || image_count > rope_count)
    throw std::invalid_argument("Qwen prompt context images are invalid");
  prompt->images.resize(image_count);
  for (auto& value : prompt->images) {
    value.grid = grid();
    const auto prefix = span(value.prefix_identity.size());
    std::copy(prefix.begin(), prefix.end(), value.prefix_identity.begin());
    auto image = std::make_shared<core::Image>();
    image->width = u32();
    image->height = u32();
    const auto pixels = span(u32());
    if (std::uint64_t{image->width} * image->height * 3 != pixels.size())
      throw std::invalid_argument("Qwen prompt context pixels are invalid");
    image->pixels.assign(pixels.begin(), pixels.end());
    value.pixels = std::move(image);
  }
  if (offset != bytes.size())
    throw std::invalid_argument("Qwen prompt context has trailing bytes");
  return std::make_shared<QwenImageContext>(std::move(prompt));
}

class Qwen4expTextRunnerState final : public TextRunnerState {
public:
  Qwen4expTextRunnerState(Qwen4expSession& session, cache::Adapter& adapter,
                          cache::Slot& slot)
      : session_(&session), adapter_(&adapter), slot_(&slot) {}

  void Invalidate() noexcept override {
    session_->SetCancellationCheck({});
    (void)adapter_->Invalidate(*slot_);
    position_ = 0;
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    session_->SetCancellationCheck(check);
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = session_->AllocatedBytes(),
            .temporary_scratch_bytes = 0};
  }
  [[nodiscard]] std::shared_ptr<mem::StateAccount> state_account()
      const override {
    return session_->StateAccount();
  }

  [[nodiscard]] Qwen4expSession& session() const { return *session_; }
  [[nodiscard]] models::qwen4exp::ContinuationAdapter& adapter() const {
    return dynamic_cast<models::qwen4exp::ContinuationAdapter&>(*adapter_);
  }
  [[nodiscard]] cache::Slot& slot() const { return *slot_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

private:
  Qwen4expSession* session_{};
  cache::Adapter* adapter_{};
  cache::Slot* slot_{};
  std::size_t position_{0};
};

/// "<model display name> <what>", for messages about `model`.
std::string Named(const Model& model, std::string_view what) {
  std::string named(model.traits().display_name());
  named += ' ';
  named += what;
  return named;
}

Qwen4expTextRunnerState& RequireQwen4expState(TextRunnerState& state) {
  auto* qfn = dynamic_cast<Qwen4expTextRunnerState*>(&state);
  if (qfn == nullptr) {
    throw std::logic_error("text runner state is not a qwen4exp state");
  }
  return *qfn;
}

const Qwen4expTextRunnerState& RequireQwen4expState(
    const TextRunnerState& state) {
  const auto* qfn = dynamic_cast<const Qwen4expTextRunnerState*>(&state);
  if (qfn == nullptr) {
    throw std::logic_error("text runner state is not a qwen4exp state");
  }
  return *qfn;
}

// Arms the model's layer hook from the host's yield for one prefill step.
class PrefillYieldScope {
public:
  PrefillYieldScope(const Qwen4expModel& model, const TextRunnerState& state)
      : model_(model) {
    if (state.prefill_yield_groups() > 1)
      model_.SetPrefillYield(state.prefill_yield_groups(),
                             [&state] { state.YieldPrefill(); });
  }
  ~PrefillYieldScope() { model_.SetPrefillYield(1, {}); }
  PrefillYieldScope(const PrefillYieldScope&) = delete;
  PrefillYieldScope& operator=(const PrefillYieldScope&) = delete;

private:
  const Qwen4expModel& model_;
};

// Beside decoders, prompts keep the 4,096-row pass and split it into layer
// groups: one pass takes about 2.1 s, a decode step about 34 ms.
constexpr std::size_t kMaxPrefillLayerGroups = 8;
// Every batched plan runs inside a layer hook (Executor::kHookParkedRows),
// so each round decodes all decoders at once rather than one in turn.
constexpr std::size_t kMaxBatchWidth = 8;

class Qwen4expTextRunner final : public HipTextModelRunner,
                                 public TextLoraCapability,
                                 public ext::experimental::TpTextRunner {
public:
  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }
  Qwen4expTextRunner(
      std::shared_ptr<Qwen4expModel> model, std::uint32_t max_context,
      bool use_mtp, std::uint32_t max_draft_tokens,
      std::string artifact_fingerprint = {}, std::string mtp_fingerprint = {},
      std::string_view artifact_scheme = ext::kGgufIdentityScheme,
      std::string_view draft_scheme = ext::kGgufIdentityScheme)
      : model_(std::move(model)),
        max_context_(max_context),
        dialect_(model_->traits().chat_dialect()),
        use_mtp_(use_mtp),
        speculative_(use_mtp || model_->HasDflash2()),
        max_draft_tokens_(max_draft_tokens) {
    // The typed in-process API owns an immutable loaded model but need not
    // supply file fingerprints when disk caching is disabled. Its model
    // lifetime is an exact process-local identity; durable caches still
    // require the validated full artifact fingerprints below.
    if (!artifact_fingerprint.empty()) {
      // A DFlash2 drafter's identity arrives as the draft fingerprint.
      const bool dflash2 = !use_mtp_ && model_->HasDflash2();
      component_identity_ = Qwen4expCompatibilityIdentity(
          model_->traits(), artifact_fingerprint,
          use_mtp_ ? mtp_fingerprint : std::string{}, use_mtp_, max_context_,
          max_draft_tokens_, model_->DecodeConcurrency(),
          models::qwen4exp::RopePositionPolicy(model_->config().rope_scaling),
          artifact_scheme, draft_scheme,
          dflash2 ? mtp_fingerprint : std::string{}, draft_scheme);
    } else {
      component_identity_ = Qwen4expProcessIdentity(
          model_.get(), max_context_, use_mtp_, max_draft_tokens_,
          model_->DecodeConcurrency());
    }
  }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    return CreateCacheResources(ledger, ram, {});
  }
  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(
      cache::ResourceLedger& ledger, std::size_t ram,
      std::size_t sessions) const override {
    return CreateCacheResources(ledger, ram,
                                hip::PlanComponentTransfers(sessions));
  }
  [[nodiscard]] std::unique_ptr<ComponentCacheResources> CreateCacheResources(
      cache::ResourceLedger& ledger, std::size_t ram,
      std::optional<hip::ComponentTransferPlan> transfers) const {
    auto hooks = HipComponentCacheHooks();
    if (transfers) {
      hooks.transfer_streams = transfers->native_streams;
      hooks.transfer_leases = transfers->leases;
    }
    (void)ram;
    return hip::CreateHipComponentCacheResources(
        std::make_unique<models::qwen4exp::ContinuationAdapter>(
            model_,
            speculative_ ? core::SessionMode::kSpeculative
                         : core::SessionMode::kAutoregressive,
            max_context_, component_identity_),
        ledger, std::move(hooks));
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& flash = dynamic_cast<models::qwen4exp::ContinuationAdapter&>(adapter);
    return std::make_unique<Qwen4expTextRunnerState>(flash.GetSession(slot),
                                                     adapter, slot);
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    RequireQwen4expState(state).set_position(position);
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(model_->traits().state_abi()),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .supports_vision = model_->VisionEncoder() != nullptr,
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = speculative_,
                .batched_multi_token_decode = speculative_,
                .batched_multi_token_decode_max_width =
                    speculative_ ? kMaxBatchWidth : 0u,
                .prefix_reuse = true,
                // Under TP=2, both ranks would have to capture the same
                // points (Session::PrefillCheckpointBytes).
                .in_pass_checkpoint = model_->TpCommunicator() == nullptr,
                .partial_prefill_retention = true,
                // Sparse prefill tiles group four queries from each pass
                // start: one selection block (compress ratio).
                .prefill_alignment =
                    std::max<std::size_t>(1, model_->config().compress_ratio),
                .max_in_pass_checkpoints = rocm::kMaxPassCheckpoints,
                .constrained_multi_token_decode = !speculative_,
            },
        .sampling_defaults = model_->traits().SamplingDefaults(),
        .scheduling =
            TextSchedulingProfile{
                .pass_tokens = model_->PrefillCapacity(),
                .max_layer_groups = kMaxPrefillLayerGroups,
                .max_yield_decode_width = kMaxBatchWidth,
            },
    };
  }

  TextLoraCapability* TextLora() override {
    return model_->SupportsTextLora() ? this : nullptr;
  }
  TextLoraRegistration Register(const std::string& path) override {
    return factors_.Track([&] { return model_->RegisterLora(path); });
  }
  TextLoraRegistration RegisterSteering(const std::string& path,
                                        TextAdapterKind kind) override {
    return factors_.Track([&] { return model_->RegisterSteering(path, kind); });
  }
  void Install(
      TextRunnerState& state,
      std::shared_ptr<const TextLoraSelection> selection) const override {
    auto& bound = RequireQwen4expState(state);
    // A changed selection invalidated the populated context: reset the slot
    // so the request replays its prompt.
    if (bound.session().InstallLora(std::move(selection))) {
      if (!bound.adapter().Invalidate(bound.slot()))
        throw std::runtime_error(
            Named(*model_, "cannot reset a changed adapter selection"));
      bound.set_position(0);
    }
  }
  void FinalizeRegistration(std::size_t sessions) override {
    // The uploaded factors took device memory the creation fit counted.
    FitCopyRows(sessions);
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    const auto mode = speculative_ ? gufo::core::SessionMode::kSpeculative
                                   : gufo::core::SessionMode::kAutoregressive;
    const auto session_bytes = model_->SessionBytes(mode, max_context_);
    std::optional<std::size_t> capacity;
    if (const auto memory = gufo::hip::QueryAdmissionMemory()) {
      const auto deferred = model_->DeferredScratchBytes();
      capacity =
          memory->free_bytes > deferred ? memory->free_bytes - deferred : 0;
      gufo::hip::LogStateCapacity(*memory, *capacity, session_bytes, deferred);
    }
    // Admission charges complete snapshot payloads. Flash-Next can retain
    // mutable state and protected K/V rows in private device storage.
    return {
        .resident_weights_bytes = model_->ResidentBytes() + factors_.Bytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = session_bytes,
        // SessionBytes includes the slot's fixed LoRA scratch. Only shared
        // deferred buffers need a separate reservation from capacity.
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
        .demand_mapped_state_bytes =
            model_->DemandMappedBytes(mode, max_context_),
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= kMaxBatchWidth; ++width) {
      plans.push_back(
          {.kind = TextExecutionPlanKind::kBatched, .physical_width = width});
    }
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->tokenizer().GetVocabSize(), [this](std::uint32_t id) {
          const auto& tokenizer = model_->tokenizer();
          return sampling::ConstraintVocabulary::Piece{
              tokenizer.DecodeTokenCopy(id), tokenizer.IsStopToken(id)};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(model_->tokenizer().GetVocabSize());
  }

  // llama.cpp's Qwen3-Coder format forces "\n</think>" and also ends
  // reasoning at a tool call. Qwen4 think blocks are tight.
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    if (dialect_ == tokenization::QwenChatDialect::kQwen4)
      return {"<think>", "</think>", {"</think>", "<tool_call>"}};
    return {"<think>", "\n</think>", {"</think>", "<tool_call>"}};
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return model_->tokenizer().Encode(text);
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    return tokenization::QwenChatTemplate::RenderAndTokenize(
        model_->tokenizer(), request.messages,
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools},
        QwenChatOptions(request, max_context_, dialect_));
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    return PrepareQwenPrompt(request, model_->tokenizer(),
                             model_->VisionEncoder(), max_context_, dialect_,
                             image_cache_);
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    return CountQwenPromptTokens(request, model_->tokenizer(),
                                 model_->VisionEncoder(), max_context_,
                                 dialect_, image_cache_);
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    return RenderQwenPrompt(request, max_context_, dialect_);
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    RequireQwen4expState(state).session().ConfigureVision(QwenPrompt(context));
  }

  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return QwenChatOptions(request, max_context_, dialect_).enable_thinking
               ? ext::InitialOutputState::kReasoning
               : ext::InitialOutputState::kContent;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return model_->tokenizer().Decode(tokens);
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    const auto& qfn = RequireQwen4expState(state);
    if (qfn.position() != prefix.size()) {
      throw std::logic_error(
          Named(*model_, "reused prefix does not match checkpoint"));
    }
    qfn.session().ResetDraftPolicy();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& qfn = RequireQwen4expState(state);
    if (offset != qfn.position()) {
      throw std::logic_error(
          Named(*model_, "prefill offset does not match retained state"));
    }
    if (offset >= prompt.size()) {
      throw std::logic_error(Named(*model_, "prefill has no remaining input"));
    }
    const std::size_t remaining = prompt.size() - offset;
    const std::size_t consumed =
        StepTokens(offset, max_input_tokens, remaining,
                   model_->StepCapacity(remaining, max_input_tokens));
    const std::size_t next_position = offset + consumed;
    const auto prefix = Qwen4expEngineTokens(prompt.first(next_position));
    // The next step most likely takes the same budget; its n-gram rows are
    // read during this one and used for the tokens it shares. A step ending
    // at a cache frontier continues into the pool's lookahead.
    const auto rest = next_position == prompt.size()
                          ? state.prefill_lookahead()
                          : prompt.subspan(next_position);
    const std::size_t after = rest.size();
    const auto next = Qwen4expEngineTokens(
        rest.subspan(0, std::min<std::size_t>(
                            {max_input_tokens, after,
                             model_->StepCapacity(after, max_input_tokens)})));
    std::string error;
    const PrefillYieldScope yield(*model_, state);
    if (!qfn.session().Sync(prefix, &error, next)) {
      qfn.set_position(0);
      throw std::runtime_error(Named(*model_, "prefill failed: ") + error);
    }
    qfn.set_position(next_position);
    return {
        .consumed_tokens = consumed,
        .decode_ready = next_position == prompt.size(),
    };
  }

  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    const auto& qfn = RequireQwen4expState(state);
    const auto consumed =
        StepTokens(offset, budget, prompt.size() - offset,
                   model_->StepThrough(prompt.size() - offset, budget));
    if (boundary <= offset + 1 || boundary >= offset + consumed)
      return std::nullopt;
    const auto bytes = qfn.session().PrefillCheckpointBytes(
        static_cast<std::uint32_t>(boundary));
    return bytes ? std::optional<std::size_t>(bytes) : std::nullopt;
  }

  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::span<const std::size_t> boundaries,
      const InPassConsumer& consume) const override {
    auto& qfn = RequireQwen4expState(state);
    if (!consume || boundaries.empty() || offset != qfn.position())
      throw std::logic_error("invalid component in-pass checkpoint request");
    const auto consumed =
        StepTokens(offset, budget, prompt.size() - offset,
                   model_->StepThrough(prompt.size() - offset, budget));
    const auto next_position = offset + consumed;
    const auto prefix = Qwen4expEngineTokens(prompt.first(next_position));
    // As in Prefill: the next step's n-gram rows are read during this one.
    const auto rest = next_position == prompt.size()
                          ? state.prefill_lookahead()
                          : prompt.subspan(next_position);
    const std::size_t after = rest.size();
    const auto next = Qwen4expEngineTokens(rest.subspan(
        0, std::min<std::size_t>(
               {budget, after, model_->StepCapacity(after, budget)})));
    std::vector<std::uint32_t> points(boundaries.begin(), boundaries.end());
    double capture_ms = 0;
    const PrefillYieldScope yield(*model_, state);
    try {
      qfn.adapter().PrefillThrough(
          qfn.slot(), prefix, points,
          [&](std::size_t index) {
            const auto started = std::chrono::steady_clock::now();
            consume(index);
            capture_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - started)
                              .count();
          },
          next);
    } catch (...) {
      qfn.set_position(0);
      throw;
    }
    qfn.set_position(next_position);
    return {.consumed_tokens = consumed,
            .decode_ready = next_position == prompt.size(),
            .checkpoint_ms = capture_ms};
  }

  // The engine stops before committing EOS when the request enables it.
  // Every returned token is committed work and is emitted exactly once.
  void ResolveStepTokens(Qwen4expTextRunnerState&, bool engine_stopped,
                         std::span<const std::int32_t> tokens,
                         TextDecodeStep* step,
                         const Qwen4expSession::DecodeResult& decoded) const {
    step->stop = engine_stopped;
    step->terminal_logprobs = decoded.terminal_logprobs;
    step->selections.reserve(tokens.size());
    for (const std::int32_t token : tokens) {
      step->selections.push_back({
          .stop = false,
          .token = static_cast<TextRunnerToken>(token),
          .piece = model_->TokenText(token),
          .logprobs =
              decoded.logprobs.empty()
                  ? std::nullopt
                  : std::optional(decoded.logprobs.at(step->selections.size())),
      });
    }
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& qfn = RequireQwen4expState(state);
    if (qfn.position() >= max_context_) {
      return {.stop = true, .piece = {}};
    }
    const auto logits = qfn.session().Logits();
    if (logits.empty()) {
      throw std::runtime_error(Named(*model_, "token selection has no logits"));
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    const bool stop = EndsTurn(qfn, *model_, token);
    return {.stop = stop,
            .token = static_cast<TextRunnerToken>(token),
            .piece = stop ? std::string{} : model_->TokenText(token),
            .logprobs = sampling::CollectLogprobs(logits, token,
                                                  sampler.config().logprobs)};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument(
          Named(*model_, "token ID exceeds engine range"));
    }
    auto& qfn = RequireQwen4expState(state);
    std::string error;
    if (!qfn.session().Evaluate(static_cast<std::int32_t>(token), &error)) {
      throw std::runtime_error(Named(*model_, "decode failed: ") + error);
    }
    qfn.set_position(qfn.position() + 1);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] std::vector<std::uint8_t> EncodePromptContext(
      const TextPromptContext& context) const override {
    return EncodeQwenImageContext(context);
  }

  [[nodiscard]] std::shared_ptr<const TextPromptContext> DecodePromptContext(
      std::span<const std::uint8_t> bytes) const override {
    if (model_->VisionEncoder() == nullptr)
      throw std::invalid_argument("image input requires --mmproj");
    return DecodeQwenImageContext(bytes, max_context_);
  }

  [[nodiscard]] bool BeginTpOperation(std::uint64_t index,
                                      std::string* error) const override {
    const auto& communicator = model_->TpCommunicator();
    return communicator == nullptr ||
           communicator->BeginOperation(index, error);
  }

  [[nodiscard]] bool EndTpOperation(std::uint64_t index,
                                    std::string* error) const override {
    const auto& communicator = model_->TpCommunicator();
    return communicator == nullptr || communicator->EndOperation(index, error);
  }

  [[nodiscard]] std::string TpModelIdentity() const override {
    return tp_model_identity_;
  }
  void SetTpModelIdentity(std::string identity) {
    tp_model_identity_ = std::move(identity);
  }

  void AbortTpOperation(std::string_view reason) const noexcept override {
    const auto& communicator = model_->TpCommunicator();
    if (communicator == nullptr)
      return;
    try {
      communicator->Abort(std::string(reason));
    } catch (...) {
      // Out of memory for the reason: abort without one.
      communicator->Abort({});
    }
  }

  [[nodiscard]] std::optional<std::uint32_t> PlanDecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      const sampling::SamplerState& sampler,
      std::size_t occupancy) const override {
    if (!use_mtp_ || max_tokens <= 1)
      return std::nullopt;
    return RequireQwen4expState(state).session().PlanDecode(
        max_tokens, sampler,
        static_cast<std::uint32_t>(std::clamp<std::size_t>(occupancy, 1, 8)));
  }

  [[nodiscard]] TextDecodeStep DecodeStepPlanned(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler, std::uint32_t plan) const override {
    return RunDecodeStep(state, max_tokens, sampler, plan);
  }

  [[nodiscard]] std::optional<std::uint32_t> PlanDecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (decodes.size() < 2 || !use_mtp_)
      return std::nullopt;
    std::vector<Qwen4expSession::DecodeRequest> requests;
    requests.reserve(decodes.size());
    for (const auto& decode : decodes)
      requests.push_back(
          {.session = &RequireQwen4expState(decode.state.get()).session(),
           .max_tokens = decode.max_tokens,
           .sampler = &decode.sampler.get(),
           .result = nullptr});
    return Qwen4expSession::PlanBatch(requests);
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatchPlanned(
      std::span<const TextRunnerDecode> decodes,
      std::optional<std::uint32_t> plan,
      std::span<const std::uint32_t> member_plans) const override {
    if (plan.has_value() == !member_plans.empty() ||
        (!member_plans.empty() && member_plans.size() != decodes.size()))
      throw std::invalid_argument(
          Named(*model_, "decode batch needs one plan or one per member"));
    return RunDecodeBatch(decodes, &plan, member_plans);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    return RunDecodeStep(state, max_tokens, sampler, std::nullopt);
  }

  /// `plan`, when given, fixes the step's draft count (PlanDecodeStep's).
  [[nodiscard]] TextDecodeStep RunDecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler,
      std::optional<std::uint32_t> plan) const {
    // Without a drafter, a greedy constrained step still verifies the
    // grammar's forced tokens in one pass (Session::PrepareDecode).
    if ((!speculative_ && !(sampler.HasConstraint() &&
                            !sampler.config().uses_random_sampling())) ||
        max_tokens == 1) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          Named(*model_, "MTP decode budget must be at least one token"));
    }
    auto& qfn = RequireQwen4expState(state);
    if (qfn.position() >= max_context_) {
      return {.selections = {}, .stop = true};
    }
    const auto stats_before = qfn.session().Statistics();
    sampling::SamplerState working_sampler = sampler;
    Qwen4expSession::DecodeResult decoded;
    std::string error;
    // Use the same request policy as SelectNext and the batched MTP path.
    // The engine bounds the physical block and stops at EOS. Preserve the
    // remaining request budget so its policy can recognize a short tail.
    if (!qfn.session().DecodeStep(max_tokens, working_sampler, &decoded, &error,
                                  qfn.stop_at_eos(), 1, plan)) {
      throw std::runtime_error(Named(*model_, speculative_
                                                  ? "MTP decode failed: "
                                                  : "decode failed: ") +
                               error);
    }
    // The pool accepts the returned tokens once. Publish the RNG and residual
    // draw so the next batch retains the rejection-conditioned distribution.
    sampler.CopyDrawStateFrom(working_sampler);
    TextDecodeStep step;
    ResolveStepTokens(qfn, decoded.stop, decoded.tokens, &step, decoded);
    qfn.set_position(qfn.session().Position());
    const auto stats_after = qfn.session().Statistics();
    step.draft_rounds = stats_after.cycles - stats_before.cycles;
    step.draft_tokens = stats_after.drafted - stats_before.drafted;
    step.draft_accepted_tokens = stats_after.accepted - stats_before.accepted;
    step.lookup_tokens = stats_after.lookup - stats_before.lookup;
    step.lookup_accepted_tokens =
        stats_after.lookup_accepted - stats_before.lookup_accepted;
    return step;
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    if (advances.size() < 2) {
      return TextModelRunner::AdvanceBatch(advances);
    }
    std::vector<Qwen4expSession::BatchOutcome> outcomes(advances.size());
    std::vector<Qwen4expSession::AdvanceRequest> requests;
    for (const auto& advance : advances) {
      if (advance.token > static_cast<TextRunnerToken>(
                              std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(
            Named(*model_, "token exceeds engine range"));
      }
      requests.push_back({&RequireQwen4expState(advance.state.get()).session(),
                          static_cast<std::int32_t>(advance.token),
                          &outcomes[requests.size()]});
    }
    std::string error;
    (void)Qwen4expSession::EvaluateBatch(requests, &error);
    for (std::size_t i = 0; i < advances.size(); ++i) {
      const auto& advance = advances[i];
      if (!outcomes[i].completed) {
        auto failure = std::make_exception_ptr(std::runtime_error(
            Named(*model_, "advance failed: ") + outcomes[i].error));
        if (!advance.failure)
          std::rethrow_exception(failure);
        *advance.failure = failure;
        continue;
      }
      auto& state = RequireQwen4expState(advance.state.get());
      state.set_position(state.session().Position());
    }
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    return RunDecodeBatch(decodes, nullptr, {});
  }

  /// `plan`, when given, replaces the batch's timing-based plan; members then
  /// run `member_plans` when it has none.
  [[nodiscard]] std::vector<TextDecodeStep> RunDecodeBatch(
      std::span<const TextRunnerDecode> decodes,
      const std::optional<std::uint32_t>* plan,
      std::span<const std::uint32_t> member_plans) const {
    if (decodes.size() < 2 || !speculative_) {
      if (plan == nullptr)
        return TextModelRunner::DecodeBatch(decodes);
      std::vector<TextDecodeStep> steps;
      steps.reserve(decodes.size());
      for (std::size_t i = 0; i < decodes.size(); ++i) {
        try {
          steps.push_back(
              member_plans.empty()
                  ? DecodeStep(decodes[i].state.get(), decodes[i].max_tokens,
                               decodes[i].sampler.get())
                  : RunDecodeStep(decodes[i].state.get(), decodes[i].max_tokens,
                                  decodes[i].sampler.get(), member_plans[i]));
        } catch (...) {
          steps.emplace_back().failure = std::current_exception();
        }
      }
      return steps;
    }
    const auto count = decodes.size();
    std::vector<sampling::SamplerState> samplers;
    std::vector<Qwen4expSession::DecodeResult> results(count);
    std::vector<Qwen4expSession::BatchOutcome> outcomes(count);
    std::vector<Qwen4expSession::SpeculativeStats> before;
    std::vector<Qwen4expSession::DecodeRequest> requests;
    samplers.reserve(count);
    before.reserve(count);
    requests.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      auto& state = RequireQwen4expState(decodes[i].state.get());
      auto& session = state.session();
      auto& sampler = samplers.emplace_back(decodes[i].sampler.get());
      before.push_back(session.Statistics());
      requests.push_back(
          {.session = &session,
           .max_tokens = decodes[i].max_tokens,
           .sampler = &sampler,
           .result = &results[i],
           .stop_at_eos = state.stop_at_eos(),
           .outcome = &outcomes[i],
           .drafts = member_plans.empty()
                         ? std::nullopt
                         : std::optional<std::uint32_t>(member_plans[i])});
    }
    std::string error;
    if (plan != nullptr)
      (void)Qwen4expSession::DecodeBatchPlanned(requests, *plan, &error);
    else
      (void)Qwen4expSession::DecodeBatch(requests, &error);
    const auto active_count = static_cast<std::size_t>(std::count_if(
        results.begin(), results.end(),
        [](const auto& result) { return !result.tokens.empty(); }));
    std::vector<TextDecodeStep> steps(count);
    for (std::size_t i = 0; i < count; ++i) {
      if (!outcomes[i].completed) {
        steps[i].failure = std::make_exception_ptr(std::runtime_error(
            Named(*model_, "MTP failed: ") + outcomes[i].error));
        continue;
      }
      auto& state = RequireQwen4expState(decodes[i].state.get());
      decodes[i].sampler.get().CopyDrawStateFrom(samplers[i]);
      state.set_position(state.session().Position());
      auto& step = steps[i];
      ResolveStepTokens(state, results[i].stop, results[i].tokens, &step,
                        results[i]);
      if (active_count > 1 && !results[i].tokens.empty()) {
        step.execution_plan = TextExecutionPlan{
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = active_count,
        };
      }
      const auto stats = state.session().Statistics();
      step.draft_rounds = stats.cycles - before[i].cycles;
      step.draft_tokens = stats.drafted - before[i].drafted;
      step.draft_accepted_tokens = stats.accepted - before[i].accepted;
      // A request whose peers dropped out runs a single-session step,
      // which can use prompt lookup.
      step.lookup_tokens = stats.lookup - before[i].lookup;
      step.lookup_accepted_tokens =
          stats.lookup_accepted - before[i].lookup_accepted;
    }
    return steps;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireQwen4expState(state).position();
  }

  // A prefill that ends without advancing a token (cancelled, failed, or a
  // stop token sampled from its logits) keeps the wide pass scratch, since
  // decode steps and Advance release it. Idle, nothing will use it soon: give
  // it back to the host.
  void Idle() const override { model_->ReleaseWidePasses(); }

  [[nodiscard]] TextRunnerNgramRows NgramRows(
      const TextRunnerState& state) const override {
    const auto totals = RequireQwen4expState(state).session().NgramRowTotals();
    return {totals.rows, totals.dedup_rows, totals.cache_hits,
            totals.disk_reads};
  }

  /// Each eight rows of wide copy verification past the first reserve
  /// rollback rows beside the sessions (ResourceClaim). Narrows the width
  /// until `sessions` fit in the free device memory, rather than refusing a
  /// session count the ordinary verifier width fits. Under TP the width is
  /// the narrowest one on both ranks, without a fit.
  void FitCopyRows(std::size_t sessions) {
    // Under TP the width shapes each decode step's exchanges, which both
    // ranks must run alike (text_tp.hpp), and each rank's free memory
    // differs: use the narrowest width on both. A plan may carry the width
    // later.
    if (speculative_ && model_->TpCommunicator() != nullptr) {
      model_->LimitCopyRows(8);
      return;
    }
    std::size_t free_bytes = 0, total_bytes = 0;
    if (!speculative_ ||
        mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess)
      return;
    sessions = std::max<std::size_t>(sessions, 1);
    const auto mode = gufo::core::SessionMode::kSpeculative;
    const auto fit = [&](std::uint32_t rows) {
      model_->LimitCopyRows(rows);
      const std::size_t deferred = model_->DeferredScratchBytes();
      if (free_bytes <= deferred)
        return mem::SessionFit::Kind::kRefused;
      return mem::FitSessions(sessions,
                              model_->SessionBytes(mode, max_context_),
                              model_->DemandMappedBytes(mode, max_context_),
                              free_bytes - deferred)
          .kind;
    };
    std::uint32_t rows = rocm::Executor::kWideRows;
    while (rows > 8 && fit(rows) != mem::SessionFit::Kind::kFits)
      rows -= 8;
    // When no width fits every session at full context, the sessions share
    // their K/V (mem::FitSessions): keep the widest width that allows it.
    if (fit(rows) != mem::SessionFit::Kind::kFits)
      for (rows = rocm::Executor::kWideRows;
           rows > 8 && fit(rows) == mem::SessionFit::Kind::kRefused;)
        rows -= 8;
    model_->LimitCopyRows(rows);
  }

private:
  /// Tokens one prefill step takes from `offset`. A step the pass capacity
  /// ends before the prompt stops on a selection block (prefill_alignment),
  /// as the serving runner ends budget-limited ones, so the next step
  /// continues the prompt exactly from an unaligned reused frontier too.
  [[nodiscard]] std::size_t StepTokens(std::size_t offset, std::size_t budget,
                                       std::size_t remaining,
                                       std::size_t capacity) const noexcept {
    auto count = std::min({budget, remaining, capacity});
    const std::size_t ratio =
        std::max<std::uint32_t>(1, model_->config().compress_ratio);
    if (const auto over = (offset + count) % ratio;
        count < remaining && count > over)
      count -= over;
    return count;
  }

  mutable models::qwen::vision::ImageCache image_cache_;
  std::shared_ptr<Qwen4expModel> model_;
  hip::ResidentLoraFactors factors_;
  std::uint32_t max_context_;
  tokenization::QwenChatDialect dialect_;
  bool use_mtp_;
  /// MTP or DFlash2 sessions (speculative decoding).
  bool speculative_;
  std::uint32_t max_draft_tokens_;
  cache::Identity component_identity_;
  /// The model files of a TP2 rank, for the pair's handshake.
  std::string tp_model_identity_;
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateQwen4expTextRunner(
    std::shared_ptr<Model> model, std::uint32_t max_context,
    const ext::TextSpeculativeConfig& speculative_config,
    std::string artifact_fingerprint, std::string draft_artifact_fingerprint,
    std::string_view artifact_scheme, std::string_view draft_scheme) {
  const bool use_mtp =
      speculative_config.backend == ext::TextSpeculativeBackend::kMtp;
  return std::make_shared<Qwen4expTextRunner>(
      std::move(model), max_context, use_mtp,
      speculative_config.max_draft_tokens, std::move(artifact_fingerprint),
      std::move(draft_artifact_fingerprint), artifact_scheme, draft_scheme);
}

namespace {

using Fingerprints = Qwen4expCacheIdentities;

/// What the GGUF and non-GGUF entry points share once the artifact's native
/// context and draft path are known. `fingerprints` fills the disk cache
/// identities the options leave empty, after the model has loaded.
std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ModelTraits& traits, const rocm::Qwen4expOps& ops,
    const ext::TextRunnerOptions& options, std::uint32_t native_context,
    std::string_view no_context_error, const std::string& mtp_path,
    std::unique_ptr<ext::qwen::qwen4exp::Stages> stages,
    std::unique_ptr<ext::qwen::qwen4exp::WeightSource> weights,
    const std::function<bool(const Model&, bool use_mtp, Fingerprints*,
                             std::string* error)>& fingerprints,
    std::string* error,
    std::shared_ptr<distributed::TpCommunicator> tp_communicator = nullptr) {
  const std::string name(traits.display_name());
  std::uint32_t max_context = options.max_context;
  if (max_context == 0) {
    max_context = native_context;
    if (max_context < 2) {
      if (error)
        *error = no_context_error;
      return nullptr;
    }
  }
  std::optional<RopeScaling> rope_scaling;
  if (!ResolveRopeScaling(max_context, native_context, options.enable_yarn,
                          &rope_scaling, error)) {
    return nullptr;
  }
  const bool use_mtp =
      options.speculative.backend == ext::TextSpeculativeBackend::kMtp;
  const bool use_dflash =
      options.speculative.backend == ext::TextSpeculativeBackend::kDFlash;
  if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled &&
      !use_mtp && !use_dflash) {
    if (error)
      *error =
          name + " HTTP models support MTP and DFlash2 speculative decoding";
    return nullptr;
  }
  if (use_dflash && options.speculative.draft_model_path.empty()) {
    if (error)
      *error = name + " DFlash2 decoding requires --dflash-model";
    return nullptr;
  }
  if (use_mtp && mtp_path.empty()) {
    if (error)
      *error =
          name +
          " MTP decoding requires --mtp-model or a GGUF with its MTP block";
    return nullptr;
  }
  std::string load_error;
  auto model = Model::Load(
      options.model_path,
      ModelOptions{
          .max_context = max_context,
          .mtp_model_path = use_mtp ? mtp_path : std::string{},
          .dflash_model_path =
              use_dflash ? options.speculative.draft_model_path : std::string{},
          .vision_model_path = options.vision_model_path,
          .decode_concurrency =
              DecodeConcurrencyForSessions(options.session_count),
          .rope_scaling = rope_scaling,
          .traits = &traits,
          .ops = &ops,
          .tp_communicator = std::move(tp_communicator),
      },
      std::move(stages), std::move(weights), &load_error);
  if (!model) {
    if (error)
      *error = "Failed to load " + name + " model: " + load_error;
    return nullptr;
  }
  // The context and YaRN above were sized from native_context.
  if (native_context != 0 && model->config().context_length != native_context) {
    if (error)
      *error = name + " native context " + std::to_string(native_context) +
               " does not match the model's " +
               std::to_string(model->config().context_length);
    return nullptr;
  }
  try {
    models::qwen::vision::PrepareForServing(model->VisionEncoder());
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
  Fingerprints ids{options.disk_cache.model_artifact_fingerprint,
                   options.disk_cache.draft_model_artifact_fingerprint};
  const Fingerprints given = ids;
  const bool disk = !options.disk_cache.directory.empty();
  // A TP2 rank identifies its files for the pair's handshake, which refuses
  // ranks that loaded different ones; one host computes nothing more.
  const bool tp = model->TpCommunicator() != nullptr;
  if ((disk || tp) && !fingerprints(*model, use_mtp, &ids, error))
    return nullptr;
  // Cached states hold the drafter's context window, which its weights
  // encode: a DFlash2 disk cache is keyed by the drafter artifact too.
  if ((disk || tp) && use_dflash && ids.draft.empty()) {
    std::string open_error;
    const auto reader = core::GgufReader::OpenFile(
        options.speculative.draft_model_path, &open_error);
    if (!reader) {
      if (error)
        *error =
            name + " DFlash2 disk cache fingerprinting failed: " + open_error;
      return nullptr;
    }
    try {
      ids.draft = core::GgufIdentityHex(*reader);
    } catch (const std::exception& e) {
      if (error)
        *error =
            name + " DFlash2 disk cache fingerprinting failed: " + e.what();
      return nullptr;
    }
    ids.draft_scheme = ext::kGgufIdentityScheme;
  }
  std::string tp_identity;
  if (tp) {
    const auto* encoder = model->VisionEncoder().get();
    tp_identity = "model=" + ids.model + " draft=" + ids.draft +
                  " vision=" + (encoder != nullptr ? encoder->identity() : "");
  }
  const auto& runner_ids = disk ? ids : given;
  auto runner = std::make_shared<Qwen4expTextRunner>(
      std::move(model), max_context, use_mtp,
      options.speculative.max_draft_tokens, runner_ids.model, runner_ids.draft,
      runner_ids.model_scheme, runner_ids.draft_scheme);
  runner->FitCopyRows(options.session_count);
  runner->SetTpModelIdentity(std::move(tp_identity));
  return runner;
}

}  // namespace

namespace {

/// The GGUF runner, on one host or (`tp_communicator`) as a TP=2 rank.
std::shared_ptr<ext::TextModelRunner> CreateGgufRunner(
    const ModelTraits& traits, const rocm::Qwen4expOps& ops,
    const ext::TextRunnerOptions& options,
    std::shared_ptr<distributed::TpCommunicator> tp_communicator,
    std::string* error) {
  std::shared_ptr<const core::GgufReader> reader = options.reader;
  if (!reader) {
    std::string load_error;
    auto reader_owner =
        core::GgufReader::OpenFile(options.model_path, &load_error);
    if (!reader_owner) {
      if (error)
        *error = "Failed to open GGUF: " + load_error;
      return nullptr;
    }
    reader = std::shared_ptr<const core::GgufReader>(std::move(reader_owner));
  }
  const auto architecture =
      reader->GetMetadataString("general.architecture").value_or("");
  if (architecture != "qwen4exp") {
    if (error)
      *error = std::string(traits.display_name()) +
               " requires architecture qwen4exp";
    return nullptr;
  }
  const std::uint32_t qwen4exp_native_context =
      reader->GetMetadataUint32("qwen4exp.context_length").value_or(0);
  const std::string gguf_mtp_path = traits.ResolveMtpPath(
      *reader, options.model_path, options.speculative.draft_model_path);
  const auto gguf_fingerprints = [&](const Model&, bool use_mtp,
                                     Fingerprints* ids,
                                     std::string* fingerprint_error) {
    std::string* model_fingerprint = &ids->model;
    std::string* draft_fingerprint = &ids->draft;
    if (model_fingerprint->empty()) {
      try {
        *model_fingerprint = core::GgufIdentityHex(*reader);
      } catch (const std::exception& e) {
        if (fingerprint_error)
          *fingerprint_error = std::string(traits.display_name()) +
                               " disk cache fingerprinting failed: " + e.what();
        return false;
      }
    }
    if (use_mtp && draft_fingerprint->empty() &&
        gguf_mtp_path == options.model_path) {
      // The model file's own MTP block.
      const std::string seed = *model_fingerprint + ":mtp";
      *draft_fingerprint = crypto::Sha256Hex(
          {reinterpret_cast<const std::uint8_t*>(seed.data()), seed.size()});
    } else if (use_mtp && draft_fingerprint->empty()) {
      std::string mtp_error;
      auto mtp_reader = core::GgufReader::OpenFile(gguf_mtp_path, &mtp_error);
      if (!mtp_reader) {
        if (fingerprint_error)
          *fingerprint_error = "Failed to open MTP model: " + mtp_error;
        return false;
      }
      try {
        *draft_fingerprint = core::GgufIdentityHex(*mtp_reader);
      } catch (const std::exception& e) {
        if (fingerprint_error)
          *fingerprint_error =
              std::string("MTP disk cache fingerprinting failed: ") + e.what();
        return false;
      }
    }
    return true;
  };
  return CreateRunner(
      traits, ops, options, qwen4exp_native_context,
      "GGUF has no valid native context length; specify --context",
      gguf_mtp_path, nullptr, nullptr, gguf_fingerprints, error,
      std::move(tp_communicator));
}

/// The serving layer's bootstrap as the communicator's.
class PairBootstrap final : public distributed::TpBootstrap {
public:
  explicit PairBootstrap(std::shared_ptr<ext::experimental::TpBootstrap> pair)
      : pair_(std::move(pair)) {}
  bool Exchange(std::span<const std::uint8_t> local,
                std::vector<std::uint8_t>* remote,
                std::string* error) override {
    return pair_->Exchange(local, remote, error);
  }
  net::Socket watch() const noexcept override {
    const auto handle = pair_->watch_handle();
    return handle < 0 ? net::kInvalidSocket : static_cast<net::Socket>(handle);
  }

private:
  std::shared_ptr<ext::experimental::TpBootstrap> pair_;
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateQwen4expTextRunner(
    const ModelTraits& traits, const rocm::Qwen4expOps& ops,
    const ext::TextRunnerOptions& options, std::string* error) {
  return CreateGgufRunner(traits, ops, options, nullptr, error);
}

std::shared_ptr<ext::TextModelRunner> CreateQwen4expTpTextRunner(
    const ModelTraits& traits, const rocm::Qwen4expOps& ops,
    const ext::TextRunnerOptions& options,
    const ext::experimental::TpPair& pair, std::string* error) {
  const auto fail = [&](std::string message) {
    if (error)
      *error = std::move(message);
    return nullptr;
  };
  if (pair.world_size != 2 || pair.rank > 1 || pair.bootstrap == nullptr)
    return fail(std::string(traits.display_name()) +
                " runs TP with two ranks over an RDMA communicator");
  if (pair.rdma_device.empty())
    return fail("TP=2 requires --tp-rdma-device");
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess)
    return fail("TP=2: no current HIP device");
  // The communicator watches the bootstrap's connection, which must outlive
  // it: the pointer the model holds owns both, the communicator going first.
  struct Transport {
    std::shared_ptr<PairBootstrap> bootstrap;
    std::shared_ptr<distributed::TpCommunicator> communicator;
    ~Transport() { communicator.reset(); }
  };
  auto transport = std::make_shared<Transport>();
  transport->bootstrap = std::make_shared<PairBootstrap>(pair.bootstrap);
  std::string transport_error;
  transport->communicator = distributed::CreateRdmaCommunicator(
      {.rank = pair.rank,
       .hip_device = device,
       .rdma_device = pair.rdma_device,
       .rdma_port = pair.rdma_port,
       .gid_index = pair.gid_index},
      *transport->bootstrap, &transport_error);
  if (transport->communicator == nullptr)
    return fail("TP=2 communicator: " + transport_error);
  server::Logger::Info(
      "tp", "event=tp_communicator rank=" + std::to_string(pair.rank) + " " +
                transport->communicator->Describe());
  std::shared_ptr<distributed::TpCommunicator> communicator(
      transport, transport->communicator.get());
  return CreateGgufRunner(traits, ops, options, std::move(communicator), error);
}

bool ResolveWeightSourceIdentities(const Model& model, bool use_mtp,
                                   bool own_draft, const std::string& mtp_path,
                                   Qwen4expCacheIdentities* ids,
                                   std::string* error) {
  const auto fail = [&](std::string message) {
    if (error)
      *error = std::move(message);
    return false;
  };
  if (ids->model.empty()) {
    ids->model = model.ArtifactIdentity();
    ids->model_scheme = ext::qwen::qwen4exp::kWeightSourceIdentityScheme;
  }
  if (use_mtp && ids->draft.empty()) {
    ids->draft = model.DraftIdentity();
    ids->draft_scheme = ext::qwen::qwen4exp::kWeightSourceIdentityScheme;
    if (ids->draft.empty() && own_draft && !model.ArtifactIdentity().empty()) {
      const std::string seed = model.ArtifactIdentity() + ":mtp";
      ids->draft = crypto::Sha256Hex(
          {reinterpret_cast<const std::uint8_t*>(seed.data()), seed.size()});
    } else if (ids->draft.empty() && !own_draft) {
      // A separate draft model: its GGUF identity, when it is one.
      std::string open_error;
      auto reader = core::GgufReader::OpenFile(mtp_path, &open_error);
      if (!reader)
        return fail(
            "the weight source has no draft identity and its "
            "draft model is not a GGUF: " +
            open_error);
      try {
        ids->draft = core::GgufIdentityHex(*reader);
      } catch (const std::exception& e) {
        return fail(std::string("MTP disk cache fingerprinting failed: ") +
                    e.what());
      }
      ids->draft_scheme = ext::kGgufIdentityScheme;
    }
  }
  if (ids->model.empty() || (use_mtp && ids->draft.empty()))
    return fail("the weight source has no disk cache identity");
  if (!IsSha256Hex(ids->model) || (use_mtp && !IsSha256Hex(ids->draft)))
    return fail(
        "weight source disk cache identities must be lowercase SHA-256 hex");
  return true;
}

std::shared_ptr<ext::TextModelRunner> CreateQwen4expTextRunner(
    const ModelTraits& traits, const rocm::Qwen4expOps& ops,
    const ext::TextRunnerOptions& options,
    std::unique_ptr<ext::qwen::qwen4exp::Stages> stages,
    std::unique_ptr<ext::qwen::qwen4exp::WeightSource> weights,
    std::string* error) {
  if (!weights) {
    if (error)
      *error =
          std::string(traits.display_name()) + " runner needs a weight source";
    return nullptr;
  }
  const std::uint32_t native_context =
      weights->NativeContextLength(options.model_path);
  const std::string mtp_path = weights->MtpPath(
      options.model_path, options.speculative.draft_model_path);
  // A draft block bound from the artifact itself, rather than a separate
  // draft model.
  const bool own_draft = mtp_path == options.model_path;
  const auto source_fingerprints = [&](const Model& model, bool use_mtp,
                                       Fingerprints* ids,
                                       std::string* fingerprint_error) {
    return ResolveWeightSourceIdentities(model, use_mtp, own_draft, mtp_path,
                                         ids, fingerprint_error);
  };
  return CreateRunner(
      traits, ops, options, native_context,
      "the weight source reports no native context length; specify --context",
      mtp_path, std::move(stages), std::move(weights), source_fingerprints,
      error);
}

}  // namespace gufo::models::qwen4exp

#endif  // ENGINE_ENABLE_HIP
