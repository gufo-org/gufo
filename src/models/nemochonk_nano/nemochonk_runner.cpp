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
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/experimental/admission_query.hpp>
#include <gufo/ext/experimental/device_error.hpp>
#include <gufo/ext/experimental/expert_stream.hpp>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/state_memory.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/memory_need.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/sha256.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <limits>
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
#include "src/models/nemochonk_nano/nemochonk_coupled.hpp"
#include "src/models/nemochonk_nano/nemochonk_engine.hpp"
#include "src/models/nemochonk_nano/nemochonk_speculative.hpp"
#include "src/models/nemochonk_nano/nemochonk_state_layout.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_chat_template.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_gguf_meta.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_gufo_adapter.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tokenizer.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tool_dialect.hpp"
#include "src/models/nemochonk_nano/vision/nemochonk_vision_cache.hpp"
#include "src/models/nemochonk_nano/vision/nemochonk_vision_encoder.hpp"
#include "src/models/nemochonk_nano/vision/nemochonk_vision_image.hpp"

namespace gufo::models::nemochonk {
namespace {

namespace g = ::gufo::ext;
namespace nt = ::nemochonk::text;
namespace ga = ::nemochonk::text::gufo_adapter;
namespace dialect = ::nemochonk::text::dialect;
namespace v = ::gufo::models::nemochonk::vision;

constexpr std::string_view kModelId = "nemochonk-nano-95b-a7b-q4";
constexpr std::string_view kStateAbi = "nemochonk-hip-v1";
/// Layer groups a pass may be split into (40 trunk blocks).
constexpr std::size_t kMaxLayerGroups = 8;
/// Images of a request decoded at a time: a 32-megapixel one takes up to
/// 224 MiB meanwhile.
constexpr std::size_t kDecodeThreads = 4;
/// Streamed experts: host memory left free after the expert cache (the first
/// prompt's buffers, transient peaks, margin against swap), and the automatic
/// RAM prompt-cache budget per session, which would otherwise take half of
/// the memory the cache grows into.
constexpr std::size_t kExpertHeadroomBytes = std::size_t{2} << 30;
constexpr std::size_t kStreamedPromptCacheShareBytes = std::size_t{1} << 30;
// The least RAM prompt cache worth keeping the experts in memory for.
constexpr std::size_t kMinPromptCacheBytes = std::size_t{256} << 20;

void HipCheck(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    (void)hipGetLastError();
    throw gufo::hip::DeviceError(
        std::string("nemochonk: ") + what + ": " + hipGetErrorString(e),
        gufo::hip::IsDeviceLoss(e));
  }
}

struct NemoChonkPromptContext;

class NemoChonkState final : public g::TextRunnerState {
public:
  NemoChonkState(NemoChonkSlot& slot, NemoChonkCacheAdapter& adapter)
      : slot_(&slot), adapter_(&adapter) {}
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled = check;
  }
  /// The request's cancellation check (prompt passes poll it per block).
  CancellationCheck cancelled;
  /// The screen margin of the request's next decode logits, from its last
  /// token selection (NemoChonkDecodeScreen); none: whole logits.
  std::optional<HeadScreen> decode_screen;
  void Invalidate() noexcept override {
    pending.reset();
    decode_screen.reset();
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
  /// The core speculative verifier over this session (engine with MTP).
  std::unique_ptr<speculative::SpeculativeVerifier> verifier;
  /// The verifier's target and draft backend (owned by it).
  NemoChonkTargetExecutor* executor{nullptr};
  NemoChonkMtpDraftBackend* drafter{nullptr};
  /// The request's images (SetPromptContext; null for a text-only prompt).
  std::shared_ptr<const NemoChonkPromptContext> prompt;

private:
  NemoChonkSlot* slot_;
  NemoChonkCacheAdapter* adapter_;
};

/// The screen of a sampled verification under `sampler`: with penalties, a
/// grammar, a forced token or logprobs every logit can matter (none); top-p
/// without top-k reads the far ones only as mass, so upper bounds serve;
/// top-k reads its list's window, and whole rows when that proves no choice;
/// otherwise min-p keeps only tokens within T ln(min_p) of the maximum (the
/// sampler's threshold, in f64), with slack for its rounding.
std::optional<HeadScreen> NemoChonkSampledScreen(
    const sampling::SamplerState& sampler) {
  const auto& c = sampler.config();
  if (c.temperature <= 0.0F || c.logprobs || c.penalties_enabled() ||
      c.constraint != nullptr || sampler.ForcedToken())
    return std::nullopt;
  if (const auto f = MakeFilteredRows(c))
    return f->margin < 0.0F ? HeadScreen(f->margin, /*b=*/true)
                            : HeadScreen(f->window);
  if (c.min_p <= 0.0F || c.top_p < 1.0F || c.min_keep > 1)
    return std::nullopt;
  const float d = c.temperature * std::log(c.min_p);
  if (!std::isfinite(d))
    return std::nullopt;
  return d - 1e-3F * (1.0F + std::fabs(d));
}

/// Whether a verification under `sampler` (neither coupled nor guided) reads
/// more of its rows than their argmax.
bool NemoChonkReadsRows(const sampling::SamplerState& sampler) {
  const auto& c = sampler.config();
  return c.uses_random_sampling() || c.penalties_enabled() || c.logprobs ||
         c.constraint != nullptr || c.reasoning_budget != nullptr;
}

/// Coupled (Gumbel-max) sampling for `sampler` (nemochonk_coupled.hpp):
/// temperature with or without min-p, and nothing else that reads the
/// logits (top-k, top-p, min_keep, penalties); under a grammar or a
/// reasoning budget (NemoChonkGuided) only with min-p. With logprobs the
/// same tokens, from whole rows (no screen), so asking for logprobs never
/// changes the text. Keyed by the sampler's RNG state, which
/// coupled selection never advances.
std::optional<CoupledSampling> NemoChonkCoupled(
    const sampling::SamplerState& sampler, std::size_t vocab) {
  const auto& c = sampler.config();
  if (!(c.temperature > 0.0F) || !std::isfinite(c.temperature) ||
      c.top_k != 0 || c.top_p < 1.0F || c.min_keep > 1 ||
      c.penalties_enabled() ||
      ((c.constraint != nullptr || c.reasoning_budget != nullptr) &&
       c.min_p <= 0.0F))
    return std::nullopt;
  auto out = MakeCoupledSampling(
      sampler.rng_state(), c.temperature, c.min_p,
      static_cast<std::uint32_t>(std::min<std::size_t>(vocab, Config::kVocab)));
  if (!std::isfinite(out.delta) && c.min_p > 0.0F)
    return std::nullopt;
  if (c.logprobs)
    out.screen.reset();
  return out;
}

/// Guided selection for `sampler` (nemochonk_coupled.hpp): a grammar or a
/// reasoning budget, greedy or with coupled sampling, and nothing else that
/// reads the logits.
std::optional<Guided> NemoChonkGuided(const sampling::SamplerState& sampler,
                                      std::size_t vocab) {
  const auto& c = sampler.config();
  if (c.constraint == nullptr && c.reasoning_budget == nullptr)
    return std::nullopt;
  auto coupled = NemoChonkCoupled(sampler, vocab);
  if (!coupled &&
      (c.temperature != 0.0F || c.logprobs || c.penalties_enabled()))
    return std::nullopt;
  return MakeGuided(
      std::move(coupled),
      static_cast<std::uint32_t>(std::min<std::size_t>(vocab, Config::kVocab)));
}

/// The sampler the core verifier runs a coupled or guided step with: greedy,
/// so it compares each draft with its row's prediction (the pick), and with
/// the request's logprobs count.
sampling::SamplerState CoupledVerifierSampler(
    std::optional<std::uint32_t> logprobs = std::nullopt) {
  sampling::SamplingConfig g;
  g.seed = 0;
  g.logprobs = logprobs;
  return sampling::SamplerState(g);
}

/// The screen margin a decode's logits can have for `sampler`: greedy
/// without logprobs, a grammar, penalties or a forced token reads only the
/// maximum (0); sampling as NemoChonkSampledScreen.
std::optional<HeadScreen> NemoChonkDecodeScreen(
    const sampling::SamplerState& sampler) {
  const auto& c = sampler.config();
  if (c.temperature == 0.0F)
    return c.logprobs || c.penalties_enabled() || c.constraint != nullptr ||
                   sampler.ForcedToken()
               ? std::nullopt
               : std::optional<HeadScreen>(0.0F);
  return NemoChonkSampledScreen(sampler);
}

NemoChonkState& Require(g::TextRunnerState& s) {
  auto* st = dynamic_cast<NemoChonkState*>(&s);
  if (st == nullptr)
    throw std::invalid_argument("state belongs to another runner");
  return *st;
}
const NemoChonkState& Require(const g::TextRunnerState& s) {
  return Require(const_cast<g::TextRunnerState&>(s));
}

// A fused pass uses the first lane's plan. If the host groups stock and
// adapted requests, or two scales, let the host's per-lane implementation
// handle selection and error isolation instead. Check before any lane writes.
template<class Request>
bool CanShareLoraPlan(std::span<const Request> requests) {
  if (requests.empty())
    return true;
  try {
    const auto* first = Require(requests.front().state.get()).session().lora();
    for (const auto& request : requests.subspan(1)) {
      const auto* plan = Require(request.state.get()).session().lora();
      if (!hip::DeviceLoraPlan::Compatible(first, plan))
        return false;
    }
    return true;
  } catch (const std::invalid_argument&) {
    // The fallback reports an invalid state to that request only.
    return false;
  }
}

/// One image of a request: its decoded pixels and, once a prefill needs
/// them, its encoder rows (both shared through the runner's ImageCache).
struct ImageEntry {
  std::shared_ptr<const v::DecodedImage> image;
  std::size_t first{0};  // prompt index of the image's first token
  std::mutex mutex;
  std::shared_ptr<const v::ImageRows> rows;  // under `mutex`
  [[nodiscard]] std::size_t tokens() const { return image->grid.tokens(); }
};

/// The image tokens ImageEncoder writes: [IMG], [IMG_BREAK], [IMG_END].
struct ImageTokenIds {
  g::TextRunnerToken img{0}, brk{0}, end{0};
};

/// Whether `tokens` holds the tokens of a `grid` image at `at`.
bool ImageAt(std::span<const g::TextRunnerToken> tokens, std::size_t at,
             const v::ImageGrid& grid, const ImageTokenIds& ids) {
  const std::size_t cols = static_cast<std::size_t>(grid.cols);
  if (at + grid.tokens() > tokens.size())
    return false;
  for (int r = 0; r < grid.rows; ++r) {
    const auto row = tokens.subspan(at + r * (cols + 1), cols + 1);
    for (std::size_t c = 0; c < cols; ++c)
      if (row[c] != ids.img)
        return false;
    if (row[cols] != (r + 1 == grid.rows ? ids.end : ids.brk))
      return false;
  }
  return true;
}

/// What a request tells the runner beyond its tokens: its images.
struct NemoChonkPromptContext final : g::TextPromptContext {
  std::vector<std::unique_ptr<ImageEntry>> images;
  /// The encoder identity the image cache identity starts with.
  std::string vision_identity;
  ImageTokenIds ids;
  /// Image rows sit at token positions.
  [[nodiscard]] bool TokenizationIndependent() const override {
    return images.empty();
  }
  /// Cache identity: SHA-256 over the encoder identity and, per image, its
  /// position, grid and bytes' digest. The tokens are a separate key, so a
  /// prefix reuses state only when its images are the same at the same
  /// positions. A boundary at or before image k's first token keeps the
  /// identity of the images before it (see PrefixInputIdentity).
  void IdentifyImages() {
    cache_prefixes.clear();
    crypto::Sha256Hasher running;
    const auto feed = [&](const void* p, std::size_t n) {
      running.Update({static_cast<const std::uint8_t*>(p), n});
    };
    feed(vision_identity.data(), vision_identity.size());
    for (const auto& e : images) {
      const auto before = running.Digest();
      cache_prefixes.push_back(
          {e->first, e == images.front() ? std::vector<std::uint8_t>{}
                                         : std::vector<std::uint8_t>(
                                               before.begin(), before.end())});
      const std::uint64_t pos[3] = {
          e->first, static_cast<std::uint64_t>(e->image->grid.cols),
          static_cast<std::uint64_t>(e->image->grid.rows)};
      feed(pos, sizeof pos);
      feed(e->image->digest.data(), e->image->digest.size());
    }
    const auto full = running.Finish();
    cache_identity.assign(full.begin(), full.end());
  }
  /// Images move with the text after the seam; their rows do not depend on
  /// position.
  [[nodiscard]] std::shared_ptr<const g::TextPromptContext> Realigned(
      std::span<const g::TextRunnerToken> aligned, std::size_t common,
      std::size_t seam, std::size_t aligned_seam) const override {
    auto out = std::make_shared<NemoChonkPromptContext>();
    out->vision_identity = vision_identity;
    out->ids = ids;
    // Where the next moved image's tokens may begin.
    std::size_t from = common;
    for (const auto& e : images) {
      auto moved = std::make_unique<ImageEntry>();
      moved->image = e->image;
      const std::size_t n = e->tokens();
      if (e->first + n <= common) {
        moved->first = e->first;
      } else if (e->first >= seam) {
        moved->first = e->first - seam + aligned_seam;
      } else if (e->first >= common && e->first + n <= seam) {
        const auto head = aligned.first(std::min(aligned_seam, aligned.size()));
        std::size_t at = from;
        while (at + n <= head.size() && !ImageAt(head, at, e->image->grid, ids))
          ++at;
        if (at + n > head.size())
          return nullptr;
        moved->first = at;
        from = at + n;
      } else {
        return nullptr;
      }
      {
        const std::lock_guard lock(e->mutex);
        moved->rows = e->rows;
      }
      out->images.push_back(std::move(moved));
    }
    if (!out->images.empty())
      out->IdentifyImages();
    return out;
  }
};

class NemoChonkRunner final : public g::HipTextModelRunner,
                              public g::TextLoraCapability {
public:
  NemoChonkRunner(std::shared_ptr<EngineAccess> access,
                  std::unique_ptr<nt::Tokenizer> tok, std::uint32_t max_context,
                  cache::Identity identity, bool durable,
                  speculative::SpeculativeOptions spec_options,
                  std::unique_ptr<v::VisionEncoder> vision)
      : access_(std::move(access)),
        tok_(std::move(tok)),
        max_context_(max_context),
        identity_(std::move(identity)),
        durable_(durable),
        spec_options_(spec_options),
        vision_(std::move(vision)) {
    if (access_->engine->has_mtp())
      spec_ = std::make_unique<NemoChonkVerifyShared>(*access_->engine, *tok_);
    picker_ = std::make_unique<CoupledPicker>();
    if (vision_) {
      vision_identity_ = "nemochonk-vision-v2:" + vision_->identity();
      const auto img = tok_->FindSpecial(nt::control::kImg);
      const auto brk = tok_->FindSpecial(nt::control::kImgBreak);
      const auto end = tok_->FindSpecial(nt::control::kImgEnd);
      if (!img || !brk || !end)
        throw std::runtime_error("vocabulary has no image tokens");
      image_ids_ = {static_cast<g::TextRunnerToken>(*img),
                    static_cast<g::TextRunnerToken>(*brk),
                    static_cast<g::TextRunnerToken>(*end)};
      HipCheck(hipStreamCreateWithFlags(&vision_stream_, hipStreamNonBlocking),
               "vision stream");
    }
  }
  ~NemoChonkRunner() override {
    if (vision_stream_ != nullptr)
      (void)hipStreamDestroy(vision_stream_);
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
    // With the mmproj (--mmproj): images in user and tool messages.
    c.supports_vision = vision_ != nullptr;
    // Checkpoints inside a pass are captured in place (PrefillThrough), so
    // prompt passes keep their Engine::PassLimit() rows.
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
    // Prompt tokens of a pass while another request could join or decodes: an
    // arrival waits for at most one such pass (with resident experts about
    // 1.4 s; 2,048-token passes prefill 6 to 11% slower). Split by blocks so
    // another session's decode step can run between groups (serial: one
    // session a step).
    d.scheduling = g::TextSchedulingProfile{
        .pass_tokens = engine().SharedPassRows(),
        .max_layer_groups = kMaxLayerGroups,
        .max_yield_decode_width =
            static_cast<std::size_t>(Engine::kMaxDecodeBatch)};
    return d;
  }
  [[nodiscard]] g::TextRunnerResourceClaim ResourceClaim() const override {
    const Engine& e = engine();
    g::TextRunnerResourceClaim c;
    // The trunk's and the MTP head's (zero without the sidecar), plus the
    // registered adapter factors.
    c.resident_weights_bytes =
        e.weight_bytes() + e.mtp_weight_bytes() + factors_.Bytes();
    // Per session: its K/V/indexer rows (demand-mapped over max_context),
    // recurrent state, conv histories and logits. Scratch is the engine's.
    c.per_request_state_bytes = e.session_bytes();
    // The encoder's: its weights and image row cache stay, its scratch lives
    // for one image (the largest grid's). The trunk's scratch is the
    // engine's.
    c.temporary_scratch_bytes = 0;
    if (vision_) {
      c.resident_weights_bytes = c.resident_weights_bytes.value_or(0) +
                                 vision_->weight_bytes() +
                                 v::ImageCache::kRowsBytes;
      c.temporary_scratch_bytes =
          v::VisionEncoder::ScratchBytes({v::kMaxGridSide, v::kMaxGridSide});
    }
    if (const auto memory = gufo::hip::QueryAdmissionMemory())
      c.state_capacity_bytes = memory->free_bytes;
    c.retained_snapshot_capacity_bytes = g::HostSnapshotBudgetBytes();
    // Streamed experts: serving sizes the expert cache after the sessions
    // and the prompt cache, whose automatic budget is then a fixed share.
    if (auto* store = e.expert_store()) {
      c.expert_cache.store = store;
      c.expert_cache.headroom_bytes = kExpertHeadroomBytes;
      c.expert_cache.prompt_cache_share_per_session_bytes =
          kStreamedPromptCacheShareBytes;
    }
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

  // ---- text LoRA ----
  g::TextLoraCapability* TextLora() override { return this; }
  g::TextLoraRegistration Register(const std::string& path) override {
    // A fused pass has one plan. Let Gufo group equal selections instead of
    // advertising mixed-scale passes and then decoding every lane separately.
    return factors_.Track([&] { return access_->engine->RegisterLora(path); });
  }
  g::TextLoraRegistration RegisterSteering(const std::string& path,
                                           g::TextAdapterKind kind) override {
    return factors_.Track(
        [&] { return access_->engine->RegisterSteering(path, kind); });
  }
  void Install(
      g::TextRunnerState& state,
      std::shared_ptr<const g::TextLoraSelection> selection) const override {
    auto& st = Require(state);
    bool changed = false;
    {
      const std::lock_guard lock(access_->mutex);
      changed =
          access_->engine->InstallLora(st.session(), std::move(selection));
    }
    if (!changed)
      return;
    if (st.verifier)
      st.verifier->BeginRequest();
    st.decode_screen.reset();
    if (st.session().position() != 0 || st.pending || st.slot().has_logits) {
      st.pending.reset();
      // Unlike noexcept cleanup, installation must surface a reset failure.
      st.adapter().ResetSlot(st.slot());
    }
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
    // Plain text: spellings of control tokens stay text (stop sequences,
    // counts).
    const auto ids = tok_->Encode(text, false);
    return {ids.begin(), ids.end()};
  }
  /// Control-token spellings (the reasoning budget's tags) become tokens.
  [[nodiscard]] std::vector<g::TextRunnerToken> TokenizeControl(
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
    // Images: decoded first (each one's grid sets its tokens), in the order
    // the adapter numbers them.
    const auto parts = ga::Images(request);
    std::vector<std::unique_ptr<ImageEntry>> images(parts.size());
    v::ParallelRanges(
        parts.size(), 1, kDecodeThreads,
        [&](std::size_t begin, std::size_t end) {
          for (std::size_t i = begin; i < end; ++i) {
            const auto& bytes = parts[i]->bytes;
            if (!vision_)
              throw std::invalid_argument(
                  "image input requires the model's mmproj (--mmproj)");
            if (!bytes || bytes->empty())
              throw std::invalid_argument("empty image");
            // detail is ignored, as by the official server: every image is
            // read at its own size up to 1540 pixels a side.
            images[i] = std::make_unique<ImageEntry>();
            images[i]->image = Decoded(*bytes);
          }
        });
    std::vector<nt::ImageTokens> grids;
    for (const auto& entry : images)
      grids.push_back({entry->image->grid.cols, entry->image->grid.rows});
    // The template writes <s> itself; nothing is added around it.
    const nt::Rendered rendered = ga::Render(request);
    nt::PromptTokens pt;
    std::string err;
    if (!nt::Tokenize(*tok_, rendered, grids, &pt, &err))
      throw std::invalid_argument("NemoChonk prompt: " + err);
    g::TextPreparedPrompt p;
    p.tokens.assign(pt.ids.begin(), pt.ids.end());
    if (!images.empty()) {
      if (pt.images.size() != images.size())
        throw std::logic_error("NemoChonk prompt lost an image");
      for (const auto& span : pt.images)
        images.at(static_cast<std::size_t>(span.image))->first = span.first;
      // Prompt order (the template may move an image first in its turn).
      std::stable_sort(
          images.begin(), images.end(),
          [](const auto& a, const auto& b) { return a->first < b->first; });
      auto context = std::make_shared<NemoChonkPromptContext>();
      context->images = std::move(images);
      context->vision_identity = vision_identity_;
      context->ids = image_ids_;
      context->IdentifyImages();
      p.context = std::move(context);
    }
    // System prompts and tools: the prefix other conversations share.
    p.shared_prefix_tokens = pt.shared_prefix_tokens;
    // The last user turn is mutable framing: a following user turn joins it.
    p.cache_prefix_tokens = pt.stable_prefix_tokens;
    return p;
  }
  /// Counts without GPU work: images are decoded for their grids, never
  /// encoded.
  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const g::ChatRequest& request) const override {
    const auto p = PreparePrompt(request);
    return p ? std::optional<std::size_t>(p->tokens.size()) : std::nullopt;
  }
  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const g::ChatRequest& request) const override {
    return ga::Render(request).Text();
  }
  void SetPromptContext(
      g::TextRunnerState& state,
      std::shared_ptr<const g::TextPromptContext> context) const override {
    auto& st = Require(state);
    auto prompt =
        std::dynamic_pointer_cast<const NemoChonkPromptContext>(context);
    if (context != nullptr && prompt == nullptr)
      throw std::invalid_argument("model does not support this prompt context");
    st.prompt = std::move(prompt);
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
    auto& s = a.AsSlot(slot);
    auto state = std::make_unique<NemoChonkState>(s, a);
    if (spec_) {
      auto target = std::make_unique<NemoChonkTargetExecutor>(*spec_, s);
      auto drafter = std::make_unique<NemoChonkMtpDraftBackend>(*spec_, s);
      state->executor = target.get();
      state->drafter = drafter.get();
      state->verifier = std::make_unique<speculative::SpeculativeVerifier>(
          std::move(target), std::move(drafter), spec_options_);
    }
    return state;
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

  /// The first token streams before the prompt snapshot: it is selected
  /// (its draw spent) and kept as the pending selection, so decoding starts
  /// from exactly this token.
  [[nodiscard]] std::optional<g::TextDecodeSelection> PreviewFirstToken(
      g::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    auto& st = Require(state);
    auto selection = SelectNext(st, sampler);
    if (!selection.stop)
      st.pending = selection;
    return selection;
  }
  /// A new request on a reused prefix: a selection the last request made
  /// (with its own sampler) is not this one's, and the draft policy starts
  /// over. A restore clears the history. An exact cache hit can go straight
  /// to decoding without another prefill pass to rebuild it.
  void PreparePrefixReuse(
      g::TextRunnerState& state,
      std::span<const g::TextRunnerToken> prefix) const override {
    auto& st = Require(state);
    st.session().SetHistory(
        std::vector<std::int32_t>(prefix.begin(), prefix.end()));
    st.pending.reset();
    st.decode_screen.reset();
    if (st.verifier)
      st.verifier->BeginRequest();
    StartPromptViews(st, prefix);
  }

  /// Reclaim wide scratch left by a prompt that stopped between passes.
  void Idle() const override {
    const std::lock_guard lock(access_->mutex);
    (void)hipStreamSynchronize(access_->engine->stream());
    access_->engine->ReleasePrefillScratch();
  }

  // ---- execution ----
  /// One engine pass (at most Engine::PassLimit() tokens and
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
    const std::lock_guard lock(access_->mutex);
    Engine& e = *access_->engine;
    const std::size_t n = PassTokens(e, prompt, offset, max_input_tokens);
    // A capture needs the whole pass at once (its wide scratch mapped).
    if (!e.CanCaptureInPass(offset, n, boundary) || !e.PreparePassRows(n))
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
      e.Decode(session, std::span<const std::int32_t>(&id, 1), nullptr,
               st.decode_screen);
      e.Synchronize("decode");
    } catch (...) {
      SettleEngine();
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
        advances.size() > static_cast<std::size_t>(Engine::kMaxDecodeBatch) ||
        !CanShareLoraPlan(advances)) {
      g::TextModelRunner::AdvanceBatch(advances);
      return;
    }
    std::vector<NemoChonkState*> states;
    std::vector<Session*> sessions;
    std::vector<std::int32_t> ids;
    std::vector<std::exception_ptr*> failures;
    // Allocate before touching any session. An allocation failure between
    // pushes must not leave the parallel lane arrays out of step.
    states.reserve(advances.size());
    sessions.reserve(advances.size());
    ids.reserve(advances.size());
    failures.reserve(advances.size());
    std::array<bool, Engine::kMaxDecodeBatch> lora_failed{};
    // One screen for the pass: the widest the sessions need.
    std::optional<HeadScreen> screen = 0.0F;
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
        states.push_back(&st);
        sessions.push_back(&session);
        ids.push_back(static_cast<std::int32_t>(a.token));
        failures.push_back(a.failure);
        screen = WiderScreen(screen, st.decode_screen);
      } catch (...) {
        fail(a);
      }
    }
    if (sessions.empty())
      return;
    for (auto* st : states)
      st->slot().has_logits = false;
    try {
      const std::lock_guard lock(access_->mutex);
      e.DecodeBatch(sessions, ids, screen,
                    std::span<bool>(lora_failed.data(), states.size()));
      e.Synchronize("batched decode");
    } catch (...) {
      SettleEngine();
      // A caller without an error slot still needs every written lane reset.
      for (auto* st : states)
        st->Invalidate();
      for (auto* failure : failures)
        if (failure)
          *failure = std::current_exception();
      if (std::ranges::find(failures, nullptr) != failures.end())
        throw;
      return;
    }
    bool unhandled = false;
    for (std::size_t i = 0; i < states.size(); ++i) {
      if (lora_failed[i]) {
        states[i]->Invalidate();
        if (failures[i] == nullptr)
          unhandled = true;
        else
          hip::ReportNonfiniteLora(failures[i]);
      } else {
        states[i]->slot().has_logits = true;
      }
    }
    if (unhandled)
      hip::ReportNonfiniteLora(nullptr);
  }

  /// Several MTP sessions at once: each step is DecodeStep's, and the
  /// sessions' verifications run together (SpeculativeVerifier::VerifyBatch:
  /// up to Engine::kMaxVerifyBatch sessions and Engine::kMaxBatchRows rows a
  /// pass).
  [[nodiscard]] std::vector<g::TextDecodeStep> DecodeBatch(
      std::span<const g::TextRunnerDecode> decodes) const override {
    if (!spec_ || decodes.size() < 2 || !CanShareLoraPlan(decodes))
      return g::TextModelRunner::DecodeBatch(decodes);
    const std::size_t n = decodes.size();
    std::vector<g::TextDecodeStep> steps(n);
    std::vector<std::exception_ptr> failures(n);
    std::vector<sampling::SamplerState> working;
    working.reserve(n);
    // A coupled session's verifier runs greedy (CoupledVerifierSampler).
    std::vector<sampling::SamplerState> verifier_samplers(
        n, CoupledVerifierSampler());
    std::vector<std::array<sampling::TokenId, 1>> current(n);
    std::vector<std::size_t> spec;
    std::vector<std::uint32_t> budgets(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
      const auto& d = decodes[i];
      working.emplace_back(d.sampler.get());
      if (d.max_tokens == 0)
        continue;
      try {
        auto& st = Require(d.state.get());
        if (!Anchor(st, working[i], steps[i]))
          continue;
        const std::size_t budget = Budget(st, d.max_tokens);
        if (budget == 0) {
          Advance(st, steps[i].selections.front().token);
          continue;
        }
        // A guided step's tree reports no logprobs: one token at a time.
        if (working[i].config().logprobs &&
            NemoChonkGuided(working[i], tok_->VocabSize())) {
          Advance(st, steps[i].selections.front().token);
          continue;
        }
        budgets[i] = static_cast<std::uint32_t>(budget);
        current[i][0] =
            static_cast<sampling::TokenId>(steps[i].selections.front().token);
        verifier_samplers[i] =
            CoupledVerifierSampler(working[i].config().logprobs);
        spec.push_back(i);
      } catch (...) {
        steps[i].failure = std::current_exception();
      }
    }
    const auto group_width = static_cast<std::size_t>(Engine::kMaxVerifyBatch);
    for (std::size_t g0 = 0; g0 < spec.size(); g0 += group_width) {
      const auto group =
          std::span(spec).subspan(g0, std::min(group_width, spec.size() - g0));
      // One verification pass for the group: the sessions' MTP steps run
      // together, and the pass's rows go to the likeliest drafts of any
      // session (NemoChonkMtpDraftBackend::ProposeBatch).
      std::vector<speculative::SpeculativeVerifier::StepRequest> requests;
      for (const std::size_t i : group) {
        auto& st = Require(decodes[i].state.get());
        const auto coupled = NemoChonkCoupled(working[i], tok_->VocabSize());
        st.executor->SetSampled(NemoChonkReadsRows(working[i]),
                                NemoChonkSampledScreen(working[i]),
                                MakeFilteredRows(working[i].config()));
        const auto guided = NemoChonkGuided(working[i], tok_->VocabSize());
        st.executor->SetCoupled(coupled);
        st.executor->SetGuided(guided, working[i]);
        st.drafter->SetCoupled(coupled);
        st.drafter->SetGuided(guided, working[i]);
        requests.push_back(
            {*st.verifier, current[i],
             static_cast<std::uint32_t>(st.session().position()), current[i][0],
             tok_->eos_id(), budgets[i],
             coupled || guided ? verifier_samplers[i] : working[i],
             &failures[i]});
      }
      std::vector<speculative::SpeculativeVerifier::StepResult> results;
      try {
        WithVerificationLock([&] {
          spec_->SetBatchSessions(group.size());
          results = speculative::SpeculativeVerifier::VerifyBatch(requests);
          spec_->SettleAll();
        });
      } catch (...) {
        SettleEngine();
        for (const std::size_t i : group) {
          auto& st = Require(decodes[i].state.get());
          st.Invalidate();
          steps[i].failure = std::current_exception();
        }
        continue;
      }
      for (std::size_t k = 0; k < group.size(); ++k) {
        const std::size_t i = group[k];
        auto& st = Require(decodes[i].state.get());
        if (failures[i]) {
          st.Invalidate();
          steps[i].failure = failures[i];
          continue;
        }
        Finish(st, std::move(results[k]), working[i], steps[i]);
      }
    }
    for (std::size_t i = 0; i < n; ++i)
      decodes[i].sampler.get().CopyDrawStateFrom(working[i]);
    return steps;
  }

  /// MTP decoding through the core speculative verifier: the step's first
  /// token (a pending selection, or one selected from the session's logits)
  /// is the verifier's current token; the MTP head drafts after it
  /// (NemoChonkMtpDraftBackend) and one Verify runs them all. The accepted
  /// drafts follow the first token; the verifier's correction is the next
  /// step's first token (selected, its draw spent, not yet run). Greedy
  /// verification rows have the arithmetic of one-token decodes, so greedy
  /// output is that of plain decoding.
  [[nodiscard]] g::TextDecodeStep DecodeStep(
      g::TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    // A guided step's tree reports no logprobs: such requests decode one
    // token at a time.
    if (!spec_ || max_tokens < 2 ||
        (sampler.config().logprobs &&
         NemoChonkGuided(sampler, tok_->VocabSize())))
      return g::TextModelRunner::DecodeStep(state, max_tokens, sampler);
    auto& st = Require(state);
    g::TextDecodeStep step;
    sampling::SamplerState working(sampler);
    if (Anchor(st, working, step)) {
      const std::size_t budget = Budget(st, max_tokens);
      if (budget == 0) {
        Advance(st, step.selections.front().token);
      } else {
        const std::array<sampling::TokenId, 1> current{
            static_cast<sampling::TokenId>(step.selections.front().token)};
        speculative::SpeculativeVerifier::StepResult result;
        try {
          WithVerificationLock([&] {
            spec_->SetBatchSessions(1);
            std::optional<speculative::SpeculativeVerifier::StepResult> tree;
            // Coupled sampling verifies like greedy decoding, with each row's
            // coupled pick as its prediction (the tree included).
            const auto coupled = NemoChonkCoupled(working, tok_->VocabSize());
            const auto guided = NemoChonkGuided(working, tok_->VocabSize());
            st.executor->SetCoupled(coupled);
            st.executor->SetGuided(guided, working);
            st.drafter->SetCoupled(coupled);
            st.drafter->SetGuided(guided, working);
            // The tree reports no logprobs.
            if (((coupled || guided) && !working.config().logprobs) ||
                (working.config().can_use_unmodified_argmax() &&
                 !working.config().logprobs))
              tree = st.executor->TryVerifyGreedyTree(
                  current[0], static_cast<std::uint32_t>(budget),
                  st.drafter->guide());
            if (tree.has_value()) {
              result = std::move(*tree);
            } else {
              st.executor->SetSampled(NemoChonkReadsRows(working),
                                      NemoChonkSampledScreen(working),
                                      MakeFilteredRows(working.config()));
              auto greedy = CoupledVerifierSampler(working.config().logprobs);
              result = st.verifier->VerifyStep(
                  current, static_cast<std::uint32_t>(st.session().position()),
                  current[0], tok_->eos_id(),
                  static_cast<std::uint32_t>(budget),
                  coupled || guided ? greedy : working);
              spec_->SettleAll();
            }
          });
        } catch (...) {
          SettleEngine();
          st.Invalidate();
          throw;
        }
        Finish(st, std::move(result), working, step);
      }
    }
    sampler.CopyDrawStateFrom(working);
    return step;
  }

private:
  // Pending verifications belong to the shared engine. Abandon them under
  // the same lock as the pass. Callers invalidate slots after unlocking:
  // ResetSlot takes this mutex and can wait for cache readers.
  template<class Run>
  void WithVerificationLock(Run run) const {
    const std::lock_guard lock(access_->mutex);
    try {
      run();
    } catch (...) {
      spec_->Abandon();
      throw;
    }
  }

  [[nodiscard]] const Engine& engine() const { return *access_->engine; }

  /// After a failed step (the engine lock not held): nothing of it reaches
  /// the next one.
  void SettleEngine() const {
    const std::lock_guard lock(access_->mutex);
    access_->engine->Settle();
  }

  /// The step's first token (SelectNext's), published. False at a stop.
  [[nodiscard]] bool Anchor(NemoChonkState& st, sampling::SamplerState& working,
                            g::TextDecodeStep& step) const {
    g::TextDecodeSelection anchor = SelectNext(st, working);
    if (anchor.stop) {
      step.stop = true;
      step.terminal_logprobs = std::move(anchor.logprobs);
      return false;
    }
    working.Accept(anchor.token);
    step.selections.push_back(std::move(anchor));
    return true;
  }

  /// Tokens the verifier may emit after the first token: the step's
  /// remaining budget, with every verified row and the correction inside
  /// the context. Zero: the step only runs its first token.
  [[nodiscard]] std::size_t Budget(const NemoChonkState& st,
                                   std::size_t max_tokens) const {
    const std::size_t pos = st.session().position();
    if (pos + 1 >= max_context_)
      return 0;
    return std::min<std::size_t>({max_tokens - 1, max_context_ - pos - 1,
                                  std::numeric_limits<std::uint32_t>::max()});
  }

  /// Publishes the verifier's accepted drafts; its correction becomes the
  /// pending first token of the next step (or this step's stop).
  void Finish(NemoChonkState& st,
              speculative::SpeculativeVerifier::StepResult result,
              sampling::SamplerState& working, g::TextDecodeStep& step) const {
    const auto& emitted = result.emitted_tokens;
    for (std::size_t i = 0; i < emitted.size(); ++i) {
      // A guided row that did not prove its token: the next step selects it
      // from the session's logits (SelectNext).
      if (emitted[i] == NemoChonkTargetExecutor::kUnresolved)
        break;
      auto logprobs = i < result.logprobs.size()
                          ? std::optional(std::move(result.logprobs[i]))
                          : std::nullopt;
      auto sel = Selection(st, static_cast<g::TextRunnerToken>(emitted[i]),
                           std::move(logprobs));
      if (sel.stop) {
        step.stop = true;
        step.terminal_logprobs = std::move(sel.logprobs);
        break;
      }
      if (i + 1 == emitted.size()) {
        st.pending = std::move(sel);
        break;
      }
      working.Accept(sel.token);
      step.selections.push_back(std::move(sel));
    }
    step.draft_rounds = result.draft_count > 0 ? 1 : 0;
    step.draft_tokens = result.draft_count;
    step.draft_accepted_tokens = result.accepted_count;
    step.execution_plan = {.kind = result.physical_width > 1
                                       ? g::TextExecutionPlanKind::kBatched
                                       : g::TextExecutionPlanKind::kSerial,
                           .physical_width = result.physical_width};
  }

  /// The tokens one engine pass from `offset` runs (at most
  /// Engine::PassLimit() and `max_input_tokens`).
  [[nodiscard]] static std::size_t PassTokens(
      const Engine& e, std::span<const g::TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::span<const std::size_t> boundaries = {}) {
    // A capture lies before the pass's end.
    const std::size_t cover = boundaries.empty() || boundaries.back() < offset
                                  ? 0
                                  : boundaries.back() - offset + 1;
    return e.PromptPassRows(prompt.size() - offset,
                            std::max<std::size_t>(max_input_tokens, 1), cover);
  }

  /// Views of `prompt` for the session's context copies (MTP drafting), built
  /// in the background; the slot keeps those of its latest prompt. Only an
  /// optimization: without them the drafting is what it was.
  void StartPromptViews(NemoChonkState& st,
                        std::span<const g::TextRunnerToken> prompt) const {
    if (!spec_ || prompt.empty())
      return;
    auto& slot = st.slot();
    if (const auto views = slot.prompt_views(); views && views->IsOf(prompt))
      return;
    speculative::ViewTokenizer tokenizer;
    tokenizer.append = [tok = tok_](std::uint32_t id, std::string& text) {
      // Images' tokens lie past the vocabulary.
      if (id >= tok->VocabSize() || tok->IsSpecial(id))
        return false;
      text += tok->TokenBytes(id);
      return true;
    };
    tokenizer.encode = [tok = tok_](std::string_view text,
                                    std::vector<std::uint32_t>& ids) {
      tok->EncodeOrdinary(text, &ids);
    };
    std::shared_ptr<const speculative::PromptViews> views;
    try {
      views = std::make_shared<speculative::PromptViews>(prompt,
                                                         std::move(tokenizer));
    } catch (const std::exception&) {
    }
    slot.SetPromptViews(std::move(views));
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
    StartPromptViews(st, prompt);
    if (offset != session.position())
      throw std::logic_error(
          "NemoChonk prefill offset does not match the session position");
    if (offset >= prompt.size())
      throw std::logic_error("NemoChonk prefill has no input");
    const std::size_t n =
        PassTokens(engine(), prompt, offset, max_input_tokens, boundaries);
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
    // The prompt up to this pass is the session's context (draft lookups).
    if (session.history().size() != offset) {
      std::vector<std::int32_t> known(prompt.begin(), prompt.begin() + offset);
      session.SetHistory(known);
    }
    st.pending.reset();
    const std::vector<std::int32_t> ids(prompt.begin() + offset,
                                        prompt.begin() + offset + n);
    // Image rows inside this pass replace their [IMG] tokens' embeddings
    // (encoded on first use, outside the engine lock).
    const auto input_rows = ImageInputRows(st, offset, n);
    st.slot().BeforeWrite(offset, offset + n);
    st.slot().has_logits = false;
    std::unique_lock lock(access_->mutex);
    session.SetInputRows(input_rows);
    struct ClearRows {
      Session& s;
      ~ClearRows() { s.SetInputRows({}); }
    } clear_rows{session};
    // Layered prefill: the host's decode round runs between block groups
    // without the engine lock (the engine waits for its pass before
    // yielding, and decode uses its own scratch).
    const PrefillYield yield{static_cast<int>(st.prefill_yield_groups()),
                             [&] {
                               lock.unlock();
                               try {
                                 st.YieldPrefill();
                               } catch (...) {
                                 lock.lock();
                                 throw;
                               }
                               lock.lock();
                             },
                             st.cancelled};
    const PrefillYield* y =
        yield.groups >= 2 || yield.cancelled ? &yield : nullptr;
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
    // Both paths synchronize the prefill pass before returning, and any
    // in-pass checkpoint consumers have returned. Decode uses its own
    // scratch, so give the wide mapping back before generation starts.
    if (last)
      access_->engine->ReleasePrefillScratch();
    st.slot().has_logits = last;
    return {.consumed_tokens = n, .decode_ready = last};
  }

  /// SelectNext's selection from a device logits row (the engine lock
  /// held). `argmax`: the row's argmax when already known (greedy).
  [[nodiscard]] g::TextDecodeSelection SelectRow(
      NemoChonkState& st, sampling::SamplerState& sampler, const float* logits,
      const std::int32_t* argmax) const {
    auto& e = *access_->engine;
    // A grammar or a reasoning budget: the choice among the tokens it allows
    // (every caller passes the session's frontier logits).
    if (const auto g = NemoChonkGuided(sampler, tok_->VocabSize());
        g && logits == st.session().logits()) {
      st.decode_screen = g->screen;
      const auto token = static_cast<g::TextRunnerToken>(
          GuidedSelect(e, st.session(), *picker_, *g, sampler));
      if (!sampler.config().logprobs)
        return Selection(st, token, {});
      if (st.session().logits_screened())
        e.FullLogits(st.session());
      return Selection(
          st, token,
          sampling::CollectLogprobs(HostLogits(st, st.session().logits()),
                                    token, sampler.config().logprobs));
    }
    st.decode_screen = NemoChonkDecodeScreen(sampler);
    // Coupled sampling: the row's coupled pick for this position, on the
    // device, from logits that keep every row the min-p threshold can keep.
    if (const auto c = NemoChonkCoupled(sampler, tok_->VocabSize())) {
      if (logits == st.session().logits() && st.session().logits_screened() &&
          (!c->screen || st.session().logits_margin() > *c->screen))
        e.FullLogits(st.session());
      const auto pos = static_cast<std::uint32_t>(st.session().position());
      std::int32_t id = -1;
      float value = 0.0F;
      picker_->Pick(e.stream(), logits, 1, &pos, *c, &id, &value);
      if (id >= 0 && static_cast<std::size_t>(id) < tok_->VocabSize() &&
          std::isfinite(value)) {
        const auto token = static_cast<g::TextRunnerToken>(id);
        if (!sampler.config().logprobs)
          return Selection(st, token, {});
        return Selection(
            st, token,
            sampling::CollectLogprobs(HostLogits(st, logits), token,
                                      sampler.config().logprobs));
      }
    }
    // Greedy without logprobs: the device argmax, when the sampler (grammar,
    // penalties, a forced budget end) accepts it.
    if (sampler.config().temperature == 0.0F && !sampler.config().logprobs) {
      std::int32_t id = argmax != nullptr ? *argmax : -1;
      float value = 0.0F;
      if (argmax == nullptr) {
        // The id and its logit in one round trip.
        e.ArgmaxHost(logits, 1, &id, &value);
      } else if (id >= 0 && static_cast<std::uint32_t>(id) < Config::kVocab) {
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
    // Screened session logits hold only the rows within their margin of the
    // maximum: whole ones unless the sampler's filters keep no others.
    if (logits == st.session().logits() && st.session().logits_screened()) {
      const auto need = NemoChonkSampledScreen(sampler);
      if (!need || st.session().logits_margin() > need->margin ||
          (need->bounds && !st.session().logits_bounded()))
        e.FullLogits(st.session());
    }
    if (const auto f = MakeFilteredRows(sampler.config());
        f && !sampler.config().logprobs) {
      // From the exact values and the others' bounds, when those prove the
      // choice, then from the whole row.
      for (;;) {
        const bool screened =
            logits == st.session().logits() && st.session().logits_screened();
        const bool bounded = f->Bounds(screened);
        const auto rule = f->Rule(0, bounded);
        const auto listed = MakeListedRow(
            *picker_->Near(e.stream(), logits,
                           static_cast<std::uint32_t>(tok_->VocabSize()),
                           {&rule, 1}),
            bounded);
        if (const auto target =
                FilteredDistribution(sampler.config(), *f, listed))
          return Selection(st,
                           static_cast<g::TextRunnerToken>(
                               target->Sample(sampler.mutable_rng_state())),
                           {});
        if (!screened)
          break;
        e.FullLogits(st.session());
      }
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
    const auto row =
        picker_->HostRow(access_->engine->stream(), logits, Config::kVocab);
    st.host_logits.assign(row.begin(), row.end());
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
      server::Logger::Warn("nemochonk cache", m);
    };
    hooks.info = [](std::string_view m) {
      server::Logger::Info("nemochonk cache", m);
    };
    if (transfers) {
      hooks.transfer_streams = transfers->native_streams;
      hooks.transfer_leases = transfers->leases;
    }
    return gufo::hip::CreateHipComponentCacheResources(
        std::make_unique<NemoChonkCacheAdapter>(access_, identity_, durable_),
        ledger, std::move(hooks));
  }

  /// The decoded image of `bytes`, from the cache or decoded here.
  [[nodiscard]] std::shared_ptr<const v::DecodedImage> Decoded(
      std::span<const std::uint8_t> bytes) const {
    crypto::Sha256Hasher h;
    h.Update(bytes);
    const v::ImageDigest digest = h.Finish();
    return image_cache_.Decoded(digest, [&] {
      auto out = std::make_shared<v::DecodedImage>();
      out->digest = digest;
      try {
        out->image = v::DecodeImage(bytes);
      } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("image decode failed: ") +
                                    e.what());
      }
      out->grid = v::PlanGrid(out->image.width, out->image.height);
      return std::shared_ptr<const v::DecodedImage>(std::move(out));
    });
  }

  /// Gives each image its encoder rows: from the image cache, or encoded
  /// here, several small images together. Between submissions, the host's
  /// decode round runs for other requests, and a cancelled request stops.
  void EnsureRows(NemoChonkState& st,
                  std::span<ImageEntry* const> entries) const {
    const auto find = [&](ImageEntry& e) {
      const std::lock_guard lock(e.mutex);
      if (e.rows == nullptr)
        e.rows = image_cache_.FindRows(e.image->digest);
      if (e.rows != nullptr && e.rows->count != e.image->grid.embeddings())
        throw std::logic_error("nemochonk: cached image rows do not match");
      return e.rows != nullptr;
    };
    std::vector<ImageEntry*> missing;
    for (auto* e : entries)
      if (!find(*e))
        missing.push_back(e);
    if (missing.empty())
      return;
    const std::lock_guard lock(vision_mutex_);
    v::VisionEncoder::Hooks hooks;
    hooks.check = [&] {
      if (st.cancelled && st.cancelled())
        throw PrefillCancelled();
    };
    if (st.prefill_yield_groups() >= 2)
      hooks.yield = [&] { st.YieldPrefill(); };
    for (std::size_t next = 0; next < missing.size();) {
      std::vector<v::VisionEncoder::Input> inputs;
      std::vector<ImageEntry*> encoded;
      std::vector<std::shared_ptr<v::ImageRows>> rows;
      std::size_t patches = 0;
      for (; next < missing.size(); ++next) {
        auto& e = *missing[next];
        // Another request, or this one, may have encoded the same image.
        if (find(e))
          continue;
        const auto& [digest, img, grid] = *e.image;
        if (std::ranges::any_of(encoded, [&](const auto* other) {
              return other->image->digest == digest;
            }))
          break;
        patches += grid.patches();
        if (!inputs.empty() && patches > v::VisionEncoder::kBatchPatches)
          break;
        auto out = std::make_shared<v::ImageRows>();
        out->count = grid.embeddings();
        HipCheck(gufo::hip::AllocateDevice(
                     reinterpret_cast<void**>(&out->device), out->bytes()),
                 "image rows");
        inputs.push_back({grid, out->device, [&](std::span<float> pixels) {
                            v::Preprocess(img.rgb, img.width, img.height, grid,
                                          pixels);
                          }});
        rows.push_back(std::move(out));
        encoded.push_back(&e);
      }
      vision_->Encode(inputs, vision_stream_, hooks);
      for (std::size_t i = 0; i < encoded.size(); ++i) {
        image_cache_.PutRows(encoded[i]->image->digest, rows[i]);
        const std::lock_guard entry_lock(encoded[i]->mutex);
        encoded[i]->rows = std::move(rows[i]);
      }
    }
  }

  /// The input rows of the images a pass of `n` tokens from `offset`
  /// reaches: one span per image row (its [IMG] tokens; the [IMG_BREAK] and
  /// [IMG_END] after them stay tokens).
  [[nodiscard]] std::vector<Session::InputRows> ImageInputRows(
      NemoChonkState& st, std::size_t offset, std::size_t n) const {
    std::vector<Session::InputRows> out;
    if (!st.prompt)
      return out;
    std::vector<ImageEntry*> entries;
    for (const auto& e : st.prompt->images)
      if (e->first < offset + n && e->first + e->tokens() > offset)
        entries.push_back(e.get());
    EnsureRows(st, entries);
    for (const auto* e : entries) {
      const auto cols = static_cast<std::size_t>(e->image->grid.cols);
      for (int r = 0; r < e->image->grid.rows; ++r) {
        const auto row = static_cast<std::size_t>(r);
        out.push_back({e->first + row * (cols + 1), cols,
                       e->rows->device + row * cols * v::kOutputWidth});
      }
    }
    return out;
  }

  std::shared_ptr<EngineAccess> access_;
  mutable hip::ResidentLoraFactors factors_;
  /// Shared with the threads that build prompt views (PromptViews).
  std::shared_ptr<const nt::Tokenizer> tok_;
  std::uint32_t max_context_;
  cache::Identity identity_;
  bool durable_;
  std::unique_ptr<NemoChonkVerifyShared> spec_;  // engine with MTP
  std::unique_ptr<CoupledPicker> picker_;        // SelectRow's coupled picks
  speculative::SpeculativeOptions spec_options_;
  std::unique_ptr<v::VisionEncoder> vision_;  // with --mmproj
  std::string vision_identity_;
  ImageTokenIds image_ids_;
  mutable v::ImageCache image_cache_;
  mutable std::mutex vision_mutex_;
  hipStream_t vision_stream_{nullptr};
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
     << "pass_rows=" << engine.PassLimit()
     << '\n'
     // Streamed blocks run unfolded experts: their states differ.
     << (engine.expert_store() ? "routed_experts=streamed\n" : "")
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

namespace {

/// GPU memory the process holds beside the counted allocations: the runtime's
/// queues, kernel code and pools (measured), without the transfer streams.
constexpr std::uint64_t kRuntimeBytes = std::uint64_t{371} << 20;

/// What the whole model will hold: the engine, and what the runner adds.
ext::MemoryNeed ModelNeed(const Engine::Need& engine,
                          const v::VisionEncoder* vision, bool mtp,
                          std::size_t session_count) {
  hip::CountingSink runner;
  CoupledPicker::Count(runner);
  if (mtp)
    NemoChonkVerifyShared::Count(runner);
  const std::uint64_t sessions = std::max<std::size_t>(1, session_count);
  return {.weight_bytes = engine.weight_bytes +
                          (vision != nullptr ? vision->HeapBytes() : 0),
          .managed_bytes = engine.managed_bytes,
          .buffer_bytes =
              engine.buffer_bytes + runner.bytes() + kRuntimeBytes +
              gufo::hip::PlanComponentTransfers(sessions).native_streams *
                  gufo::hip::kTransferStreamBytes,
          .state_bytes = sessions * engine.session_bytes,
          .host_bytes = engine.host_bytes + runner.host_bytes(),
          .growth_bytes = sessions * engine.session_growth_bytes,
          // A load that streams its experts makes itself fit: nobody has to be
          // warned.
          .error_bytes = engine.streamed ? std::nullopt
                                         : std::optional<std::uint64_t>(
                                               ext::kCountedNeedErrorBytes)};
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
    ExpertStreaming streaming;
    if (const auto* stream =
            ext::FindOption<bool>(options.provider_options, "--stream-experts"))
      streaming.stream = *stream;
    if (const auto* bytes = ext::FindOption<std::int64_t>(
            options.provider_options, "--expert-cache-bytes")) {
      if (*bytes <= 0) {
        if (error)
          *error = "nemochonk: --expert-cache-bytes must be positive";
        return nullptr;
      }
      if (streaming.stream == false) {
        if (error)
          *error =
              "nemochonk: --expert-cache-bytes sizes the streamed expert "
              "cache, which --stream-experts=false turns off: drop one";
        return nullptr;
      }
      streaming.cache_bytes = static_cast<std::uint64_t>(*bytes);
    }
    if (!options.vision_model_path.empty()) {
      std::error_code size_error;
      const auto bytes =
          std::filesystem::file_size(options.vision_model_path, size_error);
      if (!size_error)
        streaming.other_resident_bytes = bytes;
    }
    // Serving refuses a RAM prompt cache without room above the host reserve.
    if (options.ram_cache.enabled)
      streaming.host_free_bytes =
          ::gufo::mem::HostReserveBytes() + kMinPromptCacheBytes;
    // The vision projector (--mmproj): validated here, uploaded after
    // the trunk so its weights are resident from the start.
    std::unique_ptr<v::VisionEncoder> vision;
    if (!options.vision_model_path.empty()) {
      vision = v::VisionEncoder::Open(options.vision_model_path, &why);
      if (!vision) {
        if (error)
          *error = "nemochonk: mmproj: " + why;
        return nullptr;
      }
    }
    const auto announce = [&](const Engine::Need& engine) {
      ext::AnnounceNeed(ModelNeed(engine, vision.get(), !mtp_path.empty(),
                                  options.session_count));
    };
    auto access = std::make_shared<EngineAccess>();
    access->engine =
        Engine::Load(options.model_path, max_context, &why, mtp_path,
                     options.reader, streaming, announce);
    if (!access->engine) {
      if (error)
        *error = "nemochonk: " + why;
      return nullptr;
    }
    server::Logger::Info(
        "nemochonk",
        access->engine->side_concurrent()
            ? "event=side_stream concurrent=true"
            : "event=side_stream concurrent=false: no separate hardware queue "
              "found at load, decoding runs without weight prefetch");
    if (access->engine->expert_store()) {
      const auto& d = access->engine->streaming_decision();
      const std::string resident =
          std::to_string(access->engine->weight_bytes() >> 20) +
          " MiB resident weights";
      server::Logger::Info(
          "nemochonk",
          d.needed_bytes != 0
              ? expert_stream::DescribeResidency(d) + " (" + resident + ")"
              : "streaming routed experts: " + resident);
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
    if (vision)
      vision->Upload();
    // The engine clamps the context to the GGUF's trained length: the
    // runner advertises that, so requests stop at the length limit.
    const auto context =
        static_cast<std::uint32_t>(access->engine->max_context());
    return std::make_shared<NemoChonkRunner>(
        std::move(access), std::move(tok), context, std::move(identity),
        !fingerprint.empty(),
        NemoChonkSpeculativeOptions(options.speculative.max_draft_tokens,
                                    options.speculative.min_draft_tokens),
        std::move(vision));
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("nemochonk: ") + e.what();
    return nullptr;
  }
}

}  // namespace gufo::models::nemochonk
