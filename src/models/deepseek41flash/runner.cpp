#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/experimental/device_lora.hpp>
#include <gufo/ext/experimental/expert_stream.hpp>
#include <gufo/ext/experimental/text_tp.hpp>
#include <gufo/ext/experimental/tp_communicator.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/text.hpp>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat_template.hpp"
#include "continuation_adapter.hpp"
#include "dspark_sampler.hpp"
#include "engine.hpp"
#include "provider_options.hpp"
#include "runtime/expert_store.h"
#include "text_contract.hpp"
#include "vision/encoder.hpp"
#include "vision/prompt.hpp"

namespace gufo::models::deepseek_v41_flash {
namespace {

using namespace gufo::ext;

constexpr std::string_view kStateAbi = "deepseek-v4.1-flash-gfx1151-state-v1";

// The memory left to a streamed model's expert cache depends on the RAM cache,
// so its automatic budget is room for checkpoints of a whole context: one per
// session, or one in all with a disk cache, from which conversations evicted
// from RAM restore in milliseconds.
// The budget is at least this much in all. One checkpoint per session leaves
// a single session nothing to branch from: the conversation's frontier evicts
// the checkpoint a rewritten reply or a side request would restore, and the
// whole history prefills again. With a disk cache, Gufo also charges the disk
// checkpoints' token lists to the RAM cache's metadata, about a tenth of the
// budget, and they grow with the conversations on disk (gufo-org/gufo#1329).
// 1 GiB holds those of about five 67K-token agent sessions (E128).
constexpr std::size_t kRamFloorBytes = std::size_t{1} << 30;
// Free memory the expert cache leaves once serving sizes it after the
// sessions: buffers the first prompt still allocates (~0.8 GiB measured at 1,
// 2 and 4 sessions), transient prefill peaks (~0.3-0.6 GiB) and margin
// against swap.
constexpr std::size_t kExpertHeadroomBytes = std::size_t{2} << 30;
// Free memory a wide prefill keeps beside its rows and the expert store's
// floor: the routed kernels' per-pass temporaries, which double with the
// batch, and the dense kernels' scratch growing to the wide batch.
constexpr std::uint64_t kWidePrefillMarginBytes = std::uint64_t{512} << 20;
// Prompt-cache transfer streams besides each session's own: one capture or
// restore batch leases at most this many. Gufo's default of 64 holds about
// 0.4 GiB more GPU memory, which streamed builds lose from the expert cache.
constexpr std::size_t kBatchTransferStreams = 16;
// Sessions of one decode pass.
constexpr std::size_t kMaxDecodeWidth = 8;

// The RAM cache's host limit. The host keeps a fixed reserve above it, which
// resident IQ1_M with the drafter and vision does not leave (about 4 GiB free
// after the sessions), so the host would refuse the load. The automatic budget,
// half the RAM still available, may use that reserve; it shrinks as the
// backing commits, so the host keeps at least as much as the cache takes. A
// pair splits its experts so that each rank has room above the reserve, and
// its cache leaves some of that: below the reserve the server would give the
// cache back.
std::size_t CacheCeilingBytes(bool pair) {
  constexpr std::size_t kSpareBytes = std::size_t{512} << 20;
  const std::size_t ceiling = HostSnapshotCeilingBytes();
  if (pair && ceiling >= 2 * kSpareBytes)
    return ceiling - kSpareBytes;
  return std::max(ceiling, HostSnapshotBudgetBytes());
}

bool IsSha256Hex(std::string_view value) noexcept {
  return value.size() == 64 && std::ranges::all_of(value, [](char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

// Prompt evaluation decides what a checkpoint holds. Each prefill pass replays
// the decoder layers over the last tokens up to its own end, a cache boundary
// or the prompt's end, so these checkpoints differ from a whole-prompt replay.
constexpr std::string_view kPrefillPolicy = "decoder-swa-replay-140-per-pass";

std::vector<std::uint8_t> CompatibilityIdentity(
    std::string_view artifact_fingerprint, std::string_view support_fingerprint,
    std::uint32_t max_context, std::uint32_t max_draft_tokens,
    std::string_view prefill_policy, TemplateRelease release) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "DeepSeek disk cache requires an artifact fingerprint");
  }
  // Tokenizer v2 reads <｜System｜> as control token 128799. A v1 checkpoint
  // holds its five text pieces, and restoring a v1 frontier would keep them in
  // a continued conversation.
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v2\n"
           << "model_kind=deepseek41\n"
           << "artifact_id=" << ext::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=joyai-byte-bpe-v2\n"
           << "chat_template=" << ChatTemplateId(release) << '\n'
           << "chat_template_reference_sha256="
           << EncoderReferenceSha256(release) << '\n'
           << "state_abi=" << kStateAbi << '\n'
           << "payload_layout=ds41-rocm-v1-window128-decoder\n"
           << "numerics=ds41-decoder-v1\n"
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "rope_window_policy=deepseek41-compiled-v1\n"
           << "adapters=none\n"
           << "prefill_policy=" << prefill_policy << '\n'
           << "support_id=" << ext::kGgufIdentityScheme << ':'
           << support_fingerprint << '\n'
           << "max_draft_tokens=" << max_draft_tokens << '\n'
           << "draft_policy=dspark-cost-v5-window128\n";
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

// Without file fingerprints the loaded model is the identity; it is valid only
// inside this process, so it can never match a durable cache.
std::vector<std::uint8_t> ProcessIdentity(const void* model,
                                          std::uint32_t max_context,
                                          bool use_dspark,
                                          std::uint32_t max_draft_tokens,
                                          std::string_view prefill_policy) {
  std::ostringstream identity;
  identity << "schema=gufo-process-text-continuation-v1\n"
           << "model_instance=" << model << '\n'
           << "context_tokens=" << max_context << '\n'
           << "dspark=" << use_dspark << '\n'
           << "draft_max_tokens=" << max_draft_tokens << '\n'
           << "prefill_policy=" << prefill_policy << '\n';
  const auto canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

// The wide prefill rows of one long prompt (E134). One session holds them at
// a time; they are released when its prompt ends, fails or its request ends,
// and at idle. A session whose acquire failed does not retry, and so does not
// release more of the expert cache, until its prompt ends.
class WidePrefill {
public:
  explicit WidePrefill(std::shared_ptr<Model> model)
      : model_(std::move(model)) {}

  // Makes room for the wide rows in the expert cache and maps them when the
  // reads they save outweigh what they cost (Worthwhile). Otherwise the
  // prompt keeps the default batch; a prompt they do not pay for yet asks
  // again at its next pass, with what that pass measured. True when too few
  // rows are measured to tell: the caller then runs a prompt's first default
  // pass only (DS41_FIRST_PREFILL_BATCH).
  [[nodiscard]] bool Acquire(Session& session, std::size_t remaining) {
    const std::lock_guard lock(mutex_);
    auto* store = model_->ExpertStore();
    const std::uint64_t bytes = session.WideScratchBytes(remaining);
    if (owner_ || refused_ == &session || !bytes)
      return false;
    // The expert cache cannot make room in a GPU heap it does not live in.
    if (const auto heap = expert_stream::SmallHeapFreeBytes();
        heap && *heap < bytes + kWidePrefillMarginBytes +
                            DS41_SMALL_HEAP_RESERVE_BYTES) {
      refused_ = &session;
      return false;
    }
    const auto start = std::chrono::steady_clock::now();
    const std::uint64_t need =
        bytes + (store ? store->FloorBytes() : 0) + kWidePrefillMarginBytes;
    const std::uint64_t available = Available(store);
    if (store) {
      const auto stats = store->GetStats();
      if (!Worthwhile(stats, remaining, bytes,
                      available < need ? need - available : 0))
        return !ds41_expert_store_pass_wait(stats).measured;
    }
    const std::uint64_t released =
        store && available < need ? store->Release(need - available) : 0;
    const bool held = store && available < need;
    const auto mapping = std::chrono::steady_clock::now();
    const std::uint64_t after = Available(store);
    const bool mapped = after >= need && session.MapWideScratch(remaining);
    const auto end = std::chrono::steady_clock::now();
    if (mapped) {
      map_bytes_ += bytes;
      map_ns_ += static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(end - mapping)
              .count());
    }
    const auto ms = [](auto from, auto to) {
      return std::to_string(
          std::chrono::duration<double, std::milli>(to - from).count());
    };
    if (!mapped && held)
      (void)store->Restore();
    owner_ = mapped ? &session : nullptr;
    refused_ = mapped ? nullptr : &session;
    store_held_ = mapped && held;
    server::Logger::Info(
        "prefill",
        std::string("event=wide_prefill_acquire mapped=") +
            (mapped ? "1" : "0") + " remaining_tokens=" +
            std::to_string(remaining) + " wide_bytes=" + std::to_string(bytes) +
            " released_bytes=" + std::to_string(released) + " release_ms=" +
            ms(start, mapping) + " map_ms=" + ms(mapping, end) +
            " available_before_bytes=" + std::to_string(available) +
            " available_after_release_bytes=" + std::to_string(after));
    return false;
  }

  // Ends `session`'s prompt: releases the rows if it holds them.
  void End(const Session& session) noexcept {
    const std::lock_guard lock(mutex_);
    if (refused_ == &session)
      refused_ = nullptr;
    if (owner_ == &session)
      ReleaseLocked();
  }

  // Releases the rows whoever holds them.
  void Idle() noexcept {
    const std::lock_guard lock(mutex_);
    refused_ = nullptr;
    if (owner_)
      ReleaseLocked();
  }

  // Runs `allocate`, which takes `bytes` of new GPU or pinned memory, after
  // the expert cache gave back what the host lacks for them beside the
  // cache's floor, and lets the cache grow back afterwards unless the wide
  // rows hold it. The cache grows only while its floor stays free, but a
  // host whose free CMA pages fill with page cache shows that as available
  // until reclaim frees them, so a request's image scratch can find none
  // left (gufo-org/gufo#2096). Called where Acquire is, between passes.
  template<class Allocate>
  auto WithRoom(std::uint64_t bytes, const char* purpose, Allocate&& allocate) {
    const std::lock_guard lock(mutex_);
    auto* store = model_->ExpertStore();
    const std::uint64_t need = bytes + (store ? store->FloorBytes() : 0);
    const std::uint64_t available = store ? Available(store) : std::uint64_t{0};
    struct Restore {
      WidePrefill& wide;
      expert_stream::Store* store;
      ~Restore() {
        if (store && !wide.store_held_)
          (void)store->Restore();
      }
    } restore{*this, store && available < need ? store : nullptr};
    if (restore.store) {
      const std::uint64_t released = store->Release(need - available);
      server::Logger::Info(
          "prefill",
          std::string("event=make_room purpose=") + purpose +
              " bytes=" + std::to_string(bytes) +
              " available_before_bytes=" + std::to_string(available) +
              " released_bytes=" + std::to_string(released) +
              " available_after_release_bytes=" +
              std::to_string(Available(store)));
    }
    return allocate();
  }

private:
  // The memory the wide rows and image scratch compete with the expert cache
  // for: the host's, or the GPU's dedicated memory where the cache lives
  // there (expert_stream::Store::AvailableBytes); the host's without a cache.
  static std::uint64_t Available(const expert_stream::Store* store) {
    return store ? store->AvailableBytes() : ext::HostAvailableBytes();
  }

  // Whether wide passes for the `remaining` rows of a prompt save more than
  // their `bytes` of rows cost, with `evicted` bytes of the expert cache given
  // back for them. Each default pass they replace would have read the uncached
  // experts its rows route to again, and decoded nearly all experts' weights
  // again: with 92 of UD-IQ2_XXS's 146 GiB cached a pass waits 3.5-3.9 s for
  // reads, and wide passes saved 3.9, 7.7 and 9.9 s on prompts of 5.4K, 8.2K
  // and 12.9K tokens. The rows cost their mapping, at what this host charged
  // for new GPU pages (the wide rows' own maps, else the expert cache's), and
  // the evicted experts mapped and read again as later misses need them. That
  // is little where memory is free, and more than a prompt saves on a 128 GiB
  // Strix Halo whose cache holds all of it: its GTT makes GPU pages at 0.6-0.8
  // GB/s.
  bool Worthwhile(const expert_stream::Stats& stats, std::uint64_t remaining,
                  std::uint64_t bytes, std::uint64_t evicted) const {
    // Evicted experts also slow the reply behind the prompt.
    constexpr double kCostMargin = 2.0;
    const auto passes = [remaining](std::uint64_t rows) {
      return static_cast<double>((remaining + rows - 1) / rows);
    };
    const double pass_ns =
        ds41_expert_store_pass_wait(stats).ns + DS41_PREFILL_PASS_NS;
    const double saved_ns =
        pass_ns * (passes(std::max<std::uint32_t>(model_->PrefillBatch(), 1)) -
                   passes(DS41_WIDE_PREFILL_BATCH));
    const double map_rate =
        map_ns_ ? static_cast<double>(map_bytes_) / static_cast<double>(map_ns_)
        : stats.map_ns ? static_cast<double>(stats.map_bytes) /
                             static_cast<double>(stats.map_ns)
                       : 0.0;
    const double cost_ns =
        (map_rate > 0 ? static_cast<double>(bytes + evicted) / map_rate : 0.0) +
        static_cast<double>(evicted) / ds41_expert_store_read_rate(stats);
    // A cache of nearly every expert keeps its slots: its passes read little,
    // which the drive hides behind the Engram rows, and the replies miss what
    // it gives back (UD-Q2_K_XL, 95% cached, a 58K-token prompt: 124.0 s wide
    // and 123.3 s not, then replies 5-10% slower).
    const bool complete =
        stats.cache_bytes >= stats.total_expert_bytes / 10 * 9;
    const bool worth = !complete && saved_ns > kCostMargin * cost_ns;
    if (!worth)
      server::Logger::Info("prefill",
                           "event=wide_prefill_skip remaining_tokens=" +
                               std::to_string(remaining) + " measured_passes=" +
                               std::to_string(stats.narrow_passes) +
                               " pass_ms=" + std::to_string(pass_ns / 1e6) +
                               " saved_ms=" + std::to_string(saved_ns / 1e6) +
                               " cost_ms=" + std::to_string(cost_ns / 1e6) +
                               " wide_bytes=" + std::to_string(bytes) +
                               " evicted_bytes=" + std::to_string(evicted));
    return worth;
  }

  // Unmaps the wide rows and lets the expert cache grow back.
  // Runs on request teardown, so it never throws.
  void ReleaseLocked() noexcept {
    const bool store_held = store_held_;
    owner_ = nullptr;
    store_held_ = false;
    try {
      const auto start = std::chrono::steady_clock::now();
      model_->ReleaseWideScratch();
      const auto unmapped = std::chrono::steady_clock::now();
      std::uint64_t raised = 0;
      if (auto* store = model_->ExpertStore(); store && store_held)
        raised = store->Restore();
      server::Logger::Info(
          "prefill",
          "event=wide_prefill_release unmap_ms=" +
              std::to_string(
                  std::chrono::duration<double, std::milli>(unmapped - start)
                      .count()) +
              " restored_bytes=" + std::to_string(raised));
    } catch (...) {
    }
  }

  std::shared_ptr<Model> model_;
  std::mutex mutex_;
  const Session* owner_{};
  const Session* refused_{};
  bool store_held_{false};
  // The wide rows' maps so far: what this host charges for their pages.
  std::uint64_t map_bytes_{};
  std::uint64_t map_ns_{};
};

class DeepSeekTextRunnerState final : public TextRunnerState {
public:
  DeepSeekTextRunnerState(Session& session, ContinuationAdapter& adapter,
                          cache::Slot& slot, std::shared_ptr<WidePrefill> wide)
      : session_(&session),
        adapter_(&adapter),
        slot_(&slot),
        wide_(std::move(wide)) {}

  // Gufo clears the check when the request ends (commit, cancel or
  // invalidation), also one cancelled between prefill passes.
  void SetCancellationCheck(const CancellationCheck& is_cancelled) override {
    session_->SetCancellationCheck(is_cancelled);
    if (!is_cancelled)
      wide_->End(*session_);
  }

  void Invalidate() noexcept override {
    session_->SetCancellationCheck({});
    wide_->End(*session_);
    (void)adapter_->Invalidate(*slot_);
    position_ = 0;
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    const std::uint64_t bytes = session_->PayloadBytes();
    if (bytes == 0 || bytes > static_cast<std::uint64_t>(
                                  std::numeric_limits<std::size_t>::max())) {
      return {};
    }
    return {
        .per_request_state_bytes = static_cast<std::size_t>(bytes),
        .temporary_scratch_bytes = std::nullopt,
    };
  }

  /// Installs the request's adapter selection. A changed one resets a
  /// populated continuation, which belongs to the previous selection.
  void InstallLora(std::shared_ptr<const TextLoraSelection> selection) {
    const bool changed = session_->InstallLora(selection);
    auto previous = std::exchange(selection_, std::move(selection));
    if (!changed || (session_->Position() == 0 && position_ == 0))
      return;
    if (!adapter_->Invalidate(*slot_)) {
      // The evaluated state still belongs to the previous selection: keep
      // its plan, so a later request with this selection resets it.
      try {
        (void)session_->InstallLora(previous);
        selection_ = std::move(previous);
      } catch (...) {
        // Without the old plan, drop the state the new one cannot use.
        session_->Invalidate();
        position_ = 0;
      }
      throw std::runtime_error("DeepSeek cannot reset a changed selection");
    }
    position_ = 0;
  }

  [[nodiscard]] Session& session() const { return *session_; }
  [[nodiscard]] ContinuationAdapter& adapter() const { return *adapter_; }
  [[nodiscard]] cache::Slot& slot() const { return *slot_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

  /// The current request's images; their embeddings are encoded on first use.
  void SetImages(std::shared_ptr<const vision::Prompt> prompt) {
    if (prompt != images_) {
      images_ = std::move(prompt);
      embeddings_.clear();
    }
  }
  [[nodiscard]] const vision::Prompt* images() const { return images_.get(); }
  const float* Embedding(vision::Encoder& encoder, std::size_t index) {
    auto& embedding = embeddings_[index];
    if (!embedding) {
      const auto& image = images_->images.at(index);
      embedding = wide_->WithRoom(
          vision::Encoder::ScratchBytes(image.grid), "image_encode",
          [&] { return encoder.Encode(*image.pixels, image.grid); });
    }
    return embedding->data();
  }

private:
  Session* session_{};
  ContinuationAdapter* adapter_{};
  cache::Slot* slot_{};
  std::shared_ptr<WidePrefill> wide_;
  std::size_t position_{0};
  // The selection the session's plan was installed from.
  std::shared_ptr<const TextLoraSelection> selection_;
  std::shared_ptr<const vision::Prompt> images_;
  std::map<std::size_t, std::shared_ptr<const vision::Encoder::Embedding>>
      embeddings_;
};

struct DeepSeekImageContext final : TextPromptContext {
  // The prompt's images moved to another tokenization of its text, as the
  // cache rewrites a re-tokenized reply to the tokens the model generated.
  [[nodiscard]] std::shared_ptr<const TextPromptContext> Realigned(
      std::span<const TextRunnerToken> tokens, std::size_t common,
      std::size_t seam, std::size_t aligned_seam) const override;
  std::shared_ptr<const vision::Prompt> prompt;
};

/// The context of an expanded image prompt, with its cache identities.
std::shared_ptr<DeepSeekImageContext> MakeImageContext(
    std::shared_ptr<const vision::Prompt> prompt) {
  auto context = std::make_shared<DeepSeekImageContext>();
  context->cache_identity = prompt->cache_identity;
  // A prefix ending at or before an image holds only the earlier images.
  for (const auto& image : prompt->images) {
    const auto identity = prompt->IdentityForPrefix(image.offset);
    context->cache_prefixes.push_back(
        {image.offset, {identity.begin(), identity.end()}});
  }
  context->prompt = std::move(prompt);
  return context;
}

std::shared_ptr<const TextPromptContext> DeepSeekImageContext::Realigned(
    std::span<const TextRunnerToken> tokens, std::size_t common,
    std::size_t seam, std::size_t aligned_seam) const {
  if (!prompt)
    return nullptr;
  const std::vector<int> rendered(tokens.begin(), tokens.end());
  auto moved = vision::Realign(*prompt, rendered, common, seam, aligned_seam);
  if (!moved)
    return nullptr;
  return MakeImageContext(
      std::make_shared<const vision::Prompt>(std::move(*moved)));
}

DeepSeekTextRunnerState& RequireDeepSeekState(TextRunnerState& state) {
  auto* deepseek = dynamic_cast<DeepSeekTextRunnerState*>(&state);
  if (deepseek == nullptr) {
    throw std::logic_error("text runner state is not DeepSeek");
  }
  return *deepseek;
}

const DeepSeekTextRunnerState& RequireDeepSeekState(
    const TextRunnerState& state) {
  const auto* deepseek = dynamic_cast<const DeepSeekTextRunnerState*>(&state);
  if (deepseek == nullptr) {
    throw std::logic_error("text runner state is not DeepSeek");
  }
  return *deepseek;
}

std::vector<TextRunnerToken> DeepSeekRunnerTokens(std::span<const int> tokens) {
  std::vector<TextRunnerToken> converted;
  converted.reserve(tokens.size());
  for (const int token : tokens) {
    if (token < 0) {
      throw std::invalid_argument("DeepSeek token ID must not be negative");
    }
    converted.push_back(static_cast<TextRunnerToken>(token));
  }
  return converted;
}

std::vector<int> DeepSeekEngineTokens(std::span<const TextRunnerToken> tokens) {
  std::vector<int> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("DeepSeek token ID exceeds engine range");
    }
    converted.push_back(static_cast<int>(token));
  }
  return converted;
}

// Throws a failed evaluation's error; an adapted target's nonfinite logits
// have their own type.
[[noreturn]] void ThrowEvaluationError(const Session& session,
                                       std::string_view what,
                                       const std::string& error) {
  if (session.NonfiniteLogits())
    hip::ReportNonfiniteLora(nullptr);
  throw std::runtime_error("DeepSeek " + std::string(what) +
                           " failed: " + error);
}

class DeepSeekTextRunner final : public HipTextModelRunner,
                                 public ext::experimental::TpTextRunner,
                                 public TextLoraCapability {
public:
  TextLoraCapability* TextLora() override { return this; }
  TextLoraRegistration Register(const std::string& path) override {
    return lora_factors_.Track([&] { return model_->RegisterLora(path); });
  }
  void Install(
      TextRunnerState& state,
      std::shared_ptr<const TextLoraSelection> selection) const override {
    RequireDeepSeekState(state).InstallLora(std::move(selection));
  }
  [[nodiscard]] std::string ToolDialectId() const override {
    return std::string(kToolDialectId);
  }
  DeepSeekTextRunner(std::shared_ptr<Model> model, std::uint32_t max_context,
                     bool use_dspark, std::uint32_t max_draft_tokens,
                     std::string artifact_fingerprint,
                     std::string support_fingerprint,
                     std::shared_ptr<vision::Encoder> vision,
                     std::size_t ram_share_bytes, std::size_t sessions,
                     TemplateRelease release)
      : model_(std::move(model)),
        wide_(std::make_shared<WidePrefill>(model_)),
        vision_(std::move(vision)),
        max_context_(max_context),
        use_dspark_(use_dspark),
        max_draft_tokens_(std::max(max_draft_tokens, 1u)),
        ram_share_bytes_(ram_share_bytes),
        sessions_(sessions),
        release_(release) {
    const auto policy = kPrefillPolicy;
    if (!artifact_fingerprint.empty()) {
      if (use_dspark_ && !IsSha256Hex(support_fingerprint)) {
        throw std::invalid_argument(
            "DSpark disk cache requires a support SHA-256 fingerprint");
      }
      component_identity_ = CompatibilityIdentity(
          artifact_fingerprint,
          use_dspark_ ? support_fingerprint : std::string{}, max_context_,
          max_draft_tokens_, policy, release_);
    } else {
      component_identity_ = ProcessIdentity(
          model_.get(), max_context_, use_dspark_, max_draft_tokens_, policy);
    }
  }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    (void)ram;
    auto adapter = std::make_unique<ContinuationAdapter>(
        model_, max_context_, component_identity_, use_dspark_);
    auto resources = hip::CreateHipComponentCacheResources(
        std::move(adapter), ledger,
        {[pair = tp()] { return CacheCeilingBytes(pair); },
         [](std::string_view message) {
           server::Logger::Warn("cache", message);
         },
         [](std::string_view message) {
           server::Logger::Info("cache", message);
         },
         kBatchTransferStreams + sessions_});
    return resources;
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& deepseek = dynamic_cast<ContinuationAdapter&>(adapter);
    return std::make_unique<DeepSeekTextRunnerState>(deepseek.GetSession(slot),
                                                     deepseek, slot, wide_);
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& deepseek = RequireDeepSeekState(state);
    if (deepseek.session().Position() != static_cast<int>(position)) {
      throw std::logic_error("DeepSeek component state position differs");
    }
    deepseek.set_position(position);
  }

  [[nodiscard]] bool CanContinue(const TextRunnerState& state,
                                 std::size_t prompt_tokens) const override {
    return RequireDeepSeekState(state).session().CanContinue(prompt_tokens);
  }

  // A cycle of a TP2 pair may leave its last position without logits; so does
  // a checkpoint of it.
  [[nodiscard]] bool HasDecodeFrontier(
      const TextRunnerState& state) const override {
    return RequireDeepSeekState(state).session().HasLogits();
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    // Speculative steps verify prompt-lookup copies, also without a drafter.
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .supports_vision = vision_ != nullptr,
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = true,
                .batched_multi_token_decode = true,
                .batched_multi_token_decode_max_width = kMaxDecodeWidth,
                .prefix_reuse = true,
                // A pass split at a checkpoint decodes the experts' weights
                // again, and reads the uncached ones again; it keeps the
                // checkpoints it covers instead.
                .in_pass_checkpoint = true,
                .max_in_pass_checkpoints = DS41_DECODER_MAX_CAPTURES,
            },
        .sampling_defaults = SamplingDefaults(),
        // Prompts beside decoders, or beside sessions an arrival could take,
        // take DS41_SHARED_PREFILL_BATCH rows per pass on one GPU: an arrival
        // waits for one such pass. A TP2 pair keeps its own (widest) passes.
        // Passes run unsplit.
        .scheduling = {.pass_tokens = tp()
                                          ? model_->PrefillBatch()
                                          : std::min(model_->PrefillBatch(),
                                                     DS41_SHARED_PREFILL_BATCH),
                       .max_layer_groups = 1u,
                       .max_yield_decode_width = kMaxDecodeWidth},
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      capacity = free_bytes;
    }
    // Serving sizes a streamed expert cache after the sessions and the
    // prompt cache, whose automatic budget is the share per session.
    TextRunnerExpertCacheClaim experts{};
    if (auto* store = model_->ExpertStore()) {
      experts.store = store;
      experts.headroom_bytes = kExpertHeadroomBytes;
      experts.prompt_cache_share_per_session_bytes = ram_share_bytes_;
    }
    return {
        .resident_weights_bytes = std::nullopt,
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = std::nullopt,
        .temporary_scratch_bytes = std::nullopt,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = CacheCeilingBytes(tp()),
        .requires_device_runtime_lock = true,
        .expert_cache = experts,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {
            .kind = TextExecutionPlanKind::kSerial,
            .physical_width = 1,
        },
    };
    for (std::size_t width = 2; width <= kMaxDecodeWidth; ++width) {
      plans.push_back({
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = width,
      });
    }
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->VocabSize(), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              model_->DecodeToken(static_cast<int>(id)),
              model_->IsStopToken(static_cast<int>(id))};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(model_->VocabSize());
  }

  // Raw prompts map control-token spellings to their special tokens, as the
  // chat template's render does and as llama-server's /completion does.
  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return DeepSeekRunnerTokens(model_->Tokenize(text, true));
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    const auto input = ConvertChat(request);
    auto tokens = DeepSeekRunnerTokens(
        model_->EncodeChat(input.messages, input.tools, input.options));
    if (tokens.empty()) {
      return std::nullopt;
    }
    return tokens;
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    const auto input = ConvertChat(request);
    return RenderChat(input.messages, input.tools, input.options);
  }

  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return ResolveDeepSeekChatOptions(request.reasoning).enable_thinking
               ? ext::InitialOutputState::kReasoning
               : ext::InitialOutputState::kContent;
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    if (HasImages(request)) {
      return PrepareImagePrompt(request);
    }
    // One tokenization, with the stable frontier: what a following user turn
    // keeps. DeepSeek joins adjacent user/tool messages into one user block,
    // so that turn can also change the block's final BPE token (">\n\n").
    std::size_t stable = 0;
    auto tokens = EncodeWithStablePrefix(request, &stable);
    if (tokens.empty()) {
      return std::nullopt;
    }
    TextPreparedPrompt prepared{DeepSeekRunnerTokens(tokens), nullptr, stable};
    // A pass on one GPU keeps a checkpoint it covers at no cost (in-pass
    // checkpoints): offer one kEditTail tokens before the end, which a prompt
    // with an edited last message continues. One nearer the end would hold
    // decoder rows, or miss a prompt the edit made shorter.
    if (!tp() && tokens.size() > kEditTail)
      prepared.shared_prefix_tokens = (tokens.size() - kEditTail) / 2 * 2;
    return prepared;
  }

  static constexpr std::size_t kEditTail = 256;

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    if (!HasImages(request)) {
      return TextModelRunner::CountPromptTokens(request);
    }
    // Generation's CPU image preparation, without encoding or a context
    // limit, so oversized prompts can still be sized.
    const auto prompt =
        ExpandImages(request, std::numeric_limits<std::uint32_t>::max());
    if (!prompt) {
      return std::nullopt;
    }
    return prompt->tokens.size();
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    std::shared_ptr<const vision::Prompt> prompt;
    if (context) {
      const auto* image =
          dynamic_cast<const DeepSeekImageContext*>(context.get());
      if (image == nullptr) {
        throw std::invalid_argument("invalid DeepSeek prompt context");
      }
      prompt = image->prompt;
    }
    RequireDeepSeekState(state).SetImages(std::move(prompt));
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const TextRunnerToken token : tokens) {
      if (token >
          static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("DeepSeek token ID exceeds engine range");
      }
      text += model_->DecodeToken(static_cast<int>(token));
    }
    return text;
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    auto& deepseek = RequireDeepSeekState(state);
    if (deepseek.position() != prefix.size()) {
      throw std::logic_error(
          "DeepSeek reused prefix does not match checkpoint");
    }
    deepseek.session().BeginRequest();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    return PrefillStep(state, prompt, offset, max_input_tokens, {}, {});
  }

  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::size_t boundary) const override {
    const auto& deepseek = RequireDeepSeekState(state);
    const std::size_t whole_end =
        std::max(prompt.size(), state.prefill_prompt_end());
    if (offset != deepseek.position() || boundary <= offset ||
        boundary >= prompt.size() || boundary - offset >= max_input_tokens ||
        !deepseek.adapter().CapturesInPass(deepseek.slot(), boundary,
                                           whole_end))
      return std::nullopt;
    // The decoder keeps the window rows of a capture in rows of its own.
    return 0;
  }

  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::span<const std::size_t> boundaries,
      const InPassConsumer& consume) const override {
    if (!consume || boundaries.empty() ||
        boundaries.size() > DS41_DECODER_MAX_CAPTURES ||
        boundaries.front() <= offset ||
        std::ranges::adjacent_find(boundaries, std::ranges::greater_equal{}) !=
            boundaries.end())
      throw std::logic_error("invalid DeepSeek in-pass checkpoint request");
    return PrefillStep(state, prompt, offset, max_input_tokens, boundaries,
                       consume);
  }

  [[nodiscard]] bool TpInPassCheckpoints() const override { return true; }
  [[nodiscard]] TextPrefillStep PrefillKeeping(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::span<const std::size_t> boundaries) const override {
    return PrefillStep(state, prompt, offset, max_input_tokens, boundaries, {});
  }
  void ReadPrefillCapture(TextRunnerState& state, std::size_t index,
                          const std::function<void()>& read) const override {
    auto& deepseek = RequireDeepSeekState(state);
    deepseek.adapter().ReadInPassCapture(deepseek.slot(), index, read);
  }

  // One prefill step; it keeps the `boundaries` it covers for `consume`
  // (PrefillThrough), or without one for ReadPrefillCapture.
  [[nodiscard]] TextPrefillStep PrefillStep(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::span<const std::size_t> boundaries,
      const InPassConsumer& consume) const {
    auto& deepseek = RequireDeepSeekState(state);
    if (offset != deepseek.position()) {
      throw std::logic_error(
          "DeepSeek prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("DeepSeek prefill has no remaining input");
    }
    // A prompt prefilled from its start is a new request, like one that
    // reuses a prefix (PreparePrefixReuse): its draft policy starts afresh.
    if (offset == 0) {
      deepseek.session().BeginRequest();
    }

    // A long prompt that runs alone takes wider passes: the expert cache
    // gives back the memory of their rows for the prompt (WidePrefill).
    // `prompt` ends at the next capture; the whole prompt ends here.
    const std::size_t whole_end =
        std::max(prompt.size(), state.prefill_prompt_end());
    if (max_input_tokens > model_->PrefillBatch() &&
        deepseek.session().WantsWidePrefill(whole_end - offset) &&
        wide_->Acquire(deepseek.session(), whole_end - offset)) {
      max_input_tokens =
          std::min(model_->PrefillBatch(), DS41_FIRST_PREFILL_BATCH);
    }
    // A prompt that fails ends here, as one that reaches its end.
    struct EndOnThrow {
      WidePrefill& wide;
      const Session& session;
      int exceptions = std::uncaught_exceptions();
      ~EndOnThrow() {
        if (std::uncaught_exceptions() > exceptions)
          wide.End(session);
      }
    } end_on_throw{*wide_, deepseek.session()};
    // The reply must not depend on where the budget ends this step.
    const std::size_t next_position = ds41_prefill_pass_end(
        offset,
        offset + std::min<std::size_t>(max_input_tokens,
                                       deepseek.session().PrefillCapacity()),
        prompt.size(), whole_end);
    const std::size_t consumed = next_position - offset;
    const auto prefix = DeepSeekEngineTokens(prompt.first(next_position));
    // The embeddings of the image rows this step evaluates; attention is
    // causal, so a step may end inside an image.
    std::vector<ds41_image_span> spans;
    if (const auto* images = deepseek.images()) {
      for (std::size_t i = 0; i < images->images.size(); ++i) {
        const auto& image = images->images[i];
        const std::size_t end = std::size_t{image.offset} + image.grid.Tokens();
        if (end <= offset || image.offset >= next_position) {
          continue;
        }
        if (!vision_) {
          throw std::invalid_argument(
              "DeepSeek V4.1 image input has no encoder");
        }
        spans.push_back({image.offset, image.grid.Tokens(),
                         deepseek.Embedding(*vision_, i)});
      }
    }
    // The next step's tokens, whose Engram rows this step reads ahead. A step
    // ending at a cache frontier continues into the host's lookahead; a step
    // with image rows reads its own.
    const auto rest = next_position == prompt.size()
                          ? state.prefill_lookahead()
                          : prompt.subspan(next_position);
    std::size_t after_size = std::min<std::size_t>(
        {rest.size(), max_input_tokens, deepseek.session().PrefillCapacity()});
    if (const auto* images = deepseek.images()) {
      for (const auto& image : images->images) {
        if (image.offset < next_position + after_size &&
            std::size_t{image.offset} + image.grid.Tokens() > next_position) {
          after_size = 0;
        }
      }
    }
    const auto after = DeepSeekEngineTokens(rest.first(after_size));
    std::string error;
    // The boundaries this step passes, kept while it evaluates them.
    std::vector<cache::Rows> kept;
    for (const auto boundary : boundaries)
      if (boundary <= next_position)
        kept.push_back(boundary);
    struct DropCaptures {
      DeepSeekTextRunnerState& state;
      bool set;
      ~DropCaptures() {
        if (set)
          state.adapter().ConsumeInPassCaptures(state.slot(), {});
      }
    } drop{deepseek, !kept.empty()};
    // Without any it drops those a peer's last step kept.
    deepseek.adapter().SetInPassCaptures(deepseek.slot(), kept);
    // The decoder layers run over the whole prompt's last tokens only, also
    // when this step ends at a cache boundary: a capture there continues only
    // prompts whose replay starts within the rows it holds (CanContinue).
    if (!deepseek.session().Sync(prefix, &error, whole_end, spans, after)) {
      deepseek.set_position(0);
      ThrowEvaluationError(deepseek.session(), "prefill", error);
    }
    deepseek.set_position(next_position);
    if (!kept.empty()) {
      drop.set = false;
      if (consume)
        deepseek.adapter().ConsumeInPassCaptures(deepseek.slot(), consume);
    }
    if (next_position >= whole_end) {
      wide_->End(deepseek.session());
    }
    return {
        .consumed_tokens = consumed,
        .decode_ready = next_position == prompt.size(),
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& deepseek = RequireDeepSeekState(state);
    if (deepseek.position() >= max_context_)
      return {.stop = true, .piece = {}};
    // A speculative step's last token may be unevaluated.
    std::string error;
    if (!deepseek.session().EvaluatePending(&error)) {
      ThrowEvaluationError(deepseek.session(), "decode", error);
    }
    deepseek.set_position(deepseek.session().Position());
    if (const int drawn = deepseek.session().DeviceSample(sampler);
        drawn >= 0) {
      const bool stop = deepseek.stop_at_eos() && model_->IsStopToken(drawn);
      return {.stop = stop,
              .token = static_cast<TextRunnerToken>(drawn),
              .piece = stop ? std::string{} : model_->DecodeToken(drawn),
              .logprobs = DrawnLogprobs(deepseek, sampler, drawn)};
    }
    const auto logits = deepseek.session().CopyLogits(&error);
    if (logits.empty()) {
      throw std::runtime_error("DeepSeek token selection failed: " + error);
    }
    const int token = static_cast<int>(sampler.Sample(logits));
    const bool stop = deepseek.stop_at_eos() && model_->IsStopToken(token);
    return {.stop = stop,
            .token = static_cast<TextRunnerToken>(token),
            .piece = stop ? std::string{} : model_->DecodeToken(token),
            .logprobs = sampling::CollectLogprobs(logits, token,
                                                  sampler.config().logprobs)};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (token > static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("DeepSeek token ID exceeds engine range");
    }
    auto& deepseek = RequireDeepSeekState(state);
    std::string error;
    if (!deepseek.session().Evaluate(static_cast<int>(token), &error)) {
      ThrowEvaluationError(deepseek.session(), "decode", error);
    }
    deepseek.set_position(deepseek.position() + 1);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& deepseek = RequireDeepSeekState(state);
    if (deepseek.position() >= max_context_)
      return TextDecodeSelection{.stop = true, .piece = {}};
    std::string error;
    const int drawn = deepseek.session().DeviceSample(sampler);
    const auto logits = deepseek.session().CopyLogits(&error);
    if (logits.empty())
      throw std::runtime_error("DeepSeek token preview failed: " + error);
    const auto token = drawn >= 0 ? static_cast<sampling::TokenId>(drawn)
                                  : sampler.Sample(logits);
    return TextDecodeSelection{
        .stop = deepseek.stop_at_eos() &&
                model_->IsStopToken(static_cast<int>(token)),
        .token = token,
        .piece = model_->DecodeToken(static_cast<int>(token)),
        .logprobs =
            sampling::CollectLogprobs(logits, token, sampler.config().logprobs),
    };
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "DeepSeek DSpark decode budget must be at least one token");
    }

    auto& deepseek = RequireDeepSeekState(state);
    if (deepseek.position() >= max_context_)
      return {.selections = {}, .stop = true};
    const auto stats_before = deepseek.session().DsparkStatistics();
    std::optional<DsparkSamplerBridge> bridge;
    if (!sampler.config().can_use_unmodified_argmax() ||
        sampler.config().logprobs) {
      bridge.emplace(sampler);
    }
    std::vector<int> emitted;
    std::string error;
    if (!deepseek.session().DsparkStep(
            max_tokens, max_draft_tokens_, &emitted, &error,
            bridge ? bridge->hook() : nullptr, deepseek.stop_at_eos())) {
      ThrowEvaluationError(deepseek.session(), "DSpark decode", error);
    }
    if (emitted.empty()) {
      throw std::runtime_error("DeepSeek DSpark decode produced no tokens");
    }
    if (bridge) {
      sampler.SetRngState(bridge->rng_state());
    }

    TextDecodeStep step;
    deepseek.set_position(deepseek.session().Position());
    step.selections.reserve(emitted.size());
    for (const int token : emitted) {
      auto logprobs =
          sampler.config().logprobs
              ? std::optional(bridge->logprobs().at(step.selections.size()))
              : std::nullopt;
      if (deepseek.stop_at_eos() && model_->IsStopToken(token)) {
        step.terminal_logprobs = std::move(logprobs);
        step.stop = true;
        break;
      }
      step.selections.push_back({
          .stop = false,
          .token = static_cast<TextRunnerToken>(token),
          .piece = model_->DecodeToken(token),
          .logprobs = std::move(logprobs),
      });
    }
    if (!step.stop)
      EvaluateBeforeLastToken(deepseek, max_tokens - emitted.size());
    const auto stats_after = deepseek.session().DsparkStatistics();
    step.draft_rounds = stats_after.steps - stats_before.steps;
    step.draft_tokens =
        stats_after.support_drafted - stats_before.support_drafted;
    step.draft_accepted_tokens =
        stats_after.support_accepted - stats_before.support_accepted;
    step.lookup_tokens = stats_after.lookup_copied - stats_before.lookup_copied;
    step.lookup_accepted_tokens =
        stats_after.lookup_accepted - stats_before.lookup_accepted;
    return step;
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (decodes.size() < 2 || decodes.size() > kMaxDecodeWidth) {
      return TextModelRunner::DecodeBatch(decodes);
    }
    if (std::any_of(decodes.begin(), decodes.end(), [&](const auto& item) {
          return RequireDeepSeekState(item.state.get()).position() >=
                 max_context_;
        })) {
      std::vector<TextRunnerDecode> active;
      std::vector<std::size_t> active_indices;
      std::vector<TextDecodeStep> steps(decodes.size());
      for (std::size_t i = 0; i < decodes.size(); ++i) {
        if (RequireDeepSeekState(decodes[i].state.get()).position() >=
            max_context_) {
          steps[i].stop = true;
        } else {
          active.push_back(decodes[i]);
          active_indices.push_back(i);
        }
      }
      if (!active.empty()) {
        auto active_steps = DecodeBatch(active);
        for (std::size_t i = 0; i < active.size(); ++i)
          steps[active_indices[i]] = std::move(active_steps[i]);
      }
      return steps;
    }
    // Greedy and sampled requests share one DSpark cohort; the runtime keeps
    // the greedy verifier for items without a sampler.
    std::array<SessionDsparkBatchItem, 8> items{};
    std::array<DeepSeekTextRunnerState*, 8> states{};
    std::array<Session::DsparkStats, 8> stats_before{};
    std::array<std::vector<int>, 8> emitted{};
    std::array<std::optional<DsparkSamplerBridge>, 8> bridges{};
    std::array<bool, 8> nonfinite{};
    for (std::size_t index = 0; index < decodes.size(); ++index) {
      auto& deepseek = RequireDeepSeekState(decodes[index].state.get());
      states[index] = &deepseek;
      stats_before[index] = deepseek.session().DsparkStatistics();
      auto& sampler = decodes[index].sampler.get();
      if (!sampler.config().can_use_unmodified_argmax() ||
          sampler.config().logprobs) {
        bridges[index].emplace(sampler);
      }
      items[index] = {
          .session = &deepseek.session(),
          .max_tokens = decodes[index].max_tokens,
          .max_draft_tokens = max_draft_tokens_,
          .emitted = &emitted[index],
          .sampler = bridges[index] ? bridges[index]->hook() : nullptr,
          .stop_at_eos = states[index]->stop_at_eos(),
          .nonfinite = &nonfinite[index],
      };
    }

    std::string error;
    bool interrupted = false;
    if (!model_->DsparkStepBatch(std::span<const SessionDsparkBatchItem>(
                                     items.data(), decodes.size()),
                                 &error, &interrupted)) {
      // Cancellation is rejected before sampling or device-state mutation.
      // Isolate the cancelled row rather than failing every client in its
      // batch. Ordinary cycles retain the shared physical batch.
      if (interrupted)
        return TextModelRunner::DecodeBatch(decodes);
      throw std::runtime_error("DeepSeek DSpark batch decode failed: " + error);
    }

    std::vector<TextDecodeStep> steps(decodes.size());
    for (std::size_t index = 0; index < decodes.size(); ++index) {
      if (nonfinite[index]) {
        hip::ReportNonfiniteLora(&steps[index].failure);
        continue;
      }
      if (emitted[index].empty()) {
        throw std::runtime_error("DeepSeek DSpark batch produced no tokens");
      }
      if (bridges[index]) {
        decodes[index].sampler.get().SetRngState(bridges[index]->rng_state());
      }
      auto& step = steps[index];
      step.execution_plan = {
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = decodes.size(),
      };
      states[index]->set_position(states[index]->session().Position());
      step.selections.reserve(emitted[index].size());
      for (const int token : emitted[index]) {
        auto logprobs = decodes[index].sampler.get().config().logprobs
                            ? std::optional(bridges[index]->logprobs().at(
                                  step.selections.size()))
                            : std::nullopt;
        if (states[index]->stop_at_eos() && model_->IsStopToken(token)) {
          step.terminal_logprobs = std::move(logprobs);
          step.stop = true;
          break;
        }
        step.selections.push_back({
            .stop = false,
            .token = static_cast<TextRunnerToken>(token),
            .piece = model_->DecodeToken(token),
            .logprobs = std::move(logprobs),
        });
      }
      const auto stats_after = states[index]->session().DsparkStatistics();
      step.draft_rounds = stats_after.steps - stats_before[index].steps;
      step.draft_tokens =
          stats_after.support_drafted - stats_before[index].support_drafted;
      step.draft_accepted_tokens =
          stats_after.support_accepted - stats_before[index].support_accepted;
      step.lookup_tokens =
          stats_after.lookup_copied - stats_before[index].lookup_copied;
      step.lookup_accepted_tokens =
          stats_after.lookup_accepted - stats_before[index].lookup_accepted;
    }
    // After every member's tokens: an evaluation replaces the batch's logits.
    for (std::size_t index = 0; index < decodes.size(); ++index) {
      if (!steps[index].stop && !steps[index].failure)
        EvaluateBeforeLastToken(
            *states[index], decodes[index].max_tokens - emitted[index].size());
    }
    return steps;
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    // The single tokens of a pair's sessions, whose ranks run each alone.
    if (tp()) {
      TextModelRunner::AdvanceBatch(advances);
      return;
    }
    if (advances.size() < 2 || advances.size() > 8) {
      throw std::invalid_argument(
          "DeepSeek batched decode requires two to eight sessions");
    }
    // Sessions advance one at a time either way; the base reports an adapted
    // session's failure to its own request.
    if (std::ranges::any_of(advances, [](const auto& advance) {
          return RequireDeepSeekState(advance.state.get()).session().Adapted();
        })) {
      TextModelRunner::AdvanceBatch(advances);
      return;
    }

    std::array<SessionBatchItem, 8> items{};
    std::array<DeepSeekTextRunnerState*, 8> states{};
    std::size_t item_count = 0;
    for (const auto& advance : advances) {
      if (advance.token >
          static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("DeepSeek token ID exceeds engine range");
      }
      auto& deepseek = RequireDeepSeekState(advance.state.get());
      states[item_count] = &deepseek;
      items[item_count] = {
          .session = &deepseek.session(),
          .token = static_cast<int>(advance.token),
      };
      ++item_count;
    }

    std::string error;
    bool interrupted = false;
    if (!model_->EvaluateBatch(
            std::span<const SessionBatchItem>(items.data(), item_count), &error,
            &interrupted)) {
      if (interrupted) {
        TextModelRunner::AdvanceBatch(advances);
        return;
      }
      throw std::runtime_error("DeepSeek batch decode failed: " + error);
    }
    for (std::size_t index = 0; index < item_count; ++index) {
      states[index]->set_position(states[index]->position() + 1);
    }
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireDeepSeekState(state).position();
  }

  void Idle() const override { wide_->Idle(); }

  // A TP2 step is one cycle, whose prompt copies both ranks find alike. With
  // a drafter the rank holding it chooses the block and shares it
  // (ds41_sessions_dspark_step_batch), so the plan only marks the step as a
  // cycle.
  [[nodiscard]] std::optional<std::uint32_t> PlanDecodeStep(
      TextRunnerState&, std::size_t max_tokens, const sampling::SamplerState&,
      std::size_t occupancy) const override {
    // The ranks agree on a step's rows themselves (share_tp_block), so a plan
    // only says that they can. A batch also takes a member's last token.
    if (max_tokens < 2 && occupancy < 2)
      return std::nullopt;
    return 1u;
  }
  [[nodiscard]] TextDecodeStep DecodeStepPlanned(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler, std::uint32_t) const override {
    return DecodeStep(state, max_tokens, sampler);
  }
  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatchPlanned(
      std::span<const TextRunnerDecode> decodes, std::optional<std::uint32_t>,
      std::span<const std::uint32_t>) const override {
    return DecodeBatch(decodes);
  }

  [[nodiscard]] std::string TpModelIdentity() const override {
    return tp_identity_;
  }
  /// A TP2 peer rebuilds the request's images from their padded pixels and
  /// encodes them with its own encoder (the pair compared the sidecars), so
  /// both ranks hold the same embedding rows.
  [[nodiscard]] std::vector<std::uint8_t> EncodePromptContext(
      const TextPromptContext& context) const override {
    const auto* image = dynamic_cast<const DeepSeekImageContext*>(&context);
    if (image == nullptr || image->prompt == nullptr)
      throw std::invalid_argument("invalid DeepSeek prompt context");
    return vision::EncodePrompt(*image->prompt);
  }
  [[nodiscard]] std::shared_ptr<const TextPromptContext> DecodePromptContext(
      std::span<const std::uint8_t> bytes) const override {
    if (vision_ == nullptr)
      throw std::invalid_argument(
          "image input requires DeepSeek V4.1's --mmproj vision sidecar");
    auto prompt = vision::DecodePrompt(bytes, max_context_);
    if (!prompt.images.empty())
      prompt.encoder_identity = vision_->identity();
    return MakeImageContext(
        std::make_shared<const vision::Prompt>(std::move(prompt)));
  }
  void SetTpModelIdentity(std::string identity) {
    tp_identity_ = std::move(identity);
  }
  [[nodiscard]] bool BeginTpOperation(std::uint64_t index,
                                      std::string* error) const override {
    const auto& communicator = model_->TpCommunicator();
    return !communicator || communicator->BeginOperation(index, error);
  }
  [[nodiscard]] bool EndTpOperation(std::uint64_t index,
                                    std::string* error) const override {
    const auto& communicator = model_->TpCommunicator();
    return !communicator || communicator->EndOperation(index, error);
  }
  void AbortTpOperation(std::string_view reason) const noexcept override {
    const auto& communicator = model_->TpCommunicator();
    if (!communicator)
      return;
    try {
      communicator->Abort(std::string(reason));
    } catch (...) {
      communicator->Abort({});
    }
  }

private:
  // The log probabilities of a token drawn on the device, if requested.
  [[nodiscard]] static std::optional<sampling::TokenLogprobs> DrawnLogprobs(
      const DeepSeekTextRunnerState& state,
      const sampling::SamplerState& sampler, int token) {
    if (!sampler.config().logprobs)
      return std::nullopt;
    std::string error;
    const auto logits = state.session().CopyLogits(&error);
    if (logits.empty())
      throw std::runtime_error("DeepSeek token selection failed: " + error);
    return sampling::CollectLogprobs(logits, token, sampler.config().logprobs);
  }

  // A TP2 pair takes a request's last token in a step of its own
  // (TpMirroredRunner::DecodeStep), and rank 0 alone then selects: the
  // cycle's unevaluated last token evaluates here, on both ranks, and the
  // position counts it, since rank 1's advance only adds the advanced token to
  // it. `left`: the tokens the request may still take.
  void EvaluateBeforeLastToken(DeepSeekTextRunnerState& deepseek,
                               std::size_t left) const {
    if (!tp() || left != 1)
      return;
    std::string error;
    if (!deepseek.session().EvaluatePending(&error))
      ThrowEvaluationError(deepseek.session(), "DSpark decode", error);
    deepseek.set_position(deepseek.session().Position());
  }

  [[nodiscard]] bool tp() const noexcept {
    return model_->TpCommunicator() != nullptr;
  }

  struct DeepSeekChatInput {
    std::vector<ChatMessage> messages;
    std::vector<ChatTool> tools;
    ChatTemplateOptions options;
  };

  [[nodiscard]] static std::string_view ChatRoleName(ext::ChatRole role) {
    switch (role) {
      case ext::ChatRole::kSystem:
        return "system";
      case ext::ChatRole::kDeveloper:
        return "developer";
      case ext::ChatRole::kAssistant:
        return "assistant";
      case ext::ChatRole::kTool:
        return "tool";
      case ext::ChatRole::kUser:
        return "user";
    }
    return "user";
  }

  [[nodiscard]] DeepSeekChatInput ConvertChat(
      const ChatRequest& request) const {
    std::vector<ChatMessage> messages;
    messages.reserve(request.messages.size());
    for (const auto& message : request.messages) {
      ChatMessage converted{
          .role = std::string(ChatRoleName(message.role)),
          .content = message.content + message.framing_suffix,
          .reasoning_content = message.thought,
          .tool_calls = {},
          .tool_call_id = message.tool_call_id,
      };
      // Each image renders as one placeholder token (vision::Expand).
      for (const auto& image : message.images) {
        converted.image_offsets.push_back(image.offset);
      }
      converted.tool_calls.reserve(message.tool_calls.size());
      for (const auto& call : message.tool_calls) {
        ChatMessage::ToolCall converted_call{
            .name = call.name,
            .arguments = {},
            .id = call.id,
        };
        converted_call.arguments.reserve(call.arguments.size());
        for (const auto& argument : call.arguments) {
          converted_call.arguments.push_back({
              .name = argument.name,
              .value = argument.value,
              .is_string = argument.is_string,
          });
        }
        converted.tool_calls.push_back(std::move(converted_call));
      }
      messages.push_back(std::move(converted));
    }

    std::vector<ChatTool> tools;
    if (request.tool_choice != ChatRequest::ToolChoice::kNone) {
      tools.reserve(request.tools.size());
      for (const auto& tool : request.tools) {
        tools.push_back({
            .name = tool.name,
            .description = tool.description,
            .parameters_json = tool.parameters_json,
            .definition_json =
                tool.definition_json.empty()
                    ? std::string{}
                    : json::parse(tool.definition_json)["function"].dump(),
        });
      }
    }
    auto options = ResolveDeepSeekChatOptions(request.reasoning);
    options.release = release_;
    options.tools_present =
        !request.tools.empty() &&
        request.tool_choice != ChatRequest::ToolChoice::kNone;
    return {std::move(messages), std::move(tools), options};
  }

  static bool HasImages(const ChatRequest& request) {
    return std::ranges::any_of(request.messages,
                               [](const auto& m) { return !m.images.empty(); });
  }

  // The rendered prompt with each image placeholder expanded into its span.
  [[nodiscard]] std::vector<int> EncodeWithStablePrefix(
      const ChatRequest& request, std::size_t* stable) const {
    const auto input = ConvertChat(request);
    return model_->EncodeChat(input.messages, input.tools, input.options,
                              stable);
  }

  // `stable` receives the rendered tokens' stable frontier.
  [[nodiscard]] std::optional<vision::Prompt> ExpandImages(
      const ChatRequest& request, std::uint32_t max_context,
      std::size_t* stable = nullptr) const {
    if (!vision_) {
      throw std::invalid_argument(
          "image input requires DeepSeek V4.1's --mmproj vision sidecar");
    }
    std::size_t frontier = 0;
    const auto rendered = EncodeWithStablePrefix(request, &frontier);
    if (rendered.empty()) {
      return std::nullopt;
    }
    if (stable != nullptr) {
      *stable = frontier;
    }
    std::vector<std::shared_ptr<const std::vector<std::uint8_t>>> images;
    for (const auto& message : request.messages) {
      for (const auto& image : message.images) {
        images.push_back(image.bytes);
      }
    }
    return vision::Expand(rendered, images, vision_->identity(), max_context);
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PrepareImagePrompt(
      const ChatRequest& request) const {
    std::size_t stable = 0;
    auto expanded = ExpandImages(request, max_context_, &stable);
    if (!expanded) {
      return std::nullopt;
    }
    auto prompt = std::make_shared<const vision::Prompt>(std::move(*expanded));
    // The stable frontier as for text prompts, moved past the images
    // expanded before it.
    const std::size_t cache_prefix = prompt->Expanded(stable);
    auto context = MakeImageContext(prompt);
    return TextPreparedPrompt{DeepSeekRunnerTokens(prompt->tokens),
                              std::move(context), cache_prefix};
  }

  std::shared_ptr<Model> model_;
  std::shared_ptr<WidePrefill> wide_;
  std::shared_ptr<vision::Encoder> vision_;
  std::uint32_t max_context_;
  bool use_dspark_;
  std::uint32_t max_draft_tokens_;
  std::size_t ram_share_bytes_;
  std::size_t sessions_;
  TemplateRelease release_;
  std::string tp_identity_;  // TpModelIdentity: empty off a TP2 pair
  cache::Identity component_identity_;
  hip::ResidentLoraFactors lora_factors_;
};

// Hashes and uploads the sidecar at load, so the first image request pays
// neither.
void PrepareVision(vision::Encoder& encoder) {
  using Clock = std::chrono::steady_clock;
  using Milliseconds = std::chrono::duration<double, std::milli>;
  const auto started = Clock::now();
  (void)encoder.identity();
  const auto hashed = Clock::now();
  try {
    encoder.Upload();
  } catch (const std::exception& e) {
    throw std::runtime_error(
        std::string("could not upload the DeepSeek V4.1 vision sidecar: ") +
        e.what());
  }
  const auto uploaded = Clock::now();
  std::size_t heap_free = 0;
  std::size_t heap_total = 0;
  (void)hipMemGetInfo(&heap_free, &heap_total);
  server::Logger::Info(
      "loader", "event=vision_prepared resident_bytes=" +
                    std::to_string(encoder.ResidentBytes()) + " identity_ms=" +
                    std::to_string(Milliseconds(hashed - started).count()) +
                    " upload_ms=" +
                    std::to_string(Milliseconds(uploaded - hashed).count()) +
                    " device_heap_free_bytes=" + std::to_string(heap_free) +
                    " " + server::Logger::MemoryStatus());
}

}  // namespace

namespace {

/// The runner on one GPU, or (`tp`) as one rank of a TP2 pair.
std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions& options,
    std::shared_ptr<gufo::distributed::TpCommunicator> tp, std::string* error) {
  const auto set_error = [&](std::string message) {
    if (error != nullptr) {
      *error = std::move(message);
    }
  };
  std::shared_ptr<const core::GgufReader> reader = options.reader;
  if (!reader) {
    std::string load_error;
    auto reader_owner = core::GgufReader::OpenFile(
        options.model_path, &load_error, {.allow_unsized_tensors = true});
    if (!reader_owner) {
      set_error("Failed to open GGUF: " + load_error);
      return nullptr;
    }
    reader = std::shared_ptr<const core::GgufReader>(std::move(reader_owner));
  }
  const bool use_dspark =
      options.speculative.backend == ext::TextSpeculativeBackend::kDSpark;
  if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled &&
      !use_dspark) {
    set_error(
        "DeepSeek V4.1 HTTP models support only DSpark speculative "
        "decoding");
    return nullptr;
  }
  if (use_dspark && options.speculative.draft_model_path.empty()) {
    set_error("DeepSeek V4.1 DSpark HTTP decoding requires --dspark-model");
    return nullptr;
  }
  if (use_dspark && (options.speculative.max_draft_tokens == 0 ||
                     options.speculative.min_draft_tokens != 1)) {
    set_error(
        "DSpark uses model-owned adaptive drafting; it needs a positive "
        "draft limit and no custom draft floor");
    return nullptr;
  }
  if (options.session_count == 0) {
    set_error("HTTP session count must be at least one");
    return nullptr;
  }
  // Vision is opt-in: only an explicit --mmproj loads it (about 0.9 GiB). The
  // sidecar is validated before the model loads.
  std::shared_ptr<vision::Encoder> vision;
  if (!options.vision_model_path.empty()) {
    try {
      vision = std::make_shared<vision::Encoder>(options.vision_model_path);
    } catch (const std::exception& e) {
      set_error(std::string("Invalid DeepSeek V4.1 --mmproj: ") + e.what());
      return nullptr;
    }
  }
  std::string load_error;
  std::string template_warning;
  TemplateRelease release = TemplateRelease::k1017;
  if (!ValidateGgufTemplate(*reader, &load_error, &template_warning,
                            &release)) {
    set_error("Unsupported DeepSeek V4.1 chat template: " + load_error);
    return nullptr;
  }
  if (!template_warning.empty()) {
    server::Logger::Warn("loader", template_warning);
  }
  std::uint32_t max_context = options.max_context;
  if (max_context == 0) {
    const std::uint64_t native =
        reader->GetMetadataUint64("deepseek41.context_length").value_or(0);
    if (native < 2 || native > std::numeric_limits<std::uint32_t>::max()) {
      set_error("GGUF has no valid native context length; specify --context");
      return nullptr;
    }
    max_context = static_cast<std::uint32_t>(native);
  }
  ModelOptions model_options{
      .max_context = max_context,
      .dspark_model_path =
          use_dspark ? options.speculative.draft_model_path : std::string{},
      .tp = tp,
      .sessions = static_cast<std::uint32_t>(options.session_count),
      .beside_bytes = vision ? vision->WeightBytes() : 0,
  };
  try {
    ApplyProviderOptions(options.provider_options, model_options);
  } catch (const std::invalid_argument& e) {
    set_error(e.what());
    return nullptr;
  }
  auto model = Model::Load(options.model_path, model_options, &load_error);
  if (!model) {
    set_error("Failed to create DeepSeek V4.1 model: " + load_error);
    return nullptr;
  }
  const bool disk_cache = !options.disk_cache.directory.empty();
  std::string model_fingerprint = options.disk_cache.model_artifact_fingerprint;
  std::string support_fingerprint =
      options.disk_cache.draft_model_artifact_fingerprint;
  try {
    if (disk_cache && model_fingerprint.empty()) {
      model_fingerprint = core::GgufIdentityHex(*reader);
    }
    if (disk_cache && use_dspark && support_fingerprint.empty()) {
      std::string dspark_error;
      auto dspark_reader = core::GgufReader::OpenFile(
          options.speculative.draft_model_path, &dspark_error,
          {.allow_unsized_tensors = true});
      if (!dspark_reader) {
        set_error("Failed to open DSpark model: " + dspark_error);
        return nullptr;
      }
      support_fingerprint = core::GgufIdentityHex(*dspark_reader);
    }
    if (vision) {
      std::string routing_error;
      if (!model->EnableImageRouting(&routing_error)) {
        set_error(routing_error);
        return nullptr;
      }
      PrepareVision(*vision);
    }
    std::size_t ram_share = 0;
    if (model->StreamsExperts()) {
      const auto checkpoint = ContinuationAdapter::FullContextBackingBytes(
          max_context, use_dspark,
          static_cast<std::size_t>(model->VocabSize()));
      // Serving multiplies the share by the sessions.
      const auto sessions = options.session_count;
      const auto most = std::numeric_limits<std::size_t>::max();
      const auto per_session =
          checkpoint > most / sessions ? most : checkpoint * sessions;
      const auto total =
          std::max(disk_cache ? checkpoint : per_session, kRamFloorBytes);
      ram_share = total / sessions + (total % sessions != 0);
      server::Logger::Info(
          "cache", "deepseek41 prompt-cache share per session: " +
                       std::to_string(ram_share) + " bytes (" +
                       std::to_string(checkpoint) + " for a " +
                       std::to_string(max_context) + "-token checkpoint, " +
                       (disk_cache ? "one in all with the disk cache"
                                   : "one per session") +
                       ", at least 1 GiB in all" + ")");
    }
    // A pair refuses ranks whose weights or pass shapes differ: the
    // prefill batch fixes a TP rank's pass width (make_activations). The
    // exchange versions name what the ranks send each other. Prefill version 2
    // divides a pass's token rows (row_share, state_share in v41_decode.cpp);
    // DSpark version 2 (runtime/tp_dspark.h) verifies sampled blocks on the
    // drafting rank alone.
    std::string tp_identity;
    if (tp) {
      tp_identity = "model=" + core::GgufIdentityHex(*reader) +
                    " max_context=" + std::to_string(max_context) +
                    " prefill_batch=" + std::to_string(model->PrefillBatch()) +
                    " prefill_exchange=2";
      if (use_dspark)
        tp_identity += " dspark_exchange=3";
      // Each rank encodes a request's images itself.
      if (vision)
        tp_identity += " vision=" + vision->identity();
    }
    auto runner = std::make_shared<DeepSeekTextRunner>(
        std::move(model), max_context, use_dspark,
        options.speculative.max_draft_tokens, std::move(model_fingerprint),
        std::move(support_fingerprint), std::move(vision), ram_share,
        options.session_count, release);
    runner->SetTpModelIdentity(std::move(tp_identity));
    return runner;
  } catch (const std::exception& e) {
    set_error(std::string("DeepSeek V4.1 load failed: ") + e.what());
    return nullptr;
  }
}

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateDeepSeekTextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  return CreateRunner(options, nullptr, error);
}

std::shared_ptr<ext::TextModelRunner> CreateDeepSeekTpTextRunner(
    const ext::TextRunnerOptions& options,
    const ext::experimental::TpPair& pair, std::string* error) {
  const auto fail = [&](std::string message) {
    if (error != nullptr)
      *error = std::move(message);
    return nullptr;
  };
  if (pair.world_size != 2 || pair.rank > 1 || pair.bootstrap == nullptr)
    return fail(
        "DeepSeek V4.1 runs TP with two ranks over an RDMA "
        "communicator");
  auto communicator = gufo::distributed::CreatePairCommunicator(pair, error);
  if (communicator == nullptr)
    return nullptr;
  server::Logger::Info(
      "tp", "event=tp_communicator rank=" + std::to_string(pair.rank) + " " +
                communicator->Describe());
  return CreateRunner(options, std::move(communicator), error);
}

}  // namespace gufo::models::deepseek_v41_flash
