#include "src/serving/text/model/cpp/text_model.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/ext/host_budget.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/text/model/cpp/scheduler_setup.hpp"
#include "src/serving/text/model/cpp/text_model_calls.hpp"
#include "src/serving/text/model/cpp/text_model_impl.hpp"
#if defined(GUFO_HAS_TP2)
#include "src/ext/text_tp.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/serving/text/tp_serve.hpp"
#endif

namespace gufo::server {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool DiskCacheEnabled(const TextDiskCacheConfig& config) {
  return !config.directory.empty() && config.capacity_bytes > 0;
}

#if defined(GUFO_HAS_TP2)
/// Binds the runner's collective scope to the instruction index of the model
/// call running on this rank, so a call's exchanges pair only with the same
/// call's exchanges on the peer, whichever requests are open.
class RunnerCallScope final : public TpCallScope {
public:
  explicit RunnerCallScope(std::shared_ptr<const ext::TextModelRunner> runner)
      : runner_(std::move(runner)),
        hooks_(ext::experimental::TpHooks(*runner_)) {}
  [[nodiscard]] bool Begin(std::uint64_t index, std::string* error) override {
    return hooks_ == nullptr || hooks_->BeginTpOperation(index, error);
  }
  [[nodiscard]] bool End(std::uint64_t index, std::string* error) override {
    return hooks_ == nullptr || hooks_->EndTpOperation(index, error);
  }
  void Abort(std::string reason) noexcept override {
    if (hooks_ != nullptr) {
      hooks_->AbortTpOperation(reason);
    }
  }

private:
  std::shared_ptr<const ext::TextModelRunner> runner_;
  const ext::experimental::TpTextRunner* hooks_;
};
#endif

/// Starts the requests of `pool`, with `host` as the callbacks' context, on a
/// new backend or in place of what `backend` runs.
void StartBackend(detail::TextModelHost& host,
                  std::shared_ptr<GufoTextBackend>& backend,
                  std::shared_ptr<TextRunnerPool> pool,
                  const TextSchedulerPolicy& policy, bool paired) {
  const auto& claim = pool->resource_claim();
  const auto max_context = pool->runner().Descriptor().max_context;
  std::size_t per_token = claim.prompt_state_bytes_per_token.value_or(0);
  if (!claim.prompt_admission_budget_bytes)
    per_token = 0;
  const std::size_t budget =
      per_token == 0 ? 0 : *claim.prompt_admission_budget_bytes;
  const auto model = detail::ModelCalls(host, paired);
  auto setup =
      std::make_unique<detail::SchedulerSetup>(std::move(pool), policy);
  const auto& scheduler = setup->options();
  const GufoTextBackendOptions options{
      .model = &model,
      .scheduler = &scheduler,
      .max_context = max_context,
      .state_bytes_per_token = per_token,
      .state_budget_bytes = budget,
      .request_timeout_ms =
          static_cast<std::uint64_t>(policy.request_timeout.count()),
      .stream_start_delay_ms =
          static_cast<std::uint64_t>(policy.stream_start_delay.count()),
      // The last request on the scheduler frees it, also after a reload.
      .release =
          [](void* owner) {
            delete static_cast<detail::SchedulerSetup*>(owner);
          },
      .owner = setup.release(),
  };
  bool started = false;
  if (backend != nullptr) {
    started = gufo_text_backend_replace(backend.get(), &options);
  } else if (auto* made = gufo_text_backend_new(&options)) {
    backend = {made, gufo_text_backend_free};
    started = true;
  }
  if (!started)
    throw std::runtime_error("text generation scheduler did not start");
}

}  // namespace

TextModel::TextModel() : impl_(std::make_unique<Impl>()) {}

TextModel::~TextModel() = default;

bool TextModel::load(std::shared_ptr<ext::TextModelRunner> runner,
                     std::string* error, std::size_t session_count,
                     TextSchedulerPolicy scheduler_policy,
                     const TextDiskCacheConfig& disk_cache_config,
                     TextRunnerRamCacheOptions ram_cache_config,
                     const ext::TextLoraOptions& lora) {
  if (runner == nullptr) {
    if (error && error->empty()) {
      SetError(error, "Runner must not be null");
    }
    return false;
  }
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  try {
    const auto desc = runner->Descriptor();
    if (desc.sampling_defaults.has_value()) {
      sampling::ValidateTextSamplingDefaults(*desc.sampling_defaults);
    }
    auto new_state = std::make_unique<detail::TextModelState>();
    if (!lora.files.empty()) {
      new_state->registry = std::make_shared<TextLoraRegistry>(*runner, lora);
      runner->TextLora()->FinalizeRegistration(session_count);
    }
    new_state->model_path = desc.model_id;
    new_state->sampling_defaults.max_tokens = 0;
    new_state->sampling_defaults.provider =
        desc.sampling_defaults.has_value()
            ? desc.sampling_defaults
            : sampling::PresetDefaults(desc.sampling_preset);
    new_state->sampling_defaults.sampling = sampling::SamplingConfig{};
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = desc.capabilities.supports_vision;
    new_state->model_id = desc.model_id;
    new_state->max_context = desc.max_context;
    new_state->draft_limit = desc.draft_limit;
#if defined(GUFO_HAS_TP2)
    std::shared_ptr<TpMirroredRunner> tp_runner;
    if (const auto pair = impl_->tp_pair) {
      if (desc.scheduling.pass_tokens >
          std::numeric_limits<std::uint32_t>::max()) {
        SetError(error, "the prefill pass exceeds the TP control range");
        return false;
      }
      // Both ranks must run the same model the same way: the handshake
      // compares what decides the shape of every call, and the files the
      // ranks loaded.
      const auto* hooks = ext::experimental::TpHooks(*runner);
      const auto files = hooks != nullptr ? hooks->TpModelIdentity() : "";
      if (files.empty()) {
        SetError(error, "the TP runner cannot identify its model files");
        return false;
      }
      crypto::Sha256Hasher identity;
      for (const std::string_view part :
           {std::string_view(impl_->tp_provider_id), std::string_view(files)}) {
        identity.Update(
            {reinterpret_cast<const std::uint8_t*>(part.data()), part.size()});
        identity.Update({reinterpret_cast<const std::uint8_t*>("\n"), 1});
      }
      TpControlConfig control_config{
          .rank = pair->rank,
          .world_size = pair->world_size,
          .max_context = desc.max_context,
          .max_draft_tokens = impl_->tp_max_draft_tokens,
          // "use_mtp" here means a speculative backend is active, not the
          // model's (session-)batching capability. Deriving it from the
          // capability made the TP=2 control handshake impossible for
          // batch-capable engines (e.g. inkling2) when no speculative
          // backend is configured: the capability flag is true whenever the
          // engine batch-decodes sessions, while tp_max_draft_tokens is
          // zero without --speculative, so the validator always rejected
          // the pair. Derive it from the configured draft width instead —
          // non-zero exactly when a speculative backend is active.
          .use_mtp = impl_->tp_max_draft_tokens != 0,
          .prefill_chunk_tokens =
              static_cast<std::uint32_t>(desc.scheduling.pass_tokens),
          .sessions = static_cast<std::uint32_t>(session_count),
          .vision = desc.capabilities.supports_vision,
          .yarn = impl_->tp_yarn,
          .model_identity = identity.Finish(),
          .disk_cache_bytes = DiskCacheEnabled(disk_cache_config)
                                  ? disk_cache_config.capacity_bytes
                                  : 0,
          .decode_rows = hooks->TpDecodeRows(),
          .lora_count =
              new_state->registry != nullptr
                  ? static_cast<std::uint32_t>(new_state->registry->size())
                  : 0,
          .lora_identity = new_state->registry != nullptr
                               ? new_state->registry->StartupIdentity()
                               : std::array<std::uint8_t, 32>{},
      };
      std::string control_error;
      if (!pair->control->Handshake(control_config, &control_error,
                                    pair->link.load_timeout)) {
        SetError(error, "TP handshake failed: " + control_error);
        return false;
      }
      if (const auto rows = pair->control->decode_rows(); rows != 0)
        hooks->LimitTpDecodeRows(rows);
      new_state->control = pair->control;
      new_state->tp_requests =
          std::make_shared<detail::TextModelState::TpRequests>();
      new_state->tp_max_requests =
          session_count + scheduler_policy.max_pending_requests;
      auto scope = std::make_shared<RunnerCallScope>(runner);
      if (pair->rank != 0) {
        // Rank 1 serves nothing itself: it executes rank 0's model calls on
        // as many states as rank 0's cache creates, and stores its half of
        // the checkpoints that cache retains, in RAM as large as rank 0's
        // backing and on a disk tier of the capacity rank 0's has (the
        // handshake refused a pair whose capacities differ).
        Logger::Info("loader", "event=load_phase phase=sessions " +
                                   Logger::MemoryStatus());
        cache::TpPeerStoreOptions store;
        if (DiskCacheEnabled(disk_cache_config)) {
          store.disk_directory = disk_cache_config.directory;
          store.disk_bytes = disk_cache_config.capacity_bytes;
          // Taken before the pairing; a pair made without one (tests) waits
          // here for a previous rank 1 still finishing its writes.
          store.lock = pair->peer_store_lock;
          store.lock_wait = kTpPeerStoreLockWait;
        }
        new_state->tp_flush_bound = kTpPeerStoreFlushBound;
        new_state->tp_scope = scope;
        new_state->tp_executor = std::make_shared<TpExecutor>(
            std::move(runner), session_count, pair->bulk, std::move(scope),
            std::move(store), std::nullopt, /*peer_budget=*/true,
            pair->link.load_timeout, new_state->registry);
        const std::lock_guard<std::mutex> lock(impl_->state_mutex);
        impl_->Publish(std::move(new_state));
        return true;
      }
      new_state->response_broker = std::make_shared<TpResponseBroker>(
          pair->control, new_state->tp_max_requests);
      tp_runner = std::make_shared<TpMirroredRunner>(
          std::move(runner),
          std::make_shared<TpControlInstructionSink>(
              pair->control, new_state->response_broker),
          pair->bulk, pair->link, std::move(scope));
      new_state->tp_runner = tp_runner;
      runner = tp_runner;
    }
#endif
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = disk_cache_config.directory,
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
          .max_age = disk_cache_config.max_age,
      };
    }
    Logger::Info("loader",
                 "event=load_phase phase=sessions " + Logger::MemoryStatus());
    // Functional checks accept drafts in a drafterless mode only from a
    // runner that verifies grammar forced tokens (tests/functional/run.py).
    if (desc.capabilities.constrained_multi_token_decode)
      Logger::Info("loader",
                   "event=runner_capability "
                   "constrained_multi_token_decode=on");
    // Rank 1 keeps half of every checkpoint rank 0's cache retains: an
    // automatic size stays within what rank 1's store can hold.
    std::function<std::size_t()> automatic_ram_limit;
#if defined(GUFO_HAS_TP2)
    if (tp_runner != nullptr) {
      automatic_ram_limit = [tp_runner,
                             timeout = impl_->tp_pair->link.load_timeout] {
        const auto ceiling = tp_runner->PeerCacheCeiling(timeout);
        if (ceiling == 0)
          throw std::runtime_error(
              "rank 1 has no free host memory for its half of the prompt "
              "cache: free memory on rank 1, or run both ranks with "
              "--cache-ram-bytes off");
        Logger::Info("tp", "event=tp_peer_cache_ceiling bytes=" +
                               std::to_string(ceiling));
        return ceiling;
      };
    }
#endif
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config, std::move(automatic_ram_limit));
    new_state->pool = runner_pool;
#if defined(GUFO_HAS_TP2)
    // Rank 1 sizes its half of the checkpoints from what this cache
    // committed, and then its expert cache if it streams experts: this rank
    // serves once rank 1 has filled it.
    if (tp_runner != nullptr) {
      tp_runner->SendCacheBudget();
      tp_runner->AwaitPeer(impl_->tp_pair->link.load_timeout);
    }
#endif
    auto backend = impl_->Backend();
    StartBackend(*impl_, backend, std::move(runner_pool), scheduler_policy,
                 impl_->tp_pair != nullptr);
    const std::lock_guard<std::mutex> lock(impl_->state_mutex);
    impl_->Publish(std::move(new_state));
    impl_->backend = std::move(backend);
    return true;
  } catch (const std::bad_alloc&) {
    SetError(error, "out of host memory while preparing " +
                        std::to_string(session_count) + " sessions");
    return false;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

#if defined(ENGINE_ENABLE_HIP)
bool TextModel::load(const std::string& model_path, std::string* error,
                     std::uint32_t max_context, std::size_t session_count,
                     TextSchedulerPolicy scheduler_policy,
                     const TextSpeculativeConfig& speculative_config,
                     const TextDiskCacheConfig& disk_cache_config,
                     const std::string& vision_model_path,
                     TextRunnerRamCacheOptions ram_cache_config,
                     bool enable_yarn,
                     const PrepareRunnerOptions& prepare_runner_options,
                     const LoadProgress& on_progress) {
  // Stage boundaries, as rough shares of a typical load: the runner loads the
  // weights, then the sessions are prepared and the disk tier is walked.
  const auto report = [&](double progress, std::string_view message) {
    if (on_progress)
      on_progress(progress, message);
  };
  report(0.0, "Opening model");
  // Under a cgroup limit, the first sample is the baseline from which the
  // host budget tells whether this kernel charges GTT to the cgroup; take it
  // before weights and session state allocate. Serve, the CLI and tensor
  // parallel ranks all load here.
  (void)ext::SampleHostMemory();
  std::shared_ptr<const core::GgufReader> reader;
  const ext::TextProvider* provider = nullptr;
  if (std::error_code ec; std::filesystem::is_directory(model_path, ec)) {
    provider = ext::ProbeTextProvider(std::string_view(model_path));
  } else {
    std::string load_error;
    auto reader_owner = core::GgufReader::OpenFile(
        model_path, &load_error, {.allow_unsized_tensors = true});
    if (reader_owner == nullptr) {
      SetError(error, "Failed to open GGUF: " + load_error);
      return false;
    }
    reader = std::move(reader_owner);
    provider = ext::ProbeTextProvider(*reader);
    if (provider == nullptr && reader->FirstUnsizedTensor() != nullptr) {
      // No provider owns this layout: keep the reader's own diagnostic.
      SetError(error, "Failed to open GGUF: " + reader->UnsizedTensorError());
      return false;
    }
  }
  if (provider == nullptr || provider->create == nullptr) {
    SetError(error, "No text provider found for model architecture");
    return false;
  }
  ext::TextRunnerOptions options{
      .model_path = model_path,
      .reader = reader,
      .max_context = max_context,
      .session_count = session_count,
      .speculative = speculative_config,
      .vision_model_path = vision_model_path,
      .disk_cache = disk_cache_config,
      .ram_cache = ram_cache_config,
      .enable_yarn = enable_yarn,
  };
  if (prepare_runner_options &&
      !prepare_runner_options(*provider, reader.get(), &options, error)) {
    return false;
  }
  // Left out for a model directory, which has no GGUF to read it from, and when
  // the reader cannot name the main type, such as Inkling's NVFP4.
  std::string ftype = reader ? reader->GetQuantizationLabel() : std::string{};
  if (ftype == "unknown" || ftype.starts_with("UNKNOWN"))
    ftype.clear();
  report(0.05, "Loading weights");
  std::shared_ptr<ext::TextModelRunner> runner;
#if defined(GUFO_HAS_TP2)
  if (impl_->tp_pair != nullptr) {
    const auto factory =
        ext::experimental::FindTpTextRunnerFactory(provider->id);
    if (factory == nullptr) {
      SetError(error, "provider " + provider->id +
                          " cannot run with --tp-world-size 2");
      return false;
    }
    // Either drafter (MTP, or a draft model such as DSpark) bounds the
    // pair's cycles; both ranks must agree on it.
    impl_->tp_max_draft_tokens =
        options.speculative.backend != ext::TextSpeculativeBackend::kDisabled
            ? options.speculative.max_draft_tokens
            : 0;
    impl_->tp_yarn = enable_yarn;
    impl_->tp_provider_id = provider->id;
    runner = factory(options, impl_->tp_pair->runner, error);
  } else {
    runner = provider->create(options, error);
  }
#else
  runner = provider->create(options, error);
#endif
  if (runner == nullptr) {
    return false;
  }
  report(0.9, "Preparing sessions and cache");
  if (!load(std::move(runner), error, session_count, scheduler_policy,
            disk_cache_config, ram_cache_config, options.lora))
    return false;
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  auto updated = std::make_shared<detail::TextModelState>(*impl_->state);
  updated->model_ftype = std::move(ftype);
  impl_->Publish(std::move(updated));
  return true;
}

#else
bool TextModel::load(const std::string&, std::string* error, std::uint32_t,
                     std::size_t, TextSchedulerPolicy,
                     const TextSpeculativeConfig&, const TextDiskCacheConfig&,
                     const std::string&, TextRunnerRamCacheOptions, bool,
                     const PrepareRunnerOptions&, const LoadProgress&) {
  SetError(error, "HIP engine is disabled");
  return false;
}
#endif

std::string TextModel::model_id() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->model_id : "unknown";
}

bool TextModel::ready() const {
  // A TP2 rank 0 whose pair broke fails every request.
  return impl_->Snapshot() != nullptr && tp_failure().empty();
}

std::uint32_t TextModel::max_context() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->max_context : 0;
}

std::optional<std::uint32_t> TextModel::draft_limit() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->draft_limit : std::nullopt;
}

SamplingDefaults TextModel::sampling_defaults() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->sampling_defaults : SamplingDefaults{};
}

ReasoningOptions TextModel::reasoning_defaults() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->reasoning_defaults : ReasoningOptions{};
}

ext::InitialOutputState TextModel::initial_output_state(
    const ChatRequest& request) const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->runner().InitialOutputState(request)
                          : ext::InitialOutputState::kAuto;
}

void TextModel::set_served_artifact(const std::string& model_path,
                                    const std::string& build_info) {
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<detail::TextModelState>(*impl_->state);
  updated->model_path = model_path;
  updated->build_info = build_info;
  impl_->Publish(std::move(updated));
}

void TextModel::set_model_ids(std::vector<std::string> model_ids) {
  if (model_ids.empty()) {
    return;
  }
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<detail::TextModelState>(*impl_->state);
  updated->model_id = std::move(model_ids.front());
  updated->extra_model_ids.assign(
      std::make_move_iterator(model_ids.begin() + 1),
      std::make_move_iterator(model_ids.end()));
  impl_->Publish(std::move(updated));
}

void TextModel::set_sampling_defaults(
    std::size_t max_tokens, const sampling::SamplingConfig& sampling_config,
    sampling::SamplingOverrides supplied) {
  sampling_config.Validate();
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<detail::TextModelState>(*impl_->state);
  updated->sampling_defaults.max_tokens = max_tokens;
  updated->sampling_defaults.sampling = sampling_config;
  updated->sampling_defaults.supplied = supplied;
  impl_->Publish(std::move(updated));
}

void TextModel::set_reasoning_defaults(const ReasoningOptions& reasoning) {
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<detail::TextModelState>(*impl_->state);
  updated->reasoning_defaults = reasoning;
  impl_->Publish(std::move(updated));
}

bool TextModel::device_lost() const {
  const auto backend = impl_->Backend();
  return backend != nullptr && gufo_text_backend_device_lost(backend.get());
}

const GufoTextBackend* TextModel::backend() const {
  return impl_->Backend().get();
}

GufoTextModel TextModel::Table() const {
  bool paired = false;
#if defined(GUFO_HAS_TP2)
  const auto state = impl_->Snapshot();
  paired = state != nullptr && state->control != nullptr;
#endif
  return detail::ModelCalls(*impl_, paired);
}

GufoTextModelChat* TextModel::NewChat(DecodedChatRequest request,
                                      GufoTextModelChatFacts* facts) const {
  auto state = impl_->Snapshot();
  if (state == nullptr || state->pool == nullptr)
    throw std::logic_error("no text model is loaded");
  return detail::MakeChat(std::move(state), std::move(request),
                          /*places_logprobs=*/false, facts)
      .release();
}

}  // namespace gufo::server
