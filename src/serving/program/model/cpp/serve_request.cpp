#include "src/serving/program/model/cpp/serve_request.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/ext/host_budget.hpp"
#include "src/ext/memory_need.hpp"
#include "src/ext/memory_need_observer.hpp"
#include "src/ext/process_gtt.hpp"
#include "src/runtime/hip/heap_placement.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/mem/releasable.hpp"
#include "src/serving/program/model/cpp/cli_host.hpp"
#include "src/serving/program/model/cpp/video_host.hpp"

struct GufoCliServer : gufo::server::LoadedServer {
  using LoadedServer::LoadedServer;
};

namespace gufo::cli {
namespace {

void (*need_announced)(const GufoCliPeersMemory*) = nullptr;

void SetNeed(GufoCliPeersMemory* found,
             const std::optional<ext::MemoryNeed>& need) noexcept {
  found->need_bytes = need ? need->ready_bytes() : 0;
  found->need_managed_bytes = need ? need->managed_bytes : 0;
  found->need_npu_bytes = need ? need->npu_bytes : 0;
  found->need_host_bytes = need ? need->host_bytes : 0;
  found->need_error_bytes = need && need->error_bytes
                                ? *need->error_bytes
                                : std::numeric_limits<std::uint64_t>::max();
  found->need_weight_bytes = need ? need->weight_bytes : 0;
  found->need_state_bytes = need ? need->state_bytes : 0;
  found->need_later_bytes = need ? need->later_bytes : 0;
}

std::span<const GufoCliServePair> Pairs(const GufoCliServePair* items,
                                        std::size_t count) {
  if (count == 0)
    return {};
  return {items, count};
}

server::ServeServerConfig ServerOf(const GufoCliServeServer& options) {
  server::ServeServerConfig config;
  if (options.host.set)
    config.host = Native(options.host.value);
  if (options.port.set)
    config.port = static_cast<int>(options.port.value);
  Set(options.session_count, &config.session_count);
  Set(options.max_connections, &config.max_connections);
  Set(options.max_request_bytes, &config.max_request_body_bytes);
  config.verbose = options.verbose;
  if (options.log_level.set)
    config.log_level = static_cast<server::LogLevel>(options.log_level.value);
  return config;
}

server::TextServeConfig TextOf(const GufoCliServeLlm& options,
                               GufoCliBytes version) {
  server::TextServeConfig text;
  text.model = Native(options.model);
  text.lora = TextLoraOf(options.lora);
  text.vision_model_path = Native(options.vision_model_path);
  text.served_model_names =
      Strings(options.served_model_names, options.served_model_name_count);
  Set(options.max_context, &text.max_context);
  text.enable_yarn = options.enable_yarn;
  Set(options.max_tokens, &text.max_tokens);
  SetSampling(options.sampling, &text.sampling, &text.sampling_supplied);
  Set(options.reasoning_mode, &text.reasoning_mode);
  Set(options.reasoning_effort, &text.reasoning_effort);
  Set(options.preserve_thinking, &text.preserve_thinking);
  Set(options.reasoning_budget, &text.reasoning_budget);
  text.speculative_backend = Native(options.speculative_backend);
  text.dflash_model_path = Native(options.dflash_model_path);
  text.dspark_model_path = Native(options.dspark_model_path);
  text.mtp_model_path = Native(options.mtp_model_path);
  text.draft_policy_given = options.draft_policy_given;
  text.draft_tokens_given = options.draft_tokens_given;
  text.min_draft_tokens_given = options.min_draft_tokens_given;
  text.prefill_chunk_given = options.prefill_chunk_given;
  Set(options.max_pending_requests, &text.max_pending_requests);
  Set(options.max_pending_requests_per_client,
      &text.max_pending_requests_per_client);
  Set(options.request_timeout_ms, &text.request_timeout_ms);
  Set(options.stall_timeout_ms, &text.stall_timeout_ms);
  Set(options.max_output_bytes, &text.max_output_bytes);
  Set(options.max_buffered_output_bytes, &text.max_buffered_output_bytes);
  Set(options.max_buffered_output_bytes_total,
      &text.max_buffered_output_bytes_total);
  text.cache_ram.enabled = !options.cache_ram_off;
  Set(options.cache_ram_bytes, &text.cache_ram.capacity_bytes);
  text.cache_disk_directory = PathOf(options.cache_disk_directory);
  if (options.cache_ram_reserve_bytes.set)
    text.cache_ram_reserve_bytes = options.cache_ram_reserve_bytes.value;
  Set(options.cache_min_tokens, &text.cache_ram.min_prompt_tokens);
  Set(options.cache_disk_bytes, &text.cache_disk_bytes);
  Set(options.cache_disk_staging_bytes, &text.cache_disk_staging_bytes);
  if (options.cache_disk_max_age_seconds.set)
    text.cache_disk_max_age =
        std::chrono::seconds{static_cast<std::chrono::seconds::rep>(
            options.cache_disk_max_age_seconds.value)};
  text.cache_events = options.cache_events;
  text.log_progress = options.log_progress;
  text.trace_path = Native(options.trace_path);
  Set(options.tp_world_size, &text.tp_world_size);
  Set(options.tp_rank, &text.tp_rank);
  text.tp_bind = Native(options.tp_bind);
  text.tp_peer = Native(options.tp_peer);
  text.tp_token_file = PathOf(options.tp_token_file);
  if (options.tp_transport.len != 0)
    text.tp_transport = Native(options.tp_transport);
  text.tp_rdma_device = Native(options.tp_rdma_device);
  Set(options.tp_rdma_port, &text.tp_rdma_port);
  if (options.tp_gid_index.set)
    text.tp_gid_index = static_cast<std::uint32_t>(options.tp_gid_index.value);
  text.tp_options_given = options.tp_options_given;
  text.served_version = View(version);
  return text;
}

server::SpeechServeConfig SpeechOf(const GufoCliServeSpeech& options) {
  server::SpeechServeConfig speech;
  speech.tts = options.tts;
  speech.model = PathOf(options.model);
  speech.mmproj = PathOf(options.mmproj);
  speech.context = static_cast<std::size_t>(options.context);
  speech.served_model_names =
      Strings(options.served_model_names, options.served_model_name_count);
  for (const auto& voice : Pairs(options.voices, options.voice_count))
    speech.voice_specs.emplace_back(Native(voice.name), Native(voice.value));
  for (const auto& text : Pairs(options.voice_texts, options.voice_text_count))
    speech.voice_text_specs.emplace(Native(text.name), Native(text.value));
  for (const auto& language :
       Pairs(options.voice_languages, options.voice_language_count))
    speech.voice_lang_specs.emplace(Native(language.name),
                                    Native(language.value));
  return speech;
}

ext::Capability CapabilityOf(GufoCliModelKind kind) {
  switch (kind) {
    case GUFO_CLI_MODEL_EMBEDDING:
      return ext::Capability::kEmbeddings;
    case GUFO_CLI_MODEL_RERANK:
      return ext::Capability::kRerank;
    case GUFO_CLI_MODEL_AUDIO_GENERATION:
      return ext::Capability::kAudioGeneration;
    case GUFO_CLI_MODEL_FRAME_POSTPROCESS:
      return ext::Capability::kFramePostprocess;
    case GUFO_CLI_MODEL_OBJECT_GENERATION:
      return ext::Capability::kObjectGeneration;
    case GUFO_CLI_MODEL_IMAGE:
      return ext::Capability::kImageGeneration;
    case GUFO_CLI_MODEL_VIDEO:
      return ext::Capability::kVideoGeneration;
    case GUFO_CLI_MODEL_DECISION:
      break;
  }
  return ext::Capability::kDecision;
}

server::ModelServeConfig ModelOf(const GufoCliServeModel& options) {
  std::filesystem::path manifest;
  if (options.manifest.set)
    manifest = PathOf(options.manifest.value);
  else if (options.kind == GUFO_CLI_MODEL_VIDEO)
    manifest = DefaultH3SourceManifest();
  return {.capability = CapabilityOf(options.kind),
          .model = PathOf(options.model),
          .launch = &options.launch,
          .served_model_name = Native(options.served_model_name),
          .projector = Native(options.mmproj),
          .context = options.context,
          .manifest = std::move(manifest),
          .loras = VideoLorasOf(options.loras, options.lora_count)};
}

server::ServeModalityConfig ModalityOf(const GufoCliServeRequest& request) {
  if (request.speech != nullptr)
    return SpeechOf(*request.speech);
  if (request.model != nullptr)
    return ModelOf(*request.model);
  return TextOf(*request.llm, request.version);
}

}  // namespace

server::ServeConfig ServeConfigOf(const GufoCliServeRequest& request) {
  server::ServeConfig config;
  config.server = ServerOf(request.server);
  config.provider_options = {
      .command = std::string(View(request.provider_command)),
      .tokens =
          Strings(request.provider_options, request.provider_option_count)};
  config.modality = ModalityOf(request);
  if (request.check_only)
    config.check_only = {
        .provider = std::string(View(request.model_provider)),
        .extension = std::string(View(request.model_extension))};
  return config;
}

GufoCliServer* OpenServer(GufoCliRegistry* registry,
                          const GufoCliServeRequest* request,
                          GufoServedModel* served, std::int32_t* exit_code,
                          bool* print_usage) noexcept {
  auto server = std::make_unique<GufoCliServer>(registry->registry,
                                                ServeConfigOf(*request));
  const auto result = server->Load();
  // Rust writes to the same streams after the callback returns.
  FlushOutput();
  if (!result) {
    *served = server->Served();
    return server.release();
  }
  server.reset();
  FlushOutput();
  *exit_code = result->exit_code;
  *print_usage = result->print_usage;
  return nullptr;
}

void CloseServer(GufoCliServer* server) noexcept {
  delete server;
  FlushOutput();
}

const GufoCliPeersHost& PeersHost() noexcept {
  static constexpr GufoCliPeersHost kHost{
      .beat_ms = 5000,
      .log =
          [](std::uint32_t level, GufoCliBytes component,
             GufoCliBytes text) noexcept {
            server::Logger::Log(static_cast<server::LogLevel>(level),
                                View(component), View(text));
          },
      .memory =
          [](GufoCliPeersMemory* found) noexcept {
            const auto& ledger = mem::StateLedger::Process();
            const auto totals = ledger.Totals();
            found->outstanding_bytes = totals.outstanding_bytes;
            found->pooled_bytes = totals.pooled_bytes;
            found->lendable_bytes = totals.lendable_bytes;
            found->lender_grant_bytes = ledger.LenderGrantBytes();
            const auto need = ext::AnnouncedNeed();
            // Without it, the 64 MiB that ROCm has there.
            found->npu_bytes =
                need && need->npu_bytes ? ext::ReadProcessNpuBytes() : 0;
            found->held_bytes = ext::ReadProcessGttBytes() + found->npu_bytes;
            SetNeed(found, need);
            found->managed_bytes = hip::ManagedBytes();
            found->cached_bytes = mem::ReleasableMemory::Process().bytes();
          },
      .observe_need =
          [](void (*announced)(const GufoCliPeersMemory*)) noexcept {
            need_announced = announced;
            ext::SetNeedObserver([]() noexcept {
              GufoCliPeersMemory found{};
              SetNeed(&found, ext::AnnouncedNeed());
              need_announced(&found);
            });
          },
  };
  return kHost;
}

}  // namespace gufo::cli
