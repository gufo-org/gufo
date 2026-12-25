#include "src/cli/serve/serve_request.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/cli_host.hpp"
#include "src/cli/video/video.hpp"
#include "src/ext/host_budget.hpp"
#include "src/ext/memory_need.hpp"
#include "src/ext/memory_need_observer.hpp"
#include "src/ext/process_gtt.hpp"
#include "src/runtime/diagnostics/machine_inventory.hpp"
#include "src/runtime/hip/heap_placement.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/mem/releasable.hpp"

struct GufoCliServer : gufo::server::LoadedServer {
  using LoadedServer::LoadedServer;
};

namespace gufo::cli {
namespace {

std::string ReadText(const char* path) {
  std::ifstream file(path);
  return {std::istreambuf_iterator<char>(file), {}};
}

/// What the machine has for GPU memory. Cgroup limits stay out: whether the
/// kernel charges GPU memory to them shows only once it is taken. False when
/// /proc/meminfo describes a container, when the GPU's use is unknown, and
/// when its memory is what the BIOS reserves, which the host does not see.
bool ReadMachine(GufoCliPeersMachine* found) {
  if (ext::ProcMeminfoIsLxcfs(ReadText("/proc/self/mountinfo")))
    return false;
  const auto meminfo = ReadText("/proc/meminfo");
  const auto available = ext::MeminfoAvailableBytes(meminfo);
  const auto sample = ext::MeminfoSample(meminfo);
  // The integrated GPU is the one with the most host memory. What a card
  // beside it uses of that memory counts as well.
  diagnostics::GttUsage largest;
  std::uint64_t used = 0;
  std::size_t card = 0;
  while (const auto gtt = diagnostics::QueryGtt(card++)) {
    used += gtt->used_bytes;
    if (gtt->total_bytes > largest.total_bytes)
      largest = *gtt;
  }
  if (!available || !sample || largest.vram_bytes >= largest.total_bytes)
    return false;
  *found = {.total_bytes = sample->total,
            .available_bytes = *available,
            .gpu_used_bytes = used,
            .gpu_free_bytes = largest.total_bytes -
                              std::min(largest.used_bytes, largest.total_bytes),
            // The cache of ZFS.
            .hidden_cache = !ReadText("/proc/spl/kstat/zfs/arcstats").empty()};
  return true;
}

void (*need_announced)() = nullptr;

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
    config.log_level = server::LogLevelFromName(View(options.log_level.value));
  return config;
}

server::TextServeConfig TextOf(const GufoCliServeLlm& options) {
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
  // Defaults to --max-pending unless supplied.
  text.max_pending_requests_per_client = text.max_pending_requests;
  Set(options.max_pending_requests_per_client,
      &text.max_pending_requests_per_client);
  Set(options.request_timeout_ms, &text.request_timeout_ms);
  Set(options.stall_timeout_ms, &text.stall_timeout_ms);
  Set(options.max_output_bytes, &text.max_output_bytes);
  Set(options.max_buffered_output_bytes, &text.max_buffered_output_bytes);
  Set(options.max_buffered_output_bytes_total,
      &text.max_buffered_output_bytes_total);
  if (options.cache_ram.set) {
    // The command line checked the value.
    if (const auto cache_ram =
            server::ParseRamCacheOption(View(options.cache_ram.value), nullptr))
      text.cache_ram = *cache_ram;
  }
  text.cache_disk_directory = PathOf(options.cache_disk_directory);
  if (options.cache_ram_reserve_bytes.set)
    text.cache_ram_reserve_bytes = options.cache_ram_reserve_bytes.value;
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
  // As `gufo --version` prints it; CMake defines both for this target.
  text.served_version = GUFO_RELEASE_VERSION " (" GUFO_REVISION ")";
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
          .manifest = std::move(manifest)};
}

server::ServeModalityConfig ModalityOf(const GufoCliServeRequest& request) {
  if (request.speech != nullptr)
    return SpeechOf(*request.speech);
  if (request.model != nullptr)
    return ModelOf(*request.model);
  return TextOf(*request.llm);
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
            found->held_bytes = ext::ReadProcessGttBytes();
            const auto& ledger = mem::StateLedger::Process();
            const auto totals = ledger.Totals();
            const auto grant = ledger.LenderGrantBytes();
            found->promised_bytes =
                totals.outstanding_bytes + (grant > totals.lendable_bytes
                                                ? grant - totals.lendable_bytes
                                                : 0);
            const auto need = ext::AnnouncedNeed();
            found->need_bytes = need ? need->ready_bytes() : 0;
            found->need_managed_bytes = need ? need->managed_bytes : 0;
            found->managed_bytes = hip::ManagedBytes();
            found->need_error_bytes =
                need && need->error_bytes
                    ? *need->error_bytes
                    : std::numeric_limits<std::uint64_t>::max();
            found->need_weight_bytes = need ? need->weight_bytes : 0;
            found->need_state_bytes = need ? need->state_bytes : 0;
            found->releasable_bytes = totals.pooled_bytes +
                                      totals.lendable_bytes +
                                      mem::ReleasableMemory::Process().bytes();
          },
      .machine =
          [](GufoCliPeersMachine* found) noexcept {
            try {
              return ReadMachine(found);
            } catch (...) {
              return false;
            }
          },
      .observe_need =
          [](void (*announced)()) noexcept {
            need_announced = announced;
            ext::SetNeedObserver([]() noexcept { need_announced(); });
          },
  };
  return kHost;
}

}  // namespace gufo::cli
