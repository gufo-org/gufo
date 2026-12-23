#include "src/cli/serve/serve_request.hpp"

#include <charconv>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "src/cli/cli_host.hpp"
#include "src/cli/video/video.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::cli {
namespace {

std::span<const GufoCliServePair> Pairs(const GufoCliServePair* items,
                                        std::size_t count) {
  if (count == 0)
    return {};
  return {items, count};
}

// Keep whole integers on the existing port validation path, even if they
// exceed the representation of ServeServerConfig::port.
std::optional<int> EnvPortValue(std::string_view text) {
  int port = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), port);
  if (end != text.data() + text.size())
    return std::nullopt;
  if (error == std::errc::result_out_of_range)
    return text.front() == '-' ? std::numeric_limits<int>::min()
                               : std::numeric_limits<int>::max();
  if (error != std::errc{})
    return std::nullopt;
  return port;
}

server::ServeServerConfig ServerOf(const GufoCliServeServer& options) {
  server::ServeServerConfig config;
  if (options.host.set) {
    config.host = Native(options.host.value);
  } else if (const char* env_host = std::getenv("HOST");
             env_host != nullptr && *env_host != '\0') {
    config.host = env_host;
  }
  if (options.port.set) {
    config.port = static_cast<int>(options.port.value);
  } else if (const char* env_port = std::getenv("PORT");
             env_port != nullptr && *env_port != '\0') {
    if (const auto applied_port = EnvPortValue(env_port))
      config.port = *applied_port;
  }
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

server::VideoServeConfig VideoOf(const GufoCliServeVideo& options) {
  server::VideoServeConfig video;
  video.model = PathOf(options.model);
  Set(options.root, &video.root);
  video.manifest = options.manifest.set ? PathOf(options.manifest.value)
                                        : DefaultH3SourceManifest();
  Set(options.ttl_seconds, &video.ttl_seconds);
  video.served_model_names =
      Strings(options.served_model_names, options.served_model_name_count);
  video.loras = Strings(options.loras, options.lora_count);
  return video;
}

server::ImageServeConfig ImageOf(const GufoCliServeImage& options) {
  server::ImageServeConfig image;
  image.model = PathOf(options.model);
  image.served_model_names =
      Strings(options.served_model_names, options.served_model_name_count);
  for (const auto& lora : Pairs(options.loras, options.lora_count))
    image.loras.files.emplace_back(Native(lora.name), PathOf(lora.value));
  if (options.lora_default_count != 0) {
    for (const auto& lora :
         std::span(options.lora_defaults, options.lora_default_count))
      image.loras.defaults.push_back({Native(lora.name), lora.scale});
  }
  Set(options.steps_default, &image.steps_default);
  return image;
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

server::EmbeddingServeConfig EmbeddingOf(const GufoCliServeEmbedding& options) {
  server::EmbeddingServeConfig embedding;
  embedding.model = PathOf(options.model);
  embedding.served_model_names =
      Strings(options.served_model_names, options.served_model_name_count);
  embedding.default_prompt_name = Native(options.default_prompt_name);
  return embedding;
}

server::DecisionServeConfig DecisionOf(const GufoCliServeDecision& options) {
  server::DecisionServeConfig decision;
  decision.model = PathOf(options.model);
  decision.mmproj = PathOf(options.mmproj);
  decision.served_model_names =
      Strings(options.served_model_names, options.served_model_name_count);
  Set(options.context, &decision.context);
  return decision;
}

server::RerankServeConfig RerankOf(const GufoCliServeRerank& options) {
  server::RerankServeConfig rerank;
  rerank.model = PathOf(options.model);
  rerank.served_model_names =
      Strings(options.served_model_names, options.served_model_name_count);
  return rerank;
}

server::MediaServeConfig MediaOf(const GufoCliServeMedia& options) {
  server::MediaServeConfig media;
  const std::string_view modality = View(options.modality);
  media.capability = modality == "frame-postprocess"
                         ? server::MediaCapability::kFramePostprocess
                     : modality == "object-generation"
                         ? server::MediaCapability::kObjectGeneration
                         : server::MediaCapability::kAudioGeneration;
  media.model = PathOf(options.model);
  Set(options.root, &media.root);
  Set(options.ttl_seconds, &media.ttl_seconds);
  media.served_model_names =
      Strings(options.served_model_names, options.served_model_name_count);
  return media;
}

server::ServeModalityConfig ModalityOf(const GufoCliServeRequest& request) {
  if (request.video != nullptr)
    return VideoOf(*request.video);
  if (request.image != nullptr)
    return ImageOf(*request.image);
  if (request.speech != nullptr)
    return SpeechOf(*request.speech);
  if (request.embedding != nullptr)
    return EmbeddingOf(*request.embedding);
  if (request.decision != nullptr)
    return DecisionOf(*request.decision);
  if (request.rerank != nullptr)
    return RerankOf(*request.rerank);
  if (request.media != nullptr)
    return MediaOf(*request.media);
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

}  // namespace gufo::cli
