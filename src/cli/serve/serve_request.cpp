#include "src/cli/serve/serve_request.hpp"

#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "src/cli/video/video.hpp"
#include "src/ext/extension_host/extension_host.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::cli {
namespace {

std::string_view View(GufoCliBytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

// Values cross as UTF-8 and reach the commands in the native encoding.
std::filesystem::path PathOf(GufoCliBytes bytes) {
  return ext::extension_host::PathOf(View(bytes));
}

std::string Native(GufoCliBytes bytes) {
  return PathOf(bytes).string();
}

std::vector<std::string> Strings(const GufoCliBytes* items, std::size_t count) {
  std::vector<std::string> strings;
  if (count == 0)
    return strings;
  strings.reserve(count);
  for (const auto& item : std::span(items, count))
    strings.push_back(Native(item));
  return strings;
}

std::span<const GufoCliServePair> Pairs(const GufoCliServePair* items,
                                        std::size_t count) {
  if (count == 0)
    return {};
  return {items, count};
}

template<typename T>
void Set(const GufoCliServeUnsigned& option, T* target) {
  if (option.set)
    *target = static_cast<T>(option.value);
}

template<typename T>
void Set(const GufoCliServeSigned& option, T* target) {
  if (option.set)
    *target = static_cast<T>(option.value);
}

void Set(const GufoCliServeFloat& option, float* target) {
  if (option.set)
    *target = option.value;
}

void Set(const GufoCliServeString& option, std::string* target) {
  if (option.set)
    *target = Native(option.value);
}

void Set(const GufoCliServeString& option, std::filesystem::path* target) {
  if (option.set)
    *target = PathOf(option.value);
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
    const std::string_view sv(env_port);
    int parsed_port = 0;
    auto [ptr, ec] =
        std::from_chars(sv.data(), sv.data() + sv.size(), parsed_port);
    if (ec == std::errc{} && ptr == sv.data() + sv.size()) {
      config.port = parsed_port;
    }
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
  text.vision_model_path = Native(options.vision_model_path);
  text.served_model_names =
      Strings(options.served_model_names, options.served_model_name_count);
  Set(options.max_context, &text.max_context);
  text.enable_yarn = options.enable_yarn;
  Set(options.max_tokens, &text.max_tokens);
  auto& sampling = text.sampling;
  Set(options.temperature, &sampling.temperature);
  Set(options.top_k, &sampling.top_k);
  Set(options.top_p, &sampling.top_p);
  Set(options.min_p, &sampling.min_p);
  Set(options.min_keep, &sampling.min_keep);
  Set(options.seed, &sampling.seed);
  Set(options.repeat_penalty, &sampling.repeat_penalty);
  Set(options.repeat_last_n, &sampling.repeat_last_n);
  Set(options.frequency_penalty, &sampling.frequency_penalty);
  Set(options.presence_penalty, &sampling.presence_penalty);
  text.sampling_supplied = {
      options.temperature.set,
      options.top_k.set,
      options.top_p.set,
      options.min_p.set,
      options.min_keep.set,
      options.seed.set,
      options.repeat_penalty.set,
      options.repeat_last_n.set,
      options.frequency_penalty.set,
      options.presence_penalty.set,
  };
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
  Set(options.cache_disk_bytes, &text.cache_disk_bytes);
  Set(options.cache_disk_staging_bytes, &text.cache_disk_staging_bytes);
  text.log_progress = options.log_progress;
  text.trace_path = Native(options.trace_path);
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
  return config;
}

}  // namespace gufo::cli
