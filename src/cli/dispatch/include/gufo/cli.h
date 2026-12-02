#ifndef GUFO_CLI_H_
#define GUFO_CLI_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gufo/extension_manager.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust `gufo` command dispatcher (src/cli/dispatch).
   src/cli/main.cpp hands the command line to gufo_cli_main, which replaces
   `--model` values, prints the top-level help and version, runs the commands
   written in Rust, reads the command lines of `decide`, `transcribe`, `speak`,
   `video` and `serve` and calls the host for the rest. Host callbacks are
   noexcept and flush their output before returning, so Rust and C++ output
   keeps its order. Bytes are borrowed for the call. */

/* A byte range; `data` may be null only when `len` is 0. */
typedef struct GufoCliBytes {
  const uint8_t* data;
  size_t len;
} GufoCliBytes;

/* Runs a C++ command with the arguments after its name and returns its exit
   code. */
typedef int32_t (*GufoCliCommandFn)(const GufoCliBytes* args, size_t count);

/* Writes the startup banner for the arguments after the program name. */
typedef void (*GufoCliBannerFn)(const GufoCliBytes* options, size_t count);

/* Writes the extension lines that follow `gufo --version`, or stops the
   built-in registries from loading installed extension modules. */
typedef void (*GufoCliPrintFn)(void);

/* An `ext::Registry` with the built-in extensions registered, as each of
   `decide`, `transcribe`, `video` and `serve` built one before reading its
   command line. */
typedef struct GufoCliRegistry GufoCliRegistry;
typedef GufoCliRegistry* (*GufoCliOpenRegistryFn)(void);
typedef void (*GufoCliCloseRegistryFn)(GufoCliRegistry* registry);

/* An option providers declare for a command (src/cli/provider_options.hpp):
   `--name`, a boolean when it is a bare flag or `--name=value`, the value
   hint and the help text with the declaring providers. */
typedef struct GufoCliProviderOption {
  GufoCliBytes name;
  bool boolean;
  GufoCliBytes value_hint;
  GufoCliBytes description;
} GufoCliProviderOption;
typedef void (*GufoCliProviderOptionFn)(void* context,
                                        const GufoCliProviderOption* option);
/* Calls `add` with `context` for each option the available providers of
   `command`'s capability declare for it, in name order. */
typedef void (*GufoCliProviderOptionsFn)(GufoCliRegistry* registry,
                                         GufoCliBytes command, void* context,
                                         GufoCliProviderOptionFn add);

/* Reads the whole of `text` as `std::stof` (`parse_float`) or
   `std::from_chars` (`parse_float_chars`) does; false when it fails. */
typedef bool (*GufoCliParseFloatFn)(GufoCliBytes text, float* value);

/* The parsed command lines. Values keep the command's defaults when an
   option was not given; `provider_options` are the `--name[=value]` tokens
   `ext::ParseOptions` reads; `positionals` are the other arguments. The
   host validates and runs them as the C++ commands did after parsing, and
   returns the exit code. */
typedef struct GufoCliDecideRequest {
  GufoCliBytes model;
  GufoCliBytes mmproj;
  GufoCliBytes request;
  uint64_t context;
  bool jsonl;
  const GufoCliBytes* provider_options;
  size_t provider_option_count;
} GufoCliDecideRequest;
typedef int32_t (*GufoCliDecideFn)(GufoCliRegistry* registry,
                                   const GufoCliDecideRequest* request);

typedef struct GufoCliTranscribeRequest {
  GufoCliBytes model;
  GufoCliBytes mmproj;
  GufoCliBytes audio;
  GufoCliBytes language;
  GufoCliBytes prompt;
  GufoCliBytes format;
  uint64_t max_tokens;
  uint64_t context;
  uint64_t repeat;
  uint64_t warmup;
  bool live;
  const GufoCliBytes* positionals;
  size_t positional_count;
  const GufoCliBytes* provider_options;
  size_t provider_option_count;
} GufoCliTranscribeRequest;
typedef int32_t (*GufoCliTranscribeFn)(GufoCliRegistry* registry,
                                       const GufoCliTranscribeRequest* request);

typedef struct GufoCliSpeakRequest {
  GufoCliBytes model;
  GufoCliBytes mmproj;
  GufoCliBytes text;
  GufoCliBytes audio;
  GufoCliBytes mode;
  GufoCliBytes system;
  GufoCliBytes tools;
  bool reasoning;
  GufoCliBytes language;
  GufoCliBytes voice;
  GufoCliBytes output;
  GufoCliBytes format;
  uint64_t max_frames;
  uint64_t context;
  float temperature;
  int32_t top_k;
  uint64_t seed;
  const GufoCliBytes* positionals;
  size_t positional_count;
} GufoCliSpeakRequest;
typedef int32_t (*GufoCliSpeakFn)(const GufoCliSpeakRequest* request);

/* A preset override; `set` false keeps the preset's value. */
typedef struct GufoCliVideoOverride {
  bool set;
  int32_t value;
} GufoCliVideoOverride;

/* `prompt` is the positionals joined with spaces. Without `has_manifest`,
   the pinned source manifest; empty report paths derive from the output. */
typedef struct GufoCliVideoRequest {
  GufoCliBytes model;
  GufoCliBytes output;
  GufoCliBytes preset;
  GufoCliBytes first_frame;
  GufoCliBytes last_frame;
  uint64_t seed;
  GufoCliVideoOverride width;
  GufoCliVideoOverride height;
  GufoCliVideoOverride output_width;
  GufoCliVideoOverride output_height;
  GufoCliVideoOverride frames;
  GufoCliVideoOverride steps;
  GufoCliVideoOverride blocks;
  GufoCliVideoOverride reuse;
  GufoCliBytes kernel;
  bool has_selected_frames;
  GufoCliBytes selected_frames;
  GufoCliBytes frames_dir;
  GufoCliBytes latents_dir;
  bool no_audio;
  bool no_mux;
  bool has_manifest;
  GufoCliBytes manifest;
  GufoCliBytes parameters;
  GufoCliBytes report;
  bool profile;
  GufoCliBytes prompt;
} GufoCliVideoRequest;
/* Sets `print_usage` when the usage follows the error it printed. */
typedef int32_t (*GufoCliVideoFn)(const GufoCliVideoRequest* request,
                                  bool* print_usage);

/* `gufo serve`. An option whose `set` is false keeps the C++ default. */
typedef struct GufoCliServeString {
  bool set;
  GufoCliBytes value;
} GufoCliServeString;

typedef struct GufoCliServeUnsigned {
  bool set;
  uint64_t value;
} GufoCliServeUnsigned;

typedef struct GufoCliServeSigned {
  bool set;
  int64_t value;
} GufoCliServeSigned;

typedef struct GufoCliServeFloat {
  bool set;
  float value;
} GufoCliServeFloat;

/* `NAME=VALUE`, as `--voice` and `--lora` give it. */
typedef struct GufoCliServePair {
  GufoCliBytes name;
  GufoCliBytes value;
} GufoCliServePair;

/* The options every modality shares (`ServeServerConfig`). Without `host`
   or `port`, the host applies `HOST` and `PORT` as before. `log_level` is
   already checked. */
typedef struct GufoCliServeServer {
  GufoCliServeString host;
  GufoCliServeSigned port;
  GufoCliServeUnsigned session_count;
  GufoCliServeUnsigned max_connections;
  GufoCliServeUnsigned max_request_bytes;
  bool verbose;
  GufoCliServeString log_level;
} GufoCliServeServer;

/* `gufo serve llm` (`TextServeConfig`). Without
   `max_pending_requests_per_client`, the host uses `max_pending_requests`;
   the sampling options that are set are the ones the command line supplied.
   `cache_ram` is already checked: `off` or a byte count. */
typedef struct GufoCliServeLlm {
  GufoCliBytes model;
  GufoCliBytes vision_model_path;
  const GufoCliBytes* served_model_names;
  size_t served_model_name_count;
  GufoCliServeUnsigned max_context;
  bool enable_yarn;
  GufoCliServeSigned max_tokens;
  GufoCliServeFloat temperature;
  GufoCliServeSigned top_k;
  GufoCliServeFloat top_p;
  GufoCliServeFloat min_p;
  GufoCliServeUnsigned min_keep;
  GufoCliServeSigned seed;
  GufoCliServeFloat repeat_penalty;
  GufoCliServeUnsigned repeat_last_n;
  GufoCliServeFloat frequency_penalty;
  GufoCliServeFloat presence_penalty;
  GufoCliServeString reasoning_mode;
  GufoCliServeString reasoning_effort;
  GufoCliServeString preserve_thinking;
  GufoCliServeSigned reasoning_budget;
  GufoCliBytes speculative_backend;
  GufoCliBytes dflash_model_path;
  GufoCliBytes dspark_model_path;
  GufoCliBytes mtp_model_path;
  bool draft_policy_given;
  bool draft_tokens_given;
  bool min_draft_tokens_given;
  bool prefill_chunk_given;
  GufoCliServeUnsigned max_pending_requests;
  GufoCliServeUnsigned max_pending_requests_per_client;
  GufoCliServeUnsigned request_timeout_ms;
  GufoCliServeUnsigned stall_timeout_ms;
  GufoCliServeUnsigned max_output_bytes;
  GufoCliServeUnsigned max_buffered_output_bytes;
  GufoCliServeUnsigned max_buffered_output_bytes_total;
  GufoCliServeString cache_ram;
  GufoCliBytes cache_disk_directory;
  GufoCliServeUnsigned cache_disk_bytes;
  GufoCliServeUnsigned cache_disk_staging_bytes;
  bool log_progress;
  GufoCliBytes trace_path;
} GufoCliServeLlm;

/* `gufo serve video`; without `manifest`, the pinned source manifest. */
typedef struct GufoCliServeVideo {
  GufoCliBytes model;
  GufoCliServeString root;
  GufoCliServeString manifest;
  GufoCliServeUnsigned ttl_seconds;
  const GufoCliBytes* served_model_names;
  size_t served_model_name_count;
} GufoCliServeVideo;

/* `--lora-default NAME:SCALE`. */
typedef struct GufoCliServeLoraDefault {
  GufoCliBytes name;
  float scale;
} GufoCliServeLoraDefault;

/* `gufo serve image`; `loras` in command-line order. */
typedef struct GufoCliServeImage {
  GufoCliBytes model;
  const GufoCliBytes* served_model_names;
  size_t served_model_name_count;
  const GufoCliServePair* loras;
  size_t lora_count;
  const GufoCliServeLoraDefault* lora_defaults;
  size_t lora_default_count;
} GufoCliServeImage;

/* `gufo serve tts` (`tts`) or `asr`. `voices` are in command-line order;
   the names of `voice_texts` and `voice_languages` are unique. */
typedef struct GufoCliServeSpeech {
  bool tts;
  GufoCliBytes model;
  GufoCliBytes mmproj;
  uint64_t context;
  const GufoCliBytes* served_model_names;
  size_t served_model_name_count;
  const GufoCliServePair* voices;
  size_t voice_count;
  const GufoCliServePair* voice_texts;
  size_t voice_text_count;
  const GufoCliServePair* voice_languages;
  size_t voice_language_count;
} GufoCliServeSpeech;

typedef struct GufoCliServeEmbedding {
  GufoCliBytes model;
  const GufoCliBytes* served_model_names;
  size_t served_model_name_count;
  GufoCliBytes default_prompt_name;
} GufoCliServeEmbedding;

typedef struct GufoCliServeDecision {
  GufoCliBytes model;
  GufoCliBytes mmproj;
  const GufoCliBytes* served_model_names;
  size_t served_model_name_count;
  GufoCliServeUnsigned context;
} GufoCliServeDecision;

typedef struct GufoCliServeRerank {
  GufoCliBytes model;
  const GufoCliBytes* served_model_names;
  size_t served_model_name_count;
} GufoCliServeRerank;

/* The parsed `gufo serve` command line: exactly one modality is non-null.
   `provider_options` were declared for `provider_command`, which is empty
   for video. */
typedef struct GufoCliServeRequest {
  GufoCliServeServer server;
  GufoCliBytes provider_command;
  const GufoCliBytes* provider_options;
  size_t provider_option_count;
  const GufoCliServeLlm* llm;
  const GufoCliServeVideo* video;
  const GufoCliServeImage* image;
  const GufoCliServeSpeech* speech;
  const GufoCliServeEmbedding* embedding;
  const GufoCliServeDecision* decision;
  const GufoCliServeRerank* rerank;
} GufoCliServeRequest;
/* Validates the request, loads the model and serves until shutdown, over
   the registry the command opened; sets `print_usage` when the usage
   follows the error it printed. */
typedef int32_t (*GufoCliServeFn)(GufoCliRegistry* registry,
                                  const GufoCliServeRequest* request,
                                  bool* print_usage);

typedef struct GufoCliHost {
  GufoCliBytes release_version;
  GufoCliBytes revision;
  /* The `gufo eval` default dataset: the source-tree copy when it exists,
     otherwise the installed one. */
  GufoCliBytes eval_source_data;
  GufoCliBytes eval_installed_data;
  GufoCliBannerFn print_banner;
  GufoCliPrintFn print_extension_diagnostics;
  GufoCliCommandFn prompt;
  GufoCliCommandFn chat;
  GufoCliCommandFn bench;
  GufoCliCommandFn diagnose;
  GufoCliCommandFn probe;
  /* `gufo extension`, `gufo model` and `--model` run in Rust over this
     configuration and host (include/gufo/extension_manager.h). */
  const GufoExtensionConfig* extension_config;
  const GufoExtensionHost* extension_host;
  /* Called before `gufo extension` runs. */
  GufoCliPrintFn disable_extension_modules;
  GufoCliOpenRegistryFn open_registry;
  GufoCliCloseRegistryFn close_registry;
  GufoCliProviderOptionsFn provider_options;
  GufoCliParseFloatFn parse_float;
  GufoCliDecideFn decide;
  GufoCliTranscribeFn transcribe;
  GufoCliSpeakFn speak;
  GufoCliVideoFn video;
  GufoCliParseFloatFn parse_float_chars;
  /* `PrepareServeProcess`, before `gufo serve` reads its command line. */
  GufoCliPrintFn prepare_serve_process;
  GufoCliServeFn serve;
} GufoCliHost;

/* Runs the command line `args` (program name first) and returns the process
   exit code. Returns 1 after printing an error on an internal failure. */
int32_t gufo_cli_main(const GufoCliBytes* args, size_t count,
                      const GufoCliHost* host);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_CLI_H_ */
