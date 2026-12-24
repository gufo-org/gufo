#ifndef GUFO_CLI_H_
#define GUFO_CLI_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gufo/extension_manager.h"
#include "gufo/video_parameters.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust `gufo` command dispatcher (src/cli/dispatch).
   The program's `main` is Rust too; src/cli/program_host.cpp gives it a
   GufoCliHost. The dispatcher replaces `--model` values, prints the top-level
   help and version, runs the commands written in Rust, reads the command
   lines of every other command with clap and calls the host's engine shims.
   Host callbacks are noexcept and flush their output before returning, so
   Rust and C++ output keeps its order. Bytes are borrowed for the call. */

/* A byte range; `data` may be null only when `len` is 0. */
typedef struct GufoCliBytes {
  const uint8_t* data;
  size_t len;
} GufoCliBytes;

/* Whether standard error is attached to a terminal. The Rust dispatcher
   uses this only for the startup banner; all banner formatting is in Rust. */
typedef bool (*GufoCliStderrIsTerminalFn)(void);

/* Writes the extension lines that follow `gufo --version`, or stops the
   built-in registries from loading installed extension modules. */
typedef void (*GufoCliPrintFn)(void);
typedef void (*GufoCliExitOnSignalFn)(bool enabled);

/* An `ext::Registry` with the built-in extensions registered, as each
   command that reads provider options built one before reading its command
   line. */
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
/* An option value; one whose `set` is false keeps the C++ default. */
typedef struct GufoCliString {
  bool set;
  GufoCliBytes value;
} GufoCliString;

typedef struct GufoCliUnsigned {
  bool set;
  uint64_t value;
} GufoCliUnsigned;

typedef struct GufoCliSigned {
  bool set;
  int64_t value;
} GufoCliSigned;

typedef struct GufoCliFloat {
  bool set;
  float value;
} GufoCliFloat;

/* `sampling::SamplingConfig`; the options that are set are the ones the
   command line supplied (`sampling::SamplingOverrides`). */
typedef struct GufoCliSampling {
  GufoCliFloat temperature;
  GufoCliSigned top_k;
  GufoCliFloat top_p;
  GufoCliFloat min_p;
  GufoCliUnsigned min_keep;
  GufoCliSigned seed;
  GufoCliFloat repeat_penalty;
  GufoCliUnsigned repeat_last_n;
  GufoCliFloat frequency_penalty;
  GufoCliFloat presence_penalty;
} GufoCliSampling;

typedef struct GufoCliDecideRequest {
  GufoCliBytes model;
  GufoCliBytes mmproj;
  GufoCliBytes request;
  uint64_t context;
  bool jsonl;
  const GufoCliBytes* provider_options;
  size_t provider_option_count;
} GufoCliDecideRequest;

typedef struct GufoCliDecisionService GufoCliDecisionService;
typedef void (*GufoCliDecisionResultFn)(void* context, GufoCliBytes output,
                                        GufoCliBytes error, int32_t status);
typedef void (*GufoCliDecisionResultWithTimingFn)(
    void* context, GufoCliBytes output, GufoCliBytes error, int32_t status,
    double milliseconds, bool report_timing);
typedef GufoCliDecisionService* (*GufoCliDecisionCreateFn)(
    GufoCliRegistry* registry, const GufoCliDecideRequest* request,
    void* context, GufoCliDecisionResultFn result);
typedef void (*GufoCliDecisionFn)(GufoCliDecisionService* service,
                                  GufoCliBytes body, void* context,
                                  GufoCliDecisionResultWithTimingFn result);
typedef void (*GufoCliDecisionCloseFn)(GufoCliDecisionService* service);

/* The speech recognition model of one `gufo transcribe`. */
typedef struct GufoCliTranscriber GufoCliTranscriber;

typedef struct GufoCliTranscribeModel {
  uint64_t default_new_tokens;
  bool supports_live;
  double load_ms;
} GufoCliTranscribeModel;

/* An empty language: the model detects it. */
typedef struct GufoCliTranscribeOptions {
  GufoCliBytes language;
  GufoCliBytes context;
  uint64_t maximum_new_tokens;
} GufoCliTranscribeOptions;

/* The texts stay readable until the model runs again or is freed. */
typedef struct GufoCliTranscript {
  GufoCliBytes backend;
  GufoCliBytes language;
  GufoCliBytes text;
  size_t audio_samples;
  uint32_t sample_rate;
  size_t mel_frames;
  size_t audio_tokens;
  size_t prompt_tokens;
  size_t generated_tokens;
  size_t chunks;
  double decode_audio_ms;
  double feature_extraction_ms;
  double audio_encoder_ms;
  double text_decoder_ms;
  double total_ms;
} GufoCliTranscript;

/* Takes a text, which is lent for the call. */
typedef void (*GufoCliTranscribeTextFn)(void* context, GufoCliBytes text);

/* `gufo transcribe` calls these in this order, from one thread. A call that
   fails gives `result` the reason. */
typedef struct GufoCliTranscribeHost {
  /* Reads the provider options; null when they are wrong. */
  GufoCliTranscriber* (*create)(GufoCliRegistry* registry,
                                const GufoCliBytes* options,
                                size_t option_count, void* context,
                                GufoCliTranscribeTextFn result);
  /* Loads the model. Returns 0, or the exit code after giving `result` the
     whole message. */
  int32_t (*load)(GufoCliTranscriber* transcriber, GufoCliBytes model,
                  GufoCliBytes mmproj, uint64_t capacity,
                  GufoCliTranscribeModel* loaded, void* context,
                  GufoCliTranscribeTextFn result);
  /* Transcribes an audio file, which reaches the model as it is. */
  bool (*run)(GufoCliTranscriber* transcriber, GufoCliBytes file,
              const GufoCliTranscribeOptions* options,
              GufoCliTranscript* transcript, void* context,
              GufoCliTranscribeTextFn result);
  /* Gives `result` the timestamps and other facts of the last run, as a JSON
     object without the counts of its transcript. */
  bool (*facts)(GufoCliTranscriber* transcriber, void* context,
                GufoCliTranscribeTextFn result);
  /* Decodes an audio file for a live transcription. */
  bool (*live_audio)(GufoCliTranscriber* transcriber, GufoCliBytes file,
                     size_t* samples, uint32_t* rate, void* context,
                     GufoCliTranscribeTextFn result);
  bool (*live_open)(GufoCliTranscriber* transcriber,
                    const GufoCliTranscribeOptions* options, void* context,
                    GufoCliTranscribeTextFn result);
  /* Hears `count` samples of the decoded audio from `begin`. `on_text` takes
     new text; Ctrl-C stops the model after it. */
  bool (*live_push)(GufoCliTranscriber* transcriber, size_t begin, size_t count,
                    void* context, GufoCliTranscribeTextFn on_text,
                    GufoCliTranscribeTextFn result);
  bool (*live_finish)(GufoCliTranscriber* transcriber, void* context,
                      GufoCliTranscribeTextFn on_text,
                      GufoCliTranscribeTextFn result);
  /* The whole live transcript, valid until the next call. */
  GufoCliBytes (*live_text)(GufoCliTranscriber* transcriber);
  void (*free)(GufoCliTranscriber* transcriber);
  /* While on, Ctrl-C asks the model to stop. Turning it on forgets an earlier
     Ctrl-C. */
  void (*catch_interrupt)(bool on);
  bool (*interrupted)(void);
  /* Gives `result` a path as C++ prints it. */
  void (*native)(GufoCliBytes path, void* context,
                 GufoCliTranscribeTextFn result);
} GufoCliTranscribeHost;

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

typedef struct GufoCliSpeakProvider {
  GufoCliBytes id;
  bool has_driver;
  bool has_create;
} GufoCliSpeakProvider;
typedef void (*GufoCliSpeakProviderFn)(void* context,
                                       const GufoCliSpeakProvider* provider);
typedef bool (*GufoCliSpeakProbeFn)(GufoCliBytes model, void* context,
                                    GufoCliSpeakProviderFn report);
typedef int32_t (*GufoCliSpeakDriverFn)(GufoCliBytes provider,
                                        const GufoCliSpeakRequest* request);

/* An `int` override; `set` false keeps the preset's value. */
/* `parameters` is null after an `error`, which may be empty. */
typedef void (*GufoCliVideoPresetResultFn)(
    void* context, const GufoVideoParameters* parameters, GufoCliBytes error);
/* The preset's parameters. */
typedef void (*GufoCliVideoPresetFn)(GufoCliBytes name, void* context,
                                     GufoCliVideoPresetResultFn result);
/* A report with status 0, or an error, which may be empty. */
typedef void (*GufoCliVideoResultFn)(void* context, int32_t status,
                                     GufoCliBytes text);
/* Checks the parameters and gives their report. */
typedef void (*GufoCliVideoDescribeFn)(const GufoVideoParameters* parameters,
                                       uint64_t seed,
                                       GufoCliBytes prompt_sha256,
                                       void* context,
                                       GufoCliVideoResultFn result);
/* `gufo video` after the preset and the overrides. `prompt` is the
   positionals joined with spaces. Without `has_manifest`, the pinned source
   manifest. */
typedef struct GufoCliVideoRequest {
  GufoCliBytes model;
  GufoCliBytes output;
  GufoCliBytes first_frame;
  GufoCliBytes last_frame;
  GufoCliBytes frames_dir;
  GufoCliBytes latents_dir;
  bool has_manifest;
  GufoCliBytes manifest;
  GufoCliBytes prompt;
  uint64_t seed;
  bool profile;
  GufoVideoParameters parameters;
} GufoCliVideoRequest;
/* Generates the video and gives the telemetry report, or an error with the
   exit code: 130 after SIGINT or SIGTERM. The model stays loaded while
   `result` runs. */
typedef void (*GufoCliVideoGenerateFn)(const GufoCliVideoRequest* request,
                                       void* context,
                                       GufoCliVideoResultFn result);

/* `NAME=VALUE`, as `--voice` and `--lora` give it. */
typedef struct GufoCliServePair {
  GufoCliBytes name;
  GufoCliBytes value;
} GufoCliServePair;

/* The options every modality shares (`ServeServerConfig`). Without `host`
   or `port`, the host applies `HOST` and `PORT` as before. `log_level` is
   already checked. */
typedef struct GufoCliServeServer {
  GufoCliString host;
  GufoCliSigned port;
  GufoCliUnsigned session_count;
  GufoCliUnsigned max_connections;
  GufoCliUnsigned max_request_bytes;
  bool verbose;
  GufoCliString log_level;
} GufoCliServeServer;

/* `gufo serve llm` (`TextServeConfig`). Without
   `max_pending_requests_per_client`, the host uses `max_pending_requests`;
   `cache_ram` is already checked: `off` or a byte count. */
/* `kind`: 0 LoRA, 1 steering ablation, 2 steering addition
   (`ext::TextAdapterKind`). */
typedef struct GufoCliLoraFile {
  GufoCliBytes path;
  float scale;
  uint8_t kind;
} GufoCliLoraFile;

typedef struct GufoCliLora {
  const GufoCliLoraFile* files;
  size_t count;
  bool init_without_apply;
} GufoCliLora;

typedef struct GufoCliServeLlm {
  GufoCliBytes model;
  GufoCliLora lora;
  GufoCliBytes vision_model_path;
  const GufoCliBytes* served_model_names;
  size_t served_model_name_count;
  GufoCliUnsigned max_context;
  bool enable_yarn;
  GufoCliSigned max_tokens;
  GufoCliSampling sampling;
  GufoCliString reasoning_mode;
  GufoCliString reasoning_effort;
  GufoCliString preserve_thinking;
  GufoCliSigned reasoning_budget;
  GufoCliBytes speculative_backend;
  GufoCliBytes dflash_model_path;
  GufoCliBytes dspark_model_path;
  GufoCliBytes mtp_model_path;
  bool draft_policy_given;
  bool draft_tokens_given;
  bool min_draft_tokens_given;
  bool prefill_chunk_given;
  GufoCliUnsigned max_pending_requests;
  GufoCliUnsigned max_pending_requests_per_client;
  GufoCliUnsigned request_timeout_ms;
  GufoCliUnsigned stall_timeout_ms;
  GufoCliUnsigned max_output_bytes;
  GufoCliUnsigned max_buffered_output_bytes;
  GufoCliUnsigned max_buffered_output_bytes_total;
  GufoCliString cache_ram;
  GufoCliBytes cache_disk_directory;
  GufoCliUnsigned cache_ram_reserve_bytes;
  GufoCliUnsigned cache_disk_bytes;
  GufoCliUnsigned cache_disk_staging_bytes;
  /* --cache-disk-max-age, already checked, in seconds. */
  GufoCliUnsigned cache_disk_max_age_seconds;
  /* --cache-events: the experimental cache listing and event routes. */
  bool cache_events;
  bool log_progress;
  GufoCliBytes trace_path;
  GufoCliUnsigned tp_world_size;
  GufoCliUnsigned tp_rank;
  GufoCliBytes tp_bind;
  GufoCliBytes tp_peer;
  GufoCliBytes tp_token_file;
  GufoCliBytes tp_transport;
  GufoCliBytes tp_rdma_device;
  GufoCliUnsigned tp_rdma_port;
  GufoCliUnsigned tp_gid_index;
  /* Any --tp-* option other than --tp-world-size was given, even with its
     default value. */
  bool tp_options_given;
} GufoCliServeLlm;

/* `gufo serve video`; without `manifest`, the pinned source manifest. */
typedef struct GufoCliServeVideo {
  GufoCliBytes model;
  GufoCliString root;
  GufoCliString manifest;
  GufoCliUnsigned ttl_seconds;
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
  GufoCliUnsigned steps_default;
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
  GufoCliUnsigned context;
} GufoCliServeDecision;

typedef struct GufoCliServeRerank {
  GufoCliBytes model;
  const GufoCliBytes* served_model_names;
  size_t served_model_name_count;
} GufoCliServeRerank;

/* An experimental media modality: `modality` is the subcommand,
   "audio-generation", "frame-postprocess" or "object-generation". */
typedef struct GufoCliServeMedia {
  GufoCliBytes modality;
  GufoCliBytes model;
  GufoCliString root;
  GufoCliUnsigned ttl_seconds;
  const GufoCliBytes* served_model_names;
  size_t served_model_name_count;
} GufoCliServeMedia;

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
  const GufoCliServeMedia* media;
  /* Only check the request, before its model is downloaded: every error that
     needs no model file, and whether `model_provider` (or, when that is
     empty, any provider of `model_extension`) serves this modality. */
  bool check_only;
  GufoCliBytes model_provider;
  GufoCliBytes model_extension;
} GufoCliServeRequest;
/* Validates the request, loads the model and serves until shutdown, over
   the registry the command opened; sets `print_usage` when the usage
   follows the error it printed. */
typedef int32_t (*GufoCliServeFn)(GufoCliRegistry* registry,
                                  const GufoCliServeRequest* request,
                                  bool* print_usage);

/* The draft models given to `prompt`, `chat` or `bench`. */
typedef struct GufoCliDraft {
  GufoCliBytes mtp_model;
  GufoCliBytes dflash_model;
  GufoCliBytes dspark_model;
} GufoCliDraft;

/* `gufo prompt` or `gufo chat`. `prompt` is `--prompt`
   joined with the positionals in argument order; chat leaves it, `file`,
   `raw` and `no_display_prompt` empty. */
typedef struct GufoCliTextRequest {
  GufoCliBytes model;
  GufoCliUnsigned max_context;
  GufoCliLora lora;
  GufoCliBytes mmproj;
  const GufoCliBytes* images;
  size_t image_count;
  bool add_vision_id;
  GufoCliBytes prompt;
  GufoCliBytes file;
  GufoCliBytes system;
  GufoCliUnsigned max_tokens;
  GufoCliSampling sampling;
  GufoCliString think;
  GufoCliString reasoning_effort;
  GufoCliString preserve_thinking;
  bool raw;
  bool no_display_prompt;
  GufoCliDraft draft;
  bool verbose;
  bool cpu;
  const GufoCliBytes* provider_options;
  size_t provider_option_count;
} GufoCliTextRequest;
/* Token counts; `set` false keeps the default list. */
typedef struct GufoCliSizes {
  bool set;
  const uint64_t* values;
  size_t count;
} GufoCliSizes;

/* `gufo bench`. */
typedef struct GufoCliBenchRequest {
  GufoCliBytes model;
  GufoCliLora lora;
  GufoCliSizes n_prompt;
  GufoCliSizes n_gen;
  GufoCliSizes n_depth;
  GufoCliSizes concurrency;
  GufoCliUnsigned repetitions;
  GufoCliUnsigned validate_prefill;
  GufoCliDraft draft;
  GufoCliSampling sampling;
  bool enable_yarn;
  bool verbose;
  const GufoCliBytes* provider_options;
  size_t provider_option_count;
} GufoCliBenchRequest;

/* The model of one `gufo prompt`, `gufo chat` or `gufo bench`. */
typedef struct GufoCliTextModel GufoCliTextModel;

/* What `gufo bench` measures, defaults included; readable until `free`. */
typedef struct GufoCliTextWorkload {
  const size_t* prompts;
  size_t prompt_count;
  const size_t* generations;
  size_t generation_count;
  /* Context lengths each of them continues; 0 is none. */
  const size_t* depths;
  size_t depth_count;
  size_t repetitions;
  /* A model may continue a context this many tokens before its end. */
  size_t prefill_unit;
} GufoCliTextWorkload;

/* The provider that claims a model file or directory; not `known`: none
   does, and the rest is empty. `id` is readable until `free`. */
typedef struct GufoCliTextProvider {
  bool directory;
  bool known;
  GufoCliBytes id;
  /* It gives the server's engine a runner. */
  bool has_runner;
  /* It has a driver of its own for the command. */
  bool has_driver;
  /* Its bench driver measures simultaneous requests. */
  bool measures_concurrency;
} GufoCliTextProvider;

/* The texts are readable until the next call with the model. */
typedef struct GufoCliTextAnswer {
  size_t prompt_tokens;
  /* Of these, taken from the prompt cache. */
  size_t cached_prompt_tokens;
  size_t completion_tokens;
  double prefill_ms;
  double decode_ms;
  size_t draft_rounds;
  size_t draft_tokens;
  size_t draft_accepted_tokens;
  size_t lookup_tokens;
  size_t lookup_accepted_tokens;
  GufoCliBytes text;
  /* What encloses the reasoning in `text`; empty without one. */
  GufoCliBytes reasoning_open;
  GufoCliBytes reasoning_close;
} GufoCliTextAnswer;

typedef void (*GufoCliTextResultFn)(void* context, GufoCliBytes text);

/* `gufo prompt`, `gufo chat` and `gufo bench` call these in this order, from
   one thread. A call that fails gives `result` the reason. */
typedef struct GufoCliTextHost {
  /* Read the provider options and check the sampling options; null when
     they are wrong. */
  GufoCliTextModel* (*create_text)(GufoCliRegistry* registry,
                                   GufoCliBytes command,
                                   const GufoCliTextRequest* request,
                                   void* context, GufoCliTextResultFn result);
  GufoCliTextModel* (*create_bench)(GufoCliRegistry* registry,
                                    const GufoCliBenchRequest* request,
                                    GufoCliTextWorkload* workload,
                                    void* context, GufoCliTextResultFn result);
  /* Finds the provider; false for a file that is no model. */
  bool (*open)(GufoCliTextModel* model, GufoCliTextProvider* provider,
               void* context, GufoCliTextResultFn result);
  /* Completes the options for the provider's own `driver` or its runner:
     `backend` drafts ("off", or empty for the default), and a driver gets
     `prompt`. Returns 0, or the exit code after giving `result` the reason. */
  int32_t (*prepare)(GufoCliTextModel* model, GufoCliBytes backend, bool driver,
                     GufoCliBytes prompt, void* context,
                     GufoCliTextResultFn result);
  /* Runs the provider's own driver; the exit code. */
  int32_t (*drive)(GufoCliTextModel* model);
  /* Whether this build can load a runner. */
  bool (*has_engine)(void);
  /* Loads the runner. Returns 0 after giving `result` the model's name, or
     the reason with 1 when it was refused and 2 after an exception. */
  int32_t (*load)(GufoCliTextModel* model, void* context,
                  GufoCliTextResultFn result);
  /* Adds a message of `role` (`ext::ChatRole`) to the conversation, with the
     images of the command line if asked. */
  bool (*message)(GufoCliTextModel* model, int32_t role, GufoCliBytes content,
                  GufoCliBytes thought, bool with_images, void* context,
                  GufoCliTextResultFn result);
  /* Answers the conversation, `streamed` as one of several turns; gives
     `on_text` each piece. */
  bool (*chat)(GufoCliTextModel* model, bool streamed,
               GufoCliTextAnswer* answer, void* context,
               GufoCliTextResultFn on_text, GufoCliTextResultFn result);
  /* Continues `prompt` without a chat template. */
  bool (*complete)(GufoCliTextModel* model, GufoCliBytes prompt,
                   GufoCliTextAnswer* answer, void* context,
                   GufoCliTextResultFn on_text, GufoCliTextResultFn result);
  /* One benchmark run, which generates `tokens` tokens: `reuse` what the
     prompt cache holds, `capture` the prompt for later runs. */
  bool (*measure)(GufoCliTextModel* model, GufoCliBytes prompt, size_t tokens,
                  bool reuse, bool capture, GufoCliTextAnswer* answer,
                  void* context, GufoCliTextResultFn result);
  bool (*count_tokens)(GufoCliTextModel* model, GufoCliBytes text,
                       size_t* count, void* context,
                       GufoCliTextResultFn result);
  void (*free)(GufoCliTextModel* model);
  /* Gives `result` a text in the encoding of the C++ code; `message`,
     `prepare`, `complete` and `measure` take texts as they are. */
  void (*native)(GufoCliBytes text, void* context, GufoCliTextResultFn result);
} GufoCliTextHost;

/* HIP device data returned by the probe shim. */
typedef struct GufoCliHipDevice {
  GufoCliBytes name;
  GufoCliBytes architecture;
  int32_t major;
  int32_t minor;
  uint64_t total_global_mem;
  int32_t index;
} GufoCliHipDevice;
typedef void (*GufoCliHipDeviceFn)(void* context,
                                   const GufoCliHipDevice* device);
typedef struct GufoCliHipProbe {
  bool supported;
  int32_t major;
  int32_t minor;
  int32_t patch;
  int32_t device_count; /* -1 when hipGetDeviceCount fails */
  GufoCliBytes error_name;
  char error_storage[256];
} GufoCliHipProbe;
typedef void (*GufoCliHipProbeFn)(void* context, GufoCliHipProbe* probe,
                                  GufoCliHipDeviceFn device);

/* `gufo diagnose --benchmark`, `--fingerprint` and `--validate-artifact`:
   every value is set, the defaults filled in. The first text set of the
   artifact and the benchmark runs, else the fingerprint. */
typedef struct GufoCliDiagnoseRequest {
  bool json;
  GufoCliBytes validate_artifact;
  GufoCliBytes benchmark;
  GufoCliBytes backends;
  uint32_t warmup;
  uint32_t repetitions;
  uint32_t duration_ms;
  GufoCliBytes working_set_mib;
} GufoCliDiagnoseRequest;
typedef void (*GufoCliDiagnoseCollectResultFn)(void* context,
                                               GufoCliBytes content,
                                               int32_t status);
typedef void (*GufoCliDiagnoseCollectFn)(void* context,
                                         const GufoCliDiagnoseRequest* request,
                                         GufoCliDiagnoseCollectResultFn result);

/* What `gufo diagnose` reports about the machine; the checks and their texts
   are in dispatch/src/machine.rs. */
typedef struct GufoCliGtt {
  uint64_t total_bytes;
  uint64_t used_bytes;
  uint64_t vram_bytes; /* 0 when unknown */
  uint64_t recommended_bytes;
  bool below_recommended;
  /* The BIOS reserves more than the minimum of an RDNA 3.5 APU's memory. */
  bool bios_reserve;
} GufoCliGtt;
typedef struct GufoCliNpu {
  size_t device_count;
  /* The first device. */
  GufoCliBytes node;
  GufoCliBytes driver;
  GufoCliBytes pci_id;
  GufoCliBytes firmware;
  bool opens;
  GufoCliBytes xrt_device;
  GufoCliBytes error; /* why it does not open */
} GufoCliNpu;
typedef struct GufoCliRdmaPort {
  uint32_t number;
  bool active;
  uint32_t mtu;       /* as `ibv_mtu`: 1 = 256 bytes ... 5 = 4096 */
  int32_t link_layer; /* 1 InfiniBand, 2 Ethernet, else unspecified */
  size_t gid_count;
  size_t roce_v2_gid_count;
} GufoCliRdmaPort;
typedef struct GufoCliRdmaDevice {
  GufoCliBytes name;
  GufoCliBytes error; /* empty when its ports are listed */
  const GufoCliRdmaPort* ports;
  size_t port_count;
} GufoCliRdmaDevice;
typedef struct GufoCliRdma {
  bool available; /* libibverbs loads */
  bool listed;    /* and lists the devices */
  GufoCliBytes error;
  const GufoCliRdmaDevice* devices;
  size_t device_count;
} GufoCliRdma;
typedef struct GufoCliMachine {
  GufoCliBytes engine_revision;
  GufoCliBytes timestamp;
  /* Rendered as JSON or as text, as asked. */
  GufoCliBytes fingerprint;
  GufoCliBytes inventory;
  GufoCliBytes compatibility;
  GufoCliBytes fingerprint_id;
  bool compatible;
  GufoCliBytes os_name;
  GufoCliBytes target_platform;
  GufoCliBytes kernel_release;
  GufoCliBytes amdgpu_status;
  GufoCliBytes rocm_version;
  GufoCliBytes cpu_model;
  uint32_t logical_cores;
  uint32_t physical_cores;
  uint64_t memory_total_bytes;
  uint64_t memory_available_bytes;
  uint64_t cgroup_limit_bytes; /* 0 without a limit */
  GufoCliBytes memory_type;
  GufoCliBytes gpu_name;
  GufoCliBytes gpu_architecture;
  uint32_t compute_units;
  GufoCliBytes gpu_driver;
  GufoCliBytes gpu_pci_id;
  GufoCliBytes gpu_power_mode;
  GufoCliBytes gpu_availability;
  int32_t hip_device_index; /* -1 when no HIP device matches */
  bool gpu_supported;
  GufoCliBytes gpu_product;
  /* Null when the driver does not report GTT or the section leaves the check
     out. */
  const GufoCliGtt* gtt;
  const GufoCliNpu* npu;
  const GufoCliRdma* rdma;
} GufoCliMachine;
typedef void (*GufoCliMachineResultFn)(void* context,
                                       const GufoCliMachine* machine);
/* Calls `result` once, with values lent for the call. */
typedef void (*GufoCliMachineFn)(GufoCliBytes section, bool json, void* context,
                                 GufoCliMachineResultFn result);

/* What `gufo --version` and `gufo diagnose` report about the extensions; the
   texts are in dispatch/src/extensions.rs. */
typedef struct GufoCliExtension {
  GufoCliBytes name;
  GufoCliBytes version;
  GufoCliBytes source;
  GufoCliBytes revision; /* empty when none is recorded */
  bool dirty;
  /* Of an excluded extension. */
  GufoCliBytes reason;
  const GufoCliBytes* keys;
  size_t key_count;
} GufoCliExtension;
typedef struct GufoCliProvider {
  GufoCliBytes id;
  GufoCliBytes extension;
  GufoCliBytes capability; /* such as "text_generation" */
  bool available;
  GufoCliBytes unavailable_reason;
  bool accepts_unsized_tensors;
  const GufoCliBytes* keys;
  size_t key_count;
} GufoCliProvider;
typedef struct GufoCliExtensionListing {
  GufoCliBytes api_version;
  GufoCliBytes selection_mode;
  const GufoCliExtension* built;
  size_t built_count;
  const GufoCliExtension* excluded;
  size_t excluded_count;
  const GufoCliProvider* providers; /* in registration order */
  size_t provider_count;
} GufoCliExtensionListing;
typedef void (*GufoCliExtensionListingFn)(
    void* context, const GufoCliExtensionListing* listing);
/* Calls `result` once, with values lent for the call. */
typedef void (*GufoCliListExtensionsFn)(void* context,
                                        GufoCliExtensionListingFn result);

typedef struct GufoCliHost {
  GufoCliBytes release_version;
  GufoCliBytes revision;
  /* The `gufo eval` default dataset: the source-tree copy when it exists,
     otherwise the installed one. */
  GufoCliBytes eval_source_data;
  GufoCliBytes eval_installed_data;
  GufoCliListExtensionsFn list_extensions;
  /* `gufo prompt`, `gufo chat` and `gufo bench`. */
  const GufoCliTextHost* text;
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
  const GufoCliTranscribeHost* transcribe;
  GufoCliVideoPresetFn video_preset;
  GufoCliVideoDescribeFn video_describe;
  GufoCliVideoGenerateFn video_generate;
  GufoCliParseFloatFn parse_float_chars;
  /* `PrepareServeProcess`, before `gufo serve` reads its command line. */
  GufoCliPrintFn prepare_serve_process;
  GufoCliServeFn serve;
  /* While enabled, SIGINT or SIGTERM exits at once with a message that the
     download can resume. */
  GufoCliExitOnSignalFn exit_on_signal;
  GufoCliStderrIsTerminalFn stderr_is_terminal;
  GufoCliHipProbeFn probe_hip;
  GufoCliDecisionCreateFn decide_create;
  GufoCliDecisionFn decide_stream;
  GufoCliDecisionCloseFn decide_close;
  GufoCliSpeakProbeFn probe_speak;
  GufoCliSpeakDriverFn speak_driver;
  GufoCliDiagnoseCollectFn diagnose_collect;
  GufoCliMachineFn diagnose_machine;
} GufoCliHost;

/* Receives what gufo_cli_parse_command read: `status` 0 with the request
   (a GufoCliTextRequest for `prompt` and `chat`, a GufoCliBenchRequest for
   `bench`), 1 with the help text, 2 with the parse error. */
typedef void (*GufoCliParsedFn)(void* context, int32_t status,
                                GufoCliBytes text, const void* request);

/* Reads the arguments after `command` (`prompt`, `chat` or `bench`) as
   the program does, with the options `provider_options` lists for it from
   `registry`, and calls `parsed` once with `context`. For tests that drive
   the C++ commands from argument lists. Returns false on invalid input or
   an unknown command. */
bool gufo_cli_parse_command(GufoCliBytes command, const GufoCliBytes* args,
                            size_t count, GufoCliRegistry* registry,
                            GufoCliProviderOptionsFn provider_options,
                            GufoCliParseFloatFn parse_float, void* context,
                            GufoCliParsedFn parsed);

/* Runs `command` (`prompt`, `chat` or `bench`) with the arguments after it
   and returns the exit code, for tests that drive the commands from argument
   lists. Of `host` it uses the registry, `provider_options`, `parse_float`
   and `text` callbacks; -1 on invalid input or an unknown command. */
int32_t gufo_cli_run_text_command(GufoCliBytes command,
                                  const GufoCliBytes* args, size_t count,
                                  const GufoCliHost* host);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_CLI_H_ */
