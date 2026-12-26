#ifndef GUFO_CLI_H_
#define GUFO_CLI_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gufo/api.h"
#include "gufo/extension_manager.h"
#include "gufo/machine_inventory.h"
#include "gufo/serve_host.h"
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
  uint64_t context;
  const GufoCliBytes* provider_options;
  size_t provider_option_count;
} GufoCliDecideRequest;

/* Answers over the loaded model, once; `runner` has no Rust service. */
typedef void (*GufoCliDecisionRunFn)(void* context,
                                     const GufoApiDecisionRunner* runner);
/* Why the model did not open, with the exit code. */
typedef void (*GufoCliDecisionErrorFn)(void* context, GufoCliBytes message,
                                       int32_t status);
/* Opens the model, calls `run` and unloads the model, or calls `error`. */
typedef void (*GufoCliDecideFn)(GufoCliRegistry* registry,
                                const GufoCliDecideRequest* request,
                                void* context, GufoCliDecisionRunFn run,
                                GufoCliDecisionErrorFn error);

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

/* The options every modality shares (`ServeServerConfig`). `HOST` and `PORT`
   of the environment are applied and `log_level` is checked; the host checks
   the rest. */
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

typedef enum GufoCliModelKind {
  GUFO_CLI_MODEL_EMBEDDING = 0,
  GUFO_CLI_MODEL_RERANK = 1,
  GUFO_CLI_MODEL_DECISION = 2,
  GUFO_CLI_MODEL_AUDIO_GENERATION = 3,
  GUFO_CLI_MODEL_FRAME_POSTPROCESS = 4,
  GUFO_CLI_MODEL_OBJECT_GENERATION = 5,
  GUFO_CLI_MODEL_IMAGE = 6,
  GUFO_CLI_MODEL_VIDEO = 7,
} GufoCliModelKind;

/* A model whose service the command owns: a GufoEmbedService for the first
   two kinds, a GufoDecisionService, a GufoMediaService, a GufoImageService or
   a GufoVideoJobs. */
typedef struct GufoCliServeModel {
  GufoCliModelKind kind;
  GufoServeLaunch launch;
  GufoCliBytes model;
  /* The first --served-model-name; empty without one. */
  GufoCliBytes served_model_name;
  /* Of a decision model. */
  GufoCliBytes mmproj;
  size_t context;
  /* Of a video model; the pinned source manifest unless set. */
  GufoCliString manifest;
} GufoCliServeModel;

/* The parsed `gufo serve` command line: exactly one modality is non-null.
   `provider_options` were declared for `provider_command`, which is empty
   for video. */
typedef struct GufoCliServeRequest {
  GufoCliServeServer server;
  GufoCliBytes provider_command;
  const GufoCliBytes* provider_options;
  size_t provider_option_count;
  const GufoCliServeLlm* llm;
  const GufoCliServeSpeech* speech;
  const GufoCliServeModel* model;
  /* Only check the request, before its model is downloaded: every error that
     needs no model file, and whether `model_provider` (or, when that is
     empty, any provider of `model_extension`) serves this modality. */
  bool check_only;
  GufoCliBytes model_provider;
  GufoCliBytes model_extension;
} GufoCliServeRequest;
/* A server with its model loaded. */
typedef struct GufoCliServer GufoCliServer;
/* Validates the request and loads the model, over the registry the command
   opened. Returns the server with what it serves, or NULL and the exit code
   after printing why; sets `print_usage` when the usage follows that error. */
typedef GufoCliServer* (*GufoCliOpenServerFn)(
    GufoCliRegistry* registry, const GufoCliServeRequest* request,
    GufoServedModel* served, int32_t* exit_code, bool* print_usage);
/* Unloads the model. */
typedef void (*GufoCliCloseServerFn)(GufoCliServer* server);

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

/* What `gufo diagnose --benchmark` measures through HIP. The samples are what
   counts; the statistics and the report are in Rust. */
typedef struct GufoCliBenchmarkOptions {
  uint32_t warmup;
  uint32_t repetitions;        /* the least number of samples */
  uint32_t duration_ms;        /* the least time of a bandwidth path */
  size_t transfer_chunk_bytes; /* allocation only */
  /* Bandwidth uses the first. */
  const size_t* working_set_bytes;
  size_t working_set_count;
} GufoCliBenchmarkOptions;

typedef struct GufoCliBandwidthPath {
  GufoCliBytes path_name;
  GufoCliBytes allocation_type;
  uint64_t working_set_bytes;
  uint32_t warmup_runs;
  double elapsed_ms;
  bool sentinel_verified;
  GufoCliBytes status;
  GufoCliBytes reason;
  const double* samples; /* gigabytes per second */
  size_t sample_count;
} GufoCliBandwidthPath;
typedef void (*GufoCliBandwidthPathFn)(void* context,
                                       const GufoCliBandwidthPath* path);
/* Calls `path` for each. */
typedef void (*GufoCliBandwidthFn)(const GufoCliBenchmarkOptions* options,
                                   void* context, GufoCliBandwidthPathFn path);

/* The sum of `size` bytes, the loop that the path `cpu_read` times. */
typedef uint64_t (*GufoCliReadMemoryFn)(const uint8_t* data, size_t size);

typedef struct GufoCliAllocationPhase {
  GufoCliBytes name;
  GufoCliBytes operation;
  GufoCliBytes unit;
  GufoCliBytes status;
  GufoCliBytes reason;
  const double* samples; /* in `unit` */
  size_t sample_count;
  uint64_t minor_faults;
  uint64_t major_faults;
} GufoCliAllocationPhase;
typedef struct GufoCliAllocationPath {
  GufoCliBytes path_name;
  GufoCliBytes allocation_api;
  GufoCliBytes flags;
  GufoCliBytes status;
  GufoCliBytes reason;
  GufoCliBytes pointer_memory_type;
  GufoCliBytes residency_evidence;
  GufoCliBytes placement_inference;
  uint64_t working_set_bytes;
  uint64_t expected_checksum;
  uint64_t cpu_checksum;
  uint64_t gpu_checksum;
  bool checksum_verified;
  bool managed;
  const GufoCliAllocationPhase* phases;
  size_t phase_count;
} GufoCliAllocationPath;
typedef void (*GufoCliAllocationPathFn)(void* context,
                                        const GufoCliAllocationPath* path);
typedef struct GufoCliPages {
  uint64_t size_bytes;
  uint64_t huge_total;
  uint64_t huge_size_bytes;
} GufoCliPages;
/* Calls `path` for each and fills `pages`; false in a build without HIP. */
typedef bool (*GufoCliAllocationFn)(const GufoCliBenchmarkOptions* options,
                                    GufoCliPages* pages, void* context,
                                    GufoCliAllocationPathFn path);

/* What `gufo diagnose` cannot read from the kernel's files; the rest and the
   report are in Rust. */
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
  GufoCliBytes timestamp;
  const GufoMachineHost* host;
  /* Null when the section leaves them out. */
  const GufoCliNpu* npu;
  const GufoCliRdma* rdma;
} GufoCliMachine;
typedef void (*GufoCliMachineResultFn)(void* context,
                                       const GufoCliMachine* machine);
/* Calls `result` once, with values lent for the call. */
typedef void (*GufoCliMachineFn)(GufoCliBytes section, void* context,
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

/* The GPU memory of this process. */
typedef struct GufoCliPeersMemory {
  uint64_t held_bytes;
  /* Managed memory it has taken, which the kernel does not count above. */
  uint64_t managed_bytes;
  /* Promised to its sessions and prompt cache but not taken yet. */
  uint64_t promised_bytes;
  /* What the model announced to hold once it is ready; 0 when it did not. */
  uint64_t need_bytes;
  /* The managed part of it. */
  uint64_t need_managed_bytes;
  /* The largest error of that number measured in this setup; UINT64_MAX when
     it was never measured. */
  uint64_t need_error_bytes;
  /* The parts of it for weights and for session state. */
  uint64_t need_weight_bytes;
  uint64_t need_state_bytes;
  /* The most its caches give back when the machine runs short of memory. */
  uint64_t releasable_bytes;
} GufoCliPeersMemory;

/* The memory of the machine, which the GPU shares. */
typedef struct GufoCliPeersMachine {
  uint64_t total_bytes;
  /* What new GPU memory can take without anything being given back. */
  uint64_t available_bytes;
  /* GPU memory of all processes. */
  uint64_t gpu_used_bytes;
  /* What is left of what the driver lets the GPU have. */
  uint64_t gpu_free_bytes;
  /* A file cache can be given back that available_bytes leaves out. */
  bool hidden_cache;
} GufoCliPeersMachine;

/* What a server that tells the others on this machine about itself
   (src/serving/peers) needs; valid on any thread until the process ends. */
typedef struct GufoCliPeersHost {
  /* How often a server is heard that has nothing to say. */
  uint32_t beat_ms;
  /* A log line at a level of `GufoServerProcess`. */
  void (*log)(uint32_t level, GufoCliBytes component, GufoCliBytes text);
  void (*memory)(GufoCliPeersMemory* found);
  /* False, with `found` as it was, when the system does not tell. */
  bool (*machine)(GufoCliPeersMachine* found);
  /* Calls `announced` whenever the model has told its need, on the thread
     that loads it. */
  void (*observe_need)(void (*announced)(void));
} GufoCliPeersHost;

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
  GufoCliOpenServerFn open_server;
  GufoCliCloseServerFn close_server;
  /* While enabled, SIGINT or SIGTERM exits at once with a message that the
     download can resume. */
  GufoCliExitOnSignalFn exit_on_signal;
  GufoCliStderrIsTerminalFn stderr_is_terminal;
  GufoCliHipProbeFn probe_hip;
  GufoCliDecideFn decide;
  /* Flushes the C and C++ streams, which Rust writes to as well. */
  GufoCliPrintFn flush_output;
  GufoCliSpeakProbeFn probe_speak;
  GufoCliSpeakDriverFn speak_driver;
  GufoCliReadMemoryFn read_memory;
  GufoCliBandwidthFn measure_bandwidth;
  GufoCliAllocationFn measure_allocation;
  GufoCliMachineFn diagnose_machine;
  /* NULL when `gufo serve` tells the others nothing. */
  const GufoCliPeersHost* peers;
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
