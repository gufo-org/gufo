#ifndef GUFO_PROGRAM_MODEL_H
#define GUFO_PROGRAM_MODEL_H

#include <gufo/api.h>
#include <gufo/machine_inventory.h>
#include <gufo/serve_host.h>
#include <gufo/video_parameters.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* What the Rust commands (src/cli) need from C++: the extensions and
 * their options, the models behind `serve`, `transcribe`, `speak`, `decide`
 * and `video`, and what ROCm, the NPU and RDMA tell `diagnose` and `probe`.
 * `prompt`, `chat` and `bench` have their own table in gufo/cli.h.
 *
 * Callbacks are noexcept and flush what C++ printed before they return, so
 * Rust and C++ output keeps its order. Bytes are borrowed for the call. */

#ifdef __cplusplus
extern "C" {
#endif

/* A byte range; `data` may be null only when `len` is 0. */
typedef struct GufoCliBytes {
  const uint8_t* data;
  size_t len;
} GufoCliBytes;

/* Receives what a call that can fail gives: at most one text, or why it
   failed, with the exit status that fits. The bytes are valid during the
   call. */
typedef struct GufoCliOut {
  void* out;
  void (*failed)(void* out, int32_t status, GufoCliBytes message);
  void (*text)(void* out, GufoCliBytes text);
} GufoCliOut;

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

/* The capabilities of `ext::Capability`, in its order. */
typedef enum GufoCliCapability {
  GUFO_CLI_TEXT_GENERATION_CAPABILITY = 0,
  GUFO_CLI_EMBEDDINGS_CAPABILITY = 1,
  GUFO_CLI_SPEECH_RECOGNITION_CAPABILITY = 2,
  GUFO_CLI_SPEECH_SYNTHESIS_CAPABILITY = 3,
  GUFO_CLI_IMAGE_GENERATION_CAPABILITY = 4,
  GUFO_CLI_VIDEO_GENERATION_CAPABILITY = 5,
  GUFO_CLI_DECISION_CAPABILITY = 6,
  GUFO_CLI_RERANK_CAPABILITY = 7,
  GUFO_CLI_AUDIO_GENERATION_CAPABILITY = 8,
  GUFO_CLI_FRAME_POSTPROCESS_CAPABILITY = 9,
  GUFO_CLI_OBJECT_GENERATION_CAPABILITY = 10,
} GufoCliCapability;

/* The types of `ext::OptionType`, in its order. */
typedef enum GufoCliOptionType {
  GUFO_CLI_OPTION_BOOLEAN = 0,
  GUFO_CLI_OPTION_INTEGER = 1,
  GUFO_CLI_OPTION_NUMBER = 2,
  GUFO_CLI_OPTION_STRING = 3,
  GUFO_CLI_OPTION_PATH = 4,
} GufoCliOptionType;

/* One option one provider declares: `--name`, its type and its help text,
   with the provider's capability and whether this build has the provider. */
typedef struct GufoCliProviderOption {
  GufoCliBytes provider;
  GufoCliCapability capability;
  bool available;
  GufoCliBytes name;
  GufoCliOptionType kind;
  GufoCliBytes help;
} GufoCliProviderOption;

typedef void (*GufoCliProviderOptionFn)(void* context,
                                        const GufoCliProviderOption* option);

/* Calls `add` with `context` for each declaration of every provider that
   applies to `command`, in registration order. */
typedef void (*GufoCliProviderOptionsFn)(GufoCliRegistry* registry,
                                         GufoCliBytes command, void* context,
                                         GufoCliProviderOptionFn add);

/* An option value; one whose `set` is false keeps the C++ default. */
typedef struct GufoCliString {
  bool set;
  GufoCliBytes value;
} GufoCliString;

typedef struct GufoCliUnsigned {
  bool set;
  uint64_t value;
} GufoCliUnsigned;

/* An `int` override; `set` false keeps the preset's value. */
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
  /* 0 without --context: the model's own default. */
  uint64_t context;
  const GufoCliBytes* provider_options;
  size_t provider_option_count;
} GufoCliDecideRequest;

/* Answers over the loaded model, once; `runner` has no Rust service. */
typedef void (*GufoCliDecisionRunFn)(void* context,
                                     const GufoApiDecisionRunner* runner);

/* Opens the model, calls `run` with `context` and unloads the model, or fails.
 */
typedef void (*GufoCliDecideFn)(GufoCliRegistry* registry,
                                const GufoCliDecideRequest* request,
                                void* context, GufoCliDecisionRunFn run,
                                GufoCliOut out);

/* The speech recognition model of one `gufo transcribe`. */
typedef struct GufoCliTranscriber GufoCliTranscriber;

typedef struct GufoCliTranscribeModel {
  uint64_t default_new_tokens;
  bool supports_live;
} GufoCliTranscribeModel;

/* A provider that can hold the model. */
typedef struct GufoCliTranscribeProvider {
  /* False for a provider this build registers without its model. */
  bool opens;
  bool takes_mmproj;
} GufoCliTranscribeProvider;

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

/* `gufo transcribe` calls these in this order, from one thread. The
   failures are the model's own texts; Rust chooses the exit code. */
typedef struct GufoCliTranscribeHost {
  /* Reads the provider options; null when they are wrong. */
  GufoCliTranscriber* (*create)(GufoCliRegistry* registry,
                                const GufoCliBytes* options,
                                size_t option_count, GufoCliOut out);
  /* Selects the provider that claims the model; false when none does. */
  bool (*probe)(GufoCliTranscriber* transcriber, GufoCliBytes model,
                GufoCliTranscribeProvider* selected);
  /* Selects the provider with this ID; false when there is none. */
  bool (*find)(GufoCliTranscriber* transcriber, GufoCliBytes id,
               GufoCliTranscribeProvider* selected);
  /* Opens the model with the selected provider, which must open models. */
  bool (*load)(GufoCliTranscriber* transcriber, GufoCliBytes model,
               GufoCliBytes mmproj, uint64_t capacity,
               GufoCliTranscribeModel* loaded, GufoCliOut out);
  /* Transcribes an audio file, which reaches the model as it is. */
  bool (*run)(GufoCliTranscriber* transcriber, GufoCliBytes file,
              const GufoCliTranscribeOptions* options,
              GufoCliTranscript* transcript, GufoCliOut out);
  /* Gives the timestamps and other facts of the last run, as a JSON
     object without the counts of its transcript. */
  bool (*facts)(GufoCliTranscriber* transcriber, GufoCliOut out);
  /* Decodes an audio file for a live transcription. */
  bool (*live_audio)(GufoCliTranscriber* transcriber, GufoCliBytes file,
                     size_t* samples, uint32_t* rate, GufoCliOut out);
  bool (*live_open)(GufoCliTranscriber* transcriber,
                    const GufoCliTranscribeOptions* options, GufoCliOut out);
  /* Hears `count` samples of the decoded audio from `begin`. This call
     and `live_finish` give each new text, so more than one; Ctrl-C stops the
     model after it. */
  bool (*live_push)(GufoCliTranscriber* transcriber, size_t begin, size_t count,
                    GufoCliOut out);
  bool (*live_finish)(GufoCliTranscriber* transcriber, GufoCliOut out);
  /* The whole live transcript, valid until the next call. */
  GufoCliBytes (*live_text)(GufoCliTranscriber* transcriber);
  void (*free)(GufoCliTranscriber* transcriber);
  /* Gives a path as C++ prints it. */
  void (*native)(GufoCliBytes path, GufoCliOut out);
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

/* The calls below give nothing when the video provider is not available. */
typedef void (*GufoCliVideoParametersFn)(void* context,
                                         const GufoVideoParameters* parameters);

/* Gives `parameters` the preset's, or `out` an error, which may be empty. */
typedef void (*GufoCliVideoPresetFn)(GufoCliBytes name, void* context,
                                     GufoCliVideoParametersFn parameters,
                                     GufoCliOut out);

/* Checks the parameters and gives their report, or an error, which may be
   empty. */
typedef void (*GufoCliVideoDescribeFn)(const GufoVideoParameters* parameters,
                                       uint64_t seed,
                                       GufoCliBytes prompt_sha256,
                                       GufoCliOut out);

/* Sets `frames` to the length of a video that follows these files, when their
   sound gives it, or gives `out` an error. */
typedef void (*GufoCliVideoReferenceFramesFn)(const GufoCliBytes* references,
                                              size_t reference_count,
                                              int32_t* frames, GufoCliOut out);

/* Receives how far a generation is, on any thread. */
typedef void (*GufoCliVideoProgressFn)(GufoCliBytes phase, int32_t completed,
                                       int32_t total);

/* `kind`: 0 LoRA, 1 steering ablation, 2 steering addition
   (`ext::TextAdapterKind`). */
typedef struct GufoCliLoraFile {
  GufoCliBytes path;
  float scale;
  uint8_t kind;
} GufoCliLoraFile;

/* `gufo video` after the preset and the overrides. `prompt` is the
   positionals joined with spaces. Without `has_manifest`, the pinned source
   manifest. */
typedef struct GufoCliVideoRequest {
  GufoCliBytes model;
  GufoCliBytes output;
  GufoCliBytes first_frame;
  GufoCliBytes last_frame;
  /* Images, videos and audio files, in the order the prompt numbers them. */
  const GufoCliBytes* references;
  size_t reference_count;
  GufoCliBytes frames_dir;
  GufoCliBytes latents_dir;
  bool has_manifest;
  GufoCliBytes manifest;
  GufoCliBytes prompt;
  uint64_t seed;
  GufoCliVideoProgressFn progress; /* may be null */
  GufoVideoParameters parameters;
  const GufoCliLoraFile* loras; /* in the order they apply, all of kind 0 */
  size_t lora_count;
} GufoCliVideoRequest;

/* Generates the video and gives the telemetry report, or an error with the
   exit code: 130 after SIGINT or SIGTERM. The model stays loaded while
   `out` receives it. */
typedef void (*GufoCliVideoGenerateFn)(const GufoCliVideoRequest* request,
                                       GufoCliOut out);

/* `NAME=VALUE`, as `--voice` and `--lora` give it. */
typedef struct GufoCliServePair {
  GufoCliBytes name;
  GufoCliBytes value;
} GufoCliServePair;

/* The options every modality shares (`ServeServerConfig`). `HOST` and `PORT`
   of the environment are applied and `log_level` is a level of
   `GufoServerProcess`; the host checks the rest. */
typedef struct GufoCliServeServer {
  GufoCliString host;
  GufoCliSigned port;
  GufoCliUnsigned session_count;
  GufoCliUnsigned max_connections;
  GufoCliUnsigned max_request_bytes;
  bool verbose;
  GufoCliUnsigned log_level;
} GufoCliServeServer;

typedef struct GufoCliLora {
  const GufoCliLoraFile* files;
  size_t count;
  bool init_without_apply;
} GufoCliLora;

/* `gufo serve llm` (`TextServeConfig`). */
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
  /* --cache-ram-bytes: `off`, or the byte count, of which 0 is automatic. */
  bool cache_ram_off;
  GufoCliUnsigned cache_ram_bytes;
  GufoCliBytes cache_disk_directory;
  GufoCliUnsigned cache_ram_reserve_bytes;
  /* --cache-min-tokens: shorter prompts keep no checkpoint. */
  GufoCliUnsigned cache_min_tokens;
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
  /* Of a decision model; a context of 0 is the model's own default. */
  GufoCliBytes mmproj;
  size_t context;
  /* Of a video model; the pinned source manifest unless set. */
  GufoCliString manifest;
  const GufoCliLoraFile* loras; /* in the order they apply, all of kind 0 */
  size_t lora_count;
} GufoCliServeModel;

/* The parsed `gufo serve` command line: exactly one modality is non-null.
   `provider_options` were declared for `provider_command`, which is empty
   for video. `version` is what `gufo --version` prints. */
typedef struct GufoCliServeRequest {
  GufoCliBytes version;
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

/* Whether host memory can be pinned for the GPU, by a trial. */
typedef struct GufoCliHostPin {
  bool pinned;
  uint64_t trial_bytes;
  /* The locked-memory limit; UINT64_MAX when there is none. */
  uint64_t limit_bytes;
  GufoCliBytes failure; /* empty when pinned */
} GufoCliHostPin;

typedef struct GufoCliMachine {
  const GufoMachineHost* host;
  /* Null when the section leaves them out. */
  const GufoCliNpu* npu;
  const GufoCliRdma* rdma;
  /* Also null where nothing can be tried, as on Windows. */
  const GufoCliHostPin* host_pin;
  /* Why no model can run on the GPU although it is found; empty when nothing
     is known to prevent it, or the section leaves the GPU out. */
  GufoCliBytes gpu_refusal;
} GufoCliMachine;

typedef void (*GufoCliMachineResultFn)(void* context,
                                       const GufoCliMachine* machine);

/* Calls `result` once, with values lent for the call. */
typedef void (*GufoCliMachineFn)(GufoCliBytes section, void* context,
                                 GufoCliMachineResultFn result);

/* What `gufo --version` and `gufo diagnose` report about the extensions; the
   texts are in src/cli/src/diagnose/extensions.rs. */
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
  GufoCliCapability capability;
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

/* The GPU and NPU memory of this process. */
typedef struct GufoCliPeersMemory {
  uint64_t held_bytes;
  /* The part of it on the NPU, which is no GPU memory. */
  uint64_t npu_bytes;
  /* Managed memory it has taken for its need, which the kernel does not count
     above. */
  uint64_t managed_bytes;
  /* `mem::StateMemoryTotals`: promised to its sessions but not taken yet,
     made ahead of use, and lent by the prompt cache, with the cache's grant. */
  uint64_t outstanding_bytes;
  uint64_t pooled_bytes;
  uint64_t lendable_bytes;
  uint64_t lender_grant_bytes;
  /* What the model announced to hold once it is ready; 0 when it did not. */
  uint64_t need_bytes;
  /* The managed part of it. */
  uint64_t need_managed_bytes;
  uint64_t need_npu_bytes; /* The part of it on the NPU. */
  /* The part of it in host memory. */
  uint64_t need_host_bytes;
  /* The largest error of that number measured in this setup; UINT64_MAX when
     it was never measured. */
  uint64_t need_error_bytes;
  /* The parts of it for weights and for session state. */
  uint64_t need_weight_bytes;
  uint64_t need_state_bytes;
  /* The peak of a default request beside it, for a model that loads on
     demand; else 0. */
  uint64_t need_later_bytes;
  /* What its other caches give back when the machine runs short of memory. */
  uint64_t cached_bytes;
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
  /* Only a test sets it, to a machine of its own; false when the system does
     not tell. Without it Rust reads what the system tells. */
  bool (*machine)(GufoCliPeersMachine* found);
  /* Calls `announced` whenever the model has told its need, on the thread
     that loads it, with the `need_` fields set and the others 0. */
  void (*observe_need)(void (*announced)(const GufoCliPeersMemory* found));
  /* Only a test sets it: the directory whose `proc` and `sys/fs/cgroup` stand
     for the system's. Empty: `/`. */
  GufoCliBytes cgroup_root;
} GufoCliPeersHost;

typedef struct GufoProgramModel {
  GufoCliListExtensionsFn list_extensions;
  /* Called before `gufo extension` runs. */
  GufoCliPrintFn disable_extension_modules;
  GufoCliOpenRegistryFn open_registry;
  GufoCliCloseRegistryFn close_registry;
  GufoCliProviderOptionsFn provider_options;
  const GufoCliTranscribeHost* transcribe;
  GufoCliVideoPresetFn video_preset;
  GufoCliVideoReferenceFramesFn video_reference_frames;
  GufoCliVideoDescribeFn video_describe;
  GufoCliVideoGenerateFn video_generate;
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
  /* While on, Ctrl-C asks the model of `transcribe` or `speak` to stop.
     Turning it on forgets an earlier Ctrl-C. */
  void (*catch_interrupt)(bool on);
  bool (*interrupted)(void);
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
} GufoProgramModel;

#ifdef __cplusplus
}
#endif

#endif /* GUFO_PROGRAM_MODEL_H */
