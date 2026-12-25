#ifndef GUFO_API_H_
#define GUFO_API_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gufo/audio.h"
#include "gufo/chat_request.h"
#include "gufo/chat_response.h"
#include "gufo/decision.h"
#include "gufo/embed.h"
#include "gufo/embedding_request.h"
#include "gufo/generation_parse.h"
#include "gufo/http_server.h"
#include "gufo/image_service.h"
#include "gufo/media_service.h"
#include "gufo/video_jobs.h"
#include "gufo/video_parameters.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The HTTP routes. They answer from the Rust services and the data that the
   callbacks below pass. All callbacks may run on several threads at once and
   must not unwind.

   A callback that returns int and takes `error` gives 1 after passing its
   data, 0 when there is none, and -1 after passing a message to `error`,
   which the client receives with status 500. Bytes are valid for the call. */

typedef struct GufoApiJobs {
  bool counted; /* false when the server runs no jobs */
  uint64_t queued;
  uint64_t running;
} GufoApiJobs;

/* Bits of GufoApiModel.modalities. */
#define GUFO_API_TEXT 1u
#define GUFO_API_IMAGE 2u
#define GUFO_API_AUDIO 4u

/* An entry of GET /v1/models. Empty bytes and zeros are left out. */
typedef struct GufoApiModel {
  GufoHttpSliceView id;
  GufoHttpSliceView owned_by;
  size_t context_length;
  GufoHttpSliceView root;
  GufoHttpSliceView capability;
  GufoHttpSliceView gufo; /* JSON */
  uint32_t modalities;
} GufoApiModel;

typedef struct GufoApiProps {
  GufoHttpSliceView model;
  GufoHttpSliceView model_path; /* empty: left out */
  GufoHttpSliceView build_info; /* empty: left out */
  size_t slots;                 /* 0: left out */
  bool shared_state;
  size_t max_prompt_tokens; /* with shared_state */
  size_t context;           /* 0: left out */
  bool images;
  double temperature;
  double top_k;
  double top_p;
  double min_p;
  double seed;
  double repeat_penalty;
  double repeat_last_n;
  double frequency_penalty;
  double presence_penalty;
  size_t max_tokens; /* 0: no limit */
} GufoApiProps;

typedef struct GufoApiSlot {
  GufoHttpSliceView model;
  size_t context;
  bool processing;
  bool speculative;
  uint64_t request;
  size_t prompt_tokens;
  size_t cached_prompt_tokens;
  size_t processed_prompt_tokens;
  size_t generated_tokens;
  size_t remaining_tokens;
  double prefill_ms;
  double decode_ms;
  size_t draft_rounds;
  size_t draft_tokens;
  size_t draft_accepted_tokens;
} GufoApiSlot;

typedef struct GufoApiRequestLog {
  GufoHttpSliceView id;
  GufoHttpSliceView method;
  GufoHttpSliceView path;
  int status;
  double duration_ms;
  GufoHttpSliceView details;
  GufoHttpSliceView outcome;
  uint32_t level; /* when status and outcome are unremarkable */
} GufoApiRequestLog;

/* Log levels, as gufo::server::LogLevel. */
#define GUFO_API_LOG_DEBUG 0u
#define GUFO_API_LOG_INFO 1u
#define GUFO_API_LOG_ERROR 3u

typedef void (*GufoApiModelFn)(void* out, const GufoApiModel* model);
typedef void (*GufoApiPropsFn)(void* out, const GufoApiProps* props);
typedef void (*GufoApiSlotFn)(void* out, const GufoApiSlot* slot);

/* Whether the client gave the request up; asked while a service works, from any
   thread. The
   context is valid during the request, and beyond it while a reference that
   `retain` returned is not given back to `release`. Both are NULL for a context
   that outlives every use. */
typedef struct GufoApiCancel {
  int (*cancelled)(const void* context);
  const void* context;
  const void* (*retain)(const void* context);
  void (*release)(const void* context);
} GufoApiCancel;

/* The inputs of a request, owned by C++. */
typedef struct GufoApiInputs GufoApiInputs;

/* Kinds of an input's part, as gufo::ext::EmbeddingPart::Type. */
#define GUFO_API_PART_TEXT 0u
#define GUFO_API_PART_IMAGE 1u
#define GUFO_API_PART_AUDIO 2u
#define GUFO_API_PART_VIDEO 3u

/* Longest embedding input in tokens and most documents to rerank. */
#define GUFO_API_MAX_INPUT_TOKENS 8192
#define GUFO_API_MAX_DOCUMENTS 2048

/* How a model runner ended. */
#define GUFO_API_RUN_OK 0u
#define GUFO_API_RUN_CANCELLED 1u
#define GUFO_API_RUN_TOO_LONG 2u
#define GUFO_API_RUN_INVALID 3u
#define GUFO_API_RUN_INVALID_AUDIO 4u
#define GUFO_API_RUN_INVALID_VIDEO 5u
#define GUFO_API_RUN_UNSUPPORTED 6u
#define GUFO_API_RUN_FAILED 7u
#define GUFO_API_RUN_DEVICE_LOST 8u

typedef struct GufoApiFloats {
  const float* data;
  size_t len;
} GufoApiFloats;

/* What a runner returned. Its memory belongs to the inputs of the call, until
   the next call with them. */
typedef struct GufoApiReport {
  uint32_t status;
  /* The runner lost its device, whatever the status says. */
  bool device_lost;
  /* Time blocked behind other requests; negative when not reported. */
  double queue_ms;
  size_t failed_index;
  GufoHttpSliceView message;
  /* An embedding per input, or the scores of all documents as one entry. */
  const GufoApiFloats* values;
  size_t values_len;
  const size_t* token_counts;
  size_t token_counts_len;
} GufoApiReport;

/* The Rust service of an embedding or rerank model, and its runner. */
typedef struct GufoApiModelRunner {
  /* NULL without such a model. */
  const GufoEmbedService* service;
  /* What runs the model; not called while the service is not ready. */
  void* context;
  GufoHttpSliceView backend;
  /* Has room for `expected` inputs; NULL when out of memory. */
  GufoApiInputs* (*inputs_new)(size_t expected);
  void (*inputs_free)(GufoApiInputs* inputs);
  /* 0, or -1 when out of memory. */
  int (*add_input)(GufoApiInputs* inputs);
  /* Appends a part to the last input; its value is `prefix` and `value`. */
  int (*add_part)(GufoApiInputs* inputs, uint32_t kind,
                  GufoHttpSliceView prefix, GufoHttpSliceView value);
  /* One of the two is set. They return 1 with `report`, or -1 with `error`. */
  int (*embed)(void* context, GufoApiInputs* inputs,
               const GufoEmbeddingOptions* options, GufoApiCancel cancel,
               GufoApiReport* report, GufoHttpBytesSink error, void* out);
  /* The first input is the query. */
  int (*rerank)(void* context, GufoApiInputs* inputs,
                GufoHttpSliceView instruction, bool truncate,
                GufoApiCancel cancel, GufoApiReport* report,
                GufoHttpBytesSink error, void* out);
} GufoApiModelRunner;

/* A decision request after parsing, owned by C++. */
typedef struct GufoApiDecision GufoApiDecision;

/* Outcomes of GufoApiDecisionRunner.decide. */
#define GUFO_API_DECIDE_ANSWERED 1
#define GUFO_API_DECIDE_INVALID_REQUEST 2
#define GUFO_API_DECIDE_FAILED 3

/* The Rust service of a decision model, and its runner. */
typedef struct GufoApiDecisionRunner {
  /* NULL without a decision model. */
  const GufoDecisionService* service;
  void* context;
  /* Takes images and audio besides text. */
  bool multimodal;
  /* 1 with `request`, or -1 with `error` when `body` is not JSON. */
  int (*parse)(GufoHttpSliceView body, GufoApiDecision** request,
               GufoHttpBytesSink error, void* out);
  void (*free)(GufoApiDecision* request);
  /* The model it asks for: 1 with `name`, 0 without one, -1 when the name is
     not a string. */
  int (*model)(const GufoApiDecision* request, GufoHttpSliceView* name);
  /* Answers as `model`, or as the runner calls itself when that is empty;
     `reply` receives the response's JSON, or the message of another outcome.
     `milliseconds`, unless NULL, receives how long an answer took, without
     the writing of its JSON. */
  int (*decide)(void* context, const GufoApiDecision* request,
                GufoHttpSliceView model, double* milliseconds,
                GufoHttpBytesSink reply, GufoHttpBytesSink error, void* out);
} GufoApiDecisionRunner;

/* An image request: its images, and what the runner made of them. */
typedef struct GufoApiImage GufoApiImage;

/* RGBA pixels, or one byte per pixel for a mask; they belong to the
   GufoApiImage and stay until it is freed or the next image runs. */
typedef struct GufoApiPixels {
  int32_t width;
  int32_t height;
  uint8_t* data;
  size_t len;
} GufoApiPixels;

typedef struct GufoApiImageLora {
  GufoHttpSliceView name;
  float scale;
} GufoApiImageLora;

/* The values of a request besides its images. */
typedef struct GufoApiImageOptions {
  GufoHttpSliceView prompt;
  GufoHttpSliceView negative_prompt;
  int32_t width;
  int32_t height;
  int32_t steps;
  /* 0 auto, 1 opaque, 2 transparent. */
  uint32_t background;
  double strength;
  bool has_guidance;
  float guidance_scale;
  const GufoApiImageLora* loras;
  size_t loras_len;
} GufoApiImageOptions;

typedef struct GufoApiImageMetrics {
  double prompt_ms;
  double denoise_ms;
  double vae_ms;
  double total_ms;
  double lora_ms;
  size_t resident_weight_bytes;
  int32_t steps;
  bool has_guidance;
  float guidance_scale;
} GufoApiImageMetrics;

/* Why a call of the image runner has no result. */
#define GUFO_API_IMAGE_OK 0u
#define GUFO_API_IMAGE_INVALID 1u
#define GUFO_API_IMAGE_NO_GPU_MEMORY 2u
#define GUFO_API_IMAGE_FAILED 3u
/* Inline text that is not base64; only from `load`. */
#define GUFO_API_IMAGE_NOT_BASE64 4u
/* The device is lost, whatever the runner said; only from `run`. */
#define GUFO_API_IMAGE_DEVICE_LOST 5u
/* An exception without a message. */
#define GUFO_API_IMAGE_UNKNOWN 6u

/* An adapter of the image service, for the list of adapters. */
typedef struct GufoApiImageAdapter {
  GufoHttpSliceView name;
  GufoHttpSliceView format;
  size_t targets;
  int32_t min_rank;
  int32_t max_rank;
  /* NULL when the adapter is not in the set. */
  const float* default_scale;
  const float* active_scale;
} GufoApiImageAdapter;

typedef void (*GufoApiImageAdapterFn)(void* out,
                                      const GufoApiImageAdapter* adapter);

typedef enum GufoApiImageSource {
  GUFO_API_IMAGE_UPLOAD = 0, /* raw form bytes; appended to the images */
  GUFO_API_IMAGE_INLINE = 1, /* base64 or data URL text; the start image */
  /* The mask of an edit (raw form bytes; transparent repaints) or of img2img
     (base64 or data URL text; white repaints). */
  GUFO_API_IMAGE_MASK_UPLOAD = 2,
  GUFO_API_IMAGE_MASK_INLINE = 3,
} GufoApiImageSource;

/* The Rust image service and its runner. The calls return a
   GUFO_API_IMAGE_* value and pass the message of a failure to `error`. */
typedef struct GufoApiImageRunner {
  /* NULL without an image model. */
  const GufoImageService* service;
  void* context;
  /* The steps of a request that names none; 0 leaves them to the model. */
  int32_t steps_default;
  /* NULL when out of memory. */
  GufoApiImage* (*image_new)(void);
  void (*image_free)(GufoApiImage* image);
  /* Decodes an image of a GufoApiImageSource kind and keeps it. */
  uint32_t (*load)(GufoApiImage* image, int32_t source, GufoHttpSliceView bytes,
                   GufoApiPixels* pixels, GufoHttpBytesSink error, void* out);
  /* Makes the first upload the start image. False without an upload. */
  bool (*start_from_upload)(GufoApiImage* image);
  uint32_t (*set)(GufoApiImage* image, const GufoApiImageOptions* options,
                  GufoHttpBytesSink error, void* out);
  /* The provider's own check. */
  uint32_t (*validate)(void* context, const GufoApiImage* image,
                       GufoHttpBytesSink error, void* out);
  /* One image. A `prompt` that is not empty replaces the request's. */
  uint32_t (*run)(void* context, GufoApiImage* image, uint64_t seed,
                  GufoHttpSliceView prompt, GufoApiCancel cancel,
                  GufoApiPixels* pixels, GufoApiImageMetrics* metrics,
                  GufoHttpBytesSink error, void* out);
  /* Whether the device is lost. No later request may reach the runner then. */
  bool (*lost)(void* context);
  /* The registered adapters in their order. Returns 1, or -1 with `error`. */
  int (*adapters)(void* context, GufoApiImageAdapterFn adapter,
                  GufoHttpBytesSink error, void* out);
} GufoApiImageRunner;

typedef enum GufoApiMediaCapability {
  GUFO_API_AUDIO_GENERATION = 0,
  GUFO_API_FRAME_POSTPROCESS = 1,
  GUFO_API_OBJECT_GENERATION = 2,
} GufoApiMediaCapability;

typedef enum GufoApiMediaSupport {
  GUFO_API_MEDIA_UNSUPPORTED = 0,
  GUFO_API_MEDIA_OPTIONAL = 1,
  GUFO_API_MEDIA_REQUIRED = 2,
} GufoApiMediaSupport;

typedef enum GufoApiOptionType {
  GUFO_API_OPTION_BOOLEAN = 0,
  GUFO_API_OPTION_INTEGER = 1,
  GUFO_API_OPTION_NUMBER = 2,
  GUFO_API_OPTION_STRING = 3,
} GufoApiOptionType;

/* An option the model declares, or, with its value, one a request sets. */
typedef struct GufoApiMediaOption {
  GufoHttpSliceView name;
  uint32_t kind; /* GufoApiOptionType */
  bool boolean;
  int64_t integer;
  double number;
  GufoHttpSliceView text;
} GufoApiMediaOption;

/* What the model accepts; members of other capabilities are zero. */
typedef struct GufoApiMediaFacts {
  GufoHttpSliceView model;
  uint32_t prompt; /* GufoApiMediaSupport, as the next three */
  uint32_t image;
  uint32_t video;
  uint32_t reference_audio;
  bool seed;
  bool steps;
  bool guidance;
  bool interpolate;
  /* The score formats of an audio model, the formats of an object model. */
  const GufoHttpSliceView* formats;
  size_t formats_len;
  const int32_t* factors;
  size_t factors_len;
  int32_t max_width; /* 0 without a limit */
  int32_t max_height;
  const GufoApiMediaOption* options;
  size_t options_len;
} GufoApiMediaFacts;

/* A decoded input. */
typedef struct GufoApiMediaImage GufoApiMediaImage;
typedef struct GufoApiMediaAudio GufoApiMediaAudio;

/* The input video: the bytes of an upload, or the content of a job. Neither
   when both are empty. */
typedef struct GufoApiMediaVideo {
  GufoHttpSliceView bytes;
  GufoHttpSliceView job;
} GufoApiMediaVideo;

/* What every job is created with. */
typedef struct GufoApiMediaJobRequest {
  /* 24 hex digits, or empty for random ones. */
  GufoHttpSliceView suffix;
  /* Stops after the model's checks, without a job. */
  bool check_only;
  GufoApiMediaVideo video;
  const GufoApiMediaOption* options;
  size_t options_len;
} GufoApiMediaJobRequest;

/* A pointer is null for a field the request does not have. Images and audio
   are moved out of. */
typedef struct GufoApiAudioJob {
  bool music; /* else sound effects */
  GufoHttpSliceView prompt;
  GufoHttpSliceView negative_prompt;
  GufoHttpSliceView lyrics;
  const GufoHttpSliceView* language;
  const double* bpm;
  const GufoHttpSliceView* key;
  const int32_t* beats_per_bar;
  const double* duration;
  GufoHttpSliceView score;
  GufoHttpSliceView score_format;
  bool plan_only;
  const float* guidance;
  const int32_t* steps;
  const uint64_t* seed;
  GufoHttpSliceView response_format;
  GufoApiMediaImage* image;
  GufoApiMediaAudio* reference_audio;
} GufoApiAudioJob;

typedef struct GufoApiObjectJob {
  GufoHttpSliceView prompt;
  GufoApiMediaImage* image;
  const uint64_t* seed;
  const int32_t* steps;
  const float* guidance;
  GufoHttpSliceView format;
} GufoApiObjectJob;

typedef void (*GufoApiMediaFactsFn)(void* out, const GufoApiMediaFacts* facts);
/* Why a request has no result: its status, the offending field or nothing,
   the message and the code. */
typedef void (*GufoApiMediaRefuseFn)(void* out, int status,
                                     GufoHttpSliceView param,
                                     GufoHttpSliceView message,
                                     GufoHttpSliceView code);
/* A job that was queued. `metadata` is a JSON object. */
typedef void (*GufoApiMediaCreatedFn)(void* out, GufoHttpSliceView id,
                                      int64_t created_at,
                                      GufoHttpSliceView metadata);
typedef void (*GufoApiMediaPngFn)(void* out, int32_t width, int32_t height,
                                  GufoHttpSliceView png);

/* The media model. A call that takes `refuse` passes either its result or a
   refusal. */
typedef struct GufoApiMediaRunner {
  /* NULL without a media model. */
  void* context;
  /* NULL when the store could not start. */
  const GufoMediaJobs* jobs;
  uint32_t capability; /* GufoApiMediaCapability */
  void (*facts)(void* context, GufoApiMediaFactsFn facts,
                GufoApiMediaRefuseFn refuse, void* out);
  bool (*serves)(void* context, GufoHttpSliceView model);
  /* Null after a refusal, whose message is the decoder's. */
  GufoApiMediaImage* (*decode_image)(GufoHttpSliceView bytes, int32_t* width,
                                     int32_t* height,
                                     GufoApiMediaRefuseFn refuse, void* out);
  void (*image_free)(GufoApiMediaImage* image);
  GufoApiMediaAudio* (*decode_audio)(GufoHttpSliceView bytes,
                                     GufoApiMediaRefuseFn refuse, void* out);
  void (*audio_free)(GufoApiMediaAudio* audio);
  void (*create_audio)(void* context, const GufoApiMediaJobRequest* request,
                       const GufoApiAudioJob* job,
                       GufoApiMediaCreatedFn created,
                       GufoApiMediaRefuseFn refuse, void* out);
  void (*create_upscale)(void* context, const GufoApiMediaJobRequest* request,
                         int32_t factor, GufoApiMediaCreatedFn created,
                         GufoApiMediaRefuseFn refuse, void* out);
  /* Either `fps` or `multiplier` is not null. */
  void (*create_interpolate)(void* context,
                             const GufoApiMediaJobRequest* request,
                             const double* fps, const double* multiplier,
                             GufoApiMediaCreatedFn created,
                             GufoApiMediaRefuseFn refuse, void* out);
  void (*create_object)(void* context, const GufoApiMediaJobRequest* request,
                        const GufoApiObjectJob* job,
                        GufoApiMediaCreatedFn created,
                        GufoApiMediaRefuseFn refuse, void* out);
  void (*upscale)(void* context, const GufoApiMediaImage* image, int32_t factor,
                  const GufoApiMediaOption* options, size_t options_len,
                  GufoApiCancel cancel, GufoApiMediaPngFn png,
                  GufoApiMediaRefuseFn refuse, void* out);
} GufoApiMediaRunner;

/* The parameters of a preset, valid for the call. */
typedef void (*GufoApiVideoParametersFn)(void* out,
                                         const GufoVideoParameters* parameters);

/* The video model. The calls that take `message` return 1 with their result,
   0 after passing the provider's reason to refuse the request to `message`,
   and -1 after passing the message of an exception to it. */
typedef struct GufoApiVideoRunner {
  /* NULL without a video service that started: the routes then answer 503. */
  void* context;
  const GufoVideoJobs* jobs;
  /* Whether `model` is a name of this server or one of its aliases. */
  bool (*serves)(void* context, GufoHttpSliceView model);
  int (*preset)(GufoHttpSliceView name, GufoApiVideoParametersFn parameters,
                GufoHttpBytesSink message, void* out);
  int (*duration_frames)(GufoHttpSliceView seconds, int32_t* frames,
                         GufoHttpBytesSink message, void* out);
  int (*validate)(const GufoVideoParameters* parameters,
                  GufoHttpBytesSink message, void* out);
  /* Passes the bytes of an image data URL to `bytes`. Returns 1, 0 when it
     cannot be read, or -1 after passing a message to `error`. */
  int (*read_image_url)(GufoHttpSliceView url, GufoHttpBytesSink bytes,
                        GufoHttpBytesSink error, void* out);
  bool (*is_image)(GufoHttpSliceView bytes);
  /* What the model needs to run a job, for the job store,
     which owns it. NULL after passing a message to `error`. */
  void* (*payload)(GufoHttpSliceView prompt,
                   const GufoVideoParameters* parameters, uint64_t seed,
                   GufoHttpBytesSink error, void* out);
} GufoApiVideoRunner;

/* Transcription, without a service unless the server hears. */
typedef struct GufoApiTranscriptionRunner {
  const GufoAudioService* service;
  GufoTranscriptionRunner runner;
} GufoApiTranscriptionRunner;

/* Speech, without a service unless the server speaks. */
typedef struct GufoApiSpeechRunner {
  const GufoAudioService* service;
  GufoSpeechRunner runner;
} GufoApiSpeechRunner;

/* How a call of the text model ended. */
#define GUFO_API_END_OK 0u
/* The model cannot do this. */
#define GUFO_API_END_MISSING 1u
/* The body asks for a stream, which this call does not have. */
#define GUFO_API_END_STREAMS 2u
/* `chat`: `text` is the reply's body. `check_sampling`: the message. */
#define GUFO_API_END_REJECTED 3u
/* The model says that the prompt is too long, or invalid. */
#define GUFO_API_END_TOO_LONG 4u
#define GUFO_API_END_INVALID 5u
/* The scheduler refused or stopped the request. */
#define GUFO_API_END_GENERATION 6u
/* Another exception, and one without a message. */
#define GUFO_API_END_THREW 7u
#define GUFO_API_END_UNKNOWN 8u

/* Valid during the callback that gets it. */
typedef struct GufoApiTextEnded {
  uint32_t end;
  /* The result, the reply or the message. */
  GufoHttpSliceView text;
  /* REJECTED and GENERATION: the HTTP status and the error's code. */
  int status;
  GufoHttpSliceView code;
  /* GENERATION. */
  bool retryable;
  bool has_required_bytes;
  bool has_remaining_bytes;
  uint64_t required_bytes;
  uint64_t remaining_bytes;
  /* Counted tokens, or the text's. */
  uint64_t count;
  const uint32_t* tokens;
} GufoApiTextEnded;

typedef void (*GufoApiTextEndedFn)(void* out, const GufoApiTextEnded* ended);

typedef struct GufoApiLora {
  uint32_t id;
  float scale;
} GufoApiLora;

typedef struct GufoApiLoraListing {
  uint64_t id;
  GufoHttpSliceView path;
  float scale;
  GufoHttpSliceView task_name;
  GufoHttpSliceView prompt_prefix;
  /* How a steering vector acts; empty for a LoRA adapter. */
  GufoHttpSliceView steering;
} GufoApiLoraListing;

typedef void (*GufoApiLoraFn)(void* out, const GufoApiLoraListing* adapter);

/* A raw prompt to complete. */
typedef struct GufoApiCompletion {
  GufoHttpSliceView prompt;
  /* 0: the server's default. */
  uint32_t max_tokens;
  const GufoChatSampling* sampling;
  const GufoHttpSliceView* stops;
  size_t stops_len;
  const GufoApiLora* lora;
  size_t lora_len;
  bool cache_prompt;
  bool cache_persist;
  bool cache_capture;
  /* Only `start_completion` reads the rest. */
  bool stream;
  bool return_progress;
  bool ignore_eos;
  bool has_logprobs;
  uint32_t top_logprobs;
} GufoApiCompletion;

typedef struct GufoApiCompleted {
  GufoHttpSliceView text;
  /* The output limit ended the text, or `stop_sequence` did. */
  bool limited;
  bool matched;
  bool cancelled;
  GufoHttpSliceView stop_sequence;
  uint64_t prompt_tokens;
  uint64_t cached_prompt_tokens;
  uint64_t completion_tokens;
  double ttft_ms;
  double mean_inter_token_ms;
  double max_inter_token_ms;
  /* JSON objects. */
  GufoHttpSliceView timings;
  GufoHttpSliceView usage;
  GufoHttpSliceView log_details;
} GufoApiCompleted;

typedef void (*GufoApiCompletedFn)(void* out,
                                   const GufoApiCompleted* completed);

/* Whose request it is, in the scheduler and in its trace. */
typedef struct GufoApiCaller {
  GufoHttpSliceView request_id;
  GufoHttpSliceView client;
} GufoApiCaller;

/* What to do with the prompt of a chat body. */
#define GUFO_API_CHAT_COUNT 0u
#define GUFO_API_CHAT_COUNT_RESPONSES 1u
#define GUFO_API_CHAT_COUNT_MESSAGES 2u
#define GUFO_API_CHAT_RENDER 3u

/* A request that the text model has admitted, with its result. */
typedef struct GufoApiGeneration GufoApiGeneration;

/* The API whose chat bodies `start_chat` reads. */
#define GUFO_API_BODY_CHAT 0u
#define GUFO_API_BODY_RESPONSES 1u
#define GUFO_API_BODY_MESSAGES 2u

typedef struct GufoApiToolNamespace {
  GufoHttpSliceView tool;
  GufoHttpSliceView name;
} GufoApiToolNamespace;

/* What the reply needs to know of a started request. Its views and `parse`
 * stay valid until the generation is released. */
typedef struct GufoApiStarted {
  /* Belongs to the caller, who gives it back to `release`. */
  GufoApiGeneration* generation;
  GufoHttpSliceView model;
  bool stream;
  bool include_usage;
  bool return_progress;
  bool cache_persist;
  bool parallel_tool_calls;
  bool has_logprobs;
  uint32_t top_logprobs;
  /* GUFO_GENERATION_TOOL_CHOICE_* */
  uint32_t tool_choice;
  GufoHttpSliceView forced_tool;
  /* The declared tools as JSON. */
  const GufoHttpSliceView* tools;
  size_t tools_len;
  const GufoApiToolNamespace* namespaces;
  size_t namespaces_len;
  /* How the model writes reasoning and tool calls. NULL for a completion. */
  const GufoGenerationConfig* parse;
} GufoApiStarted;

typedef struct GufoApiLogprob {
  GufoHttpSliceView token;
  double logprob;
} GufoApiLogprob;

/* The chosen token first, then the alternatives. */
typedef struct GufoApiTokenLogprobs {
  const GufoApiLogprob* entries;
  size_t len;
} GufoApiTokenLogprobs;

/* What `run` reports while the model writes. False cancels the request. */
typedef struct GufoApiGenerationEvents {
  void* call;
  /* At most once, before the others: the request runs, or waits for long. */
  bool (*start)(void* call);
  /* `logprobs` is NULL without them. */
  bool (*piece)(void* call, GufoHttpSliceView text,
                const GufoApiTokenLogprobs* logprobs);
  /* NULL when nobody asked for progress. */
  bool (*progress)(void* call, size_t total, size_t cached, size_t processed,
                   int64_t time_ms);
} GufoApiGenerationEvents;

/* Valid until the generation is released. */
typedef struct GufoApiGenerated {
  GufoHttpSliceView text;
  GufoHttpSliceView stop_sequence;
  GufoChatFinishReason finish_reason;
  bool cancelled;
  const GufoApiTokenLogprobs* logprobs;
  size_t logprobs_len;
  const GufoChatMetrics* metrics;
  GufoHttpSliceView log_details;
  /* A completion's token counts as JSON. */
  GufoHttpSliceView usage;
} GufoApiGenerated;

/* The text model. Each call with an `ended` calls it once, except `complete`,
 * which calls `completed` instead when it ends OK. */
typedef struct GufoApiTextRunner {
  /* NULL without a text model: the routes then do not exist. */
  void* context;
  size_t lora_count;
  int (*serves_model)(void* context, GufoHttpSliceView name);
  /* Checks the options together with the server's defaults. */
  void (*check_sampling)(void* context, const GufoChatSampling* options,
                         GufoApiTextEndedFn ended, void* out);
  void (*complete)(void* context, const GufoApiCaller* caller,
                   const GufoApiCompletion* request, GufoApiCancel cancel,
                   GufoApiCompletedFn completed, GufoApiTextEndedFn ended,
                   void* out);
  void (*tokenize)(void* context, const GufoApiCaller* caller,
                   GufoHttpSliceView text, GufoApiTextEndedFn ended, void* out);
  void (*chat)(void* context, const GufoApiCaller* caller, uint32_t use,
               GufoHttpSliceView body, GufoApiTextEndedFn ended, void* out);
  void (*list_lora)(void* context, GufoApiLoraFn adapter,
                    GufoApiTextEndedFn ended, void* out);
  void (*replace_lora)(void* context, const GufoApiLora* lora, size_t len,
                       GufoApiTextEndedFn ended, void* out);
  /* Reads a chat body and admits its request. Fills `started` when it ends
   * OK. */
  void (*start_chat)(void* context, const GufoApiCaller* caller, uint32_t api,
                     GufoHttpSliceView body, GufoApiCancel cancel,
                     GufoApiStarted* started, GufoApiTextEndedFn ended,
                     void* out);
  /* Admits a completion. `started` as for `start_chat`; `model` is the
   * server's own. */
  void (*start_completion)(void* context, const GufoApiCaller* caller,
                           const GufoApiCompletion* request,
                           GufoApiCancel cancel, GufoApiStarted* started,
                           GufoApiTextEndedFn ended, void* out);
  /* Runs the request to its end, on one thread at a time. Without `events`
   * only the result counts. Fills `generated` when it ends OK. */
  void (*run)(GufoApiGeneration* generation,
              const GufoApiGenerationEvents* events,
              GufoApiGenerated* generated, GufoApiTextEndedFn ended, void* out);
  /* Adds the result of `run` to the server's metrics. */
  void (*record)(const GufoApiGeneration* generation);
  /* Says why a callback of `parse` stopped the parser. */
  void (*parse_failure)(GufoApiGeneration* generation, GufoApiTextEndedFn ended,
                        void* out);
  void (*cancel)(GufoApiGeneration* generation);
  void (*release)(GufoApiGeneration* generation);
} GufoApiTextRunner;

/* The kinds of a change in the prompt cache. */
#define GUFO_API_CACHE_STORED 0u
#define GUFO_API_CACHE_REMOVED 1u
#define GUFO_API_CACHE_CLEARED 2u

/* A checkpoint of the cache listing or of an event, valid for the call. An ID
   has 16 bytes and a partition 32. A cleared cache has only the sequence and
   the reason. */
typedef struct GufoApiCacheEntry {
  uint64_t sequence;
  uint32_t kind;
  const uint8_t* id;
  const uint8_t* parent;   /* NULL without one. */
  const uint8_t* children; /* The IDs one after the other. */
  size_t child_count;
  uint64_t depth_tokens;
  uint64_t bytes;
  GufoHttpSliceView tier;
  GufoHttpSliceView purpose;
  GufoHttpSliceView reason;
  const uint8_t* partition;
  int64_t last_used_at;
} GufoApiCacheEntry;

typedef void (*GufoApiCacheEntryFn)(void* out, const GufoApiCacheEntry* entry);

/* The event log of the prompt cache (--cache-events). `list` and `since`
   return 1, or -1 after passing the message of an exception to `error`. */
typedef struct GufoApiCacheEvents {
  /* NULL without the option: the routes then do not exist. */
  void* log;
  GufoHttpSliceView instance;
  /* A stream would leave no connection for anything else. */
  bool only_connection;
  int (*list)(void* log, uint64_t* sequence, GufoApiCacheEntryFn entry,
              GufoHttpBytesSink error, void* out);
  /* NULL when every place is taken. */
  void* (*subscribe)(void* log);
  void (*unsubscribe)(void* slot);
  uint64_t (*sequence)(void* log);
  /* The events after `after`, at most `limit`; `sequence` receives where the
     next batch starts, and `lagged` whether events were lost before it. */
  int (*since)(void* log, uint64_t after, size_t limit, uint64_t* sequence,
               bool* lagged, GufoApiCacheEntryFn entry, GufoHttpBytesSink error,
               void* out);
  /* False once the log or the server ends. */
  bool (*open)(void* log);
  /* Returns after an event later than `after`, or after the time. */
  void (*wait)(void* log, uint64_t after, uint32_t milliseconds);
} GufoApiCacheEvents;

/* The models behind the sockets of /v1/realtime. */
typedef struct GufoApiSocketModels {
  /* NULL without a transcription service. */
  void* context;
  /* A client that names no intent gets a spoken conversation. */
  bool converses;
  /* Open the model of one socket and write its callbacks, which are valid
     until `close`. NULL when memory is refused. */
  void* (*open_transcriber)(void* context, const struct GufoWsSession* session,
                            GufoHttpSliceView id,
                            GufoAudioTranscriber* transcriber);
  void* (*open_conversation)(void* context, GufoHttpSliceView id,
                             GufoAudioConversation* conversation);
  /* Frees the model. 1, or what one of its callbacks raised: -1 after passing
     the message to `error`, and -2 for an exception without one. */
  int (*close)(void* model, GufoHttpBytesSink error, void* out);
} GufoApiSocketModels;

typedef struct GufoApiHost {
  void* context;
  /* What a lost device answers. */
  GufoHttpSliceView device_lost_message;
  /* Whether the device is lost, which `lost` says of the models with a Rust
     service here; the first call that finds it so runs the shutdown hook.
     Called from the listener too, so it must not wait. */
  int (*device_lost)(void* context, bool lost);
  /* Must not wait. */
  void (*jobs)(void* context, GufoApiJobs* jobs);
  /* These three leave out the embedding, rerank and decision models, whose
     services tell the routes. `ready` is whether a model can serve; `model`
     receives its ID. */
  int (*ready)(void* context, GufoHttpBytesSink model, GufoHttpBytesSink error,
               void* out);
  int (*models)(void* context, GufoApiModelFn model, GufoHttpBytesSink error,
                void* out);
  /* NULL without a text model: the routes then do not exist. */
  int (*props)(void* context, GufoApiPropsFn props, GufoHttpBytesSink error,
               void* out);
  int (*slots)(void* context, GufoApiSlotFn slot, GufoHttpBytesSink error,
               void* out);
  /* Renders the Prometheus text. NULL without metrics. */
  int (*metrics)(void* context, GufoHttpBytesSink text, GufoHttpBytesSink error,
                 void* out);
  GufoApiModelRunner embeddings;
  GufoApiModelRunner rerank;
  GufoEmbeddingOptions embedding_defaults;
  GufoApiDecisionRunner decisions;
  GufoApiImageRunner images;
  GufoApiMediaRunner media;
  GufoApiVideoRunner video;
  GufoApiSpeechRunner speech;
  GufoApiTranscriptionRunner transcription;
  GufoApiTextRunner text;
  /* Whether requests are recorded, and their two records. */
  int (*trace_enabled)(void* context);
  void (*trace_request)(void* context, GufoHttpSliceView id,
                        GufoHttpSliceView method, GufoHttpSliceView path,
                        GufoHttpSliceView body);
  void (*trace_response)(void* context, GufoHttpSliceView id, int status,
                         GufoHttpSliceView outcome, bool stream,
                         GufoHttpSliceView body);
  int (*log_enabled)(void* context, uint32_t level);
  void (*log)(void* context, uint32_t level, GufoHttpSliceView component,
              GufoHttpSliceView message);
  void (*log_request)(void* context, const GufoApiRequestLog* request);
  GufoApiCacheEvents cache_events;
  /* Whether the speech model holds conversations, for which /voice is. */
  bool voice_page;
  GufoApiSocketModels sockets;
} GufoApiHost;

/* Binds and listens; gufo_http_server_* run, stop and free the server, and
   `host` must outlive it. Returns NULL on failure and passes a message to
   error_sink. */
GufoHttpServer* gufo_api_server_start(const GufoHttpServerConfig* config,
                                      const GufoApiHost* host,
                                      GufoHttpBytesSink error_sink,
                                      void* error_context);

/* The answer of a route, before the headers every reply carries. `headers`
   lists names and values by turns. */
typedef struct GufoApiAnswer {
  int status;
  const GufoHttpSliceView* headers;
  size_t headers_len;
  GufoHttpSliceView body;
  GufoHttpSliceView log_details;
  /* The body is a stream, with how it ended once it ran. */
  bool streams;
  GufoHttpSliceView stream_error;
  bool stream_error_sent;
} GufoApiAnswer;

typedef void (*GufoApiAnswerFn)(void* out, const GufoApiAnswer* answer);

/* Answers a request without a connection, for tests; Gufo itself does not
   call it. `id` is the request ID in the log; `headers` lists names and values
   by turns. `write` gets the pieces of a stream; without it, the stream does
   not run. Returns 0 when no Rust route takes the path. */
int gufo_api_answer(const GufoApiHost* host, GufoHttpSliceView id,
                    GufoHttpSliceView method, GufoHttpSliceView path,
                    const GufoHttpSliceView* headers, size_t headers_len,
                    GufoHttpSliceView body, GufoHttpSliceView client,
                    GufoApiCancel cancel, GufoApiAnswerFn answer,
                    bool (*write)(void* out, GufoHttpSliceView piece),
                    GufoHttpBytesSink error, void* out);

#ifdef __cplusplus
}
#endif

#endif  // GUFO_API_H_
