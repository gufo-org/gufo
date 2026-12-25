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

#ifdef __cplusplus
extern "C" {
#endif

/* The HTTP routes. They answer from the Rust services and the data that the
   callbacks below pass. All callbacks may run on several threads at once and
   must not unwind.

   A callback that returns int and takes `error` gives 1 after passing its
   data, 0 when there is none, and -1 after passing a message to `error`,
   which the client receives with status 500. Bytes are valid for the call. */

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
  /* NULL without an image model. */
  const GufoImageService* images;
  const GufoMediaService* media;
  const GufoVideoJobs* video;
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

/* What a server needs of its process. The callbacks are valid until the
   process ends, on any thread. */
typedef struct GufoServerProcess {
  /* Starts and stops the handling of shutdown signals; a start forgets an
     earlier signal. NULL leaves signals to someone else. */
  void (*handle_signals)(bool on);
  /* The signal that came, or 0. */
  int (*signal)(void);
  /* Shuts the process down as a SIGTERM from outside does. */
  void (*raise_signal)(void);
  /* The server stopped taking requests after a signal. */
  void (*signal_handled)(void);
  int64_t (*monotonic_us)(void);
  void (*log)(uint32_t level, GufoHttpSliceView component,
              GufoHttpSliceView text);
} GufoServerProcess;

/* A loaded model and the routes that serve it. */
typedef struct GufoServedModel {
  GufoApiHost routes;
  GufoHttpServerConfig config;
  GufoServerProcess process;
  void* context;
  /* Whether the model knows of a lost device that no request reported. */
  bool (*device_lost)(void* context);
  /* The last request ended after a normal shutdown. Not called when the
     listener did not start, the server failed or the device was lost. */
  void (*stopped)(void* context);
} GufoServedModel;

/* Serves until a signal ended the last request, and returns the exit status: 0,
   or 1 when the HTTP server failed. After a lost device it ends the process
   with status 75 instead. */
int gufo_api_serve(const GufoServedModel* served);

/* The model of the running server lost its device: the server shuts down once
   no request is being answered, after a second at the latest, and the process
   ends with status 75 after ten seconds at the latest. */
void gufo_api_device_lost(const GufoServerProcess* process);

/* What `gufo_api_serve` does between the start of the listener and the end of
   its last request. */
void gufo_api_server_run(const GufoHttpServer* server,
                         const GufoHttpServerConfig* config,
                         const GufoServerProcess* process);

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
