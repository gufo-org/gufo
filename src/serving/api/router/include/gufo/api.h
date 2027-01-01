#ifndef GUFO_API_H_
#define GUFO_API_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gufo/audio.h"
#include "gufo/decision.h"
#include "gufo/embed.h"
#include "gufo/embedding_request.h"
#include "gufo/http_server.h"
#include "gufo/image_service.h"
#include "gufo/media_service.h"
#include "gufo/text_model.h"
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
#define GUFO_API_DECIDE_INPUT_TOO_LONG 4
#define GUFO_API_DECIDE_CANCELLED 5

/* Gets the outcome and the text of request `index` of a batch, once. */
typedef void (*GufoApiDecisionSink)(void* answered, size_t index, int outcome,
                                    const uint8_t* text, size_t len);

/* The Rust service of a decision model, and its runner. */
typedef struct GufoApiDecisionRunner {
  /* NULL without a decision model. */
  const GufoDecisionService* service;
  void* context;
  /* What it takes besides text. */
  bool images;
  bool audio;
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
                GufoHttpSliceView model, GufoApiCancel cancel,
                double* milliseconds, GufoHttpBytesSink reply,
                GufoHttpBytesSink error, void* out);
  /* The most requests `decide_batch` takes. With 1 or less every request goes
     through `decide`, one at a time. */
  size_t max_batch;
  /* Answers the oldest of `count` requests, each with an outcome and a text as
     from `decide`, and returns how many it took. A request may be freed as
     soon as it has its answer. */
  size_t (*decide_batch)(void* context, const GufoApiDecision* const* requests,
                         size_t count, GufoHttpSliceView model,
                         GufoApiDecisionSink answer, void* answered);
} GufoApiDecisionRunner;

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

typedef struct GufoApiHost {
  void* context;
  /* What a lost device answers. */
  GufoHttpSliceView device_lost_message;
  /* Whether the device is lost, which `lost` says of the models with a Rust
     service here; the first call that finds it so runs the shutdown hook.
     Called from the listener too, so it must not wait. */
  int (*device_lost)(void* context, bool lost);
  /* These two leave out the models whose Rust services tell the routes: text,
     embedding, rerank and decision models.
     `ready` is whether a model can serve; `model` receives its ID. */
  int (*ready)(void* context, GufoHttpBytesSink model, GufoHttpBytesSink error,
               void* out);
  int (*models)(void* context, GufoApiModelFn model, GufoHttpBytesSink error,
                void* out);
  /* Renders the Prometheus text of a server without a text model, which has
     its own. NULL without metrics. */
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
  /* NULL without a model that speaks, or that hears. */
  const GufoAudioService* speech;
  const GufoAudioService* transcription;
  /* NULL without a text model: its routes then do not exist. */
  const GufoTextBackend* text;
  /* The encoded bytes that all images of one chat body may read. */
  size_t image_budget_bytes;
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
