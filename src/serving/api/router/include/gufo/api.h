#ifndef GUFO_API_H_
#define GUFO_API_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gufo/http_server.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The HTTP routes. Routes ported to Rust answer from the data the callbacks
   below pass; every other request goes to GufoApiHost.handle. All callbacks
   may run on several threads at once and must not unwind.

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

typedef struct GufoApiHost {
  void* context;
  /* What a lost device answers. */
  GufoHttpSliceView device_lost_message;
  /* Answers a request that no Rust route takes, on a blocking thread. */
  GufoHttpHandlerFn handle;
  /* Whether the device is lost; the first call that finds it so runs the
     shutdown hook. Called from the listener too, so it must not wait. */
  int (*device_lost)(void* context);
  /* Must not wait. */
  void (*jobs)(void* context, GufoApiJobs* jobs);
  /* Whether a model can serve; `model` receives its ID. */
  int (*ready)(void* context, GufoHttpBytesSink model, GufoHttpBytesSink error,
               void* out);
  int (*models)(void* context, GufoApiModelFn model, GufoHttpBytesSink error,
                void* out);
  /* NULL without a text model: the routes then do not exist. */
  int (*props)(void* context, GufoApiPropsFn props, GufoHttpBytesSink error,
               void* out);
  int (*slots)(void* context, GufoApiSlotFn slot, GufoHttpBytesSink error,
               void* out);
  /* Renders the Prometheus text. NULL without metrics: no route then. */
  int (*metrics)(void* context, GufoHttpBytesSink text, GufoHttpBytesSink error,
                 void* out);
  int (*log_enabled)(void* context, uint32_t level);
  void (*log)(void* context, uint32_t level, GufoHttpSliceView component,
              GufoHttpSliceView message);
  void (*log_request)(void* context, const GufoApiRequestLog* request);
} GufoApiHost;

/* Binds and listens; gufo_http_server_* run, stop and free the server, and
   `host` must outlive it. Returns NULL on failure and passes a message to
   error_sink. */
GufoHttpServer* gufo_api_server_start(const GufoHttpServerConfig* config,
                                      const GufoApiHost* host,
                                      GufoHttpBytesSink error_sink,
                                      void* error_context);

#ifdef __cplusplus
}
#endif

#endif  // GUFO_API_H_
