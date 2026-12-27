#ifndef GUFO_TEXT_MODEL_H
#define GUFO_TEXT_MODEL_H

#include <gufo/chat_request.h>
#include <gufo/generation_parse.h>
#include <gufo/model_record.h>
#include <gufo/text_scheduler.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* What the Rust text requests (src/serving/text/backend) need of a loaded text
 * model, which is C++: its facts, the prompts it renders and the lanes its
 * sessions run. A lane's work units are the callbacks of
 * gufo/text_scheduler.h.
 *
 * The callbacks are safe for concurrent calls from any thread, unless noted.
 * One that returns bool returns false after it called `failed` once. */

#ifdef __cplusplus
extern "C" {
#endif

typedef GufoSchedulerBytes GufoTextModelBytes;

/* Why a call failed. */
typedef enum GufoTextModelFailureKind {
  /* The model cannot do this. */
  GUFO_TEXT_MODEL_MISSING = 1,
  /* The request is refused: `message` is the reply's body, or the message
   * about a sampling option. */
  GUFO_TEXT_MODEL_REJECTED = 2,
  /* The prompt is too long, or invalid. */
  GUFO_TEXT_MODEL_TOO_LONG = 3,
  GUFO_TEXT_MODEL_INVALID = 4,
  /* The scheduler's own errors. */
  GUFO_TEXT_MODEL_GENERATION = 5,
  /* Another exception, and one without a message. */
  GUFO_TEXT_MODEL_THREW = 6,
  GUFO_TEXT_MODEL_UNKNOWN = 7,
} GufoTextModelFailureKind;

/* gufo::server::TextGenerationErrorCode. */
typedef enum GufoTextModelError {
  GUFO_TEXT_MODEL_QUEUE_FULL = 0,
  GUFO_TEXT_MODEL_CLIENT_QUEUE_FULL = 1,
  GUFO_TEXT_MODEL_DEADLINE_EXCEEDED = 2,
  GUFO_TEXT_MODEL_OUTPUT_LIMIT = 3,
  GUFO_TEXT_MODEL_OUTPUT_BACKPRESSURE = 4,
  GUFO_TEXT_MODEL_SCHEDULER_STOPPING = 5,
  GUFO_TEXT_MODEL_TOOL_CHOICE_UNSATISFIED = 6,
  GUFO_TEXT_MODEL_INSUFFICIENT_MEMORY = 7,
  GUFO_TEXT_MODEL_DEVICE_LOST = 8,
  GUFO_TEXT_MODEL_INSUFFICIENT_MEMORY_PERMANENT = 9,
  GUFO_TEXT_MODEL_MEMORY_PRESSURE = 10,
} GufoTextModelError;

/* Valid during the callback that gets it. */
typedef struct GufoTextModelFailure {
  GufoTextModelFailureKind kind;
  GufoTextModelBytes message;
  /* REJECTED: the HTTP status and the error's code. */
  int32_t status;
  GufoTextModelBytes code;
  /* GENERATION. */
  GufoTextModelError error;
  bool has_required_bytes;
  bool has_remaining_bytes;
  uint64_t required_bytes;
  uint64_t remaining_bytes;
  /* TOO_LONG, when the model knows them. */
  bool has_sizes;
  uint64_t prompt_tokens;
  uint64_t max_prompt_tokens;
} GufoTextModelFailure;

/* Receives what a call gives: at most one of the results, or the failure. */
typedef struct GufoTextModelOut {
  void* out;
  void (*failed)(void* out, const GufoTextModelFailure* failure);
  void (*text)(void* out, GufoTextModelBytes text);
  void (*tokens)(void* out, const uint32_t* tokens, size_t count);
} GufoTextModelOut;

/* Whose request it is, in the scheduler and in its trace. */
typedef struct GufoTextModelCaller {
  GufoTextModelBytes request_id;
  GufoTextModelBytes client;
} GufoTextModelCaller;

/* The client's own cancellation check, or a null `check`. The functions are
 * those of gufo/api.h's GufoApiCancel. */
typedef struct GufoTextModelCancel {
  int (*check)(const void* context);
  const void* context;
  /* A lane that keeps the check takes its own reference, which is the pointer
   * `retain` returns. Both are NULL for a context that outlives every use. */
  const void* (*retain)(const void* context);
  void (*release)(const void* context);
} GufoTextModelCancel;

typedef struct GufoTextModelLora {
  uint32_t id;
  float scale;
} GufoTextModelLora;

/* An adapter, valid during the call. */
typedef struct GufoTextModelAdapter {
  uint64_t id;
  GufoTextModelBytes path;
  float scale;
  GufoTextModelBytes task_name;
  GufoTextModelBytes prompt_prefix;
  /* How a steering vector acts; empty for a LoRA adapter. */
  GufoTextModelBytes steering;
} GufoTextModelAdapter;

/* A conversation: a decoded chat body, or the command line's messages. */
typedef struct GufoTextModelChat GufoTextModelChat;

typedef struct GufoTextModelNamespace {
  GufoTextModelBytes tool;
  GufoTextModelBytes name;
} GufoTextModelNamespace;

/* What the reply to a conversation needs to know of it, valid until its
 * release. */
typedef struct GufoTextModelChatFacts {
  /* The model the body names; `has_model` is false without one. */
  GufoTextModelBytes model;
  bool has_model;
  bool has_max_tokens;
  uint64_t max_tokens;
  bool stream;
  bool include_usage;
  bool return_progress;
  bool cache_persist;
  bool parallel_tool_calls;
  bool has_logprobs;
  uint32_t top_logprobs;
  /* GUFO_GENERATION_TOOL_CHOICE_*. */
  uint32_t tool_choice;
  GufoTextModelBytes forced_tool;
  /* The declared tools as JSON. */
  const GufoTextModelBytes* tools;
  size_t tool_count;
  const GufoTextModelNamespace* namespaces;
  size_t namespace_count;
  const GufoTextModelBytes* stops;
  size_t stop_count;
} GufoTextModelChatFacts;

/* A raw prompt to complete. */
typedef struct GufoTextModelCompletion {
  GufoTextModelBytes prompt;
  /* What the request sets over the server's defaults, or NULL with
   * `own_sampling`. */
  const GufoChatSampling* sampling;
  /* The sampling::SamplingConfig of a C++ caller, which has no defaults to
   * apply. */
  const void* own_sampling;
  const GufoTextModelBytes* stops;
  size_t stop_count;
  const GufoTextModelLora* lora;
  size_t lora_count;
  bool cache_prompt;
  bool cache_persist;
  bool cache_capture;
  bool ignore_eos;
  bool has_logprobs;
  uint32_t top_logprobs;
} GufoTextModelCompletion;

/* A request ready for the scheduler, with its prompt, sampling and adapters. */
typedef struct GufoTextModelLane {
  /* The `lane` of gufo/text_scheduler.h, whose `release` frees it. NULL when
   * the prompt has no tokens. */
  void* lane;
  size_t prompt_tokens;
  bool cache_prompt;
  bool cache_capture;
  /* Runs LoRA adapters. */
  bool adapted;
  bool external_cancellation;
  /* Its options are refused when it is submitted, as `lane_failure` says. */
  bool invalid;
} GufoTextModelLane;

/* A token and its probability. */
typedef struct GufoTextModelLogprob {
  GufoTextModelBytes token;
  double logprob;
  uint32_t id;
} GufoTextModelLogprob;

/* The chosen token first, then the alternatives. The `logprobs` of a
 * scheduler event points to one. */
typedef struct GufoTextModelLogprobs {
  const GufoTextModelLogprob* entries;
  size_t count;
} GufoTextModelLogprobs;

/* What only the model knows of an ended request, valid until the lane goes. */
typedef struct GufoTextModelLaneEnd {
  /* Tokens with reasoning text, without the delimiters. */
  size_t reasoning_tokens;
  bool incremental_prefill;
  GufoTextModelBytes cache_miss_reason;
  const GufoTextModelLogprobs* logprobs;
  size_t logprobs_count;
  /* The component cache's account of the request, also as JSON. */
  bool has_component_cache;
  GufoTextModelBytes component_reuse;
  uint64_t component_captures;
  uint64_t component_captured_bytes;
  uint64_t component_ledger_bytes;
  GufoTextModelBytes component_cache_json;
} GufoTextModelLaneEnd;

/* Sessions that share their demand-mapped state (#715). */
typedef struct GufoTextModelSharedState {
  size_t max_prompt_tokens;
  size_t shared_bytes;
  size_t charged_bytes;
  size_t reclaimable_bytes;
} GufoTextModelSharedState;

typedef struct GufoTextModel {
  void* context;

  /* The model. */

  /* Gives a reference to the record of the model as it is now. */
  bool (*served)(void* context, const GufoModelRecord** record,
                 const GufoTextModelOut* out);
  /* False once a TP pair broke. */
  bool (*ready)(void* context);
  /* False when each session has its own state. */
  bool (*shared_state)(void* context, GufoTextModelSharedState* state);
  /* Whether the host is short of its memory reserve, and by how much. */
  bool (*host_shortfall)(void* context, size_t* bytes);
  bool (*list_lora)(void* context,
                    void (*adapter)(void* out,
                                    const GufoTextModelAdapter* adapter),
                    const GufoTextModelOut* out);
  bool (*replace_lora)(void* context, const GufoTextModelLora* lora,
                       size_t count, const GufoTextModelOut* out);

  /* Prompts. */

  /* Checks the options together with the server's defaults. */
  bool (*check_sampling)(void* context, const GufoChatSampling* options,
                         const GufoTextModelOut* out);
  bool (*tokenize)(void* context, const GufoTextModelCaller* caller,
                   GufoTextModelBytes text, const GufoTextModelOut* out);
  /* Reads a chat body. The caller gives `chat` back to `release_chat`. */
  bool (*decode_chat)(void* context, const GufoTextModelCaller* caller,
                      GufoChatApi api, GufoTextModelBytes body,
                      size_t image_budget_bytes, GufoTextModelChat** chat,
                      GufoTextModelChatFacts* facts,
                      const GufoTextModelOut* out);
  void (*release_chat)(GufoTextModelChat* chat);
  bool (*count_chat)(void* context, const GufoTextModelCaller* caller,
                     const GufoTextModelChat* chat, size_t* tokens,
                     const GufoTextModelOut* out);
  bool (*render_chat)(void* context, const GufoTextModelCaller* caller,
                      const GufoTextModelChat* chat,
                      const GufoTextModelOut* out);
  /* How the conversation's output is parsed: reasoning, and the dialect of
   * the tools its last `prepare_chat` admitted. Valid until the release. */
  const GufoGenerationConfig* (*chat_parse)(const GufoTextModelChat* chat);
  /* The delimiters of its reasoning. */
  void (*chat_reasoning)(const GufoTextModelChat* chat,
                         GufoTextModelBytes* open, GufoTextModelBytes* close);
  /* Throws again what stopped a callback of `chat_parse`. */
  bool (*parse_failure)(const GufoTextModelChat* chat,
                        const GufoTextModelOut* out);

  /* Requests. */

  /* Admits the conversation's adapters, builds its grammar and renders its
   * prompt. A second call keeps the adapters of the first. `observe`: someone
   * reads the pieces as they come. */
  bool (*prepare_chat)(void* context, const GufoTextModelCaller* caller,
                       GufoTextModelChat* chat, bool observe,
                       GufoTextModelCancel cancel, GufoTextModelLane* lane,
                       const GufoTextModelOut* out);
  bool (*prepare_completion)(void* context, const GufoTextModelCaller* caller,
                             const GufoTextModelCompletion* completion,
                             GufoTextModelCancel cancel,
                             GufoTextModelLane* lane,
                             const GufoTextModelOut* out);
  /* With --trace: keeps what the trace says of a request before the
   * scheduler has it, and writes its record at the end. `piece_ends`: the end
   * of each piece its client got. `failed` as in the event. */
  void (*trace_start)(void* context, const GufoTextModelCaller* caller,
                      void* lane, uint64_t id, size_t max_tokens,
                      size_t token_limit);
  void (*trace_end)(void* lane, const GufoSchedulerEvent* end, bool cancelled,
                    const size_t* piece_ends, size_t piece_end_count);
  /* The consumer's, after the event that ended the request. */
  bool (*lane_end)(void* context, void* lane, const GufoSchedulerEvent* end,
                   GufoTextModelLaneEnd* facts, const GufoTextModelOut* out);
  /* Reports the exception the lane keeps. */
  void (*lane_failure)(void* lane, const GufoTextModelOut* out);

  /* A TP pair; NULL without one. */

  /* Opens the request on both ranks, before the scheduler has its lane. A
   * failure leaves nothing open. */
  bool (*tp_begin)(void* context, void* lane, size_t token_limit,
                   void** request, const GufoTextModelOut* out);
  /* Ends and frees `request`, after its last model call. Waits for rank 1:
   * never on an async thread nor within a callback. Fails when the ranks
   * disagree. */
  bool (*tp_finish)(void* request, const GufoTextModelOut* out);
} GufoTextModel;

/* The Rust side: the requests of one text model. */

typedef struct GufoTextBackend GufoTextBackend;

typedef struct GufoTextBackendOptions {
  const GufoTextModel* model;
  const GufoSchedulerOptions* scheduler;
  size_t max_context;
  /* Host bytes a prompt token's state takes, and the budget they come from;
   * both 0 without one. */
  size_t state_bytes_per_token;
  size_t state_budget_bytes;
  /* 0: no limit. */
  uint64_t request_timeout_ms;
  /* A stream still queued starts after this. */
  uint64_t stream_start_delay_ms;
  /* May be NULL. Called with `owner` once, also when the start fails: after
   * the scheduler and every request on it are gone. */
  void (*release)(void* owner);
  void* owner;
} GufoTextBackendOptions;

/* Starts the scheduler; NULL after an internal failure. The model's context
 * outlives the backend and its requests. */
GufoTextBackend* gufo_text_backend_new(const GufoTextBackendOptions* options);
/* Starts another scheduler for new requests; false after an internal failure,
 * which changes nothing. Requests that run finish on the one it replaces. The
 * model's table keeps its functions and context. */
bool gufo_text_backend_replace(const GufoTextBackend* backend,
                               const GufoTextBackendOptions* options);
/* Refuses new requests and ends the scheduler, which waits for its threads
 * unless a request still runs. The backend stays valid. */
void gufo_text_backend_stop(const GufoTextBackend* backend);
/* As gufo_text_backend_stop, and frees the backend. */
void gufo_text_backend_free(GufoTextBackend* backend);
bool gufo_text_backend_device_lost(const GufoTextBackend* backend);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_TEXT_MODEL_H */
