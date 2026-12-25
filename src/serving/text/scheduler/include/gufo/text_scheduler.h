#ifndef GUFO_TEXT_SCHEDULER_H
#define GUFO_TEXT_SCHEDULER_H

/* The text scheduler: queues, limits, request states, output channels and the
 * worker thread. The model side stays in C++ behind GufoSchedulerHost, which
 * runs one work unit per call.
 *
 * A lane is the C++ side of one request: its prompt, sampling and session
 * lease. The scheduler releases it once, after its last use.
 *
 * Host functions are noexcept. Those that return a status keep an exception in
 * the lane and return GUFO_SCHEDULER_FAILED. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GufoScheduler GufoScheduler;
typedef struct GufoSchedulerRequest GufoSchedulerRequest;
typedef struct GufoSchedulerWatch GufoSchedulerWatch;

typedef struct GufoSchedulerBytes {
  const uint8_t* data;
  size_t len;
} GufoSchedulerBytes;

#define GUFO_SCHEDULER_FAILED (-1)
#define GUFO_SCHEDULER_NO 0
#define GUFO_SCHEDULER_YES 1

/* Why the scheduler itself ends a request (GufoSchedulerHost::fail). */
typedef enum GufoSchedulerReason {
  GUFO_SCHEDULER_REASON_DEADLINE = 0,
  GUFO_SCHEDULER_REASON_OUTPUT_LIMIT = 1,
  GUFO_SCHEDULER_REASON_BACKPRESSURE = 2,
  GUFO_SCHEDULER_REASON_LOGPROBS_BACKPRESSURE = 3,
  GUFO_SCHEDULER_REASON_DEVICE_LOST = 4,
  GUFO_SCHEDULER_REASON_MEMORY_PRESSURE = 5,
  GUFO_SCHEDULER_REASON_PREVIEW_MISMATCH = 6,
  GUFO_SCHEDULER_REASON_INTERNAL = 7,
} GufoSchedulerReason;

/* Why gufo_scheduler_submit refuses a request. */
typedef enum GufoSchedulerRefusalKind {
  GUFO_SCHEDULER_REFUSED_INTERNAL = 0,
  GUFO_SCHEDULER_REFUSED_STOPPING = 1,
  GUFO_SCHEDULER_REFUSED_DEVICE_LOST = 2,
  GUFO_SCHEDULER_REFUSED_QUEUE_FULL = 3,
  GUFO_SCHEDULER_REFUSED_CLIENT_QUEUE_FULL = 4,
  GUFO_SCHEDULER_REFUSED_HOST_MEMORY = 5,
  GUFO_SCHEDULER_REFUSED_PROMPT_MEMORY = 6,
} GufoSchedulerRefusalKind;

typedef enum GufoSchedulerFinishReason {
  GUFO_SCHEDULER_FINISH_STOP = 0,
  GUFO_SCHEDULER_FINISH_STOP_SEQUENCE = 1,
  GUFO_SCHEDULER_FINISH_LENGTH = 2,
  GUFO_SCHEDULER_FINISH_CANCELLED = 3,
} GufoSchedulerFinishReason;

/* The numbers of one request's result. */
typedef struct GufoSchedulerNumbers {
  size_t prompt_tokens;
  size_t cached_prompt_tokens;
  size_t cache_restore_bytes;
  size_t cache_snapshot_bytes;
  size_t cache_disk_queued_bytes;
  size_t cache_common_prefix_tokens;
  size_t cache_checkpoint_tokens;
  size_t completion_tokens;
  size_t draft_rounds;
  size_t draft_tokens;
  size_t draft_accepted_tokens;
  size_t lookup_tokens;
  size_t lookup_accepted_tokens;
  size_t ngram_rows;
  size_t ngram_dedup_rows;
  size_t ngram_cache_hits;
  size_t ngram_disk_reads;
  size_t prefill_tokens;
  size_t prefill_chunks;
  size_t active_decode_prefill_chunks;
  size_t max_prefill_chunk_tokens;
  size_t max_consecutive_active_prefill_chunks;
  size_t max_prefill_layer_groups;
  size_t prefill_yield_rounds;
  size_t queue_depth_at_submit;
  size_t client_queue_depth_at_submit;
  size_t resident_requests_at_admission;
  size_t physical_execution_width;
  /* Rows of the batched plan the request last ran in; 0 for a serial one. */
  size_t batched_width;
  size_t max_buffered_output_bytes;
  double queue_ms;
  double shared_prefix_wait_ms;
  double cache_restore_ms;
  double cache_snapshot_ms;
  double cache_disk_enqueue_ms;
  double ttft_ms;
  double mean_inter_token_ms;
  double max_inter_token_ms;
  double prefill_ms;
  double decode_ms;
  GufoSchedulerFinishReason finish_reason;
  uint32_t stop_token;
  bool has_stop_token;
  bool prefill_unsplit;
  bool cache_hit;
  bool cache_disk_hit;
  bool cancelled;
} GufoSchedulerNumbers;

/* A disk job that still writes a prefix of a prompt. */
typedef struct GufoSchedulerPublication {
  uint64_t checkpoint_id;
  size_t available_tokens;
  size_t pending_tokens;
  /* Longest worthwhile wait; negative without a measured prefill rate. */
  double limit_ms;
  /* The gain is worth waiting for, and the limit is the longest one allowed. */
  bool worthwhile;
  bool capped;
} GufoSchedulerPublication;

/* Runs one decode round of the other requests; false when none could step. */
typedef bool (*GufoSchedulerRoundFn)(void* context);

typedef struct GufoSchedulerRound {
  /* Null: do not call back. */
  GufoSchedulerRoundFn run;
  void* context;
} GufoSchedulerRound;

typedef struct GufoSchedulerAdmit {
  /* Owned by the callee, which frees it with gufo_scheduler_watch_free. */
  GufoSchedulerWatch* watch;
  uint64_t waited_checkpoint;
  /* Waits of at least this long run beside `round`. */
  int64_t beside_after_us;
  GufoSchedulerRound round;
} GufoSchedulerAdmit;

typedef struct GufoSchedulerAdmission {
  size_t prompt_tokens;
  size_t position;
  size_t cached_prompt_tokens;
  size_t common_prefix_tokens;
  size_t checkpoint_tokens;
  size_t restore_bytes;
  double restore_ms;
  bool prefill_complete;
  bool cache_hit;
  bool disk_hit;
  bool constrained;
} GufoSchedulerAdmission;

typedef struct GufoSchedulerPrefill {
  size_t consumed_tokens;
  size_t position;
  bool decode_ready;
  bool prefill_complete;
} GufoSchedulerPrefill;

/* Mirrors sched::PrefillingRequest and sched::DecodingRequest. */
typedef struct GufoSchedulerPrompt {
  size_t remaining_tokens;
  size_t position;
  size_t waited_tokens;
  uint64_t arrival;
} GufoSchedulerPrompt;

typedef struct GufoSchedulerDecoder {
  bool due;
  bool started;
} GufoSchedulerDecoder;

typedef enum GufoSchedulerDecision {
  /* The next work unit. */
  GUFO_SCHEDULER_DECIDE_NEXT = 0,
  /* One decode step between two layer groups of a prompt pass. */
  GUFO_SCHEDULER_DECIDE_BETWEEN_GROUPS = 1,
  /* Only which prompt prefills next. */
  GUFO_SCHEDULER_DECIDE_PROMPT = 2,
} GufoSchedulerDecision;

typedef struct GufoSchedulerQueues {
  const GufoSchedulerPrompt* prefilling;
  size_t prefilling_count;
  const GufoSchedulerDecoder* decoding;
  size_t decoding_count;
  bool capturing;
  bool forming_batch;
  bool after_decode;
  bool admission_open;
} GufoSchedulerQueues;

/* Mirrors sched::Work. */
typedef struct GufoSchedulerWork {
  bool decode;
  /* Decode. */
  size_t candidates;
  bool due_only;
  /* Prefill. */
  size_t request;
  bool beside_decoders;
  bool peer_waiting;
  bool whole_prompt;
  size_t max_tokens;
  size_t layer_groups;
} GufoSchedulerWork;

/* What decode does with each row. */
typedef enum GufoSchedulerStep {
  /* Selects the first token ahead of its step, when the runner can. */
  GUFO_SCHEDULER_STEP_PREVIEW = 0,
  /* Selects one token. */
  GUFO_SCHEDULER_STEP_SELECT = 1,
  /* Runs the selected token through the model. */
  GUFO_SCHEDULER_STEP_ADVANCE = 2,
  /* Selects and advances up to max_tokens tokens. */
  GUFO_SCHEDULER_STEP_TOKENS = 3,
} GufoSchedulerStep;

/* One generated token. `logprobs` is null without them. */
typedef struct GufoSchedulerToken {
  GufoSchedulerBytes piece;
  const void* logprobs;
  uint32_t token;
} GufoSchedulerToken;

/* A request in a decode unit. The host fills all but the first two fields;
 * its ranges stay valid until the lane's next decode call. */
typedef struct GufoSchedulerRow {
  void* lane;
  size_t max_tokens;
  const GufoSchedulerToken* tokens;
  size_t token_count;
  size_t draft_rounds;
  size_t draft_tokens;
  size_t draft_accepted_tokens;
  size_t lookup_tokens;
  size_t lookup_accepted_tokens;
  size_t width;
  const void* stop_logprobs;
  uint32_t stop_token;
  bool stop;
  /* The runner said which token stopped the reply. */
  bool has_stop_token;
  bool batched;
  /* The lane keeps this row's exception. */
  bool failed;
} GufoSchedulerRow;

typedef enum GufoSchedulerFinish {
  GUFO_SCHEDULER_COMMIT = 0,
  /* After a stop sequence: keeps completed model work only. */
  GUFO_SCHEDULER_COMMIT_COMPLETED = 1,
  GUFO_SCHEDULER_CANCEL = 2,
  GUFO_SCHEDULER_INVALIDATE = 3,
} GufoSchedulerFinish;

typedef struct GufoSchedulerHost {
  void* context;
  void (*release)(void* lane);
  /* The client's own cancellation check. For a watch it runs on any thread and
   * keeps an exception for that thread, not in the lane. */
  int32_t (*cancelled)(void* lane, bool watching);
  /* Replaces the exception the lane keeps. */
  void (*fail)(void* lane, GufoSchedulerReason reason);
  /* Whether the device still works after the exception the lane keeps, which
   * `reason` then describes until the next call. */
  bool (*device_usable)(void* context, void* lane, GufoSchedulerBytes* reason);
  /* YES when the prompt changed to match a live frontier. */
  int32_t (*align_prompt)(void* context, void* lane, size_t* prompt_tokens,
                          size_t* max_prompt_tokens);
  /* Tokens both prompts and their inputs share. */
  int32_t (*shared_tokens)(void* lane, void* resident, size_t* tokens);
  int32_t (*cached_tokens)(void* context, void* lane, size_t* tokens);
  int32_t (*share_checkpoint)(void* lane, size_t tokens, size_t* position);
  /* YES while a write is pending; any one with a zero `checkpoint_id`. */
  int32_t (*pending_publication)(void* context, void* lane,
                                 uint64_t checkpoint_id,
                                 GufoSchedulerPublication* publication);
  /* Starts reading the lane's disk checkpoint ahead; NO without one. */
  int32_t (*warm_disk)(void* context, void* lane, int64_t beside_after_us);
  bool (*disk_warm)(void* lane);
  /* Shared session state; NO while it does not fit. */
  int32_t (*reserve_state)(void* context, void* lane, size_t token_limit);
  int32_t (*extend_state)(void* context, void* lane, size_t generated,
                          size_t token_limit);
  uint64_t (*state_bytes)(void* context);
  /* Leases a session. NO when the request was cancelled meanwhile. */
  int32_t (*admit)(void* context, void* lane, const GufoSchedulerAdmit* admit,
                   GufoSchedulerAdmission* admission);
  int32_t (*prepare_batch)(void* lane);
  /* One prompt pass, with `round` run between its layer groups. */
  int32_t (*prefill)(void* lane, size_t max_tokens, size_t layer_groups,
                     GufoSchedulerRound round, GufoSchedulerPrefill* prefill);
  /* A pass that started at `depth`; `alone` when nothing waited for it. */
  void (*observe_prefill)(void* context, size_t tokens, size_t depth,
                          double milliseconds, bool alone);
  void (*decide)(void* context, GufoSchedulerDecision decision,
                 const GufoSchedulerQueues* queues, GufoSchedulerWork* work);
  /* One decode unit. More than one row runs as a batch of `width`. On FAILED
   * every lane keeps the exception. */
  int32_t (*decode)(void* context, GufoSchedulerStep step,
                    GufoSchedulerRow* rows, size_t count, size_t width);
  /* Decodes and keeps a token's logprobs; `bytes` is what a queued piece with
   * them is charged. */
  int32_t (*keep_logprobs)(void* context, void* lane, const void* logprobs,
                           const void** kept, size_t* bytes);
  /* Polls the prompt snapshot, starting it first with `start`. NO while it is
   * pending. */
  int32_t (*snapshot)(void* lane, bool start);
  int32_t (*held_text)(void* lane, GufoSchedulerBytes* text);
  int32_t (*decode_text)(void* context, void* lane, const uint32_t* tokens,
                         size_t count, GufoSchedulerBytes* text);
  int32_t (*finish)(void* lane, GufoSchedulerFinish finish,
                    GufoSchedulerNumbers* numbers);
  /* Adds an ended request to `/metrics`: one that succeeded after `seconds`,
   * or a cancelled one, with negative `seconds`. */
  void (*record)(void* context, void* lane, const GufoSchedulerNumbers* numbers,
                 double seconds);
  /* Whether two lanes run the same adapters, or may share a decode pass. */
  bool (*same_adapters)(void* lane, void* other);
  bool (*same_decode_group)(void* lane, void* other);
  void (*idle)(void* context);
  /* Whether an idle probe found the device lost. */
  bool (*poll_device_lost)(void* context);
  /* Host bytes prompts may claim now; false when only the fixed budget
   * counts. */
  bool (*prompt_bytes_available)(void* context, size_t* bytes);
  bool (*log_enabled)(uint32_t level);
  void (*log)(uint32_t level, GufoSchedulerBytes component,
              GufoSchedulerBytes message);
} GufoSchedulerHost;

/* Series the scheduler updates itself, as GufoMetricsCell pointers of a
 * registry that is never destroyed. */
typedef struct GufoSchedulerMetrics {
  const void* device_lost;
  const void* prompt_tokens;
  const void* generated_tokens;
  const void* draft_rounds;
  const void* draft_tokens;
  const void* draft_accepted_tokens;
  const void* lookup_tokens;
  const void* lookup_accepted_tokens;
  const void* requests_processing;
  const void* requests_deferred;
  const void* queue_seconds;
  const void* first_token_seconds;
  const void* inter_token_seconds;
  const void* logical_prompt_tokens;
  const void* prefix_cache_queries;
  const void* prefix_cache_hits;
  const void* request_preemptions;
} GufoSchedulerMetrics;

typedef struct GufoSchedulerSlotMetrics {
  const void* prompt_tokens;
  const void* prefill_seconds;
  const void* generated_tokens;
  const void* decode_seconds;
  const void* draft_tokens;
  const void* draft_accepted_tokens;
} GufoSchedulerSlotMetrics;

/* The plan for `n` ready requests, at index n - 1. */
typedef struct GufoSchedulerPlan {
  size_t width;
  bool batched;
} GufoSchedulerPlan;

typedef struct GufoSchedulerOptions {
  const GufoSchedulerHost* host;
  const GufoSchedulerMetrics* metrics;
  /* One entry per session. */
  const GufoSchedulerSlotMetrics* slots;
  const GufoSchedulerPlan* plans;
  size_t capacity;
  size_t max_pending_requests;
  size_t max_pending_requests_per_client;
  size_t max_output_bytes_per_request;
  size_t max_buffered_output_bytes_per_request;
  size_t max_buffered_output_bytes_total;
  uint64_t device_probe_interval_ms;
  uint64_t idle_interval_ms;
  /* 0: no stall monitor. */
  uint64_t stall_timeout_ms;
  uint64_t restore_beside_decoders_after_us;
  double restore_beside_rounds;
  size_t batched_multi_token_decode_max_width;
  /* Tokens a cold prompt must save to wait for a peer's prefix. */
  size_t shared_prefix_min_tokens;
  bool log_progress;
  bool shared_state;
  bool restores_beside_decode;
  bool incremental_prefill;
  bool skip_final_advance;
  bool incremental_text_is_exact;
  bool multi_token_decode;
  bool constrained_multi_token_decode;
  bool batched_multi_token_decode;
} GufoSchedulerOptions;

/* No time limit. */
#define GUFO_SCHEDULER_NEVER INT64_MAX

typedef struct GufoSchedulerSubmit {
  /* Owned by the scheduler from this call on, also when it refuses. */
  void* lane;
  uint64_t id;
  GufoSchedulerBytes client_id;
  const GufoSchedulerBytes* stop_sequences;
  size_t stop_sequence_count;
  size_t prompt_tokens;
  size_t token_limit;
  /* Host bytes the prompt's state takes, and the budget they come from;
   * both 0 without one. */
  size_t prompt_state_bytes;
  size_t prompt_budget_bytes;
  /* Bytes the host is short of its reserve. */
  size_t host_shortfall_bytes;
  /* Nanoseconds since the request arrived, and until its deadline and the
   * latest start of its stream. */
  int64_t age_ns;
  int64_t deadline_ns;
  int64_t stream_start_ns;
  bool host_short;
  bool cache_prompt;
  bool cache_capture;
  bool align_prompt;
  bool adapted;
  bool external_cancellation;
  bool publish_pieces;
  bool publish_progress;
} GufoSchedulerSubmit;

typedef struct GufoSchedulerRefusal {
  GufoSchedulerRefusalKind kind;
  size_t remaining_bytes;
} GufoSchedulerRefusal;

typedef enum GufoSchedulerEventKind {
  /* A panic; the request ends. */
  GUFO_SCHEDULER_EVENT_INTERNAL = 0,
  GUFO_SCHEDULER_EVENT_START = 1,
  GUFO_SCHEDULER_EVENT_PROGRESS = 2,
  GUFO_SCHEDULER_EVENT_PIECE = 3,
  GUFO_SCHEDULER_EVENT_END = 4,
} GufoSchedulerEventKind;

/* What a consumer receives next. Its ranges stay valid until the consumer's
 * next call. */
typedef struct GufoSchedulerEvent {
  GufoSchedulerEventKind kind;
  /* PROGRESS. */
  size_t total;
  size_t cached;
  size_t processed;
  int64_t time_ms;
  /* PIECE; also the whole text at END. */
  GufoSchedulerBytes text;
  const void* logprobs;
  /* END. `failed`: the lane keeps the exception. */
  bool failed;
  GufoSchedulerNumbers numbers;
  const uint32_t* tokens;
  size_t token_count;
  const size_t* piece_ends;
  size_t piece_end_count;
  GufoSchedulerBytes stop_sequence;
} GufoSchedulerEvent;

typedef struct GufoSchedulerSession {
  uint64_t request_id;
  size_t prompt_tokens;
  size_t cached_prompt_tokens;
  size_t processed_prompt_tokens;
  size_t generated_tokens;
  size_t remaining_tokens;
  size_t draft_rounds;
  size_t draft_tokens;
  size_t draft_accepted_tokens;
  double prefill_ms;
  double decode_ms;
  bool processing;
} GufoSchedulerSession;

typedef struct GufoSchedulerStats {
  size_t buffered_output_bytes;
  size_t max_buffered_output_bytes;
  size_t prompt_reserved_bytes;
  uint64_t state_waits;
  uint64_t state_pauses;
  uint64_t state_preemptions;
  bool device_lost;
} GufoSchedulerStats;

/* Starts the worker; null after an internal failure. The host outlives the
 * scheduler. */
GufoScheduler* gufo_scheduler_new(const GufoSchedulerOptions* options);
/* Cancels every request and joins the threads. Requests may outlive it. */
void gufo_scheduler_free(GufoScheduler* scheduler);
uint64_t gufo_scheduler_next_id(const GufoScheduler* scheduler);
/* Queues a request; null and `refusal` when it is refused. */
GufoSchedulerRequest* gufo_scheduler_submit(const GufoScheduler* scheduler,
                                            const GufoSchedulerSubmit* submit,
                                            GufoSchedulerRefusal* refusal);
/* `sessions` has one entry per session. */
void gufo_scheduler_sessions(const GufoScheduler* scheduler,
                             GufoSchedulerSession* sessions, size_t count);
void gufo_scheduler_stats(const GufoScheduler* scheduler,
                          GufoSchedulerStats* stats);

/* Waits for the request's next event. `await_start`: the consumer has not
 * seen START and wants it. One thread at a time. */
void gufo_scheduler_request_next(GufoSchedulerRequest* request,
                                 bool await_start, GufoSchedulerEvent* event);
void gufo_scheduler_request_cancel(const GufoSchedulerRequest* request);
/* Mirrors TextRequestPhase. */
uint32_t gufo_scheduler_request_phase(const GufoSchedulerRequest* request);
/* Cancels a request that still runs. */
void gufo_scheduler_request_free(GufoSchedulerRequest* request);

/* For the runner's cancellation check, on any thread: whether the request is
 * cancelled, past its deadline or gone, or its scheduler stops. FAILED when the
 * client's check threw. Counts as progress for the stall monitor. */
int32_t gufo_scheduler_watch_stopped(const GufoSchedulerWatch* watch);
void gufo_scheduler_watch_free(GufoSchedulerWatch* watch);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_TEXT_SCHEDULER_H */
