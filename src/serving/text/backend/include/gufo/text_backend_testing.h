#ifndef GUFO_TEXT_BACKEND_TESTING_H
#define GUFO_TEXT_BACKEND_TESTING_H

/* TEST-ONLY. The product never links this: the exports exist only with the
 * cargo feature `test-interface` of gufo-text-backend, which CMake enables with
 * BUILD_TESTING. No product source may include it.
 *
 * It lets C++ tests drive the product's Rust text requests from C++ objects:
 * gufo_test_text_scripted makes a GufoTextBackend whose replies come from a
 * C++ fake, and the other calls start and run requests on any GufoTextBackend
 * as its routes do. */

#include <gufo/text_model.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* What a request reports while it runs. False cancels it. */
typedef struct GufoTestTextEvents {
  void* context;
  bool (*start)(void* context);
  /* `logprobs` is null without them. */
  bool (*piece)(void* context, GufoTextModelBytes text,
                const GufoTextModelLogprobs* logprobs);
  bool (*progress)(void* context, size_t total, size_t cached, size_t processed,
                   int64_t time_ms);
} GufoTestTextEvents;

/* The numbers and texts of an ended request, valid during the call. */
typedef struct GufoTestTextGenerated {
  GufoTextModelBytes text;
  GufoTextModelBytes stop_sequence;
  GufoTextModelBytes client_id;
  GufoTextModelBytes execution_plan;
  GufoTextModelBytes cache_miss_reason;
  GufoSchedulerNumbers numbers;
  size_t reasoning_tokens;
  size_t capacity;
  const uint32_t* tokens;
  size_t token_count;
  const size_t* piece_ends;
  size_t piece_end_count;
  const GufoTextModelLogprobs* logprobs;
  size_t logprobs_count;
  bool incremental_prefill;
  /* `/metrics` has the request already. */
  bool recorded;
  bool has_component_cache;
  GufoTextModelBytes component_reuse;
  uint64_t component_captures;
  uint64_t component_captured_bytes;
  uint64_t component_ledger_bytes;
  GufoTextModelBytes component_cache_json;
} GufoTestTextGenerated;

typedef void (*GufoTestTextGeneratedFn)(void* out,
                                        const GufoTestTextGenerated* generated);

/* How a request starts. */
typedef struct GufoTestTextStart {
  size_t max_tokens;
  /* Someone reads the pieces as they come. */
  bool observe;
  bool return_progress;
  GufoTextModelCancel cancel;
} GufoTestTextStart;

typedef struct GufoTestTextBudget {
  size_t budget_bytes;
  size_t used_bytes;
  size_t available_bytes;
} GufoTestTextBudget;

/* A C++ fake in place of the scheduler, whose runs are the lanes of its
 * GufoTextModel. Its callbacks are safe for concurrent
 * calls. One that returns bool returns false after it called `failed` once. */
typedef struct GufoTestTextScript {
  void* context;
  /* Starts what the model's `prepare_chat` or `prepare_completion` gave as its
   * lane. `whole`: nobody hears the reply, which one call of the fake makes. */
  bool (*start)(void* run, const GufoTestTextStart* start, bool whole,
                const GufoTextModelOut* out);
  /* Blocks until the reply is complete. `events` is null when nobody reads
   * the pieces. */
  bool (*run)(void* run, const GufoTestTextEvents* events,
              GufoTestTextGeneratedFn generated, void* generated_out,
              const GufoTextModelOut* out);
  void (*cancel)(void* run);
  /* The run's last use, also when it did not start. */
  void (*release)(void* run);
  void (*sessions)(void* context,
                   void (*session)(void* out,
                                   const GufoSchedulerSession* session),
                   void* out);
  bool (*speculative)(void* context);
  void (*stats)(void* context, GufoSchedulerStats* stats);
  /* False without a budget. */
  bool (*prompt_budget)(void* context, GufoTestTextBudget* budget);
  bool (*device_lost)(void* context);
} GufoTestTextScript;

/* What `script` points to outlives the backend, which
 * gufo_text_backend_free frees. */
GufoTextBackend* gufo_test_text_scripted(const GufoTextModel* model,
                                         const GufoTestTextScript* script);

/* Gives `out` the `timings` a reply with this result has. */
void gufo_test_text_timings(const GufoTestTextGenerated* generated,
                            const GufoTextModelOut* out);

/* A product backend whose scheduler takes lanes that a test prepared itself. */
typedef struct GufoTestTextScheduler GufoTestTextScheduler;

/* As gufo_text_backend_new, with the same options. */
GufoTestTextScheduler* gufo_test_text_scheduler_new(
    const GufoTextBackendOptions* options);
void gufo_test_text_scheduler_free(GufoTestTextScheduler* scheduler);
/* Lives as long as `scheduler`. */
const GufoTextBackend* gufo_test_text_scheduler_backend(
    const GufoTestTextScheduler* scheduler);

/* A started request. */
typedef struct GufoTestTextRequest GufoTestTextRequest;

/* How a prepared lane enters the scheduler. */
typedef struct GufoTestTextSubmit {
  GufoTextModelCaller caller;
  GufoTextModelLane lane;
  size_t max_tokens;
  const GufoTextModelBytes* stops;
  size_t stop_count;
  bool observe;
  bool return_progress;
  /* Nanoseconds since the client asked, and until the deadline that replaces
   * the server's timeout; GUFO_SCHEDULER_NEVER keeps that. */
  int64_t age_ns;
  int64_t deadline_ns;
} GufoTestTextSubmit;

/* Each gives NULL after it called `failed`. The scheduler owns the lane from
 * the call on, also when it refuses. */
GufoTestTextRequest* gufo_test_text_submit(
    const GufoTestTextScheduler* scheduler, const GufoTestTextSubmit* submit,
    const GufoTextModelOut* out);
/* Takes `chat`, which the model's `release_chat` frees and until which `facts`
 * are valid. */
GufoTestTextRequest* gufo_test_text_start_chat(
    const GufoTextBackend* backend, const GufoTextModelCaller* caller,
    GufoTextModelChat* chat, const GufoTextModelChatFacts* facts,
    const GufoTestTextStart* start, const GufoTextModelOut* out);
GufoTestTextRequest* gufo_test_text_start_completion(
    const GufoTextBackend* backend, const GufoTextModelCaller* caller,
    const GufoTextModelCompletion* completion, const GufoTestTextStart* start,
    const GufoTextModelOut* out);

/* Completes a prompt that nobody hears; an empty one gives an empty text. */
bool gufo_test_text_complete(const GufoTextBackend* backend,
                             const GufoTextModelCaller* caller,
                             const GufoTextModelCompletion* completion,
                             const GufoTestTextStart* start,
                             GufoTestTextGeneratedFn generated,
                             void* generated_out, const GufoTextModelOut* out);

/* Runs the request to its end, once. `events` may be null. */
bool gufo_test_text_run(const GufoTestTextRequest* request,
                        const GufoTestTextEvents* events,
                        GufoTestTextGeneratedFn generated, void* generated_out,
                        const GufoTextModelOut* out);
void gufo_test_text_cancel(const GufoTestTextRequest* request);
void gufo_test_text_free(GufoTestTextRequest* request);
/* 0 and GUFO_TEST_TEXT_NO_PHASE for a request without a scheduler. */
uint64_t gufo_test_text_id(const GufoTestTextRequest* request);
#define GUFO_TEST_TEXT_NO_PHASE UINT32_MAX
uint32_t gufo_test_text_phase(const GufoTestTextRequest* request);

void gufo_test_text_sessions(const GufoTextBackend* backend,
                             void (*session)(void* out,
                                             const GufoSchedulerSession*),
                             void* out);
void gufo_test_text_stats(const GufoTextBackend* backend,
                          GufoSchedulerStats* stats);
bool gufo_test_text_speculative(const GufoTextBackend* backend);
bool gufo_test_text_prompt_budget(const GufoTextBackend* backend,
                                  GufoTestTextBudget* budget);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_TEXT_BACKEND_TESTING_H */
