#ifndef GUFO_EMBED_H
#define GUFO_EMBED_H

/* The embedding and rerank services of `gufo serve`, and their launch. The
 * caller keeps the model runner and each request's inputs and results: the
 * service decides whether a request runs, checks what the runner answered
 * and counts it. Services are thread-safe; requests may overlap. */

#include <gufo/serve_host.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ext::kMaxInputTokens, which the load log prints; the caller checks it. */
#define GUFO_EMBED_MAX_INPUT_TOKENS 8192

typedef struct GufoEmbedService GufoEmbedService;

typedef enum GufoEmbedCapability {
  GUFO_EMBED_EMBEDDING = 0,
  GUFO_EMBED_RERANK = 1,
} GufoEmbedCapability;

typedef enum GufoEmbedOutcome {
  GUFO_EMBED_OK = 0,
  GUFO_EMBED_CANCELLED = 1,
  /* The runner refused the input; the caller keeps the runner's reason. */
  GUFO_EMBED_INVALID = 2,
  GUFO_EMBED_FAILED = 3,
  GUFO_EMBED_DEVICE_LOST = 4,
  /* A request callback failed; the caller rethrows its exception. Never a
   * runner's outcome. */
  GUFO_EMBED_RAISED = 5,
  /* A bug in the service. Never a runner's outcome. */
  GUFO_EMBED_INTERNAL = 6,
} GufoEmbedOutcome;

typedef struct GufoEmbedFloats {
  const float* data;
  size_t len;
} GufoEmbedFloats;

/* What the runner answered, valid until the request returns. */
typedef struct GufoEmbedReport {
  GufoEmbedOutcome outcome;
  /* The runner lost its device, whatever the outcome says. */
  bool device_lost;
  /* Time blocked behind other requests; negative when not reported. */
  double queue_ms;
  const size_t* token_counts;
  size_t token_count_count;
  /* One embedding per input, or one vector with a score per document. */
  const GufoEmbedFloats* vectors;
  size_t vector_count;
} GufoEmbedReport;

/* One request. The callbacks run on the calling thread, during the call
 * only, and are noexcept. */
typedef struct GufoEmbedRequest {
  void* context;
  /* Embedding inputs, or documents to score. */
  size_t inputs;
  /* The parts of every embedding input, by modality. */
  size_t text_parts;
  size_t image_parts;
  size_t audio_parts;
  size_t video_parts;
  /* The embedding width the caller keeps; 0 keeps every value. */
  size_t truncate_to;
  /* 1 when the caller gave up, 0 when not, anything else failed. */
  int (*cancelled)(void* context);
  /* Runs the whole request and fills `report`; false: failed. */
  bool (*run)(void* context, GufoEmbedReport* report);
  /* The reason of an outcome the service, not the runner, decided. */
  void (*set_error)(void* context, GufoServeBytes message);
} GufoEmbedRequest;

typedef struct GufoEmbedPrompt {
  GufoServeBytes name;
  GufoServeBytes prefix;
} GufoEmbedPrompt;

typedef struct GufoEmbedServiceOptions {
  GufoEmbedCapability capability;
  /* The primary name first, then the aliases. */
  const GufoServeBytes* names;
  size_t name_count;
  /* What an unnamed reranker is called after: its runner's own name, then
   * the model directory. */
  GufoServeBytes runner_name;
  GufoServeBytes model;
  const GufoEmbedPrompt* prompts;
  size_t prompt_count;
  GufoServeBytes default_prompt_name;
  /* Why there is no runner; empty when there is one. */
  GufoServeBytes error;
} GufoEmbedServiceOptions;

/* Null after an internal failure. */
GufoEmbedService* gufo_embed_service_new(
    const GufoEmbedServiceOptions* options);
void gufo_embed_service_free(GufoEmbedService* service);

bool gufo_embed_service_ready(const GufoEmbedService* service);
/* True once a request reported its device lost; it stays lost. */
bool gufo_embed_service_device_lost(const GufoEmbedService* service);
/* Whether a request may ask for the model `name`. */
bool gufo_embed_service_serves(const GufoEmbedService* service,
                               GufoServeBytes name);

typedef enum GufoEmbedText {
  GUFO_EMBED_TEXT_MODEL_ID = 0,
  /* Why the service is not ready; empty when it is. */
  GUFO_EMBED_TEXT_ERROR = 1,
  GUFO_EMBED_TEXT_DEFAULT_PROMPT_NAME = 2,
  /* The Prometheus text of the service's registry. */
  GUFO_EMBED_TEXT_METRICS = 3,
} GufoEmbedText;

/* Writes one text in one call; false after an internal failure. */
bool gufo_embed_service_text(const GufoEmbedService* service,
                             GufoEmbedText text, GufoServeWriteFn write,
                             void* write_ctx);
/* Writes each alias in one call; false after an internal failure. */
bool gufo_embed_service_aliases(const GufoEmbedService* service,
                                GufoServeWriteFn write, void* write_ctx);
/* Writes the prefix registered under `name`; false when there is none. */
bool gufo_embed_service_prompt(const GufoEmbedService* service,
                               GufoServeBytes name, GufoServeWriteFn write,
                               void* write_ctx);

/* Runs one request on the calling thread and counts it. */
GufoEmbedOutcome gufo_embed_service_run(const GufoEmbedService* service,
                                        const GufoEmbedRequest* request);

typedef enum GufoEmbedOpen {
  GUFO_EMBED_OPENED = 0,
  /* The model cannot run. */
  GUFO_EMBED_REFUSED = 1,
  /* The load threw a std::exception. */
  GUFO_EMBED_THREW = 2,
} GufoEmbedOpen;

typedef struct GufoEmbedLaunch {
  GufoEmbedCapability capability;
  /* Path bytes: native on POSIX, UTF-8 on Windows. */
  GufoServeBytes model;
  const GufoServeBytes* served_model_names;
  size_t served_model_name_count;
  GufoServeBytes default_prompt_name;
  /* Loads the runner of `model` and keeps it. Writes the runner's own model
   * name when it opened, else the reason. */
  GufoEmbedOpen (*open)(void* context, GufoServeBytes model,
                        GufoServeWriteFn write, void* write_ctx);
  void* open_context;
} GufoEmbedLaunch;

/* Runs the launch of `gufo serve embedding` or `gufo serve rerank`. Sets
 * `service` when the server should start; otherwise it stays null and the
 * exit status is returned after the error was reported (-1: an internal
 * failure). */
int32_t gufo_embed_launch(const GufoServeHost* host,
                          const GufoEmbedLaunch* launch,
                          GufoEmbedService** service);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_EMBED_H */
