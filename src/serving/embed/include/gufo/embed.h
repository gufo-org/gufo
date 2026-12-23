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

typedef enum GufoEmbedText {
  GUFO_EMBED_TEXT_MODEL_ID = 0,
  /* Why the service is not ready; empty when it is. */
  GUFO_EMBED_TEXT_ERROR = 1,
  /* The Prometheus text of the service's registry. */
  GUFO_EMBED_TEXT_METRICS = 2,
} GufoEmbedText;

/* Writes one text in one call; false after an internal failure. */
bool gufo_embed_service_text(const GufoEmbedService* service,
                             GufoEmbedText text, GufoServeWriteFn write,
                             void* write_ctx);
/* Writes each alias in one call; false after an internal failure. */
bool gufo_embed_service_aliases(const GufoEmbedService* service,
                                GufoServeWriteFn write, void* write_ctx);

typedef struct GufoEmbedLaunch {
  GufoEmbedCapability capability;
  /* Path bytes: native on POSIX, UTF-8 on Windows. */
  GufoServeBytes model;
  const GufoServeBytes* served_model_names;
  size_t served_model_name_count;
  GufoServeBytes default_prompt_name;
} GufoEmbedLaunch;

/* Runs the launch of `gufo serve embedding` or `gufo serve rerank`. Sets
 * `service` when the server should start; otherwise it stays null and the
 * exit status is returned after the error was reported. */
int32_t gufo_embed_launch(const GufoServeHost* host,
                          const GufoEmbedLaunch* launch,
                          GufoEmbedService** service);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_EMBED_H */
