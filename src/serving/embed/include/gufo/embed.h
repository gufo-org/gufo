#ifndef GUFO_EMBED_H
#define GUFO_EMBED_H

/* The embedding and rerank services of `gufo serve`. The caller keeps the
 * model runner and each request's inputs and results: the service decides
 * whether a request runs, checks what the runner answered and counts it.
 * Services are thread-safe; requests may overlap. The Rust command owns the
 * service of a server; the functions here are for tests, Gufo itself does
 * not use them. */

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

/* True once a request reported its device lost; it stays lost. */
bool gufo_embed_service_device_lost(const GufoEmbedService* service);

typedef enum GufoEmbedText {
  GUFO_EMBED_TEXT_MODEL_ID = 0,
  /* Why the service is not ready; empty when it is. */
  GUFO_EMBED_TEXT_ERROR = 1,
  /* The Prometheus text of the service's registry. */
  GUFO_EMBED_TEXT_METRICS = 2,
  GUFO_EMBED_TEXT_ALIASES = 3,
} GufoEmbedText;

/* Writes the text in one call, or each alias in one; false after an internal
 * failure. */
bool gufo_embed_service_text(const GufoEmbedService* service,
                             GufoEmbedText text, GufoServeWriteFn write,
                             void* write_ctx);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_EMBED_H */
