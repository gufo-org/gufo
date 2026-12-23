#ifndef GUFO_DECISION_H
#define GUFO_DECISION_H

/* The decision service of `gufo serve decision` and `gufo decide`, and its
 * launch. The caller keeps the model runner, the requests and the answers:
 * the service holds the names it answers to and gives requests their turns.
 * Services are thread-safe. */

#include <gufo/serve_host.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GufoDecisionService GufoDecisionService;

/* `names` holds the primary name first, then the aliases; `runner_name`
 * replaces an empty primary name. Null after an internal failure. */
GufoDecisionService* gufo_decision_service_new(const GufoServeBytes* names,
                                               size_t name_count,
                                               GufoServeBytes runner_name);
/* No request is running or waiting. */
void gufo_decision_service_free(GufoDecisionService* service);

/* Writes the primary name in one call; false after an internal failure. */
bool gufo_decision_service_model_id(const GufoDecisionService* service,
                                    GufoServeWriteFn write, void* write_ctx);
/* Writes each alias in one call; false after an internal failure. */
bool gufo_decision_service_aliases(const GufoDecisionService* service,
                                   GufoServeWriteFn write, void* write_ctx);
/* Whether a request may ask for the model `name`. */
bool gufo_decision_service_serves(const GufoDecisionService* service,
                                  GufoServeBytes name);

/* Calls `decide` on this thread once no other request runs. `decide` is
 * noexcept. False: it was not called, after an internal failure. */
bool gufo_decision_service_run(const GufoDecisionService* service,
                               void (*decide)(void* context), void* context);

typedef struct GufoDecisionLaunch {
  /* Path bytes: native on POSIX, UTF-8 on Windows. */
  GufoServeBytes model;
  const GufoServeBytes* served_model_names;
  size_t served_model_name_count;
  size_t context_tokens;
} GufoDecisionLaunch;

/* Runs the launch of `gufo serve decision`. Sets `service` when the server
 * should start; otherwise it stays null and the exit status is returned
 * after the error was reported. */
int32_t gufo_decision_launch(const GufoServeHost* host,
                             const GufoDecisionLaunch* launch,
                             GufoDecisionService** service);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_DECISION_H */
