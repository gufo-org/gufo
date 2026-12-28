#ifndef GUFO_DECISION_H
#define GUFO_DECISION_H

/* The decision service of `gufo serve decision` and `gufo decide`. The caller
 * keeps the model runner, the requests and the answers: the service holds the
 * names it answers to and gives requests their turns. Services are
 * thread-safe. The Rust commands own their service; the functions here are
 * for tests, Gufo itself does not use them. */

#include <gufo/serve_host.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GufoDecisionService GufoDecisionService;

/* The modality of a decision launch's GufoServeHost. */
typedef struct GufoDecisionLaunch {
  /* Longest complete prompt of the runner that open_runner loaded: the command
   * line's --context, or the model's own default. */
  size_t context_tokens;
} GufoDecisionLaunch;

/* `names` holds the primary name first, then the aliases; `runner_name`
 * replaces an empty primary name. Null after an internal failure. */
GufoDecisionService* gufo_decision_service_new(const GufoServeBytes* names,
                                               size_t name_count,
                                               GufoServeBytes runner_name);
/* No request is running or waiting. */
void gufo_decision_service_free(GufoDecisionService* service);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_DECISION_H */
