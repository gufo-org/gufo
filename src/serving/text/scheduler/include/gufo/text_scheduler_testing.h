#ifndef GUFO_TEXT_SCHEDULER_TESTING_H
#define GUFO_TEXT_SCHEDULER_TESTING_H

/* TEST-ONLY. The product never links this: the exports exist only with the
 * cargo feature `test-interface`, which CMake enables with BUILD_TESTING.
 *
 * C++ tests read the text model's `/metrics` with it. */

#include <gufo/text_scheduler.h>
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Adds a request that did not run on a scheduler. */
void gufo_text_metrics_record(const GufoSchedulerNumbers* numbers);
/* Makes the series of sessions 0 to `count`, unless they exist. */
void gufo_text_metrics_slots(size_t count);
/* The families about shared session state and about host memory for prompts
 * are in the text only while shown. */
void gufo_text_metrics_show_shared_state(bool visible);
void gufo_text_metrics_show_prompt_state(bool visible);
/* For gufo/metrics.h; never freed. A series by its family and the value of its
 * label, empty without one; null when there is none. */
typedef struct GufoMetricsRegistry GufoMetricsRegistry;
typedef struct GufoMetricsCell GufoMetricsCell;
const GufoMetricsRegistry* gufo_text_metrics_registry(void);
const GufoMetricsCell* gufo_text_metrics_series(GufoSchedulerBytes family,
                                                GufoSchedulerBytes label);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_TEXT_SCHEDULER_TESTING_H */
