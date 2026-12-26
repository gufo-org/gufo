#ifndef GUFO_EVAL_CLIENT_TESTING_H
#define GUFO_EVAL_CLIENT_TESTING_H

/* Test only: one request of the `gufo eval` client, for http_client_parity.
 * Exported with the cargo feature `test-interface` of gufo-rust, which CMake
 * enables with BUILD_TESTING. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* data may be null only when len is 0. */
typedef struct GufoEvalBytes {
  const uint8_t* data;
  size_t len;
} GufoEvalBytes;

typedef struct GufoEvalRequest {
  GufoEvalBytes base_url;
  GufoEvalBytes token; /* empty: none */
  GufoEvalBytes path;
  bool post; /* else GET, without the body */
  GufoEvalBytes body;
  uint64_t timeout_ms; /* > 0 */
} GufoEvalRequest;

typedef struct GufoEvalResult {
  bool transport_ok;
  uint16_t status_code;
  GufoEvalBytes body;
  GufoEvalBytes transport_code;
} GufoEvalResult;

/* The result is valid during the call. */
typedef void (*GufoEvalResultFn)(void* context, const GufoEvalResult* result);

/* Calls `done` once with the result; not at all for an invalid request. */
void gufo_eval_client_request(const GufoEvalRequest* request,
                              GufoEvalResultFn done, void* context);

#ifdef __cplusplus
}
#endif

#endif
