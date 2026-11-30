#ifndef GUFO_HTTP_CLIENT_H_
#define GUFO_HTTP_CLIENT_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust HTTP/1.1 client (hyper and rustls); see
   src/eval/http_client.cpp. data may be NULL only when len is 0. */
typedef struct {
  const uint8_t* data;
  size_t len;
} GufoHttpBytes;
typedef struct {
  GufoHttpBytes name, value;
} GufoHttpHeader;
#define GUFO_HTTP_GET 0u
#define GUFO_HTTP_POST 1u
#define GUFO_HTTP_OK 0
#define GUFO_HTTP_FAILED 1          /* *error_code names the failure */
#define GUFO_HTTP_CALLBACK_FAILED 2 /* the sink returned nonzero */

typedef struct {
  uint32_t method;
  GufoHttpBytes url; /* absolute http:// or https:// */
  const GufoHttpHeader* headers;
  size_t header_count;
  GufoHttpBytes body;          /* POST only */
  uint64_t connect_timeout_ms; /* > 0; resolve + TCP + proxy + TLS */
  uint64_t total_timeout_ms;   /* > 0; from the call's start */
  uint64_t max_body_bytes;
} GufoHttpRequest;
/* Borrowed bytes, valid for the call; nonzero aborts the transfer. */
typedef int (*GufoHttpBodySink)(void* context, const uint8_t* data, size_t len);
/* Reads proxies from the environment. Follows no redirects.
   *status_code is set only on GUFO_HTTP_OK. *error_code is set on
   GUFO_HTTP_FAILED to a static NUL-terminated name, for example
   "request_timeout"; it is never freed. */
int32_t gufo_http_fetch(const GufoHttpRequest* request, GufoHttpBodySink sink,
                        void* context, uint16_t* status_code,
                        const char** error_code);

#ifdef __cplusplus
}
#endif

#endif
