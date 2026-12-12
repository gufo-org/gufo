#ifndef GUFO_HTTP_CLIENT_H_
#define GUFO_HTTP_CLIENT_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust HTTP/1.1 client (hyper and rustls); Rust
   callers such as src/ext/extension_manager use the crate directly. data may
   be NULL only when len is 0. */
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
#define GUFO_HTTP_CALLBACK_FAILED 2 /* a callback returned nonzero */
#define GUFO_HTTP_DIRECT 1u         /* ignore the proxy variables */
#define GUFO_HTTP_HTTPS_ONLY 2u     /* refuse http://, also on a redirect */

typedef struct {
  uint16_t status;
  GufoHttpBytes url;             /* after redirects */
  const GufoHttpHeader* headers; /* lower-case names, grouped by name */
  size_t header_count;
} GufoHttpResponse;
/* Each callback gets the context passed to gufo_http_fetch; nonzero stops
   the transfer with GUFO_HTTP_CALLBACK_FAILED. Pointers are valid for the
   callback only. The head sink gets the final response before its body. */
typedef int (*GufoHttpHeadSink)(void* context,
                                const GufoHttpResponse* response);
/* Polled about once a second in every phase. */
typedef int (*GufoHttpCancelled)(void* context);
/* Nonzero allows connecting to address (4 or 16 bytes); scope_id is the
   IPv6 zone, else 0. Every resolved address of every hop is checked, also
   IP literals; with none allowed the call fails with "address_refused". */
typedef int (*GufoHttpAddressFilter)(void* context, const uint8_t* address,
                                     size_t len, uint32_t scope_id);

typedef struct {
  uint32_t method;
  GufoHttpBytes url; /* absolute http:// or https:// */
  const GufoHttpHeader* headers;
  size_t header_count;
  GufoHttpBytes body;          /* POST only */
  uint64_t connect_timeout_ms; /* > 0; resolve + TCP + proxy + TLS */
  uint64_t total_timeout_ms;   /* from the call's start; 0: no limit, only
                                  with low speed or cancelled set */
  uint64_t max_body_bytes;
  uint32_t flags;         /* GUFO_HTTP_* bits */
  uint32_t max_redirects; /* GET only; 0 returns a 3xx as the status */
  GufoHttpHeadSink head;  /* NULL: none */
  GufoHttpAddressFilter allow_address; /* NULL: any; needs GUFO_HTTP_DIRECT */
  /* Fails with "transfer_too_slow" when fewer than bytes * seconds arrive
     in any window of that many seconds, from the start; 0 seconds: off. */
  uint32_t low_speed_bytes, low_speed_seconds;
  GufoHttpCancelled cancelled; /* NULL: never */
} GufoHttpRequest;
typedef int (*GufoHttpBodySink)(void* context, const uint8_t* data, size_t len);
/* Reads proxies from the environment. Follows redirects as curl does:
   Authorization only while scheme, host and port match the first request.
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
