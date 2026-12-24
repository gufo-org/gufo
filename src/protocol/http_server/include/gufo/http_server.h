#ifndef GUFO_HTTP_SERVER_H_
#define GUFO_HTTP_SERVER_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GufoHttpServer GufoHttpServer;
typedef struct GufoHttpCancel GufoHttpCancel;
typedef struct GufoWsSession GufoWsSession;
typedef struct GufoLoadingResponder GufoLoadingResponder;

typedef struct GufoHttpSliceView {
  const uint8_t* data;
  size_t len;
} GufoHttpSliceView;

typedef void (*GufoHttpBytesSink)(void* context, const uint8_t* data,
                                  size_t len);

/* Passed to gufo_api_server_start (gufo/api.h). */
typedef struct GufoHttpServerConfig {
  const uint8_t* host;
  size_t host_len;
  int port;
  size_t max_request_body_bytes;
  size_t max_connections;
  uint64_t sse_heartbeat_interval_ms;
  int keep_alive;
  uint64_t keep_alive_idle_timeout_ms;
  size_t max_requests_per_connection;
  /* How long a client may leave a response unread, with every buffer full,
     before its connection fails and its handler's writes return 0. Any
     progress restarts it. 0 selects the transport's default, 120 s. */
  uint64_t write_stall_timeout_ms;
} GufoHttpServerConfig;

/* Returns 1 if host is a valid numeric IPv4 or IPv6 literal (with optional
   %<scope> on IPv6), 0 otherwise. */
int gufo_http_is_listen_address(const uint8_t* host, size_t host_len);

/* Returns the bound port (useful when config->port == 0). */
int gufo_http_server_port(const GufoHttpServer* server);

/* Blocks serving connections until gufo_http_server_stop is called.
   Returns 0 on normal shutdown, -1 on internal error. */
int gufo_http_server_run(GufoHttpServer* server);

/* Signals the server to stop accepting and shuts down active connections.
   Safe to call from any thread. */
void gufo_http_server_stop(GufoHttpServer* server);

/* Frees the server handle. Calls stop if not already stopped. */
void gufo_http_server_free(GufoHttpServer* server);

/* Returns 1 if the client has disconnected or the request was cancelled. */
int gufo_http_cancel_is_cancelled(const GufoHttpCancel* cancel);
/* Keep a cancellation flag beyond the handler call. Null is a no-op. */
const GufoHttpCancel* gufo_http_cancel_retain(const GufoHttpCancel* cancel);
void gufo_http_cancel_release(const GufoHttpCancel* cancel);

/* Whether the session has ended or its client has left. */
int gufo_ws_session_is_closed(const GufoWsSession* session);

/* LoadingResponder: best-effort 503 responder while a model loads.
   Returns NULL if port <= 0 or the address cannot be bound. */
GufoLoadingResponder* gufo_loading_responder_start(const uint8_t* host,
                                                   size_t host_len, int port);
void gufo_loading_responder_set_progress(GufoLoadingResponder* responder,
                                         double progress,
                                         const uint8_t* message,
                                         size_t message_len);
void gufo_loading_responder_stop(GufoLoadingResponder* responder);
void gufo_loading_responder_free(GufoLoadingResponder* responder);

#ifdef __cplusplus
}
#endif

#endif  // GUFO_HTTP_SERVER_H_
