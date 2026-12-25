#ifndef GUFO_SERVE_HOST_H
#define GUFO_SERVE_HOST_H

/* What a `gufo serve` launcher written in Rust needs from the C++ server
 * around it (ServeLaunchContext): the provider options, the checks and
 * process setup every modality shares, the model runner, stderr and the model
 * load log. A GufoServeLaunch or a launcher's own function takes it. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GufoServeBytes {
  const uint8_t* data;
  size_t len;
} GufoServeBytes;

typedef void (*GufoServeWriteFn)(void* context, const uint8_t* data,
                                 size_t len);

typedef enum GufoServeOpen {
  GUFO_SERVE_OPENED = 0,
  /* The model cannot run. */
  GUFO_SERVE_REFUSED = 1,
  /* The load threw a std::exception. */
  GUFO_SERVE_THREW = 2,
} GufoServeOpen;

/* A launcher's exit statuses below zero are instructions to the host, never
 * the exit code of a process.
 * RETHROW: it ends with the exception of a callback, which the host rethrows,
 * or with a bug of its own. */
#define GUFO_SERVE_EXIT_RETHROW (-1)
/* A usage error, status 2, after which the front end prints the usage. */
#define GUFO_SERVE_EXIT_USAGE_HELP (-2)

/* The callbacks run on the launching thread, during the launch only, and are
 * noexcept. The host keeps an exception, returns the failure value, and
 * rethrows once the launcher returned. */
typedef struct GufoServeHost {
  void* context;
  /* Parses the provider options of the command line and keeps them for the
   * runner; false after reporting a usage error. */
  bool (*parse_provider_options)(void* context);
  /* ServeLaunchContext::PrepareServerOptions; false after reporting a usage
   * error. */
  bool (*prepare_server)(void* context, GufoServeBytes subcommand);
  /* The launch ends once every check that needs no model file passed. */
  bool (*check_only)(void* context);
  /* Writes one line to stderr. */
  void (*print_error)(void* context, GufoServeBytes line);
  /* Logs event=load_started. Without a load_completed the host logs
   * event=load_failed once the launcher returned. */
  void (*load_started)(void* context, GufoServeBytes kind,
                       GufoServeBytes artifact);
  /* Loads the runner of `model` and keeps it. Writes the runner's own model
   * name when it opened, else the reason. */
  GufoServeOpen (*open_runner)(void* context, GufoServeBytes model,
                               GufoServeWriteFn write, void* write_ctx);
  /* Logs event=load_completed with `details`; `gpu_loaded` is false when the
   * weights load later. */
  void (*load_completed)(void* context, GufoServeBytes details,
                         bool gpu_loaded);
  /* What only this modality's launch needs, as its header says, or null. */
  const void* modality;
} GufoServeHost;

/* A launch whose Rust caller owns the service it starts. */
typedef struct GufoServeLaunch {
  void* context;
  /* Runs the launch, once. Sets `service` when the server should start, to
   * the type its modality has; otherwise returns the exit status after the
   * error was reported. */
  int32_t (*launch)(void* context, const GufoServeHost* host,
                    const void** service);
  /* Drops the service: no request runs any more, and the runner is still
   * loaded. */
  void (*release)(void* context);
} GufoServeLaunch;

/* The server options every modality shares. */
typedef struct GufoServeServerOptions {
  GufoServeBytes host;
  int32_t port;
  /* gufo::server::LogLevel, or -1 without --log-level. */
  int32_t log_level;
  uint64_t session_count;
  uint64_t max_connections;
  uint64_t max_request_bytes;
  bool verbose;
} GufoServeServerOptions;

/* Checks the options. Returns the gufo::server::LogLevel to log at and writes
 * the log line of the options, or returns -1 and writes what is wrong with
 * them. -2 on a bug, without a call of `write`. */
int32_t gufo_serve_check_options(const GufoServeServerOptions* options,
                                 GufoServeWriteFn write, void* write_ctx);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_SERVE_HOST_H */
