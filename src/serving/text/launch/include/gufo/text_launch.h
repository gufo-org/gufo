#ifndef GUFO_TEXT_LAUNCH_H
#define GUFO_TEXT_LAUNCH_H

/* The launch of `gufo serve llm` (crate gufo-text-launch): the checks, their
 * order and what users read, and which step follows which. The model, the
 * port while it loads and the TP=2 pair stay in C++, behind GufoTextHost. */

#include <gufo/serve_host.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum GufoTextDrafter {
  GUFO_TEXT_DRAFTER_NONE = 0,
  GUFO_TEXT_DRAFTER_DFLASH = 1,
  GUFO_TEXT_DRAFTER_DSPARK = 2,
  GUFO_TEXT_DRAFTER_MTP = 3,
} GufoTextDrafter;

/* An option that may be left to the model. */
typedef enum GufoTextChoice {
  GUFO_TEXT_AUTO = 0,
  GUFO_TEXT_ON = 1,
  GUFO_TEXT_OFF = 2,
} GufoTextChoice;

typedef enum GufoTextEffort {
  GUFO_TEXT_EFFORT_AUTO = 0,
  GUFO_TEXT_EFFORT_MINIMAL = 1,
  GUFO_TEXT_EFFORT_LOW = 2,
  GUFO_TEXT_EFFORT_MEDIUM = 3,
  GUFO_TEXT_EFFORT_HIGH = 4,
  GUFO_TEXT_EFFORT_XHIGH = 5,
  GUFO_TEXT_EFFORT_MAX = 6,
} GufoTextEffort;

typedef struct GufoTextReasoning {
  GufoTextChoice enabled;
  GufoTextEffort effort;
  GufoTextChoice preserve_thinking;
  /* Tokens; -1 for no budget. */
  int64_t budget;
} GufoTextReasoning;

/* The options the launch decides on; the host applies the others itself. */
typedef struct GufoTextLaunch {
  GufoServeBytes model;
  const GufoServeBytes* served_names;
  size_t served_name_count;
  /* The HTTP server's. */
  GufoServeBytes host;
  int32_t port;
  size_t session_count;

  int64_t max_tokens;
  size_t max_pending_requests;
  size_t max_pending_requests_per_client;
  uint64_t request_timeout_ms;
  uint64_t stall_timeout_ms;
  size_t max_output_bytes;
  size_t max_buffered_output_bytes;
  size_t max_buffered_output_bytes_total;
  /* Whether --cache-disk was given. */
  bool cache_disk;
  size_t cache_disk_bytes;
  bool cache_events;
  bool log_progress;
  /* Empty when not given. */
  GufoServeBytes trace_path;

  /* As given: on, off or auto; auto or an effort; on, off or auto. */
  GufoServeBytes reasoning_mode;
  GufoServeBytes reasoning_effort;
  GufoServeBytes preserve_thinking;
  int64_t reasoning_budget;

  /* --speculative, or what the given draft models imply; may be empty. */
  GufoServeBytes speculative_backend;
  GufoServeBytes dflash_model_path;
  GufoServeBytes dspark_model_path;
  GufoServeBytes mtp_model_path;

  /* Deprecated options that were given. */
  bool prefill_chunk_given;
  bool draft_tokens_given;
  bool min_draft_tokens_given;
  bool draft_policy_given;

  /* Any LoRA option. */
  bool lora_given;

  /* TP=2. */
  bool tp_supported;
  uint32_t tp_world_size;
  uint32_t tp_rank;
  GufoServeBytes tp_bind;
  GufoServeBytes tp_peer;
  GufoServeBytes tp_token_file;
  GufoServeBytes tp_transport;
  GufoServeBytes tp_rdma_device;
  uint32_t tp_rdma_port;
  bool tp_gid_index_given;
  uint32_t tp_gid_index;
  /* Any --tp-* option other than --tp-world-size. */
  bool tp_options_given;
} GufoTextLaunch;

/* What a loaded model tells the launch. */
typedef struct GufoTextLoaded {
  uint32_t context_tokens;
  /* The model runs on HIP, so the load line reports its GPU memory. */
  bool uses_hip;
} GufoTextLoaded;

/* As in GufoServeHost, the callbacks run on the launching thread, during the
 * launch only, and are noexcept; the host rethrows the first exception and
 * runs nothing after it. They share the failure of the GufoServeHost they
 * are passed with. */
typedef struct GufoTextHost {
  void* context;
  /* Logs one line at WARN. */
  void (*warn)(void* context, GufoServeBytes component, GufoServeBytes text);
  /* Whether the log shows event lines at INFO. */
  bool (*logs_info)(void* context);
  /* Applies --cache-ram-reserve-bytes, before anything samples the host. */
  void (*reserve_host_memory)(void* context);
  /* Starts recording what GET /cache/events reports. */
  void (*record_cache_events)(void* context);
  /* Opens --trace; false with the reason. */
  bool (*open_trace)(void* context, GufoServeWriteFn write, void* write_ctx);
  /* Whether the default sampling options pass the check of a request. */
  bool (*sampling_valid)(void* context);
  /* Whether the model file carries an MTP block of its own. */
  bool (*has_own_mtp)(void* context);
  /* Reads a TP address, HOST:PORT; false when it is none. */
  bool (*split_tp_address)(void* context, GufoServeBytes address,
                           GufoServeWriteFn write_host, void* write_ctx,
                           uint16_t* port);
  /* The drafter the runner opens with. `off`: --speculative off. */
  void (*set_drafter)(void* context, GufoTextDrafter drafter, bool off,
                      GufoServeBytes model_path);
  /* Answers 503 `Loading model` on the server's port until stop_loading. */
  void (*start_loading)(void* context);
  void (*stop_loading)(void* context);
  /* Pairs this rank with its peer; false after reporting why. */
  bool (*pair)(void* context);
  /* Ends this rank's process at once after a failed load. */
  void (*fail_rank)(void* context);
  /* After open_runner opened: fills `loaded` and writes the fields the load
   * line has about speculation. */
  void (*describe)(void* context, GufoTextLoaded* loaded,
                   GufoServeWriteFn write, void* write_ctx);
  /* Rank 1: runs rank 0's model calls until the pair ends, then ends this
   * process. */
  void (*run_worker)(void* context);
  /* Rank 0: ends this process some time after the pair broke. */
  void (*watch_pair)(void* context);
  /* Gives the loaded model its served names and the defaults of requests,
   * and logs those. */
  void (*set_defaults)(void* context, const GufoTextReasoning* reasoning);
} GufoTextHost;

/* Launches `gufo serve llm`; true when it serves, else `exit_code` holds the
 * status. */
bool gufo_text_launch(const GufoServeHost* host, const GufoTextHost* text,
                      const GufoTextLaunch* options, int32_t* exit_code);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_TEXT_LAUNCH_H */
