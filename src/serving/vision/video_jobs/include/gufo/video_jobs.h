#ifndef GUFO_VIDEO_JOBS_H
#define GUFO_VIDEO_JOBS_H

/* The MiniMax H3 video job service: admission, the queue and its one
 * worker, job statuses, cancellation and deletion, TTL expiry, restart
 * recovery and the job directories. The host keeps the model: it runs the
 * generation and answers the provider's questions through
 * GufoVideoJobsHost, and owns each job's prompt and parameters as an
 * opaque payload. */

#include <gufo/serve_host.h>
#include <gufo/video_parameters.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GufoVideoJobs GufoVideoJobs;

typedef struct GufoVideoJobsBytes {
  const uint8_t* data;
  size_t len;
} GufoVideoJobsBytes;

/* The provider's answer about a requested duration. */
typedef enum GufoVideoJobDuration {
  GUFO_VIDEO_JOB_DURATION_KNOWN = 0,
  GUFO_VIDEO_JOB_DURATION_UNKNOWN = 1,
  /* The provider failed: nothing that depends on the answer changes. */
  GUFO_VIDEO_JOB_DURATION_FAILED = 2,
} GufoVideoJobDuration;

typedef enum GufoVideoJobLogLevel {
  GUFO_VIDEO_JOB_LOG_INFO = 0,
  GUFO_VIDEO_JOB_LOG_ERROR = 1,
} GufoVideoJobLogLevel;

typedef void (*GufoVideoJobsBytesFn)(void* context, const uint8_t* data,
                                     size_t len);

/* Where a generation writes; valid during GufoVideoJobsHost.generate. Paths
 * are native bytes on POSIX, UTF-8 on Windows; an empty path is none. */
typedef struct GufoVideoJobGeneration {
  GufoVideoJobsBytes output_path;
  GufoVideoJobsBytes frames_directory;
  GufoVideoJobsBytes first_frame_path;
  GufoVideoJobsBytes last_frame_path;
  /* Reports the progress of `phase`, and whether the job was cancelled;
   * call them with `job`, on any thread, while `generate` runs. */
  void (*progress)(const void* job, const uint8_t* phase, size_t phase_len,
                   int32_t completed, int32_t total);
  bool (*cancelled)(const void* job);
  const void* job;
} GufoVideoJobGeneration;

/* The host's side. Callbacks run on the calling thread or on the service's
 * worker, so they must be thread-safe; they must not call back into the
 * service. A callback that fails (returns false or FAILED) ends the call
 * that needed it without effect; on the worker it fails the job. */
typedef struct GufoVideoJobsHost {
  void* context;
  /* Seconds since the Unix epoch; false when the clock failed. During a
   * call, a failed clock leaves the call without effect. */
  bool (*now)(void* context, int64_t* now);
  /* Writes a new job ID through `write`. */
  bool (*new_id)(void* context, GufoVideoJobsBytesFn write, void* write_ctx);
  /* The frames a requested duration generates, in `frames` when KNOWN. */
  GufoVideoJobDuration (*duration_frames)(void* context, const uint8_t* seconds,
                                          size_t seconds_len, int32_t* frames);
  /* Writes the job's parameters report (parameters.json). */
  bool (*parameters_json)(void* context, void* payload,
                          GufoVideoJobsBytesFn write, void* write_ctx);
  /* Generates the job's output; on success writes its telemetry JSON
   * through `telemetry` (a job whose telemetry does not arrive fails as if
   * it could not be stored), on failure an error through `set_error`. The
   * prompt is not needed after the call. */
  bool (*generate)(void* context, void* payload,
                   const GufoVideoJobGeneration* generation,
                   GufoVideoJobsBytesFn telemetry, void* telemetry_ctx,
                   GufoVideoJobsBytesFn set_error, void* error_ctx);
  /* Wipes the job's prompt and frees it. */
  void (*release)(void* context, void* payload);
  /* `memory`: append the process memory status. */
  void (*log)(void* context, GufoVideoJobLogLevel level, const uint8_t* text,
              size_t len, bool memory);
} GufoVideoJobsHost;

typedef struct GufoVideoJobsOptions {
  /* The job storage directory, bytes as in GufoVideoJobGeneration. */
  GufoVideoJobsBytes storage_root;
  size_t queue_capacity;
  int64_t artifact_ttl_seconds;
} GufoVideoJobsOptions;

/* Whether `name` is a MiniMax H3 model name (minimax-h3 or a preset). */
bool gufo_video_jobs_known_model(const uint8_t* name, size_t len);

/* Writes the queued and running job counts (running is 0 or 1), read
 * without the service lock. False when `jobs` is null; either output may be
 * null. */
bool gufo_video_jobs_counts(const GufoVideoJobs* jobs, uint64_t* queued,
                            uint64_t* running);

/* Creates the storage directory, recovers the completed jobs in it and
 * starts the worker. Null on failure, with an error through `set_error`
 * (none for an internal failure). The host and its context must outlive
 * the service. */
GufoVideoJobs* gufo_video_jobs_new(const GufoVideoJobsOptions* options,
                                   const GufoVideoJobsHost* host,
                                   GufoVideoJobsBytesFn set_error,
                                   void* error_ctx);
/* Cancels the running job, drops the queued ones and waits for the worker.
 */
void gufo_video_jobs_free(GufoVideoJobs* jobs);

/* Launches `gufo serve video`: the host's open_runner starts and keeps the
 * service. True when it serves, else `exit_code` holds the status. */
bool gufo_video_jobs_launch(const GufoServeHost* host, GufoServeBytes model,
                            uint64_t ttl_seconds, int32_t* exit_code);

#ifdef __cplusplus
}
#endif

#endif  // GUFO_VIDEO_JOBS_H
