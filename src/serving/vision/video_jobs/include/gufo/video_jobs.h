#ifndef GUFO_VIDEO_JOBS_H
#define GUFO_VIDEO_JOBS_H

/* The MiniMax H3 video job service of `gufo serve video`, and its launch:
 * admission, the queue and its one worker, job statuses, cancellation and
 * deletion, TTL expiry, restart recovery and the job directories. The caller
 * keeps the model: it runs the generation, answers for the provider, and owns
 * each job's prompt and parameters as an opaque payload. */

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
  /* The request's references, in its order. */
  const GufoVideoJobsBytes* reference_paths;
  size_t reference_count;
  /* Reports the progress of `phase`, and whether the job was cancelled;
   * call them with `job`, on any thread, while `generate` runs. */
  void (*progress)(const void* job, const uint8_t* phase, size_t phase_len,
                   int32_t completed, int32_t total);
  bool (*cancelled)(const void* job);
  const void* job;
} GufoVideoJobGeneration;

/* The parameters of a preset, valid for the call. */
typedef void (*GufoVideoParametersFn)(void* out,
                                      const GufoVideoParameters* parameters);

/* The provider of the model, on any thread. The calls that take `message`
 * return 1 with their result, 0 after passing the provider's reason to refuse
 * the request to `message`, and -1 after passing the message of an exception
 * to it. */
typedef struct GufoVideoProvider {
  int (*preset)(GufoVideoJobsBytes name, GufoVideoParametersFn parameters,
                GufoVideoJobsBytesFn message, void* out);
  /* The frames a requested duration generates. */
  int (*duration_frames)(GufoVideoJobsBytes seconds, int32_t* frames,
                         GufoVideoJobsBytesFn message, void* out);
  int (*validate)(const GufoVideoParameters* parameters,
                  GufoVideoJobsBytesFn message, void* out);
  /* Passes the bytes of an image data URL to `bytes`. Returns 1, 0 when it
   * cannot be read, or -1 after passing a message to `error`. */
  int (*read_image_url)(GufoVideoJobsBytes url, GufoVideoJobsBytesFn bytes,
                        GufoVideoJobsBytesFn error, void* out);
  /* The same for a data URL of an image, a video or an audio file. */
  int (*read_reference_url)(GufoVideoJobsBytes url, GufoVideoJobsBytesFn bytes,
                            GufoVideoJobsBytesFn error, void* out);
  bool (*is_image)(GufoVideoJobsBytes bytes);
  /* What the model needs to run a job; the service owns it and releases it.
   * NULL after passing a message to `error`. */
  void* (*payload)(GufoVideoJobsBytes prompt,
                   const GufoVideoParameters* parameters, uint64_t seed,
                   GufoVideoJobsBytesFn error, void* out);
} GufoVideoProvider;

/* The model's side. Callbacks run on the calling thread or on the service's
 * worker, so they must be thread-safe; they must not call back into the
 * service. A callback that fails (returns false) ends the call that needed it
 * without effect; on the worker it fails the job. */
typedef struct GufoVideoJobsHost {
  void* context;
  GufoVideoProvider provider;
  /* For tests, and otherwise NULL for the clock and random IDs of the service.
   * Seconds since the Unix epoch; false when the clock failed. During a
   * call, a failed clock leaves the call without effect. */
  bool (*now)(void* context, int64_t* now);
  /* Writes a new job ID through `write`. */
  bool (*new_id)(void* context, GufoVideoJobsBytesFn write, void* write_ctx);
  /* Writes the job's parameters report (parameters.json). */
  bool (*parameters_json)(void* context, void* payload,
                          GufoVideoJobsBytesFn write, void* write_ctx);
  /* Whether the model can follow the job's references: 1, or 0 after passing
   * the reason to refuse the job to `message`; -1 when the call failed. A job
   * that names no length has `seconds`, NULL otherwise: it takes the length of
   * the references' sound, whose frames the payload then has. */
  int (*check_references)(void* context, void* payload,
                          const GufoVideoJobsBytes* paths, size_t count,
                          GufoVideoJobsBytesFn seconds, void* seconds_ctx,
                          GufoVideoJobsBytesFn message, void* message_ctx);
  /* Generates the job's output; on success writes its telemetry JSON
   * through `telemetry` (a job whose telemetry does not arrive fails as if
   * it could not be stored), on failure an error through `set_error`. The
   * prompt is not needed after the call. */
  bool (*generate)(void* context, void* payload,
                   const GufoVideoJobGeneration* generation,
                   GufoVideoJobsBytesFn telemetry, void* telemetry_ctx,
                   GufoVideoJobsBytesFn set_error, void* error_ctx);
  /* Whether a failed job left the device unusable; from any thread. */
  bool (*device_lost)(void* context);
  /* Wipes the job's prompt and frees it. */
  void (*release)(void* context, void* payload);
  /* `memory`: append the process memory status. */
  void (*log)(void* context, GufoVideoJobLogLevel level, const uint8_t* text,
              size_t len, bool memory);
} GufoVideoJobsHost;

/* The modality of the GufoServeHost of a video launch. Its context is valid
 * during the launch, the model until the service is gone. */
typedef struct GufoVideoHost {
  void* context;
  /* Opens the model, whose weights load with a job, and fills `model`; false
   * after writing why it cannot run. */
  bool (*open_model)(void* context, GufoVideoJobsHost* model,
                     GufoServeWriteFn write, void* write_ctx);
} GufoVideoHost;

/* ---- For tests ---- */

typedef struct GufoVideoJobsOptions {
  /* The job storage directory, bytes as in GufoVideoJobGeneration. */
  GufoVideoJobsBytes storage_root;
  size_t queue_capacity;
  int64_t artifact_ttl_seconds;
  /* Names a request may use beside those of the model. */
  const GufoServeBytes* aliases;
  size_t aliases_len;
  /* Whether the model runs with LoRAs, which the Turbo presets need. */
  bool loras;
} GufoVideoJobsOptions;

/* Writes the queued and running job counts (running is 0 or 1), read
 * without the service lock. False when `jobs` is null; either output may be
 * null. */
bool gufo_video_jobs_counts(const GufoVideoJobs* jobs, uint64_t* queued,
                            uint64_t* running);

/* Creates the storage directory, recovers the completed jobs in it and
 * starts the worker, as a launch does. Null on failure, with an error through
 * `set_error` (none for an internal failure). The host and its context must
 * outlive the service. */
GufoVideoJobs* gufo_video_jobs_new(const GufoVideoJobsOptions* options,
                                   const GufoVideoJobsHost* host,
                                   GufoVideoJobsBytesFn set_error,
                                   void* error_ctx);
/* Cancels the running job, drops the queued ones and waits for the worker.
 */
void gufo_video_jobs_free(GufoVideoJobs* jobs);

/* Runs the launch; the exit status, and the service unless it ended. */
int32_t gufo_video_jobs_launch(const GufoServeHost* host, GufoServeBytes model,
                               GufoServeBytes root, uint64_t ttl_seconds,
                               const GufoServeBytes* aliases,
                               size_t aliases_len, GufoVideoJobs** service);

#ifdef __cplusplus
}
#endif

#endif  // GUFO_VIDEO_JOBS_H
