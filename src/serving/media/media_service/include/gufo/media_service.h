#ifndef GUFO_MEDIA_SERVICE_H_
#define GUFO_MEDIA_SERVICE_H_

/* The service behind `gufo serve audio-generation`, `frame-postprocess` and
 * `object-generation`: the job store, the steps around the model runner, the
 * FFmpeg calls and the launch. The runner, its inputs and results, and the
 * processes stay with the caller, which this library reaches through
 * callbacks.
 *
 * Callbacks must not throw. Text and paths are bytes: paths are native on
 * POSIX and UTF-8 on Windows. Ranges a callback receives are valid during the
 * callback, and ranges it hands over until the next callback of the same
 * context, unless noted otherwise. */

#include <gufo/serve_host.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Jobs ---- */

/* Jobs in memory, run one at a time by a worker thread, each with a directory
 * under the root. */
typedef struct GufoMediaJobs GufoMediaJobs;

typedef enum GufoMediaJobStatus {
  GUFO_MEDIA_JOB_QUEUED = 0,
  GUFO_MEDIA_JOB_IN_PROGRESS = 1,
  GUFO_MEDIA_JOB_COMPLETED = 2,
  GUFO_MEDIA_JOB_FAILED = 3,
  GUFO_MEDIA_JOB_CANCELLED = 4,
} GufoMediaJobStatus;

typedef enum GufoMediaJobResult {
  GUFO_MEDIA_JOB_OK = 0,
  GUFO_MEDIA_JOB_QUEUE_FULL = 1,
  GUFO_MEDIA_JOB_NOT_FOUND = 2,
  GUFO_MEDIA_JOB_NOT_READY = 3,
  /* The store still holds the ID. */
  GUFO_MEDIA_JOB_EXISTS = 4,
  GUFO_MEDIA_JOB_STAGE_FAILED = 5,
  GUFO_MEDIA_JOB_IO_ERROR = 6,
  /* An invalid argument, or the library failed. */
  GUFO_MEDIA_JOB_INTERNAL = 7,
} GufoMediaJobResult;

/* A file a job published. */
typedef struct GufoMediaJobFile {
  GufoServeBytes name;
  GufoServeBytes media_type;
} GufoMediaJobFile;

typedef struct GufoMediaJob {
  GufoServeBytes id;
  GufoServeBytes kind;
  GufoServeBytes model;
  GufoMediaJobStatus status;
  /* Unix seconds; 0 before the job ends. */
  int64_t created_at;
  int64_t completed_at;
  int64_t expires_at;
  GufoServeBytes phase;
  uint64_t completed;
  uint64_t total;
  GufoServeBytes error_code;
  GufoServeBytes error_message;
  const GufoMediaJobFile* files;
  size_t file_count;
  void* payload;
} GufoMediaJob;

/* The running job, as `run` sees it. The functions take `job` and may be
 * called from any thread until `run` returns. */
typedef struct GufoMediaJobRun {
  GufoServeBytes directory;
  const void* job;
  bool (*cancelled)(const void* job);
  /* Returns false once the job is cancelled. */
  bool (*progress)(const void* job, GufoServeBytes phase, uint64_t completed,
                   uint64_t total);
  /* Publishes a file of the directory when the job completes; without it the
   * file is removed. */
  void (*publish)(const void* job, GufoServeBytes name,
                  GufoServeBytes media_type);
  /* The error code should the job fail. */
  void (*set_error_code)(const void* job, GufoServeBytes code);
} GufoMediaJobRun;

/* Called from any thread, for as long as the store lives. */
typedef struct GufoMediaJobsHost {
  void* context;
  /* Unix seconds. */
  int64_t (*now)(void* context);
  /* Runs the job on the worker. Returns false after writing why, in one
   * piece. */
  bool (*run)(void* context, void* payload, const GufoMediaJobRun* run,
              GufoServeWriteFn set_error, void* error_ctx);
  /* Frees a payload; called once for each. */
  void (*release)(void* context, void* payload);
  void (*log)(void* context, bool warning, GufoServeBytes text);
  /* Writes the public fields of a payload as a JSON object, in one piece.
   * Returns false after writing why not. */
  bool (*metadata)(void* context, void* payload, GufoServeWriteFn write,
                   void* write_ctx);
} GufoMediaJobsHost;

typedef struct GufoMediaJobsOptions {
  /* An existing directory that no other store uses. */
  GufoServeBytes root;
  /* Queued jobs, not counting the running one. */
  size_t queue_capacity;
  /* Seconds a finished job is kept. */
  int64_t ttl_seconds;
} GufoMediaJobsOptions;

typedef struct GufoMediaJobRequest {
  /* Also the name of the job's directory. */
  GufoServeBytes id;
  GufoServeBytes kind;
  GufoServeBytes model;
  /* The store owns it from the call on, whatever the call returns. */
  void* payload;
  /* Puts the inputs into the new directory, before the job is queued. Null
   * when there are none. Returns false after writing why. */
  void* stage_context;
  bool (*stage)(void* stage_context, GufoServeBytes directory,
                GufoServeWriteFn set_error, void* error_ctx);
} GufoMediaJobRequest;

/* Receives a job; called at most once per call. */
typedef void (*GufoMediaJobFn)(void* context, const GufoMediaJob* job);
typedef void (*GufoMediaJobFileFn)(void* context, GufoServeBytes path,
                                   GufoServeBytes media_type, uint64_t bytes);

/* Removes the job directories an earlier store left under the root and starts
 * the worker. Null on failure. */
GufoMediaJobs* gufo_media_jobs_new(const GufoMediaJobsOptions* options,
                                   const GufoMediaJobsHost* host);
/* Cancels every job, waits for the running one and frees the store. No other
 * call may be running. */
void gufo_media_jobs_free(GufoMediaJobs* jobs);
/* Queues a job, or writes why not. */
GufoMediaJobResult gufo_media_jobs_create(GufoMediaJobs* jobs,
                                          const GufoMediaJobRequest* request,
                                          GufoMediaJobFn emit, void* emit_ctx,
                                          GufoServeWriteFn set_error,
                                          void* error_ctx);
GufoMediaJobResult gufo_media_jobs_get(GufoMediaJobs* jobs, GufoServeBytes id,
                                       GufoMediaJobFn emit, void* emit_ctx);
/* A file of a completed job. */
GufoMediaJobResult gufo_media_jobs_file(GufoMediaJobs* jobs, GufoServeBytes id,
                                        GufoServeBytes name,
                                        GufoMediaJobFileFn emit,
                                        void* emit_ctx);
/* Forgets the job and cancels it. A running job's directory goes once its
 * work returned. */
GufoMediaJobResult gufo_media_jobs_delete(GufoMediaJobs* jobs,
                                          GufoServeBytes id,
                                          GufoMediaJobFn emit, void* emit_ctx);
/* Waits until the job ended, `timeout_ms` passed or `stop`, polled at least
 * every 100 ms and null for never, returned true. */
GufoMediaJobResult gufo_media_jobs_wait(GufoMediaJobs* jobs, GufoServeBytes id,
                                        uint64_t timeout_ms, void* stop_ctx,
                                        bool (*stop)(void* stop_ctx),
                                        GufoMediaJobFn emit, void* emit_ctx);
/* Does not wait for other calls. A deleted job counts as running until its
 * work returned and its directory is gone. */
bool gufo_media_jobs_counts(const GufoMediaJobs* jobs, uint64_t* queued,
                            uint64_t* running);

/* ---- The work of a job ---- */

/* What a callback, or a call of this library, that can fail returns. */
typedef enum GufoMediaStatus {
  GUFO_MEDIA_OK = 0,
  /* It wrote why, possibly nothing. */
  GUFO_MEDIA_FAILED = 1,
  /* An exception the caller kept and rethrows. */
  GUFO_MEDIA_RAISED = 2,
} GufoMediaStatus;

/* One metadata member: `text`, or `number` when `is_number`. */
typedef struct GufoMediaMember {
  GufoServeBytes name;
  bool is_number;
  double number;
  GufoServeBytes text;
} GufoMediaMember;

/* The job whose work runs. */
typedef struct GufoMediaTask {
  void* context;
  GufoServeBytes directory;
  bool (*cancelled)(void* context);
  bool (*progress)(void* context, GufoServeBytes phase, uint64_t completed,
                   uint64_t total);
  void (*publish)(void* context, GufoServeBytes name,
                  GufoServeBytes media_type);
  void (*set_error_code)(void* context, GufoServeBytes code);
  void (*set_metadata)(void* context, const GufoMediaMember* members,
                       size_t count);
} GufoMediaTask;

typedef struct GufoMediaLimits {
  uint64_t max_frames;
  uint64_t max_frame_pixels;
  uint64_t max_total_pixels;
} GufoMediaLimits;

typedef struct GufoMediaDecodeOptions {
  /* 0 keeps the source rate, or that axis. */
  double fps;
  int32_t max_width;
  int32_t max_height;
  GufoMediaLimits limits;
} GufoMediaDecodeOptions;

typedef struct GufoMediaVideoInfo {
  int32_t width;
  int32_t height;
  double fps;
  uint64_t frames;
  bool has_audio;
} GufoMediaVideoInfo;

/* Video files to and from files of packed RGBA frames. The functions return a
 * GufoMediaStatus. */
typedef struct GufoMediaCodec {
  void* context;
  GufoMediaLimits limits;
  int (*decode)(void* context, GufoServeBytes input,
                const GufoMediaDecodeOptions* options, GufoServeBytes raw,
                GufoMediaVideoInfo* info, GufoServeWriteFn set_error,
                void* error_ctx);
  /* `audio_source` is empty for a silent video. */
  int (*encode)(void* context, GufoServeBytes raw, int32_t width,
                int32_t height, double fps, GufoServeBytes audio_source,
                GufoServeBytes output, GufoServeWriteFn set_error,
                void* error_ctx);
  int (*replace_audio)(void* context, GufoServeBytes video, GufoServeBytes wav,
                       GufoServeBytes output, GufoServeWriteFn set_error,
                       void* error_ctx);
} GufoMediaCodec;

/* The runner's turn: it serves one job or request at a time. */
typedef struct GufoMediaTurn {
  void* context;
  /* Waits for the runner; false when the request was cancelled meanwhile. */
  bool (*lock)(void* context);
  void (*unlock)(void* context);
} GufoMediaTurn;

typedef struct GufoMediaSamples {
  const float* data;
  size_t count;
  uint32_t sample_rate;
  uint32_t channels;
} GufoMediaSamples;

/* What an audio runner made; valid until the job's work returns. */
typedef struct GufoMediaAudioResult {
  GufoMediaSamples samples;
  GufoServeBytes score;
  GufoServeBytes score_format;
  bool truncated;
  bool has_seed;
  uint64_t seed;
} GufoMediaAudioResult;

/* An audio runner and its request. */
typedef struct GufoMediaAudio {
  GufoMediaTurn turn;
  /* A video was staged; it is sampled at `fps` within the size. */
  bool video_input;
  double fps;
  int32_t max_width;
  int32_t max_height;
  /* The request takes its duration from the video. */
  bool duration_from_video;
  bool plan_only;
  bool mp4;
  bool float32;
  /* The runner's own, for a result that has none. */
  uint32_t sample_rate;
  uint32_t channels;
  /* Appends a frame to the request's video and returns its bytes, four per
   * pixel; null on failure. */
  uint8_t* (*add_frame)(void* context, int32_t width, int32_t height);
  /* Ends the video, which keeps its first `frames` frames. */
  void (*end_video)(void* context, double fps, size_t frames);
  /* The next two return a GufoMediaStatus. */
  int (*set_duration)(void* context, double seconds, GufoServeWriteFn set_error,
                      void* error_ctx);
  int (*generate)(void* context, GufoMediaAudioResult* result,
                  GufoServeWriteFn set_error, void* error_ctx);
  /* Adds the runner's telemetry to the job's metadata. */
  void (*set_telemetry)(void* context);
} GufoMediaAudio;

typedef struct GufoMediaFrame {
  int32_t width;
  int32_t height;
  GufoServeBytes rgba;
} GufoMediaFrame;

/* An output frame: a source frame, or a time in (0, 1) after it. */
typedef struct GufoMediaScheduled {
  size_t index;
  float time;
} GufoMediaScheduled;

/* A frame runner with its request. */
typedef struct GufoMediaFrames {
  GufoMediaTurn turn;
  /* 0 means no bound. */
  int32_t max_width;
  int32_t max_height;
  int32_t max_times;
  /* The bytes of the current source frame, four per pixel; null on failure. */
  uint8_t* (*frame)(void* context, int32_t width, int32_t height);
  /* The current frame becomes the previous one. */
  void (*advance)(void* context);
  /* The next three return a GufoMediaStatus. */
  int (*prepare)(void* context, int32_t width, int32_t height,
                 GufoServeWriteFn set_error, void* error_ctx);
  /* The current frame, scaled. */
  int (*upscale)(void* context, int32_t factor, GufoMediaFrame* output,
                 GufoServeWriteFn set_error, void* error_ctx);
  /* Frames between the previous and the current one; `outputs` is valid until
   * the next call. */
  int (*interpolate)(void* context, const float* times, size_t count,
                     const GufoMediaFrame** outputs, size_t* output_count,
                     GufoServeWriteFn set_error, void* error_ctx);
  /* The output frames of a conversion; valid until the job's work returns.
   * Returns false on failure. */
  bool (*schedule)(void* context, uint64_t frames, double source_fps,
                   double target_fps, const GufoMediaScheduled** entries,
                   size_t* count);
} GufoMediaFrames;

typedef struct GufoMediaObjectResult {
  GufoServeBytes data;
  bool has_seed;
  uint64_t seed;
} GufoMediaObjectResult;

/* An object runner and its request. */
typedef struct GufoMediaObject {
  GufoMediaTurn turn;
  GufoServeBytes format;
  /* Returns a GufoMediaStatus. The result is valid until the job's work
   * returns. */
  int (*generate)(void* context, GufoMediaObjectResult* result,
                  GufoServeWriteFn set_error, void* error_ctx);
  void (*set_telemetry)(void* context);
} GufoMediaObject;

/* The next five return GUFO_MEDIA_FAILED after writing why; an empty reason
 * is the runner's. */
GufoMediaStatus gufo_media_run_audio(const GufoMediaTask* task,
                                     const GufoMediaCodec* codec,
                                     const GufoMediaAudio* audio,
                                     GufoServeWriteFn set_error,
                                     void* error_ctx);
GufoMediaStatus gufo_media_run_upscale(const GufoMediaTask* task,
                                       const GufoMediaCodec* codec,
                                       const GufoMediaFrames* frames,
                                       int32_t factor,
                                       GufoServeWriteFn set_error,
                                       void* error_ctx);
/* Exactly one of `fps` and `multiplier` is positive. */
GufoMediaStatus gufo_media_run_interpolate(const GufoMediaTask* task,
                                           const GufoMediaCodec* codec,
                                           const GufoMediaFrames* frames,
                                           double fps, double multiplier,
                                           GufoServeWriteFn set_error,
                                           void* error_ctx);
GufoMediaStatus gufo_media_run_object(const GufoMediaTask* task,
                                      const GufoMediaObject* object,
                                      GufoServeWriteFn set_error,
                                      void* error_ctx);
/* Scales one image, the current frame of `frames`, which keeps the output. */
GufoMediaStatus gufo_media_upscale_image(const GufoMediaFrames* frames,
                                         int32_t width, int32_t height,
                                         int32_t factor,
                                         GufoServeWriteFn set_error,
                                         void* error_ctx);

/* Writes a RIFF WAVE file of the samples, in pieces: PCM16, or IEEE float.
 * False for samples it cannot hold. */
bool gufo_media_encode_wav(const GufoMediaSamples* samples, bool float32,
                           GufoServeWriteFn write, void* write_ctx);

/* ---- FFmpeg ---- */

typedef struct GufoMediaPrograms {
  void* context;
  /* Runs FFmpeg and returns its exit status, or -1 after writing why it did
   * not run. */
  int (*ffmpeg)(void* context, const GufoServeBytes* arguments, size_t count,
                GufoServeWriteFn set_error, void* error_ctx);
  /* Runs FFprobe and writes what it printed. Returns false after writing why
   * it failed. */
  bool (*ffprobe)(void* context, const GufoServeBytes* arguments, size_t count,
                  GufoServeWriteFn write, void* write_ctx,
                  GufoServeWriteFn set_error, void* error_ctx);
} GufoMediaPrograms;

/* These write why they return false. */
bool gufo_media_ffmpeg_decode(const GufoMediaPrograms* programs,
                              GufoServeBytes input,
                              const GufoMediaDecodeOptions* options,
                              GufoServeBytes raw, GufoMediaVideoInfo* info,
                              GufoServeWriteFn set_error, void* error_ctx);
bool gufo_media_ffmpeg_encode(const GufoMediaPrograms* programs,
                              GufoServeBytes raw, int32_t width, int32_t height,
                              double fps, GufoServeBytes audio_source,
                              GufoServeBytes output, GufoServeWriteFn set_error,
                              void* error_ctx);
bool gufo_media_ffmpeg_replace_audio(const GufoMediaPrograms* programs,
                                     GufoServeBytes video, GufoServeBytes wav,
                                     GufoServeBytes output,
                                     GufoServeWriteFn set_error,
                                     void* error_ctx);

/* ---- Loading a model ---- */

typedef struct GufoMediaRequestOption {
  GufoServeBytes name;
  bool is_path;
} GufoMediaRequestOption;

/* These check what a runner declares and write what is wrong. */
bool gufo_media_check_options(const GufoMediaRequestOption* options,
                              size_t count, GufoServeWriteFn set_error,
                              void* error_ctx);
bool gufo_media_check_audio(uint32_t sample_rate, uint32_t channels,
                            bool plan_only, bool score_output,
                            GufoServeWriteFn set_error, void* error_ctx);
bool gufo_media_check_factors(const int32_t* factors, size_t count,
                              GufoServeWriteFn set_error, void* error_ctx);

typedef enum GufoMediaOpen {
  GUFO_MEDIA_OPEN_OK = 0,
  /* The provider or its options do not fit: a usage error. */
  GUFO_MEDIA_OPEN_INVALID = 1,
  GUFO_MEDIA_OPEN_FAILED = 2,
  /* The runner loaded, but the job store did not start. */
  GUFO_MEDIA_OPEN_NOT_READY = 3,
} GufoMediaOpen;

typedef struct GufoMediaLaunch {
  GufoServeBytes model;
  uint64_t ttl_seconds;
  /* For example "audio-generation". */
  GufoServeBytes subcommand;
  /* For example "audio_generation". */
  GufoServeBytes capability;
  void* context;
  /* Whether a job store could use the root now. Returns false after writing
   * why not. */
  bool (*check_root)(void* context, GufoServeWriteFn set_error,
                     void* error_ctx);
  /* Returns a GufoMediaOpen. Writes the provider that claims the model, or
   * why none does. */
  int (*select_provider)(void* context, GufoServeWriteFn write,
                         void* write_ctx);
  /* Returns a GufoMediaOpen. Loads the selected provider's runner, starts and
   * keeps the service, and writes the served model ID, or why it failed. */
  int (*open_service)(void* context, GufoServeWriteFn write, void* write_ctx);
} GufoMediaLaunch;

/* Runs the launch of a media subcommand; `open_runner` of `host` is not used.
 * True when the service runs, else false with the exit status in
 * `exit_code`. */
bool gufo_media_launch(const GufoServeHost* host, const GufoMediaLaunch* launch,
                       int32_t* exit_code);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_MEDIA_SERVICE_H_ */
