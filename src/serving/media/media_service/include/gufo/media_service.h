#ifndef GUFO_MEDIA_SERVICE_H_
#define GUFO_MEDIA_SERVICE_H_

/* The service behind `gufo serve audio-generation`, `frame-postprocess` and
 * `object-generation`. The serve command owns it: the jobs, the steps around
 * the model, the FFmpeg calls and the launch. C++ opens the model, runs its
 * calls and starts programs, which the service reaches through callbacks.
 *
 * Callbacks must not throw. Text and paths are bytes: paths are native on
 * POSIX and UTF-8 on Windows. Ranges a callback receives are valid during the
 * callback, and ranges it hands over until the next callback of the same
 * object, unless noted otherwise. */

#include <gufo/serve_host.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- What a model declares ---- */

typedef enum GufoMediaCapability {
  GUFO_MEDIA_AUDIO_GENERATION = 0,
  GUFO_MEDIA_FRAME_POSTPROCESS = 1,
  GUFO_MEDIA_OBJECT_GENERATION = 2,
} GufoMediaCapability;

typedef enum GufoMediaSupport {
  GUFO_MEDIA_UNSUPPORTED = 0,
  GUFO_MEDIA_OPTIONAL = 1,
  GUFO_MEDIA_REQUIRED = 2,
} GufoMediaSupport;

typedef enum GufoMediaOptionType {
  GUFO_MEDIA_BOOLEAN = 0,
  GUFO_MEDIA_INTEGER = 1,
  GUFO_MEDIA_NUMBER = 2,
  GUFO_MEDIA_STRING = 3,
  /* Declared by a model, and refused. */
  GUFO_MEDIA_PATH = 4,
} GufoMediaOptionType;

/* A request option: its declaration, or with the member of its kind set. */
typedef struct GufoMediaOption {
  GufoServeBytes name;
  uint32_t kind; /* GufoMediaOptionType */
  bool boolean;
  int64_t integer;
  double number;
  GufoServeBytes text;
} GufoMediaOption;

/* What a loaded model is and accepts; a field its capability does not have is
 * zero. */
typedef struct GufoMediaFacts {
  uint32_t capability;        /* GufoMediaCapability */
  GufoServeBytes model_id;    /* its own, or empty */
  GufoServeBytes description; /* the `gufo` object of /v1/models */
  uint32_t prompt;            /* GufoMediaSupport, as the next three */
  uint32_t image;
  uint32_t video;
  uint32_t reference_audio;
  bool seed;
  bool steps;
  bool guidance;
  const GufoServeBytes* formats;
  size_t formats_len;
  const GufoMediaOption* options;
  size_t options_len;
  /* Frames; 0 means no bound. */
  bool interpolate;
  const int32_t* factors;
  size_t factors_len;
  int32_t max_width;
  int32_t max_height;
  int32_t max_times;
  /* Audio. An input video is sampled at `video_fps` within the size. */
  uint32_t sample_rate;
  uint32_t channels;
  bool plan_only;
  bool score_output;
  bool exact_duration;
  double video_fps;
  int32_t video_max_width;
  int32_t video_max_height;
} GufoMediaFacts;

/* ---- The model ---- */

typedef struct GufoMediaImage GufoMediaImage;
typedef struct GufoMediaAudio GufoMediaAudio;
/* A checked request with what the model needs to answer it. */
typedef struct GufoMediaWork GufoMediaWork;

/* What a callback that can fail returns. */
typedef enum GufoMediaStatus {
  GUFO_MEDIA_OK = 0,
  /* It wrote why, possibly nothing. */
  GUFO_MEDIA_FAILED = 1,
  /* It threw, and wrote what. */
  GUFO_MEDIA_RAISED = 2,
  /* As RAISED, with an exception that blames the request. */
  GUFO_MEDIA_RAISED_INVALID = 3,
} GufoMediaStatus;

/* Receives why a request is refused, once. */
typedef void (*GufoMediaRefuseFn)(void* out, int status, GufoServeBytes param,
                                  GufoServeBytes message, GufoServeBytes code);

/* A pointer is null for a field the request does not have. */
typedef struct GufoMediaAudioRequest {
  bool music; /* else sound effects */
  GufoServeBytes prompt;
  GufoServeBytes negative_prompt;
  GufoServeBytes lyrics;
  const GufoServeBytes* language;
  const double* bpm;
  const GufoServeBytes* key;
  const int32_t* beats_per_bar;
  const double* duration;
  GufoServeBytes score;
  GufoServeBytes score_format;
  bool plan_only;
  const float* guidance;
  const int32_t* steps;
  const uint64_t* seed;
  bool video; /* follows when the job runs */
  /* These two lose their contents to the request. */
  GufoMediaImage* image;
  GufoMediaAudio* reference_audio;
  const GufoMediaOption* options;
  size_t options_len;
} GufoMediaAudioRequest;

typedef struct GufoMediaObjectRequest {
  GufoServeBytes prompt;
  GufoMediaImage* image; /* loses its contents */
  const uint64_t* seed;
  const int32_t* steps;
  const float* guidance;
  GufoServeBytes format;
  const GufoMediaOption* options;
  size_t options_len;
} GufoMediaObjectRequest;

/* What a running model or program asks of its job, from any thread. In the
 * calls of a work it is the same one each time, valid until the work is freed;
 * for a program, during the call. */
typedef struct GufoMediaControl {
  const void* job;
  bool (*cancelled)(const void* job);
  /* Returns false once the job is cancelled. */
  bool (*progress)(const void* job, GufoServeBytes phase, uint64_t completed,
                   uint64_t total);
} GufoMediaControl;

typedef struct GufoMediaSamples {
  const float* data;
  size_t count;
  uint32_t sample_rate;
  uint32_t channels;
} GufoMediaSamples;

/* What an audio runner made; valid until its work is freed. */
typedef struct GufoMediaAudioResult {
  GufoMediaSamples samples;
  GufoServeBytes score;
  GufoServeBytes score_format;
  bool truncated;
  bool has_seed;
  uint64_t seed;
  GufoServeBytes telemetry; /* JSON; empty without any */
} GufoMediaAudioResult;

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

typedef struct GufoMediaObjectResult {
  GufoServeBytes data;
  bool has_seed;
  uint64_t seed;
  GufoServeBytes telemetry;
} GufoMediaObjectResult;

/* The loaded model; every callback is set. It serves one job or request at a
 * time; the functions that make a work, `device_lost` and the decoders are
 * called meanwhile. */
typedef struct GufoMediaModel {
  void* context;
  bool (*device_lost)(void* context);

  /* The decoders return null after writing why. */
  GufoMediaImage* (*decode_image)(GufoServeBytes bytes, int32_t* width,
                                  int32_t* height, GufoServeWriteFn set_error,
                                  void* error_ctx);
  void (*image_free)(GufoMediaImage* image);
  GufoMediaAudio* (*decode_audio)(GufoServeBytes bytes,
                                  GufoServeWriteFn set_error, void* error_ctx);
  void (*audio_free)(GufoMediaAudio* audio);

  /* The next three check a request and return null after a refusal. */
  GufoMediaWork* (*audio_new)(void* context,
                              const GufoMediaAudioRequest* request,
                              GufoMediaRefuseFn refuse, void* out);
  /* `image`, when there is one, is the current frame. It stays the caller's,
   * and valid until the work is freed. */
  GufoMediaWork* (*frames_new)(void* context, const GufoMediaImage* image,
                               const GufoMediaOption* options,
                               size_t options_len, GufoMediaRefuseFn refuse,
                               void* out);
  GufoMediaWork* (*object_new)(void* context,
                               const GufoMediaObjectRequest* request,
                               GufoMediaRefuseFn refuse, void* out);
  void (*work_free)(GufoMediaWork* work);

  /* The bytes of the next frame, four per pixel: of an audio request's video,
   * or the current frame. Null on failure. */
  uint8_t* (*frame)(GufoMediaWork* work, int32_t width, int32_t height);

  /* The rest returns a GufoMediaStatus. */

  /* Ends the video of an audio request, which keeps its first `frames`. */
  int (*end_video)(GufoMediaWork* work, double fps, size_t frames,
                   GufoServeWriteFn set_error, void* error_ctx);
  int (*set_duration)(GufoMediaWork* work, double seconds,
                      GufoServeWriteFn set_error, void* error_ctx);
  int (*generate_audio)(GufoMediaWork* work, const GufoMediaControl* control,
                        GufoMediaAudioResult* result,
                        GufoServeWriteFn set_error, void* error_ctx);
  int (*prepare)(GufoMediaWork* work, int32_t width, int32_t height,
                 GufoServeWriteFn set_error, void* error_ctx);
  /* The current frame, scaled. */
  int (*upscale)(GufoMediaWork* work, int32_t factor,
                 const GufoMediaControl* control, GufoMediaFrame* output,
                 GufoServeWriteFn set_error, void* error_ctx);
  /* The current frame becomes the previous one. */
  void (*advance)(GufoMediaWork* work);
  /* Frames between the previous and the current one. */
  int (*interpolate)(GufoMediaWork* work, const float* times, size_t count,
                     const GufoMediaControl* control,
                     const GufoMediaFrame** outputs, size_t* output_count,
                     GufoServeWriteFn set_error, void* error_ctx);
  /* The output frames of a conversion; valid until the work is freed. */
  int (*schedule)(GufoMediaWork* work, uint64_t frames, double source_fps,
                  double target_fps, const GufoMediaScheduled** entries,
                  size_t* count, GufoServeWriteFn set_error, void* error_ctx);
  int (*generate_object)(GufoMediaWork* work, const GufoMediaControl* control,
                         GufoMediaObjectResult* result,
                         GufoServeWriteFn set_error, void* error_ctx);
} GufoMediaModel;

/* ---- The host ---- */

/* How a step of the launch ended, after it wrote its result or the reason. */
typedef enum GufoMediaOpen {
  GUFO_MEDIA_OPENED = 0,
  /* No provider claims the model, or the options do not fit it. */
  GUFO_MEDIA_OPEN_INVALID = 1,
  GUFO_MEDIA_OPEN_FAILED = 2,
} GufoMediaOpen;

typedef void (*GufoMediaModelFn)(void* out, const GufoMediaFacts* facts,
                                 const GufoMediaModel* model);

/* FFmpeg, or FFprobe, run for a job. */
typedef struct GufoMediaProgram {
  bool probe;
  const GufoServeBytes* arguments;
  size_t count;
  /* The file it writes; a program that stops writing is ended. */
  GufoServeBytes output;
  const GufoMediaControl* control;
} GufoMediaProgram;

/* What GufoServeHost::modality is in a media launch; every callback is set. */
typedef struct GufoMediaHost {
  void* context;
  /* The next two return a GufoMediaOpen. This writes the provider's ID. */
  int (*select_provider)(void* context, GufoServeWriteFn write,
                         void* write_ctx);
  /* Loads the model and keeps it; `opened` receives it once. The callbacks
   * are valid until the service is dropped. */
  int (*open_model)(void* context, GufoMediaModelFn opened, void* out,
                    GufoServeWriteFn set_error, void* error_ctx);
  /* Creates the directory of the jobs and takes it for this process; null
   * after writing why not. */
  void* (*lock_root)(GufoServeBytes root, GufoServeWriteFn set_error,
                     void* error_ctx);
  void (*unlock_root)(void* lock);
  /* Writes a line of the job store to the log. */
  void (*log)(bool warning, GufoServeBytes line);
  /* Returns a GufoMediaStatus: FAILED when the program did not run or FFprobe
   * did not succeed, RAISED when the job was cancelled or the program stalled.
   * `status` receives its exit status, and `write` what FFprobe printed. */
  int (*run_program)(const GufoMediaProgram* program, int32_t* status,
                     GufoServeWriteFn write, void* write_ctx,
                     GufoServeWriteFn set_error, void* error_ctx);
} GufoMediaHost;

/* ---- For tests ---- */

typedef struct GufoMediaService GufoMediaService;

typedef struct GufoMediaServiceOptions {
  GufoServeBytes root;
  size_t queue_capacity;
  /* Seconds a finished job is kept. */
  int64_t ttl_seconds;
  const GufoServeBytes* names;
  size_t names_len;
  GufoServeBytes default_name;
  /* Of a video: frames, pixels of a frame, and pixels of all frames. */
  uint64_t max_frames;
  uint64_t max_frame_pixels;
  uint64_t max_total_pixels;
} GufoMediaServiceOptions;

/* Opens the model of `host` and starts the service, as a launch does. Null
 * after writing why not. */
GufoMediaService* gufo_media_service_new(const GufoMediaHost* host,
                                         const GufoMediaServiceOptions* options,
                                         GufoServeWriteFn set_error,
                                         void* error_ctx);
/* Runs the launch with the root, TTL and names of `options`; the exit status,
 * and the service unless the launch ended. */
int32_t gufo_media_service_launch(const GufoServeHost* host,
                                  uint32_t capability, GufoServeBytes model,
                                  const GufoMediaServiceOptions* options,
                                  GufoMediaService** service);
/* Cancels every job and waits for the running one. */
void gufo_media_service_free(GufoMediaService* service);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_MEDIA_SERVICE_H_ */
