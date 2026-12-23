#ifndef GUFO_IMAGE_SERVICE_H
#define GUFO_IMAGE_SERVICE_H

/* The image service of `gufo serve image`, and its launch. The caller keeps
 * the model runner, each request's images and the pixels the runner returns:
 * the service checks requests, admits one at a time to the model, composites
 * and encodes what the runner returned, and words errors and log lines.
 * Services are thread-safe; requests may overlap. */

#include <gufo/serve_host.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* core::kMaxImagePixels; the caller checks it. */
#define GUFO_IMAGE_SERVICE_MAX_PIXELS 33554432

typedef struct GufoImageService GufoImageService;

typedef enum GufoImageServiceStatus {
  GUFO_IMAGE_SERVICE_OK = 0,
  /* The client's or the command line's mistake; the reason was written. */
  GUFO_IMAGE_SERVICE_INVALID = 1,
  /* Any other failure; the reason was written. */
  GUFO_IMAGE_SERVICE_FAILED = 2,
  /* A callback failed; the caller rethrows its exception. */
  GUFO_IMAGE_SERVICE_RAISED = 3,
  /* A caller error or a bug in the service. */
  GUFO_IMAGE_SERVICE_INTERNAL = 4,
} GufoImageServiceStatus;

/* ext::ImageBackground. */
typedef enum GufoImageServiceBackground {
  GUFO_IMAGE_SERVICE_AUTO = 0,
  GUFO_IMAGE_SERVICE_OPAQUE = 1,
  GUFO_IMAGE_SERVICE_TRANSPARENT = 2,
} GufoImageServiceBackground;

/* An RGBA image, or a mask of one byte per pixel. */
typedef struct GufoImageServicePixels {
  int32_t width;
  int32_t height;
  GufoServeBytes bytes;
} GufoImageServicePixels;

/* An adapter to apply, by name. */
typedef struct GufoImageServiceLora {
  GufoServeBytes name;
  float scale;
} GufoImageServiceLora;

/* An ext::ImageRequest; every range is valid for the call. */
typedef struct GufoImageServiceRequest {
  GufoServeBytes prompt;
  GufoServeBytes negative_prompt;
  int32_t width;
  int32_t height;
  int32_t steps;
  uint64_t seed;
  GufoImageServiceBackground background;
  double strength;
  bool has_guidance_scale;
  float guidance_scale;
  const GufoImageServicePixels* images;
  size_t image_count;
  const GufoImageServicePixels* init_image; /* null: none */
  const GufoImageServicePixels* mask;       /* null: none */
  const GufoImageServiceLora* loras;
  size_t lora_count;
} GufoImageServiceRequest;

/* An adapter to register: its name, the last component of its path, and the
 * path with forward slashes. */
typedef struct GufoImageServiceAdapter {
  GufoServeBytes name;
  GufoServeBytes file;
  GufoServeBytes path;
} GufoImageServiceAdapter;

/* The adapters of a server and the ones a request gets by default. */
typedef struct GufoImageServiceAdapters {
  const GufoImageServiceAdapter* files;
  size_t file_count;
  const GufoImageServiceLora* defaults;
  size_t default_count;
} GufoImageServiceAdapters;

/* ext::ImageCapabilities; `declared` is false for a runner without any. */
typedef struct GufoImageServiceCapabilities {
  bool declared;
  bool edits;
  bool transparent_background;
  bool guidance;
  bool image_to_image;
  bool inpainting;
} GufoImageServiceCapabilities;

/* ext::ImageLoraInfo; `format` is valid until the next callback. */
typedef struct GufoImageServiceAdapterInfo {
  GufoServeBytes format;
  size_t targets;
  int32_t min_rank;
  int32_t max_rank;
} GufoImageServiceAdapterInfo;

/* The runner, while a service starts. The callbacks of this header run on
 * the calling thread, during the call only, and are noexcept; one that
 * returns bool answers false when it failed. */
typedef struct GufoImageServiceModel {
  void* context;
  bool (*capabilities)(void* context, GufoImageServiceCapabilities* out);
  /* Registers the adapter at `index`. */
  bool (*add_adapter)(void* context, size_t index,
                      GufoImageServiceAdapterInfo* out);
  void (*log)(void* context, GufoServeBytes line);
} GufoImageServiceModel;

/* ext::ImageMetrics. */
typedef struct GufoImageServiceMetrics {
  double prompt_ms;
  double denoise_ms;
  double vae_ms;
  double total_ms;
  double lora_ms;
  size_t resident_weight_bytes;
  int32_t steps;
  bool has_guidance_scale;
  float guidance_scale;
} GufoImageServiceMetrics;

/* The runner's image, valid until `image` takes its PNG or the call ends. The
 * service may write to its pixels. */
typedef struct GufoImageServiceRendered {
  int32_t width;
  int32_t height;
  uint8_t* rgba;
  size_t rgba_len;
  GufoImageServiceMetrics metrics;
} GufoImageServiceRendered;

/* The caller's side of one request. */
typedef struct GufoImageServiceJob {
  void* context;
  /* 1 when the client left, 0 when not, anything else failed. */
  int (*cancelled)(void* context);
  /* Generates one image with `seed`, and with `prompt` in place of the
   * request's when it is not empty. */
  bool (*run)(void* context, uint64_t seed, GufoServeBytes prompt,
              GufoImageServiceRendered* out);
  /* Takes the PNG of the image `run` returned last, and may free that image. */
  bool (*image)(void* context, uint64_t seed, GufoServeBytes png);
  void (*log)(void* context, GufoServeBytes line);
} GufoImageServiceJob;

/* In every call, `write` receives the reason of INVALID and FAILED. */

/* Checks adapter names and defaults; reads no file. */
GufoImageServiceStatus gufo_image_service_check_adapters(
    const GufoImageServiceAdapters* adapters, GufoServeWriteFn write,
    void* write_ctx);

/* The bounds every image API applies to a request. */
GufoImageServiceStatus gufo_image_service_check_request(
    const GufoImageServiceRequest* request, GufoServeWriteFn write,
    void* write_ctx);

/* The PNG of an RGBA image, through `write` as well. */
GufoImageServiceStatus gufo_image_service_encode_png(
    const GufoImageServicePixels* image, GufoServeWriteFn write,
    void* write_ctx);

/* Fills `mask`, one byte per pixel of `rgba`, with the pixels to repaint: the
 * transparent ones when `alpha`, else the white ones. False on a caller
 * error. */
bool gufo_image_service_write_mask(GufoServeBytes rgba, bool alpha,
                                   uint8_t* mask, size_t mask_len);

/* Starts a service into `service`, registering the adapters with the runner.
 * The first name is the primary one. */
GufoImageServiceStatus gufo_image_service_new(
    const GufoServeBytes* names, size_t name_count,
    const GufoImageServiceAdapters* adapters,
    const GufoImageServiceModel* model, GufoImageService** service,
    GufoServeWriteFn write, void* write_ctx);

/* Frees a service; null is a no-op. No request is running. */
void gufo_image_service_free(GufoImageService* handle);

/* Whether a request may ask for the model `name`. */
bool gufo_image_service_serves(const GufoImageService* service,
                               GufoServeBytes name);

/* Requests that wait for the model or hold it. */
size_t gufo_image_service_pending(const GufoImageService* service);

/* Writes the path and the display path of each adapter, one per call. */
bool gufo_image_service_listings(const GufoImageService* service,
                                 GufoServeWriteFn write, void* write_ctx);

/* Whether the model can do what `request` asks; the runner's own check comes
 * next. */
GufoImageServiceStatus gufo_image_service_check_capabilities(
    const GufoImageService* service, const GufoImageServiceRequest* request,
    GufoServeWriteFn write, void* write_ctx);

/* Waits for the model and calls `job->run` once. */
GufoImageServiceStatus gufo_image_service_run(
    const GufoImageService* service, const GufoImageServiceRequest* request,
    const GufoImageServiceJob* job, GufoServeWriteFn write, void* write_ctx);

/* Generates `count` images, the seed one higher for each, and logs each one
 * under `request_id` with `mode`. */
GufoImageServiceStatus gufo_image_service_generate(
    const GufoImageService* service, const GufoImageServiceRequest* request,
    size_t count, GufoServeBytes request_id, GufoServeBytes mode,
    const GufoImageServiceJob* job, GufoServeWriteFn write, void* write_ctx);

/* The command line of `gufo serve image`. */
typedef struct GufoImageServiceLaunch {
  GufoServeBytes model;
  GufoImageServiceAdapters adapters;
  void* select_context;
  /* Finds the provider of the model by its metadata alone. Returns a
   * GufoImageServiceStatus: OK with its ID written, INVALID or FAILED with
   * the reason written, or RAISED. */
  int (*select_provider)(void* select_context, GufoServeWriteFn write,
                         void* write_ctx);
} GufoImageServiceLaunch;

/* Launches the server's service, which the host's open_runner starts and
 * keeps, writing its model ID. True when it serves, else `exit_code` holds
 * the status. */
bool gufo_image_service_launch(const GufoServeHost* host,
                               const GufoImageServiceLaunch* launch,
                               int32_t* exit_code);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_IMAGE_SERVICE_H */
