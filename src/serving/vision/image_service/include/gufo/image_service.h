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

/* The service that `gufo serve image` holds while it runs. */
typedef struct GufoImageService GufoImageService;

/* ---- The model ----
 * The callbacks are noexcept. One that returns a GufoImageStatus passes the
 * message of a failure to `write`. */

typedef enum GufoImageStatus {
  GUFO_IMAGE_OK = 0,
  /* std::invalid_argument: the mistake of the client or the command line. */
  GUFO_IMAGE_INVALID = 1,
  GUFO_IMAGE_NO_GPU_MEMORY = 2,
  GUFO_IMAGE_FAILED = 3,
  /* Inline text that is not base64; only from `load`. */
  GUFO_IMAGE_NOT_BASE64 = 4,
  /* The device is lost, whatever the runner said; only from `run`. */
  GUFO_IMAGE_DEVICE_LOST = 5,
  /* An exception without a message. */
  GUFO_IMAGE_UNKNOWN = 6,
  /* The runner gave up because the client left; only from `run`. */
  GUFO_IMAGE_CANCELLED = 7,
} GufoImageStatus;

/* An adapter to apply, by name. */
typedef struct GufoImageLora {
  GufoServeBytes name;
  float scale;
} GufoImageLora;

/* ext::ImageLoraInfo; `format` is valid until the next callback. */
typedef struct GufoImageAdapterInfo {
  GufoServeBytes format;
  size_t targets;
  int32_t min_rank;
  int32_t max_rank;
} GufoImageAdapterInfo;

typedef void (*GufoImageLoraFn)(void* out, const GufoImageLora* lora);

/* An image request: its images, and what the runner made of them. */
typedef struct GufoImage GufoImage;

/* RGBA pixels, or one byte per pixel for a mask; they belong to the GufoImage
 * and stay until it is freed or the next image runs. */
typedef struct GufoImagePixels {
  int32_t width;
  int32_t height;
  uint8_t* data;
  size_t len;
} GufoImagePixels;

typedef enum GufoImageSource {
  GUFO_IMAGE_UPLOAD = 0, /* raw form bytes; appended to the images */
  GUFO_IMAGE_INLINE = 1, /* base64 or data URL text; the start image */
  /* The mask of an edit (raw form bytes; transparent repaints) or of img2img
   * (base64 or data URL text; white repaints). */
  GUFO_IMAGE_MASK_UPLOAD = 2,
  GUFO_IMAGE_MASK_INLINE = 3,
} GufoImageSource;

/* The values of a request besides its images. */
typedef struct GufoImageOptions {
  GufoServeBytes prompt;
  GufoServeBytes negative_prompt;
  int32_t width;
  int32_t height;
  int32_t steps;
  /* 0 auto, 1 opaque, 2 transparent. */
  uint32_t background;
  double strength;
  bool has_guidance;
  float guidance_scale;
  /* The first upload becomes the start image. */
  bool start_from_upload;
  const GufoImageLora* loras;
  size_t loras_len;
} GufoImageOptions;

typedef struct GufoImageMetrics {
  double prompt_ms;
  double denoise_ms;
  double vae_ms;
  double total_ms;
  double lora_ms;
  size_t resident_weight_bytes;
  int32_t steps;
  bool has_guidance;
  float guidance_scale;
} GufoImageMetrics;

/* Asks whether the client left, on any thread. The context is valid during
 * `run`, and beyond it while a reference that `retain` returned is not given
 * back to `release`. Both are NULL for a context that outlives every use. */
typedef struct GufoImageCancel {
  const void* context;
  int (*cancelled)(const void* context);
  const void* (*retain)(const void* context);
  void (*release)(const void* context);
} GufoImageCancel;

/* An adapter of --lora, with its --lora-sigmas (`sigmas_len` 0 without). */
typedef struct GufoImageAdapter {
  GufoServeBytes name;
  GufoServeBytes path;
  const float* sigmas;
  size_t sigmas_len;
  /* ext::ImageLoraSchedule::shift. */
  bool shift;
} GufoImageAdapter;

/* A loaded model. Requests call it from threads of their own; `run` never
 * overlaps itself. */
typedef struct GufoImageModel {
  void* context;
  /* ext::ImageCapabilities; `declared` is false for a runner without any. */
  bool declared;
  bool edits;
  bool transparent_background;
  bool guidance;
  bool image_to_image;
  bool inpainting;
  /* Registers an adapter, before any request. */
  int (*add_adapter)(void* context, const GufoImageAdapter* adapter,
                     GufoImageAdapterInfo* info, GufoServeWriteFn write,
                     void* write_ctx);
  /* Passes the adapters of the last image. */
  int (*active_loras)(void* context, GufoImageLoraFn lora, void* out,
                      GufoServeWriteFn write, void* write_ctx);
  /* Whether the runner lost its device. */
  bool (*lost)(void* context);
  /* NULL when out of memory. */
  GufoImage* (*image_new)(void);
  void (*image_free)(GufoImage* image);
  /* Decodes an image of a GufoImageSource kind and keeps it. */
  int (*load)(GufoImage* image, int32_t source, GufoServeBytes bytes,
              GufoImagePixels* pixels, GufoServeWriteFn write, void* write_ctx);
  /* Takes the values of the request, whose images are all loaded, and asks
   * the runner whether it accepts them. */
  int (*prepare)(void* context, GufoImage* image,
                 const GufoImageOptions* options, GufoServeWriteFn write,
                 void* write_ctx);
  /* Makes one image, with `prompt` in place of the request's unless empty. */
  int (*run)(void* context, GufoImage* image, uint64_t seed,
             GufoServeBytes prompt, GufoImageCancel cancel,
             GufoImagePixels* pixels, GufoImageMetrics* metrics,
             GufoServeWriteFn write, void* write_ctx);
} GufoImageModel;

/* ---- The host ---- */

/* The modality of the GufoServeHost of an image launch. Its context is valid
 * during the launch, the model until the service is gone. */
typedef struct GufoImageHost {
  void* context;
  /* Finds the provider of the model by its metadata alone and writes its ID. */
  int (*select_provider)(void* context, GufoServeWriteFn write,
                         void* write_ctx);
  /* Loads the model of the selected provider. */
  int (*open_model)(void* context, GufoImageModel* model,
                    GufoServeWriteFn write, void* write_ctx);
  void (*log)(GufoServeBytes line);
} GufoImageHost;

/* ---- For the runner ---- */

/* Fills `mask` with one byte per pixel of an RGBA image, 255 to repaint: an
 * OpenAI mask repaints transparent pixels (`alpha`), an A1111 mask white ones.
 * False when the lengths do not match. */
bool gufo_image_service_write_mask(GufoServeBytes rgba, bool alpha,
                                   uint8_t* mask, size_t mask_len);

/* ---- For tests ---- */

typedef struct GufoImageServiceOptions {
  const GufoServeBytes* names;
  size_t names_len;
  const GufoImageAdapter* adapters;
  size_t adapters_len;
  const GufoImageLora* defaults;
  size_t defaults_len;
  int32_t steps_default;
} GufoImageServiceOptions;

/* Opens the model of `host` and starts the service, as a launch does. Null
 * after writing why not; `status` receives the GufoImageStatus. */
GufoImageService* gufo_image_service_new(const GufoImageHost* host,
                                         const GufoImageServiceOptions* options,
                                         int32_t* status,
                                         GufoServeWriteFn write,
                                         void* write_ctx);
/* Runs the launch; the exit status, and the service unless it ended. */
int32_t gufo_image_service_launch(const GufoServeHost* host,
                                  GufoServeBytes model,
                                  const GufoImageServiceOptions* options,
                                  GufoImageService** service);
/* Null is a no-op. No request is running. */
void gufo_image_service_free(GufoImageService* service);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_IMAGE_SERVICE_H */
