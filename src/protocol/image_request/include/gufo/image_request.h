#ifndef GUFO_IMAGE_REQUEST_H_
#define GUFO_IMAGE_REQUEST_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust image request decoder.
   src/serving/vision/image_service/cpp/image_service.cpp builds the
   ext::ImageRequest from what it reports, and answers its model and image
   calls, for the OpenAI and sdapi routes. */

typedef enum GufoImageDecode {
  GUFO_IMAGE_ACCEPTED = 0,
  /* The client sent a request the API rejects; reject was called once. */
  GUFO_IMAGE_REJECTED = 1,
  /* An allocation failed after the parse; the caller throws std::bad_alloc. */
  GUFO_IMAGE_NO_MEMORY = 2,
  /* A callback failed; the caller rethrows what it recorded. */
  GUFO_IMAGE_STOPPED = 3,
  /* The multipart parser could not reserve memory. */
  GUFO_IMAGE_MULTIPART_INTERNAL = 4,
  /* A caller bug (null pointer or callback, api out of range) or a decoder
     bug. */
  GUFO_IMAGE_INTERNAL = 5,
} GufoImageDecode;

typedef enum GufoImageApi {
  GUFO_IMAGE_API_GENERATION = 0, /* /v1/images/generations, JSON */
  GUFO_IMAGE_API_EDIT = 1,       /* /v1/images/edits, multipart */
  GUFO_IMAGE_API_TXT2IMG = 2,    /* /sdapi/v1/txt2img */
  GUFO_IMAGE_API_IMG2IMG = 3,    /* /sdapi/v1/img2img */
} GufoImageApi;

typedef enum GufoImageSource {
  GUFO_IMAGE_UPLOAD = 0, /* raw form bytes; appended to the images */
  GUFO_IMAGE_INLINE = 1, /* base64 or data URL text; the init image */
  /* The mask of an edit (raw form bytes; transparent repaints) or of img2img
     (base64 or data URL text; white repaints). */
  GUFO_IMAGE_MASK_UPLOAD = 2,
  GUFO_IMAGE_MASK_INLINE = 3,
} GufoImageSource;

/* A byte range; data may be null only when len is 0. */
typedef struct GufoImageText {
  const uint8_t* data;
  size_t len;
} GufoImageText;

/* In: loras().files[i].first and, for sdapi, LoraListings()[i].path (paths
   may be null otherwise); valid during the call. */
typedef struct GufoImageLoras {
  const GufoImageText* names;
  const GufoImageText* paths;
  size_t count;
} GufoImageLoras;

/* What to decode; every range is valid during the call. */
typedef struct GufoImageRequest {
  int32_t api;                /* GufoImageApi */
  GufoImageText content_type; /* read for GUFO_IMAGE_API_EDIT only */
  GufoImageText body;
  GufoImageLoras loras;
} GufoImageRequest;

/* In: the ext::ImageRequest defaults. Out, on GUFO_IMAGE_ACCEPTED only.
   Flags are 0 or 1. */
typedef struct GufoImageOptions {
  int32_t width;         /* in and out */
  int32_t height;        /* in and out */
  int32_t steps;         /* out; 0 selects the checkpoint default */
  uint64_t seed;         /* out unless random_seed */
  double strength;       /* in and out */
  double guidance_scale; /* out when has_guidance; the caller narrows it */
  size_t count;          /* out: n or batch_size */
  uint8_t has_guidance;
  uint8_t random_seed;      /* the caller draws the seed */
  uint8_t default_loras;    /* the caller applies loras().defaults */
  uint8_t init_from_upload; /* the first upload is the init image */
  uint8_t background;       /* ext::ImageBackground; the caller checks it */
  uint8_t mask_invert;      /* the caller inverts the img2img mask */
} GufoImageOptions;

/* An index into GufoImageLoras and its scale; the caller narrows it. */
typedef struct GufoImageLora {
  size_t index;
  double scale;
} GufoImageLora;

/* Borrowed from the body; valid during accept only. */
typedef struct GufoImageAccepted {
  GufoImageText prompt;
  GufoImageText negative_prompt;
  const GufoImageLora* loras;
  size_t lora_count;
} GufoImageAccepted;

/* Every callback is noexcept and gets the decode's context. */
typedef struct GufoImageHost {
  /* OpenAI only, with a given model. 1 served, 0 not, else failed. */
  int (*serves_model)(void* context, const uint8_t* name, size_t len);
  /* Decodes one image (GufoImageSource) and reports its size. 0 loaded (the
     caller keeps it, in call order); 1 inline text that is not base64;
     anything else failed. A mask comes at most once per request. */
  int (*load_image)(void* context, int32_t source, const uint8_t* bytes,
                    size_t len, int32_t* width, int32_t* height);
  /* Only after the whole body is accepted. 0 ok, anything else failed. */
  int (*accept)(void* context, const GufoImageAccepted* accepted);
  /* 400, or 404 for a model the service does not serve; the message may
     hold non-UTF-8 form field names. */
  void (*reject)(void* context, int32_t status, const uint8_t* message,
                 size_t len);
} GufoImageHost;

/* Decodes request->body for request->api, reporting through host. */
GufoImageDecode gufo_image_decode(const GufoImageRequest* request,
                                  GufoImageOptions* options,
                                  const GufoImageHost* host, void* context);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_IMAGE_REQUEST_H_ */
