#ifndef GUFO_EMBEDDING_REQUEST_H_
#define GUFO_EMBEDDING_REQUEST_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* What C++ shares with the Rust embedding request decoder: its limits and the
   options that src/serving/api/model_service_host.cpp passes both ways. */

/* Limits the error messages spell out; the caller checks each against ext::. */
#define GUFO_EMBEDDING_MAX_IMAGES 32
#define GUFO_EMBEDDING_MAX_AUDIO 32
#define GUFO_EMBEDDING_MAX_VIDEOS 32
#define GUFO_EMBEDDING_MAX_IMAGE_SOFT_TOKENS 1120

/* In: the route and the ext::EmbeddingRequestOptions defaults. Out: the
   decoded values. Flags are 0 or 1. */
typedef struct GufoEmbeddingOptions {
  /* In: the route takes llama.cpp's form; out: also set by `content`. */
  uint8_t native;
  uint8_t base64;
  uint8_t truncate;
  uint8_t video_timestamps;
  uint8_t video_truncate_overflow;
  uint32_t image_soft_tokens;
  uint32_t video_max_soft_tokens;
  /* 0: the model's full width. */
  uint64_t dimensions;
  uint64_t video_max_frames;
  double video_fps;
} GufoEmbeddingOptions;

#ifdef __cplusplus
}
#endif

#endif /* GUFO_EMBEDDING_REQUEST_H_ */
