#ifndef GUFO_EMBEDDING_REQUEST_H_
#define GUFO_EMBEDDING_REQUEST_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust embedding request decoder. src/serving/api/
   embeddings_api.cpp builds the inputs from the parts it reports and answers
   its model and prompt lookups. */

typedef enum GufoEmbeddingDecode {
  GUFO_EMBEDDING_ACCEPTED = 0,
  /* The client sent a request the API rejects; reject was called once. */
  GUFO_EMBEDDING_REJECTED = 1,
  /* An allocation failed after parsing; the caller throws std::bad_alloc. */
  GUFO_EMBEDDING_NO_MEMORY = 2,
  /* A callback failed; the caller rethrows what it recorded. */
  GUFO_EMBEDDING_STOPPED = 3,
  /* A caller bug (null pointer or callback) or a decoder bug. */
  GUFO_EMBEDDING_INTERNAL = 4,
} GufoEmbeddingDecode;

/* ext::EmbeddingPart::Type, plus one spelling of an image. */
typedef enum GufoEmbeddingPart {
  GUFO_EMBEDDING_PART_TEXT = 0,
  GUFO_EMBEDDING_PART_IMAGE = 1,
  GUFO_EMBEDDING_PART_AUDIO = 2,
  GUFO_EMBEDDING_PART_VIDEO = 3,
  /* A multimodal_data image: the caller prepends "data:image/jpeg;base64,". */
  GUFO_EMBEDDING_PART_JPEG_BASE64 = 4,
} GufoEmbeddingPart;

/* Limits the error messages spell out; the caller checks each against ext::. */
#define GUFO_EMBEDDING_MAX_IMAGES 32
#define GUFO_EMBEDDING_MAX_AUDIO 32
#define GUFO_EMBEDDING_MAX_VIDEOS 32
#define GUFO_EMBEDDING_MAX_IMAGE_SOFT_TOKENS 1120

/* In: the route and the ext::EmbeddingRequestOptions defaults. Out, on
   GUFO_EMBEDDING_ACCEPTED only: the decoded values. Flags are 0 or 1. */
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

/* Every callback is noexcept and gets the decode's context. */
typedef struct GufoEmbeddingHost {
  /* 1 served, 0 not served, anything else failed. */
  int (*serves_model)(void* context, const uint8_t* name, size_t len);
  /* 1 with the prefix (valid until the decode returns), 0 for an unknown
     name, anything else failed. */
  int (*prompt)(void* context, const uint8_t* name, size_t len,
                const uint8_t** prefix, size_t* prefix_len);
  /* Only after the whole body is accepted: input starts the next input and
     part appends to it. 0 ok, anything else failed. */
  int (*input)(void* context);
  int (*part)(void* context, GufoEmbeddingPart type, const uint8_t* value,
              size_t len);
  /* The rejection: its HTTP status, OpenAI error code and message. */
  void (*reject)(void* context, int32_t status, const uint8_t* code,
                 size_t code_len, const uint8_t* message, size_t message_len);
} GufoEmbeddingHost;

/* Decodes a POST /v1/embeddings, /embeddings or /embedding body. A server
   default prompt (default_prompt_name, empty for none) applies when the body
   names none. Byte ranges may be null only when their length is 0. */
GufoEmbeddingDecode gufo_embedding_decode(const uint8_t* body, size_t len,
                                          const uint8_t* default_prompt_name,
                                          size_t default_prompt_name_len,
                                          GufoEmbeddingOptions* options,
                                          const GufoEmbeddingHost* host,
                                          void* context);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_EMBEDDING_REQUEST_H_ */
