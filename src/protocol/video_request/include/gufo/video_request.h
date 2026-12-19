#ifndef GUFO_VIDEO_REQUEST_H_
#define GUFO_VIDEO_REQUEST_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust video request decoder. src/serving/api/
   video_api.cpp answers its model and duration calls, then runs the
   provider's preset, output-format and keyframe checks on what it accepts. */

typedef enum GufoVideoDecode {
  GUFO_VIDEO_ACCEPTED = 0,
  /* The client sent a request the API rejects; reject was called once. */
  GUFO_VIDEO_REJECTED = 1,
  /* An allocation failed after the parse; the caller throws std::bad_alloc. */
  GUFO_VIDEO_NO_MEMORY = 2,
  /* A callback failed; the caller rethrows what it recorded. */
  GUFO_VIDEO_STOPPED = 3,
  /* The multipart parser could not reserve memory. */
  GUFO_VIDEO_MULTIPART_INTERNAL = 4,
  /* A caller bug (null pointer or callback) or a decoder bug. */
  GUFO_VIDEO_INTERNAL = 5,
} GufoVideoDecode;

typedef enum GufoVideoKeyframe {
  GUFO_VIDEO_KEYFRAME_NONE = 0,     /* member absent */
  GUFO_VIDEO_KEYFRAME_UPLOAD = 1,   /* file part; bytes are the upload */
  GUFO_VIDEO_KEYFRAME_DATA_URL = 2, /* string starting "data:"; bytes are it */
  GUFO_VIDEO_KEYFRAME_INVALID = 3,  /* any other value */
} GufoVideoKeyframe;

/* A byte range; data may be null only when len is 0. */
typedef struct GufoVideoText {
  const uint8_t* data;
  size_t len;
} GufoVideoText;

/* What to decode; both ranges are valid during the call. */
typedef struct GufoVideoRequest {
  GufoVideoText content_type; /* request.header("content-type") */
  GufoVideoText body;
} GufoVideoRequest;

/* Borrowed; valid during accept only. */
typedef struct GufoVideoAccepted {
  GufoVideoText model; /* normalized */
  GufoVideoText prompt, size, seconds, preset, output_format;
  GufoVideoText first_frame, last_frame; /* UPLOAD and DATA_URL only */
  uint64_t seed;
  int32_t duration_frames; /* from duration_frames */
  int32_t frames;          /* gufo.frames, or -1 */
  int32_t selected_frame;  /* gufo.selected_frame, or -1 */
  int32_t steps;           /* gufo.steps, or -1 */
  uint8_t first_frame_source, last_frame_source; /* GufoVideoKeyframe */
} GufoVideoAccepted;

/* Every callback is noexcept and gets the decode's context. */
typedef struct GufoVideoHost {
  /* 0 keeps the name, 1 maps it to "minimax-h3", anything else failed. */
  int (*normalize_model)(void* context, const uint8_t* name, size_t len);
  /* 0 and *frames; 1 and *error (valid until decode returns), which Rust
     rejects as 400 invalid_seconds; anything else failed. */
  int (*duration_frames)(void* context, const uint8_t* seconds, size_t len,
                         int32_t* frames, GufoVideoText* error);
  /* After the whole body is accepted. 0 ok, anything else failed. */
  int (*accept)(void* context, const GufoVideoAccepted* accepted);
  /* 400 or 415; C++ picks the reason phrase. */
  void (*reject)(void* context, int32_t status, const uint8_t* code,
                 size_t code_len, const uint8_t* message, size_t len);
} GufoVideoHost;

/* Decodes request->body, reporting through host. */
GufoVideoDecode gufo_video_decode(const GufoVideoRequest* request,
                                  const GufoVideoHost* host, void* context);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_VIDEO_REQUEST_H_ */
