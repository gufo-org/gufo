#ifndef GUFO_MEDIA_URL_H_
#define GUFO_MEDIA_URL_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Reads the bytes behind an image, audio or video URL of a request: a base64
   data URL or a download from a public HTTPS address.
   src/formats/image/image.hpp wraps it for C++. data may be null only when len
   is 0. */

/* The most bytes one URL can yield. */
#define GUFO_MEDIA_URL_MAX_BYTES (20 * 1024 * 1024)

typedef struct GufoMediaUrlBytes {
  const uint8_t* data;
  size_t len;
} GufoMediaUrlBytes;

/* What the URL is read as: the media types a data URL may name. Audio and
   video also take base64 without a data URL header. */
typedef enum GufoMediaUrlKind {
  GUFO_MEDIA_URL_IMAGE = 0,
  GUFO_MEDIA_URL_AUDIO = 1,
  GUFO_MEDIA_URL_VIDEO = 2,
} GufoMediaUrlKind;

/* What the request may still read. */
typedef struct GufoMediaUrlBudget {
  /* False refuses every URL before it is looked at. */
  bool accepts_images;
  /* Reduced by the decoded bytes, and by downloaded bytes as they arrive, also
     when the download then fails. */
  size_t remaining_bytes;
  /* Until the request's deadline; 0 or less is past it. Not updated. */
  int64_t remaining_ms;
} GufoMediaUrlBudget;

typedef enum GufoMediaUrlStatus {
  GUFO_MEDIA_URL_OK = 0,
  /* The client's URL is refused or its download failed. */
  GUFO_MEDIA_URL_INVALID = 1,
  /* A caller bug (null pointer, unknown kind) or a bug in the reader. */
  GUFO_MEDIA_URL_INTERNAL = 2,
  GUFO_MEDIA_URL_NO_MEMORY = 3,
} GufoMediaUrlStatus;

/* Gets the media with GUFO_MEDIA_URL_OK, else the error message, which may
   hold any byte of the URL's media type. Valid for the call only. */
typedef void (*GufoMediaUrlSink)(void* context, GufoMediaUrlBytes bytes);

/* Calls sink once before it returns, except with GUFO_MEDIA_URL_NO_MEMORY or
   without a sink. Blocks for a download. */
GufoMediaUrlStatus gufo_media_url_read(GufoMediaUrlKind kind,
                                       GufoMediaUrlBytes url,
                                       GufoMediaUrlBudget* budget,
                                       GufoMediaUrlSink sink, void* context);

/* Whether a network-order IPv4 or IPv6 address is outside every local and
   special-use range; false for any other length. */
bool gufo_media_url_is_public_address(GufoMediaUrlBytes address);

#ifdef __cplusplus
}
#endif

#endif
