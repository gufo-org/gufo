#ifndef GUFO_WEBP_DECODE_H_
#define GUFO_WEBP_DECODE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum GufoWebpStatus {
  GUFO_WEBP_OK = 0,
  /* The bytes are not a WebP still image that decodes. A wrong RIFF size, or
     a few missing bytes at the end that no pixel needs, are accepted. */
  GUFO_WEBP_INVALID = 1,
  /* A caller bug (null pointer, wrong output length) or a decoder bug. */
  GUFO_WEBP_INTERNAL = 2,
} GufoWebpStatus;

typedef struct GufoWebpDimensions {
  uint32_t width;
  uint32_t height;
} GufoWebpDimensions;

typedef struct GufoWebpDecoder GufoWebpDecoder;

/* Reads the RIFF header and dimensions. On GUFO_WEBP_OK, *decoder receives a
   decoder that reads the bytes until gufo_webp_close, so they must stay
   unchanged until then; otherwise *decoder is null. */
GufoWebpStatus gufo_webp_open(const uint8_t* bytes, size_t len,
                              GufoWebpDecoder** decoder,
                              GufoWebpDimensions* out);

/* Decodes the opened image into packed RGB8, dropping alpha without
   compositing. rgb_len must be 3 * width * height, and rgb must not overlap
   the WebP bytes. A decoder decodes once; a second call returns
   GUFO_WEBP_INTERNAL. The output is unspecified unless the result is
   GUFO_WEBP_OK. */
GufoWebpStatus gufo_webp_decode_rgb8(GufoWebpDecoder* decoder, uint8_t* rgb,
                                     size_t rgb_len);

/* Releases a decoder from gufo_webp_open. A null decoder is ignored. */
void gufo_webp_close(GufoWebpDecoder* decoder);

#ifdef __cplusplus
}
#endif

#endif
