#ifndef GUFO_GZIP_H_
#define GUFO_GZIP_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust gzip decoder (one RFC 1952 member).
   src/formats/gzip/cpp/gzip.hpp wraps it for C++; see there for the meaning
   of each status. */
typedef enum GufoGzipStatus {
  GUFO_GZIP_OK = 0,
  GUFO_GZIP_TRUNCATED = 1,
  GUFO_GZIP_CORRUPT = 2,
  GUFO_GZIP_LENGTH = 3,
  GUFO_GZIP_TRAILING = 4,
  /* A caller bug (null pointer) or a decoder bug. */
  GUFO_GZIP_INTERNAL = 5,
} GufoGzipStatus;

/* Stores the decoded length the member's trailer records (ISIZE) in
 *decoded, 0 on an error. */
GufoGzipStatus gufo_gzip_recorded_len(const uint8_t* bytes, size_t len,
                                      size_t* decoded);

/* Decodes the member into all out_len bytes of out (initialized), checking
   its CRC32 and length; nothing may follow it. */
GufoGzipStatus gufo_gzip_decode(const uint8_t* bytes, size_t len, uint8_t* out,
                                size_t out_len);

#ifdef __cplusplus
}
#endif

#endif
