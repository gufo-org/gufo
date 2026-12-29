#ifndef GUFO_VIDEO_PARAMETERS_H_
#define GUFO_VIDEO_PARAMETERS_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GufoVideoParametersBytes {
  const uint8_t* data;
  size_t len;
} GufoVideoParametersBytes;

/* `ext::VideoParameters`: cpp/video_parameters.hpp converts it and
   src/lib.rs has its Rust type. The ranges are lent for the call that passes
   the value. */
typedef struct GufoVideoParameters {
  GufoVideoParametersBytes preset;
  int32_t internal_width;
  int32_t internal_height;
  int32_t output_width;
  int32_t output_height;
  int32_t frames;
  int32_t evaluations;
  int32_t active_blocks;
  int32_t reuse_interval;
  bool row_parallel_attention;
  bool decode_audio;
  bool mux;
  const int32_t* selected_frames;
  size_t selected_frame_count;
  GufoVideoParametersBytes aspect_ratio;
} GufoVideoParameters;

#ifdef __cplusplus
}
#endif

#endif  // GUFO_VIDEO_PARAMETERS_H_
