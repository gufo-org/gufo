#ifndef GUFO_SPEECH_REQUEST_H_
#define GUFO_SPEECH_REQUEST_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The parts of a speech request that the Rust decoder shares with the C++
   runner. */

/* ext::TtsConditioningMode; the caller checks each value. */
typedef enum GufoSpeechMode {
  GUFO_SPEECH_MODE_UNSUPPORTED = 0,
  GUFO_SPEECH_MODE_OPTIONAL = 1,
  GUFO_SPEECH_MODE_REQUIRED = 2,
} GufoSpeechMode;

/* A byte range; data may be null only when len is 0. */
typedef struct GufoSpeechText {
  const uint8_t* data;
  size_t len;
} GufoSpeechText;

/* What the model takes as conditioning. Flags are 0 or 1. */
typedef struct GufoSpeechConditioning {
  const GufoSpeechText* voices;
  size_t voice_count;
  GufoSpeechText default_voice;
  uint8_t unconditioned;
  uint8_t require_voice;
  uint8_t reference_presets;
  uint8_t reference_audio; /* GufoSpeechMode */
  uint8_t instructions;    /* GufoSpeechMode */
} GufoSpeechConditioning;

/* The values of a request, or those of one that sets none. Flags are 0 or 1. */
typedef struct GufoSpeechOptions {
  uint8_t pcm;
  uint8_t sse;
  /* The body's voice_clone_mode; 0 for a preset. */
  uint8_t speaker_embedding_only;
  uint8_t sample; /* not greedy */
  uint8_t predictor_sample;
  uint32_t seed;
  size_t max_new_tokens;
  size_t top_k;
  size_t predictor_top_k;
  float temperature;
  float top_p;
  float predictor_temperature;
  float predictor_top_p;
  float repetition_penalty;
} GufoSpeechOptions;

/* Borrowed from the body or the conditioning; valid during accept only.
   language is the body's, possibly empty: the caller applies the preset and
   default languages. */
typedef struct GufoSpeechStrings {
  GufoSpeechText text;
  GufoSpeechText speaker;
  GufoSpeechText language;
  GufoSpeechText instruct;
  GufoSpeechText reference_text;
} GufoSpeechStrings;

#ifdef __cplusplus
}
#endif

#endif /* GUFO_SPEECH_REQUEST_H_ */
