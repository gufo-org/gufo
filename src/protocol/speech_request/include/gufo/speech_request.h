#ifndef GUFO_SPEECH_REQUEST_H_
#define GUFO_SPEECH_REQUEST_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The C interface of the Rust speech request decoder. src/serving/api/
   audio_tts_api.cpp builds the synthesis request from the strings and options
   it reports, and answers its model, preset and reference audio calls. */

typedef enum GufoSpeechDecode {
  GUFO_SPEECH_ACCEPTED = 0,
  /* The client sent a request the API rejects; reject was called once. */
  GUFO_SPEECH_REJECTED = 1,
  /* A callback failed; the caller rethrows what it recorded. */
  GUFO_SPEECH_STOPPED = 2,
  /* A caller bug (null pointer or callback, mode out of range) or a decoder
     bug. */
  GUFO_SPEECH_INTERNAL = 3,
} GufoSpeechDecode;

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

/* In: TtsService::conditioning() and voices(), valid during the call. Flags
   are 0 or 1. */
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

/* In: the ext::SynthesisRequest defaults. Out, on GUFO_SPEECH_ACCEPTED only:
   the decoded values. Flags are 0 or 1. */
typedef struct GufoSpeechOptions {
  uint8_t pcm; /* out only */
  uint8_t sse; /* out only */
  /* Out only: the body's voice_clone_mode; 0 for a preset. */
  uint8_t speaker_embedding_only;
  uint8_t sample;           /* out only: not greedy */
  uint8_t predictor_sample; /* out only */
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

/* Every callback is noexcept and gets the decode's context. */
typedef struct GufoSpeechHost {
  /* 1 served, 0 not served, anything else failed. */
  int (*serves_model)(void* context, const uint8_t* name, size_t len);
  /* Called once, with the selected voice, after the voice, language and
     instructions checks. 1 for a preset (the caller keeps it), 0 for no
     preset, anything else failed. */
  int (*preset)(void* context, const uint8_t* voice, size_t len);
  /* Decodes the base64 WAV reference_audio; called at most once, before the
     output and sampling checks. 0 decoded (the caller keeps the audio); 1
     invalid, with the message valid until the decode returns; anything else
     failed. */
  int (*reference_audio)(void* context, const uint8_t* base64, size_t len,
                         const uint8_t** error, size_t* error_len);
  /* Only after the whole body is accepted. 0 ok, anything else failed. */
  int (*accept)(void* context, const GufoSpeechStrings* strings);
  /* The rejection: its HTTP status, OpenAI error code and message. */
  void (*reject)(void* context, int32_t status, const uint8_t* code,
                 size_t code_len, const uint8_t* message, size_t message_len);
} GufoSpeechHost;

/* Decodes a POST /v1/audio/speech body. Byte ranges may be null only when
   their length is 0. */
GufoSpeechDecode gufo_speech_decode(const uint8_t* body, size_t len,
                                    const GufoSpeechConditioning* conditioning,
                                    GufoSpeechOptions* options,
                                    const GufoSpeechHost* host, void* context);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_SPEECH_REQUEST_H_ */
