#ifndef GUFO_SPEECH_STREAM_H
#define GUFO_SPEECH_STREAM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The /v1/audio/speech/stream protocol. The handle owns all protocol state
   and is single-threaded: one receive loop drives it. */
typedef struct GufoSpeechStream GufoSpeechStream;

typedef enum GufoSpeechCall {
  GUFO_SPEECH_CALL_OK = 0,
  GUFO_SPEECH_CALL_FAILED = 1,
  GUFO_SPEECH_CALL_THREW = 2,
} GufoSpeechCall;

typedef bool (*GufoSpeechSinkFn)(void* ctx, const uint8_t* data, size_t len);
typedef void (*GufoSpeechBytesFn)(void* ctx, const uint8_t* data, size_t len);

typedef struct GufoSpeechStreamService {
  const uint8_t* model_id;
  size_t model_id_len;
  uint32_t sample_rate;
  /* The task_type values the checkpoint accepts. */
  bool task_base;
  bool task_voice_design;
  bool task_custom_voice;
  /* Whether the runner supports live dual-track text streaming. */
  bool supports_text_streaming;
} GufoSpeechStreamService;

/* Stored by the session; context outlives it. Callbacks never re-enter it.
   FAILED: on_error gets the error to report. THREW: on_error gets what(). */
typedef struct GufoSpeechStreamHost {
  void* context;
  GufoSpeechSinkFn send_text;
  GufoSpeechSinkFn send_binary;
  bool (*cancelled)(void* context);
  /* One info line, without the request id. */
  void (*log_info)(void* context, const uint8_t* line, size_t len);
  /* Validates one /v1/audio/speech body; FAILED with the validation body. */
  GufoSpeechCall (*validate)(void* context, const uint8_t* body, size_t len,
                             GufoSpeechBytesFn on_error, void* error_ctx);
  /* Runs one /v1/audio/speech body. Before the first on_audio call, sets
     *chunked: the response had a streaming body, whose chunks go to on_audio;
     otherwise the whole body goes to on_audio once. FAILED: the body of a
     non-200 response or the stream's error code. */
  GufoSpeechCall (*synthesize)(void* context, const uint8_t* body, size_t len,
                               GufoSpeechSinkFn on_audio, void* audio_ctx,
                               bool* chunked, GufoSpeechBytesFn on_error,
                               void* error_ctx);
  /* Starts one live dual-track utterance using a /v1/audio/speech config
     body. Until finish returns, the host itself sends the utterance's PCM
     from another thread, between the session's audio.start and audio.done,
     so send_text and send_binary must be thread-safe. Required, with push
     and finish, when the service supports text streaming. */
  GufoSpeechCall (*dual_track_start)(void* context, const uint8_t* body,
                                     size_t len, GufoSpeechBytesFn on_error,
                                     void* error_ctx);
  /* Appends one UTF-8 input.text delta to the active dual-track utterance. */
  GufoSpeechCall (*dual_track_push)(void* context, const uint8_t* text,
                                    size_t len, GufoSpeechBytesFn on_error,
                                    void* error_ctx);
  /* Signals end-of-text and waits for the active dual-track utterance to
     finish streaming audio. */
  GufoSpeechCall (*dual_track_finish)(void* context, GufoSpeechBytesFn on_error,
                                      void* error_ctx);
} GufoSpeechStreamHost;

/* NULL on invalid input, including a service that supports text streaming
   with a host that lacks the dual_track callbacks. */
GufoSpeechStream* gufo_speech_stream_new(const GufoSpeechStreamService* service,
                                         const GufoSpeechStreamHost* host);
void gufo_speech_stream_free(GufoSpeechStream* stream);
/* Returns 0 to keep reading, 1000 to end the session or 1011 to close it as
   failed (also on invalid input or a bug). */
uint16_t gufo_speech_stream_handle(GufoSpeechStream* stream, const uint8_t* raw,
                                   size_t len);

#ifdef __cplusplus
}
#endif

#endif  // GUFO_SPEECH_STREAM_H
