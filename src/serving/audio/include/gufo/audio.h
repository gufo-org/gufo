#ifndef GUFO_AUDIO_H
#define GUFO_AUDIO_H

/* The transcription and speech services of `gufo serve`, and their launch.
 * The caller keeps the model runner and each request's audio, text and
 * results: the service decides whether and when a request runs, checks what
 * the runner answered and counts it. Services are thread-safe; requests may
 * overlap. */

#include <gufo/serve_host.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct GufoWsSession;

typedef struct GufoAudioService GufoAudioService;

typedef enum GufoAudioOutcome {
  GUFO_AUDIO_OK = 0,
  /* The runner failed; the caller keeps its reason. */
  GUFO_AUDIO_FAILED = 1,
  /* The service cannot run requests. */
  GUFO_AUDIO_NOT_READY = 2,
  /* The request did not get its turn. */
  GUFO_AUDIO_REFUSED = 3,
  /* The runner's audio is not at the rate the service announced. */
  GUFO_AUDIO_INVALID_RESULT = 4,
  /* A request callback failed; the caller rethrows its exception. */
  GUFO_AUDIO_RAISED = 5,
  /* A bug in the service. */
  GUFO_AUDIO_INTERNAL = 6,
} GufoAudioOutcome;

/* What the runner answered. */
typedef struct GufoAudioReport {
  bool ok;
  /* A failed transcription rejected its audio or its options. */
  bool invalid;
  /* The caller keeps a result; the fields below describe it. */
  bool has_result;
  /* Time blocked behind other requests; negative when not reported. */
  double queue_ms;
  /* The runner's own time, its queue wait included; 0 when not reported. */
  double total_ms;
  uint64_t audio_samples;
  uint32_t sample_rate;
} GufoAudioReport;

/* One request. The callbacks run on the calling thread, during the call
 * only and with no lock held, and are noexcept. */
typedef struct GufoAudioRequest {
  void* context;
  /* 1 when the caller gave up, 0 when not, anything else failed. */
  int (*cancelled)(void* context);
  /* Runs the whole request and fills `report`; false: failed. */
  bool (*run)(void* context, GufoAudioReport* report);
  /* The reason of an outcome the service, not the runner, decided. */
  void (*set_error)(void* context, GufoServeBytes message);
} GufoAudioRequest;

/* A transcription runner. */
typedef struct GufoAsrRunner {
  /* The runner's own model name. */
  GufoServeBytes name;
  /* A provider's runner: the limits below are its own, and it admits
   * requests itself. Without one, requests run one at a time. */
  bool native;
  uint64_t maximum_audio_seconds;
  size_t default_new_tokens;
  size_t maximum_new_tokens;
  uint32_t input_sample_rate;
} GufoAsrRunner;

typedef enum GufoTtsVariant {
  GUFO_TTS_BASE = 0,
  GUFO_TTS_VOICE_DESIGN = 1,
  GUFO_TTS_CUSTOM_VOICE = 2,
  GUFO_TTS_UNSUPPORTED = 3,
} GufoTtsVariant;

typedef enum GufoTtsMode {
  GUFO_TTS_MODE_UNSUPPORTED = 0,
  GUFO_TTS_MODE_OPTIONAL = 1,
  GUFO_TTS_MODE_REQUIRED = 2,
} GufoTtsMode;

/* A speech runner and the voices registered with it. */
typedef struct GufoTtsRunner {
  /* The runner's own model name. */
  GufoServeBytes name;
  uint32_t sample_rate;
  GufoTtsVariant variant;
  bool unconditioned;
  bool reference_presets;
  GufoTtsMode reference_audio;
  GufoTtsMode instructions;
  GufoServeBytes default_voice;
  const GufoServeBytes* voices;
  size_t voice_count;
  /* Voices the operator registered with a reference recording. */
  const GufoServeBytes* presets;
  size_t preset_count;
  /* The runner admits overlapping requests itself. */
  bool concurrent;
  /* The runner reads a request's text while it speaks. */
  bool text_streaming;
} GufoTtsRunner;

typedef struct GufoAudioServiceOptions {
  /* The primary name first, then the aliases. */
  const GufoServeBytes* names;
  size_t name_count;
  /* Why there is no runner, which may be empty; null when there is one. */
  const GufoServeBytes* error;
} GufoAudioServiceOptions;

/* Null after an internal failure. */
GufoAudioService* gufo_audio_asr_new(const GufoAudioServiceOptions* options,
                                     const GufoAsrRunner* runner);
GufoAudioService* gufo_audio_tts_new(const GufoAudioServiceOptions* options,
                                     const GufoTtsRunner* runner);
void gufo_audio_service_free(GufoAudioService* service);

bool gufo_audio_service_ready(const GufoAudioService* service);
/* Whether a request may ask for the model `name`. */
bool gufo_audio_service_serves(const GufoAudioService* service,
                               GufoServeBytes name);
/* Whether a speech request's text may arrive while its speech plays. */
bool gufo_audio_service_text_streaming(const GufoAudioService* service);

typedef enum GufoAudioText {
  GUFO_AUDIO_TEXT_MODEL_ID = 0,
  /* Why the service is not ready; empty when it is. */
  GUFO_AUDIO_TEXT_ERROR = 1,
  /* The Prometheus text of a transcription service's registry. */
  GUFO_AUDIO_TEXT_METRICS = 2,
} GufoAudioText;

/* Writes one text in one call; false after an internal failure. */
bool gufo_audio_service_text(const GufoAudioService* service,
                             GufoAudioText text, GufoServeWriteFn write,
                             void* write_ctx);
/* Writes each voice of a speech service in one call; false after an internal
 * failure. */
bool gufo_audio_service_voices(const GufoAudioService* service,
                               GufoServeWriteFn write, void* write_ctx);

/* Runs one request on the calling thread and counts it. */
GufoAudioOutcome gufo_audio_service_run(const GufoAudioService* service,
                                        const GufoAudioRequest* request);

/* An open live transcription or conversation, counted in the metrics of its
 * service, which it may outlive. */
typedef struct GufoAudioSession GufoAudioSession;

typedef enum GufoAudioSessionKind {
  GUFO_AUDIO_SESSION_LIVE = 0,
  GUFO_AUDIO_SESSION_VOICE = 1,
} GufoAudioSessionKind;

/* Null after an internal failure. */
GufoAudioSession* gufo_audio_session_open(const GufoAudioService* service,
                                          GufoAudioSessionKind kind);
/* Counts audio a live transcription took. */
void gufo_audio_session_heard(const GufoAudioSession* session, size_t samples,
                              uint32_t rate);
void gufo_audio_session_free(GufoAudioSession* session);

/* Resamples one channel of transcription audio from `from` to `to` Hz into
 * `output`, whose length must be `len` * `to` / `from`, rounded up. False when
 * a length or a rate is wrong, or after an internal failure. */
bool gufo_audio_transcription_resample(const float* samples, size_t len,
                                       uint32_t from, uint32_t to,
                                       float* output, size_t output_len);

/* How a callback of a socket session ended. */
typedef enum GufoAudioCall {
  GUFO_AUDIO_CALL_OK = 0,
  /* The runner failed. */
  GUFO_AUDIO_CALL_FAILED = 1,
  /* The runner threw an exception with a message. */
  GUFO_AUDIO_CALL_THREW = 2,
  /* Ends the session; the caller rethrows its exception. */
  GUFO_AUDIO_CALL_RAISED = 3,
} GufoAudioCall;

/* Takes the text of one callback, during that callback only. */
typedef struct GufoAudioSink {
  void* call;
  /* Text of the runner; false stops it. */
  bool (*on_text)(void* call, GufoServeBytes text);
  /* The transcript, or the reason of a failure. */
  void (*on_result)(void* call, GufoServeBytes text);
} GufoAudioSink;

typedef struct GufoAudioClip {
  /* Mono, at the runner's input rate. */
  const float* samples;
  size_t sample_count;
  /* Empty when the model detects it. */
  GufoServeBytes language;
  GufoServeBytes prompt;
} GufoAudioClip;

/* The runner behind one transcription socket. The callbacks run on the thread
 * that serves the socket, with no lock held, and are noexcept. */
typedef struct GufoAudioTranscriber {
  void* context;
  bool supports_live;
  uint32_t input_sample_rate;
  /* One line, without the request's name. */
  void (*log_info)(void* context, GufoServeBytes line);
  /* Sends cumulative text to `sink` and sets the number of audio chunks. */
  GufoAudioCall (*transcribe)(void* context, const GufoAudioClip* clip,
                              size_t* chunks, const GufoAudioSink* sink);
  /* Sets `live` to a stream of audio at `rate`, or fails. */
  GufoAudioCall (*live_open)(void* context, uint32_t rate,
                             GufoServeBytes language, void** live,
                             const GufoAudioSink* sink);
  /* Send new text to `sink`. */
  GufoAudioCall (*live_push)(void* context, void* live, const float* samples,
                             size_t sample_count, const GufoAudioSink* sink);
  GufoAudioCall (*live_finish)(void* context, void* live,
                               const GufoAudioSink* sink);
  void (*live_free)(void* live);
} GufoAudioTranscriber;

/* Serves one transcription session on the calling thread until its socket
 * closes. False after an internal failure. */
bool gufo_audio_serve_transcription(const GufoAudioService* service,
                                    const struct GufoWsSession* socket,
                                    GufoServeBytes id,
                                    const GufoAudioTranscriber* transcriber);

/* A NAME=VALUE option. */
typedef struct GufoAudioNamed {
  GufoServeBytes name;
  GufoServeBytes value;
} GufoAudioNamed;

typedef struct GufoAudioVoice {
  GufoServeBytes name;
  /* The recording, as its file holds it. */
  GufoServeBytes wav;
  /* What it says; empty when only the speaker is cloned. */
  GufoServeBytes text;
  /* Empty for the server's default. */
  GufoServeBytes language;
} GufoAudioVoice;

typedef struct GufoAudioLaunch {
  /* `gufo serve tts` rather than `gufo serve asr`. */
  bool speech;
  /* Path bytes: native on POSIX, UTF-8 on Windows. */
  GufoServeBytes model;
  const GufoServeBytes* served_model_names;
  size_t served_model_name_count;
  size_t context_tokens;
  /* --voice, --voice-text and --voice-lang; paths as for `model`. */
  const GufoAudioNamed* voices;
  size_t voice_count;
  const GufoAudioNamed* voice_texts;
  size_t voice_text_count;
  const GufoAudioNamed* voice_languages;
  size_t voice_language_count;
  /* The callbacks below are noexcept. */
  void* context;
  /* Decodes and keeps a voice preset, or writes in one call why it cannot. */
  bool (*add_voice)(void* context, const GufoAudioVoice* voice,
                    GufoServeWriteFn write, void* write_ctx);
  /* Describe the runner the host opened, valid until the launch returns;
   * false: failed. */
  bool (*asr_runner)(void* context, GufoAsrRunner* runner);
  bool (*tts_runner)(void* context, GufoTtsRunner* runner);
} GufoAudioLaunch;

/* Runs the launch of `gufo serve asr` or `gufo serve tts`. Sets `service`
 * when the server should start; otherwise it stays null and the exit status
 * is returned after the error was reported. */
int32_t gufo_audio_launch(const GufoServeHost* host,
                          const GufoAudioLaunch* launch,
                          GufoAudioService** service);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_AUDIO_H */
