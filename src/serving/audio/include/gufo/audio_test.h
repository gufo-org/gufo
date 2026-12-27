#ifndef GUFO_AUDIO_TEST_H
#define GUFO_AUDIO_TEST_H

/* Test only: services without a launch, and single requests without a route.
 * Exported with the crate's feature `test-interface`, which only a build with
 * tests turns on; nothing in the product may include this header. */

#include <gufo/audio.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GufoAudioServiceOptions {
  /* The primary name first, then the aliases. */
  const GufoServeBytes* names;
  size_t name_count;
  /* Why there is no model, which may be empty; null when there is one. */
  const GufoServeBytes* error;
} GufoAudioServiceOptions;

/* A registered voice with its recording. */
typedef struct GufoAudioPreset {
  GufoServeBytes name;
  const float* samples;
  size_t sample_count;
  uint32_t sample_rate;
  uint32_t channels;
  GufoServeBytes text;
  GufoServeBytes language;
  bool speaker_embedding_only;
} GufoAudioPreset;

/* Take the model's reference, also when they fail; null after an internal
 * failure. */
GufoAudioService* gufo_audio_asr_new(const GufoAudioServiceOptions* options,
                                     const GufoAsrModel* model);
GufoAudioService* gufo_audio_tts_new(const GufoAudioServiceOptions* options,
                                     const GufoTtsModel* model,
                                     const GufoAudioPreset* presets,
                                     size_t preset_count);

/* The model of a service, which keeps it; null for another kind of service. */
const GufoAsrModel* gufo_audio_service_asr_model(
    const GufoAudioService* service);
const GufoTtsModel* gufo_audio_service_tts_model(
    const GufoAudioService* service);
/* The registered voice `name`, whose ranges the service keeps; false for any
 * other name. */
bool gufo_audio_service_preset(const GufoAudioService* service,
                               GufoServeBytes name, GufoAudioPreset* preset);
/* Whether a request may ask for the model `name`. */
bool gufo_audio_service_serves(const GufoAudioService* service,
                               GufoServeBytes name);
/* Whether a speech request's text may arrive while its speech plays. */
bool gufo_audio_service_text_streaming(const GufoAudioService* service);
/* Writes each voice of a speech service in one call; false after an internal
 * failure. */
bool gufo_audio_service_voices(const GufoAudioService* service,
                               GufoServeWriteFn write, void* write_ctx);

typedef enum GufoAudioOutcome {
  GUFO_AUDIO_OK = 0,
  /* The model failed; the caller keeps its reason. */
  GUFO_AUDIO_FAILED = 1,
  /* The service cannot run requests. */
  GUFO_AUDIO_NOT_READY = 2,
  /* The request did not get its turn. */
  GUFO_AUDIO_REFUSED = 3,
  /* The model's audio is not at the rate the service announced. */
  GUFO_AUDIO_INVALID_RESULT = 4,
  /* A request callback failed; the caller rethrows its exception. */
  GUFO_AUDIO_RAISED = 5,
  /* A bug in the service. */
  GUFO_AUDIO_INTERNAL = 6,
} GufoAudioOutcome;

/* What the model answered. */
typedef struct GufoAudioReport {
  bool ok;
  /* A failed transcription rejected its audio or its options. */
  bool invalid;
  /* The caller keeps a result; the fields below describe it. */
  bool has_result;
  /* Time blocked behind other requests; negative when not reported. */
  double queue_ms;
  /* The model's own time, its queue wait included; 0 when not reported. */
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
  /* The reason of an outcome the service, not the model, decided. */
  void (*set_error)(void* context, GufoServeBytes message);
} GufoAudioRequest;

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

#ifdef __cplusplus
}
#endif

#endif /* GUFO_AUDIO_TEST_H */
