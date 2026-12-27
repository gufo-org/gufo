#ifndef GUFO_AUDIO_H
#define GUFO_AUDIO_H

/* The transcription and speech services of `gufo serve`, and their launch.
 * A service holds its model (audio_model.h) and is used from any thread. */

#include <gufo/audio_model.h>
#include <gufo/serve_host.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GufoAudioService GufoAudioService;

/* Frees a service and gives its model back. No request is running. */
void gufo_audio_service_free(GufoAudioService* service);

/* Whether requests can run. */
bool gufo_audio_service_ready(const GufoAudioService* service);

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

/* A NAME=VALUE option. */
typedef struct GufoAudioNamed {
  GufoServeBytes name;
  GufoServeBytes value;
} GufoAudioNamed;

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
  /* Gives a reference to the model the host opened; false: failed. */
  bool (*asr_model)(void* context, GufoAsrModel* model);
  bool (*tts_model)(void* context, GufoTtsModel* model);
} GufoAudioLaunch;

/* Runs the launch of `gufo serve asr` or `gufo serve tts`. Sets `service`
 * when the server should start; otherwise it stays null and the exit status
 * is returned after the error was reported. */
int32_t gufo_audio_launch(const GufoServeHost* host,
                          const GufoAudioLaunch* launch,
                          GufoAudioService** service);

typedef enum GufoAudioFileStatus {
  GUFO_AUDIO_FILE_OK = 0,
  /* The input is at fault; on_error had the reason. */
  GUFO_AUDIO_FILE_INVALID = 1,
  GUFO_AUDIO_FILE_NO_MEMORY = 2,
  GUFO_AUDIO_FILE_INTERNAL = 3,
} GufoAudioFileStatus;

/* Interleaved samples. */
typedef struct GufoAudioSamples {
  uint32_t sample_rate;
  uint32_t channels;
  const float* samples;
  size_t sample_count;
} GufoAudioSamples;

/* Takes the result of one of the calls below, during that call only and in at
 * most one callback, all of which are noexcept. */
typedef struct GufoAudioFileSink {
  void* context;
  void (*on_samples)(void* context, const GufoAudioSamples* audio);
  /* A mono float32 WAV file of `samples` samples. */
  void (*on_file)(void* context, GufoServeBytes file, size_t samples);
  void (*on_error)(void* context, GufoServeBytes message);
} GufoAudioFileSink;

/* Reads a reference WAV of at most 30 seconds, or its base64 text with or
 * without a data URL's prefix. */
GufoAudioFileStatus gufo_audio_file_read_wav(GufoServeBytes bytes, bool base64,
                                             const GufoAudioFileSink* sink);
/* Reads a file to transcribe. `should_stop` gets the sink's context, is
 * noexcept and is asked between packets; NULL never stops. */
GufoAudioFileStatus gufo_audio_file_read_transcription(
    GufoServeBytes bytes, uint64_t maximum_seconds,
    bool (*should_stop)(void* context), const GufoAudioFileSink* sink);
/* Mixes audio down to one channel at `rate` Hz. */
GufoAudioFileStatus gufo_audio_file_mono(const GufoAudioSamples* audio,
                                         uint32_t rate,
                                         const GufoAudioFileSink* sink);
/* Writes mono samples as a float32 WAV file, bit for bit. */
GufoAudioFileStatus gufo_audio_file_encode(const float* samples,
                                           size_t sample_count, uint32_t rate,
                                           const GufoAudioFileSink* sink);
/* Audio at a model's input rate: samples at 16 kHz, a file at another rate. */
GufoAudioFileStatus gufo_audio_file_for_model(const GufoAudioSamples* audio,
                                              uint32_t rate,
                                              const GufoAudioFileSink* sink);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_AUDIO_H */
