#ifndef GUFO_AUDIO_H
#define GUFO_AUDIO_H

/* The transcription and speech services of `gufo serve`, and their launch.
 * The caller keeps the model runner and each request's audio, text and
 * results: the service decides whether and when a request runs, checks what
 * the runner answered and counts it. Services are thread-safe; requests may
 * overlap. */

#include <gufo/serve_host.h>
#include <gufo/speech_request.h>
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

/* Takes what one callback streams, during that callback only. */
typedef struct GufoAudioSink {
  void* call;
  /* One piece of text or audio; false stops the runner. */
  bool (*on_piece)(void* call, GufoServeBytes piece);
  /* The callback's result, or the reason of its failure. */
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

/* Settings of a conversation, or of one reply. */
typedef struct GufoAudioConversationSettings {
  GufoServeBytes instructions;
  /* Function objects, as JSON. */
  const GufoServeBytes* tools;
  size_t tool_count;
  bool audio_output;
  bool reasoning;
  size_t max_output_tokens;
  /* Empty for the conversation's own. */
  GufoServeBytes voice;
  GufoServeBytes response_instructions;
  bool call_tools;
  bool out_of_band;
} GufoAudioConversationSettings;

/* How a reply went. The first times are negative without text or audio. */
typedef struct GufoAudioReply {
  bool cancelled;
  bool incomplete;
  size_t input_tokens;
  size_t output_tokens;
  size_t audio_samples;
  double first_text_ms;
  double first_audio_ms;
  double total_ms;
} GufoAudioReply;

/* Takes a reply while it is made, during one respond call. False stops the
 * reply. */
typedef struct GufoAudioReplyEvents {
  void* call;
  bool (*on_reasoning)(void* call, GufoServeBytes text);
  bool (*on_text)(void* call, GufoServeBytes text);
  /* Mono samples at 24 kHz. */
  bool (*on_audio)(void* call, const float* samples, size_t sample_count);
  bool (*cancelled)(void* call);
  /* A function the reply calls, once the reply is complete. */
  void (*on_tool_call)(void* call, GufoServeBytes name,
                       GufoServeBytes arguments);
} GufoAudioReplyEvents;

/* The model's side of one spoken conversation. `open` runs on the thread that
 * serves the socket, before all others, which run on a second thread, one at a
 * time. The callbacks are noexcept. */
typedef struct GufoAudioConversation {
  void* context;
  uint32_t input_sample_rate;
  /* One line, without the request's name. */
  void (*log_info)(void* context, GufoServeBytes line);
  /* Starts a conversation that hears audio at `rate`. */
  GufoAudioCall (*open)(void* context, uint32_t rate,
                        const GufoAudioSink* sink);
  /* A user turn has audio that is not committed. */
  bool (*audio_open)(void* context);
  bool (*supports_response_options)(void* context);
  /* Sends each voice a client may choose to `sink`. */
  GufoAudioCall (*voices)(void* context, const GufoAudioSink* sink);
  GufoAudioCall (*configure)(void* context,
                             const GufoAudioConversationSettings* settings,
                             const GufoAudioSink* sink);
  GufoAudioCall (*append_audio)(void* context, const float* samples,
                                size_t sample_count, const GufoAudioSink* sink);
  /* Sets `committed` to false when the turn was empty. */
  GufoAudioCall (*commit_audio)(void* context, bool* committed,
                                const GufoAudioSink* sink);
  GufoAudioCall (*clear_audio)(void* context, const GufoAudioSink* sink);
  /* Keeps the first `samples` of the last reply's speech. */
  GufoAudioCall (*truncate_reply)(void* context, size_t samples,
                                  const GufoAudioSink* sink);
  GufoAudioCall (*add_user_text)(void* context, GufoServeBytes text,
                                 const GufoAudioSink* sink);
  GufoAudioCall (*add_tool_outputs)(void* context,
                                    const GufoServeBytes* outputs,
                                    size_t output_count,
                                    const GufoAudioSink* sink);
  GufoAudioCall (*delete_user_turn)(void* context, const GufoAudioSink* sink);
  /* Transcribes a user turn. `cancelled` takes `call`. */
  GufoAudioCall (*transcribe)(void* context, const GufoAudioClip* clip,
                              size_t max_new_tokens,
                              bool (*cancelled)(void* call), void* call,
                              const GufoAudioSink* sink);
  /* Answers the conversation so far and fills `reply`. */
  GufoAudioCall (*respond)(void* context,
                           const GufoAudioConversationSettings* settings,
                           const GufoAudioReplyEvents* events,
                           GufoAudioReply* reply, const GufoAudioSink* sink);
} GufoAudioConversation;

typedef enum GufoAudioInput {
  GUFO_AUDIO_INPUT_TEXT = 0,
  /* No text came in time. */
  GUFO_AUDIO_INPUT_WAITING = 1,
  /* The text is complete. */
  GUFO_AUDIO_INPUT_END = 2,
  GUFO_AUDIO_INPUT_CANCELLED = 3,
} GufoAudioInput;

/* What to transcribe, beside the audio. An empty language: the model detects
 * it. */
typedef struct GufoTranscriptionOptions {
  GufoServeBytes prompt;
  GufoServeBytes language;
  size_t maximum_new_tokens;
} GufoTranscriptionOptions;

/* What a running call asks and reports. Any thread may call these. */
typedef struct GufoTranscriptionEvents {
  void* call;
  bool (*cancelled)(void* call);
  /* Takes all text so far. 0 stops the runner; a negative value says that the
   * text does not extend the last one, which the runner throws. NULL when only
   * the whole text is wanted. */
  int32_t (*on_text)(void* call, GufoServeBytes text);
} GufoTranscriptionEvents;

/* The result of a request, valid until it runs again or is freed. */
typedef struct GufoTranscript {
  GufoServeBytes text;
  GufoServeBytes language;
  /* Why a run failed, when the client's audio or its options are at fault. */
  bool invalid_audio;
  bool invalid_request;
  size_t chunks;
  size_t audio_tokens;
  size_t generated_tokens;
  size_t audio_samples;
  uint32_t sample_rate;
  double decode_audio_ms;
  double feature_extraction_ms;
  double audio_encoder_ms;
  double text_decoder_ms;
} GufoTranscript;

/* The speech recognition model behind the audio API. The callbacks may come
 * from any thread and are noexcept; one thread at a time has a request. */
typedef struct GufoTranscriptionRunner {
  void* context;
  GufoServeBytes backend;
  size_t default_new_tokens;
  size_t maximum_new_tokens;
  /* NULL without memory. */
  void* (*request_new)(void);
  void (*request_free)(void* request);
  /* Decodes an audio file; fails with the reason it is invalid. */
  GufoAudioCall (*audio)(void* context, void* request, GufoServeBytes file,
                         const GufoTranscriptionEvents* events,
                         const GufoAudioSink* sink);
  /* Transcribes the audio. */
  GufoAudioCall (*run)(void* context, void* request,
                       const GufoTranscriptionOptions* options,
                       const GufoTranscriptionEvents* events,
                       GufoAudioReport* report, const GufoAudioSink* sink);
  void (*transcript)(void* request, GufoTranscript* transcript);
  /* The times and further facts of the transcript as a JSON object; fails with
   * the reason they are invalid. */
  GufoAudioCall (*timestamps)(void* request, bool segments, bool words,
                              const GufoAudioSink* sink);
} GufoTranscriptionRunner;

/* Audio of one run, valid during on_result. */
typedef struct GufoSpeechAudio {
  const float* samples;
  size_t sample_count;
  uint32_t sample_rate;
  size_t codec_steps;
} GufoSpeechAudio;

/* What one run asks and reports. Any thread may call these. */
typedef struct GufoSpeechEvents {
  void* call;
  bool (*cancelled)(void* call);
  /* Takes samples as they are made; false stops the runner. NULL when only the
   * whole audio is wanted. */
  bool (*on_audio)(void* call, const float* samples, size_t sample_count);
  /* Waits for the next text and writes it in one call. NULL when the request
   * has its whole text. */
  GufoAudioInput (*next_text)(void* call, uint64_t wait_ms,
                              GufoServeWriteFn write, void* write_ctx);
  /* All of the audio, once, before a run that succeeded returns. */
  void (*on_result)(void* call, const GufoSpeechAudio* audio);
} GufoSpeechEvents;

/* The speech model behind the audio API. The callbacks may come from any
 * thread and are noexcept; one thread at a time has a request. */
typedef struct GufoSpeechRunner {
  void* context;
  GufoServeBytes backend;
  /* Without voices, which the service has. */
  GufoSpeechConditioning conditioning;
  /* The values of a request that sets none. */
  GufoSpeechOptions defaults;
  /* NULL without memory. */
  void* (*request_new)(void);
  void (*request_free)(void* request);
  /* Takes the reference of a registered voice; fails for any other name. */
  GufoAudioCall (*preset)(void* context, void* request, GufoServeBytes name,
                          const GufoAudioSink* sink);
  /* Takes a reference WAV; fails with the reason it is invalid. */
  GufoAudioCall (*reference)(void* context, void* request,
                             GufoServeBytes base64, const GufoAudioSink* sink);
  /* Takes the rest of the request, once, after its voice. */
  GufoAudioCall (*accept)(void* request, const GufoSpeechStrings* strings,
                          const GufoSpeechOptions* options,
                          const GufoAudioSink* sink);
  /* Speaks an accepted request. */
  GufoAudioCall (*run)(void* context, void* request,
                       const GufoSpeechEvents* events, GufoAudioReport* report,
                       const GufoAudioSink* sink);
} GufoSpeechRunner;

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
