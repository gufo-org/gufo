#ifndef GUFO_AUDIO_MODEL_H
#define GUFO_AUDIO_MODEL_H

/* The one way from the Rust audio services to the C++ speech models: what a
 * loaded model says of itself and the calls it takes. Everything else, such as
 * files, voices, queues, sessions and protocols, is in Rust.
 *
 * A model is a table of functions with its context. The holder of a table
 * gives its reference back with `free`, once and last. Every function is set
 * and noexcept. One that takes an `out` returns false after it called `failed`
 * once. A model takes calls from any thread; a result, a live stream
 * or a conversation is used by one thread at a time. Ranges and structures
 * passed to a call are valid during that call only, unless it says more. */

#include <gufo/serve_host.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Why a call failed. */
typedef enum GufoAudioModelFailureKind {
  /* The model says why; the reason may be empty. */
  GUFO_AUDIO_MODEL_REFUSED = 1,
  /* An exception with its message, and one without. */
  GUFO_AUDIO_MODEL_THREW = 2,
  GUFO_AUDIO_MODEL_UNKNOWN = 3,
} GufoAudioModelFailureKind;

/* Valid during the callback that gets it. */
typedef struct GufoAudioModelFailure {
  GufoAudioModelFailureKind kind;
  GufoServeBytes message;
} GufoAudioModelFailure;

/* Receives what a call gives, during that call only. */
typedef struct GufoAudioModelOut {
  void* out;
  void (*failed)(void* out, const GufoAudioModelFailure* failure);
  /* The text a call results in. */
  void (*text)(void* out, GufoServeBytes text);
  /* One piece of text that a call streams; false stops the model. */
  bool (*piece)(void* out, GufoServeBytes piece);
} GufoAudioModelOut;

/* Whether the caller gave up. Any thread may ask. */
typedef struct GufoAudioCancel {
  void* call;
  bool (*cancelled)(void* call);
} GufoAudioCancel;

/* One transcription. Mono audio, in one of two forms. */
typedef struct GufoAsrInput {
  /* A float32 WAV at the model's input rate, unless that is 16 kHz. */
  GufoServeBytes wav;
  const float* pcm16k;
  size_t pcm16k_count;
  GufoServeBytes prompt;
  /* Empty: the model detects it. */
  GufoServeBytes language;
  size_t maximum_new_tokens;
} GufoAsrInput;

/* What a running transcription asks and reports. Any thread may call these. */
typedef struct GufoTranscriptionEvents {
  void* call;
  /* NULL when nobody can give up. */
  bool (*cancelled)(void* call);
  /* Takes all text so far. 0 stops the model; a negative value says that the
   * text does not extend the last one, which the model's side throws. NULL
   * when only the whole text is wanted. */
  int32_t (*on_text)(void* call, GufoServeBytes text);
} GufoTranscriptionEvents;

/* A result, valid until it is freed. */
typedef struct GufoTranscript {
  GufoServeBytes text;
  GufoServeBytes language;
  /* Why a transcription failed, when the client's audio or its options are at
   * fault. */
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
  /* The model's own time, its queue wait included; 0 when not reported. */
  double total_ms;
  /* Time blocked behind other requests; negative when not reported. */
  double queue_ms;
} GufoTranscript;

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

typedef enum GufoAudioDuplexState {
  GUFO_AUDIO_TURN_BASED = 0,
  GUFO_AUDIO_LISTENING = 1,
  GUFO_AUDIO_REPLY_READY = 2,
} GufoAudioDuplexState;

typedef enum GufoAudioTurn {
  GUFO_AUDIO_TURN_ENDED = 0,
  GUFO_AUDIO_TURN_CONTINUES = 1,
  GUFO_AUDIO_TURN_YIELDED = 2,
} GufoAudioTurn;

typedef struct GufoAudioItemFeatures {
  bool images;
  bool system_messages;
  bool consumed;
} GufoAudioItemFeatures;

typedef enum GufoAudioItemRole {
  GUFO_AUDIO_ITEM_USER = 0,
  GUFO_AUDIO_ITEM_SYSTEM = 1,
  GUFO_AUDIO_ITEM_TOOL = 2,
} GufoAudioItemRole;

typedef enum GufoAudioImageDetail {
  GUFO_AUDIO_IMAGE_AUTO = 0,
  GUFO_AUDIO_IMAGE_LOW = 1,
  GUFO_AUDIO_IMAGE_HIGH = 2,
} GufoAudioImageDetail;

/* A picture when `image` is not empty, and text otherwise. */
typedef struct GufoAudioItemPart {
  GufoServeBytes text;
  /* An encoded PNG, JPEG or WebP file. */
  GufoServeBytes image;
  GufoAudioImageDetail detail;
} GufoAudioItemPart;

typedef struct GufoAudioItem {
  GufoServeBytes id;
  GufoAudioItemRole role;
  /* Of a tool result. */
  GufoServeBytes call_id;
  const GufoAudioItemPart* parts;
  size_t part_count;
} GufoAudioItem;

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
  GufoAudioTurn turn;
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
                       GufoServeBytes arguments, GufoServeBytes call_id);
} GufoAudioReplyEvents;

/* A model that hears. */
typedef struct GufoAsrModel {
  void* context;
  void (*free)(void* context);

  /* Its own name, which may be empty, and its backend; valid as long as the
   * model. */
  GufoServeBytes name;
  GufoServeBytes backend;
  /* It admits overlapping requests itself, and the limits below are its own.
   * Without this, requests run one at a time. */
  bool native;
  uint64_t maximum_audio_seconds;
  size_t default_new_tokens;
  size_t maximum_new_tokens;
  uint32_t input_sample_rate;
  bool supports_live;
  bool supports_voice;

  /* Transcribes. Sets `result` also when the model refuses, but not when it
   * throws. */
  bool (*transcribe)(void* context, const GufoAsrInput* input,
                     const GufoTranscriptionEvents* events, void** result,
                     const GufoAudioModelOut* out);
  void (*result_read)(void* result, GufoTranscript* transcript);
  /* The times and further facts of a result as a JSON object; fails with the
   * reason they are invalid. */
  bool (*result_timestamps)(void* result, bool segments, bool words,
                            const GufoAudioModelOut* out);
  void (*result_free)(void* result);

  /* Sets `live` to a stream of audio at `rate`, or fails. `cancel` is copied
   * and must work until the stream is freed. */
  bool (*live_open)(void* context, uint32_t rate, GufoServeBytes language,
                    const GufoAudioCancel* cancel, void** live,
                    const GufoAudioModelOut* out);
  /* Send new text to `out`; the result of live_finish is the whole text. */
  bool (*live_push)(void* live, const float* samples, size_t sample_count,
                    const GufoAudioModelOut* out);
  bool (*live_finish)(void* live, const GufoAudioModelOut* out);
  void (*live_free)(void* live);

  /* Sets `conversation` to one that hears audio at `rate`, or fails. */
  bool (*conversation_open)(void* context, uint32_t rate, void** conversation,
                            const GufoAudioModelOut* out);
  void (*conversation_free)(void* conversation);
  /* A user turn has audio that is not committed. */
  bool (*audio_open)(void* conversation);
  bool (*supports_response_options)(void* conversation);
  /* Sends each voice a client may choose to `out`. */
  bool (*voices)(void* conversation, const GufoAudioModelOut* out);
  bool (*configure)(void* conversation,
                    const GufoAudioConversationSettings* settings,
                    const GufoAudioModelOut* out);
  bool (*append_audio)(void* conversation, const float* samples,
                       size_t sample_count, const GufoAudioModelOut* out);
  /* Sets `committed` to false when the turn was empty. */
  bool (*commit_audio)(void* conversation, bool* committed,
                       const GufoAudioModelOut* out);
  bool (*clear_audio)(void* conversation, const GufoAudioModelOut* out);
  /* Keeps the first `samples` of the last reply's speech. */
  bool (*truncate_reply)(void* conversation, size_t samples,
                         const GufoAudioModelOut* out);
  bool (*add_tool_outputs)(void* conversation, const GufoServeBytes* outputs,
                           size_t output_count, const GufoAudioModelOut* out);
  bool (*delete_user_turn)(void* conversation, const GufoAudioModelOut* out);
  /* Answers the conversation so far and fills `reply`. */
  bool (*respond)(void* conversation,
                  const GufoAudioConversationSettings* settings,
                  const GufoAudioReplyEvents* events, GufoAudioReply* reply,
                  const GufoAudioModelOut* out);
  GufoAudioDuplexState (*duplex_state)(void* conversation);
  size_t (*duplex_unit_samples)(void* conversation);
  bool (*interrupt)(void* conversation, const GufoAudioModelOut* out);
  void (*item_features)(void* conversation, GufoAudioItemFeatures* features);
  bool (*add_item)(void* conversation, const GufoAudioItem* item,
                   const GufoAudioModelOut* out);
  /* Sends the ID of each item read since the last call to `out`. */
  bool (*take_consumed_items)(void* conversation, const GufoAudioModelOut* out);
} GufoAsrModel;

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

typedef struct GufoTtsSampling {
  size_t max_new_tokens;
  bool sample;
  bool predictor_sample;
  uint32_t seed;
  size_t top_k;
  size_t predictor_top_k;
  float temperature;
  float top_p;
  float predictor_temperature;
  float predictor_top_p;
  float repetition_penalty;
} GufoTtsSampling;

/* One request to speak. */
typedef struct GufoTtsInput {
  GufoServeBytes text;
  GufoServeBytes speaker;
  GufoServeBytes language;
  GufoServeBytes instruct;
  /* A recording of the voice, interleaved; no samples without one. */
  const float* reference_samples;
  size_t reference_sample_count;
  uint32_t reference_sample_rate;
  uint32_t reference_channels;
  GufoServeBytes reference_text;
  bool speaker_embedding_only;
  GufoTtsSampling sampling;
} GufoTtsInput;

typedef enum GufoAudioInput {
  GUFO_AUDIO_INPUT_TEXT = 0,
  /* No text came in time. */
  GUFO_AUDIO_INPUT_WAITING = 1,
  /* The text is complete. */
  GUFO_AUDIO_INPUT_END = 2,
  GUFO_AUDIO_INPUT_CANCELLED = 3,
} GufoAudioInput;

/* Audio of one call, valid during on_result. */
typedef struct GufoSpeechAudio {
  const float* samples;
  size_t sample_count;
  uint32_t sample_rate;
  size_t codec_steps;
} GufoSpeechAudio;

/* What one speak call asks and reports. Any thread may call these. */
typedef struct GufoSpeechEvents {
  void* call;
  bool (*cancelled)(void* call);
  /* Takes samples as they are made; false stops the model. NULL when only the
   * whole audio is wanted. */
  bool (*on_audio)(void* call, const float* samples, size_t sample_count);
  /* Waits for the next text and writes it in one call. NULL when the request
   * has its whole text. */
  GufoAudioInput (*next_text)(void* call, uint64_t wait_ms,
                              GufoServeWriteFn write, void* write_ctx);
  /* All of the audio, once, before a call that succeeded returns. */
  void (*on_result)(void* call, const GufoSpeechAudio* audio);
} GufoSpeechEvents;

/* A model that speaks. */
typedef struct GufoTtsModel {
  void* context;
  void (*free)(void* context);

  /* Valid as long as the model, as are the ranges below. */
  GufoServeBytes name;
  GufoServeBytes backend;
  uint32_t sample_rate;
  GufoTtsVariant variant;
  bool unconditioned;
  bool require_voice;
  bool reference_presets;
  GufoTtsMode reference_audio;
  GufoTtsMode instructions;
  GufoServeBytes default_voice;
  const GufoServeBytes* voices;
  size_t voice_count;
  /* It admits overlapping requests itself. */
  bool concurrent;
  /* It reads a request's text while it speaks. */
  bool text_streaming;
  /* The values of a request that sets none. */
  GufoTtsSampling defaults;

  bool (*speak)(void* context, const GufoTtsInput* input,
                const GufoSpeechEvents* events, const GufoAudioModelOut* out);
} GufoTtsModel;

#ifdef __cplusplus
}
#endif

#endif /* GUFO_AUDIO_MODEL_H */
