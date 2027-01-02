#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/options.hpp"

namespace gufo::ext {

struct TranscriptionTimings {
  double decode_audio_ms{0.0};
  double feature_extraction_ms{0.0};
  double audio_encoder_ms{0.0};
  double text_decoder_ms{0.0};
  /// Wall time of the call, including `queue_ms`.
  double total_ms{0.0};
  /// Total time the request spent blocked behind other requests, summed over
  /// every wait in the runner, including waits between its own chunks.
  /// Negative when the runner does not report it. Set on failure and
  /// cancellation too where the runner measured it.
  double queue_ms{-1.0};
};

struct TranscriptionRequest {
  std::span<const std::byte> wav;
  std::string context;
  std::optional<std::string> language;
  std::size_t max_new_tokens{256};
  /// Alternative to WAV for live sessions: normalized mono audio at 16 kHz.
  /// Exactly one audio source must be supplied.
  std::span<const float> pcm16k;
  /// Cumulative UTF-8 transcript, called during generation. Returning false
  /// cancels the operation; the view is valid only during the callback.
  std::function<bool(std::string_view)> on_text;
};

/// Origin of reported timestamps, not an accuracy guarantee.
enum class TranscriptionTimestampSource {
  kNative,
  kForcedAlignment,
  kChunkBounds
};

/// Seconds from the beginning of the supplied audio. Overlap is permitted.
struct TranscriptionSegment {
  double start{0.0};
  double end{0.0};
  std::string text;
  /// Anonymous label stable for this transcription; absent when unknown.
  std::optional<std::string> speaker;
};

struct TranscriptionWord {
  double start{0.0};
  double end{0.0};
  std::string text;
  std::optional<std::string> speaker;
};

/// Provider evidence from executed work, not merely a requested backend.
struct TranscriptionDeviceProof {
  std::string backend;
  std::string device_type;
  std::string device_name;
  bool execution_verified{false};
  bool cpu_fallback{true};
};

struct TranscriptionInferenceProvenance {
  std::string source;
  TranscriptionDeviceProof audio_encoder;
  TranscriptionDeviceProof text_decoder;
};

struct TranscriptionResult {
  std::string language;
  std::string text;
  std::string decoded;
  std::vector<std::uint32_t> generated_ids;
  std::uint32_t sample_rate{16000};
  std::size_t audio_samples{0};
  std::size_t mel_frames{0};
  std::size_t audio_tokens{0};
  std::size_t prompt_tokens{0};
  std::size_t chunks{0};
  TranscriptionTimings timings;
  /// Set by a failed Transcribe when the request's audio could not be
  /// decoded: the caller's input, not the model, is at fault.
  bool invalid_audio{false};
  /// Optional timed results; empty keeps text-only providers unchanged.
  /// Bounds must be finite, 0 <= start <= end <= audio_samples/sample_rate.
  /// The host clamps a bound at most one second outside the audio; any other
  /// invalid row drops every time, never the text, and marks the result
  /// incomplete. Provider order and overlapping speakers are preserved. No
  /// chunk-local speaker renumbering or generated word timing is performed by
  /// the host.
  std::vector<TranscriptionSegment> segments;
  std::vector<TranscriptionWord> words;
  /// Required when the corresponding vector is non-empty.
  std::optional<TranscriptionTimestampSource> segment_timestamp_source;
  std::optional<TranscriptionTimestampSource> word_timestamp_source;
  /// The decoder or alignment did not finish the requested transcription.
  bool incomplete{false};
  /// Provider-reported alignment status; absent when no alignment was run.
  std::optional<std::string> alignment_status;
  std::size_t unaligned_words{0};
  std::optional<std::string> timestamp_failure_reason;
  /// Absent when the provider cannot verify actual component execution.
  std::optional<TranscriptionInferenceProvenance> inference_provenance;
  /// Exact generated-token usage when the provider does not expose token IDs.
  /// Absent: generated_ids.size() is the available usage count.
  std::optional<std::size_t> generated_token_count;
  /// Reports a non-empty `decoded` as `raw_model_text` in JSON results. Off by
  /// default: decoder output can hold internal markup clients should not see.
  bool report_raw_model_text{false};
  /// Set on failure when the provider rejects a request field such as the
  /// prompt or language. Use invalid_audio for audio decoding failures.
  bool invalid_request{false};
};

/// Polled while a call works; true asks it to stop. It is valid until that call
/// returns, or for a stream until the stream is destroyed. The services of
/// `gufo serve` answer true to a later poll.
using CancellationCheck = std::function<bool()>;

/// Incremental transcription of one audio stream: text is decoded while the
/// audio is still arriving. Samples are mono floats at the rate the stream
/// was created with.
class LiveTranscription {
public:
  using Text = std::function<bool(std::string_view)>;
  virtual ~LiveTranscription() = default;
  virtual bool Push(std::span<const float> samples, const Text& on_text,
                    std::string* error) = 0;
  /// Flushes the audio and ends the transcript.
  virtual bool Finish(const Text& on_text, std::string* error) = 0;
  virtual const std::string& text() const = 0;
};

/// How a live transcription stream is opened.
struct LiveTranscriptionOptions {
  /// Sample rate of the pushed audio, in Hz.
  std::uint32_t rate{16000};
  /// As TranscriptionRequest::language; empty lets the model detect it.
  std::optional<std::string> language{};
  /// As TranscriptionRequest::context.
  std::string context{};
  /// Maximum generated tokens per live audio piece; zero uses the runner's
  /// default budget.
  std::size_t max_new_tokens{0};
  /// Optional cancellation predicate polled while a live pass waits or decodes.
  CancellationCheck is_cancelled{};
};

/// One spoken conversation with a model that hears and speaks. User audio
/// is consumed as it arrives (prefilling the model while the user speaks),
/// replies stream text and speech, and the context keeps every turn.
class VoiceConversation {
public:
  struct Settings {
    std::string instructions;
    /// Function objects (name, description, parameters), as JSON.
    std::vector<std::string> tools;
    bool audio_output{true};
    /// Reason before a text answer.
    bool reasoning{false};
    std::size_t max_output_tokens{4096};
    std::optional<std::uint64_t> seed;
    /// One of voices() for spoken replies; empty: the conversation's own.
    std::string voice;
    /// Respond only, when supports_response_options(): instructions for this
    /// reply, given after the conversation as a system message.
    std::string response_instructions;
    /// False: the reply must not call tools, though the context lists them.
    bool call_tools{true};
    /// Respond only, when supports_response_options(): the reply leaves the
    /// context when it ends (an out-of-band reply), with its instructions.
    bool out_of_band{false};
  };
  /// A conversation remains either turn-based or continuous for its lifetime.
  enum class DuplexState { kTurnBased, kListening, kReplyReady };
  /// A continuous reply can span multiple Respond calls. On yield the
  /// client discards all queued speech, so return it with an empty reply
  /// when the user takes the floor after kEnded but before playback ends.
  enum class Turn { kEnded, kContinues, kYielded };
  struct ToolCall {
    std::string name;
    std::string arguments;  ///< JSON object
    /// Optional duplex identifier returned to AddToolOutput. Use a unique
    /// UTF-8 string of at most 64 bytes with no NUL, or leave empty for a
    /// host-assigned ID. That ID is not reported back, so set one whenever
    /// two calls can be pending. Turn-based results carry no ID and arrive
    /// in the order the client sent them.
    std::string call_id{};
  };
  struct Reply {
    std::string reasoning, text;
    std::vector<ToolCall> calls;
    std::size_t audio_samples{}, input_tokens{}, output_tokens{};
    bool cancelled{false};
    /// Ended by the output budget or the context, not by the model.
    bool incomplete{false};
    double first_text_ms{-1}, first_audio_ms{-1}, total_ms{};
    /// Continuous only. Return kContinues for a non-final unit, kEnded for
    /// normal completion or kYielded to stop playback on interruption.
    Turn turn{Turn::kEnded};
  };
  /// Valid until Respond returns; `cancelled` is a CancellationCheck.
  struct Callbacks {
    std::function<bool(std::string_view)> on_reasoning, on_text;
    /// 24 kHz mono samples.
    std::function<bool(std::span<const float>)> on_audio;
    std::function<bool()> cancelled;
  };
  /// What the conversation takes and reports beyond user text and tool
  /// results. Constant for its lifetime. Clients see all three when at least
  /// one is true.
  struct ItemFeatures {
    /// AddItem takes pictures in user messages.
    bool images{false};
    /// A system item is a message at that point of the conversation. Without
    /// this it joins Settings::instructions, through Configure.
    bool system_messages{false};
    /// TakeConsumedItems reports the items the model has read.
    bool consumed{false};
  };
  enum class ImageDetail { kAuto, kLow, kHigh };
  struct ItemPart {
    std::string text;
    /// An encoded PNG, JPEG or WebP file, not yet decoded or checked. Empty
    /// for text.
    std::vector<std::uint8_t> image{};
    /// How closely to look at the picture, in the model's own terms. kAuto is
    /// the provider's default.
    ImageDetail detail{ImageDetail::kAuto};
  };
  struct Item {
    enum class Role { kUser, kSystem, kTool };
    /// At most 64 bytes. With `consumed`, no two unread items share one.
    std::string id;
    Role role{Role::kUser};
    /// Of a tool result: the ToolCall::call_id it answers.
    std::string call_id{};
    /// In the client's order. A tool result is one text part.
    std::vector<ItemPart> parts{};
  };
  virtual ~VoiceConversation() = default;
  /// Applies to the next turn; instructions and tools rebuild the context.
  virtual bool Configure(const Settings& settings, std::string* error) = 0;
  /// Mono samples at the input rate of the conversation; the first append
  /// opens a user turn.
  virtual bool AppendAudio(std::span<const float> samples,
                           std::string* error) = 0;
  /// Closes the user audio turn; false (with no error) when it is empty.
  virtual bool CommitAudio(std::size_t* samples, std::string* error) = 0;
  virtual bool ClearAudio(std::string* error) = 0;
  virtual bool audio_open() const = 0;
  virtual bool AddUserText(std::string_view text, std::string* error) = 0;
  /// Results of the previous reply's calls, in order, as one tool turn.
  virtual bool AddToolOutputs(std::span<const std::string> outputs,
                              std::string* error) = 0;
  virtual bool Respond(const Settings& settings, const Callbacks& callbacks,
                       Reply* reply, std::string* error) = 0;
  /// Keeps only the first samples (24 kHz) of the last reply's speech in the
  /// context, as far as the user heard it; the turn stays closed.
  virtual bool TruncateReply(std::size_t samples, std::string* error) = 0;
  /// Names a client may select as Settings::voice. Empty: replies speak only
  /// the conversation's own voice, which has no name.
  virtual std::vector<std::string> voices() const { return {}; }
  /// Removes the latest user turn (audio or text) from the context. Gufo calls
  /// it only when that turn is closed and nothing followed it. Conversations
  /// that cannot remove turns keep the default, which fails.
  /// Whether Respond honours Settings::response_instructions and
  /// out_of_band, and Configure and Respond honour call_tools. Without them a
  /// client asking for these gets an error.
  virtual bool supports_response_options() const { return false; }
  virtual bool DeleteUserTurn(std::string* error) {
    *error = "this conversation cannot delete items";
    return false;
  }
  /// Turn-based conversations keep client or VAD boundaries. Continuous
  /// conversations consume silence too, without CommitAudio. After each
  /// append, kReplyReady requests Respond, even for an empty final unit.
  [[nodiscard]] virtual DuplexState duplex_state() const noexcept {
    return DuplexState::kTurnBased;
  }
  /// Constant unit length in 24 kHz mono samples, or zero when unspecified.
  /// Accept any append up to this size. Refusing one ends the open reply.
  [[nodiscard]] virtual std::size_t duplex_unit_samples() const noexcept {
    return 0;
  }
  /// Stop the continuous reply and discard any ready output. Serialized
  /// with AppendAudio and Respond, including after inference. Preserve any
  /// partial input for the next append. Continuous providers implement
  /// this. It can run with no reply open or after a cancelled Respond.
  /// Keep calls that a Respond returned without `cancelled` or
  /// `incomplete`: the client still receives them and can answer.
  virtual bool Interrupt(std::string* error) {
    *error = "this conversation cannot be interrupted";
    return false;
  }
  /// One continuous tool result. Calls may finish out of order while audio
  /// keeps arriving. Borrowed strings are valid only during this call.
  virtual bool AddToolOutput(std::string_view /*call_id*/,
                             std::string_view /*output*/, std::string* error) {
    *error = "this conversation cannot accept duplex tool results";
    return false;
  }
  [[nodiscard]] virtual ItemFeatures item_features() const noexcept {
    return {};
  }
  /// A user message, a system message, or one continuous tool result.
  /// Turn-based tool results arrive through AddToolOutputs, and spoken
  /// messages as audio. This is the only place to refuse an item, so check
  /// all of it here, including whether there is room. The client gets the
  /// error and can send the item again. An accepted item waits until the model
  /// reads it: Interrupt and ClearAudio do not drop it. The default forwards
  /// text to AddUserText or AddToolOutput and refuses everything else.
  virtual bool AddItem(const Item& item, std::string* error) {
    std::string text;
    for (const auto& part : item.parts) {
      if (!part.image.empty()) {
        *error = "this conversation cannot accept pictures";
        return false;
      }
      text += part.text;
    }
    switch (item.role) {
      case Item::Role::kUser:
        return AddUserText(text, error);
      case Item::Role::kTool:
        return AddToolOutput(item.call_id, text, error);
      case Item::Role::kSystem:
        break;
    }
    *error = "this conversation cannot accept system messages";
    return false;
  }
  /// IDs of items AddItem accepted that are now in the context as a whole,
  /// also when the model stays silent. Report each once. Gufo asks after every
  /// call that can read items, and before it starts a reply.
  virtual std::vector<std::string> TakeConsumedItems() { return {}; }
};

/// Abstract capability runner for speech recognition models.
class AsrRunner {
public:
  virtual ~AsrRunner() = default;

  [[nodiscard]] virtual bool Transcribe(const TranscriptionRequest& request,
                                        const CancellationCheck& is_cancelled,
                                        TranscriptionResult* result,
                                        std::string* error = nullptr) = 0;

  /// Public model ID when the service names none; empty keeps the core
  /// default.
  [[nodiscard]] virtual std::string ModelId() const { return {}; }
  /// Generation budget, in TranscriptionRequest::max_new_tokens units, of a
  /// request that names none: an OpenAI client that sends no `max_tokens`, a
  /// realtime turn or `gufo transcribe` without `--max-tokens`. A provider
  /// that splits audio into chunks (Qwen3-ASR) applies it to each chunk;
  /// one that decodes the whole input at once applies it to the request.
  /// Positive and at most MaximumNewTokens(). Existing providers keep 256.
  [[nodiscard]] virtual std::size_t DefaultNewTokens() const { return 256; }
  /// Largest `max_tokens` an HTTP request may ask for, in the same units;
  /// at least DefaultNewTokens(). Existing providers retain the 512-token
  /// guard. The CLI takes any `--max-tokens` that fits its `--context`.
  [[nodiscard]] virtual std::size_t MaximumNewTokens() const { return 512; }
  /// Maximum input duration in whole seconds; must be positive.
  /// Existing providers retain the 30-minute input guard.
  [[nodiscard]] virtual std::uint64_t MaximumAudioSeconds() const {
    return 1800;
  }
  /// Sample rate, 8000 to 192000 Hz, of the audio serve passes to Transcribe:
  /// uploads to POST /v1/audio/transcriptions and committed realtime buffers
  /// are resampled once, straight to it. At 16000 the request carries
  /// `pcm16k`; any other rate arrives as mono IEEE float32 WAV in `wav`, with
  /// no 16 kHz step in between. `gufo transcribe` passes the audio file in
  /// `wav` at its own rate; live streams declare theirs.
  [[nodiscard]] virtual std::uint32_t InputSampleRate() const { return 16000; }
  /// Execution backend reported by the provider, not a dispatch qualification.
  [[nodiscard]] virtual std::string BackendName() const { return "native-hip"; }
  /// Live transcription of a stream at rate Hz; null with an error when the
  /// model has none.
  [[nodiscard]] virtual std::unique_ptr<LiveTranscription>
  CreateLiveTranscription(std::uint32_t rate, std::string* error) {
    (void)rate;
    if (error != nullptr)
      *error = "live transcription is not supported by this model";
    return nullptr;
  }
  /// Live transcription with a language and context. The default ignores
  /// both and opens CreateLiveTranscription(options.rate); override it to
  /// honour them.
  [[nodiscard]] virtual std::unique_ptr<LiveTranscription>
  CreateLiveTranscription(const LiveTranscriptionOptions& options,
                          std::string* error) {
    return CreateLiveTranscription(options.rate, error);
  }
  [[nodiscard]] virtual bool SupportsLiveTranscription() const { return false; }
  /// A spoken conversation whose user audio arrives at rate Hz.
  [[nodiscard]] virtual std::unique_ptr<VoiceConversation>
  CreateVoiceConversation(std::uint32_t rate, std::string* error) {
    (void)rate;
    if (error != nullptr)
      *error = "spoken conversations are not supported by this model";
    return nullptr;
  }
  [[nodiscard]] virtual bool SupportsVoiceConversation() const { return false; }
};

/// Model artifacts and capacity for an ASR runner. projector_path is an
/// explicit sidecar (for example an mmproj GGUF); empty lets the provider
/// resolve its own.
struct AsrRunnerOptions {
  std::string model_root;
  std::size_t maximum_context_tokens{1024};
  std::string projector_path;
  /// The explicit command-line values of the options the provider declares
  /// for this command (see TextRunnerOptions::provider_options).
  ParsedOptions provider_options{};
};

using AsrProbe = bool (*)(std::string_view model_root);
using AsrArtifactResolver = bool (*)(std::string_view model_root,
                                     std::string* error);
using AsrRunnerFactory = std::unique_ptr<AsrRunner> (*)(
    const std::string& model_root, std::size_t maximum_context_tokens,
    std::string* error);
using AsrRunnerOptionsFactory = std::unique_ptr<AsrRunner> (*)(
    const AsrRunnerOptions& options, std::string* error);

struct AsrProvider {
  std::string id;
  AsrProbe probe = nullptr;
  AsrArtifactResolver resolve = nullptr;
  AsrRunnerFactory create = nullptr;
  /// Preferred over create when set; receives the projector path.
  AsrRunnerOptionsFactory create_with_options = nullptr;
};

void RegisterAsrProvider(AsrProvider provider);
const AsrProvider* FindAsrProvider(std::string_view id);
const AsrProvider* ProbeAsrProvider(std::string_view model_root);

}  // namespace gufo::ext
