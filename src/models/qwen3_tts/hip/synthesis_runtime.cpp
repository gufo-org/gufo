#include "src/models/qwen3_tts/hip/synthesis_runtime.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/models/qwen3_tts/audio.hpp"
#include "src/models/qwen3_tts/hip/speaker_encoder_runtime.hpp"
#include "src/models/qwen3_tts/hip/speech_decoder_runtime.hpp"
#include "src/models/qwen3_tts/hip/speech_encoder_runtime.hpp"
#include "src/models/qwen3_tts/hip/talker_runtime.hpp"
#include "src/models/qwen3_tts/npu/speaker_encoder_npu.hpp"
#include "src/models/qwen3_tts/npu/speech_decoder_npu.hpp"
#include "src/models/qwen3_tts/npu/speech_encoder_npu.hpp"
#include "src/models/qwen3_tts/npu/talker_npu.hpp"
#include "src/models/qwen3_tts/prefix_cache.hpp"
#include "src/models/qwen3_tts/sampling.hpp"
#include "src/models/qwen3_tts/text_wait.hpp"
#include "src/models/qwen3_tts/tokenizer.hpp"

namespace gufo::models::qwen3_tts::hip {
namespace {

void SetError(std::string* error, std::string_view message) {
  if (error != nullptr) {
    error->assign(message);
  }
}

bool SameAudio(const AudioBuffer& left, const AudioBuffer& right) {
  return left.sample_rate == right.sample_rate &&
         left.channels == right.channels && left.samples == right.samples;
}

/// Frames of the next streamed chunk: 1, 1, 2, 3, 4, 6, 9, 14, then 16.
///
/// The first frame plays as soon as it exists. Every later chunk adds one frame
/// to half of the audio already sent, so it arrives before that audio ends when
/// speech is generated at 1.5x real time or faster. Longer chunks cost the
/// waveform decoder less per frame.
std::size_t NextStreamChunkFrames(std::size_t emitted_frames) noexcept {
  return std::min<std::size_t>((emitted_frames / 2) + 1, 16);
}

constexpr std::chrono::milliseconds kFrameAudio{80};

/// What a pass over prompts costs besides their tokens, in tokens.
constexpr std::size_t kPromptPassRows = 32;

struct PromptTokens {
  std::vector<std::uint32_t> input;
  std::vector<std::uint32_t> instruction;
  /// Live text in the official dual-track layout: `input` holds only the
  /// text tokens of the prompt, and generation reads the rest, starting with
  /// `live_text`, one token per frame as it arrives.
  bool dual_track{false};
  /// Whether `input` holds the whole text.
  bool end_of_text{true};
  std::vector<std::uint32_t> live_text;
};

struct NativePrompt {
  TalkerPromptOutput talker;
  SpeechEncoderOutput reference_codes;
  bool prepend_reference_audio{false};
};

struct BaseAudioFeatures {
  AudioBuffer audio;
  SpeakerEncoderOutput speaker;
  std::unique_ptr<SpeechEncoderOutput> speech;
};

/// How long one call to `SynthesisRequest::next_text` waits, which bounds
/// how late a generation that needs text notices it, a cancellation or a
/// stall.
constexpr auto kTextPollWait = std::chrono::milliseconds(10);
constexpr std::string_view kTextUnspokenError =
    "Qwen3-TTS speech ended before its text input";
/// The empty assistant prompt: text goes between its first three and last
/// five tokens.
constexpr std::size_t kAssistantPrefixTokens = 3;
constexpr std::size_t kAssistantSuffixTokens = 5;
/// The tokens around a reference transcript.
constexpr std::size_t kReferenceFrame = 5;
/// More text tokens than any request has.
constexpr std::size_t kMaximumPromptText = std::size_t{1} << 32U;

/// The caller's live text (`SynthesisRequest::next_text`). Hands it out in
/// pieces that end where a pre-token must start (`StableTextPrefix`), so the
/// pieces encode to the IDs of the whole text. Used by one thread at a time.
class TextFeed {
public:
  explicit TextFeed(const SynthesisRequest& request)
      : request_(request), pending_(request.text), text_(request.text) {}

  /// Waits at most `wait` for text and appends the text that can no longer
  /// change tokens to `stable`. `received` reports progress: a stable piece,
  /// the end, or other than whitespace while little text is held back (a
  /// word still arriving), but not an unbounded run without a cut.
  [[nodiscard]] bool Poll(std::chrono::milliseconds wait, std::string* stable,
                          bool* received, std::string* error) {
    *received = false;
    if (StableTextPrefix(pending_) != 0) {
      wait = std::chrono::milliseconds(0);
    }
    // Take what is already queued, without waiting again.
    for (std::size_t call = 0; !ended_ && call < kMaximumChunksPerPoll;
         ++call) {
      std::string chunk;
      const ext::TtsTextInput input = request_.next_text(
          &chunk, call == 0 ? wait : std::chrono::milliseconds(0));
      if (input == ext::TtsTextInput::kCancelled) {
        SetError(error, "Qwen3-TTS text input cancelled");
        return false;
      }
      if (input == ext::TtsTextInput::kWaiting) {
        break;
      }
      if (input == ext::TtsTextInput::kEnd) {
        ended_ = true;
        *received = true;
        break;
      }
      *received =
          *received || chunk.find_first_not_of(" \t\r\n") != std::string::npos;
      pending_ += chunk;
      text_ += chunk;
    }
    const std::size_t length =
        ended_ ? pending_.size() : StableTextPrefix(pending_);
    stable->append(pending_, 0, length);
    pending_.erase(0, length);
    *received = (*received && pending_.size() <= kMaximumHeldBytes) ||
                length != 0 || ended_;
    return true;
  }

  [[nodiscard]] bool ended() const noexcept { return ended_; }
  /// Whether text other than whitespace is held back for later pieces.
  [[nodiscard]] bool holds_text() const noexcept {
    return pending_.find_first_not_of(" \t\r\n") != std::string::npos;
  }
  /// All text so far.
  [[nodiscard]] const std::string& text() const noexcept { return text_; }

private:
  static constexpr std::size_t kMaximumChunksPerPoll = 64;
  /// A word longer than this does not count as progress while it arrives.
  static constexpr std::size_t kMaximumHeldBytes = 64;
  const SynthesisRequest& request_;
  std::string pending_;
  std::string text_;
  bool ended_{false};
};

}  // namespace

struct SynthesisHipRuntime::Impl {
  using PromptBuilder = bool (Impl::*)(const SynthesisRequest&,
                                       const PromptTokens&, NativePrompt*,
                                       std::string*);

  [[nodiscard]] static std::unique_ptr<Impl> Create(
      const std::string& model_root, std::size_t maximum_context_tokens,
      ModelVariant variant, std::string* error, SynthesisDevice device) {
    auto impl =
        std::unique_ptr<Impl>(new Impl(maximum_context_tokens, variant));
    impl->device_ = device;
    if (!impl->Initialize(model_root, error)) {
      return nullptr;
    }
    return impl;
  }

  ~Impl() {
    if (worker_thread_.joinable()) {
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        stopping_ = true;
      }
      queue_cv_.notify_all();
      worker_thread_.join();
    }
  }

  [[nodiscard]] bool Generate(const SynthesisRequest& request,
                              const CancellationCheck& is_cancelled,
                              SynthesisResult* result, std::string* error) {
    if (!PrepareResult(result, error) || IsCancelled(is_cancelled, error)) {
      return false;
    }

    const bool batched = device_ == SynthesisDevice::kGpu &&
                         talker_hip_ != nullptr && decoder_hip_ != nullptr;
    PromptTokens tokens;
    std::optional<TextFeed> feed;
    if (request.next_text) {
      feed.emplace(request);
      if (!TokenizeLive(request, batched, *feed, is_cancelled, &tokens,
                        error)) {
        return false;
      }
      if (!tokens.dual_track) {
        feed.reset();
      }
    } else if (!Tokenize(request, &tokens, error)) {
      return false;
    }

    if (batched) {
      return GenerateBatchedGpu(request, std::move(tokens), is_cancelled,
                                result, error, feed ? &*feed : nullptr);
    }

    NativePrompt prompt;
    if (!(this->*prompt_builder_)(request, tokens, &prompt, error) ||
        !FitsContext(prompt.talker, request.max_new_tokens, error)) {
      return false;
    }

    if (request.on_audio) {
      return GenerateStreaming(request, prompt, is_cancelled, result, error);
    }
    if (device_ == SynthesisDevice::kNpu) {
      return GenerateOverlapped(request, prompt, is_cancelled, result, error);
    }
    TalkerGenerationOutput generated;
    if (!GenerateCodecFrames(request, prompt.talker, is_cancelled, &generated,
                             error) ||
        IsCancelled(is_cancelled, error)) {
      return false;
    }
    return Decode(prompt, generated, result, error);
  }

private:
  /// Tokenizes live text. In the batch worker the dual-track layout starts
  /// from the first word; a waiting slot sits out of the batch. Full ICL
  /// adds a text token (the transcript's, then the new text's) to every
  /// reference codec row of the prompt, so it starts once the text covers
  /// those rows. A text that ends before that, and every text of a serialized
  /// runner, which would hold every other request while it waits, is read
  /// whole and runs as if it had been given at once.
  [[nodiscard]] bool TokenizeLive(const SynthesisRequest& request, bool batched,
                                  TextFeed& feed,
                                  const CancellationCheck& is_cancelled,
                                  PromptTokens* tokens, std::string* error) {
    // The text tokens the prompt takes; live text brings the rest.
    std::size_t prompt_text = 1;
    tokens->dual_track = batched;
    if (batched && variant_ == ModelVariant::kBase &&
        !request.speaker_embedding_only) {
      std::vector<std::uint32_t> transcript;
      if (!tokenizer_.EncodeReferencePrompt(request.reference_text, &transcript,
                                            error)) {
        return false;
      }
      // The codec rows are codec_bos and the reference frames.
      const std::size_t rows = SpeechFrames(request.reference_audio) + 1;
      const std::size_t transcript_text =
          transcript.size() - std::min(transcript.size(), kReferenceFrame);
      // A transcript longer than its own audio leaves no row for new text,
      // so that text is read whole.
      prompt_text =
          transcript_text < rows ? rows - transcript_text : kMaximumPromptText;
    }
    if (!tokens->dual_track) {
      std::string ignored;
      while (!feed.ended()) {
        bool received = false;
        if (IsCancelled(is_cancelled, error) ||
            !feed.Poll(kTextPollWait, &ignored, &received, error)) {
          return false;
        }
      }
      SynthesisRequest whole = request;
      whole.text = feed.text();
      return Tokenize(whole, tokens, error);
    }
    if (!request.instruct.empty() &&
        !tokenizer_.EncodeInstructionPrompt(request.instruct,
                                            &tokens->instruction, error)) {
      return false;
    }
    // The first pieces are encoded inside the assistant prompt, as the whole
    // text would be, so a leading line break joins the template's.
    std::string first;
    std::vector<std::uint32_t> framed;
    constexpr std::size_t kFrame =
        kAssistantPrefixTokens + kAssistantSuffixTokens;
    auto last_text = std::chrono::steady_clock::now();
    while (framed.size() < kFrame + prompt_text) {
      if (feed.ended()) {
        if (framed.size() > kFrame) {
          tokens->dual_track = false;
          tokens->input = std::move(framed);
          return true;
        }
        SetError(error, "Qwen3-TTS text input is empty");
        return false;
      }
      bool received = false;
      if (IsCancelled(is_cancelled, error) ||
          !feed.Poll(kTextPollWait, &first, &received, error) ||
          (received &&
           !tokenizer_.EncodeAssistantPrompt(first, &framed, error))) {
        return false;
      }
      // The same stall bound as a waiting slot, though none is held yet.
      const auto now = std::chrono::steady_clock::now();
      if (received) {
        last_text = now;
      } else if (now - last_text >= TextWait::kStallTimeout) {
        SetError(error, TextWait::kStalledError);
        return false;
      }
    }
    // Every live token is projected alone (see ProjectTextRow), so the
    // prompt takes a fixed number and the audio does not depend on which
    // tokens arrived together.
    const auto text_begin =
        framed.begin() + static_cast<std::ptrdiff_t>(kAssistantPrefixTokens);
    const auto text_end =
        framed.end() - static_cast<std::ptrdiff_t>(kAssistantSuffixTokens);
    const auto live_begin =
        text_begin + static_cast<std::ptrdiff_t>(prompt_text);
    tokens->end_of_text = false;
    tokens->input.assign(framed.begin(), live_begin);
    tokens->input.insert(tokens->input.end(), text_end, framed.end());
    tokens->live_text.assign(live_begin, text_end);
    return true;
  }

  /// Projects one live text token into its embedding row. Each token is
  /// projected alone, when its frame needs it: the projection's rows depend
  /// on how many are computed together, live text arrives in arbitrary
  /// groups, and a burst of text must not stall the batch.
  [[nodiscard]] bool ProjectTextRow(std::uint32_t id, std::size_t hidden,
                                    std::vector<float>* row,
                                    std::string* error) {
    if (!talker_hip_->ProjectTextTokens(std::span<const std::uint32_t>(&id, 1),
                                        row, error)) {
      return false;
    }
    if (row->size() != hidden) {
      SetError(error, "Qwen3-TTS text projection has the wrong shape");
      return false;
    }
    return true;
  }

  [[nodiscard]] bool GenerateStreaming(const SynthesisRequest& request,
                                       const NativePrompt& prompt,
                                       const CancellationCheck& is_cancelled,
                                       SynthesisResult* result,
                                       std::string* error) {
    std::vector<std::uint32_t> codes;
    const std::size_t reference_frames =
        prompt.prepend_reference_audio ? prompt.reference_codes.frames : 0;
    if (reference_frames != 0)
      codes = prompt.reference_codes.codes;
    std::size_t decoded_frames = 0;
    std::size_t emitted_frames = 0;
    std::string stream_error;
    const auto emit = [&](const TalkerGenerationOutput& generated, bool flush) {
      const std::size_t pending = generated.frames - emitted_frames;
      if (pending == 0 ||
          (!flush && pending < NextStreamChunkFrames(emitted_frames)))
        return true;
      if (IsCancelled(is_cancelled, &stream_error))
        return false;
      codes.resize(reference_frames * 16);
      codes.insert(codes.end(), generated.codes.begin(), generated.codes.end());
      SpeechDecoderOutput audio;
      const bool first_reference = decoded_frames == 0 && reference_frames != 0;
      if (!(first_reference ? decoder_->DecodeAfterReference(
                                  codes, reference_frames + generated.frames,
                                  reference_frames, &audio, &stream_error)
                            : decoder_->DecodeIncremental(
                                  codes, reference_frames + generated.frames,
                                  decoded_frames, &audio, &stream_error)))
        return false;
      decoded_frames = reference_frames + generated.frames;
      emitted_frames = generated.frames;
      const auto samples = std::span<const float>(audio.samples);
      if (!request.on_audio(samples)) {
        stream_error = "Qwen3-TTS audio stream cancelled";
        return false;
      }
      result->sample_count += samples.size();
      return true;
    };
    TalkerGenerationOutput generated;
    if (!talker_->Generate(
            prompt.talker, request.max_new_tokens, request.sampling,
            is_cancelled, &generated, error,
            [&](const auto& progress) { return emit(progress, false); }) ||
        !emit(generated, true) || generated.frames == 0) {
      if (!stream_error.empty())
        SetError(error, stream_error);
      *result = {};
      return false;
    }
    result->sample_rate = 24000;
    result->code_groups = static_cast<std::uint32_t>(generated.code_groups);
    result->codes.assign(generated.codes.begin(), generated.codes.end());
    return true;
  }

  /// Buffered synthesis on the NPU: each 16-frame chunk decodes as soon as
  /// it is generated, between frames. Every model step runs on the NPU, and
  /// the talker/predictor program and the decoder's are separate hardware
  /// contexts, so decoding in between (rather than on a concurrent thread)
  /// costs one context switch each way per chunk instead of one per frame.
  /// The incremental decoder keeps every convolution and attention history, so
  /// the samples equal those of one Decode after generation.
  [[nodiscard]] bool GenerateOverlapped(const SynthesisRequest& request,
                                        const NativePrompt& prompt,
                                        const CancellationCheck& is_cancelled,
                                        SynthesisResult* result,
                                        std::string* error) {
    const std::size_t reference_frames =
        prompt.prepend_reference_audio ? prompt.reference_codes.frames : 0;
    bool failed = false;
    std::string decode_error;
    std::vector<float> samples;
    std::size_t decoded = 0, emitted = 0;
    const auto emit = [&](const TalkerGenerationOutput& generated, bool flush) {
      const std::size_t pending = generated.frames - emitted;
      if (failed || pending == 0 || (!flush && pending < 16))
        return !failed;
      std::vector<std::uint32_t> codes;
      if (reference_frames != 0)
        codes = prompt.reference_codes.codes;
      codes.resize(reference_frames * 16);
      codes.insert(codes.end(), generated.codes.begin(), generated.codes.end());
      const std::size_t frames = reference_frames + generated.frames;
      SpeechDecoderOutput audio;
      const bool first_reference = decoded == 0 && reference_frames != 0;
      if (!(first_reference
                ? decoder_->DecodeAfterReference(
                      codes, frames, reference_frames, &audio, &decode_error)
                : decoder_->DecodeIncremental(codes, frames, decoded, &audio,
                                              &decode_error))) {
        failed = true;
        return false;
      }
      decoded = frames;
      emitted = generated.frames;
      samples.insert(samples.end(), audio.samples.begin(), audio.samples.end());
      return true;
    };
    TalkerGenerationOutput generated;
    const bool generated_ok =
        talker_->Generate(
            prompt.talker, request.max_new_tokens, request.sampling,
            is_cancelled, &generated, error,
            [&](const auto& progress) { return emit(progress, false); }) &&
        emit(generated, true) && generated.frames != 0;
    if (!generated_ok || failed) {
      if (!decode_error.empty())
        SetError(error, decode_error);
      *result = {};
      return false;
    }
    SpeechDecoderOutput audio;
    audio.samples = std::move(samples);
    audio.sample_rate = 24000;
    PopulateResult(generated, std::move(audio), result);
    return true;
  }

  Impl(std::size_t maximum_context_tokens, ModelVariant variant)
      : maximum_context_tokens_(maximum_context_tokens), variant_(variant) {}

  [[nodiscard]] bool Initialize(const std::string& model_root,
                                std::string* error) {
    if (maximum_context_tokens_ == 0) {
      SetError(error, "Qwen3-TTS native context capacity must be positive");
      return false;
    }
    if (!SelectPromptBuilder(error) ||
        !Tokenizer::Load(model_root, &tokenizer_, error)) {
      return false;
    }
    if (device_ == SynthesisDevice::kNpu) {
      talker_ = npu::TalkerNpuRuntime::Create(model_root,
                                              maximum_context_tokens_, error);
    } else {
      auto hip_talker =
          TalkerHipRuntime::Create(model_root, maximum_context_tokens_, error);
      talker_hip_ = hip_talker.get();
      talker_ = std::move(hip_talker);
    }
    if (talker_ == nullptr) {
      return false;
    }
    if (device_ == SynthesisDevice::kNpu) {
      decoder_ = npu::SpeechDecoderNpuRuntime::Create(model_root, error);
    } else {
      auto hip_decoder = SpeechDecoderHipRuntime::Create(model_root, error);
      decoder_hip_ = hip_decoder.get();
      decoder_ = std::move(hip_decoder);
    }
    if (decoder_ == nullptr) {
      return false;
    }
    if (variant_ == ModelVariant::kBase &&
        !InitializeBaseEncoders(model_root, error)) {
      return false;
    }
    if (device_ == SynthesisDevice::kGpu && talker_hip_ != nullptr &&
        decoder_hip_ != nullptr) {
      worker_thread_ = std::thread([this] { WorkerLoop(); });
    }
    return true;
  }

  [[nodiscard]] bool SelectPromptBuilder(std::string* error) {
    switch (variant_) {
      case ModelVariant::kCustomVoice:
        prompt_builder_ = &Impl::BuildCustomVoicePrompt;
        return true;
      case ModelVariant::kVoiceDesign:
        prompt_builder_ = &Impl::BuildVoiceDesignPrompt;
        return true;
      case ModelVariant::kBase:
        prompt_builder_ = &Impl::BuildBasePrompt;
        return true;
      case ModelVariant::kUnsupported:
        SetError(error, "unsupported Qwen3-TTS variant");
        return false;
    }
    SetError(error, "unsupported Qwen3-TTS variant");
    return false;
  }

  [[nodiscard]] bool InitializeBaseEncoders(const std::string& model_root,
                                            std::string* error) {
    if (device_ == SynthesisDevice::kNpu)
      speech_encoder_ = npu::SpeechEncoderNpuRuntime::Create(model_root, error);
    else
      speech_encoder_ = SpeechEncoderHipRuntime::Create(model_root, error);
    if (speech_encoder_ == nullptr) {
      return false;
    }
    if (device_ == SynthesisDevice::kNpu)
      speaker_encoder_ =
          npu::SpeakerEncoderNpuRuntime::Create(model_root, error);
    else
      speaker_encoder_ = SpeakerEncoderHipRuntime::Create(model_root, error);
    return speaker_encoder_ != nullptr;
  }

  [[nodiscard]] static bool PrepareResult(SynthesisResult* result,
                                          std::string* error) {
    if (result == nullptr) {
      SetError(error, "Qwen3-TTS native result must not be null");
      return false;
    }
    *result = {};
    return true;
  }

  [[nodiscard]] static bool IsCancelled(const CancellationCheck& is_cancelled,
                                        std::string* error) {
    if (!is_cancelled || !is_cancelled()) {
      return false;
    }
    SetError(error, "Qwen3-TTS native generation cancelled");
    return true;
  }

  [[nodiscard]] bool Tokenize(const SynthesisRequest& request,
                              PromptTokens* tokens, std::string* error) const {
    if (!tokenizer_.EncodeAssistantPrompt(request.text, &tokens->input,
                                          error)) {
      return false;
    }
    return request.instruct.empty() ||
           tokenizer_.EncodeInstructionPrompt(request.instruct,
                                              &tokens->instruction, error);
  }

  [[nodiscard]] bool BuildCustomVoicePrompt(const SynthesisRequest& request,
                                            const PromptTokens& tokens,
                                            NativePrompt* prompt,
                                            std::string* error) {
    return talker_->BuildCustomVoicePrompt(
        tokens.input, tokens.instruction, request.speaker, request.language,
        &prompt->talker, error, tokens.dual_track, tokens.end_of_text);
  }

  [[nodiscard]] bool BuildVoiceDesignPrompt(const SynthesisRequest& request,
                                            const PromptTokens& tokens,
                                            NativePrompt* prompt,
                                            std::string* error) {
    if (request.instruct.empty()) {
      SetError(error, "Qwen3-TTS VoiceDesign requires a non-empty instruction");
      return false;
    }
    return talker_->BuildVoiceDesignPrompt(
        tokens.input, tokens.instruction, request.language, &prompt->talker,
        error, tokens.dual_track, tokens.end_of_text);
  }

  [[nodiscard]] bool BuildBasePrompt(const SynthesisRequest& request,
                                     const PromptTokens& tokens,
                                     NativePrompt* prompt, std::string* error) {
    BaseAudioFeatures* features =
        PrepareBaseAudio(request.reference_audio, error);
    if (features == nullptr) {
      return false;
    }

    std::vector<std::uint32_t> reference_ids;
    if (!request.speaker_embedding_only &&
        !PrepareBaseReference(request, *features, &reference_ids,
                              &prompt->reference_codes, error)) {
      return false;
    }
    prompt->prepend_reference_audio = !request.speaker_embedding_only;
    if (tokens.dual_track && prompt->prepend_reference_audio &&
        prompt->reference_codes.frames !=
            SpeechFrames(request.reference_audio)) {
      SetError(error, "Qwen3-TTS reference codec length is unexpected");
      return false;
    }
    return talker_->BuildVoiceClonePrompt(
        {
            .input_ids = tokens.input,
            .reference_ids = reference_ids,
            .reference_codes = prompt->reference_codes.codes,
            .speaker_embedding = features->speaker.embedding,
            .reference_frames = prompt->reference_codes.frames,
            .language = request.language,
            .icl_mode = !request.speaker_embedding_only,
            .dual_track = tokens.dual_track,
            .end_of_text = tokens.end_of_text,
        },
        &prompt->talker, error);
  }

  [[nodiscard]] BaseAudioFeatures* PrepareBaseAudio(const AudioBuffer& audio,
                                                    std::string* error) {
    if (audio.samples.empty()) {
      SetError(error, "Qwen3-TTS Base requires reference audio");
      return nullptr;
    }
    if (speaker_encoder_ == nullptr || speech_encoder_ == nullptr) {
      SetError(error, "Qwen3-TTS Base encoders are not initialized");
      return nullptr;
    }
    if (auto* hit = MruFind(base_audio_cache_, [&](const auto& cached) {
          return SameAudio(cached->audio, audio);
        })) {
      return hit->get();
    }

    SpeakerEncoderOutput speaker;
    if (!speaker_encoder_->Encode(audio, &speaker, error)) {
      return nullptr;
    }
    return MruInsert(base_audio_cache_,
                     std::make_unique<BaseAudioFeatures>(
                         BaseAudioFeatures{audio, std::move(speaker), nullptr}),
                     kMaxCachedBaseVoices, kMaxCachedBaseVoiceBytes,
                     [](const std::unique_ptr<BaseAudioFeatures>& cached) {
                       return cached->audio.samples.size() * sizeof(float);
                     })
        .get();
  }

  [[nodiscard]] bool PrepareBaseReference(
      const SynthesisRequest& request, BaseAudioFeatures& features,
      std::vector<std::uint32_t>* reference_ids,
      SpeechEncoderOutput* reference_codes, std::string* error) {
    if (request.reference_text.empty()) {
      SetError(error, "Qwen3-TTS Base ICL requires reference text");
      return false;
    }
    if (!tokenizer_.EncodeReferencePrompt(request.reference_text, reference_ids,
                                          error)) {
      return false;
    }
    if (features.speech != nullptr) {
      *reference_codes = *features.speech;
      return true;
    }
    auto encoded = std::make_unique<SpeechEncoderOutput>();
    if (!speech_encoder_->Encode(request.reference_audio, encoded.get(),
                                 error)) {
      return false;
    }
    *reference_codes = *encoded;
    features.speech = std::move(encoded);
    return true;
  }

  [[nodiscard]] bool FitsContext(const TalkerPromptOutput& prompt,
                                 std::size_t maximum_new_tokens,
                                 std::string* error) const {
    const std::size_t available =
        maximum_context_tokens_ -
        std::min(prompt.tokens, maximum_context_tokens_);
    if (maximum_new_tokens <= available) {
      return true;
    }
    SetError(error,
             "Qwen3-TTS prompt plus generated tokens exceeds native context "
             "capacity");
    return false;
  }

  [[nodiscard]] bool GenerateCodecFrames(const SynthesisRequest& request,
                                         const TalkerPromptOutput& prompt,
                                         const CancellationCheck& is_cancelled,
                                         TalkerGenerationOutput* generated,
                                         std::string* error) {
    const SamplingOptions& sampling = request.sampling;
    if (!talker_->Generate(prompt, request.max_new_tokens, sampling,
                           is_cancelled, generated, error)) {
      return false;
    }
    if (generated->frames != 0 && generated->code_groups == 16 &&
        generated->codes.size() == generated->frames * generated->code_groups) {
      return true;
    }
    SetError(error, "Qwen3-TTS native talker produced invalid codec frames");
    return false;
  }

  [[nodiscard]] bool Decode(const NativePrompt& prompt,
                            const TalkerGenerationOutput& generated,
                            SynthesisResult* result, std::string* error) {
    std::vector<std::uint32_t> decoder_codes;
    std::span<const std::uint32_t> codes_to_decode = generated.codes;
    std::size_t decoder_frames = generated.frames;
    if (prompt.prepend_reference_audio) {
      decoder_codes.reserve(prompt.reference_codes.codes.size() +
                            generated.codes.size());
      decoder_codes.insert(decoder_codes.end(),
                           prompt.reference_codes.codes.begin(),
                           prompt.reference_codes.codes.end());
      decoder_codes.insert(decoder_codes.end(), generated.codes.begin(),
                           generated.codes.end());
      codes_to_decode = decoder_codes;
      decoder_frames += prompt.reference_codes.frames;
    }

    SpeechDecoderOutput audio;
    if (!(prompt.prepend_reference_audio
              ? decoder_->DecodeAfterReference(codes_to_decode, decoder_frames,
                                               prompt.reference_codes.frames,
                                               &audio, error)
              : decoder_->Decode(codes_to_decode, decoder_frames, &audio,
                                 nullptr, error))) {
      return false;
    }
    PopulateResult(generated, std::move(audio), result);
    return true;
  }

  static void PopulateResult(const TalkerGenerationOutput& generated,
                             SpeechDecoderOutput audio,
                             SynthesisResult* result) {
    result->sample_rate = audio.sample_rate;
    result->code_groups = static_cast<std::uint32_t>(generated.code_groups);
    result->samples = std::move(audio.samples);
    result->sample_count = result->samples.size();
    result->codes.reserve(generated.codes.size());
    for (const std::uint32_t code : generated.codes) {
      result->codes.push_back(static_cast<std::int32_t>(code));
    }
  }

  struct BatchJob {
    const SynthesisRequest* request{nullptr};
    PromptTokens tokens;
    SynthesisResult* result{nullptr};

    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::vector<float>> ready_chunks;
    std::atomic<bool> stream_aborted{false};
    // Set by the caller's thread, which alone runs the request's cancellation
    // check: the check may read state the caller's audio callback writes.
    std::atomic<bool> cancel_requested{false};
    std::string error;
    bool ok{false};
    bool done{false};
    // Live text: the caller's thread appends token IDs that the worker has
    // not taken yet, and sets `text_end` with the last of them.
    std::vector<std::uint32_t> text_ids;
    bool text_end{false};
    // Set by the worker while the job's slot waits for text.
    std::atomic<bool> wants_text{false};
    // When text other than whitespace last arrived (steady clock ticks), so
    // a client still writing a word does not count as stalled.
    std::atomic<std::chrono::steady_clock::rep> text_seen{0};

    [[nodiscard]] bool Cancelled() const {
      return stream_aborted.load(std::memory_order_acquire) ||
             cancel_requested.load(std::memory_order_acquire);
    }

    void PushChunk(std::vector<float> samples) {
      {
        std::lock_guard<std::mutex> lock(mutex);
        ready_chunks.push_back(std::move(samples));
      }
      cv.notify_one();
    }

    void FinishOk() {
      {
        std::lock_guard<std::mutex> lock(mutex);
        if (done) {
          return;
        }
        ok = true;
        done = true;
      }
      cv.notify_one();
    }

    void FinishError(std::string message) {
      {
        std::lock_guard<std::mutex> lock(mutex);
        if (done) {
          return;
        }
        error = std::move(message);
        ok = false;
        done = true;
      }
      cv.notify_one();
    }
  };

  struct ActiveSlot {
    std::size_t slot_idx{0};
    std::shared_ptr<BatchJob> job;
    NativePrompt prompt;
    TalkerPrefillOutput current;
    TalkerGenerationOutput generated;
    std::mt19937 rng;
    std::vector<std::uint8_t> generated_first_codes;
    std::vector<std::uint32_t> stream_codes;
    std::size_t step{0};
    std::size_t trailing_rows{0};
    std::size_t reference_frames{0};
    std::size_t decoded_frames{0};
    std::size_t emitted_frames{0};
    // When a listener who has played since the first chunk runs out of audio.
    std::chrono::steady_clock::time_point audio_end;
    std::size_t prefilled_tokens{0};
    // Live text: projected rows not yet fed, whether the text ended (tts_eos
    // follows the rows) and whether tts_eos was fed.
    bool dual_track{false};
    std::deque<std::uint32_t> text_tokens;
    bool text_eos_queued{false};
    bool text_eos_fed{false};
    std::vector<float> text_row;
    // A slot waiting for text keeps the frame it has yet to decode.
    std::vector<std::uint32_t> pending_frame;
    TextWait text_wait;
  };

  enum class TextRow : std::uint8_t { kReady, kWaiting, kFailed };

  /// Sets `slot.text_row` to the slot's next text embedding: live text, then
  /// tts_eos once the text ends, then tts_pad.
  [[nodiscard]] TextRow NextTextRow(ActiveSlot& slot, std::size_t hidden,
                                    std::string* error) {
    if (slot.text_tokens.empty() && !slot.text_eos_queued) {
      std::vector<std::uint32_t> ids;
      bool end = false;
      {
        std::lock_guard<std::mutex> lock(slot.job->mutex);
        ids.swap(slot.job->text_ids);
        end = slot.job->text_end;
      }
      slot.text_tokens.insert(slot.text_tokens.end(), ids.begin(), ids.end());
      slot.text_eos_queued = end;
    }
    if (!slot.text_tokens.empty()) {
      if (!ProjectTextRow(slot.text_tokens.front(), hidden, &slot.text_row,
                          error)) {
        return TextRow::kFailed;
      }
      slot.text_tokens.pop_front();
      return TextRow::kReady;
    }
    if (slot.text_eos_queued) {
      slot.text_row = slot.text_eos_fed ? slot.prompt.talker.tts_pad
                                        : slot.prompt.talker.tts_eos;
      slot.text_eos_fed = true;
      return TextRow::kReady;
    }
    return TextRow::kWaiting;
  }

  /// Wakes the worker after live text arrived or a job was cancelled.
  void NotifyTextEvent() {
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      ++text_events_;
    }
    queue_cv_.notify_one();
  }

  /// Queues one request for the batch worker and relays its audio. With
  /// live text, this thread also reads and tokenizes the text; the worker
  /// projects it.
  [[nodiscard]] bool GenerateBatchedGpu(const SynthesisRequest& request,
                                        PromptTokens tokens,
                                        const CancellationCheck& is_cancelled,
                                        SynthesisResult* result,
                                        std::string* error, TextFeed* feed) {
    auto job = std::make_shared<BatchJob>();
    job->request = &request;
    job->tokens = std::move(tokens);
    job->result = result;
    job->text_ids = std::move(job->tokens.live_text);
    job->text_end = feed != nullptr && feed->ended();
    {
      // The same bound and refusal as the service's gate, which a concurrent
      // runner bypasses. Live and other jobs are bounded apart, so live jobs
      // waiting for their share of slots never fill the queue for the rest.
      std::lock_guard<std::mutex> lock(queue_mutex_);
      const bool live = job->tokens.dual_track;
      const auto same_kind =
          std::count_if(pending_jobs_.begin(), pending_jobs_.end(),
                        [live](const auto& queued) {
                          return queued->tokens.dual_track == live;
                        });
      if (static_cast<std::size_t>(same_kind) >= kMaximumQueuedJobs) {
        SetError(error, "audio request queue is full");
        *result = {};
        return false;
      }
      pending_jobs_.push_back(job);
    }
    queue_cv_.notify_one();

    std::string caller_stream_error;
    std::string text_error;
    bool text_open = feed != nullptr && !feed->ended();
    auto last_text = std::chrono::steady_clock::now();
    for (;;) {
      std::deque<std::vector<float>> chunks;
      bool finished = false;
      {
        std::unique_lock<std::mutex> lock(job->mutex);
        job->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
          return job->done || !job->ready_chunks.empty() ||
                 (text_open && job->wants_text.load(std::memory_order_acquire));
        });
        chunks.swap(job->ready_chunks);
        finished = job->done;
      }
      if (request.on_audio) {
        for (const auto& samples : chunks) {
          if (job->stream_aborted.load(std::memory_order_acquire)) {
            break;
          }
          if (!request.on_audio(std::span<const float>(samples))) {
            caller_stream_error = "Qwen3-TTS audio stream cancelled";
            job->stream_aborted.store(true, std::memory_order_release);
            NotifyTextEvent();
            break;
          }
          result->sample_count += samples.size();
        }
      }
      if (text_open && !finished) {
        // Wait for text only while the slot needs it; otherwise take what
        // has arrived.
        const auto wait = job->wants_text.load(std::memory_order_acquire)
                              ? kTextPollWait
                              : std::chrono::milliseconds(0);
        std::string stable;
        std::vector<std::uint32_t> ids;
        bool received = false;
        if (!feed->Poll(wait, &stable, &received, &text_error) ||
            (!stable.empty() &&
             !tokenizer_.Encode(stable, &ids, &text_error))) {
          text_open = false;
        } else if (!ids.empty() || feed->ended()) {
          {
            std::lock_guard<std::mutex> lock(job->mutex);
            job->text_ids.insert(job->text_ids.end(), ids.begin(), ids.end());
            job->text_end = feed->ended();
          }
          text_open = !feed->ended();
          NotifyTextEvent();
        }
        const auto now = std::chrono::steady_clock::now();
        if (received) {
          last_text = now;
          job->text_seen.store(now.time_since_epoch().count(),
                               std::memory_order_release);
        } else if (now - last_text >= TextWait::kStallTimeout) {
          // A queued live job has no slot to time it out.
          bool dequeued = false;
          {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            const auto queued =
                std::find(pending_jobs_.begin(), pending_jobs_.end(), job);
            if (queued != pending_jobs_.end()) {
              pending_jobs_.erase(queued);
              dequeued = true;
            }
          }
          if (dequeued) {
            job->FinishError(std::string(TextWait::kStalledError));
          }
        }
      }
      if (!finished &&
          (!text_error.empty() || (is_cancelled && is_cancelled()))) {
        job->cancel_requested.store(true, std::memory_order_release);
        NotifyTextEvent();
        // A job still waiting for a slot ends here instead of waiting for
        // one to free up.
        bool dequeued = false;
        {
          std::lock_guard<std::mutex> lock(queue_mutex_);
          const auto queued =
              std::find(pending_jobs_.begin(), pending_jobs_.end(), job);
          if (queued != pending_jobs_.end()) {
            pending_jobs_.erase(queued);
            dequeued = true;
          }
        }
        if (dequeued) {
          job->FinishError("audio request cancelled while queued");
        }
        continue;
      }
      if (finished) {
        if (!job->stream_aborted.load(std::memory_order_acquire) &&
            request.on_audio) {
          std::deque<std::vector<float>> tail;
          {
            std::lock_guard<std::mutex> lock(job->mutex);
            tail.swap(job->ready_chunks);
          }
          for (const auto& samples : tail) {
            if (!request.on_audio(std::span<const float>(samples))) {
              caller_stream_error = "Qwen3-TTS audio stream cancelled";
              job->stream_aborted.store(true, std::memory_order_release);
              break;
            }
            result->sample_count += samples.size();
          }
        }
        break;
      }
    }

    if (!caller_stream_error.empty()) {
      SetError(error, caller_stream_error);
      *result = {};
      return false;
    }
    if (job->ok && feed != nullptr && text_error.empty()) {
      // IDs the worker never took were never spoken.
      std::lock_guard<std::mutex> lock(job->mutex);
      if (!job->text_ids.empty()) {
        text_error = kTextUnspokenError;
      }
    }
    if (job->ok && text_open && text_error.empty()) {
      // The speech ended (EOS or max_new_tokens) while text was open: text
      // already sent but not spoken fails instead of being dropped.
      std::string rest;
      bool received = false;
      if (feed->Poll(std::chrono::milliseconds(0), &rest, &received,
                     &text_error) &&
          (rest.find_first_not_of(" \t\r\n") != std::string::npos ||
           feed->holds_text())) {
        text_error = kTextUnspokenError;
      }
    }
    if (!text_error.empty()) {
      SetError(error, text_error);
      *result = {};
      return false;
    }
    if (!job->ok) {
      SetError(error, job->error);
      *result = {};
      return false;
    }
    return true;
  }

  [[nodiscard]] bool EmitStreamChunk(ActiveSlot& slot, bool flush,
                                     std::string* error) {
    const std::size_t pending = slot.generated.frames - slot.emitted_frames;
    if (pending == 0 ||
        (!flush && pending < NextStreamChunkFrames(slot.emitted_frames))) {
      return true;
    }
    if (slot.job->Cancelled()) {
      SetError(error, slot.job->stream_aborted.load(std::memory_order_acquire)
                          ? "Qwen3-TTS audio stream cancelled"
                          : "Qwen3-TTS native generation cancelled");
      return false;
    }
    slot.stream_codes.resize(slot.reference_frames * 16);
    slot.stream_codes.insert(slot.stream_codes.end(),
                             slot.generated.codes.begin(),
                             slot.generated.codes.end());
    SpeechDecoderOutput audio;
    const bool first_reference =
        slot.decoded_frames == 0 && slot.reference_frames != 0;
    const std::size_t total_frames =
        slot.reference_frames + slot.generated.frames;
    if (!(first_reference ? decoder_hip_->DecodeAfterReferenceSlot(
                                slot.slot_idx, slot.stream_codes, total_frames,
                                slot.reference_frames, &audio, error)
                          : decoder_hip_->DecodeIncrementalSlot(
                                slot.slot_idx, slot.stream_codes, total_frames,
                                slot.decoded_frames, &audio, error))) {
      return false;
    }
    slot.decoded_frames = total_frames;
    slot.emitted_frames = slot.generated.frames;
    slot.audio_end =
        std::max(slot.audio_end, std::chrono::steady_clock::now()) +
        (pending * kFrameAudio);
    slot.job->PushChunk(std::move(audio.samples));
    return true;
  }

  void FinalizeSlot(ActiveSlot& slot, bool slot0_streaming) {
    std::string err;
    const bool streaming = static_cast<bool>(slot.job->request->on_audio);
    if (slot.job->Cancelled()) {
      decoder_hip_->ReleaseSlot(slot.slot_idx);
      slot.job->FinishError(
          slot.job->stream_aborted.load(std::memory_order_acquire)
              ? "Qwen3-TTS audio stream cancelled"
              : "Qwen3-TTS native generation cancelled");
      return;
    }
    if (slot.dual_track && !slot.text_eos_fed) {
      // The speech ended (EOS or max_new_tokens) before live text it already
      // has: fail instead of dropping that text.
      bool dropped = !slot.text_tokens.empty();
      if (!dropped) {
        std::lock_guard<std::mutex> lock(slot.job->mutex);
        dropped = !slot.job->text_ids.empty();
      }
      if (dropped) {
        decoder_hip_->ReleaseSlot(slot.slot_idx);
        slot.job->FinishError(std::string(kTextUnspokenError));
        return;
      }
    }
    if (slot.generated.frames == 0 || slot.generated.code_groups != 16 ||
        slot.generated.codes.size() !=
            slot.generated.frames * slot.generated.code_groups) {
      decoder_hip_->ReleaseSlot(slot.slot_idx);
      slot.job->FinishError(
          "Qwen3-TTS native talker produced invalid codec frames");
      return;
    }
    if (streaming) {
      if (!EmitStreamChunk(slot, /*flush=*/true, &err)) {
        decoder_hip_->ReleaseSlot(slot.slot_idx);
        slot.job->FinishError(std::move(err));
        return;
      }
      auto* res = slot.job->result;
      res->sample_rate = 24000;
      res->code_groups = static_cast<std::uint32_t>(slot.generated.code_groups);
      res->codes.assign(slot.generated.codes.begin(),
                        slot.generated.codes.end());
      decoder_hip_->ReleaseSlot(slot.slot_idx);
      slot.job->FinishOk();
      return;
    }
    // Buffered WAV decode runs synchronously on the worker thread. Reuse slot
    // 0's decoder history whenever no other request is actively streaming on
    // slot 0 so buffered Base ICL bursts avoid allocating per-slot histories.
    std::vector<std::uint32_t> decoder_codes;
    std::span<const std::uint32_t> codes_to_decode = slot.generated.codes;
    std::size_t decoder_frames = slot.generated.frames;
    if (slot.prompt.prepend_reference_audio) {
      decoder_codes.reserve(slot.prompt.reference_codes.codes.size() +
                            slot.generated.codes.size());
      decoder_codes.insert(decoder_codes.end(),
                           slot.prompt.reference_codes.codes.begin(),
                           slot.prompt.reference_codes.codes.end());
      decoder_codes.insert(decoder_codes.end(), slot.generated.codes.begin(),
                           slot.generated.codes.end());
      codes_to_decode = decoder_codes;
      decoder_frames += slot.prompt.reference_codes.frames;
    }
    SpeechDecoderOutput audio;
    const std::size_t decode_slot = slot0_streaming ? slot.slot_idx : 0;
    const bool decoded =
        slot.prompt.prepend_reference_audio
            ? decoder_hip_->DecodeAfterReferenceSlot(
                  decode_slot, codes_to_decode, decoder_frames,
                  slot.prompt.reference_codes.frames, &audio, &err)
            : decoder_hip_->Decode(codes_to_decode, decoder_frames, &audio,
                                   nullptr, &err);
    decoder_hip_->ReleaseSlot(decode_slot);
    if (!decoded) {
      slot.job->FinishError(std::move(err));
      return;
    }
    PopulateResult(slot.generated, std::move(audio), slot.job->result);
    slot.job->FinishOk();
  }

  /// Runs the batches. An exception that escapes them (an allocation failure,
  /// for example) fails every request the worker holds instead of ending the
  /// process, and the worker starts again with every slot free.
  void WorkerLoop() {
    std::vector<std::shared_ptr<BatchJob>> owned;
    for (;;) {
      std::string message;
      try {
        RunBatches(&owned);
        return;
      } catch (const std::exception& exception) {
        message = exception.what();
      } catch (...) {
        message = "Qwen3-TTS batch worker failed";
      }
      for (std::size_t slot = 0; slot < TalkerHipRuntime::kMaxBatchSlots;
           ++slot) {
        decoder_hip_->ReleaseSlot(slot);
      }
      talker_hip_->ReleaseExtraSlots();
      decoder_hip_->ReleaseExtraSlots();
      for (const auto& job : owned) {
        job->FinishError(message);
      }
      owned.clear();
    }
  }

  void RunBatches(std::vector<std::shared_ptr<BatchJob>>* owned) {
    constexpr std::size_t kMaxSlots = TalkerHipRuntime::kMaxBatchSlots;
    const std::size_t max_slots = std::min(
        kMaxSlots, std::max<std::size_t>(1, maximum_context_tokens_ / 2));
    std::array<bool, kMaxSlots> slot_in_use{};
    std::array<bool, kMaxSlots> slot_streaming{};
    std::vector<ActiveSlot> active;
    active.reserve(max_slots);
    // Slots whose live text has not caught up. They keep their slot and K/V
    // but sit out of every batch, so they never hold back the others.
    std::vector<ActiveSlot> waiting;
    // Slots with a part of their prompt to run.
    std::vector<ActiveSlot> prefilling;
    std::uint64_t seen_text_events = 0;
    // Live jobs can hold a slot for as long as their text keeps coming, so
    // they leave one for the rest (when there is more than one): a slow
    // client never blocks every request.
    const std::size_t max_live = max_slots > 1 ? max_slots - 1 : max_slots;
    // Takes the queued jobs that fit, in order, skipping live jobs while the
    // live share is full. Call with `queue_mutex_` held.
    const auto admit = [&](std::deque<std::shared_ptr<BatchJob>>* admitted,
                           bool dry_run) {
      std::size_t live = waiting.size();
      for (const std::vector<ActiveSlot>* const held : {&active, &prefilling}) {
        live += static_cast<std::size_t>(
            std::ranges::count_if(*held, &ActiveSlot::dual_track));
      }
      std::size_t used = active.size() + waiting.size() + prefilling.size();
      bool any = false;
      for (auto it = pending_jobs_.begin();
           it != pending_jobs_.end() && used < max_slots;) {
        if ((*it)->tokens.dual_track) {
          if (live >= max_live) {
            ++it;
            continue;
          }
          ++live;
        }
        ++used;
        any = true;
        if (dry_run) {
          ++it;
          continue;
        }
        admitted->push_back(std::move(*it));
        it = pending_jobs_.erase(it);
      }
      return any;
    };

    const std::size_t vocab_size = talker_hip_->TalkerVocabSize();
    const std::size_t hidden_size = talker_hip_->TalkerHiddenSize();
    const std::size_t code_groups = talker_hip_->TalkerCodeGroups();
    const std::uint32_t eos_id = talker_hip_->TalkerEosTokenId();

    auto pick_free_slot = [&]() -> std::size_t {
      for (std::size_t i = 0; i < max_slots; ++i) {
        if (!slot_in_use[i]) {
          return i;
        }
      }
      return max_slots;
    };

    auto release_slot = [&](ActiveSlot& slot) {
      slot_in_use[slot.slot_idx] = false;
      slot_streaming[slot.slot_idx] = false;
    };

    using Clock = std::chrono::steady_clock;
    // The time of a frame without its chunks, of its part before them and of a
    // chunk.
    Clock::duration step_time{};
    Clock::duration predictor_time{};
    Clock::duration chunk_time{};
    Clock::duration prompt_row_time = std::chrono::microseconds(400);
    const auto frame_time = [&]() -> Clock::duration {
      return step_time + (chunk_time * static_cast<Clock::rep>(
                                           active.size() + prefilling.size()));
    };
    // Whether every listener gets a chunk in time after a pass over `rows`
    // prompt tokens. A frame makes more audio than it takes, so prompts that
    // have to wait do so for a few frames only.
    const std::function<bool(std::size_t)> may_run_prompts =
        [&](std::size_t rows) {
          if (frame_time() >= kFrameAudio) {
            return true;
          }
          auto chunk_end =
              Clock::now() + predictor_time +
              (prompt_row_time *
               static_cast<Clock::rep>(rows + kPromptPassRows) * 9 / 8);
          for (const ActiveSlot& slot : active) {
            if (slot.generated.frames != slot.emitted_frames) {
              chunk_end += chunk_time;
            }
          }
          std::vector<ActiveSlot*> early;
          for (ActiveSlot& slot : active) {
            chunk_end += chunk_time;
            if (slot.emitted_frames == 0 || slot.audio_end >= chunk_end) {
              continue;
            }
            const std::size_t pending =
                slot.generated.frames - slot.emitted_frames;
            if (slot.audio_end + (pending * kFrameAudio) < chunk_end) {
              return false;
            }
            early.push_back(&slot);
          }
          for (ActiveSlot* const slot : early) {
            // The slot's next chunk reports a failure.
            (void)EmitStreamChunk(*slot, /*flush=*/true, nullptr);
          }
          return true;
        };

    std::vector<TalkerPrefillRequest> prefill_requests;
    std::vector<std::size_t> step_slots;
    std::vector<std::span<const float>> step_hiddens;
    std::vector<std::uint32_t> step_first_codes;
    std::vector<SamplingOptions> step_samplings;
    std::vector<std::mt19937*> step_rngs;
    std::vector<std::vector<std::uint32_t>> predicted_frames;
    std::vector<std::span<const std::uint32_t>> dec_frames;
    std::vector<std::span<const float>> dec_texts;
    std::vector<TalkerPrefillOutput> next_outputs;

    for (;;) {
      if (active.empty() && waiting.empty() && prefilling.empty()) {
        bool idle = false;
        {
          std::lock_guard<std::mutex> lock(queue_mutex_);
          idle = pending_jobs_.empty() && !stopping_;
        }
        if (idle) {
          talker_hip_->ReleaseExtraSlots();
          decoder_hip_->ReleaseExtraSlots();
        }
      }
      std::deque<std::shared_ptr<BatchJob>> admitted;
      bool stopping = false;
      {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        if (active.empty() && waiting.empty() && prefilling.empty()) {
          queue_cv_.wait(lock,
                         [&] { return stopping_ || !pending_jobs_.empty(); });
          if (stopping_ && pending_jobs_.empty()) {
            return;
          }
        } else if (active.empty() && prefilling.empty()) {
          // Every slot waits for text: sleep until some arrives, a job is
          // queued or cancelled, or the next stall check is due.
          queue_cv_.wait_for(lock, kTextPollWait * 10, [&] {
            return stopping_ || admit(nullptr, /*dry_run=*/true) ||
                   text_events_ != seen_text_events;
          });
        }
        seen_text_events = text_events_;
        stopping = stopping_;
        admit(&admitted, /*dry_run=*/false);
      }
      std::erase_if(*owned, [](const std::shared_ptr<BatchJob>& job) {
        std::lock_guard<std::mutex> lock(job->mutex);
        return job->done;
      });
      owned->insert(owned->end(), admitted.begin(), admitted.end());

      for (auto& job : admitted) {
        if (job->Cancelled()) {
          job->FinishError("Qwen3-TTS native generation cancelled");
          continue;
        }
        const auto& req = *job->request;
        if (req.max_new_tokens == 0) {
          job->FinishError("Qwen3-TTS generation prompt is invalid");
          continue;
        }
        if (!ValidSamplingOptions(req.sampling)) {
          job->FinishError("Qwen3-TTS sampling options are invalid");
          continue;
        }
        ActiveSlot slot;
        std::string err;
        if (!(this->*prompt_builder_)(req, job->tokens, &slot.prompt, &err) ||
            !FitsContext(slot.prompt.talker, req.max_new_tokens, &err)) {
          job->FinishError(std::move(err));
          continue;
        }
        if (job->Cancelled()) {
          job->FinishError("Qwen3-TTS native generation cancelled");
          continue;
        }
        const std::size_t slot_idx = pick_free_slot();
        slot_in_use[slot_idx] = true;
        slot_streaming[slot_idx] = static_cast<bool>(req.on_audio);
        slot.slot_idx = slot_idx;
        slot.job = std::move(job);
        slot.rng.seed(req.sampling.seed);
        slot.generated_first_codes.assign(vocab_size, 0);
        slot.generated.code_groups = code_groups;
        slot.generated.codes.reserve(req.max_new_tokens * code_groups);
        slot.trailing_rows =
            slot.prompt.talker.trailing_text.size() / hidden_size;
        slot.dual_track = slot.job->tokens.dual_track;
        slot.reference_frames = slot.prompt.prepend_reference_audio
                                    ? slot.prompt.reference_codes.frames
                                    : 0;
        if (slot.reference_frames != 0) {
          slot.stream_codes = slot.prompt.reference_codes.codes;
        }
        prefilling.push_back(std::move(slot));
      }
      prefill_requests.clear();
      for (ActiveSlot& slot : prefilling) {
        prefill_requests.push_back(
            {.slot = slot.slot_idx,
             .input_embeddings = slot.prompt.talker.embeddings,
             .tokens = slot.prompt.talker.tokens,
             .output = &slot.current,
             .prefilled = slot.prefilled_tokens});
      }
      const auto prompts_begin = Clock::now();
      const std::size_t rows =
          talker_hip_->PrefillSlots(prefill_requests, may_run_prompts);
      const auto prompts_end = Clock::now();
      if (rows != 0) {
        prompt_row_time =
            (prompts_end - prompts_begin) / (rows + kPromptPassRows);
      }
      std::vector<ActiveSlot> unfinished;
      for (std::size_t i = 0; i < prefilling.size(); ++i) {
        ActiveSlot& slot = prefilling[i];
        TalkerPrefillRequest& request = prefill_requests[i];
        slot.prefilled_tokens = request.prefilled;
        if (request.ok) {
          active.push_back(std::move(slot));
        } else if (!request.error.empty() || slot.job->Cancelled()) {
          release_slot(slot);
          slot.job->FinishError(!request.error.empty()
                                    ? std::move(request.error)
                                    : "Qwen3-TTS native generation cancelled");
        } else {
          unfinished.push_back(std::move(slot));
        }
      }
      prefilling = std::move(unfinished);

      // 0. Resume the waiting slots whose text arrived.
      std::vector<ActiveSlot> resumed;
      {
        std::vector<ActiveSlot> still_waiting;
        const auto now = std::chrono::steady_clock::now();
        for (auto& slot : waiting) {
          std::string err;
          const auto text_seen = std::chrono::steady_clock::time_point(
              std::chrono::steady_clock::duration(
                  slot.job->text_seen.load(std::memory_order_acquire)));
          std::string wait_error = slot.text_wait.Count(now, text_seen);
          const TextRow row = slot.job->Cancelled() || stopping
                                  ? TextRow::kFailed
                                  : NextTextRow(slot, hidden_size, &err);
          if (row == TextRow::kReady) {
            slot.job->wants_text.store(false, std::memory_order_release);
            resumed.push_back(std::move(slot));
            continue;
          }
          if (row == TextRow::kWaiting && wait_error.empty()) {
            still_waiting.push_back(std::move(slot));
            continue;
          }
          if (slot.job->Cancelled()) {
            err = slot.job->stream_aborted.load(std::memory_order_acquire)
                      ? "Qwen3-TTS audio stream cancelled"
                      : "Qwen3-TTS native generation cancelled";
          } else if (stopping) {
            err = "Qwen3-TTS runtime stopped";
          } else if (row == TextRow::kWaiting) {
            err = std::move(wait_error);
          }
          decoder_hip_->ReleaseSlot(slot.slot_idx);
          release_slot(slot);
          slot.job->FinishError(std::move(err));
        }
        waiting = std::move(still_waiting);
      }

      if (active.empty() && resumed.empty()) {
        continue;
      }

      // 1. Check cancellation and select next first-codebook token per slot.
      step_slots.clear();
      step_hiddens.clear();
      step_first_codes.clear();
      step_samplings.clear();
      step_rngs.clear();

      std::vector<ActiveSlot> surviving;
      surviving.reserve(active.size());
      for (auto& slot : active) {
        if (slot.job->Cancelled()) {
          decoder_hip_->ReleaseSlot(slot.slot_idx);
          release_slot(slot);
          slot.job->FinishError(
              slot.job->stream_aborted.load(std::memory_order_acquire)
                  ? "Qwen3-TTS audio stream cancelled"
                  : "Qwen3-TTS native generation cancelled");
          continue;
        }
        std::uint32_t first_code = 0;
        try {
          first_code = talker_hip_->SelectMainToken(
              slot.current.logits, slot.generated_first_codes, slot.step,
              slot.job->request->sampling, &slot.rng);
        } catch (const std::exception& exc) {
          decoder_hip_->ReleaseSlot(slot.slot_idx);
          release_slot(slot);
          slot.job->FinishError(exc.what());
          continue;
        }
        if (first_code == eos_id) {
          FinalizeSlot(slot, slot_streaming[0]);
          release_slot(slot);
          continue;
        }
        slot.generated_first_codes[first_code] = 1;
        surviving.push_back(std::move(slot));
        step_first_codes.push_back(first_code);
      }
      active = std::move(surviving);
      for (auto& slot : active) {
        step_slots.push_back(slot.slot_idx);
        step_hiddens.push_back(slot.current.last_hidden);
        step_samplings.push_back(slot.job->request->sampling);
        step_rngs.push_back(&slot.rng);
      }

      // 2. Batched 15-step Code Predictor across all active slots.
      std::string batch_err;
      if (!active.empty() &&
          !talker_hip_->PredictCodeFramesBatch(
              step_slots, step_hiddens, step_first_codes, step_samplings,
              step_rngs, &predicted_frames, &batch_err)) {
        for (auto& slot : active) {
          decoder_hip_->ReleaseSlot(slot.slot_idx);
          release_slot(slot);
          slot.job->FinishError(batch_err);
        }
        // The resumed slots, which skip this step, still decode below.
        active.clear();
      }

      // 3. Append predicted frames, emit streaming chunks, finalize completed
      // slots.
      std::vector<ActiveSlot> continuing;
      continuing.reserve(active.size());
      std::vector<std::vector<std::uint32_t>> continuing_frames;
      continuing_frames.reserve(active.size());
      std::size_t chunks = 0;
      Clock::duration chunks_time{};
      predictor_time = Clock::now() - prompts_end;

      for (std::size_t i = 0; i < active.size(); ++i) {
        auto& slot = active[i];
        auto& frame = predicted_frames[i];
        slot.generated.codes.insert(slot.generated.codes.end(), frame.begin(),
                                    frame.end());
        ++slot.generated.frames;

        if (slot.job->request->on_audio) {
          std::string stream_err;
          const std::size_t emitted_frames = slot.emitted_frames;
          const auto chunk_begin = Clock::now();
          // The next frame may be too late for one that has little audio left.
          const bool flush =
              emitted_frames != 0 &&
              slot.audio_end - chunk_begin < frame_time() * 5 / 4;
          if (!EmitStreamChunk(slot, flush, &stream_err)) {
            decoder_hip_->ReleaseSlot(slot.slot_idx);
            release_slot(slot);
            slot.job->FinishError(std::move(stream_err));
            continue;
          }
          if (slot.emitted_frames != emitted_frames) {
            ++chunks;
            chunks_time += Clock::now() - chunk_begin;
          }
        }
        if (slot.step + 1 == slot.job->request->max_new_tokens) {
          FinalizeSlot(slot, slot_streaming[0]);
          release_slot(slot);
          continue;
        }
        if (slot.job->Cancelled()) {
          decoder_hip_->ReleaseSlot(slot.slot_idx);
          release_slot(slot);
          slot.job->FinishError(
              slot.job->stream_aborted.load(std::memory_order_acquire)
                  ? "Qwen3-TTS audio stream cancelled"
                  : "Qwen3-TTS native generation cancelled");
          continue;
        }
        if (slot.dual_track) {
          std::string text_err;
          const TextRow row = NextTextRow(slot, hidden_size, &text_err);
          // Play what is generated while the text catches up.
          if (row == TextRow::kFailed ||
              (row == TextRow::kWaiting && slot.job->request->on_audio &&
               !EmitStreamChunk(slot, /*flush=*/true, &text_err))) {
            decoder_hip_->ReleaseSlot(slot.slot_idx);
            release_slot(slot);
            slot.job->FinishError(std::move(text_err));
            continue;
          }
          if (row == TextRow::kWaiting) {
            slot.pending_frame = std::move(frame);
            slot.text_wait.Begin(std::chrono::steady_clock::now());
            {
              // Under the mutex, so the caller cannot miss the wakeup.
              std::lock_guard<std::mutex> lock(slot.job->mutex);
              slot.job->wants_text.store(true, std::memory_order_release);
            }
            slot.job->cv.notify_one();
            waiting.push_back(std::move(slot));
            continue;
          }
        }
        continuing.push_back(std::move(slot));
        continuing_frames.push_back(std::move(frame));
      }
      for (auto& slot : resumed) {
        continuing_frames.push_back(std::move(slot.pending_frame));
        continuing.push_back(std::move(slot));
      }
      active = std::move(continuing);
      if (active.empty()) {
        continue;
      }

      // 4. Batched 28-layer Talker decode across all remaining active slots.
      step_slots.clear();
      dec_frames.clear();
      dec_texts.clear();
      for (std::size_t i = 0; i < active.size(); ++i) {
        auto& slot = active[i];
        step_slots.push_back(slot.slot_idx);
        dec_frames.push_back(continuing_frames[i]);
        const std::span<const float> text_embedding =
            slot.dual_track ? std::span<const float>(slot.text_row)
            : slot.step < slot.trailing_rows
                ? std::span<const float>(
                      slot.prompt.talker.trailing_text.data() +
                          (slot.step * hidden_size),
                      hidden_size)
                : std::span<const float>(slot.prompt.talker.tts_pad);
        dec_texts.push_back(text_embedding);
      }
      if (!talker_hip_->DecodeCodeFramesBatch(step_slots, dec_frames, dec_texts,
                                              &next_outputs, &batch_err)) {
        for (auto& slot : active) {
          decoder_hip_->ReleaseSlot(slot.slot_idx);
          release_slot(slot);
          slot.job->FinishError(batch_err);
        }
        active.clear();
        continue;
      }
      for (std::size_t i = 0; i < active.size(); ++i) {
        active[i].current = std::move(next_outputs[i]);
        ++active[i].step;
      }
      if (chunks != 0) {
        chunk_time = chunks_time / chunks;
      }
      step_time = Clock::now() - prompts_end - chunks_time;
    }
  }

  std::size_t maximum_context_tokens_;
  ModelVariant variant_;
  PromptBuilder prompt_builder_{nullptr};
  Tokenizer tokenizer_;
  SynthesisDevice device_{SynthesisDevice::kGpu};
  static constexpr std::size_t kMaxCachedBaseVoices = 8;
  // Reference audio is bounded only by the request size; cap the sum so a
  // few long clips cannot pin unbounded host memory. One clip always stays.
  static constexpr std::size_t kMaxCachedBaseVoiceBytes = 64UL << 20U;
  std::unique_ptr<TalkerBackend> talker_;
  TalkerHipRuntime* talker_hip_{nullptr};
  std::unique_ptr<SpeechDecoderBackend> decoder_;
  SpeechDecoderHipRuntime* decoder_hip_{nullptr};
  std::unique_ptr<SpeechEncoderBackend> speech_encoder_;
  std::unique_ptr<SpeakerEncoderBackend> speaker_encoder_;
  std::vector<std::unique_ptr<BaseAudioFeatures>> base_audio_cache_;
  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  static constexpr std::size_t kMaximumQueuedJobs = 16;
  std::deque<std::shared_ptr<BatchJob>> pending_jobs_;
  bool stopping_{false};
  // Counts live-text arrivals and cancellations, under `queue_mutex_`.
  std::uint64_t text_events_{0};
  std::thread worker_thread_;
};

std::unique_ptr<SynthesisHipRuntime> SynthesisHipRuntime::Create(
    const std::string& model_root, std::size_t maximum_context_tokens,
    ModelVariant variant, std::string* error, SynthesisDevice device) {
  auto impl =
      Impl::Create(model_root, maximum_context_tokens, variant, error, device);
  if (impl == nullptr) {
    return nullptr;
  }
  return std::unique_ptr<SynthesisHipRuntime>(
      new SynthesisHipRuntime(std::move(impl)));
}

SynthesisHipRuntime::SynthesisHipRuntime(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

SynthesisHipRuntime::~SynthesisHipRuntime() = default;

bool SynthesisHipRuntime::Generate(const SynthesisRequest& request,
                                   const CancellationCheck& is_cancelled,
                                   SynthesisResult* result,
                                   std::string* error) {
  return impl_->Generate(request, is_cancelled, result, error);
}

}  // namespace gufo::models::qwen3_tts::hip
