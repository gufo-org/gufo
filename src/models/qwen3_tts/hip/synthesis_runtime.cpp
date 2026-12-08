#include "src/models/qwen3_tts/hip/synthesis_runtime.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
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

/// Progressive streaming chunk schedule (2 -> 2 -> 4 -> 6 -> 10 -> 16 frames).
///
/// Emitting the first chunk at 2 frames (160 ms of 24 kHz audio) cuts first-
/// audio latency sharply compared to waiting for 4 frames, while ramping the
/// chunk size gradually keeps every chunk's talker + waveform-decoder time
/// inside the accumulated real-time playout buffer (eliminating the ~245 ms
/// chunk-1 -> chunk-2 stall of jumping straight from 4 to 16 frames) before
/// settling at 16-frame steady-state decoder efficiency.
std::size_t NextStreamChunkFrames(std::size_t emitted_frames) noexcept {
  if (emitted_frames < 4) {
    return 2;
  }
  if (emitted_frames < 8) {
    return 4;
  }
  if (emitted_frames < 14) {
    return 6;
  }
  if (emitted_frames < 24) {
    return 10;
  }
  return 16;
}

struct PromptTokens {
  std::vector<std::uint32_t> input;
  std::vector<std::uint32_t> instruction;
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

bool IsAsciiWhitespace(char ch) noexcept {
  return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
}

/// Incrementally tokenizes streamed UTF-8 text chunks while preserving exact
/// Qwen2 byte-level BPE parity with whole-string tokenization by flushing up
/// to the start of the last whitespace-prefixed word (keeping leading spaces
/// attached to the following word).
class IncrementalTextTokenizer {
public:
  IncrementalTextTokenizer(const Tokenizer& tokenizer,
                           const std::function<bool(std::string*)>& next_text,
                           std::string initial_text)
      : tokenizer_(tokenizer),
        next_text_(next_text),
        pending_(std::move(initial_text)) {}

  [[nodiscard]] bool PullTokens(std::vector<std::uint32_t>* out,
                                bool* reached_eof, std::string* error) {
    out->clear();
    while (out->empty()) {
      std::size_t cut = std::string::npos;
      for (std::size_t i = pending_.size(); i > 1; --i) {
        if (IsAsciiWhitespace(pending_[i - 1]) &&
            !IsAsciiWhitespace(pending_[i - 2])) {
          cut = i - 1;
          break;
        }
      }
      if (cut != std::string::npos && cut > 0) {
        const std::string piece = pending_.substr(0, cut);
        pending_.erase(0, cut);
        if (!tokenizer_.Encode(piece, out, error)) {
          return false;
        }
        if (!out->empty()) {
          *reached_eof = false;
          return true;
        }
      }
      if (eof_) {
        if (!pending_.empty()) {
          const std::string rest = std::move(pending_);
          pending_.clear();
          if (!tokenizer_.Encode(rest, out, error)) {
            return false;
          }
        }
        *reached_eof = true;
        return true;
      }
      std::string delta;
      if (!next_text_(&delta)) {
        SetError(error, "Qwen3-TTS dual-track text stream cancelled");
        return false;
      }
      if (delta.empty()) {
        eof_ = true;
      } else {
        pending_.append(delta);
      }
    }
    *reached_eof = eof_;
    return true;
  }

  [[nodiscard]] bool eof() const noexcept { return eof_; }

private:
  const Tokenizer& tokenizer_;
  const std::function<bool(std::string*)>& next_text_;
  std::string pending_;
  bool eof_{false};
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

    if (request.next_text) {
      return GenerateDualTrack(request, is_cancelled, result, error);
    }

    PromptTokens tokens;
    if (!Tokenize(request, &tokens, error)) {
      return false;
    }

    if (device_ == SynthesisDevice::kGpu && talker_hip_ != nullptr &&
        decoder_hip_ != nullptr) {
      return GenerateBatchedGpu(request, std::move(tokens), is_cancelled,
                                result, error);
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
  [[nodiscard]] bool GenerateDualTrack(const SynthesisRequest& request,
                                       const CancellationCheck& is_cancelled,
                                       SynthesisResult* result,
                                       std::string* error) {
    PromptTokens tokens;
    if (!tokenizer_.EncodeAssistantPrompt("", &tokens.input, error)) {
      return false;
    }
    if (tokens.input.size() < 8) {
      SetError(error, "Qwen3-TTS empty assistant prompt template is too short");
      return false;
    }
    if (!request.instruct.empty() &&
        !tokenizer_.EncodeInstructionPrompt(request.instruct,
                                            &tokens.instruction, error)) {
      return false;
    }

    const auto wrap_assistant = [&](std::span<const std::uint32_t> text_ids)
        -> std::vector<std::uint32_t> {
      std::vector<std::uint32_t> wrapped;
      wrapped.reserve(tokens.input.size() + text_ids.size());
      wrapped.insert(wrapped.end(), tokens.input.begin(),
                     tokens.input.begin() + 3);
      wrapped.insert(wrapped.end(), text_ids.begin(), text_ids.end());
      wrapped.insert(wrapped.end(), tokens.input.end() - 5, tokens.input.end());
      return wrapped;
    };

    IncrementalTextTokenizer text_stream(tokenizer_, request.next_text,
                                         request.text);
    std::vector<std::uint32_t> initial_ids;
    bool stream_eof = false;

    NativePrompt prompt;
    if (variant_ == ModelVariant::kBase) {
      BaseAudioFeatures* features =
          PrepareBaseAudio(request.reference_audio, error);
      if (features == nullptr) {
        return false;
      }
      std::vector<std::uint32_t> reference_ids;
      std::size_t min_initial = 1;
      if (!request.speaker_embedding_only) {
        if (!PrepareBaseReference(request, *features, &reference_ids,
                                  &prompt.reference_codes, error)) {
          return false;
        }
        const std::size_t ref_text_tokens =
            reference_ids.size() >= 5 ? reference_ids.size() - 5 : 0;
        const std::size_t ref_codec_rows = prompt.reference_codes.frames + 1;
        min_initial = ref_codec_rows > ref_text_tokens
                          ? ref_codec_rows - ref_text_tokens
                          : 1;
      }
      while (initial_ids.size() < min_initial && !stream_eof) {
        if (IsCancelled(is_cancelled, error)) {
          return false;
        }
        std::vector<std::uint32_t> chunk_ids;
        if (!text_stream.PullTokens(&chunk_ids, &stream_eof, error)) {
          return false;
        }
        initial_ids.insert(initial_ids.end(), chunk_ids.begin(),
                           chunk_ids.end());
      }
      if (initial_ids.empty()) {
        SetError(error, "Qwen3-TTS dual-track text stream produced no tokens");
        return false;
      }
      const std::vector<std::uint32_t> assistant_ids =
          wrap_assistant(initial_ids);
      prompt.prepend_reference_audio = !request.speaker_embedding_only;
      if (!talker_->BuildVoiceClonePrompt(
              {
                  .input_ids = assistant_ids,
                  .reference_ids = reference_ids,
                  .reference_codes = prompt.reference_codes.codes,
                  .speaker_embedding = features->speaker.embedding,
                  .reference_frames = prompt.reference_codes.frames,
                  .language = request.language,
                  .icl_mode = !request.speaker_embedding_only,
                  .dual_track = request.speaker_embedding_only,
                  .end_of_text = stream_eof,
              },
              &prompt.talker, error)) {
        return false;
      }
    } else {
      while (initial_ids.empty() && !stream_eof) {
        if (IsCancelled(is_cancelled, error)) {
          return false;
        }
        std::vector<std::uint32_t> chunk_ids;
        if (!text_stream.PullTokens(&chunk_ids, &stream_eof, error)) {
          return false;
        }
        initial_ids.insert(initial_ids.end(), chunk_ids.begin(),
                           chunk_ids.end());
      }
      if (initial_ids.empty()) {
        SetError(error, "Qwen3-TTS dual-track text stream produced no tokens");
        return false;
      }
      const std::vector<std::uint32_t> assistant_ids =
          wrap_assistant(initial_ids);
      if (variant_ == ModelVariant::kCustomVoice) {
        if (!talker_->BuildCustomVoicePrompt(
                assistant_ids, tokens.instruction, request.speaker,
                request.language, &prompt.talker, error,
                /*dual_track=*/true, /*end_of_text=*/stream_eof)) {
          return false;
        }
      } else if (variant_ == ModelVariant::kVoiceDesign) {
        if (request.instruct.empty()) {
          SetError(error,
                   "Qwen3-TTS VoiceDesign requires a non-empty instruction");
          return false;
        }
        if (!talker_->BuildVoiceDesignPrompt(
                assistant_ids, tokens.instruction, request.language,
                &prompt.talker, error,
                /*dual_track=*/true, /*end_of_text=*/stream_eof)) {
          return false;
        }
      } else {
        SetError(error, "unsupported Qwen3-TTS variant");
        return false;
      }
    }

    if (!FitsContext(prompt.talker, request.max_new_tokens, error)) {
      return false;
    }

    const std::size_t hidden = prompt.talker.tts_pad.size();
    std::deque<std::vector<float>> pending_rows;
    const std::size_t seeded_rows = prompt.talker.trailing_text.size() / hidden;
    for (std::size_t r = 0; r < seeded_rows; ++r) {
      const float* row_ptr = prompt.talker.trailing_text.data() + (r * hidden);
      pending_rows.emplace_back(row_ptr, row_ptr + hidden);
    }
    bool eos_emitted = stream_eof;

    const NextTextEmbedding next_text_embedding =
        [&](std::vector<float>* row, std::string* feed_error) -> bool {
      while (pending_rows.empty() && !eos_emitted) {
        if (IsCancelled(is_cancelled, feed_error)) {
          return false;
        }
        std::vector<std::uint32_t> more_ids;
        bool reached_eof = false;
        if (!text_stream.PullTokens(&more_ids, &reached_eof, feed_error)) {
          return false;
        }
        if (!more_ids.empty()) {
          std::vector<float> projected;
          if (!talker_->ProjectTextTokens(more_ids, &projected, feed_error)) {
            return false;
          }
          const std::size_t count = projected.size() / hidden;
          for (std::size_t i = 0; i < count; ++i) {
            const float* ptr = projected.data() + (i * hidden);
            pending_rows.emplace_back(ptr, ptr + hidden);
          }
        }
        if (reached_eof) {
          pending_rows.push_back(prompt.talker.tts_eos);
          eos_emitted = true;
        }
      }
      if (!pending_rows.empty()) {
        *row = std::move(pending_rows.front());
        pending_rows.pop_front();
        return true;
      }
      *row = prompt.talker.tts_pad;
      return true;
    };

    if (request.on_audio) {
      return GenerateStreaming(request, prompt, is_cancelled, result, error,
                               next_text_embedding);
    }
    TalkerGenerationOutput generated;
    if (!GenerateCodecFrames(request, prompt.talker, is_cancelled, &generated,
                             error, next_text_embedding) ||
        IsCancelled(is_cancelled, error)) {
      return false;
    }
    return Decode(prompt, generated, result, error);
  }

  [[nodiscard]] bool GenerateStreaming(
      const SynthesisRequest& request, const NativePrompt& prompt,
      const CancellationCheck& is_cancelled, SynthesisResult* result,
      std::string* error, const NextTextEmbedding& next_text = {}) {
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
            [&](const auto& progress) { return emit(progress, false); },
            next_text) ||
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
    return talker_->BuildCustomVoicePrompt(tokens.input, tokens.instruction,
                                           request.speaker, request.language,
                                           &prompt->talker, error);
  }

  [[nodiscard]] bool BuildVoiceDesignPrompt(const SynthesisRequest& request,
                                            const PromptTokens& tokens,
                                            NativePrompt* prompt,
                                            std::string* error) {
    if (request.instruct.empty()) {
      SetError(error, "Qwen3-TTS VoiceDesign requires a non-empty instruction");
      return false;
    }
    return talker_->BuildVoiceDesignPrompt(tokens.input, tokens.instruction,
                                           request.language, &prompt->talker,
                                           error);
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
    return talker_->BuildVoiceClonePrompt(
        {
            .input_ids = tokens.input,
            .reference_ids = reference_ids,
            .reference_codes = prompt->reference_codes.codes,
            .speaker_embedding = features->speaker.embedding,
            .reference_frames = prompt->reference_codes.frames,
            .language = request.language,
            .icl_mode = !request.speaker_embedding_only,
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

  [[nodiscard]] bool GenerateCodecFrames(
      const SynthesisRequest& request, const TalkerPromptOutput& prompt,
      const CancellationCheck& is_cancelled, TalkerGenerationOutput* generated,
      std::string* error, const NextTextEmbedding& next_text = {}) {
    const SamplingOptions& sampling = request.sampling;
    if (!talker_->Generate(prompt, request.max_new_tokens, sampling,
                           is_cancelled, generated, error, {}, next_text)) {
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
  };

  [[nodiscard]] bool GenerateBatchedGpu(const SynthesisRequest& request,
                                        PromptTokens tokens,
                                        const CancellationCheck& is_cancelled,
                                        SynthesisResult* result,
                                        std::string* error) {
    auto job = std::make_shared<BatchJob>();
    job->request = &request;
    job->tokens = std::move(tokens);
    job->result = result;
    {
      // The same bound and refusal as the service's gate, which a concurrent
      // runner bypasses.
      std::lock_guard<std::mutex> lock(queue_mutex_);
      if (pending_jobs_.size() >= kMaximumQueuedJobs) {
        SetError(error, "audio request queue is full");
        *result = {};
        return false;
      }
      pending_jobs_.push_back(job);
    }
    queue_cv_.notify_one();

    std::string caller_stream_error;
    for (;;) {
      std::deque<std::vector<float>> chunks;
      bool finished = false;
      {
        std::unique_lock<std::mutex> lock(job->mutex);
        job->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
          return job->done || !job->ready_chunks.empty();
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
            queue_cv_.notify_one();
            break;
          }
          result->sample_count += samples.size();
        }
      }
      if (!finished && is_cancelled && is_cancelled()) {
        job->cancel_requested.store(true, std::memory_order_release);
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
      if (active.empty()) {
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
      {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        if (active.empty()) {
          queue_cv_.wait(lock,
                         [&] { return stopping_ || !pending_jobs_.empty(); });
          if (stopping_ && pending_jobs_.empty()) {
            return;
          }
        }
        while (active.size() + admitted.size() < max_slots &&
               !pending_jobs_.empty()) {
          admitted.push_back(std::move(pending_jobs_.front()));
          pending_jobs_.pop_front();
        }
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
        if (!talker_hip_->PrefillSlot(slot_idx, slot.prompt.talker.embeddings,
                                      slot.prompt.talker.tokens, &slot.current,
                                      &err)) {
          job->FinishError(std::move(err));
          continue;
        }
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
        slot.reference_frames = slot.prompt.prepend_reference_audio
                                    ? slot.prompt.reference_codes.frames
                                    : 0;
        if (slot.reference_frames != 0) {
          slot.stream_codes = slot.prompt.reference_codes.codes;
        }
        active.push_back(std::move(slot));
      }

      if (active.empty()) {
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
      if (active.empty()) {
        continue;
      }
      for (auto& slot : active) {
        step_slots.push_back(slot.slot_idx);
        step_hiddens.push_back(slot.current.last_hidden);
        step_samplings.push_back(slot.job->request->sampling);
        step_rngs.push_back(&slot.rng);
      }

      // 2. Batched 15-step Code Predictor across all active slots.
      std::string batch_err;
      if (!talker_hip_->PredictCodeFramesBatch(
              step_slots, step_hiddens, step_first_codes, step_samplings,
              step_rngs, &predicted_frames, &batch_err)) {
        for (auto& slot : active) {
          decoder_hip_->ReleaseSlot(slot.slot_idx);
          release_slot(slot);
          slot.job->FinishError(batch_err);
        }
        active.clear();
        continue;
      }

      // 3. Append predicted frames, emit streaming chunks, finalize completed
      // slots.
      std::vector<ActiveSlot> continuing;
      continuing.reserve(active.size());
      std::vector<std::vector<std::uint32_t>> continuing_frames;
      continuing_frames.reserve(active.size());

      for (std::size_t i = 0; i < active.size(); ++i) {
        auto& slot = active[i];
        auto& frame = predicted_frames[i];
        slot.generated.codes.insert(slot.generated.codes.end(), frame.begin(),
                                    frame.end());
        ++slot.generated.frames;

        if (slot.job->request->on_audio) {
          std::string stream_err;
          if (!EmitStreamChunk(slot, /*flush=*/false, &stream_err)) {
            decoder_hip_->ReleaseSlot(slot.slot_idx);
            release_slot(slot);
            slot.job->FinishError(std::move(stream_err));
            continue;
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
        continuing.push_back(std::move(slot));
        continuing_frames.push_back(std::move(frame));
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
            slot.step < slot.trailing_rows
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
