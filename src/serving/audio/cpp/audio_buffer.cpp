#include "src/serving/audio/cpp/audio_buffer.hpp"

#include <gufo/audio.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/platform/ffi/cpp/rust_callback.hpp"

namespace gufo::server {
namespace {

// What one call into Rust yields.
struct Result {
  AudioBuffer audio;
  std::vector<std::byte> file;
  std::size_t file_samples{0};
  std::string error;
  const std::function<bool()>* should_stop{nullptr};
  // An exception from should_stop or a copy, rethrown once Rust returns.
  core::ffi::CallbackFailure failure;
};

void OnSamples(void* context, const GufoAudioSamples* audio) noexcept {
  core::ffi::Call<Result>(context, [&](Result& result) {
    result.audio.samples.assign(audio->samples,
                                audio->samples + audio->sample_count);
    result.audio.sample_rate = audio->sample_rate;
    result.audio.channels = audio->channels;
  });
}

void OnFile(void* context, GufoServeBytes file, std::size_t samples) noexcept {
  core::ffi::Call<Result>(context, [&](Result& result) {
    const auto* bytes = reinterpret_cast<const std::byte*>(file.data);
    result.file.assign(bytes, bytes + file.len);
    result.file_samples = samples;
  });
}

void OnError(void* context, GufoServeBytes message) noexcept {
  core::ffi::Call<Result>(context, [&](Result& result) {
    result.error.assign(reinterpret_cast<const char*>(message.data),
                        message.len);
  });
}

bool ShouldStop(void* context) noexcept {
  return core::ffi::Call<Result>(context, true, [](Result& result) {
    return *result.should_stop && (*result.should_stop)();
  });
}

// Runs `call` with a sink into `result`. False when the input is at fault, for
// the reason in `result.error`.
template<class F>
bool Run(Result& result, const char* internal_error, F&& call) {
  const GufoAudioFileSink sink{
      .context = &result,
      .on_samples = OnSamples,
      .on_file = OnFile,
      .on_error = OnError,
  };
  const GufoAudioFileStatus status = std::forward<F>(call)(&sink);
  result.failure.Rethrow();
  switch (status) {
    case GUFO_AUDIO_FILE_OK:
      return true;
    case GUFO_AUDIO_FILE_INVALID:
      return false;
    case GUFO_AUDIO_FILE_NO_MEMORY:
      throw std::bad_alloc();
    case GUFO_AUDIO_FILE_INTERNAL:
      break;
  }
  throw std::logic_error(internal_error);
}

GufoServeBytes Bytes(const void* data, std::size_t size) {
  return {static_cast<const std::uint8_t*>(data), size};
}

GufoAudioSamples Samples(const AudioBuffer& audio) {
  return {
      .sample_rate = audio.sample_rate,
      .channels = audio.channels,
      .samples = audio.samples.data(),
      .sample_count = audio.samples.size(),
  };
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
}

constexpr const char* kDecoderFailed = "Rust audio decoder failed internally";
constexpr const char* kResamplerFailed = "Rust resampler failed internally";

bool ReadWav(GufoServeBytes bytes, bool base64, AudioBuffer* output,
             std::string* error) {
  *output = {};
  try {
    Result result;
    if (Run(result, kDecoderFailed, [&](const GufoAudioFileSink* sink) {
          return gufo_audio_file_read_wav(bytes, base64, sink);
        })) {
      *output = std::move(result.audio);
      return true;
    }
    SetError(error, std::move(result.error));
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
  }
  return false;
}

}  // namespace

bool DecodeTranscriptionAudio(std::span<const std::byte> bytes,
                              const std::function<bool()>& should_stop,
                              AudioBuffer* output, std::string* error,
                              std::uint64_t maximum_seconds) {
  *output = {};
  Result result;
  result.should_stop = &should_stop;
  if (!Run(result, kDecoderFailed, [&](const GufoAudioFileSink* sink) {
        return gufo_audio_file_read_transcription(
            Bytes(bytes.data(), bytes.size()), maximum_seconds, ShouldStop,
            sink);
      })) {
    SetError(error, std::move(result.error));
    return false;
  }
  *output = std::move(result.audio);
  return true;
}

bool DecodeWav(std::span<const std::byte> bytes, AudioBuffer* output,
               std::string* error) {
  if (output == nullptr) {
    SetError(error, "audio output must not be null");
    return false;
  }
  return ReadWav(Bytes(bytes.data(), bytes.size()), false, output, error);
}

bool DecodeBase64Wav(std::string_view encoded, AudioBuffer* output,
                     std::string* error) {
  if (output == nullptr) {
    SetError(error, "reference audio output must not be null");
    return false;
  }
  return ReadWav(Bytes(encoded.data(), encoded.size()), true, output, error);
}

std::vector<float> ResampleMono(const AudioBuffer& audio,
                                std::uint32_t output_sample_rate) {
  Result result;
  const GufoAudioSamples samples = Samples(audio);
  if (!Run(result, kResamplerFailed, [&](const GufoAudioFileSink* sink) {
        return gufo_audio_file_mono(&samples, output_sample_rate, sink);
      }))
    throw std::invalid_argument(result.error);
  return std::move(result.audio.samples);
}

std::vector<std::byte> EncodeMonoFloatWav(std::span<const float> samples,
                                          std::uint32_t sample_rate) {
  Result result;
  if (!Run(result, "Rust WAV encoder failed internally",
           [&](const GufoAudioFileSink* sink) {
             return gufo_audio_file_encode(samples.data(), samples.size(),
                                           sample_rate, sink);
           }))
    throw std::invalid_argument(result.error);
  return std::move(result.file);
}

std::vector<float> ResampleMono16k(const AudioBuffer& audio) {
  return ResampleMono(audio, 16000);
}

TranscriptionAudio ResampleForTranscription(const AudioBuffer& audio,
                                            std::uint32_t input_sample_rate) {
  Result result;
  const GufoAudioSamples samples = Samples(audio);
  if (!Run(result, kResamplerFailed, [&](const GufoAudioFileSink* sink) {
        return gufo_audio_file_for_model(&samples, input_sample_rate, sink);
      }))
    throw std::invalid_argument(result.error);
  const std::size_t count = input_sample_rate == 16000
                                ? result.audio.samples.size()
                                : result.file_samples;
  return TranscriptionAudio{
      .pcm16k = std::move(result.audio.samples),
      .wav = std::move(result.file),
      .samples = count,
  };
}

}  // namespace gufo::server
