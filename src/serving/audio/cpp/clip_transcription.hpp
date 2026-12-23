#ifndef GUFO_SERVING_AUDIO_CLIP_TRANSCRIPTION_HPP_
#define GUFO_SERVING_AUDIO_CLIP_TRANSCRIPTION_HPP_

// Transcription of the audio of a Rust socket session.
#include <gufo/audio.h>

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/audio_buffer.hpp"
#include "src/serving/audio/cpp/socket_callback.hpp"

namespace gufo::server {

/// Empty: the model detects the language.
inline std::optional<std::string> ClipLanguage(GufoServeBytes language) {
  return language.len == 0 ? std::nullopt : std::optional(SocketText(language));
}

inline bool TranscribeClip(AsrService& service, const GufoAudioClip& clip,
                           std::size_t max_new_tokens,
                           decltype(ext::TranscriptionRequest::on_text) on_text,
                           const ext::CancellationCheck& cancelled,
                           ext::TranscriptionResult* result,
                           std::string* error) {
  const std::span samples(clip.samples, clip.sample_count);
  const auto rate = service.input_sample_rate();
  std::vector<std::byte> wav;
  if (rate != 16000)
    wav = EncodeMonoFloatWav(samples, rate);
  return service.Transcribe(
      {.wav = wav,
       .context = SocketText(clip.prompt),
       .language = ClipLanguage(clip.language),
       .max_new_tokens = max_new_tokens,
       .pcm16k = rate == 16000 ? samples : std::span<const float>(),
       .on_text = std::move(on_text)},
      cancelled, result, error);
}

}  // namespace gufo::server

#endif  // GUFO_SERVING_AUDIO_CLIP_TRANSCRIPTION_HPP_
