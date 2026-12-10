#include "src/serving/audio/audio_buffer.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kRate = 8000;

// Complete, valid mono PCM16 silence, with an ordinary speech sample rate.
// No fabricated duration header or unsupported low-rate shortcut.
std::vector<std::byte> Wav(std::uint32_t samples) {
  std::vector<std::byte> bytes(44 + 2 * static_cast<std::size_t>(samples));
  const auto tag = [&](std::size_t at, const char* text) {
    for (std::size_t i = 0; i < 4; ++i)
      bytes[at + i] = static_cast<std::byte>(text[i]);
  };
  const auto put = [&](std::size_t at, std::uint32_t value, int width) {
    for (int i = 0; i < width; ++i)
      bytes[at + static_cast<std::size_t>(i)] =
          static_cast<std::byte>((value >> (8 * i)) & 0xFFU);
  };
  tag(0, "RIFF");
  put(4, 36 + 2 * samples, 4);
  tag(8, "WAVE");
  tag(12, "fmt ");
  put(16, 16, 4);
  put(20, 1, 2);
  put(22, 1, 2);
  put(24, kRate, 4);
  put(28, 2 * kRate, 4);
  put(32, 2, 2);
  put(34, 16, 2);
  tag(36, "data");
  put(40, 2 * samples, 4);
  return bytes;
}

}  // namespace

int main() {
  using gufo::server::AudioBuffer;
  using gufo::server::DecodeTranscriptionAudio;
  AudioBuffer decoded;
  std::string error;
  {
    const auto exact = Wav(1800 * kRate);
    assert(DecodeTranscriptionAudio(exact, {}, &decoded, &error));
    assert(decoded.sample_rate == kRate && decoded.channels == 1);
    assert(decoded.samples.size() == 1800 * kRate);
  }
  {
    const auto over = Wav(1800 * kRate + 1);
    assert(!DecodeTranscriptionAudio(over, {}, &decoded, &error));
    assert(error == "audio must be at most 30 minutes");
    assert(decoded.samples.empty());
    assert(DecodeTranscriptionAudio(over, {}, &decoded, &error, 3600));
    assert(decoded.samples.size() == 1800 * kRate + 1);
  }
  {
    const auto exact = Wav(3600 * kRate);
    assert(DecodeTranscriptionAudio(exact, {}, &decoded, &error, 3600));
    assert(decoded.samples.size() == 3600 * kRate);
  }
  {
    const auto over = Wav(3600 * kRate + 1);
    assert(!DecodeTranscriptionAudio(over, {}, &decoded, &error, 3600));
    assert(error == "audio must be at most 3600 seconds");
    assert(decoded.samples.empty());
  }
  const auto short_audio = Wav(kRate);
  assert(!DecodeTranscriptionAudio(short_audio, {}, &decoded, &error, 0));
  assert(error == "maximum transcription duration must be positive");
  assert(!DecodeTranscriptionAudio(
      short_audio, [] { return true; }, &decoded, &error, 3600));
  assert(error == "audio decoding was cancelled");
}
