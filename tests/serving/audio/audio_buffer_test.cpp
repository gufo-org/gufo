#include "src/serving/audio/cpp/audio_buffer.hpp"

#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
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

bool EncodeRejected(std::span<const float> samples, std::uint32_t rate) {
  try {
    (void)gufo::server::EncodeMonoFloatWav(samples, rate);
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

// The float WAV handed to a provider at a rate other than 16 kHz stores every
// sample bit for bit. The host's own decoders read it back unchanged, except
// that they clamp floats to [-1, 1] as they do for every float WAV.
void TestMonoFloatWav() {
  const float tiny = std::numeric_limits<float>::denorm_min();
  const std::vector<float> samples = {0.0F, -0.0F, 0.25F, -1.0F,
                                      1.0F, 1.5F,  tiny,  -0.1234F};
  for (const std::uint32_t rate : {8000U, 24000U, 192000U}) {
    const auto wav = gufo::server::EncodeMonoFloatWav(samples, rate);
    assert(wav.size() == 44 + 4 * samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
      std::uint32_t stored = 0;
      for (std::size_t b = 0; b < 4; ++b)
        stored |= std::to_integer<std::uint32_t>(wav[44 + 4 * i + b])
                  << (8 * b);
      assert(stored == std::bit_cast<std::uint32_t>(samples[i]));
    }
    for (const bool transcription : {false, true}) {
      gufo::server::AudioBuffer decoded;
      std::string error;
      assert(transcription ? gufo::server::DecodeTranscriptionAudio(
                                 wav, {}, &decoded, &error)
                           : gufo::server::DecodeWav(wav, &decoded, &error));
      assert(decoded.sample_rate == rate && decoded.channels == 1);
      assert(decoded.samples.size() == samples.size());
      for (std::size_t i = 0; i < samples.size(); ++i) {
        const float read = samples[i] > 1.0F ? 1.0F : samples[i];
        assert(std::bit_cast<std::uint32_t>(decoded.samples[i]) ==
               std::bit_cast<std::uint32_t>(read));
      }
    }
  }
  const float one[] = {0.5F};
  const float bad[] = {0.5F, std::numeric_limits<float>::quiet_NaN()};
  const float infinite[] = {std::numeric_limits<float>::infinity()};
  assert(EncodeRejected(one, 7999));
  assert(EncodeRejected(one, 192001));
  assert(EncodeRejected({}, 24000));
  assert(EncodeRejected(bad, 24000));
  assert(EncodeRejected(infinite, 24000));
}

}  // namespace

int main() {
  TestMonoFloatWav();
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
