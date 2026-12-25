#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>

#include "src/formats/audio_decode/cpp/audio.hpp"
#include "src/formats/image/image.hpp"
#include "tools/fuzz/cpp/rejected.hpp"

// Images and audio with the limits the models use.
extern "C" void fuzz_media(std::uint8_t route, const std::uint8_t* data,
                           std::size_t len) {
  using gufo::core::AudioFormats;
  const std::span bytes(data, len);
  try {
    switch (route % 4) {
      case 0:
        (void)gufo::core::DecodeImage(bytes);
        break;
      case 1:
        (void)gufo::core::DecodeImageRgba(bytes);
        break;
      default: {
        const auto audio = gufo::core::DecodeAudio(
            std::as_bytes(bytes),
            {.formats =
                 route % 4 == 2 ? AudioFormats::kPcmWav : AudioFormats::kAll,
             .max_pcm_bits = 32});
        const auto mono =
            gufo::core::DownmixMono(audio.samples, audio.channels);
        (void)gufo::core::Resample(mono, audio.sample_rate, 16000);
      }
    }
  } catch (const std::exception& error) {
    Rejected(error);
  }
}
