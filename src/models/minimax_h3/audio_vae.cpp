#include "src/models/minimax_h3/audio_vae.hpp"

#include <cmath>
#include <exception>
#include <utility>

#include "src/models/minimax_h3/json.hpp"

namespace gufo::minimax_h3 {

bool ReadAudioLatentNormalization(
    const ModelInventory& inventory,
    std::array<float, kH3AudioVaeLatentChannels>* mean,
    std::array<float, kH3AudioVaeLatentChannels>* deviation,
    std::string* error) {
  try {
    const json::Value config = json::ParseFile(
        inventory.model_root() / "FL2VA/audio_vae/config.json", 1U << 20U);
    const json::Value* mean_value = config.Find("latents_mean");
    const json::Value* std_value = config.Find("latents_std");
    if (mean_value == nullptr || std_value == nullptr ||
        !mean_value->IsArray() || !std_value->IsArray() ||
        mean_value->AsArray().size() != mean->size() ||
        std_value->AsArray().size() != deviation->size()) {
      throw json::Error("latent normalization shape differs");
    }
    for (std::size_t index = 0; index < mean->size(); ++index) {
      (*mean)[index] =
          static_cast<float>(mean_value->AsArray()[index].AsDouble());
      (*deviation)[index] =
          static_cast<float>(std_value->AsArray()[index].AsDouble());
      if (!std::isfinite((*mean)[index]) ||
          !std::isfinite((*deviation)[index]) || (*deviation)[index] <= 0.0F) {
        throw json::Error("latent normalization contains invalid values");
      }
    }
    return true;
  } catch (const std::exception& exception) {
    if (error != nullptr) {
      *error =
          "MiniMax H3 AudioVAE config failed: " + std::string(exception.what());
    }
    return false;
  }
}

#if !defined(ENGINE_ENABLE_HIP)

struct AudioVaeDecoder::Impl {};

AudioVaeDecoder::AudioVaeDecoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
AudioVaeDecoder::~AudioVaeDecoder() = default;
AudioVaeDecoder::AudioVaeDecoder(AudioVaeDecoder&&) noexcept = default;
AudioVaeDecoder& AudioVaeDecoder::operator=(AudioVaeDecoder&&) noexcept =
    default;

std::unique_ptr<AudioVaeDecoder> AudioVaeDecoder::Create(
    const ModelInventory&, int, const CancellationToken*, AudioVaeTelemetry*,
    std::string* error) {
  if (error != nullptr) {
    *error = "MiniMax H3 AudioVAE requires a HIP-enabled build";
  }
  return nullptr;
}

bool AudioVaeDecoder::Decode(std::span<const float>, const CancellationToken*,
                             AudioVaeProgress, void*, AudioWaveform*,
                             AudioVaeTelemetry*, std::string* error) {
  if (error != nullptr) {
    *error = "MiniMax H3 AudioVAE requires a HIP-enabled build";
  }
  return false;
}

int AudioVaeDecoder::latent_frames() const noexcept {
  return 0;
}
int AudioVaeDecoder::samples() const noexcept {
  return 0;
}

#endif

}  // namespace gufo::minimax_h3
