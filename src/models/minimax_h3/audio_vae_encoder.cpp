#include "src/models/minimax_h3/audio_vae_encoder.hpp"

#include <utility>

namespace gufo::minimax_h3 {

#if !defined(ENGINE_ENABLE_HIP)

struct AudioVaeEncoder::Impl {};

AudioVaeEncoder::AudioVaeEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
AudioVaeEncoder::~AudioVaeEncoder() = default;

std::unique_ptr<AudioVaeEncoder> AudioVaeEncoder::Create(
    const ModelInventory&, const CancellationToken*, std::string* error) {
  if (error != nullptr) {
    *error = "MiniMax H3 AudioVAE encoder requires a HIP-enabled build";
  }
  return nullptr;
}

bool AudioVaeEncoder::Encode(std::span<const float>, const CancellationToken*,
                             std::vector<float>*, std::string* error) {
  if (error != nullptr) {
    *error = "MiniMax H3 AudioVAE encoder requires a HIP-enabled build";
  }
  return false;
}

#endif

}  // namespace gufo::minimax_h3
