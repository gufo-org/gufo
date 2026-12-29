#ifndef GUFO_MODELS_MINIMAX_H3_AUDIO_VAE_ENCODER_HPP_
#define GUFO_MODELS_MINIMAX_H3_AUDIO_VAE_ENCODER_HPP_

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/minimax_h3/audio_vae.hpp"
#include "src/models/minimax_h3/runtime.hpp"

namespace gufo::minimax_h3 {

// A minute of sound, four times what a reference may hold.
inline constexpr int kH3AudioVaeEncoderMaximumLatents = 2400;

// Latent frames of `samples` samples: a partial last hop is filled with
// silence.
[[nodiscard]] constexpr int AudioLatentFrames(std::size_t samples) noexcept {
  return static_cast<int>((samples + kH3AudioVaeHopLength - 1U) /
                          kH3AudioVaeHopLength);
}

// AudioVAE encoder: a DAC convolution stack over each stereo channel, one
// causal attention block that narrows 2048 features to 32, and the projection
// to the posterior mean. MiniMax always conditions on the mean, so the
// checkpoint's variance projection is unused.
class AudioVaeEncoder {
public:
  ~AudioVaeEncoder();
  AudioVaeEncoder(const AudioVaeEncoder&) = delete;
  AudioVaeEncoder& operator=(const AudioVaeEncoder&) = delete;

  [[nodiscard]] static std::unique_ptr<AudioVaeEncoder> Create(
      const ModelInventory& inventory, const CancellationToken* cancellation,
      std::string* error = nullptr);

  // `pcm` is channel-major stereo F32 at 32 kHz. `rows` receives the
  // normalized latents as the transformer takes them, [2 * latent frames][32]
  // with one stereo channel after the other.
  [[nodiscard]] bool Encode(std::span<const float> pcm,
                            const CancellationToken* cancellation,
                            std::vector<float>* rows,
                            std::string* error = nullptr);

private:
  struct Impl;
  explicit AudioVaeEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_AUDIO_VAE_ENCODER_HPP_
