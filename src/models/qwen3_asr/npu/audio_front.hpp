#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>

namespace gufo::models::qwen3_asr::npu {

// The audio encoder up to its layers, on the CPU: three 3 x 3 convolutions of
// stride 2 over a second of log-mel at a time, and the projection of the 13
// times that remain.
class AudioFront {
public:
  static constexpr int kMels = 128, kFrames = 100, kTimes = 13, kChannels = 480,
                       kHidden = 1024;
  // BF16, as the model has them.
  struct Part {
    const std::uint16_t *weight, *bias;
  };
  AudioFront(Part conv1, Part conv2, Part conv3, const std::uint16_t* out);
  ~AudioFront();
  AudioFront(const AudioFront&) = delete;
  AudioFront& operator=(const AudioFront&) = delete;

  // How many tokens `frames` give.
  static std::size_t Tokens(std::size_t frames);
  // mel: [kMels][frames]. row(token, time) is where the token's kHidden values
  // go in BF16; its time is that within its second.
  void Run(std::span<const float> mel, std::size_t frames,
           const std::function<std::uint16_t*(std::size_t, int)>& row);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_asr::npu
