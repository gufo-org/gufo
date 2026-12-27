#ifndef GUFO_MODELS_QWEN3_TTS_NPU_CODEC_CPU_HPP_
#define GUFO_MODELS_QWEN3_TTS_NPU_CODEC_CPU_HPP_

// The Qwen3-TTS 12 Hz codec decoder on a few CPU threads with AVX-512 BF16:
// 2.5 G multiply-accumulates turn a frame's 16 codes into 1920 samples. The
// CPU has nothing else to do while the NPU runs the talker, which takes several
// times as long per frame. Weights and the products' inputs are BF16, sums
// and everything between the products FP32.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace gufo::models::qwen3_tts::npu {

class CpuCodec {
public:
  static constexpr int kGroups = 16, kSamples = 1920, kThreads = 4;
  /// Frames of one Decode. More at a time read the weights less often.
  static constexpr int kFrames = 4;
  /// What the convolutions after the transformer read of the past, in frames.
  static constexpr int kMemory = 10;

  /// Whether the CPU has AVX-512 BF16 and this process may use kThreads CPUs.
  [[nodiscard]] static bool Supported();

  /// `tensor` gives the F32 data of a checkpoint tensor, by its name after
  /// "decoder."; the layer count and the rest of the shape are the 12 Hz
  /// tokenizer's.
  using Tensors = std::function<const float*(const std::string& tensor)>;
  explicit CpuCodec(const Tensors& tensor, int threads = kThreads);
  ~CpuCodec();

  /// What a stream of frames leaves behind for the next one; as constructed,
  /// that of none.
  class State {
  public:
    State();
    ~State();
    State(const State& state);
    State& operator=(const State& state);
    /// Forgets the frames.
    void Reset();

  private:
    friend class CpuCodec;
    struct Data;
    std::unique_ptr<Data> data_;
  };

  /// Decodes `frames` frames of `codes` [frames][16] (each below the codebook
  /// size) after those `state` has seen into `samples` [frames][1920]. The
  /// samples do not depend on how a stream is cut into calls, bit for bit.
  /// `busy` takes twice the threads. The first `skip` frames only pass through
  /// the transformer, a small part of the work, and their samples stay as they
  /// are: the samples of the kMemory frames after them are wrong.
  void Decode(State& state, const std::uint32_t* codes, std::size_t frames,
              float* samples, bool busy = false, std::size_t skip = 0);

  struct Impl;

private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_tts::npu

#endif  // GUFO_MODELS_QWEN3_TTS_NPU_CODEC_CPU_HPP_
