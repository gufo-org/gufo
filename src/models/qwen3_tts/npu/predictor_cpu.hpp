#ifndef GUFO_MODELS_QWEN3_TTS_NPU_PREDICTOR_CPU_HPP_
#define GUFO_MODELS_QWEN3_TTS_NPU_PREDICTOR_CPU_HPP_

// The code predictor (5 Qwen3 layers, 15 steps per frame) on a few CPU
// threads with AVX-512. A step reads 81 MB of int8 weights: four threads, two
// on each CCD, stream them at about 130 GB/s, the NPU's decode program at 34.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace gufo::models::qwen3_tts::npu {

class CpuPredictor {
public:
  static constexpr int kHidden = 1024, kInner = 3072, kHeads = 16, kKvHeads = 8,
                       kHeadDim = 128, kCapacity = 16, kThreads = 4;

  /// BF16 matrices [outputs][inputs] and F32 norms of one layer.
  struct Layer {
    const std::uint16_t *q, *k, *v, *o, *gate, *up, *down;
    const float *input_norm, *post_norm, *q_norm, *k_norm;
  };

  /// Whether the CPU has AVX-512 VNNI and this process may use kThreads CPUs.
  [[nodiscard]] static bool Supported();

  CpuPredictor(int layers, int heads, int vocabulary, float eps, float theta,
               int threads);
  ~CpuPredictor();

  void SetLayer(int layer, const Layer& weights);
  void SetHead(int head, const std::uint16_t* weights);
  void SetFinalNorm(const float* weights);

  /// Wakes the threads, calls `body` on one of them and returns when it is
  /// done. The other threads spin between the body's Runs.
  void Frame(const std::function<void()>& body);
  /// Within Frame's body: 1 or 2 rows [rows][kHidden] from `position` on.
  /// `logits` gets the last row's product with head `head`.
  void Run(const float* x, int rows, int position, int head, float* logits);

  struct Impl;

private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_tts::npu

#endif  // GUFO_MODELS_QWEN3_TTS_NPU_PREDICTOR_CPU_HPP_
