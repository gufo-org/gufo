#ifndef GUFO_MODELS_QWEN3_TTS_NPU_PREDICTOR_CPU_HPP_
#define GUFO_MODELS_QWEN3_TTS_NPU_PREDICTOR_CPU_HPP_

// The code predictor (5 Qwen3 layers, 15 steps per frame) on a few CPU
// threads with AVX-512. A step reads 81 MB of int8 weights: six threads, three
// on each CCD, read them at about 240 GB/s, partly from the caches, the NPU at
// 54. Several sequences share a step's weights, each with the bits it would
// have alone.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace gufo::models::qwen3_tts::npu {

class CpuPredictor {
public:
  static constexpr int kHidden = 1024, kInner = 3072, kHeads = 16, kKvHeads = 8,
                       kHeadDim = 128, kCapacity = 16, kSequences = 8,
                       kThreads = 6, kMinThreads = 4;
  /// From kMany sequences on, where the cores and not the memory are the
  /// limit, more threads help.
  static constexpr int kMany = 3, kBatchThreads = 12;

  /// BF16 matrices [outputs][inputs] and F32 norms of one layer.
  struct Layer {
    const std::uint16_t *q, *k, *v, *o, *gate, *up, *down;
    const float *input_norm, *post_norm, *q_norm, *k_norm;
  };

  /// Whether the CPU has AVX-512 VNNI and this process may use kMinThreads
  /// CPUs. It runs on kThreads where it may.
  [[nodiscard]] static bool Supported();

  CpuPredictor(int layers, int heads, int vocabulary, float eps, float theta,
               int threads);
  ~CpuPredictor();

  void SetLayer(int layer, const Layer& weights);
  void SetHead(int head, const std::uint16_t* weights);
  void SetFinalNorm(const float* weights);

  /// Wakes the threads for work on so many sequences, calls `body` on one of
  /// them and returns when it is done. The other threads spin between the
  /// body's Runs.
  void Frame(int sequences, const std::function<void()>& body);
  /// Within Frame's body: 1 or 2 rows from `position` on of each sequence, x
  /// [sequences][rows][kHidden]. `logits` [sequences][vocabulary] gets the
  /// products of their last rows with head `head`.
  void Run(const float* x, int sequences, int rows, int position, int head,
           float* logits);

  struct Impl;

private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_tts::npu

#endif  // GUFO_MODELS_QWEN3_TTS_NPU_PREDICTOR_CPU_HPP_
