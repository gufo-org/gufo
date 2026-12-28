#ifndef GUFO_MODELS_EMBEDDING_GEMMA2_NPU_ENCODER_NPU_HPP_
#define GUFO_MODELS_EMBEDDING_GEMMA2_NPU_ENCODER_NPU_HPP_

// EmbeddingGemma 2 embeddings (text, images, video, audio) on the XDNA NPU
// (`serve embedding --npu`). The GPU is not used. By its length a text runs
//   on the CPU, where the NPU would mostly wait (encoder_cpu.hpp);
//   on the NPU, all layers in one dispatch (encoder_layers.hpp), as does one
//   with media, whose towers run first;
//   or, on CPUs without AVX-512 BF16 and on Windows, with every matrix product
//   on gufo::npu::BfpGemm and norms, rotary embeddings, attention and pooling
//   on the CPU.

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "src/models/embedding_gemma2/batch_scheduler.hpp"
#include "src/models/embedding_gemma2/config.hpp"

namespace gufo::models::embedding_gemma2::npu {

/// The media that requests can have.
struct Media {
  bool images{true};  ///< or video
  bool audio{true};
};

class Encoder {
public:
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  /// Loads the text weights from `model_dir` onto the NPU. Null with `error`
  /// set when the NPU, its designs or the weights are unavailable.
  /// `per_product` takes the way of hosts without AVX-512 BF16, for tests.
  /// `media` is for the announced memory only.
  [[nodiscard]] static std::unique_ptr<Encoder> Create(
      const std::string& model_dir, std::string* error = nullptr,
      bool per_product = false, Media media = {});

  /// The checkpoint's configuration.
  [[nodiscard]] const ModelConfig& config() const;

  /// Tells that a call with images, video or audio comes soon.
  void Wake() const;

  /// Tells that it comes in a few milliseconds, with `rows` rows in the tower.
  void ExpectMedia(std::size_t rows) const;

  /// Pooled, L2-normalized embeddings, as hip::EncoderRuntime::
  /// EmbedMultimodal; images, video frames and audio clips go through the
  /// NPU towers (vision_npu.hpp, audio_npu.hpp) first. Concurrent calls share
  /// batches (batch_scheduler.hpp), those for the CPU beside those for the NPU;
  /// `queue_ms`, when given, receives the wait for either, the longer one.
  [[nodiscard]] bool EmbedMultimodal(
      const std::vector<EncoderSequence>& sequences,
      std::vector<std::vector<float>>* embeddings, std::string* error = nullptr,
      const std::function<bool()>& is_cancelled = {},
      double* queue_ms = nullptr);

  struct Impl;

private:
  Encoder();
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::embedding_gemma2::npu

#endif  // GUFO_MODELS_EMBEDDING_GEMMA2_NPU_ENCODER_NPU_HPP_
