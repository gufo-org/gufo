#ifndef GUFO_MODELS_QWEN_VISION_ENCODER_HPP_
#define GUFO_MODELS_QWEN_VISION_ENCODER_HPP_

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/formats/image/image.hpp"

namespace gufo::models::qwen::vision {

/// Shared Qwen3.8 ViT operator graph. Each model supplies and validates its
/// own projector/output width; language-model state never lives here.
class Encoder {
public:
  class Embedding {
  public:
    ~Embedding();
    Embedding(const Embedding&) = delete;
    Embedding& operator=(const Embedding&) = delete;
    [[nodiscard]] const float* data() const noexcept { return data_; }
    [[nodiscard]] std::uint32_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }

  private:
    friend class Encoder;
    Embedding() = default;
    float* data_{nullptr};
    std::uint32_t rows_{0};
    std::uint32_t width_{0};
  };

  using Observer =
      std::function<void(std::string_view, std::span<const float>)>;
  using CancellationCheck = std::function<bool()>;
  Encoder(const std::filesystem::path& path, std::uint32_t output_width);
  /// An explicit sidecar is required to exist. Otherwise discover the canonical
  /// sidecar beside the target or its quantization subdirectory.
  [[nodiscard]] static std::shared_ptr<Encoder> Open(
      const std::filesystem::path& target, const std::filesystem::path& sidecar,
      std::uint32_t output_width);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;
  [[nodiscard]] const std::string& identity() const;
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  /// Size of the sidecar, about what Upload() makes resident.
  [[nodiscard]] std::uint64_t WeightBytes() const noexcept;
  /// Upload the weights now instead of in the first Encode. Repeated calls
  /// keep the existing upload.
  void Upload();
  /// Serialized by the owning model scheduler. Pixel grid is already resized.
  /// Uploads the weights if Upload has not; scratch is bounded by image
  /// dimensions.
  [[nodiscard]] std::shared_ptr<const Embedding> Encode(
      const core::Image& image, const Observer& observer = {},
      const CancellationCheck& is_cancelled = {});
  /// The embeddings of several images. Small ones share their passes through
  /// the GPU, up to kBatchPatches at once.
  [[nodiscard]] std::vector<std::shared_ptr<const Embedding>> Encode(
      std::span<const core::Image* const> images,
      const CancellationCheck& is_cancelled = {});
  static constexpr std::size_t kBatchPatches = 8192;

private:
  [[nodiscard]] std::vector<std::shared_ptr<const Embedding>> EncodeBatch(
      std::span<const core::Image* const> images, const Observer& observer,
      const CancellationCheck& is_cancelled);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Hash the sidecar and upload its weights while the model loads, before the
/// runner claims state capacity and the RAM cache is sized. Otherwise the first
/// image request hashes the whole sidecar in its queue time and uploads the
/// weights in its prefill, after admission and the cache were sized without
/// them. Logs `event=vision_prepared`; a null encoder is a no-op.
void PrepareForServing(const std::shared_ptr<Encoder>& encoder);

}  // namespace gufo::models::qwen::vision
#endif
