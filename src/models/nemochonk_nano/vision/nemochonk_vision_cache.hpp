// The runner's image caches: decoded images by their bytes' SHA-256 (host)
// and their encoder rows (device), least recently used first out.
#pragma once

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <vector>

#include "src/models/nemochonk_nano/vision/nemochonk_vision_encoder.hpp"
#include "src/models/nemochonk_nano/vision/nemochonk_vision_image.hpp"

namespace gufo::models::nemochonk::vision {

using ImageDigest = std::array<std::uint8_t, 32>;

/// An image as the template and the encoder see it.
struct DecodedImage {
  ImageDigest digest{};  // SHA-256 of the uploaded bytes
  RgbImage image;
  ImageGrid grid;
};

/// The encoder's rows of one image: [count][kOutputWidth] F32 (device).
struct ImageRows {
  float* device{nullptr};
  std::size_t count{0};
  ImageRows() = default;
  ImageRows(const ImageRows&) = delete;
  ImageRows& operator=(const ImageRows&) = delete;
  ~ImageRows() {
    if (device != nullptr)
      (void)hipFree(device);
  }
  [[nodiscard]] std::size_t bytes() const {
    return count * kOutputWidth * sizeof(float);
  }
};

class ImageCache {
public:
  static constexpr std::size_t kDecodedBytes = std::size_t{128} << 20;
  /// About seven of the largest images (55 x 55 rows, 37 MiB each).
  static constexpr std::size_t kRowsBytes = std::size_t{256} << 20;

  [[nodiscard]] std::shared_ptr<const DecodedImage> Decoded(
      const ImageDigest& digest,
      const std::function<std::shared_ptr<const DecodedImage>()>& decode) {
    {
      const std::lock_guard lock(mutex_);
      if (auto hit = Find(decoded_, digest))
        return hit;
    }
    auto image = decode();
    const std::lock_guard lock(mutex_);
    Put(decoded_, decoded_bytes_, kDecodedBytes, digest, image,
        image->image.rgb.size());
    return image;
  }
  [[nodiscard]] std::shared_ptr<const ImageRows> FindRows(
      const ImageDigest& digest) {
    const std::lock_guard lock(mutex_);
    return Find(rows_, digest);
  }
  void PutRows(const ImageDigest& digest,
               std::shared_ptr<const ImageRows> rows) {
    const std::lock_guard lock(mutex_);
    const std::size_t cost = rows->bytes();
    Put(rows_, rows_bytes_, kRowsBytes, digest, std::move(rows), cost);
  }

private:
  template<class T>
  struct Entry {
    ImageDigest digest;
    std::shared_ptr<const T> value;
    std::size_t cost;
  };
  template<class T>
  static std::shared_ptr<const T> Find(std::list<Entry<T>>& list,
                                       const ImageDigest& digest) {
    for (auto it = list.begin(); it != list.end(); ++it) {
      if (it->digest != digest)
        continue;
      list.splice(list.begin(), list, it);
      return list.front().value;
    }
    return nullptr;
  }
  template<class T>
  static void Put(std::list<Entry<T>>& list, std::size_t& bytes,
                  std::size_t limit, const ImageDigest& digest,
                  std::shared_ptr<const T> value, std::size_t cost) {
    if (cost > limit || Find(list, digest) != nullptr)
      return;
    list.push_front({digest, std::move(value), cost});
    bytes += cost;
    while (bytes > limit) {
      bytes -= list.back().cost;
      list.pop_back();
    }
  }

  std::mutex mutex_;
  std::list<Entry<DecodedImage>> decoded_;
  std::list<Entry<ImageRows>> rows_;
  std::size_t decoded_bytes_{0};
  std::size_t rows_bytes_{0};
};

}  // namespace gufo::models::nemochonk::vision
