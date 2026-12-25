#ifndef GUFO_CORE_HIP_WEIGHT_UPLOAD_HPP_
#define GUFO_CORE_HIP_WEIGHT_UPLOAD_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::hip {

/// Bounded disk-to-device pipeline. Copy queues a tensor without waiting for
/// its upload; destinations must remain alive until Finish or destruction.
/// The mapped GGUF payloads are never touched.
class WeightUpload {
public:
  struct ColumnRange {
    std::size_t src_offset{0};
    std::size_t bytes{0};
  };

  /// The pinned chunks between disk and device. The HIP runtime keeps their
  /// memory, and 16 MiB of device memory for every stream, after the upload.
  enum class Staging {
    /// 16 chunks of 16 MiB with a stream each: half a gigabyte.
    kLarge,
    /// 8 chunks of 4 MiB with one stream: 48 MiB. Loads files of a few
    /// gigabytes at the same rate.
    kSmall,
  };

  static std::unique_ptr<WeightUpload> Create(
      std::span<const core::GgufMappedRegion> shards, std::string* error,
      Staging staging = Staging::kLarge);
  ~WeightUpload();
  WeightUpload(const WeightUpload&) = delete;
  WeightUpload& operator=(const WeightUpload&) = delete;

  bool Copy(std::uint32_t shard, std::uint64_t offset, std::size_t size,
            void* device, std::string* error);
  /// Streams one disk read to both `device` and `peer_device` (either may be
  /// null when only the other is requested).
  bool CopyDual(std::uint32_t shard, std::uint64_t offset, std::size_t size,
                void* device, void* peer_device, std::string* error);
  /// Streams `rows` contiguous rows of `src_row_bytes` from disk, packs the
  /// listed column byte `ranges` per row on the reader thread into pinned
  /// memory, and copies them to `device`. When `peer_ranges` is non-empty,
  /// packs and copies the peer's columns from the same disk read to
  /// `peer_device`.
  bool CopyColumns(std::uint32_t shard, std::uint64_t offset, std::size_t rows,
                   std::size_t src_row_bytes,
                   std::span<const ColumnRange> ranges, void* device,
                   std::string* error,
                   std::span<const ColumnRange> peer_ranges = {},
                   void* peer_device = nullptr);
  /// Resolve a pointer within the supplied mappings without reading its pages.
  bool CopyMapped(const void* source, std::size_t size, void* device,
                  std::string* error);
  /// The end of the copies queued so far, for Wait.
  std::uint64_t Position() const;
  /// Waits for the copies queued before `position`, including on failure.
  bool Wait(std::uint64_t position, std::string* error);
  /// Waits for every queued copy, including on failure.
  bool Finish(std::string* error);

private:
  struct State;
  WeightUpload();
  std::unique_ptr<State> state_;
};

}  // namespace gufo::hip

#endif
