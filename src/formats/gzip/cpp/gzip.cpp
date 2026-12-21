#include "src/formats/gzip/cpp/gzip.hpp"

#include <gufo/gzip.h>

#include <stdexcept>

namespace gufo::core {
namespace {

const std::uint8_t* Bytes(std::span<const std::byte> bytes) noexcept {
  return reinterpret_cast<const std::uint8_t*>(bytes.data());
}

}  // namespace

std::string_view GzipStatusText(GzipStatus status) noexcept {
  switch (status) {
    case GzipStatus::kOk:
      return "ok";
    case GzipStatus::kTruncated:
      return "truncated gzip data";
    case GzipStatus::kCorrupt:
      return "corrupt gzip data";
    case GzipStatus::kLength:
      return "gzip data of the wrong decoded length";
    case GzipStatus::kTrailing:
      return "bytes after the gzip member";
  }
  return "unknown gzip status";
}

std::optional<std::size_t> GzipRecordedSize(std::span<const std::byte> bytes) {
  std::size_t decoded = 0;
  switch (gufo_gzip_recorded_len(Bytes(bytes), bytes.size(), &decoded)) {
    case GUFO_GZIP_OK:
      return decoded;
    case GUFO_GZIP_INTERNAL:
      throw std::logic_error("Rust gzip decoder failed internally");
    default:
      return std::nullopt;
  }
}

GzipStatus DecodeGzip(std::span<const std::byte> bytes,
                      std::span<std::byte> out) {
  switch (gufo_gzip_decode(Bytes(bytes), bytes.size(),
                           reinterpret_cast<std::uint8_t*>(out.data()),
                           out.size())) {
    case GUFO_GZIP_OK:
      return GzipStatus::kOk;
    case GUFO_GZIP_TRUNCATED:
      return GzipStatus::kTruncated;
    case GUFO_GZIP_CORRUPT:
      return GzipStatus::kCorrupt;
    case GUFO_GZIP_LENGTH:
      return GzipStatus::kLength;
    case GUFO_GZIP_TRAILING:
      return GzipStatus::kTrailing;
    case GUFO_GZIP_INTERNAL:
      break;
  }
  throw std::logic_error("Rust gzip decoder failed internally");
}

}  // namespace gufo::core
