#ifndef GUFO_CORE_GZIP_HPP_
#define GUFO_CORE_GZIP_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace gufo::core {

// One gzip member (RFC 1952), decoded in Rust.

// Why DecodeGzip rejected a member.
enum class GzipStatus : std::uint8_t {
  kOk,
  // The data ends before the member does.
  kTruncated,
  // Not gzip, a damaged deflate stream, or a CRC32 or ISIZE mismatch.
  kCorrupt,
  // The member decodes to a different length than the output.
  kLength,
  // Bytes follow the member.
  kTrailing,
};

[[nodiscard]] std::string_view GzipStatusText(GzipStatus status) noexcept;

// The decoded length the member's trailer records (ISIZE, modulo 2^32), or
// nullopt when `bytes` is too short or does not start like gzip.
[[nodiscard]] std::optional<std::size_t> GzipRecordedSize(
    std::span<const std::byte> bytes);

// Decodes the single member in `bytes` into all of `out`, checking its CRC32
// and length; nothing may follow it. On an error `out` holds unspecified
// bytes.
[[nodiscard]] GzipStatus DecodeGzip(std::span<const std::byte> bytes,
                                    std::span<std::byte> out);

}  // namespace gufo::core

#endif  // GUFO_CORE_GZIP_HPP_
