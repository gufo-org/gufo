#ifndef GUFO_PLATFORM_CRYPTO_HMAC_HPP_
#define GUFO_PLATFORM_CRYPTO_HMAC_HPP_

#include <array>
#include <cstdint>
#include <span>

namespace gufo::crypto {

/// HMAC-SHA256 (RFC 2104) over the in-tree SHA-256.
[[nodiscard]] std::array<std::uint8_t, 32> HmacSha256(
    std::span<const std::uint8_t> key, std::span<const std::uint8_t> message);

/// Compares two byte strings in time that does not depend on where they
/// differ, for checking a MAC. Strings of different sizes are unequal.
[[nodiscard]] bool EqualConstantTime(std::span<const std::uint8_t> a,
                                     std::span<const std::uint8_t> b);

}  // namespace gufo::crypto

#endif  // GUFO_PLATFORM_CRYPTO_HMAC_HPP_
