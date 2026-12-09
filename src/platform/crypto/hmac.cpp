#include "src/platform/crypto/hmac.hpp"

#include <algorithm>
#include <cstddef>

#include "src/platform/crypto/sha256.hpp"

namespace gufo::crypto {

std::array<std::uint8_t, 32> HmacSha256(std::span<const std::uint8_t> key,
                                        std::span<const std::uint8_t> message) {
  constexpr std::size_t kBlockBytes = 64;
  // A key longer than a block is replaced by its digest; a shorter one is
  // padded with zeros.
  std::array<std::uint8_t, kBlockBytes> block{};
  if (key.size() > kBlockBytes) {
    Sha256Hasher hashed_key;
    hashed_key.Update(key);
    const auto digest = hashed_key.Finish();
    std::ranges::copy(digest, block.begin());
  } else {
    std::ranges::copy(key, block.begin());
  }
  std::array<std::uint8_t, kBlockBytes> pad{};
  for (std::size_t i = 0; i < kBlockBytes; ++i) {
    pad[i] = static_cast<std::uint8_t>(block[i] ^ 0x36U);
  }
  Sha256Hasher inner;
  inner.Update(pad);
  inner.Update(message);
  const auto inner_digest = inner.Finish();
  for (std::size_t i = 0; i < kBlockBytes; ++i) {
    pad[i] = static_cast<std::uint8_t>(block[i] ^ 0x5cU);
  }
  Sha256Hasher outer;
  outer.Update(pad);
  outer.Update(inner_digest);
  return outer.Finish();
}

bool EqualConstantTime(std::span<const std::uint8_t> a,
                       std::span<const std::uint8_t> b) {
  if (a.size() != b.size()) {
    return false;
  }
  std::uint8_t difference = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    difference = static_cast<std::uint8_t>(difference | (a[i] ^ b[i]));
  }
  return difference == 0;
}

}  // namespace gufo::crypto
