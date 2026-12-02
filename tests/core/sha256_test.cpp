// Differential test of gufo::crypto SHA-256 against OpenSSL's EVP_sha256,
// the implementation it replaced.
#include "src/platform/crypto/sha256.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using gufo::crypto::Sha256Hasher;
using Digest = std::array<std::uint8_t, 32>;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

Digest Reference(std::span<const std::uint8_t> bytes) {
  Digest digest{};
  unsigned int size = 0;
  Expect(EVP_Digest(bytes.data(), bytes.size(), digest.data(), &size,
                    EVP_sha256(), nullptr) == 1 &&
             size == digest.size(),
         "OpenSSL SHA-256");
  return digest;
}

std::string Hex(const Digest& digest) {
  constexpr std::string_view kHex = "0123456789abcdef";
  std::string text;
  for (const std::uint8_t byte : digest) {
    text.push_back(kHex[byte >> 4]);
    text.push_back(kHex[byte & 15]);
  }
  return text;
}

/// Whether `call` throws a runtime_error with `message`, the OpenSSL-era text.
template<typename Call>
bool Throws(Call call, std::string_view message) {
  try {
    call();
  } catch (const std::runtime_error& error) {
    return error.what() == message;
  }
  return false;
}

/// Chunk lengths mixing tiny updates, block-sized ones and large ones.
std::size_t ChunkLength(std::mt19937_64& random, std::size_t remaining) {
  std::size_t limit = 0;
  switch (random() % 4) {
    case 0:
      limit = 8;
      break;
    case 1:
      limit = 130;
      break;
    case 2:
      limit = 65536;
      break;
    default:
      limit = remaining;
      break;
  }
  return std::min(remaining, std::size_t{random() % (limit + 1)});
}

struct Counts {
  std::size_t messages = 0;
  std::size_t prefixes = 0;
  std::size_t bytes = 0;
};

/// Hashes `bytes` in random chunks and compares the result, and for short
/// messages the Digest() of every chunk prefix, with OpenSSL.
void Compare(std::span<const std::uint8_t> bytes, std::mt19937_64& random,
             Counts& counts) {
  const bool prefixes = bytes.size() <= 65536;
  Sha256Hasher hasher;
  std::size_t at = 0;
  while (at < bytes.size()) {
    const std::size_t length = ChunkLength(random, bytes.size() - at);
    hasher.Update(bytes.subspan(at, length));
    at += length;
    if (prefixes) {
      Expect(hasher.Digest() == Reference(bytes.first(at)),
             "Digest() of a prefix at " + std::to_string(at) + " of " +
                 std::to_string(bytes.size()));
      ++counts.prefixes;
    }
  }
  Expect(hasher.Finish() == Reference(bytes),
         "digest of " + std::to_string(bytes.size()) + " bytes");
  Expect(gufo::crypto::Sha256Hex(bytes) == Hex(Reference(bytes)),
         "Sha256Hex of " + std::to_string(bytes.size()) + " bytes");
  ++counts.messages;
  counts.bytes += bytes.size();
}

}  // namespace

int main() {
  constexpr std::size_t kMiB = std::size_t{1} << 20;
  std::mt19937_64 random(1508);
  std::vector<std::uint8_t> data(8 * kMiB + 1);
  for (auto& byte : data)
    byte = static_cast<std::uint8_t>(random());
  const std::span<const std::uint8_t> all(data);

  Counts counts;
  for (const std::size_t size :
       {std::size_t{0}, std::size_t{55}, std::size_t{56}, std::size_t{63},
        std::size_t{64}, std::size_t{65}, 8 * kMiB - 1, 8 * kMiB,
        8 * kMiB + 1}) {
    Compare(all.first(size), random, counts);
  }
  for (std::size_t size = 0; size <= 256; ++size) {
    Compare(all.subspan(random() % 4096, size), random, counts);
  }
  for (int sample = 0; sample < 200; ++sample) {
    const std::size_t size = random() % (kMiB + 1);
    Compare(all.subspan(random() % (all.size() - size + 1), size), random,
            counts);
  }

  {
    Sha256Hasher hasher;
    hasher.Update(all.first(100));
    Expect(hasher.Digest() == hasher.Digest(),
           "Digest() leaves the state unchanged");
    const Digest digest = hasher.Finish();
    Expect(digest == Reference(all.first(100)), "Finish after Digest()");
    Expect(
        Throws([&] { hasher.Update(all.first(1)); }, "cannot update SHA-256"),
        "Update after Finish throws");
    Expect(Throws([&] { static_cast<void>(hasher.Finish()); },
                  "cannot finish SHA-256"),
           "Finish after Finish throws");
    Expect(Throws([&] { static_cast<void>(hasher.Digest()); },
                  "cannot finish SHA-256"),
           "Digest after Finish throws");
  }
  {
    Sha256Hasher moved;
    moved.Update(all.first(3));
    Sha256Hasher target = std::move(moved);
    Expect(target.Finish() == Reference(all.first(3)),
           "a moved hasher keeps its state");
  }

  const auto path = std::filesystem::temp_directory_path() /
                    ("gufo-sha256-test-" + std::to_string(random()));
  for (const std::size_t size : {std::size_t{0}, 8 * kMiB + 1}) {
    {
      std::ofstream output(path, std::ios::binary | std::ios::trunc);
      output.write(reinterpret_cast<const char*>(data.data()),
                   static_cast<std::streamsize>(size));
      Expect(static_cast<bool>(output), "write the temporary file");
    }
    Expect(gufo::crypto::Sha256FileHex(path) == Hex(Reference(all.first(size))),
           "Sha256FileHex of " + std::to_string(size) + " bytes");
  }
  std::filesystem::remove(path);
  Expect(Throws([&] { static_cast<void>(gufo::crypto::Sha256FileHex(path)); },
                "cannot open file for SHA-256"),
         "Sha256FileHex of a missing file throws");

  std::cout << "PASS: " << counts.messages << " messages (" << counts.bytes
            << " bytes) and " << counts.prefixes
            << " prefix digests match OpenSSL\n";
  return 0;
}
