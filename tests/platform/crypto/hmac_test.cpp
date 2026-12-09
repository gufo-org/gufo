// gufo::crypto HMAC-SHA256 against the RFC 4231 vectors and, differentially,
// against OpenSSL's HMAC over random keys and messages of every block-relative
// length; plus EqualConstantTime.
#include "src/platform/crypto/hmac.hpp"

#include <openssl/evp.h>
#include <openssl/hmac.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using gufo::crypto::EqualConstantTime;
using gufo::crypto::HmacSha256;
using Bytes = std::vector<std::uint8_t>;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

Bytes Text(std::string_view text) {
  return {text.begin(), text.end()};
}

Bytes Repeat(std::uint8_t byte, std::size_t count) {
  return Bytes(count, byte);
}

Bytes Range(std::uint8_t first, std::uint8_t last) {
  Bytes bytes;
  for (unsigned value = first; value <= last; ++value) {
    bytes.push_back(static_cast<std::uint8_t>(value));
  }
  return bytes;
}

std::string Hex(std::span<const std::uint8_t> bytes) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string text;
  for (const std::uint8_t byte : bytes) {
    text += kDigits[byte >> 4];
    text += kDigits[byte & 0x0f];
  }
  return text;
}

std::array<std::uint8_t, 32> Reference(std::span<const std::uint8_t> key,
                                       std::span<const std::uint8_t> message) {
  std::array<std::uint8_t, 32> mac{};
  unsigned int size = 0;
  // OpenSSL rejects a null key even when it is empty.
  static constexpr std::uint8_t kEmpty = 0;
  const std::uint8_t* key_bytes = key.empty() ? &kEmpty : key.data();
  Expect(HMAC(EVP_sha256(), key_bytes, static_cast<int>(key.size()),
              message.data(), message.size(), mac.data(), &size) != nullptr &&
             size == mac.size(),
         "OpenSSL HMAC");
  return mac;
}

void Rfc4231() {
  struct Case {
    const char* name;
    Bytes key;
    Bytes message;
    const char* mac;
  };
  const Case cases[] = {
      {"1", Repeat(0x0b, 20), Text("Hi There"),
       "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"},
      {"2", Text("Jefe"), Text("what do ya want for nothing?"),
       "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"},
      {"3", Repeat(0xaa, 20), Repeat(0xdd, 50),
       "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe"},
      {"4", Range(0x01, 0x19), Repeat(0xcd, 50),
       "82558a389a443c0ea4cc819899f2083a85f0faa3e578f8077a2e3ff46729665b"},
      {"6", Repeat(0xaa, 131),
       Text("Test Using Larger Than Block-Size Key - Hash Key First"),
       "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"},
      {"7", Repeat(0xaa, 131),
       Text("This is a test using a larger than block-size key and a larger "
            "than block-size data. The key needs to be hashed before being "
            "used by the HMAC algorithm."),
       "9b09ffa71b942fcb27635fbcd5b0e944bfdc63644f0713938a7f51535c3a35e2"},
  };
  for (const Case& c : cases) {
    Expect(Hex(HmacSha256(c.key, c.message)) == c.mac,
           std::string("RFC 4231 case ") + c.name);
  }
}

void MatchesOpenSsl() {
  std::mt19937 random(0x484d4143U);
  std::uniform_int_distribution<int> byte(0, 255);
  const auto bytes = [&](std::size_t size) {
    Bytes out(size);
    for (auto& value : out) {
      value = static_cast<std::uint8_t>(byte(random));
    }
    return out;
  };
  // Keys around the 64-byte block (padded, exact, hashed) and messages around
  // block multiples.
  for (const std::size_t key_size : {0, 1, 32, 63, 64, 65, 128, 4096}) {
    for (const std::size_t message_size :
         {0, 1, 55, 56, 63, 64, 65, 119, 128, 1000}) {
      const Bytes key = bytes(key_size);
      const Bytes message = bytes(message_size);
      Expect(HmacSha256(key, message) == Reference(key, message),
             "HMAC-SHA256 matches OpenSSL for key " + std::to_string(key_size) +
                 ", message " + std::to_string(message_size));
    }
  }
}

void ConstantTimeEquality() {
  const Bytes a = Text("0123456789abcdef");
  Bytes b = a;
  Expect(EqualConstantTime(a, b), "equal bytes compare equal");
  b.back() ^= 1;
  Expect(!EqualConstantTime(a, b), "a last-byte difference is found");
  b = a;
  b.front() ^= 0x80;
  Expect(!EqualConstantTime(a, b), "a first-byte difference is found");
  Expect(!EqualConstantTime(a, Bytes(a.begin(), a.end() - 1)),
         "different sizes compare unequal");
  Expect(EqualConstantTime({}, {}), "empty strings compare equal");
}

}  // namespace

int main() {
  Rfc4231();
  MatchesOpenSsl();
  ConstantTimeEquality();
  std::cout << "hmac_test: all checks passed\n";
  return 0;
}
