// Core WebP decoding contracts for
// https://github.com/gufo-org/gufo/issues/1279. Expected dimensions and pixel
// digests were recorded from the libwebp baseline in
// tests/fixtures/webp/README.md.
#include <gufo/webp_decode.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/image/image.hpp"
#include "tests/support/doctest.hpp"

namespace {

using Bytes = std::vector<std::uint8_t>;

// FNV-1a over packed RGB8, matching the audit harness.
std::uint64_t Digest(std::span<const std::uint8_t> pixels) {
  std::uint64_t hash = 0xcbf29ce484222325ULL;
  for (const auto byte : pixels)
    hash = (hash ^ byte) * 0x100000001b3ULL;
  return hash;
}

Bytes ReadFixture(std::string_view name) {
  const auto path =
      std::filesystem::path(GUFO_WEBP_FIXTURES) / std::string(name);
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot read " + path.string());
  return {std::istreambuf_iterator<char>(in), {}};
}

// Return the observable error, including its type, rather than merely checking
// that some exception escaped.
std::string DecodeError(std::span<const std::uint8_t> bytes) {
  try {
    (void)gufo::core::DecodeImage(bytes);
  } catch (const std::invalid_argument& error) {
    return error.what();
  } catch (const std::exception& error) {
    return std::string("unexpected exception: ") + error.what();
  }
  return "decoded";
}

const Bytes kRgb{255, 0,  0,  0,  255, 0,  0,  0,  255,
                 10,  20, 30, 40, 50,  60, 70, 80, 90};

}  // namespace

TEST_CASE("Lossless VP8L matches the recorded RGB digest") {
  const auto image = gufo::core::DecodeImage(ReadFixture("webp_lossless.webp"));
  CHECK(image.width == 128);
  CHECK(image.height == 128);
  REQUIRE(image.pixels.size() == std::size_t{128} * 128 * 3);
  CHECK(Digest(image.pixels) == 0xf90f1b350b066325ULL);
}

TEST_CASE("Lossy VP8 matches the recorded RGB digest") {
  const auto image = gufo::core::DecodeImage(ReadFixture("webp_lossy.webp"));
  CHECK(image.width == 128);
  CHECK(image.height == 128);
  REQUIRE(image.pixels.size() == std::size_t{128} * 128 * 3);
  CHECK(Digest(image.pixels) == 0x562fd48d46333365ULL);
}

TEST_CASE("Extended alpha WebP matches the recorded RGB digest") {
  const auto image =
      gufo::core::DecodeImage(ReadFixture("extended-alpha-512x512.webp"));
  CHECK(image.width == 512);
  CHECK(image.height == 512);
  REQUIRE(image.pixels.size() == std::size_t{512} * 512 * 3);
  CHECK(Digest(image.pixels) == 0xefa90bfccd23cf30ULL);
}

TEST_CASE("Lossless alpha is dropped and RGBA output is opaque") {
  const auto bytes = ReadFixture("alpha_lossless.webp");
  const auto image = gufo::core::DecodeImage(bytes);
  CHECK(image.width == 3);
  CHECK(image.height == 2);
  CHECK(image.pixels == kRgb);

  const auto rgba = gufo::core::DecodeImageRgba(bytes);
  CHECK(rgba.width == 3);
  CHECK(rgba.height == 2);
  Bytes expected_rgba;
  for (std::size_t i = 0; i < kRgb.size(); i += 3) {
    expected_rgba.insert(expected_rgba.end(), kRgb.begin() + i,
                         kRgb.begin() + i + 3);
    expected_rgba.push_back(255);
  }
  CHECK(rgba.rgba == expected_rgba);
}

TEST_CASE("Extended lossy WebP without its flagged ALPH chunk decodes") {
  // libwebp ignores the alpha flag when the chunk is missing.
  const auto simple = ReadFixture("webp_lossy.webp");
  const std::uint8_t header[] = {
      'R', 'I', 'F', 'F', 0, 0,    0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8',
      'X', 10,  0,   0,   0, 0x10, 0, 0, 0,   127, 0,   0,   127, 0,   0};
  Bytes extended(std::begin(header), std::end(header));
  extended.insert(extended.end(), simple.begin() + 12, simple.end());
  extended[4] = static_cast<std::uint8_t>(extended.size() - 8);
  const auto image = gufo::core::DecodeImage(extended);
  CHECK(image.width == 128);
  CHECK(image.height == 128);
  CHECK(Digest(image.pixels) == 0x562fd48d46333365ULL);
}

TEST_CASE("Animated WebP retains the current invalid-image error") {
  // WebPGetInfo can read the canvas, but the simple RGB decoder used by the
  // core interface does not decode an ANIM/ANMF container.
  CHECK(DecodeError(ReadFixture("animated.webp")) == "invalid WebP image");
}

TEST_CASE("Animated WebP rejects a short output buffer as a caller error") {
  const auto bytes = ReadFixture("animated.webp");
  GufoWebpDecoder* decoder = nullptr;
  GufoWebpDimensions size{};
  REQUIRE(gufo_webp_open(bytes.data(), bytes.size(), &decoder, &size) ==
          GUFO_WEBP_OK);
  std::vector<std::uint8_t> short_rgb(1);
  CHECK(gufo_webp_decode_rgb8(decoder, short_rgb.data(), short_rgb.size()) ==
        GUFO_WEBP_INTERNAL);
  gufo_webp_close(decoder);
}

TEST_CASE("Oversized animated WebP retains the decoded pixel limit error") {
  auto animated = ReadFixture("animated.webp");
  REQUIRE(animated.size() > 29);
  REQUIRE(std::memcmp(animated.data() + 12, "VP8X", 4) == 0);
  for (const std::size_t offset : {24, 27}) {
    for (std::size_t i = 0; i < 3; ++i)
      animated[offset + i] = static_cast<std::uint8_t>(8191U >> (8 * i));
  }
  CHECK(DecodeError(animated) ==
        "image dimensions exceed the decoded pixel limit");
}

TEST_CASE(
    "Malformed oversized animated WebP retains the decoded pixel limit error") {
  auto animated = ReadFixture("animated.webp");
  REQUIRE(animated.size() > 29);
  for (const std::size_t offset : {24, 27}) {
    for (std::size_t i = 0; i < 3; ++i)
      animated[offset + i] = static_cast<std::uint8_t>(8191U >> (8 * i));
  }
  // WebPGetInfo can read the VP8X canvas without the animation chunks.
  animated.resize(30);
  CHECK(DecodeError(animated) ==
        "image dimensions exceed the decoded pixel limit");
}

TEST_CASE("Corrupt WebP reports invalid WebP image") {
  CHECK(DecodeError(ReadFixture("corrupt.webp")) == "invalid WebP image");
}

TEST_CASE("Truncated WebP reports invalid WebP image") {
  auto truncated = ReadFixture("webp_lossless.webp");
  truncated.resize(24);
  CHECK(DecodeError(truncated) == "invalid WebP image");
}

TEST_CASE("Decoded pixel limit is checked before allocation") {
  auto oversized = ReadFixture("alpha_lossless.webp");
  REQUIRE(oversized.size() > 25);
  REQUIRE(oversized[20] == 0x2f);  // VP8L signature.
  // VP8L stores width - 1 and height - 1 in a packed 14-bit field each.
  const std::uint32_t dimensions = 8191U | (8191U << 14);  // 8192x8192.
  for (std::size_t i = 0; i < 4; ++i)
    oversized[21 + i] = static_cast<std::uint8_t>(dimensions >> (8 * i));
  CHECK(DecodeError(oversized) ==
        "image dimensions exceed the decoded pixel limit");
}

TEST_CASE("Empty and oversized encoded images retain the core error") {
  CHECK(DecodeError({}) == "image exceeds encoded byte limit or is empty");
  Bytes oversized(gufo::core::kMaxEncodedImageBytes + 1, 0);
  std::memcpy(oversized.data(), "RIFF", 4);
  std::memcpy(oversized.data() + 8, "WEBP", 4);
  CHECK(DecodeError(oversized) ==
        "image exceeds encoded byte limit or is empty");
}
