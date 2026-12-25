// What the C++ image functions add to the Rust PNG crate, whose tests
// (src/formats/png/src/tests.rs) cover the formats, colors and damaged files:
// sizes, row layout, orientation, limits and exceptions.
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/formats/image/image.hpp"
#include "tests/support/doctest.hpp"

namespace {

using gufo::core::DecodeImage;
using gufo::core::DecodeImageRgba;
using gufo::core::EncodePngRgba;
using Bytes = std::vector<std::uint8_t>;

constexpr std::uint32_t kWidth = 3, kHeight = 2;
// The header after the signature: length, type, 13 bytes and CRC.
constexpr std::size_t kHeader = 8, kHeaderEnd = kHeader + 25;

// Six different pixels, each with its own alpha.
Bytes Pixels() {
  Bytes rgba;
  for (int i = 0; i < 6 * 4; ++i)
    rgba.push_back(static_cast<std::uint8_t>(i * 9 + 1));
  return rgba;
}

Bytes WithoutAlpha(const Bytes& rgba) {
  Bytes rgb;
  for (std::size_t i = 0; i < rgba.size(); ++i)
    if (i % 4 != 3)
      rgb.push_back(rgba[i]);
  return rgb;
}

void AppendBe32(Bytes& out, std::uint32_t value) {
  for (int shift = 24; shift >= 0; shift -= 8)
    out.push_back(static_cast<std::uint8_t>(value >> shift));
}

Bytes Chunk(const std::string& type, const Bytes& data) {
  Bytes body(type.begin(), type.end());
  body.insert(body.end(), data.begin(), data.end());
  std::uint32_t crc = ~0U;
  for (const auto byte : body) {
    crc ^= byte;
    for (int bit = 0; bit < 8; ++bit)
      crc = (crc >> 1) ^ (0xedb88320U & (0U - (crc & 1U)));
  }
  Bytes chunk;
  AppendBe32(chunk, static_cast<std::uint32_t>(data.size()));
  chunk.insert(chunk.end(), body.begin(), body.end());
  AppendBe32(chunk, ~crc);
  return chunk;
}

// The image with `chunk` after its header.
Bytes With(const Bytes& chunk) {
  auto png = EncodePngRgba(kWidth, kHeight, Pixels());
  png.insert(png.begin() + kHeaderEnd, chunk.begin(), chunk.end());
  return png;
}

// The image with a header that promises another size.
Bytes Sized(std::uint32_t width, std::uint32_t height) {
  Bytes data;
  AppendBe32(data, width);
  AppendBe32(data, height);
  data.insert(data.end(), {8, 6, 0, 0, 0});
  const auto header = Chunk("IHDR", data);
  auto png = EncodePngRgba(kWidth, kHeight, Pixels());
  std::copy(header.begin(), header.end(), png.begin() + kHeader);
  return png;
}

}  // namespace

TEST_CASE("pixels keep their size and order") {
  const auto png = EncodePngRgba(kWidth, kHeight, Pixels());
  const auto rgba = DecodeImageRgba(png);
  CHECK(rgba.width == kWidth);
  CHECK(rgba.height == kHeight);
  CHECK(rgba.rgba == Pixels());
  const auto rgb = DecodeImage(png);
  CHECK(rgb.width == kWidth);
  CHECK(rgb.height == kHeight);
  CHECK(rgb.pixels == WithoutAlpha(Pixels()));
}

TEST_CASE("RGB follows the EXIF orientation and RGBA does not") {
  const auto rgb = WithoutAlpha(Pixels());
  // Pixel indices for orientations 1 to 8, in output order.
  constexpr std::array<std::array<unsigned, 6>, 8> kOrder{{{0, 1, 2, 3, 4, 5},
                                                           {2, 1, 0, 5, 4, 3},
                                                           {5, 4, 3, 2, 1, 0},
                                                           {3, 4, 5, 0, 1, 2},
                                                           {0, 3, 1, 4, 2, 5},
                                                           {3, 0, 4, 1, 5, 2},
                                                           {5, 2, 4, 1, 3, 0},
                                                           {2, 5, 1, 4, 0, 3}}};
  for (std::uint8_t orientation = 1; orientation <= 8; ++orientation) {
    CAPTURE(orientation);
    const auto png = With(Chunk(
        "eXIf", {'M', 'M', 0, '*', 0, 0, 0,           8, 0, 1, 1, 0x12, 0,
                 3,   0,   0, 0,   1, 0, orientation, 0, 0, 0, 0, 0,    0}));
    const auto image = DecodeImage(png);
    CHECK(image.width == (orientation < 5 ? kWidth : kHeight));
    CHECK(image.height == (orientation < 5 ? kHeight : kWidth));
    Bytes expected;
    for (const auto pixel : kOrder[orientation - 1])
      expected.insert(expected.end(), rgb.begin() + pixel * 3,
                      rgb.begin() + pixel * 3 + 3);
    CHECK(image.pixels == expected);
    const auto rgba = DecodeImageRgba(png);
    CHECK(rgba.width == kWidth);
    CHECK(rgba.rgba == Pixels());
  }
}

TEST_CASE("refused files throw std::invalid_argument") {
  auto truncated = EncodePngRgba(kWidth, kHeight, Pixels());
  truncated.resize(kHeaderEnd);
  const std::string invalid = "invalid PNG image";
  const std::string pixels = "image dimensions exceed the decoded pixel limit";
  // 8192 x 4096 pixels are the limit; the image data is missing then.
  for (const auto& [png, message] :
       {std::pair{truncated, invalid}, std::pair{Sized(0, 8), invalid},
        std::pair{Sized(8192, 4096), invalid},
        std::pair{Sized(8192, 4097), pixels}}) {
    CAPTURE(message);
    CHECK_THROWS_WITH_AS((void)DecodeImage(png), message.c_str(),
                         std::invalid_argument);
    CHECK_THROWS_WITH_AS((void)DecodeImageRgba(png), message.c_str(),
                         std::invalid_argument);
  }
}

TEST_CASE("files above the byte limit throw std::invalid_argument") {
  auto png = EncodePngRgba(kWidth, kHeight, Pixels());
  png.resize(gufo::core::kMaxEncodedImageBytes + 1);
  CHECK_THROWS_WITH_AS((void)DecodeImage(png),
                       "image exceeds encoded byte limit or is empty",
                       std::invalid_argument);
  CHECK_THROWS_WITH_AS((void)DecodeImageRgba(png),
                       "image exceeds encoded byte limit",
                       std::invalid_argument);
}

TEST_CASE("pixels of another size are not encoded") {
  CHECK_THROWS_WITH_AS((void)EncodePngRgba(2, 2, Bytes(15)),
                       "cannot encode output PNG", std::runtime_error);
  CHECK_THROWS_WITH_AS((void)EncodePngRgba(0, 1, {}),
                       "cannot encode output PNG", std::runtime_error);
}
