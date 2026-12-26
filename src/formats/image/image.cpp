#include "src/formats/image/image.hpp"

#include <gufo/jpeg_decode.h>
#include <gufo/media_url.h>
#include <webp/decode.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/formats/png/cpp/png.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"

namespace gufo::core {
namespace {

void ValidateDimensions(std::uint32_t width, std::uint32_t height) {
  if (width == 0 || height == 0 ||
      std::uint64_t{width} * height > kMaxImagePixels) {
    throw std::invalid_argument(
        "image dimensions exceed the decoded pixel limit");
  }
}

void CheckJpeg(GufoJpegStatus status) {
  if (status == GUFO_JPEG_INVALID)
    throw std::invalid_argument("invalid JPEG image");
  if (status != GUFO_JPEG_OK)
    throw std::runtime_error("JPEG decoder failed");
}

struct JpegDecoderClose {
  void operator()(GufoJpegDecoder* decoder) const { gufo_jpeg_close(decoder); }
};

// Returns the image before its EXIF orientation is applied.
Image DecodeJpeg(std::span<const std::uint8_t> bytes, unsigned& orientation) {
  GufoJpegDecoder* opened = nullptr;
  GufoJpegInfo info{};
  const GufoJpegStatus status =
      gufo_jpeg_open(bytes.data(), bytes.size(), &opened, &info);
  const std::unique_ptr<GufoJpegDecoder, JpegDecoderClose> decoder(opened);
  CheckJpeg(status);
  ValidateDimensions(info.width, info.height);
  orientation = info.orientation;
  Image image{info.width, info.height, {}};
  image.pixels.resize(std::size_t{image.width} * image.height * 3);
  CheckJpeg(gufo_jpeg_decode_rgb8(decoder.get(), image.pixels.data(),
                                  image.pixels.size()));
  return image;
}

// Bounds-checked TIFF orientation for PNG eXIf; the JPEG decoder reads APP1.
unsigned TiffOrientation(std::span<const std::uint8_t> data) {
  if (data.size() < 8)
    return 1;
  const bool little = data[0] == 'I' && data[1] == 'I';
  if (!little && !(data[0] == 'M' && data[1] == 'M'))
    return 1;
  const auto read = [&](std::size_t pos, std::size_t size) -> std::uint32_t {
    if (pos > data.size() || size > data.size() - pos)
      return 0;
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < size; ++i) {
      value |= std::uint32_t{data[pos + i]}
               << (8 * (little ? i : size - 1 - i));
    }
    return value;
  };
  if (read(2, 2) != 42)
    return 1;
  const std::size_t ifd = read(4, 4);
  if (ifd > data.size() || data.size() - ifd < 2)
    return 1;
  const std::size_t count = read(ifd, 2);
  if (count > (data.size() - ifd - 2) / 12)
    return 1;
  for (std::size_t i = 0; i < count; ++i) {
    const auto p = ifd + 2 + i * 12;
    if (read(p, 2) == 0x112 && read(p + 2, 2) == 3 && read(p + 4, 4) == 1) {
      const unsigned value = read(p + 8, 2);
      return value >= 1 && value <= 8 ? value : 1;
    }
  }
  return 1;
}

unsigned PngOrientation(std::span<const std::uint8_t> bytes) {
  for (std::size_t offset = 8; offset + 12 <= bytes.size();) {
    const std::size_t length = (std::uint32_t{bytes[offset]} << 24) |
                               (std::uint32_t{bytes[offset + 1]} << 16) |
                               (std::uint32_t{bytes[offset + 2]} << 8) |
                               bytes[offset + 3];
    if (length > bytes.size() - offset - 12)
      break;
    if (std::memcmp(bytes.data() + offset + 4, "eXIf", 4) == 0) {
      return TiffOrientation(bytes.subspan(offset + 8, length));
    }
    offset += length + 12;
  }
  return 1;
}

Image Orient(Image image, unsigned orientation) {
  if (orientation == 1)
    return image;
  const bool transpose = orientation >= 5;
  Image result{transpose ? image.height : image.width,
               transpose ? image.width : image.height,
               std::vector<std::uint8_t>(image.pixels.size())};
  for (std::uint32_t y = 0; y < result.height; ++y) {
    for (std::uint32_t x = 0; x < result.width; ++x) {
      std::uint32_t sx = x;
      std::uint32_t sy = y;
      switch (orientation) {
        case 2:
          sx = image.width - 1 - x;
          break;
        case 3:
          sx = image.width - 1 - x;
          sy = image.height - 1 - y;
          break;
        case 4:
          sy = image.height - 1 - y;
          break;
        case 5:
          sx = y;
          sy = x;
          break;
        case 6:
          sx = y;
          sy = image.height - 1 - x;
          break;
        case 7:
          sx = image.width - 1 - y;
          sy = image.height - 1 - x;
          break;
        case 8:
          sx = image.width - 1 - y;
          sy = x;
          break;
        default:
          break;
      }
      std::copy_n(
          image.pixels.data() + (std::size_t{sy} * image.width + sx) * 3, 3,
          result.pixels.data() + (std::size_t{y} * result.width + x) * 3);
    }
  }
  return result;
}

// WebP, lossy or lossless; like PNG, alpha is dropped rather than blended.
Image DecodeWebp(std::span<const std::uint8_t> bytes) {
  int width = 0;
  int height = 0;
  if (WebPGetInfo(bytes.data(), bytes.size(), &width, &height) == 0)
    throw std::invalid_argument("invalid WebP image");
  ValidateDimensions(static_cast<std::uint32_t>(width),
                     static_cast<std::uint32_t>(height));
  Image image{static_cast<std::uint32_t>(width),
              static_cast<std::uint32_t>(height),
              {}};
  image.pixels.resize(std::size_t{image.width} * image.height * 3);
  if (WebPDecodeRGBInto(bytes.data(), bytes.size(), image.pixels.data(),
                        image.pixels.size(),
                        static_cast<int>(image.width) * 3) == nullptr)
    throw std::invalid_argument("invalid WebP image");
  return image;
}

}  // namespace

Image DecodeImage(std::span<const std::uint8_t> bytes) {
  if (bytes.empty() || bytes.size() > kMaxEncodedImageBytes) {
    throw std::invalid_argument("image exceeds encoded byte limit or is empty");
  }
  if (IsPng(bytes))
    return Orient(DecodePngRgb(bytes), PngOrientation(bytes));
  if (bytes.size() >= 2 && bytes[0] == 0xff && bytes[1] == 0xd8) {
    unsigned orientation = 1;
    Image image = DecodeJpeg(bytes, orientation);
    return Orient(std::move(image), orientation);
  }
  if (bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
      std::memcmp(bytes.data() + 8, "WEBP", 4) == 0) {
    return DecodeWebp(bytes);
  }
  throw std::invalid_argument("image must be PNG, JPEG or WebP");
}

std::vector<std::uint8_t> ReadImageFile(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input)
    throw std::invalid_argument("cannot open image file");
  const auto length = input.tellg();
  if (length <= 0 ||
      length > static_cast<std::streamoff>(kMaxEncodedImageBytes)) {
    throw std::invalid_argument(
        "image file exceeds encoded byte limit or is empty");
  }
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
  input.seekg(0);
  if (!input.read(reinterpret_cast<char*>(bytes.data()), length)) {
    throw std::invalid_argument("cannot read image file");
  }
  return bytes;
}

static_assert(kMaxEncodedImageBytes == GUFO_MEDIA_URL_MAX_BYTES);

static std::vector<std::uint8_t> ReadMediaUrl(GufoMediaUrlKind kind,
                                              std::string_view url,
                                              ImageReadBudget& budget) {
  GufoMediaUrlBudget left{
      budget.accepts_images, budget.remaining_bytes,
      std::chrono::duration_cast<std::chrono::milliseconds>(
          budget.deadline - std::chrono::steady_clock::now())
          .count()};
  struct Result {
    std::vector<std::uint8_t> bytes;
    ffi::CallbackFailure failure;
  } result;
  const GufoMediaUrlStatus status = gufo_media_url_read(
      kind, {reinterpret_cast<const std::uint8_t*>(url.data()), url.size()},
      &left,
      [](void* context, GufoMediaUrlBytes bytes) noexcept {
        ffi::Call<Result>(context, [&](Result& out) {
          out.bytes.assign(bytes.data, bytes.data + bytes.len);
        });
      },
      &result);
  // Also after a failure: downloaded bytes count.
  budget.remaining_bytes = left.remaining_bytes;
  result.failure.Rethrow();
  if (status == GUFO_MEDIA_URL_OK)
    return std::move(result.bytes);
  if (status == GUFO_MEDIA_URL_NO_MEMORY)
    throw std::bad_alloc();
  const std::string message(result.bytes.begin(), result.bytes.end());
  if (status == GUFO_MEDIA_URL_INVALID)
    throw std::invalid_argument(message);
  throw std::runtime_error(message);
}

std::vector<std::uint8_t> ReadImageUrl(std::string_view url,
                                       ImageReadBudget& budget) {
  return ReadMediaUrl(GUFO_MEDIA_URL_IMAGE, url, budget);
}
std::vector<std::uint8_t> ReadAudioUrl(std::string_view url,
                                       ImageReadBudget& budget) {
  return ReadMediaUrl(GUFO_MEDIA_URL_AUDIO, url, budget);
}
std::vector<std::uint8_t> ReadVideoUrl(std::string_view url,
                                       ImageReadBudget& budget) {
  return ReadMediaUrl(GUFO_MEDIA_URL_VIDEO, url, budget);
}
std::vector<std::uint8_t> ReadImageUrl(std::string_view url) {
  ImageReadBudget budget;
  return ReadImageUrl(url, budget);
}

bool IsPublicImageAddress(std::span<const std::uint8_t> address) noexcept {
  return gufo_media_url_is_public_address({address.data(), address.size()});
}

}  // namespace gufo::core
