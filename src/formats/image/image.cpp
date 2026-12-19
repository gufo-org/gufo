#include "src/formats/image/image.hpp"

#include <gufo/http_client.h>
#include <gufo/jpeg_decode.h>
#include <webp/decode.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/formats/base64/cpp/base64.hpp"
#include "src/formats/image/image_fetch.hpp"
#include "src/formats/png/cpp/png.hpp"

namespace gufo::core {
namespace {

std::atomic<int> g_process_remote_media_disable_depth{0};
thread_local int g_thread_remote_media_disable_depth = 0;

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

std::vector<std::uint8_t> DecodeBase64(std::string_view input) {
  if (input.empty() || input.size() % 4 != 0 ||
      input.size() > ((kMaxEncodedImageBytes + 2) / 3) * 4) {
    throw std::invalid_argument("invalid or oversized base64 image");
  }
  std::vector<std::uint8_t> output;
  switch (core::DecodeBase64(input, {.max_decoded = kMaxEncodedImageBytes},
                             output)) {
    case core::Base64Status::kOk:
      return output;
    case core::Base64Status::kPadding:
      throw std::invalid_argument("invalid base64 image padding");
    case core::Base64Status::kNonCanonical:
      throw std::invalid_argument("noncanonical base64 image");
    case core::Base64Status::kTooLong:
      throw std::invalid_argument("image exceeds encoded byte limit");
    case core::Base64Status::kLength:
    case core::Base64Status::kAfterPadding:
    case core::Base64Status::kCharacter:
      break;
  }
  throw std::invalid_argument("invalid base64 image character");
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

enum class MediaKind { kImage, kAudio, kVideo };

static std::vector<std::uint8_t> ReadMediaUrl(std::string_view url,
                                              ImageReadBudget& budget,
                                              MediaKind media_kind);

std::vector<std::uint8_t> ReadImageUrl(std::string_view url,
                                       ImageReadBudget& budget) {
  return ReadMediaUrl(url, budget, MediaKind::kImage);
}
std::vector<std::uint8_t> ReadAudioUrl(std::string_view url,
                                       ImageReadBudget& budget) {
  if (url.starts_with("data:") || url.starts_with("https://") ||
      url.starts_with("http://") || url.starts_with("file:"))
    return ReadMediaUrl(url, budget, MediaKind::kAudio);
  // Raw base64 has no scheme. The strict decoder rejects paths and bad padding.
  return ReadMediaUrl("data:audio/wav;base64," + std::string(url), budget,
                      MediaKind::kAudio);
}
std::vector<std::uint8_t> ReadVideoUrl(std::string_view url,
                                       ImageReadBudget& budget) {
  if (url.starts_with("data:") || url.starts_with("https://") ||
      url.starts_with("http://") || url.starts_with("file:"))
    return ReadMediaUrl(url, budget, MediaKind::kVideo);
  return ReadMediaUrl("data:video/mp4;base64," + std::string(url), budget,
                      MediaKind::kVideo);
}
std::vector<std::uint8_t> ReadImageUrl(std::string_view url) {
  ImageReadBudget budget;
  return ReadImageUrl(url, budget);
}

bool IsPublicImageAddress(std::span<const std::uint8_t> address) noexcept {
  if (address.size() == 4) {
    const auto a = address[0], b = address[1], c = address[2];
    return a != 0 && a != 10 && a != 127 && a < 224 &&
           !(a == 100 && b >= 64 && b <= 127) && !(a == 169 && b == 254) &&
           !(a == 172 && b >= 16 && b <= 31) &&
           !(a == 192 && (b == 168 || (b == 0 && (c == 0 || c == 2)) ||
                          (b == 88 && c == 99))) &&
           !(a == 198 && (b == 18 || b == 19 || (b == 51 && c == 100))) &&
           !(a == 203 && b == 0 && c == 113);
  }
  if (address.size() != 16 || (address[0] & 0xe0) != 0x20)
    return false;
  // Only native global unicast; no mapped IPv4, NAT64, Teredo or 6to4
  // tunnelling, which could otherwise reach an embedded private IPv4 address.
  if (address[0] == 0x20 &&
      ((address[1] == 0x01 &&
        (address[2] < 2 || (address[2] == 0x0d && address[3] == 0xb8))) ||
       address[1] == 0x02))
    return false;
  return !(address[0] == 0x3f && address[1] == 0xff &&
           (address[2] & 0xf0) == 0);
}

static std::vector<std::uint8_t> ReadMediaUrl(std::string_view url,
                                              ImageReadBudget& budget,
                                              MediaKind media_kind) {
  if (!budget.accepts_images)
    throw std::invalid_argument("model does not support image input");
  const auto remaining_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          budget.deadline - std::chrono::steady_clock::now())
          .count();
  if (budget.remaining_bytes == 0 || remaining_ms <= 0)
    throw std::invalid_argument("request image byte or time budget exceeded");
  if (url.starts_with("data:")) {
    const auto comma = url.find(',');
    if (comma == std::string_view::npos || comma > 256)
      throw std::invalid_argument("image data URL has no data");
    // A media type, parameters and ";base64", case-insensitive (RFC 2397).
    // Clients differ in case, "image/jpg" and parameters such as a file
    // name; the decoder tells the formats apart by their bytes anyway.
    std::string header(url.substr(5, comma - 5));
    std::ranges::transform(header, header.begin(), [](unsigned char c) {
      return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    });
    if (!header.ends_with(";base64"))
      throw std::invalid_argument("image data URL must be base64-encoded");
    const std::string media = header.substr(0, header.find(';'));
    if (media_kind == MediaKind::kVideo
            ? (media != "video/mp4" && media != "video/webm" &&
               media != "video/x-matroska" && media != "video/quicktime")
        : media_kind == MediaKind::kAudio
            ? (media != "audio/wav" && media != "audio/x-wav" &&
               media != "audio/mpeg" && media != "audio/mp3" &&
               media != "audio/flac" && media != "audio/ogg")
            : (media != "image/png" && media != "image/jpeg" &&
               media != "image/jpg" && media != "image/webp"))
      throw std::invalid_argument(
          media_kind != MediaKind::kImage
              ? "unsupported media data URL type"
              : "image data URL type \"" + media +
                    "\" is not supported; use PNG, JPEG or WebP");
    const auto encoded = url.substr(comma + 1);
    // Check the decoded size before allocating, including base64 padding.
    const auto padding = encoded.ends_with("==")  ? 2U
                         : encoded.ends_with("=") ? 1U
                                                  : 0U;
    if (encoded.size() / 4 * 3 < padding ||
        encoded.size() / 4 * 3 - padding > budget.remaining_bytes)
      throw std::invalid_argument("request image byte budget exceeded");
    auto bytes = DecodeBase64(encoded);
    budget.remaining_bytes -= bytes.size();
    return bytes;
  }
  return FetchMediaUrl(url, budget, IsPublicImageAddress);
}

bool IsRemoteMediaUrl(std::string_view url, bool allow_raw_base64) noexcept {
  if (url.starts_with("data:"))
    return false;
  if (!allow_raw_base64)
    return true;
  return url.find(':') != std::string_view::npos;
}

bool RemoteMediaAllowed() noexcept {
  return g_thread_remote_media_disable_depth == 0 &&
         g_process_remote_media_disable_depth.load(std::memory_order_acquire) ==
             0;
}

ScopedThreadRemoteMediaDisable::ScopedThreadRemoteMediaDisable() noexcept {
  ++g_thread_remote_media_disable_depth;
}

ScopedThreadRemoteMediaDisable::~ScopedThreadRemoteMediaDisable() noexcept {
  --g_thread_remote_media_disable_depth;
}

ScopedProcessRemoteMediaDisable::ScopedProcessRemoteMediaDisable() noexcept {
  g_process_remote_media_disable_depth.fetch_add(1, std::memory_order_acq_rel);
}

ScopedProcessRemoteMediaDisable::~ScopedProcessRemoteMediaDisable() noexcept {
  g_process_remote_media_disable_depth.fetch_sub(1, std::memory_order_acq_rel);
}

std::vector<std::uint8_t> FetchMediaUrl(std::string_view url,
                                        ImageReadBudget& budget,
                                        AddressFilter allow) {
  if (!RemoteMediaAllowed()) {
    throw std::invalid_argument(std::string(kRemoteMediaDisabledError));
  }
  if (!url.starts_with("https://") || url.size() > 8192) {
    throw std::invalid_argument(
        "image URL must use HTTPS or a base64 data URL");
  }
  const auto remaining_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          budget.deadline - std::chrono::steady_clock::now())
          .count();
  if (budget.remaining_bytes == 0 || remaining_ms <= 0)
    throw std::invalid_argument("request image byte or time budget exceeded");
  struct Download {
    std::vector<std::uint8_t> bytes;
    ImageReadBudget& budget;
    AddressFilter allow;
  } download{{}, budget, allow};
  GufoHttpRequest request{};
  request.method = GUFO_HTTP_GET;
  request.url = {reinterpret_cast<const std::uint8_t*>(url.data()), url.size()};
  request.connect_timeout_ms =
      static_cast<std::uint64_t>(std::min<std::int64_t>(5000, remaining_ms));
  request.total_timeout_ms = static_cast<std::uint64_t>(remaining_ms);
  request.max_body_bytes =
      std::min(budget.remaining_bytes, kMaxEncodedImageBytes);
  // A proxy would hide the destination address from the filter.
  request.flags = GUFO_HTTP_DIRECT | GUFO_HTTP_HTTPS_ONLY;
  request.max_redirects = 3;
  // Statuses from 400 fail before any body is delivered.
  request.head = [](void*, const GufoHttpResponse* response) noexcept {
    return response->status >= 400 ? 1 : 0;
  };
  request.allow_address = [](void* context, const std::uint8_t* address,
                             std::size_t len, std::uint32_t scope) noexcept {
    const auto& state = *static_cast<Download*>(context);
    return scope == 0 && state.allow({address, len}) ? 1 : 0;
  };
  const GufoHttpBodySink sink = [](void* context, const std::uint8_t* data,
                                   std::size_t len) noexcept {
    auto& state = *static_cast<Download*>(context);
    if (len > state.budget.remaining_bytes)
      return 1;
    state.budget.remaining_bytes -= len;
    try {
      state.bytes.insert(state.bytes.end(), data, data + len);
    } catch (...) {
      return 1;
    }
    return 0;
  };
  std::uint16_t status = 0;
  const char* error = nullptr;
  const auto code = gufo_http_fetch(&request, sink, &download, &status, &error);
  // A bug in the client, not a refused or unreachable image.
  if (code == GUFO_HTTP_FAILED && std::string_view(error) == "internal_error")
    throw std::runtime_error("image download failed: internal_error");
  if (code != GUFO_HTTP_OK || download.bytes.empty()) {
    throw std::invalid_argument(
        "cannot download image within size/time limits");
  }
  return std::move(download.bytes);
}

}  // namespace gufo::core
