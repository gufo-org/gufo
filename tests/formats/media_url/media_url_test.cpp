// What C++ callers get from the Rust reader behind ReadImageUrl, ReadAudioUrl
// and ReadVideoUrl: bytes, exception types and texts, and the budget left.
// The crate's own tests cover each URL form and downloads.
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/image/image.hpp"

namespace {

using gufo::core::ImageReadBudget;
using Bytes = std::vector<std::uint8_t>;
using Reader = Bytes (*)(std::string_view, ImageReadBudget&);

void Require(bool condition, std::string_view what) {
  if (!condition) {
    std::cerr << "failed: " << what << '\n';
    std::exit(1);
  }
}

void Reads(Reader read, std::string_view url) {
  ImageReadBudget budget;
  budget.remaining_bytes = 5;
  Require(read(url, budget) == Bytes({1, 2, 3}), url);
  Require(budget.remaining_bytes == 2, url);
}

// Every reader refuses `url` as the client's fault and keeps the budget.
void Refuses(Reader read, std::string_view url, ImageReadBudget budget,
             std::string_view message) {
  const std::size_t before = budget.remaining_bytes;
  std::string got = "no exception";
  try {
    (void)read(url, budget);
  } catch (const std::invalid_argument& error) {
    got = error.what();
  }
  Require(got == message, got);
  Require(budget.remaining_bytes == before, url);
}

}  // namespace

int main() {
  const Reader image = gufo::core::ReadImageUrl;
  const Reader audio = gufo::core::ReadAudioUrl;
  const Reader video = gufo::core::ReadVideoUrl;
  Reads(image, "data:image/png;base64,AQID");
  Reads(audio, "data:audio/wav;base64,AQID");
  Reads(video, "data:video/mp4;base64,AQID");
  Reads(audio, "AQID");
  Reads(video, "AQID");

  for (const Reader read : {image, audio, video}) {
    ImageReadBudget budget;
    Refuses(read, "http://127.0.0.1/", budget,
            "image URL must use HTTPS or a base64 data URL");
    Refuses(read, "https://127.0.0.1:1/", budget,
            "cannot download image within size/time limits");
    budget.remaining_bytes = 0;
    Refuses(read, "AQID", budget, "request image byte or time budget exceeded");
    budget = {};
    budget.deadline = std::chrono::steady_clock::now();
    Refuses(read, "AQID", budget, "request image byte or time budget exceeded");
    budget.accepts_images = false;
    Refuses(read, "AQID", budget, "model does not support image input");
  }
  Refuses(image, "data:image/GIF;base64,AQID", {},
          "image data URL type \"image/gif\" is not supported; use PNG, JPEG "
          "or WebP");
  Refuses(audio, "data:image/png;base64,AQID", {},
          "unsupported media data URL type");
  Refuses(video, "AB==", {}, "noncanonical base64 image");

  const std::array<std::uint8_t, 4> open{8, 8, 8, 8}, local{10, 8, 8, 8};
  Require(gufo::core::IsPublicImageAddress(open), "8.8.8.8");
  Require(!gufo::core::IsPublicImageAddress(local), "10.8.8.8");
  Require(!gufo::core::IsPublicImageAddress(std::span(open).first(3)),
          "3 bytes");
}
