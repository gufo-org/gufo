#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/ext/video.hpp"
#include "src/ext/video_parameters/cpp/video_parameters.hpp"
#include "src/formats/image/image.hpp"
#include "src/serving/vision/video_jobs/cpp/video_model.hpp"

namespace gufo::server {
namespace {

constexpr std::string_view kNoProvider =
    "video provider 'minimax-h3' not available";

std::string_view Text(GufoVideoJobsBytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

void Pass(GufoVideoJobsBytesFn write, void* out, std::string_view text) {
  write(out, reinterpret_cast<const std::uint8_t*>(text.data()), text.size());
}

/// The result of `body`; the message of an exception goes to `error`.
template<class F>
int Ask(GufoVideoJobsBytesFn error, void* out, const F& body) noexcept {
  try {
    return static_cast<int>(body());
  } catch (const std::exception& e) {
    Pass(error, out, e.what());
  } catch (...) {
    Pass(error, out, "unknown server error");
  }
  return -1;
}

int Preset(GufoVideoJobsBytes name, GufoVideoParametersFn pass,
           GufoVideoJobsBytesFn message, void* out) noexcept {
  return Ask(message, out, [&] {
    const auto* provider = ext::FindVideoProvider("minimax-h3");
    std::string error(kNoProvider);
    std::optional<ext::VideoParameters> parameters;
    if (provider != nullptr && provider->resolve_preset != nullptr) {
      error.clear();
      parameters = provider->resolve_preset(Text(name), &error);
    }
    if (!parameters) {
      Pass(message, out, error);
      return false;
    }
    const GufoVideoParameters lent = ext::LendVideoParameters(*parameters);
    pass(out, &lent);
    return true;
  });
}

int DurationFrames(GufoVideoJobsBytes seconds, std::int32_t* frames,
                   GufoVideoJobsBytesFn message, void* out) noexcept {
  return Ask(message, out, [&] {
    const auto* provider = ext::FindVideoProvider("minimax-h3");
    std::string error(kNoProvider);
    std::optional<int> resolved;
    if (provider != nullptr && provider->resolve_duration_frames != nullptr) {
      error.clear();
      resolved = provider->resolve_duration_frames(Text(seconds), &error);
    }
    if (!resolved) {
      Pass(message, out, error);
      return false;
    }
    *frames = *resolved;
    return true;
  });
}

int Validate(const GufoVideoParameters* parameters,
             GufoVideoJobsBytesFn message, void* out) noexcept {
  return Ask(message, out, [&] {
    const auto* provider = ext::FindVideoProvider("minimax-h3");
    std::string error(kNoProvider);
    if (provider != nullptr && provider->validate_parameters != nullptr) {
      error.clear();
      if (provider->validate_parameters(ext::ReadVideoParameters(*parameters),
                                        &error))
        return true;
    }
    Pass(message, out, error);
    return false;
  });
}

template<class Read>
int ReadUrl(const Read& read, GufoVideoJobsBytes url,
            GufoVideoJobsBytesFn bytes, GufoVideoJobsBytesFn error,
            void* out) noexcept {
  return Ask(error, out, [&] {
    std::vector<std::uint8_t> file;
    try {
      core::ImageReadBudget budget;
      file = read(Text(url), budget);
    } catch (const std::exception&) {
      return false;
    }
    bytes(out, file.data(), file.size());
    return true;
  });
}

int ReadImageUrl(GufoVideoJobsBytes url, GufoVideoJobsBytesFn bytes,
                 GufoVideoJobsBytesFn error, void* out) noexcept {
  return ReadUrl(
      [](std::string_view text, core::ImageReadBudget& budget) {
        return core::ReadImageUrl(text, budget);
      },
      url, bytes, error, out);
}

int ReadReferenceUrl(GufoVideoJobsBytes url, GufoVideoJobsBytesFn bytes,
                     GufoVideoJobsBytesFn error, void* out) noexcept {
  return ReadUrl(
      [](std::string_view text, core::ImageReadBudget& budget) {
        std::string kind(
            text.substr(0, std::string_view("data:image/").size()));
        std::transform(kind.begin(), kind.end(), kind.begin(), [](char c) {
          return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
        });
        if (kind == "data:video/")
          return core::ReadVideoUrl(text, budget);
        if (kind == "data:audio/")
          return core::ReadAudioUrl(text, budget);
        return core::ReadImageUrl(text, budget);
      },
      url, bytes, error, out);
}

bool IsImage(GufoVideoJobsBytes bytes) noexcept {
  try {
    const core::Image image =
        core::DecodeImage(std::span(bytes.data, bytes.len));
    return image.width != 0 && image.height != 0;
  } catch (...) {
    return false;
  }
}

void* Payload(GufoVideoJobsBytes prompt, const GufoVideoParameters* parameters,
              std::uint64_t seed, GufoVideoJobsBytesFn error,
              void* out) noexcept {
  void* payload = nullptr;
  (void)Ask(error, out, [&] {
    payload =
        new VideoPayload{.prompt = std::string(Text(prompt)),
                         .parameters = ext::ReadVideoParameters(*parameters),
                         .seed = seed};
    return true;
  });
  return payload;
}

}  // namespace

GufoVideoProvider VideoProviderCalls() {
  return {
      .preset = Preset,
      .duration_frames = DurationFrames,
      .validate = Validate,
      .read_image_url = ReadImageUrl,
      .read_reference_url = ReadReferenceUrl,
      .is_image = IsImage,
      .payload = Payload,
  };
}

}  // namespace gufo::server
