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
#include "src/serving/api/model_service_host.hpp"
#include "src/serving/vision/video_jobs/cpp/video_jobs.hpp"

namespace gufo::server {
namespace {

constexpr std::string_view kNoProvider =
    "video provider 'minimax-h3' not available";

std::span<const std::uint8_t> Bytes(GufoHttpSliceView bytes) {
  return {bytes.data, bytes.len};
}

bool Serves(void* context, GufoHttpSliceView model) noexcept {
  return static_cast<const VideoJobService*>(context)->serves_model(
      Text(model));
}

int Preset(GufoHttpSliceView name, GufoApiVideoParametersFn pass,
           GufoHttpBytesSink message, void* out) noexcept {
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

int DurationFrames(GufoHttpSliceView seconds, std::int32_t* frames,
                   GufoHttpBytesSink message, void* out) noexcept {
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

int Validate(const GufoVideoParameters* parameters, GufoHttpBytesSink message,
             void* out) noexcept {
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

int ReadImageUrl(GufoHttpSliceView url, GufoHttpBytesSink bytes,
                 GufoHttpBytesSink error, void* out) noexcept {
  return Ask(error, out, [&] {
    std::vector<std::uint8_t> image;
    try {
      core::ImageReadBudget budget;
      image = core::ReadImageUrl(Text(url), budget);
    } catch (const std::exception&) {
      return false;
    }
    bytes(out, image.data(), image.size());
    return true;
  });
}

bool IsImage(GufoHttpSliceView bytes) noexcept {
  try {
    const core::Image image = core::DecodeImage(Bytes(bytes));
    return image.width != 0 && image.height != 0;
  } catch (...) {
    return false;
  }
}

void* Payload(GufoHttpSliceView prompt, const GufoVideoParameters* parameters,
              std::uint64_t seed, GufoHttpBytesSink error, void* out) noexcept {
  void* payload = nullptr;
  (void)Ask(error, out, [&] {
    payload = VideoJobService::MakePayload(
        Text(prompt), ext::ReadVideoParameters(*parameters), seed);
    return true;
  });
  return payload;
}

}  // namespace

GufoApiVideoRunner VideoHost(VideoJobService& service) {
  return {
      .context = &service,
      .jobs = service.rust_service(),
      .serves = Serves,
      .preset = Preset,
      .duration_frames = DurationFrames,
      .validate = Validate,
      .read_image_url = ReadImageUrl,
      .is_image = IsImage,
      .payload = Payload,
  };
}

}  // namespace gufo::server
