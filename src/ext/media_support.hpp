#pragma once

// Types shared by the experimental media capabilities: audio_generation,
// frame_postprocess and object_generation. Reach them through
// `gufo/ext/experimental/*.hpp`; they carry no compatibility promise.

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/options.hpp"
#include "src/ext/image.hpp"

namespace gufo::ext::experimental {

/// Whether a runner accepts a request field. The host rejects a field the
/// runner declares unsupported, and a request without a required field, with
/// HTTP 400 naming the field before inference; a runner never sees either.
enum class MediaSupport : std::uint8_t {
  kUnsupported,
  kOptional,
  kRequired,
};

/// Decoded video frames in display order, RGBA8 at one size, as the core
/// hands them to a runner. The core owns containers, codecs, frame rate
/// conversion and resizing.
struct MediaVideo {
  /// Frames per second of `frames`.
  double fps{0.0};
  std::vector<ImageBuffer> frames;
};

/// Reports `completed` of `total` units of `phase`; `total == 0` means the
/// total is unknown. Returning false asks the runner to stop: the job was
/// cancelled.
using MediaProgress = std::function<bool(
    std::string_view phase, std::uint64_t completed, std::uint64_t total)>;

/// Per-request options a runner declares beyond the core fields. Clients send
/// them in the request's `gufo` object; the host rejects an undeclared name
/// or a value of the wrong type with HTTP 400 and passes the rest, parsed to
/// the declared type, as `ParsedOptions`. `OptionSpec::commands` is unused.
using MediaRequestOptions = std::vector<OptionSpec>;

/// Checks `support` for a field that is `present` in a request. Returns false
/// with `error` set when the field is present but unsupported, or absent but
/// required.
[[nodiscard]] bool CheckMediaSupport(MediaSupport support, bool present,
                                     std::string_view field,
                                     std::string* error);

}  // namespace gufo::ext::experimental
